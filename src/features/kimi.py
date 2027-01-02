"""Likelihood of each passage under Kimi-K3, one of the 18 models, whose weights are open.

kimi-k3 is one of the blend's weakest labels (recall 0.41 on train.csv, mostly
taken for gpt-5.5 and claude-fable-5). How likely a passage is under Kimi-K3
says little alone, but a lot next to how likely it is under another model:
see src/kimi_step_experiment.py.

Kimi-K3 is far too big for Kaggle's two 15 GB GPUs (1.19 TB even with its
experts at 3 bits), so the passages go through it one layer at a time while
the layer's weights are read from disk. That reader is Siddhant Rajhans's
(src/kimi_k3/, Apache 2.0, unchanged): a pass over the weights scores about
140,000 tokens on two T4s, which is about 900 passages. We use it as a tool,
as ntl-segrun for the GLM models (src/features/glm.py).

The weights are andy2709/kimi-k3-int3-t4, a Kaggle model in 8 parts, and the
passage is scored as the answer to "Write a single paragraph of about 150
words, with no title or headings." (src/kimi_k3/kimi_prefix.txt). Both are
what Oak's published scores of train.csv used
(https://www.kaggle.com/datasets/droak12/ntl-four-model-likelihoods), which
the classifier is fitted on.

Needs, attached on Kaggle: GPU T4 x2 and all 8 parts of that model.
"""

import glob
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.segrun.features import one

ROOT = Path(__file__).resolve().parent.parent.parent
KIMI_DIR = ROOT / "src" / "kimi_k3"
WEIGHT_FILES = "model-*-of-00094.safetensors"
MAX_TOKENS = 512  # no train.csv passage is longer than 386 Kimi tokens
PASS_S = 2600  # seconds assumed for a pass over the weights until one is measured
# the features of src/segrun/features.py that need the rank of the actual token, which the reader does not write
RANK_FEATURES = ("logrank_mean", "top1", "top5", "top20", "rank_ge100")


def find_kimi_weights(root="/kaggle/input"):
    """The folders holding Kimi-K3's 94 weight files; fails unless all are attached."""
    files = glob.glob(f"{root}/**/{WEIGHT_FILES}", recursive=True)
    names = {os.path.basename(path) for path in files}
    folders = sorted({os.path.dirname(path) for path in files})
    if len(names) < 94:
        raise FileNotFoundError(f"{len(names)} of Kimi-K3's 94 weight files under {root}: attach all 8 parts "
                                "of the Kaggle model andy2709/kimi-k3-int3-t4")  # fmt: skip
    for needed in ("config.json", "tiktoken.model"):
        if not any(os.path.exists(os.path.join(folder, needed)) for folder in folders):
            raise FileNotFoundError(f"no {needed} next to Kimi-K3's weight files under {root}")
    return folders


WEIGHTS_GB = 1190  # what one pass over the weights reads
WORK_S = 3400  # a pass's own work on 800 passages: 26,818 s measured, less 23,445 s of waiting for the files


def read_speed(seconds=20, root="/kaggle/input"):
    """GB per second at which this session reads Kimi-K3's weights, the way the reader reads
    them (32 streams of 8 MB pieces), measured for `seconds` on the largest files. Our GPU
    sessions got 0.04 and a CPU session 0.85 (src/read_speed.py)."""
    from src.read_speed import timed_read, whole

    files = sorted(glob.glob(f"{root}/**/{WEIGHT_FILES}", recursive=True), key=os.path.getsize, reverse=True)[:4]
    return timed_read([job for path in files for job in whole(path)], 32, seconds)


def pass_seconds(speed):
    """Seconds a pass takes at `speed` GB per second, reads and work counted one after the other."""
    return WEIGHTS_GB / max(speed, 1e-6) + WORK_S


def token_features(logp, entropy, second_moment, n_chars):
    """Features of one passage from its per-token scores, with ntl-segrun's definitions.

    Per token: the log-probability of the actual token, the entropy of the
    model's prediction, and its expected squared log-probability. The names
    match the GLM features', so a Kimi feature minus the same GLM feature
    compares the two models on one passage.
    """
    logp = np.asarray(logp, dtype=float)
    if not len(logp):
        return {}
    scores = np.column_stack([logp, entropy, second_moment, np.zeros(len(logp))])
    return {name: value for name, value in one(scores, n_chars).items() if name not in RANK_FEATURES}


def train_features(tokens_file, texts):
    """Features of train.csv from Oak's per-token scores; `texts` is a Series of passages indexed by id."""
    tokens = pd.read_parquet(tokens_file, columns=["id", "token_index", "logp", "entropy", "logp_sq"])
    tokens = tokens.astype({"id": str}).sort_values(["id", "token_index"])
    rows = {
        key: token_features(part["logp"], part["entropy"], part["logp_sq"], len(texts[key]))
        for key, part in tokens.groupby("id", sort=False)
    }
    return pd.DataFrame.from_dict(rows, orient="index").reindex(texts.index)


def _escape(text):
    return str(text).replace("\\", "\\\\").replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r")


def read_scores(path, texts):
    """Features from the reader's output: per line, a row id and three space-separated lists
    (log-probability, expected log-probability, variance of the log-probability, per token).
    `texts` maps row id to passage. A line cut short by a stopped run is skipped."""
    rows = {}
    if not Path(path).exists():
        return pd.DataFrame()
    for line in open(path, encoding="utf-8"):
        parts = line.rstrip("\n").split("\t")
        if len(parts) != 4 or not line.endswith("\n"):
            continue
        try:
            logp, expected, variance = (np.array(part.split(), dtype=float) for part in parts[1:])
        except ValueError:
            continue
        if not len(logp) or not len(logp) == len(expected) == len(variance):
            continue
        entropy = -expected
        rows[parts[0]] = token_features(logp, entropy, variance + entropy**2, len(texts[parts[0]]))
    return pd.DataFrame.from_dict(rows, orient="index")


def score(texts, out_dir, ids=None, budget_s=0, max_tokens=MAX_TOKENS, pass_s=PASS_S):
    """Likelihood features of each passage under Kimi-K3, as a DataFrame indexed by id.

    Passages are scored in the order given, a pass at a time. With
    `budget_s`, a pass starts only if the time left covers it, and the run is
    stopped at the budget; either way the passages of the passes that
    finished are returned and the rest are missing.
    """
    texts = [str(text) for text in texts]
    ids = [str(i) for i in (range(len(texts)) if ids is None else ids)]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    find_kimi_weights()
    source, out = out_dir / "kimi_texts.tsv", out_dir / "kimi_scores.tsv"
    source.write_text("".join(f"{i}\t{_escape(text)}\n" for i, text in zip(ids, texts)), encoding="utf-8")
    out.unlink(missing_ok=True)

    command = [
        sys.executable, str(KIMI_DIR / "kimi_stage.py"), str(source), str(out),
        "--prefix", str(KIMI_DIR / "kimi_prefix.txt"), "--max_tokens", str(max_tokens), "--pass_s", str(pass_s),
    ]  # fmt: skip
    if budget_s:
        command += ["--budget", str(int(budget_s))]
    print("$", " ".join(command), flush=True)
    try:
        subprocess.run(command, check=True, timeout=budget_s or None)
    except subprocess.TimeoutExpired:
        print(f"Kimi: stopped at its budget of {budget_s:.0f} s; using the passes that finished", flush=True)
    return read_scores(out, dict(zip(ids, texts))).reindex(ids).dropna(how="all")
