"""Likelihood of each passage under two of the 18 models themselves: GLM-5.3-Flash and GLM-5.3.

A model gives its own text higher probability than other models' text, so
"how likely is this passage under GLM" separates the two GLM labels from the
rest, and from each other, better than style does. In our blend they are the
weakest labels (glm-5.3 recall 0.20, glm-5.3-flash 0.37), mostly mistaken for
claude-fable-5 and for each other.

The open GLM weights are far too big for Kaggle's two 15 GB GPUs (GLM-5.3-Flash
alone is 118 GB compressed), so they come as public datasets of layer-segment
GGUF files, and a patched llama.cpp, ntl-segrun, runs every passage through one
segment at a time, keeping the state between segments on disk. ntl-segrun and
its driver scripts (src/segrun/) are José Padilla's, published in the public
competition notebook https://www.kaggle.com/code/estopadilla/ntl-glm-likelihood-train;
its output holds the compiled program, so nothing is built here. We use it as
a tool: what we add is the features' use (src/glm_experiment.py, the
classifier and the blend).

Two prefixes ("variants"): "chat", an empty user turn with Reasoning Effort:
Max, 320 text tokens, as in Padilla's first notebook; and "user", prvsiyan's
user turn that asks for a paragraph of about the text's word count, with
Reasoning Effort: Low, 160 text tokens, as in Padilla's follow-up
https://www.kaggle.com/code/estopadilla/ntl-glm-prefix-ab. The "user" runs use
that notebook's newer run_pipeline (src/segrun/run_pipeline_prefix.py) and
its ntl-bin/, so that they match the train features it published.

Needs, attached on Kaggle: GPU T4 x2, the output of that notebook (ntl-bin/),
and jinghengwu's segment datasets ntl-flash-iq3xxs-segs (6 files) and
ntl-glm53-iq3xxs-segs-a + -b (19 files together). (jamesliebel's mirrors of
them, used until 2026-11-29, have had their files withdrawn.)
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
SEGRUN = ROOT / "src" / "segrun"

# model tag -> file pattern of its segments
SEGMENTS = {
    "glm53_flash": "flash_iq3xxs-seg*-of-06-*.gguf",
    "glm53": "glm53_iq3xxs-seg*-of-19-*.gguf",
}
# As in Padilla's runs: the GLM chat template with an empty user turn and
# reasoning off, then the passage as the assistant's answer, cut at 320 tokens.
PREFIX = "[gMASK]<sop><|system|>Reasoning Effort: Max<|user|><|assistant|><think></think>"
MAX_TEXT_TOKENS = 320
# prefix variant -> (prefix, text tokens, pipeline script, notebook whose ntl-bin/ runs it)
VARIANTS = {
    "chat": (PREFIX, MAX_TEXT_TOKENS, "run_pipeline.py", "ntl-glm-likelihood-train"),
    # '{user}' becomes "Write a single paragraph of about {n_words} words, with no title or headings."
    "user": ("[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>{user}<|assistant|><think></think>", 160,
             "run_pipeline_prefix.py", "ntl-glm-prefix-ab"),
}  # fmt: skip


def find_segrun(root="/kaggle/input", variant="chat"):
    """The ntl-bin folder (ntl-segrun and its CUDA libraries) from the attached notebook output.

    The "user" variant needs the one of estopadilla/ntl-glm-prefix-ab; "chat"
    prefers the one of estopadilla/ntl-glm-likelihood-train and takes any
    other if that is not attached.
    """
    override = os.environ.get("NTL_SEGRUN_DIR")
    if override and variant == "chat":
        return Path(override)
    source = VARIANTS[variant][3]
    hits = sorted(Path(root).rglob("ntl-bin/ntl-segrun"))
    own = [hit for hit in hits if source in str(hit)]
    if own or (hits and variant == "chat"):
        return (own or hits)[0].parent
    raise FileNotFoundError(f"no ntl-bin/ntl-segrun of {source} under {root}: attach the output of "
                            f"the notebook estopadilla/{source}")  # fmt: skip


def find_segments(model, root="/kaggle/input"):
    """The segment files of one model, one per index (a file may be attached twice, from a copy)."""
    found = {}
    for path in sorted(Path(root).rglob(SEGMENTS[model])):
        found.setdefault(path.name, path)
    if not found:
        raise FileNotFoundError(f"no {SEGMENTS[model]} under {root}: attach the {model} segment datasets")
    return [found[name] for name in sorted(found)]


def _prepare(model, work, variant="chat"):
    """Copy ntl-segrun to a writable place and link the segments into one folder."""
    source = find_segrun(variant=variant)
    binary = Path(work) / ("ntl-bin" if variant == "chat" else f"ntl-bin-{variant}")
    if not (binary / "ntl-segrun").exists():
        shutil.copytree(source, binary, dirs_exist_ok=True)
        (binary / "ntl-segrun").chmod(0o755)
    segments = Path(work) / f"segs_{model}"
    segments.mkdir(parents=True, exist_ok=True)
    for path in find_segments(model):
        link = segments / path.name
        if not link.exists():
            link.symlink_to(path)
    return binary, segments


def score(texts, model, out_dir, work="/tmp/ntl", ids=None, deadline_s=0, budget_s=0, variant="chat"):
    """Likelihood features of each passage under `model`, as a DataFrame in input order.

    `variant` picks the prefix (VARIANTS); its features are saved as
    <model>_features.csv for "chat" and <model>_<variant>_features.csv else.

    One row per passage: mean, spread and quantiles of the log-probability of
    each token, the model's entropy, the rank of the actual token, and the
    Fast-DetectGPT curvature (src/segrun/features.py). Passages the run did
    not reach (deadline) are missing from the result. With `budget_s`, a run
    projected to take longer stops early with an error and writes nothing.
    """
    texts = list(texts)
    ids = [str(i) for i in (range(len(texts)) if ids is None else ids)]
    work, out_dir = Path(work), Path(out_dir)
    work.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    binary, segments = _prepare(model, work, variant)
    prefix, max_text_tokens, pipeline, _ = VARIANTS[variant]
    tag = model if variant == "chat" else f"{model}_{variant}"
    csv = work / f"{tag}_input.csv"
    pd.DataFrame({"id": ids, "text": texts}).to_csv(csv, index=False)

    env = dict(os.environ)
    if (binary / "lib").is_dir():  # the CUDA runtime it was built against
        env["LD_LIBRARY_PATH"] = f"{binary / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    command = [
        sys.executable, str(SEGRUN / pipeline), "--bin", str(binary), "--segs", str(segments / "*.gguf"),
        "--csv", str(csv), "--out", str(out_dir), "--tag", tag, "--work", str(work / f"state_{variant}"),
        "--prefix", prefix, "--max-text-tokens", str(max_text_tokens), "--seq-batch", "8",
        "--deadline-s", str(deadline_s), "--budget-s", str(max(budget_s, 0)),
    ]  # fmt: skip
    print("$", " ".join(command), flush=True)
    subprocess.run(command, env=env, check=True)

    features = pd.read_csv(out_dir / f"{tag}_features.csv", dtype={"id": str})
    features = features.set_index("id").reindex(ids)
    return features.dropna(how="all")
