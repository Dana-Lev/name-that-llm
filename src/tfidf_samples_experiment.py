"""Experiment: the pool TF-IDF model fitted on one sample of the pool, on another, or on both.

    python -m src.tfidf_samples_experiment

Needs, in data/pool_fit/, probs_pool_8000_heldout.npy and
probs_pool_8000_w_heldout.npy from the output of ntl-fit-pool-tfidf
(src/pool_fit.py): train.csv scored by a model fitted on the pool alone, with
the sample drawn as before and drawn with the pool's column `w`. Also what
src/kimi_step_experiment.py needs.

Each variant takes the place of pool_8000_tfidf in the 0.649 blend, at a
weight for each sample, and is scored alone, in the blend with its GLM step
and centring, and with the stored Kimi-K3 step on top. "old" is the stored
oof/pool_8000_tfidf.npy, a sample of an earlier version of the pool.

Result (2026-12-31): one sample or the other makes no difference in the blend
(0.7095 and 0.7084 against 0.7109), and the two averaged score 0.7169, in 4
of 5 folds better, and 0.7276 with the Kimi step against 0.7224. The gain is
the same at weights 0.5 + 0.5 and 0.75 + 0.75, and a third sample adds
nothing more (0.7161).
"""

import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score

from src.data import load_train, make_folds
from src.evaluate import fold_scores
from src.features.kimi import train_features
from src.glm_prefix_experiment import load_tables
from src.kimi_step_experiment import ALPHA, blend_before_kimi, head_oof
from src.models.kimi_model import KIMI, MEMBER, REFERENCE, kimi_matrix
from src.offset_experiment import log_softmax
from src.prompts import centre_within_groups, cluster_prompts

EPS = 1e-12
# weights of (the sample drawn as before, the sample drawn with `w`, the stored older sample)
VARIANTS = ((0, 0, 1), (1, 0, 0), (0, 1, 0), (0.5, 0.5, 0), (0.75, 0.75, 0), (1, 1, 0), (0.25, 0.75, 0),
            (0.75, 0.25, 0), (0.33, 0.33, 0.33), (0.5, 0.5, 0.5))  # fmt: skip


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--oof-dir", default="oof")
    args = parser.parse_args()

    df = load_train(args.data_dir)
    y, folds = df["label"].to_numpy(), make_folds(df)
    tables = load_tables(df["id"].astype(str).tolist())
    kimi = train_features(f"{args.data_dir}/oak/tokens_kimi_k3.parquet", df.set_index(df["id"].astype(str))["text"])
    X = kimi_matrix(kimi, tables[REFERENCE])
    complete = X.notna().all(axis=1).to_numpy()
    member = json.loads(MEMBER.read_text())
    decision = head_oof(X, y, folds, member["C"])
    groups = cluster_prompts(df["text"].to_numpy(), threshold=0.90)
    predict = lambda log_probs: centre_within_groups(log_softmax(log_probs), groups, ALPHA).argmax(axis=1)  # noqa: E731

    fit_dir = Path(args.data_dir) / "pool_fit"
    logs = [np.log(np.load(path) + EPS) for path in (fit_dir / "probs_pool_8000_heldout.npy",
            fit_dir / "probs_pool_8000_w_heldout.npy", Path(args.oof_dir) / "pool_8000_tfidf.npy")]  # fmt: skip
    first = None
    for weights in VARIANTS:
        probs = np.exp(log_softmax(sum(w * log for w, log in zip(weights, logs))))
        with tempfile.TemporaryDirectory() as folder:  # the blend reads its members from a folder
            for path in Path(args.oof_dir).glob("*.npy"):
                if path.name != "pool_8000_tfidf.npy":
                    os.symlink(path.resolve(), Path(folder) / path.name)
            np.save(Path(folder) / "pool_8000_tfidf.npy", probs)
            before_glm, before = blend_before_kimi(y, folds, tables, oof_dir=folder)
        gate = np.argsort(-before_glm[:, KIMI], kind="stable")[: int(round(member["fraction"] * len(y)))]
        rows = gate[complete[gate]]
        with_kimi = before.copy()
        with_kimi[rows, KIMI] += member["weight"] * decision[rows]
        blend, stepped = fold_scores(y, predict(before), folds), fold_scores(y, predict(with_kimi), folds)
        first = blend if first is None else first
        print(f"as before {weights[0]:<4} with w {weights[1]:<4} old {weights[2]:<4}: "
              f"alone {balanced_accuracy_score(y, probs.argmax(axis=1)):.4f}  blend {blend.mean():.4f} "
              f"({(blend > first).sum()}/5 folds better, std {blend.std():.4f})  with Kimi {stepped.mean():.4f}")  # fmt: skip


if __name__ == "__main__":
    main()
