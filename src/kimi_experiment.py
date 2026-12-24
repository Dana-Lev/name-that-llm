"""Experiment: does the open pool's kimi-k3 match the real one only with reasoning on?

Run on Kaggle (CPU is enough) with the open pool dataset attached:

    from src.kimi_experiment import main; main()

kimi-k3 is our weakest label. The pool's author found that a classifier
trained on train.csv recognises pool kimi-k3 passages generated with
reasoning "high" far more often than the rest (Carrot Production, "Open Pool
v14", https://www.kaggle.com/competitions/name-that-llm/discussion/752766),
and left open whether training on that subset raises a score. This tests it.

Each variant trains the TF-IDF and style models on the pool alone and is
scored on all of train.csv, as in src/pool_experiment.py. The passages of
the other 17 models are the same in every variant; only the kimi-k3 passages
change, so any difference comes from them.

Outputs: kimi_experiment.csv (the table) and probs_<variant>_<model>.npy.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from src.data import LABEL_TO_ID, LABELS, find_data_dir, load_train
from src.pool import load_pool, sample_pool
from src.pool_experiment import fit_predict

KIMI = LABEL_TO_ID["kimi-k3"]
PER_LABEL = 2500
REASONING = "gen_reasoning"  # how each pool passage was generated; added in Open Pool v14
# name -> the reasoning settings whose kimi-k3 passages are kept (None keeps all)
VARIANTS = {
    "kimi_all": None,
    "kimi_reasoning_high": ("high",),
    "kimi_not_off": ("high", "default", "unknown"),
}


def kimi_sample(pool, others, settings, per_label=PER_LABEL, seed=0):
    """`others` plus at most `per_label` kimi-k3 passages generated with one of `settings`."""
    kimi = pool[pool["label"] == KIMI]
    if settings is not None:
        kimi = kimi[kimi[REASONING].fillna("unknown").isin(settings)]
    kimi = kimi.sample(min(per_label, len(kimi)), random_state=seed)
    return pd.concat([others, kimi]).reset_index(drop=True)


def kimi_report(y, probs):
    """How well real kimi-k3 passages are found, and what they are taken for."""
    predicted = probs.argmax(axis=1)
    real = y == KIMI
    wrong = pd.Series(predicted[real & (predicted != KIMI)]).value_counts().head(3)
    return {
        "score": balanced_accuracy_score(y, predicted),
        "kimi_recall": float((predicted[real] == KIMI).mean()),
        "kimi_precision": float((y[predicted == KIMI] == KIMI).mean()) if (predicted == KIMI).any() else 0.0,
        "kimi_taken_for": ", ".join(f"{LABELS[label]} {count}" for label, count in wrong.items()),
    }


def main(out_dir=".", per_label=PER_LABEL):
    out_dir = Path(out_dir)
    df = load_train(find_data_dir())
    y = df["label"].to_numpy()
    pool = load_pool(extra_columns=[REASONING])
    counts = pool.loc[pool["label"] == KIMI, REASONING].fillna("unknown").value_counts()
    print(f"pool: {len(pool)} passages; kimi-k3 by reasoning setting:\n{counts.to_string()}", flush=True)
    others = sample_pool(pool[pool["label"] != KIMI], per_label)
    rows = []
    for variant, settings in VARIANTS.items():
        started = time.time()
        sample = kimi_sample(pool, others, settings, per_label)
        n_kimi = int((sample["label"] == KIMI).sum())
        for model, probs in fit_predict(sample["text"], sample["label"], df["text"]).items():
            report = kimi_report(y, probs)
            rows.append({"variant": variant, "model": model, "n_kimi": n_kimi, **report})
            np.save(out_dir / f"probs_{variant}_{model}.npy", probs / probs.sum(axis=1, keepdims=True))
            print(
                f"{variant:20s} {model:6s} all 18: {report['score']:.4f}  kimi recall "
                f"{report['kimi_recall']:.3f} precision {report['kimi_precision']:.3f}  "
                f"taken for: {report['kimi_taken_for']}",
                flush=True,
            )
        print(f"  ({variant}: {n_kimi} kimi-k3 passages, {time.time() - started:.0f}s)", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "kimi_experiment.csv", index=False)
    return table
