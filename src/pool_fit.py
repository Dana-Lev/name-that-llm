"""Fit the pool TF-IDF model ahead of the submissions, and look at the larger pool.

Run on Kaggle (CPU is enough) with the open pool dataset attached:

    from src.pool_fit import main; main()

Two reasons.

1. Time. A submission used to fit the pool TF-IDF model itself: 94 minutes
   of its 9 hours (5,621 s in the log of the 14B blend's saved run), before
   the first test passage is read. The GLM step gets what is left, and on
   4,000 test passages its last run most likely did not fit. Here the model
   is fitted once and saved; a submission loads it in seconds
   (src.models.pool_model.SavedTfidf).

2. The pool has doubled since the model was first fitted (226,000 passages
   then, 483,000 in v23) and now carries `w`, its author's overall weight
   for how much a passage should count. So the same model is also fitted on
   a sample drawn with `w`, and both samples are scored on train.csv with
   no train.csv passage in the fit, as in src/pool_experiment.py.

Outputs: one folder per saved model (model.joblib and tfidf.json),
probs_<variant>.npy for the held-out fits, and pool_fit.csv.
"""

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, recall_score

from src.data import LABELS, find_data_dir, load_train
from src.models.pool_model import TFIDF_FILE, TFIDF_MARKER, build_big_tfidf_logreg
from src.pool import describe_pool, find_pool, sample_pool

PER_LABEL = 8000
# name -> (the pool column to draw with, or None; whether train.csv joins the fit)
# The first is exactly what build_pool_tfidf_logreg fits inside a submission.
FITS = {
    "pool_8000_tfidf": (None, True),
    "pool_8000_heldout": (None, False),
    "pool_8000_w_tfidf": ("w", True),
    "pool_8000_w_heldout": ("w", False),
}


def fit_one(name, texts, labels, test_texts, out_dir, save):
    """Fit the TF-IDF model; save it (save=True) or return its probabilities for `test_texts`."""
    import joblib

    started = time.time()
    model = build_big_tfidf_logreg().fit(texts, labels)
    minutes = (time.time() - started) / 60
    if save:
        folder = Path(out_dir) / name
        folder.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, folder / TFIDF_FILE, compress=3)
        (folder / TFIDF_MARKER).write_text(json.dumps({
            "name": name, "passages": len(texts), "classes": [int(c) for c in model.classes_],
            "minutes": round(minutes, 1),
        }))  # fmt: skip
        return name, minutes, None
    probs = np.zeros((len(test_texts), len(LABELS)))
    probs[:, model.classes_] = model.predict_proba(test_texts)
    return name, minutes, probs


def main(out_dir=".", per_label=PER_LABEL, fits=FITS, workers=2):
    out_dir = Path(out_dir)
    df = load_train(find_data_dir())
    y = df["label"].to_numpy()
    pool = pd.read_parquet(find_pool())
    describe_pool(pool)
    pool = pool[pool["model"].isin(LABELS)].reset_index(drop=True)
    pool["label"] = pool["model"].map({label: i for i, label in enumerate(LABELS)})

    jobs = []
    for name, (weight, with_train) in fits.items():
        if weight and weight not in pool.columns:
            print(f"{name}: the pool has no column {weight!r}; skipped", flush=True)
            continue
        sample = sample_pool(pool, per_label, weight=weight)
        counts = sample["label"].value_counts()
        print(f"{name}: {len(sample)} pool passages ({counts.min()} to {counts.max()} per model)"
              f"{' plus train.csv' if with_train else ''}", flush=True)  # fmt: skip
        texts, labels = list(sample["text"]), sample["label"].to_numpy()
        if with_train:
            texts, labels = list(df["text"]) + texts, np.concatenate([y, labels])
        jobs.append((name, texts, labels, list(df["text"]), str(out_dir), with_train))

    rows = []

    def record(name, minutes, probs):
        row = {"fit": name, "minutes": round(minutes, 1)}
        if probs is None:
            print(f"{name}: fitted in {minutes:.0f} min and saved to {out_dir / name}", flush=True)
        else:
            np.save(out_dir / f"probs_{name}.npy", probs / probs.sum(axis=1, keepdims=True))
            predicted = probs.argmax(axis=1)
            row["score"] = balanced_accuracy_score(y, predicted)
            recall = recall_score(y, predicted, average=None, labels=range(len(LABELS)))
            row.update({f"recall {label}": r for label, r in zip(LABELS, recall)})
            print(f"{name}: fitted in {minutes:.0f} min; balanced accuracy on train.csv "
                  f"{row['score']:.4f}", flush=True)  # fmt: skip
        rows.append(row)

    if workers < 2:  # one after the other, in this process
        for job in jobs:
            record(*fit_one(*job))
    else:  # each fit uses one core, and two fit in memory side by side
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for result in executor.map(fit_one, *zip(*jobs)):
                record(*result)
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "pool_fit.csv", index=False)
    return table
