"""Models trained on train.csv plus the public open pool (src/pool.py)."""

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.linear import build_tfidf_logreg
from src.pool import load_pool, sample_pool


def build_big_tfidf_logreg():
    """TF-IDF + logistic regression sized for 100,000+ passages.

    The vocabulary and the number of optimiser steps are capped so the fit
    takes minutes, not hours.
    """
    model = build_tfidf_logreg(max_iter=300, min_df=3)
    for _, vectorizer in model.named_steps["tfidf"].transformer_list:
        vectorizer.set_params(max_features=300_000, dtype=np.float32)
    return model


class PoolAugmented:
    """Fit a model on the given passages plus a sample of the open pool.

    Same interface as the other models (fit, predict_proba, classes_). The
    pool sample is at most `per_label` passages of each model.
    """

    def __init__(self, build_model=build_big_tfidf_logreg, per_label=8000, matched=False):
        self.build_model = build_model
        self.per_label = per_label
        self.matched = matched

    def fit(self, texts, y):
        extra = sample_pool(load_pool(), self.per_label, self.matched)
        all_texts = pd.concat([pd.Series(list(texts)), extra["text"]], ignore_index=True)
        all_labels = np.concatenate([np.asarray(y), extra["label"].to_numpy()])
        self.model_ = self.build_model().fit(all_texts, all_labels)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, texts):
        return self.model_.predict_proba(texts)

    def predict(self, texts):
        return self.model_.predict(texts)


def build_pool_tfidf_logreg():
    return PoolAugmented()


TFIDF_FILE = "model.joblib"
TFIDF_MARKER = "tfidf.json"  # marks a folder saved by src/pool_fit.py


def find_saved_tfidf(name="pool_8000_tfidf", root="/kaggle/input"):
    """Folder of a TF-IDF model saved by src/pool_fit.py: $NTL_TFIDF_DIR/<name>, or under `root`."""
    override = os.environ.get("NTL_TFIDF_DIR")
    hits = [Path(override) / name / TFIDF_MARKER] if override else sorted(Path(root).rglob(TFIDF_MARKER))
    hits = [hit for hit in hits if hit.parent.name == name and (hit.parent / TFIDF_FILE).exists()]
    if not hits:
        raise FileNotFoundError(
            f"no saved TF-IDF model {name} under {override or root}: attach the output of "
            "fit_pool_tfidf.ipynb as an input"
        )
    return hits[0].parent


class SavedTfidf:
    """The pool TF-IDF model, fitted ahead of time by src/pool_fit.py and loaded here.

    Fitting it inside a submission took 94 minutes of the 9 hours; loading
    takes seconds. The saved model was fitted on all of train.csv plus the
    pool sample, so it is for submissions only: on train.csv it has seen
    every passage, and local scores keep using oof/pool_8000_tfidf.npy. If
    the file does not load (another scikit-learn version, say), the model is
    fitted here after all, so a submission is slower but never lost.
    """

    def __init__(self, name="pool_8000_tfidf", fallback=None):
        self.name = name
        self.fallback = fallback or build_pool_tfidf_logreg

    def fit(self, texts, y):
        started = time.time()
        try:
            import joblib

            folder = find_saved_tfidf(self.name)
            saved = json.loads((folder / TFIDF_MARKER).read_text())
            self.model_ = joblib.load(folder / TFIDF_FILE)
            self.model_.predict_proba(list(texts)[:2])  # fails here, not on the test set
            assert list(self.model_.classes_) == sorted(set(np.asarray(y).tolist())), "other classes"
            print(f"saved TF-IDF {self.name}: fitted on {saved['passages']} passages, "
                  f"loaded in {time.time() - started:.0f}s", flush=True)  # fmt: skip
        except Exception as error:
            print(f"saved TF-IDF {self.name} not usable ({error!r}); fitting it now", flush=True)
            self.model_ = self.fallback().fit(texts, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, texts):
        return self.model_.predict_proba(list(texts))

    def predict(self, texts):
        return self.model_.predict(list(texts))


def load_pool_tfidf():
    return SavedTfidf("pool_8000_tfidf")
