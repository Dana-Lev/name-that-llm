"""Experiment: fixed per-model offsets on the GLM blend (src/models/offsets.py).

    python -m src.offset_experiment [--blend large] [--log-as pool_glm_offset_blend --owner Dana]

Rebuilds the GLM blend's out-of-fold log-probabilities from oof/ (the 0.581
blend, then 1.5 x the GLM classifier on the 30% of passages it finds most
GLM-like, as src/models/glm_model.py does on the test set), fits offsets on 4
folds and scores them on the 5th, and prints the offsets fitted on all folds,
which src/models/offsets.py hard-codes. --blend large does the same for the
blend with DeBERTa-v3-large in place of the longer base DeBERTa
(src/large_blend_experiment.py).
"""

import argparse

import numpy as np

from src.data import LABELS, load_train, make_folds
from src.evaluate import fold_scores
from src.models.glm_model import GLM_LABELS
from src.models.offsets import fit_offsets
from src.train import log_experiment, report

EPS = 1e-12
BLEND = {"pool_8000_tfidf": 1.0, "style_logreg": 0.5, "deberta_pool_long": 1.0, "deberta_pool_big": 1.0,
         "qwen4b_L9": 0.5}  # fmt: skip
LARGE_BLEND = {**BLEND, "deberta_pool_long": 0.0, "deberta_pool_big": 0.5, "deberta_pool_large": 1.0}
BLENDS = {"glm": BLEND, "large": LARGE_BLEND}


def log_softmax(logits):
    logits = logits - logits.max(axis=1, keepdims=True)
    return logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))


def glm_blend_oof(oof_dir="oof", weight=1.5, fraction=0.3, blend=None):
    members = (blend or BLEND).items()
    base = log_softmax(sum(w * np.log(np.load(f"{oof_dir}/{name}.npy") + EPS) for name, w in members if w))
    mass = np.exp(base[:, GLM_LABELS]).sum(axis=1)
    chosen = np.argsort(-mass, kind="stable")[: int(round(fraction * len(base)))]
    base[chosen] += weight * np.log(np.load(f"{oof_dir}/glm.npy")[chosen] + EPS)
    return log_softmax(base)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--owner", default="")
    parser.add_argument("--blend", choices=sorted(BLENDS), default="glm", help="which GLM blend to fit offsets on")
    parser.add_argument("--log-as", default=None, help="append to experiments.csv under this name")
    args = parser.parse_args()

    df = load_train(args.data_dir)
    y = df["label"].to_numpy()
    folds = make_folds(df)
    log_probs = glm_blend_oof(blend=BLENDS[args.blend])

    before = fold_scores(y, log_probs.argmax(axis=1), folds)
    predicted = np.empty(len(y), dtype=int)
    for fold in np.unique(folds):
        held_out = folds == fold
        offsets = fit_offsets(log_probs[~held_out], y[~held_out])
        predicted[held_out] = (log_probs[held_out] + offsets).argmax(axis=1)
    after = fold_scores(y, predicted, folds)
    report("GLM blend", before)
    report("with offsets fitted on the other folds", after)
    print(f"better in {(after > before).sum()} of {len(after)} folds")

    offsets = fit_offsets(log_probs, y)
    print("offsets fitted on all folds:", [round(float(b), 3) for b in offsets])
    for label, b in zip(LABELS, offsets):
        print(f"  {label:24s} {b:+.2f}")
    if args.log_as:
        base = "GLM blend" if args.blend == "glm" else "large-DeBERTa GLM blend (large 1, long 0, big 0.5)"
        notes = (f"{base} + fixed per-model offsets fitted on the other folds' OOF predictions "
                 "(src/models/offsets.py); no assumption about the test set's make-up")  # fmt: skip
        log_experiment("experiments.csv", args.owner, args.log_as, after, notes)


if __name__ == "__main__":
    main()
