"""Experiment: the GLM step with the passages scored under two prefixes.

    python -m src.glm_prefix_experiment [--write] [--log-as pool_glm_prefix_large_blend --owner Dana]

Our GLM features (oof/glm/, from ntl-train-glm-likelihood) score each passage
as the answer to an empty user turn ("chat" prefix, src/features/glm.py).
José Padilla's https://www.kaggle.com/code/estopadilla/ntl-glm-prefix-ab
scored all of train.csv again with prvsiyan's prefix, a user turn asking for
a paragraph of about the passage's word count ("user" prefix), and published
the features over two versions of that notebook (800 + 1,899 passages); put
its four CSVs in data/padilla/ as padilla_prefix_v{1,2}_{flash,glm53}_features.csv.

For every first k runs of RUNS (src/models/glm_model.py) this fits the GLM
classifier on those runs' features, adds weight x its out-of-fold
log-probabilities to the large-DeBERTa blend on the 30% of passages the blend
finds most GLM-like, and scores the result: per C and weight, and with C and
weight picked on the other four folds for each fold. --write fits each
classifier on all of train.csv with the C and weight best on all folds and
stores it in src/models/glm_prefix_member.json, which TwoPrefixGLMBlend reads
on Kaggle.
"""

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import LABELS, load_train, make_folds
from src.evaluate import fold_scores
from src.glm_experiment import cross_validate
from src.models.glm_model import GLM_LABELS, MEMBER, RUNS, StoredClassifier, run_features, run_key
from src.offset_experiment import LARGE_BLEND, log_softmax
from src.train import log_experiment, report

EPS = 1e-12
C_VALUES = (0.01, 0.03, 0.1, 0.3)
WEIGHTS = (1.0, 1.5, 2.0, 2.5, 3.0)
FRACTION = 0.3


def load_tables(ids, padilla="data/padilla", ours="oof/glm"):
    """{(model, variant): features of train.csv in `ids` order} for the four runs."""
    tables = {}
    for model, short in (("glm53_flash", "flash"), ("glm53", "glm53")):
        parts = [pd.read_csv(f"{padilla}/padilla_prefix_v{v}_{short}_features.csv", dtype={"id": str}) for v in (1, 2)]
        user = pd.concat(parts).drop_duplicates("id").set_index("id")
        tables[(model, "user")] = user.reindex(ids)
        tables[(model, "chat")] = pd.read_csv(f"{ours}/glm_{model}_train.csv", dtype={"id": str}).set_index("id").reindex(ids)
    return tables


def base_log_probs(oof_dir="oof"):
    """The large-DeBERTa blend's out-of-fold log-probabilities, and the passages the GLM step scores."""
    base = log_softmax(sum(w * np.log(np.load(f"{oof_dir}/{name}.npy") + EPS) for name, w in LARGE_BLEND.items() if w))
    mass = np.exp(base[:, GLM_LABELS]).sum(axis=1)
    chosen = np.argsort(-mass, kind="stable")[: int(round(FRACTION * len(base)))]
    return base, chosen


def blend_scores(base, chosen, glm_oof, complete, weight, y, folds):
    rows = chosen[complete[chosen]]
    log_probs = base.copy()
    log_probs[rows] += weight * np.log(glm_oof[rows] + EPS)
    return fold_scores(y, log_probs.argmax(axis=1), folds)


def fit_member(X, y, C):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))
    model.fit(X.to_numpy(), y)
    scaler, lr = model.named_steps["standardscaler"], model.named_steps["logisticregression"]
    spec = {"columns": list(X.columns), "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
            "coef": lr.coef_.tolist(), "intercept": lr.intercept_.tolist()}  # fmt: skip
    stored = StoredClassifier(spec).predict_proba(X)
    assert np.abs(stored - model.predict_proba(X.to_numpy())).max() < 1e-9, "stored classifier differs from sklearn's"
    return spec


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--write", action="store_true", help=f"store the classifiers in {MEMBER.name}")
    parser.add_argument("--owner", default="")
    parser.add_argument("--log-as", default=None, help="append the four-run result to experiments.csv")
    args = parser.parse_args()

    df = load_train(args.data_dir)
    y, folds = df["label"].to_numpy(), make_folds(df)
    fold_ids = np.unique(folds)
    tables = load_tables(df["id"].astype(str).tolist())
    base, chosen = base_log_probs()
    report("large-DeBERTa blend, no GLM step", fold_scores(y, base.argmax(axis=1), folds))

    spec = {"classes": list(range(len(LABELS))), "fraction": FRACTION, "classifiers": {}}
    for k in range(1, len(RUNS) + 1):
        runs = RUNS[:k]
        X = run_features({run: tables[run] for run in runs})
        complete = X.notna().all(axis=1).to_numpy()
        grid = {}
        for C in C_VALUES:
            glm_oof = np.full((len(y), len(LABELS)), 1.0 / len(LABELS))
            glm_oof[complete] = cross_validate(X.to_numpy()[complete], y[complete], folds[complete], C)
            for weight in WEIGHTS:
                grid[(C, weight)] = blend_scores(base, chosen, glm_oof, complete, weight, y, folds)
        best = max(grid, key=lambda key: grid[key].mean())
        nested = np.array([
            grid[max(grid, key=lambda key: np.delete(grid[key], i).mean())][i] for i in range(len(fold_ids))
        ])  # fmt: skip
        print(f"\n{run_key(runs)}: {complete.sum()} passages with every feature, {X.shape[1]} features")
        report(f"  best on all folds (C={best[0]}, weight={best[1]})", grid[best])
        report("  C and weight picked on the other folds", nested)
        if args.write:
            member = fit_member(X[complete], y[complete], best[0])
            spec["classifiers"][run_key(runs)] = {"C": best[0], "weight": best[1], **member}

    if args.write:
        spec["weight"] = spec["classifiers"][run_key(RUNS)]["weight"]
        MEMBER.write_text(json.dumps(spec))
        print(f"\nwrote {MEMBER} ({MEMBER.stat().st_size // 1024} KB)")
    if args.log_as:
        notes = ("large-DeBERTa blend + GLM step on the top 30% with GLM-5.3-Flash and GLM-5.3 scored under two "
                 "prefixes: prvsiyan's user turn (features from estopadilla/ntl-glm-prefix-ab) and the empty "
                 "user turn; C and weight picked on the other folds")  # fmt: skip
        log_experiment("experiments.csv", args.owner, args.log_as, nested, notes)


if __name__ == "__main__":
    main()
