"""Experiment: a Kimi-K3 likelihood step for the passages the blend thinks may be kimi-k3's.

    python -m src.kimi_step_experiment [--write]

Needs, in data/oak/, tokens_kimi_k3.parquet from Oak's published scores of
train.csv (https://www.kaggle.com/datasets/droak12/ntl-four-model-likelihoods,
CC BY 4.0), and in data/padilla/ the GLM-5.3 "user" features the GLM step
already uses (src/glm_prefix_experiment.py).

A logistic regression "is this passage kimi-k3's" is fitted on four folds of
train.csv and scores the fifth, on the Kimi-K3 features, the GLM-5.3 features
and their differences (src/models/kimi_model.py). Its decision value times a
weight is added to the kimi-k3 log-probability of the passages the blend
finds most kimi-like, after the GLM step and before the prompt centring, and
the result is scored: per C, weight and share of passages, and with C and
weight picked on the other four folds. The blend is the one behind the 0.649
submission. --write fits the classifier on all of train.csv and stores it in
src/models/kimi_member.json, by default for 20% of the passages (about one
pass of the Kimi reader on the hidden test) at C 0.1 and weight 2. The score
keeps rising up to weight 3 (0.726 against 0.722), but the kimi-k3
predictions get less precise (0.92 at weight 2, 0.87 at 3), and local gains
of this size have not carried over to the public leaderboard in full, so the
stored step stays at 2.
"""

import argparse
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import load_train, make_folds
from src.evaluate import fold_scores
from src.features.kimi import train_features
from src.glm_experiment import cross_validate
from src.glm_prefix_experiment import FRACTION, load_tables
from src.models.glm_model import GLM_LABELS, RUNS, run_features
from src.models.kimi_model import KIMI, MEMBER, REFERENCE, StoredHead, kimi_matrix
from src.offset_experiment import LARGE_BLEND, log_softmax
from src.prompts import centre_within_groups, cluster_prompts
from src.train import report

EPS = 1e-12
# the members of the 0.649 blend that join the large-DeBERTa blend, and the GLM step's settings there
EXTRA_MEMBERS = {"qwen8b_lora_tuned": 1.0, "qwen8b_group_pool": 1.0}
GLM_C, GLM_WEIGHT, ALPHA = 0.03, 2.0, 0.5
C_VALUES = (0.03, 0.1, 0.3, 1.0)
WEIGHTS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
FRACTIONS = (0.15, 0.2, 0.25)  # 0.25 of 4,000 test passages is about one pass of the Kimi reader


def blend_before_kimi(y, folds, tables, oof_dir="oof", members=None, probs=None):
    """Log-probabilities of the 0.649 blend before the GLM step, and after it. `members`
    (name -> weight) replaces the blend's members; `probs` (name -> array) replaces a
    member's stored out-of-fold probabilities."""
    members = {**LARGE_BLEND, **EXTRA_MEMBERS} if members is None else members
    load = lambda name: (probs or {}).get(name, None)  # noqa: E731
    base = log_softmax(sum(w * np.log((np.load(f"{oof_dir}/{name}.npy") if load(name) is None else load(name)) + EPS)
                           for name, w in members.items() if w))  # fmt: skip
    chosen = np.argsort(-np.exp(base[:, GLM_LABELS]).sum(axis=1), kind="stable")[: int(round(FRACTION * len(base)))]
    X = run_features({run: tables[run] for run in RUNS})
    complete = X.notna().all(axis=1).to_numpy()
    rows = chosen[complete[chosen]]
    glm = np.full(base.shape, 1.0 / base.shape[1])
    glm[complete] = cross_validate(X.to_numpy()[complete], y[complete], folds[complete], GLM_C)
    after = base.copy()
    after[rows] += GLM_WEIGHT * np.log(glm[rows] + EPS)
    return base, log_softmax(after)


def head_oof(X, y, folds, C):
    """Out-of-fold decision values of the kimi-k3 head (NaN where a feature is missing)."""
    values, complete = X.to_numpy(), X.notna().all(axis=1).to_numpy()
    decision = np.full(len(y), np.nan)
    for fold in np.unique(folds):
        train, valid = complete & (folds != fold), complete & (folds == fold)
        model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))
        decision[valid] = model.fit(values[train], y[train] == KIMI).decision_function(values[valid])
    return decision


def fit_head(X, y, C):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))
    model.fit(X.to_numpy(), y == KIMI)
    scaler, lr = model.named_steps["standardscaler"], model.named_steps["logisticregression"]
    spec = {"columns": list(X.columns), "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
            "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])}  # fmt: skip
    assert np.abs(StoredHead(spec).decision(X) - model.decision_function(X.to_numpy())).max() < 1e-9
    return spec


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--write", action="store_true", help=f"store the classifier in {MEMBER.name}")
    parser.add_argument("--fraction", type=float, default=0.2, help="share of passages the stored step scores")
    parser.add_argument("--C", type=float, default=0.1, help="C of the stored classifier")
    parser.add_argument("--weight", type=float, default=2.0, help="weight of the stored step")
    args = parser.parse_args()

    df = load_train(args.data_dir)
    y, folds = df["label"].to_numpy(), make_folds(df)
    ids = df["id"].astype(str).tolist()
    tables = load_tables(ids)
    kimi = train_features(f"{args.data_dir}/oak/tokens_kimi_k3.parquet", df.set_index(df["id"].astype(str))["text"])
    reference = tables[REFERENCE]
    X = kimi_matrix(kimi, reference)
    complete = X.notna().all(axis=1).to_numpy()
    print(f"{complete.sum()} of {len(y)} passages with every feature, {X.shape[1]} features")

    groups = cluster_prompts(df["text"].to_numpy(), threshold=0.90)
    before_glm, before = blend_before_kimi(y, folds, tables)
    predict = lambda log_probs: centre_within_groups(log_softmax(log_probs), groups, ALPHA).argmax(axis=1)  # noqa: E731
    start = predict(before)
    start_scores = fold_scores(y, start, folds)
    report("the 0.649 blend, no Kimi step", start_scores)
    print(f"  kimi-k3 recall {(start[y == KIMI] == KIMI).mean():.2f}, precision {(y[start == KIMI] == KIMI).mean():.2f}")
    order = np.argsort(-before_glm[:, KIMI], kind="stable")  # the gate: before the GLM step, as on Kaggle

    for name, columns in (("Kimi features alone", [c for c in X.columns if c.startswith("kimi:")]), ("with GLM-5.3 as the reference", list(X.columns))):
        aucs = [roc_auc_score(y[complete] == KIMI, head_oof(X[columns], y, folds, C)[complete]) for C in C_VALUES]
        print(f"AUC of the kimi-k3 head, {name}: " + ", ".join(f"C={C}: {auc:.3f}" for C, auc in zip(C_VALUES, aucs)))

    decisions = {C: head_oof(X, y, folds, C) for C in C_VALUES}
    grids = {}
    for fraction in FRACTIONS:
        gate = order[: int(round(fraction * len(y)))]
        rows = gate[complete[gate]]
        print(f"\ntop {fraction:.0%} by kimi-k3 probability: {(y[gate] == KIMI).sum()} of {(y == KIMI).sum()} kimi-k3 passages")
        grid = {}
        for C in C_VALUES:
            for weight in WEIGHTS:
                log_probs = before.copy()
                log_probs[rows, KIMI] += weight * decisions[C][rows]
                predicted = predict(log_probs)
                grid[(C, weight)] = scores = fold_scores(y, predicted, folds)
                print(f"  C={C:<4} weight {weight}: {scores.mean():.4f} ({(scores > start_scores).sum()}/5 folds better)  "
                      f"kimi-k3 recall {(predicted[y == KIMI] == KIMI).mean():.2f} "
                      f"precision {(y[predicted == KIMI] == KIMI).mean():.2f}")  # fmt: skip
        best = max(grid, key=lambda key: grid[key].mean())
        nested = np.array([grid[max(grid, key=lambda key: np.delete(grid[key], i).mean())][i] for i in range(len(start_scores))])
        report(f"  best on all folds (C={best[0]}, weight={best[1]})", grid[best])
        report("  C and weight picked on the other folds", nested)
        grids[fraction] = grid

    if args.write:
        scores = grids[args.fraction][(args.C, args.weight)]
        spec = {"fraction": args.fraction, "C": args.C, "weight": args.weight, "cv_mean": float(scores.mean()),
                "cv_folds": [round(float(score), 4) for score in scores],
                **fit_head(X[complete], y[complete], args.C)}  # fmt: skip
        MEMBER.write_text(json.dumps(spec))
        print(f"\nwrote {MEMBER} (fraction {args.fraction}, C={args.C}, weight={args.weight}: {scores.mean():.4f})")


if __name__ == "__main__":
    main()
