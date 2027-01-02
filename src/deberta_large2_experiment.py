"""Experiment: where the second large DeBERTa (train_deberta_pool_large2.ipynb) goes in the blend.

    python -m src.deberta_large2_experiment

Needs oof/deberta_pool_large2.npy, the probs_deberta_pool_large2.npy that
notebook saved (train.csv scored by a model trained on the pool alone), the
two files src/tfidf_samples_experiment.py needs, and what
src/kimi_step_experiment.py needs.

The blend is the 0.649 one with the two saved TF-IDF samples averaged
(src/tfidf_samples_experiment.py), GLM step and centring at 0.5. Every
combination of weights for the new large DeBERTa, the old one and the
base-size one is scored, and the winner is checked honestly: the weights are
picked on 4 folds and scored on the 5th.

Result (2027-01-02): alone the new one scores 0.5917 against 0.5583, and the
two name the same model for 72% of the passages. In the blend it gains
nothing: added on top it lowers the score (0.7128 at 0.5, 0.7058 at 1), in
place of the old one at 0.5 it scores 0.7217 against 0.7169 but is better in
only 2 of 5 folds, and with the weights picked on the other folds the score
is 0.7135, below the blend as it is. The blend stays unchanged.
"""

import argparse
import itertools
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score

from src.data import load_train, make_folds
from src.evaluate import fold_scores
from src.glm_prefix_experiment import load_tables
from src.kimi_step_experiment import ALPHA, EXTRA_MEMBERS, blend_before_kimi
from src.offset_experiment import LARGE_BLEND, log_softmax
from src.prompts import centre_within_groups, cluster_prompts
from src.train import report

EPS = 1e-12
LARGE2, LARGE, BIG = (0, 0.5, 1, 1.5), (0, 0.5, 1), (0, 0.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--oof-dir", default="oof")
    args = parser.parse_args()

    df = load_train(args.data_dir)
    y, folds = df["label"].to_numpy(), make_folds(df)
    tables = load_tables(df["id"].astype(str).tolist())
    groups = cluster_prompts(df["text"].to_numpy(), threshold=0.90)
    predict = lambda log_probs: centre_within_groups(log_softmax(log_probs), groups, ALPHA).argmax(axis=1)  # noqa: E731

    fit_dir = Path(args.data_dir) / "pool_fit"
    samples = [np.load(fit_dir / f"probs_pool_8000{kind}_heldout.npy") for kind in ("", "_w")]
    tfidf = np.exp(log_softmax(sum(0.5 * np.log(sample + EPS) for sample in samples)))
    for name in ("deberta_pool_large", "deberta_pool_large2"):
        alone = np.load(f"{args.oof_dir}/{name}.npy")
        print(f"{name} alone: {balanced_accuracy_score(y, alone.argmax(axis=1)):.4f}")
    both = [np.load(f"{args.oof_dir}/{name}.npy").argmax(axis=1) for name in ("deberta_pool_large", "deberta_pool_large2")]
    print(f"the two agree on {(both[0] == both[1]).mean():.1%} of the passages")

    grid = {}
    for large2, large, big in itertools.product(LARGE2, LARGE, BIG):
        members = {**LARGE_BLEND, **EXTRA_MEMBERS, "deberta_pool_large": large, "deberta_pool_big": big,
                   "deberta_pool_large2": large2}  # fmt: skip
        _, after = blend_before_kimi(y, folds, tables, args.oof_dir, members, {"pool_8000_tfidf": tfidf})
        grid[(large2, large, big)] = fold_scores(y, predict(after), folds)

    current = grid[(0, 1, 0.5)]
    report("the blend now (new large 0, old large 1, base-size 0.5)", current)
    for key, scores in sorted(grid.items(), key=lambda item: -item[1].mean()):
        print(f"new large {key[0]:<3} old large {key[1]:<3} base-size {key[2]:<3}: {scores.mean():.4f} "
              f"(std {scores.std():.4f}), better than now in {(scores > current).sum()} of 5 folds")  # fmt: skip

    nested = np.array([grid[max(grid, key=lambda key: np.delete(grid[key], i).mean())][i] for i in range(len(current))])
    report("weights picked on the other folds", nested)


if __name__ == "__main__":
    main()
