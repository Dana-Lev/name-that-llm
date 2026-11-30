"""Experiment: where DeBERTa-v3-large (train_deberta_pool_large.ipynb) goes in the GLM blend.

    python -m src.large_blend_experiment [--log-as pool_glm_large_blend --owner Dana]

Needs oof/deberta_pool_large.npy, the probs_deberta_pool_large.npy that
notebook saved. Tries weights 0-2 for the large DeBERTa and 0-1 for the two
base-size pool DeBERTas, each with the GLM step on top
(src.offset_experiment.glm_blend_oof), and checks the winner honestly: the
weights are picked on 4 folds and scored on the 5th.
"""

import argparse
import itertools

import numpy as np

from src.data import load_train, make_folds
from src.evaluate import fold_scores
from src.offset_experiment import BLEND, glm_blend_oof
from src.train import log_experiment, report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--owner", default="")
    parser.add_argument("--log-as", default=None, help="append the nested score to experiments.csv")
    args = parser.parse_args()

    df = load_train(args.data_dir)
    y = df["label"].to_numpy()
    folds = make_folds(df)
    fold_ids = list(np.unique(folds))

    grid = {}
    for large, long, big in itertools.product([0, 0.5, 1, 1.5, 2], [0, 0.5, 1], [0, 0.5, 1]):
        weights = {**BLEND, "deberta_pool_long": long, "deberta_pool_big": big, "deberta_pool_large": large}
        grid[(large, long, big)] = fold_scores(y, glm_blend_oof(blend=weights).argmax(axis=1), folds)

    current = grid[(0, 1, 1)]
    report("GLM blend now (large 0, long 1, big 1)", current)
    for key, scores in sorted(grid.items(), key=lambda item: -item[1].mean())[:6]:
        print(f"large {key[0]}, long {key[1]}, big {key[2]}: {scores.mean():.4f}, "
              f"better than now in {(scores > current).sum()} of 5 folds")  # fmt: skip

    nested = []
    for i, fold in enumerate(fold_ids):
        others = [j for j in range(len(fold_ids)) if j != i]
        best = max(grid, key=lambda key: grid[key][others].mean())
        nested.append(grid[best][i])
        print(f"fold {fold}: weights {best} picked on the other folds score {grid[best][i]:.4f}")
    nested = np.array(nested)
    report("weights picked on the other folds", nested)
    if args.log_as:
        notes = ("GLM blend with DeBERTa-v3-large=1 in place of deberta_pool_long, deberta_pool_big=0.5; "
                 "score with the weights picked on the other folds")  # fmt: skip
        log_experiment("experiments.csv", args.owner, args.log_as, nested, notes)


if __name__ == "__main__":
    main()
