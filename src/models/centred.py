"""Centre the test predictions within prompt groups, using no labels.

The hidden test set has no prompt ids, but passages answering one prompt
share topic words, so src.prompts.cluster_prompts can group them. Inside a
group, src.prompts.centre_within_groups subtracts a quarter of the group's
mean log-probability from every passage: what the prompt does to all the
scores cancels, and what sets one passage apart from the others stays.

The idea of a prompt-centred view comes from the public notebook
areebbb/0-735-the-model-lineup ("prompt-centred twin"); the grouping and
centring here are our own.

On train.csv, with groups found by clustering, alpha=0.25 lifts the 0.628
blend from 0.677 to 0.693. When only 3, 5 or 9 passages of each prompt are
kept (the test is not a full grid like train.csv), it still adds 0.009 to
0.015, and 0.25 was the safest alpha across those sizes. Larger alphas gain
more on large groups and lose on groups of two. It assumes a prompt's
passages come from different models, as in train.csv; the label-free
balancing step, which also assumes something about the test, kept only
0.002 of its 0.021 on the public board.
"""

import numpy as np

from src.prompts import centre_within_groups, cluster_prompts

EPS = 1e-12


class PromptCentred:
    def __init__(self, build_base, alpha=0.25, threshold=0.90):
        self.build_base = build_base
        self.alpha = alpha
        self.threshold = threshold

    def fit(self, texts, y):
        self.base_ = self.build_base().fit(texts, y)
        self.classes_ = self.base_.classes_
        return self

    def predict_proba(self, texts):
        log_probs = np.log(self.base_.predict_proba(texts) + EPS)
        groups = cluster_prompts(texts, threshold=self.threshold)
        sizes = np.bincount(groups)
        print(f"centring: {len(sizes)} prompt groups, median group of a passage {np.median(sizes[groups]):.0f}, "
              f"{(sizes == 1).sum()} passages alone", flush=True)  # fmt: skip
        logits = centre_within_groups(log_probs, groups, self.alpha)
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        return probs / probs.sum(axis=1, keepdims=True)

    def predict(self, texts):
        return self.classes_[self.predict_proba(texts).argmax(axis=1)]
