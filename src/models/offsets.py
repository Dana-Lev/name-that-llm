"""Fixed per-model offsets that undo the blend's lean toward some models.

The GLM blend names some models far more often than others on train.csv,
which has 150 passages of each: gpt-5.6-luna 205 times, gemini-3.7-flash only
95. Balancing the test predictions themselves (src/models/balance.py) fixed
that on held-out folds (0.626 to 0.647) but barely moved the leaderboard
(0.606 to 0.608), most likely because the test set is not equal parts of each
model, so forcing equal predicted shares there hurts as much as it helps.

These offsets are learned once from the blend's out-of-fold predictions on
train.csv and then added unchanged to every test passage's log-probabilities,
whatever the test set's make-up. `fit_offsets` picks the offsets that
minimise the cross-entropy with every model weighted equally, matching the
balanced-accuracy metric. Fitted on 4 folds and applied to the 5th, they lift
the GLM blend from 0.626 to 0.641 (better in 4 of 5 folds); see
src/offset_experiment.py, which also prints the values below.
"""

import numpy as np

EPS = 1e-12

# Fitted on all of train.csv's out-of-fold GLM-blend predictions, in LABELS order.
GLM_BLEND_OFFSETS = [
    0.68, -1.038, 0.254, 0.461, 0.944, -5.124, -6.052, -3.021, -4.463,
    1.407, -2.192, 1.762, 6.557, 1.47, 2.0, 2.341, 1.804, 2.212,
]  # fmt: skip


def fit_offsets(log_probs, y):
    """Offsets b minimising the class-balanced cross-entropy of softmax(log_probs + b)."""
    from scipy.optimize import minimize

    k = log_probs.shape[1]
    weights = 1.0 / np.bincount(y, minlength=k)[y]
    weights /= weights.sum()
    rows = np.arange(len(y))

    def loss_and_gradient(b):
        z = log_probs + b
        z = z - z.max(axis=1, keepdims=True)
        log_total = np.log(np.exp(z).sum(axis=1))
        probs = np.exp(z - log_total[:, None])
        loss = -(weights * (z[rows, y] - log_total)).sum()
        gradient = (weights[:, None] * probs).sum(axis=0)
        np.subtract.at(gradient, y, weights)
        return loss, gradient

    b = minimize(loss_and_gradient, np.zeros(k), jac=True, method="L-BFGS-B").x
    return b - b.mean()


class Offset:
    """A model whose log-probabilities get a fixed offset per class."""

    def __init__(self, build_base, offsets):
        self.build_base = build_base
        self.offsets = np.asarray(offsets, dtype=float)

    def fit(self, texts, y):
        self.base_ = self.build_base().fit(texts, y)
        self.classes_ = self.base_.classes_
        assert len(self.classes_) == len(self.offsets)
        return self

    def predict_proba(self, texts):
        logits = np.log(self.base_.predict_proba(texts) + EPS) + self.offsets
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        return probs / probs.sum(axis=1, keepdims=True)

    def predict(self, texts):
        return self.classes_[self.predict_proba(texts).argmax(axis=1)]
