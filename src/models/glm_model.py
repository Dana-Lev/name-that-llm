"""A blend, then the likelihood under the GLM models for the passages it thinks may be GLM's.

Scoring a passage under both GLM models costs about 0.03 s per token on
Kaggle's T4 x2, plus about 53 minutes of reading the weights per run, so all
~4,000 test passages would take about 6.5 hours. Instead the blend runs
first, and only the passages to which it gives the most glm-5.3 plus
glm-5.3-flash probability are scored: at most `fraction` of them, fewer if
the time left would not cover them. On train.csv the top 30% hold 96% of the
real GLM passages, and adding the GLM classifier's log-probabilities to those
at weight 1.5 lifts the blend from 0.592 to 0.626 (glm-5.3 recall 0.20 to
0.57, glm-5.3-flash 0.37 to 0.56).

The GLM classifier is a logistic regression on the likelihood features. It is
fitted on the train.csv features that train_glm_likelihood.ipynb saved
(glm_<model>_train.csv, attach that notebook's output), so train.csv is not
scored again. If the GLM run fails or runs out of time, the blend's own
predictions stand.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import LABELS, find_data_dir, load_train

STARTED = time.time()  # about when the notebook started: src.models is imported first thing
EPS = 1e-12
GLM_LABELS = [LABELS.index("glm-5.3"), LABELS.index("glm-5.3-flash")]
# Seconds per run (reading the weights) and per token row. The per-row costs were measured on
# train.csv. The per-run costs come from a full submission run with 3 test passages
# (ntl-pool-glm-blend-qwen8b-14b-centred, 2026-12-22): Flash took 2,054 s and GLM-5.3 4,403 s the
# first time. The estimates used until then, 1,350 and 1,820, were 2 hours short over four runs.
COST = {"glm53_flash": (2050.0, 0.0113), "glm53": (4400.0, 0.0199)}
# seconds per run when the same model runs a second time (1,866 s and 3,193 s in that run)
REPEAT = {"glm53_flash": 1870.0, "glm53": 3200.0}


def fixed_cost(models):
    """Seconds the runs of `models` (in order) spend reading weights: a model's later runs are faster."""
    seen, total = set(), 0.0
    for model in models:
        total += REPEAT[model] if model in seen else COST[model][0]
        seen.add(model)
    return total


def find_glm_train(model, root="/kaggle/input"):
    """The train.csv features of `model` saved by train_glm_likelihood.ipynb."""
    hits = sorted(Path(root).rglob(f"glm_{model}_train.csv"))
    if not hits:
        raise FileNotFoundError(
            f"no glm_{model}_train.csv under {root}: attach the output of ntl-train-glm-likelihood"
        )
    return hits[0]


def token_rows(texts):
    """Rows ntl-segrun will process per passage: the prompt prefix plus about 1.3 tokens per word."""
    words = np.array([len(str(text).split()) for text in texts])
    return 13 + np.minimum(320, np.ceil(1.35 * words))


def affordable(rows, models, seconds):
    """How many of the passages (in the given order) all `models` can score in `seconds`."""
    fixed = fixed_cost(models)
    per_row = sum(COST[m][1] for m in models)
    if seconds <= fixed:
        return 0
    return int(np.searchsorted(np.cumsum(rows) * per_row, seconds - fixed, side="right"))


class GatedGLMBlend:
    def __init__(self, build_base, weight=1.5, fraction=0.3, C=0.1, hours=8.0, margin_s=1800):
        self.build_base = build_base
        self.weight = weight
        self.fraction = fraction
        self.C = C
        self.hours = hours  # Kaggle stops a submission at 9 hours
        self.margin_s = margin_s

    def fit(self, texts, y):
        from src.features.glm import SEGMENTS
        from src.glm_experiment import feature_matrix

        self.base_ = self.build_base().fit(texts, y)
        self.classes_ = self.base_.classes_
        train = load_train(find_data_dir())
        assert list(train["text"]) == list(texts), "the GLM features are those of train.csv, in its order"
        ids = train["id"].astype(str)
        tables = {m: pd.read_csv(find_glm_train(m), dtype={"id": str}).set_index("id").reindex(ids)
                  for m in SEGMENTS}  # fmt: skip
        # one classifier on both models, and one on Flash alone in case GLM-5.3 does not finish
        self.classifiers_ = {}
        for models in (tuple(SEGMENTS), ("glm53_flash",)):
            X = feature_matrix({m: tables[m] for m in models})
            classifier = make_pipeline(
                StandardScaler(), LogisticRegression(C=self.C, max_iter=3000, class_weight="balanced")
            )
            classifier.fit(X.to_numpy(), np.asarray(y))
            assert np.array_equal(classifier.classes_, self.classes_)
            self.classifiers_[models] = (classifier, list(X.columns))
        return self

    def predict_proba(self, texts):
        from src.features.glm import SEGMENTS, score
        from src.glm_experiment import feature_matrix

        texts = list(texts)
        probs = self.base_.predict_proba(texts)
        log_probs = np.log(probs + EPS)

        mass = probs[:, GLM_LABELS].sum(axis=1)
        order = np.argsort(-mass, kind="stable")
        wanted = max(1, int(round(self.fraction * len(texts))))
        rows = token_rows([texts[i] for i in order])
        seconds = self.hours * 3600 - (time.time() - STARTED) - self.margin_s
        count = min(wanted, affordable(rows, tuple(SEGMENTS), seconds))
        models = tuple(SEGMENTS)
        if count == 0:
            count, models = min(wanted, affordable(rows, ("glm53_flash",), seconds)), ("glm53_flash",)
        print(f"GLM: scoring {count} of {len(texts)} passages under {models} "
              f"({seconds / 3600:.1f} h left)", flush=True)  # fmt: skip
        if count == 0:
            return probs
        chosen = order[:count]
        ids = [str(i) for i in chosen]

        tables = {}
        for model in models:
            budget = self.hours * 3600 - (time.time() - STARTED) - self.margin_s / 2
            try:
                tables[model] = score([texts[i] for i in chosen], model, "glm_test", ids=ids,
                                      budget_s=budget).reindex(ids)  # fmt: skip
            except Exception as error:
                print(f"GLM: {model} failed ({error!r}); using what finished", flush=True)
                break
        key = tuple(m for m in models if m in tables)
        if key not in self.classifiers_:
            print("GLM: no usable run; the blend's predictions stand", flush=True)
            return probs
        classifier, columns = self.classifiers_[key]
        X = feature_matrix({m: tables[m] for m in key})[columns]
        complete = X.notna().all(axis=1).to_numpy()
        rows_done = chosen[complete]
        glm = classifier.predict_proba(X.to_numpy()[complete])
        log_probs[rows_done] += self.weight * np.log(glm + EPS)
        print(f"GLM: added to {len(rows_done)} passages", flush=True)
        log_probs -= log_probs.max(axis=1, keepdims=True)
        out = np.exp(log_probs)
        return out / out.sum(axis=1, keepdims=True)

    def predict(self, texts):
        return self.classes_[self.predict_proba(texts).argmax(axis=1)]


# The two-prefix GLM step (src/glm_prefix_experiment.py). Runs in this order, so
# that a run cut short by time still leaves the most useful ones done.
RUNS = (("glm53_flash", "user"), ("glm53", "user"), ("glm53_flash", "chat"), ("glm53", "chat"))
MEMBER = Path(__file__).with_name("glm_prefix_member.json")


def run_key(runs):
    return ",".join(f"{model}/{variant}" for model, variant in runs)


def run_features(tables):
    """Features of {(model, variant): table}: per prefix variant, each model's
    features and Flash minus GLM-5.3, named "<variant>:<model>:<feature>"."""
    from src.glm_experiment import feature_matrix

    parts = []
    for variant in dict.fromkeys(variant for _, variant in tables):
        same = {model: table for (model, v), table in tables.items() if v == variant}
        parts.append(feature_matrix(same).add_prefix(f"{variant}:"))
    return pd.concat(parts, axis=1)


def run_rows(texts, variant):
    """Token rows of each passage for one prefix variant (see token_rows)."""
    words = np.array([len(str(text).split()) for text in texts])
    if variant == "chat":
        return 13 + np.minimum(320, np.ceil(1.35 * words))
    return 30 + np.minimum(160, np.ceil(1.35 * words))  # the user turn adds about 17 tokens


def affordable_runs(texts, runs, seconds):
    """How many of the passages (in the given order) all `runs` can score in `seconds`."""
    fixed = fixed_cost(model for model, _ in runs)
    per_text = sum(COST[model][1] * run_rows(texts, variant) for model, variant in runs)
    if seconds <= fixed:
        return 0
    return int(np.searchsorted(np.cumsum(per_text), seconds - fixed, side="right"))


class StoredClassifier:
    """A standardise-then-multinomial-logistic-regression fitted offline, from its numbers."""

    def __init__(self, spec):
        self.columns = spec["columns"]
        self.mean, self.scale = np.asarray(spec["mean"]), np.asarray(spec["scale"])
        self.coef, self.intercept = np.asarray(spec["coef"]), np.asarray(spec["intercept"])

    def predict_proba(self, X):
        z = ((X[self.columns].to_numpy(dtype=float) - self.mean) / self.scale) @ self.coef.T + self.intercept
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(axis=1, keepdims=True)


class TwoPrefixGLMBlend(GatedGLMBlend):
    """GatedGLMBlend with the GLM models run under two prefixes, "user" and
    "chat" (src/features/glm.py), and classifiers fitted offline.

    The "user" train features come from Padilla's ntl-glm-prefix-ab runs,
    which no single Kaggle input holds, so src/glm_prefix_experiment.py fits
    the classifiers on train.csv here and stores their numbers in
    glm_prefix_member.json: one for every first k runs of RUNS, so that a
    run cut short still leaves a classifier for the ones that finished, each
    with its own C and weight. On train.csv, with C and weight picked on the
    other folds, all four runs lift the large-DeBERTa blend from 0.615 to
    0.661 (the "chat" runs alone: 0.649).
    """

    def __init__(self, build_base, fraction=0.3, hours=8.0, margin_s=1800, member=MEMBER):
        spec = json.loads(Path(member).read_text())
        super().__init__(build_base, weight=spec["weight"], fraction=fraction, hours=hours, margin_s=margin_s)
        self.spec = spec

    def fit(self, texts, y):
        self.base_ = self.build_base().fit(texts, y)
        self.classes_ = self.base_.classes_
        assert list(self.classes_) == self.spec["classes"], "the stored classifiers' classes differ"
        self.classifiers_ = {key: StoredClassifier(c) for key, c in self.spec["classifiers"].items()}
        self.weights_ = {key: c["weight"] for key, c in self.spec["classifiers"].items()}
        return self

    def predict_proba(self, texts):
        from src.features.glm import score

        texts = list(texts)
        probs = self.base_.predict_proba(texts)
        log_probs = np.log(probs + EPS)

        order = np.argsort(-probs[:, GLM_LABELS].sum(axis=1), kind="stable")
        wanted = max(1, int(round(self.fraction * len(texts))))
        ranked = [texts[i] for i in order]
        seconds = self.hours * 3600 - (time.time() - STARTED) - self.margin_s
        # all four runs if they cover at least half the passages wanted, else fewer runs
        for k in range(len(RUNS), 0, -1):
            runs, count = RUNS[:k], min(wanted, affordable_runs(ranked, RUNS[:k], seconds))
            if count >= wanted // 2:
                break
        print(f"GLM: scoring {count} of {len(texts)} passages, runs {run_key(runs)} "
              f"({seconds / 3600:.1f} h left)", flush=True)  # fmt: skip
        if count == 0:
            return probs
        chosen = order[:count]
        ids = [str(i) for i in chosen]

        tables = {}
        for model, variant in runs:
            budget = self.hours * 3600 - (time.time() - STARTED) - self.margin_s / 2
            try:
                tables[(model, variant)] = score([texts[i] for i in chosen], model, "glm_test", ids=ids,
                                                 budget_s=budget, variant=variant).reindex(ids)  # fmt: skip
            except Exception as error:
                print(f"GLM: {model}/{variant} failed ({error!r}); using the runs that finished", flush=True)
                break
        key = run_key(tables)
        if key not in self.classifiers_:
            print("GLM: no usable run; the blend's predictions stand", flush=True)
            return probs
        X = run_features(tables)
        complete = X.notna().all(axis=1).to_numpy()
        glm = self.classifiers_[key].predict_proba(X[complete])
        rows_done = chosen[complete]
        log_probs[rows_done] += self.weights_[key] * np.log(glm + EPS)
        print(f"GLM: added {key} at weight {self.weights_[key]} to {len(rows_done)} passages", flush=True)
        log_probs -= log_probs.max(axis=1, keepdims=True)
        out = np.exp(log_probs)
        return out / out.sum(axis=1, keepdims=True)
