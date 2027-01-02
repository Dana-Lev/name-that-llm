"""The GLM step, then a Kimi-K3 step for the passages the blend thinks may be kimi-k3's.

A passage's likelihood under Kimi-K3 barely says whether Kimi-K3 wrote it
(AUC 0.74 on train.csv). Compared with the same passage's likelihood under
GLM-5.3 it says a lot (0.93): a passage that is easy for every model is
simply an easy passage, and the second model takes that part out. So the
Kimi step reuses the GLM step's GLM-5.3 run ("user" prefix) as its reference
and scores it on a few more passages.

After the blend, the passages with the most kimi-k3 probability are scored
under Kimi-K3 (src/features/kimi.py). A classifier fitted offline on train.csv
(src/kimi_step_experiment.py, stored in kimi_member.json) answers "is this
kimi-k3's" from the Kimi features, the GLM-5.3 features and their
differences, and its decision value times a weight is added to those
passages' kimi-k3 log-probability.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import LABELS
from src.models.glm_model import (
    COST, EPS, GLM_LABELS, RUNS, STARTED, TwoPrefixGLMBlend, affordable_runs, run_features, run_key, run_rows,
)  # fmt: skip

KIMI = LABELS.index("kimi-k3")
REFERENCE = ("glm53", "user")  # the GLM run the Kimi features are compared with
MEMBER = Path(__file__).with_name("kimi_member.json")


def kimi_matrix(kimi, reference):
    """Kimi features, reference features and Kimi minus reference, for tables indexed alike."""
    common = [column for column in kimi.columns if column in reference.columns]
    parts = [kimi.add_prefix("kimi:"), reference.add_prefix("ref:"), (kimi[common] - reference[common]).add_prefix("diff:")]
    return pd.concat(parts, axis=1)


class StoredHead:
    """A standardise-then-logistic-regression "is it kimi-k3" fitted offline, from its numbers."""

    def __init__(self, spec):
        self.columns = spec["columns"]
        self.mean, self.scale = np.asarray(spec["mean"]), np.asarray(spec["scale"])
        self.coef, self.intercept = np.asarray(spec["coef"]), float(spec["intercept"])

    def decision(self, X):
        return ((X[self.columns].to_numpy(dtype=float) - self.mean) / self.scale) @ self.coef + self.intercept


class GLMKimiBlend(TwoPrefixGLMBlend):
    """TwoPrefixGLMBlend with at most `max_runs` GLM runs, then the Kimi step.

    A pass of the Kimi reader takes as long as reading its 1.19 TB of
    weights, and the sessions differ 20-fold in that: 0.04 GB/s on our GPU
    sessions (7.5 hours a pass), 0.85 on a CPU session. So the read speed is
    measured first, for 20 seconds. If a pass would take more than
    `kimi_max_s`, Kimi is left out and every GLM run gets its time back;
    otherwise the pass's time, and at least `kimi_reserve_s`, is kept back
    from the GLM step. If Kimi fails or runs out of time, the predictions
    after the GLM step stand.
    """

    def __init__(self, build_base, fraction=0.3, hours=8.0, margin_s=1800, max_runs=3, kimi_reserve_s=3600,
                 kimi_max_s=7200, kimi_member=MEMBER):  # fmt: skip
        super().__init__(build_base, fraction=fraction, hours=hours, margin_s=margin_s)
        self.max_runs = max_runs
        self.kimi_reserve_s = kimi_reserve_s
        self.kimi_max_s = kimi_max_s
        self.kimi_spec = json.loads(Path(kimi_member).read_text())

    def kimi_pass_seconds(self):
        """Seconds one Kimi pass would take in this session, or None if that is too long."""
        from src.features import kimi

        try:
            speed = kimi.read_speed()
        except Exception as error:
            print(f"Kimi: read speed not measured ({error!r}); left out", flush=True)
            return None
        seconds = kimi.pass_seconds(speed)
        kept = seconds <= self.kimi_max_s
        print(f"Kimi: the weights read at {speed:.2f} GB/s, a pass would take {seconds / 3600:.1f} h; "
              + ("kept" if kept else "left out, and its time goes to the GLM step"), flush=True)  # fmt: skip
        return seconds if kept else None

    def left(self):
        return self.hours * 3600 - (time.time() - STARTED)

    def predict_proba(self, texts):
        from src.features.glm import score

        texts = list(texts)
        probs = self.base_.predict_proba(texts)
        log_probs = np.log(probs + EPS)

        order = np.argsort(-probs[:, GLM_LABELS].sum(axis=1), kind="stable")
        wanted = max(1, int(round(self.fraction * len(texts))))
        pass_s = self.kimi_pass_seconds()
        reserve = max(self.kimi_reserve_s, 1.1 * pass_s) if pass_s else 0
        max_runs = self.max_runs if pass_s else len(RUNS)
        kimi_wanted = max(1, int(round(self.kimi_spec["fraction"] * len(texts)))) if pass_s else 0
        kimi_rows = np.argsort(-probs[:, KIMI], kind="stable")[:kimi_wanted]
        # the reference run also scores the Kimi passages the GLM step would not
        extra = [i for i in kimi_rows if i not in set(order[:wanted])]
        extra_s = COST[REFERENCE[0]][1] * run_rows([texts[i] for i in extra], REFERENCE[1]).sum()
        seconds = self.left() - self.margin_s - reserve - extra_s
        ranked = [texts[i] for i in order]
        for k in range(min(max_runs, len(RUNS)), 0, -1):
            runs, count = RUNS[:k], min(wanted, affordable_runs(ranked, RUNS[:k], seconds))
            if count >= wanted // 2:
                break
        print(f"GLM: scoring {count} of {len(texts)} passages, runs {run_key(runs)}; "
              f"{len(extra)} more for the Kimi reference ({self.left() / 3600:.1f} h left)", flush=True)  # fmt: skip
        chosen = order[:count]
        ids = [str(i) for i in chosen]

        tables, reference = {}, None
        for model, variant in runs if count else ():
            rows = [*chosen, *extra] if (model, variant) == REFERENCE else list(chosen)
            budget = self.left() - self.margin_s / 2 - reserve
            if budget <= 0:  # a budget of 0 would mean no limit
                print(f"GLM: no time left for {model}/{variant}; using the runs that finished", flush=True)
                break
            try:
                table = score([texts[i] for i in rows], model, "glm_test", ids=[str(i) for i in rows],
                              budget_s=budget, variant=variant)  # fmt: skip
            except Exception as error:
                print(f"GLM: {model}/{variant} failed ({error!r}); using the runs that finished", flush=True)
                break
            tables[(model, variant)] = table.reindex(ids)
            if (model, variant) == REFERENCE:
                reference = table
        key = run_key(tables)
        if key in self.classifiers_:
            X = run_features(tables)
            complete = X.notna().all(axis=1).to_numpy()
            glm = self.classifiers_[key].predict_proba(X[complete])
            log_probs[chosen[complete]] += self.weights_[key] * np.log(glm + EPS)
            print(f"GLM: added {key} at weight {self.weights_[key]} to {complete.sum()} passages", flush=True)
        else:
            print("GLM: no usable run; the blend's predictions stand", flush=True)

        if pass_s and reference is not None:
            try:
                log_probs = self.kimi_step(texts, log_probs, kimi_rows, reference, pass_s)
            except Exception as error:
                print(f"Kimi: failed ({error!r}); the predictions after the GLM step stand", flush=True)
        elif pass_s:
            print("Kimi: no reference run; skipped", flush=True)
        log_probs -= log_probs.max(axis=1, keepdims=True)
        out = np.exp(log_probs)
        return out / out.sum(axis=1, keepdims=True)

    def kimi_step(self, texts, log_probs, kimi_rows, reference, pass_s):
        from src.features.kimi import score

        rows = [i for i in kimi_rows if str(i) in reference.index]  # most kimi-like first
        budget = self.left() - self.margin_s / 2
        print(f"Kimi: scoring {len(rows)} passages ({budget / 3600:.1f} h left for it)", flush=True)
        if not rows or budget <= 0:
            return log_probs
        ids = [str(i) for i in rows]
        kimi = score([texts[i] for i in rows], "kimi_test", ids=ids, budget_s=budget, pass_s=int(pass_s)).reindex(ids)
        X = kimi_matrix(kimi, reference.reindex(ids))
        head = StoredHead(self.kimi_spec)
        complete = X[head.columns].notna().all(axis=1).to_numpy()
        done = np.array(rows, dtype=int)[complete]
        log_probs = log_probs.copy()
        log_probs[done, KIMI] += self.kimi_spec["weight"] * head.decision(X[complete])
        print(f"Kimi: added the kimi-k3 head at weight {self.kimi_spec['weight']} to {len(done)} passages", flush=True)
        return log_probs
