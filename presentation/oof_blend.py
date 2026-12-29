"""Rebuild our best submitted blend from the saved out-of-fold predictions in oof/.

Nothing here trains a neural model. Every file in oof/ holds, for each of the
2,699 passages of train.csv, the 18 probabilities a model gave it WITHOUT having
seen that passage's prompt in training. Adding those up the way the Kaggle
notebook does gives the same local scores as experiments.csv, in seconds.

The four steps, in the order they were added to the project:

    1. blend       add the members' log-probabilities, each times its weight
    2. GLM step    for the 30% of passages that look most like a GLM model,
                   add the likelihood the two GLM models give the passage
    3. centring    inside each prompt group, subtract half the group's mean
    4. group reader  one more member, which reads a prompt's passages together

Used by demo.py and make_figures.py. Run from the repo root.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import LABELS, load_train, make_folds  # noqa: E402
from src.evaluate import fold_scores  # noqa: E402
from src.glm_experiment import cross_validate as cross_validate_glm  # noqa: E402
from src.glm_prefix_experiment import load_tables  # noqa: E402
from src.models.glm_model import GLM_LABELS, RUNS, run_features  # noqa: E402
from src.prompts import centre_within_groups, cluster_prompts  # noqa: E402

EPS = 1e-12
CACHE = Path(__file__).with_name("cache")

# Member -> weight, as in build_pool_qwen8b_large_blend (src/models/__init__.py).
MEMBERS = {
    "pool_8000_tfidf": 1.0,     # TF-IDF + logistic regression, trained on the open pool
    "style_logreg": 0.5,        # 48 hand-made style features
    "deberta_pool_large": 1.0,  # DeBERTa-v3-large fine-tuned on the open pool
    "deberta_pool_big": 0.5,    # DeBERTa-v3-base fine-tuned on the open pool
    "qwen4b_L9": 0.5,           # frozen Qwen 3 4B, one early layer, logistic regression
    "qwen8b_lora_tuned": 1.0,   # Qwen 3 8B with LoRA, pool then train.csv
}
GROUP_READER = {"qwen8b_group_pool": 1.0}

GLM_FRACTION = 0.3  # share of passages the GLM step looks at
GLM_WEIGHT = 2.0    # weight of the GLM classifier's log-probabilities
GLM_C = 0.03        # its regularisation, from src/models/glm_prefix_member.json
ALPHA = 0.5         # centring strength of the submitted blend


def log_softmax(scores):
    scores = scores - scores.max(axis=1, keepdims=True)
    return scores - np.log(np.exp(scores).sum(axis=1, keepdims=True))


def load():
    """train.csv with labels, the true label ids and the 5 prompt-grouped folds."""
    df = load_train(ROOT / "data")
    return df, df["label"].to_numpy(), make_folds(df)


def member(name):
    return np.load(ROOT / "oof" / f"{name}.npy")


def blend(members):
    """Step 1: weighted sum of log-probabilities."""
    return log_softmax(sum(w * np.log(member(name) + EPS) for name, w in members.items()))


def glm_probs(df, y, folds):
    """The GLM classifier's out-of-fold probabilities for every passage.

    Its inputs are likelihood features: how probable GLM-5.3 and GLM-5.3-Flash
    find each passage, under two prompt prefixes. They were computed on Kaggle
    (oof/glm, data/padilla); only a small logistic regression is fitted here.
    """
    tables = load_tables(df["id"].astype(str).tolist(), padilla=ROOT / "data/padilla", ours=ROOT / "oof/glm")
    X = run_features({run: tables[run] for run in RUNS})
    complete = X.notna().all(axis=1).to_numpy()
    probs = np.full((len(y), len(LABELS)), 1.0 / len(LABELS))
    probs[complete] = cross_validate_glm(X.to_numpy()[complete], y[complete], folds[complete], GLM_C)
    return probs, complete


def glm_step(log_probs, glm, complete):
    """Step 2: add the GLM classifier where the blend sees the most GLM probability."""
    mass = np.exp(log_probs[:, GLM_LABELS]).sum(axis=1)
    chosen = np.argsort(-mass, kind="stable")[: int(round(GLM_FRACTION * len(log_probs)))]
    rows = chosen[complete[chosen]]
    out = log_probs.copy()
    out[rows] += GLM_WEIGHT * np.log(glm[rows] + EPS)
    return out


def prompt_groups(df):
    """Group the passages by prompt from their words alone (prompt_id is not used).

    Clustering 2,699 passages takes about a minute, so the result is cached.
    """
    path = CACHE / "prompt_groups.npy"
    if path.exists():
        groups = np.load(path)
        if len(groups) == len(df):
            return groups
    groups = cluster_prompts(df["text"])
    CACHE.mkdir(exist_ok=True)
    np.save(path, groups)
    return groups


def centre(log_probs, groups, alpha=ALPHA):
    """Step 3: subtract alpha x the group's mean log-probability."""
    return centre_within_groups(log_probs, groups, alpha)


def score(y, log_probs, folds):
    """Balanced accuracy of each fold; the project reports the mean."""
    return fold_scores(y, log_probs.argmax(axis=1), folds)


def recall_per_model(y, predicted):
    return np.array([(predicted[y == k] == k).mean() for k in range(len(LABELS))])


def ladder():
    """Every step of the blend, scored. Returns (rows, final log-probs, df, y, folds)."""
    df, y, folds = load()
    glm, complete = glm_probs(df, y, folds)
    groups = prompt_groups(df)

    base = blend(MEMBERS)
    with_glm = glm_step(base, glm, complete)
    centred = centre(with_glm, groups)
    final = centre(glm_step(blend({**MEMBERS, **GROUP_READER}), glm, complete), groups)

    rows = [
        ("TF-IDF on train.csv (the baseline)", np.log(member("tfidf_logreg") + EPS)),
        ("TF-IDF on the open pool", np.log(member("pool_8000_tfidf") + EPS)),
        ("blend of 6 models", base),
        ("+ GLM step", with_glm),
        ("+ centring within a prompt", centred),
        ("+ group reader", final),
    ]
    return [(name, score(y, lp, folds)) for name, lp in rows], final, df, y, folds
