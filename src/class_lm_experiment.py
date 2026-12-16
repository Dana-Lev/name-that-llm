"""Train the class-tagged language model on the open pool and score train.csv with it.

Run on Kaggle with GPU T4 x2, Qwen 3 4B and the open pool attached:

    from src.class_lm_experiment import main; main()

The LM learns from pool passages only, never from train.csv, so its scores
on all of train.csv are held out (the pool has no answers to train.csv's
prompts). Every train.csv passage is scored under all 18 tags, so a local
blend can test any use of them: all classes, the top few of the blend, or
only siblings within a lab. Outputs:

- <name>/: the LoRA weights, for a submission to load (load_class_lm).
- scores_<name>.npy: n x 18, log p(passage | tag), summed over its tokens.
- tokens_<name>.npy: the number of scored tokens of each passage.
- probs_<name>.npy: softmax of the scores, like the other models' outputs.
- <name>.csv: the scores below.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from src.data import LAB_OF, LABELS, find_data_dir, load_train
from src.models.class_lm import ClassTaggedLM
from src.pool import load_pool, sample_pool

PER_LABEL = 1000  # 18,000 passages: about 2 hours of training on one T4


def softmax(scores):
    scores = scores - scores.max(axis=1, keepdims=True)
    probs = np.exp(scores)
    return probs / probs.sum(axis=1, keepdims=True)


def within_lab_accuracy(scores, labels):
    """Balanced accuracy when the lab is known: the best tag among the true lab's models.

    Labs with one model (Qwen, Moonshot AI) are left out: there is nothing to pick.
    This is what the LM is for: 63% of the blend's errors name the right lab.
    """
    lab_of = np.array([LAB_OF[label] for label in LABELS])
    keep = np.array([(lab_of == lab_of[label]).sum() > 1 for label in labels])
    masked = np.where(lab_of[None, :] == lab_of[labels][:, None], scores, -np.inf)
    return balanced_accuracy_score(labels[keep], masked[keep].argmax(axis=1))


def main(out_dir=".", name="class_lm", per_label=PER_LABEL, pretrained=None, **settings):
    from src.features.llm import QWEN_WIDTHS, find_llm

    out_dir = Path(out_dir)
    df = load_train(find_data_dir())
    sample = sample_pool(load_pool(), per_label, matched=True)
    print(f"training on {len(sample)} pool passages; scoring {len(df)} train.csv passages", flush=True)

    started = time.time()
    settings = {"time_limit_hours": 5, **settings}
    model = ClassTaggedLM(pretrained or find_llm(hidden_size=QWEN_WIDTHS["4b"]), **settings)
    model.fit(sample["text"], sample["label"])
    train_minutes = (time.time() - started) / 60
    model.save(out_dir / name)  # before scoring, so the weights survive a later error
    print(f"trained in {train_minutes:.0f} min; saved to {out_dir / name}", flush=True)

    started = time.time()
    scores = model.score(df["text"])
    score_minutes = (time.time() - started) / 60
    bad = int((~np.isfinite(scores)).sum())
    if bad:  # 16-bit overflow in the model would show up here
        print(f"WARNING: {bad} of {scores.size} scores are not finite", flush=True)
    tokens = np.array([len(ids) for ids in model._text_ids(df["text"])])
    np.save(out_dir / f"scores_{name}.npy", scores)
    np.save(out_dir / f"tokens_{name}.npy", tokens)
    np.save(out_dir / f"probs_{name}.npy", softmax(scores))

    labels = df["label"].to_numpy()
    row = {
        "model": name,
        "n_train": len(sample),
        "train_minutes": round(train_minutes),
        "score_minutes": round(score_minutes),
        "score": balanced_accuracy_score(labels, scores.argmax(axis=1)),
        "within_lab": within_lab_accuracy(scores, labels),
    }
    for key in ("score", "within_lab"):
        print(f"{key}: {row[key]:.4f}", flush=True)
    table = pd.DataFrame([row])
    table.to_csv(out_dir / f"{name}.csv", index=False)
    return table
