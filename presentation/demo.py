"""The live demo for the midpoint review. Run from the repo root:

    .venv/bin/python presentation/demo.py data       # what the data looks like      (~2 s)
    .venv/bin/python presentation/demo.py baseline   # cross-validate the baseline   (~40 s)
    .venv/bin/python presentation/demo.py ours       # our blend, step by step       (~3 s)

`baseline` really trains: TF-IDF + logistic regression, 5 times, each time
scored on prompts it has not seen. `ours` trains nothing heavy: the neural
models ran on Kaggle's GPUs and saved their predictions for train.csv in oof/;
the demo adds them up (presentation/oof_blend.py) and scores the result.

Run `ours` once before the talk: the first run groups the passages by prompt
(about a minute) and caches the groups in presentation/cache/.
"""

import sys
import time

import numpy as np

from oof_blend import LABELS, ROOT, ladder, load, log_softmax, member, recall_per_model

sys.path.insert(0, str(ROOT))
from src.data import LAB_OF, LABS  # noqa: E402
from src.evaluate import balanced_accuracy  # noqa: E402
from src.models.linear import build_tfidf_logreg  # noqa: E402

CHANCE = 1 / len(LABELS)
EXAMPLE_PROMPT = "p060"  # the prompt shown on the slides


def title(text):
    print(f"\n=== {text} ===")


def bar(value, width=40):
    return "#" * int(round(value * width))


def demo_data():
    df, _, folds = load()
    words = df["text"].str.split().str.len()

    title("train.csv")
    print(f"{len(df):,} passages, columns: {', '.join(c for c in df.columns if c != 'label')}")
    print(f"{df['prompt_id'].nunique()} prompts, {df.groupby('prompt_id').size().min()} to "
          f"{df.groupby('prompt_id').size().max()} passages each; the prompt text is not given")
    print(f"words per passage: mean {words.mean():.0f}, median {words.median():.0f}, "
          f"min {words.min()}, max {words.max()}")

    title(f"{len(LABELS)} models from {len(LABS)} companies, {df['model'].value_counts().max()} passages each")
    for lab, models in LABS.items():
        print(f"{lab:12s} {', '.join(models)}")

    title(f"one prompt ({EXAMPLE_PROMPT}), three of its {int((df['prompt_id'] == EXAMPLE_PROMPT).sum())} answers")
    one = df[df["prompt_id"] == EXAMPLE_PROMPT].assign(words=words).sort_values("words")
    for _, row in one.head(3).iterrows():
        print(f"\n[{row['model']}]  {row['text']}")

    title("validation: 5 folds, a prompt never split between folds")
    for fold in np.unique(folds):
        rows = folds == fold
        print(f"fold {fold}: {rows.sum()} passages, {df['prompt_id'][rows].nunique()} prompts")


def demo_baseline():
    df, y, folds = load()
    title("baseline: TF-IDF (word 1-2-grams, character 2-5-grams) + logistic regression")
    print("5-fold cross-validation, every fold scored on prompts the model has not seen\n")
    started = time.time()
    predicted = np.zeros(len(df), dtype=int)
    scores = []
    for fold in np.unique(folds):
        train, valid = df[folds != fold], df[folds == fold]
        model = build_tfidf_logreg().fit(train["text"], train["label"])
        predicted[folds == fold] = model.predict(valid["text"])
        scores.append(balanced_accuracy(y[folds == fold], predicted[folds == fold]))
        print(f"fold {fold}: trained on {len(train):,}, scored on {len(valid)}: "
              f"balanced accuracy {scores[-1]:.3f}  ({time.time() - started:.0f} s)", flush=True)
    scores = np.array(scores)
    print(f"\nmean of 5 folds: {scores.mean():.3f} +- {scores.std():.3f}"
          f"     random guessing: {CHANCE:.3f}     public leaderboard: 0.351")

    title("where it fails: the right company, the wrong model")
    right = predicted == y
    same_lab = np.array([LAB_OF[LABELS[p]] == LAB_OF[LABELS[t]] for p, t in zip(predicted, y)])
    print(f"exactly right {right.mean():.0%}, right company but wrong model {(same_lab & ~right).mean():.0%}, "
          f"wrong company {(~same_lab).mean():.0%}")


def demo_ours():
    started = time.time()
    rows, final, df, y, folds = ladder()

    title("our blend, one step at a time (balanced accuracy on train.csv, 5 folds)")
    for name, scores in rows:
        print(f"{name:36s} {scores.mean():.3f}  {bar(scores.mean())}")
    print(f"{'random guessing':36s} {CHANCE:.3f}  {bar(CHANCE)}")
    print("\nevery model here is scored on passages whose prompt it did not train on")

    title("recall per model: baseline -> our blend")
    before = recall_per_model(y, member("tfidf_logreg").argmax(axis=1))
    after = recall_per_model(y, final.argmax(axis=1))
    for lab, models in LABS.items():
        for name in models:
            k = LABELS.index(name)
            print(f"{lab:12s} {name:24s} {before[k]:.2f} -> {after[k]:.2f}  {bar(after[k], 30)}")

    title(f"the example prompt ({EXAMPLE_PROMPT}): who does the blend think wrote each answer?")
    probs = np.exp(log_softmax(final))
    one = df.index[df["prompt_id"] == EXAMPLE_PROMPT]
    for i in one:
        guess = int(probs[i].argmax())
        mark = "ok   " if guess == y[i] else "WRONG"
        print(f"{mark} true {LABELS[y[i]]:24s} guess {LABELS[guess]:24s} ({probs[i, guess]:.0%})")
    print(f"\n{(probs[one].argmax(axis=1) == y[one]).sum()} of {len(one)} right on this prompt "
          f"({time.time() - started:.0f} s)")


PARTS = {"data": demo_data, "baseline": demo_baseline, "ours": demo_ours}

if __name__ == "__main__":
    chosen = sys.argv[1:] or ["data", "baseline", "ours"]
    unknown = [part for part in chosen if part not in PARTS]
    if unknown:
        sys.exit(f"unknown part {unknown}; choose from {list(PARTS)}")
    for part in chosen:
        PARTS[part]()
