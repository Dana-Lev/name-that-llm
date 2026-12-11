"""Continue training a pool-trained model on train.csv itself, and score it fairly.

The pool models never saw a passage from the competition's own prompts.
This takes one of them (the LoRA-tuned Qwen 3 8B by default) and trains it
further on train.csv: once per fold on the other four folds, predicting the
held-out fold, so the score is comparable with the 0.567 of the model as it
was; then once on all of train.csv, saved for the submission. A few learning
rates are tried on the folds; the best one trains the final model.

Run on Kaggle with a GPU, the starting model's base (Qwen 3 8B) and the
output of the notebook that trained it attached:

    from src.train_finetune import main; main()

Outputs:

- <name>/: the model trained on all of train.csv, for SavedEncoder.
- probs_<name>.npy: held-out probabilities of the best learning rate, one
  row per train.csv passage, for choosing blend weights locally;
  probs_<name>_lr<lr>.npy for each rate tried.
- <name>.csv: the score of each rate.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from src.data import LABELS, find_data_dir, load_train, make_folds
from src.models.transformer import find_saved_encoder, free_gpu

TUNE_SETTINGS = dict(
    epochs=2,
    head_lr_factor=1,  # the head is trained already
    balanced=False,  # train.csv has about 150 passages of every model
    progress_every=20,
    time_limit_hours=None,
)


def build_qwen8b_tuned(start_from, **kwargs):
    from src.pool_encoder import build_pool_qwen8b_lora

    return build_pool_qwen8b_lora(start_from=start_from, **{**TUNE_SETTINGS, **kwargs})


def held_out_probs(df, folds, build, **settings):
    """Train on four folds, predict the fifth, for every fold."""
    probs = np.zeros((len(df), len(LABELS)))
    for fold in np.unique(folds):
        started = time.time()
        train, held = folds != fold, folds == fold
        model = build(**settings).fit(df["text"][train], df["label"][train])
        probs[np.ix_(held, model.classes_)] = model.predict_proba(df["text"][held])
        score = balanced_accuracy_score(df["label"][held], probs[held].argmax(axis=1))
        print(f"fold {fold}: {score:.4f} in {(time.time() - started) / 60:.0f} min", flush=True)
        del model
        free_gpu()
    return probs


def main(out_dir=".", name="qwen8b_lora_tuned", start="qwen8b_lora_pool", build=build_qwen8b_tuned,
         rates=(5e-5, 1.5e-4)):  # fmt: skip
    out_dir = Path(out_dir)
    df = load_train(find_data_dir())
    folds = make_folds(df)
    start_from = find_saved_encoder(name=start)
    print(f"continuing {start_from} on {len(df)} train.csv passages", flush=True)

    rows, best = [], None
    for lr in rates:
        started = time.time()
        probs = held_out_probs(df, folds, build, start_from=start_from, lr=lr)
        np.save(out_dir / f"probs_{name}_lr{lr:g}.npy", probs)
        score = balanced_accuracy_score(df["label"], probs.argmax(axis=1))
        print(f"lr {lr:g}: {score:.4f} on held-out folds", flush=True)
        rows.append({"model": name, "lr": lr, "minutes": round((time.time() - started) / 60), "score": score})
        if best is None or score > best[0]:
            best = (score, lr, probs)
    score, lr, probs = best
    np.save(out_dir / f"probs_{name}.npy", probs)
    pd.DataFrame(rows).to_csv(out_dir / f"{name}.csv", index=False)

    print(f"training on all of train.csv with lr {lr:g}", flush=True)
    model = build(start_from=start_from, lr=lr).fit(df["text"], df["label"])
    model.save(out_dir / name)
    print(f"saved to {out_dir / name}", flush=True)
    return pd.DataFrame(rows)
