"""Train a group reader on the public open pool and score it on train.csv.

Run on Kaggle with a GPU, Qwen 3 8B and the open pool (version 14 or later)
attached:

    from src.group_encoder import main; main()

Like src/pool_encoder.py, the model learns from pool passages only, so
train.csv is a held-out test. Two things differ. The model reads up to four
passages of one prompt in a single input (src/models/group_reader.py), and
the pool's kimi-k3 passages are limited to those generated with reasoning
"high" (src.pool.keep_real_kimi).

train.csv is scored three ways, to separate what the training did from what
reading in groups does:

- alone: every passage read by itself, as the earlier readers do;
- groups: in the prompt groups found by clustering (18 passages a prompt);
- small groups: those groups cut at random into groups of at most 5, about
  the size the hidden test set seems to have.

Outputs:

- <name>/: the LoRA weights and head, for a later submission.
- probs_<name>_alone.npy, probs_<name>.npy (groups), probs_<name>_small.npy:
  class probabilities for every train.csv passage.
- <name>.csv: the three scores.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from src.data import LABELS, find_data_dir, load_train
from src.pool import PROMPT, REASONING, keep_real_kimi, load_pool, sample_chunks
from src.prompts import cluster_prompts

PER_LABEL = 3500  # about 63,000 passages; the single-passage 8B reader had 71,500 in 7 hours
SMALL_GROUP = 5


def build_pool_qwen8b_group(**kwargs):
    """The LoRA Qwen 3 8B of build_pool_qwen8b_lora, reading chunks of up to 4 passages.

    batch_size counts chunks: 4 chunks hold at most 16 passages, the single
    reader's batch, so a passage costs about the same to train on (a little
    more: attention grows with the length of the input). time_limit_hours=7
    stops training and still saves, leaving time to score train.csv.

    The first run, at the single reader's learning rate of 2e-4, stopped at
    step 1,962 of 11,207 with a loss that was not finite on 20 batches in a
    row while every trained weight was finite: a layer output had passed the
    16-bit limit, as in the first 14B runs, here with inputs up to four times
    longer. So this reader takes the 14B's remedy: layer outputs are kept
    inside the 16-bit range (clamp_fp16, which also logs the largest one) and
    the learning rate is halved.
    """
    from src.models.group_reader import GroupReader
    from src.pool_encoder import build_pool_qwen8b_lora

    settings = dict(cls=GroupReader, group_size=4, batch_size=4, time_limit_hours=7, clamp_fp16=True, lr=1e-4)
    settings.update(kwargs)
    return build_pool_qwen8b_lora(**settings)


def split_groups(groups, size, seed=0):
    """Cut every group at random into groups of at most `size`; returns new group ids."""
    from src.models.group_reader import balanced_chunks

    rng = np.random.default_rng(seed)
    out = np.zeros(len(groups), dtype=int)
    next_id = 0
    for group in np.unique(groups):
        members = rng.permutation(np.where(groups == group)[0])
        for part in balanced_chunks(members, size):
            out[part] = next_id
            next_id += 1
    return out


def describe_chunks(sample, chunks):
    sizes = pd.Series([len(chunk) for chunk in chunks]).value_counts().sort_index()
    per_label = sample["label"].value_counts()
    return (
        f"{len(sample)} pool passages in {len(chunks)} chunks "
        f"({', '.join(f'{count} of {size}' for size, count in sizes.items())}); "
        f"{per_label.min()} to {per_label.max()} passages per model"
    )


def main(out_dir=".", per_label=PER_LABEL, name="qwen8b_group_pool", build=build_pool_qwen8b_group,
         **encoder_settings):  # fmt: skip
    out_dir = Path(out_dir)
    df = load_train(find_data_dir())
    y = df["label"].to_numpy()
    pool = keep_real_kimi(load_pool(extra_columns=[PROMPT, REASONING]))
    sample, chunks = sample_chunks(pool, per_label)
    print(f"training on {describe_chunks(sample, chunks)}; testing on {len(df)} train.csv passages", flush=True)

    started = time.time()
    model = build(**encoder_settings).fit(sample["text"], sample["label"], chunks)
    minutes = (time.time() - started) / 60
    model.save(out_dir / name)  # before scoring, so the weights survive a later error
    print(f"trained in {minutes:.0f} min; saved to {out_dir / name}", flush=True)

    groups = cluster_prompts(df["text"].to_numpy())
    readings = {"alone": None, "groups": groups, "small": split_groups(groups, SMALL_GROUP)}
    rows = []
    for reading, reading_groups in readings.items():
        probs = np.zeros((len(df), len(LABELS)))
        probs[:, model.classes_] = model.predict_proba(df["text"], reading_groups)
        suffix = "" if reading == "groups" else f"_{reading}"
        np.save(out_dir / f"probs_{name}{suffix}.npy", probs)
        score = balanced_accuracy_score(y, probs.argmax(axis=1))
        print(f"balanced accuracy on train.csv, read {reading}: {score:.4f}", flush=True)
        rows.append({"model": name, "reading": reading, "n_train": len(sample), "minutes": round(minutes), "score": score})
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / f"{name}.csv", index=False)
    return table
