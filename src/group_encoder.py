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

A second round continues a trained reader on pool passages it has not seen:

    main(name="qwen8b_group_pool2", start="qwen8b_group_pool", per_label=5500)

It needs the output of the earlier round attached as well. The reader keeps
its weights and trains one more epoch on a new sample, drawn with the prompts
that have several passages first, so more passages are read in groups.

Outputs:

- <name>/: the LoRA weights and head, for a later submission, and the keys
  of every passage it was trained on (USED_FILE), for a later round.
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
from src.pool import PROMPT, REASONING, drop_used, keep_real_kimi, load_pool, sample_chunks, text_keys
from src.prompts import cluster_prompts

PER_LABEL = 3500  # about 63,000 passages; the single-passage 8B reader had 71,500 in 7 hours
SMALL_GROUP = 5
USED_FILE = "ntl_used.npy"  # text_keys of the passages a saved reader was trained on
# A second round starts from a trained head, so the head takes the same step as the rest;
# time_limit_hours leaves an hour of Kaggle's 12 for loading and scoring.
CONTINUE_SETTINGS = dict(head_lr_factor=1, time_limit_hours=10.3)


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


def used_before(start_from, pool):
    """Keys of the passages the reader saved in `start_from` was trained on.

    A reader of a second round or later saved them. The first round did not,
    so its sample is drawn again as main() drew it; if the pool has changed
    since, a few of its passages may be drawn a second time, which is harmless.
    """
    saved = Path(start_from) / USED_FILE
    if saved.exists():
        return np.load(saved)
    sample, chunks = sample_chunks(pool, PER_LABEL)
    # The same numbers as in the first round's log mean the same pool, so the same passages.
    print(f"the first round's sample, drawn again: {describe_chunks(sample, chunks)}", flush=True)
    return text_keys(sample["text"])


def main(out_dir=".", per_label=PER_LABEL, name="qwen8b_group_pool", build=build_pool_qwen8b_group,
         start=None, seed=1, **encoder_settings):  # fmt: skip
    """start=<name of an earlier round's output folder> continues that reader on unseen passages."""
    out_dir = Path(out_dir)
    df = load_train(find_data_dir())
    y = df["label"].to_numpy()
    pool = keep_real_kimi(load_pool(extra_columns=[PROMPT, REASONING]))
    if start is None:
        used = np.array([], dtype=np.uint64)
        sample, chunks = sample_chunks(pool, per_label)
    else:
        from src.models.transformer import find_saved_encoder

        start_from = find_saved_encoder(name=start)
        used = used_before(start_from, pool)
        pool, short = drop_used(pool, used, per_label)
        print(f"continuing {start_from}: {len(used)} passages seen before are left out"
              + (f", except for {', '.join(LABELS[k] for k in short)} (too few unseen)" if short else ""),
              flush=True)  # fmt: skip
        sample, chunks = sample_chunks(pool, per_label, seed=seed, grouped_first=True)
        encoder_settings = {**CONTINUE_SETTINGS, "start_from": str(start_from), **encoder_settings}
    alone = sum(len(chunk) == 1 for chunk in chunks) / len(sample)
    print(f"training on {describe_chunks(sample, chunks)}, {alone:.0%} of the passages read alone; "
          f"testing on {len(df)} train.csv passages", flush=True)  # fmt: skip

    started = time.time()
    model = build(**encoder_settings).fit(sample["text"], sample["label"], chunks)
    minutes = (time.time() - started) / 60
    model.save(out_dir / name)  # before scoring, so the weights survive a later error
    np.save(out_dir / name / USED_FILE, np.union1d(used, text_keys(sample["text"])))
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
