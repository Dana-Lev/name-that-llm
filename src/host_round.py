"""Finish a group reader on the host's own passages (train.csv), scored by prompt folds.

Run on Kaggle with a GPU, Qwen 3 8B, the open pool and the output of the
reader to continue attached:

    from src.host_round import main; main()

The group reader, our strongest member, learned from the open pool only,
which other participants generated. For some models the pool's passages are
not like the host's: the pool-trained readers take between a sixth and nearly
half of the host's glm-5.3 passages for claude-fable-5 (26 to 69 of 150; the
two small models trained on train.csv, 13 and 22), and the pool's kimi-k3
passages had to be limited to one reasoning setting. train.csv is the only
text known to look like the test set, and it has 2,699 passages.

This was done once before, for the 8B that reads each passage alone
(src/train_finetune.py): two epochs on train.csv took it from 0.567 to 0.586,
and of the pool-trained readers it is the one that makes the glm-5.3 mistake
least (26 of 150). Its better learning rate, 5e-5, is used here too.

So the trained reader gets one last short round on train.csv. A score on
passages it trained on would mean nothing, so the round is run six times:

- five times on four fifths of the prompts (src.data.make_folds), each copy
  scoring the fifth it did not see. Together they give a prediction for every
  train.csv passage from a reader that never saw that passage's prompt, which
  is what a blend needs to be tested locally;
- once on all of train.csv: the reader a submission would use.

In one round the host passages are read `passes` times, each time cut into
new chunks of 1 to 4 passages of one prompt, so a passage meets different
neighbours every time. A few pool passages the reader has not seen are mixed
in (`pool_per_label` per model), so that it does not forget what the pool
taught it. In train.csv every model answers every prompt once, so the
passages of a chunk always have different authors; the pool chunks do not
have that property, which keeps the reader from relying on it alone.

Outputs:

- <name>/: the LoRA weights and head of the reader trained on all of train.csv.
- probs_<name>_alone.npy, probs_<name>.npy (groups), probs_<name>_small.npy:
  class probabilities for every train.csv passage, from the copy that did not
  train on it.
- <name>.csv: the scores of every fold and of all folds together.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from src.data import LABELS, find_data_dir, load_train, make_folds
from src.group_encoder import (
    CONTINUE_SETTINGS, SMALL_GROUP, USED_FILE, build_pool_qwen8b_group, describe_chunks, used_before,
)  # fmt: skip
from src.pool import PROMPT, REASONING, drop_used, keep_real_kimi, load_pool, sample_chunks, text_keys
from src.prompts import cluster_prompts

PASSES = 3  # times each host passage is read in one round
POOL_PER_LABEL = 60  # unseen pool passages per model mixed in: 1,080, half of one pass of four folds
TIME_LIMIT_HOURS = 1.2  # for one copy; six copies then stay far inside Kaggle's 12 hours
LEARNING_RATE = 5e-5  # the better of the two tried when the single-passage 8B was tuned on train.csv


def random_chunks(prompts, size, rng):
    """Cut rows into chunks of 1 to `size` rows that share a prompt; `prompts` gives each row's prompt.

    Rows of a prompt are shuffled and cut into chunks of random size, larger
    sizes more often, as src.pool.sample_chunks cuts the pool. Returns lists
    of row numbers, every row in exactly one list.
    """
    prompts = np.asarray(prompts)
    sizes = np.arange(1, size + 1)
    chances = sizes / sizes.sum()
    chunks = []
    for prompt in pd.unique(prompts):
        members = rng.permutation(np.where(prompts == prompt)[0])
        while len(members):
            n = min(int(rng.choice(sizes, p=chances)), len(members))
            chunks.append([int(i) for i in members[:n]])
            members = members[n:]
    return chunks


def host_sample(host, pool_sample, pool_chunks, passes, size, seed):
    """The passages of one round and their chunks: `host` read `passes` times, then the pool sample.

    Returns (sample, chunks) as src.pool.sample_chunks does: a table with
    `text` and `label`, and lists of its row numbers. Each pass repeats the
    host rows and cuts them into chunks of its own.
    """
    rng = np.random.default_rng(seed)
    parts, chunks, first = [], [], 0
    for _ in range(passes):
        parts.append(host[["text", "label"]])
        chunks += [[first + i for i in chunk] for chunk in random_chunks(host["prompt_id"], size, rng)]
        first += len(host)
    parts.append(pool_sample[["text", "label"]])
    chunks += [[first + int(i) for i in chunk] for chunk in pool_chunks]
    return pd.concat(parts, ignore_index=True), chunks


def read_three_ways(model, texts, groups):
    """Class probabilities for `texts` read alone, in `groups`, and in those groups cut to SMALL_GROUP."""
    from src.models.group_reader import split_groups

    readings = {"alone": None, "groups": groups, "small": split_groups(groups, SMALL_GROUP)}
    out = {}
    for reading, reading_groups in readings.items():
        probs = np.zeros((len(texts), len(LABELS)))
        probs[:, model.classes_] = model.predict_proba(texts, reading_groups)
        out[reading] = probs
    return out


def main(out_dir=".", name="qwen8b_group_host", start="qwen8b_group_pool2", build=build_pool_qwen8b_group,
         passes=PASSES, pool_per_label=POOL_PER_LABEL, seed=2, **encoder_settings):  # fmt: skip
    from src.models.transformer import find_saved_encoder, free_gpu

    out_dir = Path(out_dir)
    df = load_train(find_data_dir()).reset_index(drop=True)
    y = df["label"].to_numpy()
    folds = make_folds(df)
    groups = cluster_prompts(df["text"].to_numpy())

    start_from = find_saved_encoder(name=start)
    pool = keep_real_kimi(load_pool(extra_columns=[PROMPT, REASONING]))
    used = used_before(start_from, pool)
    pool, short = drop_used(pool, used, pool_per_label)
    pool_sample, pool_chunks = sample_chunks(pool, pool_per_label, seed=seed, grouped_first=True)
    del pool
    print(f"continuing {start_from} on train.csv, read {passes} times, mixed with "
          f"{describe_chunks(pool_sample, pool_chunks)}"
          + (f"; seen before: some of {', '.join(LABELS[k] for k in short)}" if short else ""),
          flush=True)  # fmt: skip
    settings = {**CONTINUE_SETTINGS, "time_limit_hours": TIME_LIMIT_HOURS, "lr": LEARNING_RATE,
                "start_from": str(start_from), **encoder_settings}  # fmt: skip

    def train(rows, round_seed):
        sample, chunks = host_sample(df.iloc[rows], pool_sample, pool_chunks, passes, 4, round_seed)
        sizes = pd.Series([len(chunk) for chunk in chunks]).value_counts().sort_index()
        print(f"training on {len(rows)} train.csv passages x {passes} and {len(pool_sample)} pool passages: "
              f"{len(chunks)} chunks ({', '.join(f'{count} of {size}' for size, count in sizes.items())})",
              flush=True)  # fmt: skip
        return build(**settings).fit(sample["text"], sample["label"], chunks)

    started = time.time()
    probs = {reading: np.zeros((len(df), len(LABELS))) for reading in ("alone", "groups", "small")}
    rows = []
    for fold in np.unique(folds):
        held_out = np.where(folds == fold)[0]
        model = train(np.where(folds != fold)[0], seed + int(fold))
        read = read_three_ways(model, df["text"].to_numpy()[held_out], groups[held_out])
        del model
        free_gpu()
        for reading, fold_probs in read.items():
            probs[reading][held_out] = fold_probs
            score = balanced_accuracy_score(y[held_out], fold_probs.argmax(axis=1))
            rows.append({"model": name, "fold": int(fold), "reading": reading, "score": score})
            # After every fold, so an interrupted run keeps the folds it finished.
            np.save(out_dir / f"probs_{name}{'' if reading == 'groups' else '_' + reading}.npy", probs[reading])
        scores = ", ".join(f"{row['reading']} {row['score']:.4f}" for row in rows[-3:])
        print(f"fold {fold}: {len(held_out)} passages it did not train on: {scores}; "
              f"{(time.time() - started) / 60:.0f} min so far", flush=True)  # fmt: skip
    for reading in probs:
        by_fold = np.mean([row["score"] for row in rows if row["reading"] == reading])
        overall = balanced_accuracy_score(y, probs[reading].argmax(axis=1))
        print(f"balanced accuracy on train.csv, read {reading}, by readers that did not see the prompt: "
              f"{by_fold:.4f} (mean of folds), {overall:.4f} (all passages)", flush=True)  # fmt: skip
        rows.append({"model": name, "fold": "all", "reading": reading, "score": overall})
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / f"{name}.csv", index=False)

    model = train(np.arange(len(df)), seed + len(np.unique(folds)))
    model.save(out_dir / name)
    np.save(out_dir / name / USED_FILE, np.union1d(used, text_keys(pool_sample["text"])))
    print(f"the reader trained on all of train.csv is saved to {out_dir / name}; "
          f"{(time.time() - started) / 60:.0f} min in all", flush=True)  # fmt: skip
    return table
