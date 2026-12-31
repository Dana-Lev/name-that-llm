"""Check the Kimi-K3 reader on Kaggle before a submission relies on it.

Scores train.csv passages under Kimi-K3 (src/features/kimi.py): every kimi-k3
passage and a random sample of the others, about as many as the Kimi step
scores on the hidden test, so the time of a pass is the one a submission
will see. Then compares the features with the ones built from Oak's published
per-token scores, which the stored classifier was fitted on: if our run
matches them, the classifier's inputs on the hidden test are what it saw.

Needs GPU T4 x2, all 8 parts of the Kaggle model andy2709/kimi-k3-int3-t4,
and the dataset droak12/ntl-four-model-likelihoods.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import LABELS, find_data_dir, load_train
from src.features.kimi import score, train_features


def find_published(root="/kaggle/input", name="tokens_kimi_k3.parquet"):
    hits = sorted(Path(root).rglob(name))
    if not hits:
        raise FileNotFoundError(f"no {name} under {root}: attach the dataset droak12/ntl-four-model-likelihoods")
    return hits[0]


def compare(ours, published):
    """Per feature: correlation and mean absolute difference between two tables indexed alike."""
    rows = []
    for column in ours.columns:
        a, b = ours[column].to_numpy(dtype=float), published[column].to_numpy(dtype=float)
        rows.append({"feature": column, "correlation": np.corrcoef(a, b)[0, 1], "mean_abs_diff": np.abs(a - b).mean(),
                     "published_std": b.std()})  # fmt: skip
    return pd.DataFrame(rows)


def main(out_dir=".", n_passages=800, seed=0):
    out_dir = Path(out_dir)
    df = load_train(find_data_dir())
    df["id"] = df["id"].astype(str)
    published_file = find_published()  # before the slow part
    kimi = df["label"].to_numpy() == LABELS.index("kimi-k3")
    others = df[~kimi].sample(max(0, n_passages - kimi.sum()), random_state=seed)
    sample = pd.concat([df[kimi], others]).sample(frac=1.0, random_state=seed)
    print(f"scoring {len(sample)} train.csv passages ({kimi.sum()} of kimi-k3)", flush=True)

    started = time.time()
    ours = score(sample["text"], out_dir / "kimi_check", ids=sample["id"])
    seconds = time.time() - started
    print(f"Kimi-K3 scored {len(ours)} of {len(sample)} passages in {seconds:.0f} s", flush=True)
    ours.to_csv(out_dir / "kimi_train_features.csv", index_label="id")

    published = train_features(published_file, df.set_index("id")["text"]).reindex(ours.index)
    table = compare(ours, published)
    table.to_csv(out_dir / "kimi_check.csv", index=False)
    summary = {"passages": len(sample), "scored": len(ours), "seconds": round(seconds),
               "lowest_correlation": float(table["correlation"].min())}  # fmt: skip
    (out_dir / "kimi_check.json").write_text(json.dumps(summary))
    print(table.round(4).to_string(index=False), flush=True)
    print(summary, flush=True)
    return table
