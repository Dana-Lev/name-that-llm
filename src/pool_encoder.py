"""Fine-tune DeBERTa-v3-base on the public open pool and save it.

Run on Kaggle with a GPU, the deberta-v3-base weights and the open pool
attached:

    from src.pool_encoder import main; main()

The model learns from pool passages only, never from train.csv, so scoring it
on all of train.csv is a held-out test (the pool has no answers to
train.csv's prompts). Outputs:

- <name>/: the trained model. Attach this notebook's output to a
  submission notebook, where SavedEncoder loads it instead of training.
- probs_<name>.npy: class probabilities for every train.csv passage, for
  choosing blend weights locally.
- <name>.csv: the score.

`name` is deberta_pool by default. build=build_pool_qwen_lora trains a LoRA
on Qwen 3 4B instead (attach Qwen 3 instead of deberta-v3-base), and
build=build_pool_qwen8b_lora one on Qwen 3 8B.
pretrained=download_pretrained() trains DeBERTa-v3-large instead (internet on).
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from src.data import LABELS, find_data_dir, load_train
from src.models.transformer import FineTunedEncoder
from src.pool import load_pool, sample_pool

PER_LABEL = 4000  # about 70,000 passages; the smallest class has about 3,500


def build_pool_encoder(**kwargs):
    settings = dict(
        epochs=2,
        lr=3e-5,
        batch_size=16,
        max_length=384,  # the longest train.csv passage is 351 tokens
        fast=True,
        verbose=True,
        progress_every=250,
        time_limit_hours=9,  # Kaggle stops a run at 12 hours
    )
    settings.update(kwargs)
    pretrained = settings.pop("pretrained", "microsoft/deberta-v3-base")
    return FineTunedEncoder(pretrained, **settings)


def download_pretrained(name="microsoft/deberta-v3-large"):
    """Download `name` from Hugging Face and return its folder (needs internet).

    For training notebooks only: Kaggle has no attached copy of every model,
    and the trained encoder is saved whole, so a submission loads it from this
    notebook's output and needs no internet.
    """
    from huggingface_hub import snapshot_download

    patterns = ["*.json", "*.model", "*.txt", "pytorch_model.bin"]
    return snapshot_download(name, allow_patterns=patterns)


def build_pool_qwen_lora(**kwargs):
    """Qwen 3 4B, first 18 of its 36 layers, with a rank-16 LoRA on every linear layer.

    One epoch: each step costs far more than with DeBERTa. The loss and the
    time left are printed every 100 steps; if the run would pass
    time_limit_hours it stops there and still saves. cls=GroupReader builds
    a group reader (src/models/group_reader.py) with the same settings.
    """
    from src.features.llm import find_llm

    settings = dict(
        epochs=1,
        lr=2e-4,
        head_lr_factor=5,
        batch_size=16,
        max_length=384,
        fast=True,
        verbose=True,
        progress_every=100,
        time_limit_hours=8,
        balanced=True,
        lora_rank=16,
        lora_alpha=32,
        keep_layers=18,
        gradient_checkpointing=True,
    )
    settings.update(kwargs)
    pretrained = settings.pop("pretrained", None) or find_llm()
    return settings.pop("cls", FineTunedEncoder)(pretrained, **settings)


def build_pool_qwen8b_lora(**kwargs):
    """Qwen 3 8B, first 18 of its 36 layers, otherwise as build_pool_qwen_lora.

    Each of its layers is about 1.9 times the work of a 4B layer, so on the
    same 71,500 passages training should take about 7 hours on one T4
    (the 4B took 3.7); the 18 layers weigh about 8 GB in 16 bits.
    time_limit_hours=10 stops it before Kaggle's 12 hours.
    """
    from src.features.llm import QWEN_WIDTHS, find_llm

    settings = dict(keep_layers=18, time_limit_hours=10)
    settings.update(kwargs)
    settings["pretrained"] = settings.get("pretrained") or find_llm(hidden_size=QWEN_WIDTHS["8b"])
    return build_pool_qwen_lora(**settings)


def build_pool_qwen14b_lora(**kwargs):
    """Qwen 3 14B, first 24 of its 40 layers, read from 5 of them; otherwise as build_pool_qwen_lora.

    The 24 layers weigh about 17 GB in 16 bits, more than one T4 holds, so the
    model is split over both T4s (split_after=11: the embedding and 11 layers
    on the first, 13 on the second). The passage is read from the outputs of
    layers 8, 12, 16, 20 and 24, not only the last: for naming the model,
    early layers carried more signal than late ones (src/features/llm.py).
    Reading several layers is an idea of the public notebook
    https://www.kaggle.com/code/areebbb/0-735-the-model-lineup; this code is ours.
    Each 14B layer is about 1.5 times the work of an 8B layer, so 24 of them
    cost about twice the 8B's 18 per passage: train on 3,000 pool passages per
    model (about 54,000) to finish in about 8 hours. time_limit_hours=9.5
    stops it before Kaggle's 12 hours.

    Two runs at the 8B's learning rate, 2e-4, failed at step 335 with a NaN
    loss, as the warm-up neared that rate: a layer output passed the 16-bit
    limit. So the layer outputs are kept inside the 16-bit range
    (clamp_fp16) and the learning rate is halved, as is usual for a larger
    model.
    """
    from src.features.llm import QWEN_WIDTHS, find_llm

    settings = dict(keep_layers=24, split_after=11, readout_layers=(8, 12, 16, 20, 24), time_limit_hours=9.5,
                    clamp_fp16=True, lr=1e-4)
    settings.update(kwargs)
    settings["pretrained"] = settings.get("pretrained") or find_llm(hidden_size=QWEN_WIDTHS["14b"])
    return build_pool_qwen_lora(**settings)


def main(out_dir=".", per_label=PER_LABEL, matched=True, name="deberta_pool", build=None,
         weight=None, clean=False, kimi=None, **encoder_settings):  # fmt: skip
    """Train on a pool sample, save the model and score it on train.csv.

    The sample is drawn with `match_weight` (matched=True) or with the column
    `weight` names (the pool's own `w`). clean=True first drops the passages
    src.pool.FLAGS marks; `kimi` keeps only the kimi-k3 passages generated
    with those reasoning settings (src.pool.keep_real_kimi).
    """
    from src.pool import FLAGS, REASONING, drop_flagged, keep_real_kimi

    out_dir = Path(out_dir)
    df = load_train(find_data_dir())
    extra = [*([weight] if weight else []), *(FLAGS if clean else ()), *([REASONING] if kimi else [])]
    pool = load_pool(extra_columns=extra)
    total = len(pool)
    if clean:
        pool = drop_flagged(pool)
    if kimi:
        pool = keep_real_kimi(pool, kimi)
    if len(pool) < total:
        print(f"pool: {len(pool)} of {total} passages kept", flush=True)
    sample = sample_pool(pool, per_label, matched, weight=weight)
    counts = sample["label"].value_counts()
    print(f"training on {len(sample)} pool passages ({counts.min()} to {counts.max()} per model); "
          f"testing on {len(df)} train.csv passages", flush=True)  # fmt: skip

    started = time.time()
    model = (build or build_pool_encoder)(**encoder_settings).fit(sample["text"], sample["label"])
    minutes = (time.time() - started) / 60
    model.save(out_dir / name)  # before scoring, so the weights survive a later error
    print(f"trained in {minutes:.0f} min; saved to {out_dir / name}", flush=True)

    probs = np.zeros((len(df), len(LABELS)))
    probs[:, model.classes_] = model.predict_proba(df["text"])
    np.save(out_dir / f"probs_{name}.npy", probs)
    score = balanced_accuracy_score(df["label"], probs.argmax(axis=1))
    print(f"balanced accuracy on train.csv: {score:.4f}", flush=True)

    table = pd.DataFrame(
        [{"model": name, "n_train": len(sample), "minutes": round(minutes), "score": score}]
    )
    table.to_csv(out_dir / f"{name}.csv", index=False)
    return table
