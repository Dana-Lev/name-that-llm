"""Fit a model on all of train.csv and write submission.parquet.

    python -m src.predict --model tfidf_style_blend --data-dir data

This is what the Kaggle submission notebooks run.
"""

import argparse

import pandas as pd

from src.data import LABELS, find_data_dir, load_test, load_train
from src.models import INPUTS, MODELS
from src.prompts import assign_within_groups, cluster_prompts


def check_submission(submission, test):
    """Fail here rather than have Kaggle reject the file."""
    if list(submission.columns) != ["id", "model"]:
        raise ValueError(f"columns must be id, model; got {list(submission.columns)}")
    if submission.isna().any().any():
        raise ValueError("submission has null values")
    if submission["id"].duplicated().any() or set(submission["id"]) != set(test["id"]):
        raise ValueError("every test id must appear exactly once")
    unknown = set(submission["model"]) - set(LABELS)
    if unknown:
        raise ValueError(f"labels outside the 18 valid ones: {sorted(unknown)}")


def find_inputs(model):
    """Locate every Kaggle input the model needs, before any slow training.

    A missing input then fails in seconds with a clear message, instead of
    an hour into the run (or invisibly, in the rerun on the hidden test).
    """
    from src.features.glm import find_segments, find_segrun
    from src.features.llm import QWEN_WIDTHS, find_llm
    from src.models.glm_model import find_glm_train
    from src.models.transformer import find_pretrained, find_saved_encoder
    from src.pool import find_pool

    finders = {
        "pool": find_pool, "deberta": find_pretrained, "encoder": find_saved_encoder,
        "llm": lambda name="4b": find_llm(hidden_size=QWEN_WIDTHS[name]),  # "llm:8b": Qwen 3 8B
        "segrun": lambda name="chat": find_segrun(variant=name),  # "segrun:user": ntl-glm-prefix-ab's
        "glm_segments": lambda name: f"{len(find_segments(name))} segment files",
        "glm_train": lambda name: find_glm_train(name),
    }  # fmt: skip
    for need in INPUTS.get(model, ()):
        kind, _, name = need.partition(":")  # "encoder:deberta_pool_big" names one encoder
        path = finders[kind](name=name) if name else finders[kind]()
        print(f"input {need}: {path}", flush=True)


def make_submission(model="tfidf_logreg", assign=False, data_dir=None, out="submission.parquet"):
    """With assign=True, group the test passages by prompt and let no model
    repeat inside a group (see src/prompts.py)."""
    data_dir = find_data_dir() if data_dir is None else data_dir
    train, test = load_train(data_dir), load_test(data_dir)
    print(f"train.csv: {len(train)} passages; test.csv: {len(test)} passages", flush=True)
    find_inputs(model)

    fitted = MODELS[model]().fit(train["text"], train["label"])
    # Columns of predict_proba follow fitted.classes_, which are label ids.
    probs = fitted.predict_proba(test["text"])
    if assign:
        groups = cluster_prompts(test["text"])
        columns = assign_within_groups(probs, groups)
        print(f"grouped {len(test)} passages into {groups.max() + 1} prompts")
    else:
        columns = probs.argmax(axis=1)
    predicted = fitted.classes_[columns]

    submission = pd.DataFrame({"id": test["id"], "model": [LABELS[i] for i in predicted]})
    check_submission(submission, test)
    submission.to_parquet(out, index=False)
    print(f"trained on {len(train)} passages, wrote {len(submission)} predictions to {out}")
    return submission


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="tfidf_logreg", choices=sorted(MODELS))
    parser.add_argument("--assign", action="store_true")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--out", default="submission.parquet")
    args = parser.parse_args()
    make_submission(args.model, args.assign, args.data_dir, args.out)
