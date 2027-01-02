"""End-to-end check of folds, cross-validation and scoring on synthetic data."""

import numpy as np
import pandas as pd
import pytest

from src.data import LABEL_TO_ID, LABELS, make_folds
from src.evaluate import (
    balanced_accuracy,
    fold_scores,
    lab_confusion,
    model_confusion,
    within_lab_error_share,
)
from src.models.linear import build_tfidf_logreg
from src.train import cross_validate


def synthetic_train(n_prompts=30, seed=0):
    """Every model answers every prompt; each model has one tell-tale word."""
    rng = np.random.default_rng(seed)
    filler = "the of and to in is that it for as with was on be by".split()
    rows = []
    for p in range(n_prompts):
        for model in LABELS:
            words = list(rng.choice(filler, size=40)) + [f"topic{p}"] * 3
            words += [f"tell{LABEL_TO_ID[model]}"] * 2
            rng.shuffle(words)
            rows.append(
                {
                    "id": f"{p}-{model}",
                    "prompt_id": f"p{p}",
                    "text": " ".join(words),
                    "model": model,
                }
            )
    df = pd.DataFrame(rows)
    df["label"] = df["model"].map(LABEL_TO_ID)
    return df


def test_labels():
    assert len(LABELS) == 18
    assert len(set(LABELS)) == 18


def test_folds_keep_prompts_together():
    df = synthetic_train()
    folds = make_folds(df)
    assert set(folds) == {0, 1, 2, 3, 4}
    assert (df.groupby("prompt_id")["label"].count() == 18).all()
    assert (pd.Series(folds).groupby(df["prompt_id"].to_numpy()).nunique() == 1).all()
    assert np.array_equal(folds, make_folds(df))


def test_cross_validation_learns_the_signal():
    df = synthetic_train()
    folds = make_folds(df)
    oof = cross_validate(df, folds, build_tfidf_logreg)
    assert oof.shape == (len(df), 18)
    assert np.allclose(oof.sum(axis=1), 1.0)
    y_true, y_pred = df["label"].to_numpy(), oof.argmax(axis=1)
    assert fold_scores(y_true, y_pred, folds).mean() > 0.9


def test_confusion_tables():
    y_true = np.array([0, 0, 1, 5, 5, 17])
    y_pred = np.array([0, 1, 1, 5, 0, 17])
    assert balanced_accuracy(y_true, y_pred) == (0.5 + 1 + 0.5 + 1) / 4
    assert model_confusion(y_true, y_pred).to_numpy().sum() == 6
    labs = lab_confusion(y_true, y_pred)
    assert labs.shape == (6, 6)
    assert labs.loc["OpenAI", "OpenAI"] == 3
    assert labs.loc["Google", "OpenAI"] == 1
    # two mistakes: gpt-5.5 -> gpt-5.6-luna (same lab) and gemini -> gpt-5.5 (other lab)
    assert within_lab_error_share(y_true, y_pred) == 0.5


def write_synthetic_data(folder):
    train = synthetic_train(n_prompts=10)
    train.drop(columns="label").to_csv(folder / "train.csv", index=False)
    test = train.tail(18)[["id", "text"]]
    test.to_csv(folder / "test.csv", index=False)
    return train, test


def test_make_submission(tmp_path):
    from src.predict import make_submission

    train, test = write_synthetic_data(tmp_path)
    out = tmp_path / "submission.parquet"
    submission = make_submission("tfidf_logreg", data_dir=tmp_path, out=out)

    written = pd.read_parquet(out)
    assert list(written.columns) == ["id", "model"]
    assert list(written["id"]) == list(test["id"])
    assert set(written["model"]) <= set(LABELS)
    # the test rows are training rows, so the model should get them right
    assert (submission["model"].to_numpy() == train.tail(18)["model"].to_numpy()).mean() > 0.9


def test_quick_submission_skips_the_model(tmp_path):
    from src.predict import make_submission

    _, test = write_synthetic_data(tmp_path)
    out = tmp_path / "s.parquet"
    submission = make_submission("tfidf_logreg", data_dir=tmp_path, out=out, quick_below=100)
    assert list(pd.read_parquet(out)["id"]) == list(test["id"])
    assert set(submission["model"]) <= set(LABELS)


def test_make_submission_with_assignment(tmp_path):
    from src.predict import make_submission

    train, test = write_synthetic_data(tmp_path)
    submission = make_submission(
        "tfidf_style_blend", assign=True, data_dir=tmp_path, out=tmp_path / "s.parquet"
    )
    # the 18 test rows answer one prompt, so every model must appear exactly once
    assert sorted(submission["model"]) == sorted(LABELS)


def test_style_features_handle_odd_text():
    from src.features.stylometry import FEATURE_NAMES, style_features

    features = style_features(["", "word", "Two sentences here. And a second one!\n\n- a list item"])
    assert features.shape == (3, len(FEATURE_NAMES))
    assert np.isfinite(features).all()
    names = dict(zip(FEATURE_NAMES, features[2]))
    # two sentences, then the list item counts as a third segment
    assert names["n_sentences"] == 3
    assert names["n_list_items"] == 1
    assert names["blank_line_per_100_chars"] > 0


def test_every_model_gives_probabilities():
    from src.models import MODELS, NEURAL

    df = synthetic_train(n_prompts=6)
    for name, build in MODELS.items():
        if name in NEURAL:  # minutes per fit and needs pretrained weights
            continue
        probs = build().fit(df["text"], df["label"]).predict_proba(df["text"][:5])
        assert probs.shape == (5, 18), name
        assert np.allclose(probs.sum(axis=1), 1.0), name


def test_assignment_never_repeats_a_class_in_a_group():
    from src.prompts import assign_within_groups

    rng = np.random.default_rng(0)
    probs = rng.dirichlet(np.ones(18), size=36)
    groups = np.repeat([0, 1], 18)
    predicted = assign_within_groups(probs, groups)
    assert sorted(predicted[:18]) == list(range(18))
    assert sorted(predicted[18:]) == list(range(18))


def test_assignment_fixes_a_repeated_guess():
    from src.prompts import assign_within_groups

    # both passages look most like class 0, but the second is nearly as likely class 1
    probs = np.array([[0.9, 0.05, 0.05], [0.5, 0.45, 0.05]])
    assert list(probs.argmax(axis=1)) == [0, 0]
    assert list(assign_within_groups(probs, [7, 7])) == [0, 1]
    # in separate groups nothing changes
    assert list(assign_within_groups(probs, [1, 2])) == [0, 0]


def test_assignment_allows_repeats_in_oversized_groups():
    from src.prompts import assign_within_groups

    probs = np.tile([[0.8, 0.1, 0.1]], (6, 1))
    predicted = assign_within_groups(probs, np.zeros(6, dtype=int))
    # 6 passages and 3 classes: each class is used exactly twice
    assert sorted(predicted) == [0, 0, 1, 1, 2, 2]


def test_cluster_prompts_groups_passages_by_topic():
    from src.prompts import cluster_prompts

    topics = {
        "physics": "quantum electron photon energy momentum particle wave",
        "biology": "cell protein enzyme membrane gene organism tissue",
        "poetry": "moonlight river sorrow autumn whisper lantern",
    }
    rng = np.random.default_rng(0)
    texts, truth = [], []
    for topic, vocabulary in topics.items():
        for _ in range(6):
            words = list(rng.choice(vocabulary.split(), size=12)) + ["the", "of", "and"]
            texts.append(" ".join(words))
            truth.append(topic)
    groups = cluster_prompts(texts)
    assert len(set(groups)) == 3
    assert (pd.Series(groups).groupby(truth).nunique() == 1).all()
    assert list(cluster_prompts(["only one passage"])) == [0]


def test_notebooks_are_up_to_date():
    """The committed notebooks must match src/; rebuild them after changing src/."""
    from src.build_notebook import EXPERIMENTS, NOTEBOOKS, ROOT, render

    for name in [*NOTEBOOKS, *EXPERIMENTS]:
        assert (ROOT / "notebooks" / name).read_text() == render(name), (
            "run: python -m src.build_notebook"
        )


def test_find_weights_folder_needs_real_weights(tmp_path):
    """An input named like the model but without weights must not be picked."""
    from src.models.transformer import find_weights_folder

    fake = tmp_path / "DeBERTa-v3-base"
    fake.mkdir()
    (fake / "submission.csv").write_text("id,model\n")
    with pytest.raises(FileNotFoundError):
        find_weights_folder(tmp_path)

    real = tmp_path / "datasets" / "someone" / "debertav3base"
    real.mkdir(parents=True)
    (real / "config.json").write_text("{}")
    (real / "pytorch_model.bin").write_bytes(b"")
    assert find_weights_folder(tmp_path) == str(real)


def test_find_llm_picks_a_causal_model_with_weights(tmp_path):
    from src.features.llm import find_llm

    encoder = tmp_path / "a-encoder"
    encoder.mkdir()
    (encoder / "config.json").write_text('{"architectures": ["DebertaV2Model"]}')
    (encoder / "model.safetensors").write_bytes(b"")
    with pytest.raises(FileNotFoundError):
        find_llm(tmp_path)

    llm = tmp_path / "qwen-3" / "transformers" / "1.7b" / "1"
    llm.mkdir(parents=True)
    (llm / "config.json").write_text('{"architectures": ["Qwen3ForCausalLM"]}')
    (llm / "model-00001-of-00002.safetensors").write_bytes(b"")
    assert find_llm(tmp_path) == str(llm)

    big = tmp_path / "qwen-3" / "transformers" / "8b" / "1"
    big.mkdir(parents=True)
    (big / "config.json").write_text('{"architectures": ["Qwen3ForCausalLM"], "hidden_size": 4096}')
    (big / "model-00001-of-00005.safetensors").write_bytes(b"")
    assert find_llm(tmp_path, hidden_size=4096) == str(big)
    with pytest.raises(FileNotFoundError):
        find_llm(tmp_path, hidden_size=2560)

    # With the 8B attached first, the 4B is still found by its width.
    small = tmp_path / "zz-qwen-4b"
    small.mkdir()
    (small / "config.json").write_text('{"architectures": ["Qwen3ForCausalLM"], "hidden_size": 2560}')
    (small / "model.safetensors").write_bytes(b"")
    assert find_llm(tmp_path, hidden_size=2560) == str(small)


def test_llm_experiment_runs_on_fake_features(tmp_path, monkeypatch):
    """The experiment's bookkeeping, with random numbers in place of the language model."""
    import src.llm_experiment as experiment

    df = synthetic_train(n_prompts=10)
    rng = np.random.default_rng(0)
    signal = np.eye(len(LABELS))[df["label"]] + 0.1 * rng.normal(size=(len(df), len(LABELS)))
    fake = {"L1": signal.astype(np.float32), "stats": rng.normal(size=(len(df), 14)).astype(np.float32)}
    monkeypatch.setattr(experiment, "load_train", lambda _: df)
    monkeypatch.setattr(experiment, "find_data_dir", lambda: "unused")
    monkeypatch.setattr(experiment, "find_llm", lambda: "fake-llm")
    monkeypatch.setattr(experiment, "extract", lambda texts, source: fake)

    table = experiment.main(tmp_path)
    best = table.groupby("features")["cv_mean"].max()
    assert best["L1"] > 0.9 and best["stats"] < 0.5
    assert np.load(tmp_path / "oof_llm_all_layers_stats.npy").shape == (len(df), len(LABELS))
    assert (tmp_path / "llm_features.npz").exists()


def test_pool_experiment_runs_on_a_fake_pool(tmp_path, monkeypatch):
    """A pool with the same tell-tale words must name the models of train.csv."""
    import src.pool_experiment as experiment
    from src.pool import load_pool, sample_pool

    df = synthetic_train(n_prompts=10)
    pool = synthetic_train(n_prompts=12, seed=1)[["text", "model"]]
    pool["match_weight"] = 1.0
    pool = pd.concat([pool, pd.DataFrame({"text": ["x"], "model": ["not-a-label"], "match_weight": [1.0]})])
    pool.to_parquet(tmp_path / "ntl_open_pool.parquet")
    monkeypatch.setenv("NTL_POOL_FILE", str(tmp_path / "ntl_open_pool.parquet"))
    monkeypatch.setattr(experiment, "load_train", lambda _: df)
    monkeypatch.setattr(experiment, "find_data_dir", lambda: "unused")

    loaded = load_pool()
    assert len(loaded) == 12 * len(LABELS) and set(loaded["label"]) == set(range(len(LABELS)))
    assert sample_pool(loaded, 5, matched=True)["label"].value_counts().eq(5).all()

    table = experiment.main(tmp_path)
    scores = table.set_index(["variant", "model"])["score"]
    assert scores["pool_2500", "tfidf"] > 0.9 and scores["train_plus_pool_cv", "tfidf"] > 0.9
    assert np.load(tmp_path / "probs_pool_2500_blend.npy").shape == (len(df), len(LABELS))


def test_kimi_experiment_prefers_the_passages_that_match(tmp_path, monkeypatch):
    """Pool kimi-k3 passages written without reasoning carry another model's tell-tale word."""
    import src.kimi_experiment as experiment

    df = synthetic_train(n_prompts=10)
    pool = synthetic_train(n_prompts=12, seed=1)[["text", "model"]]
    kimi, other = LABEL_TO_ID["kimi-k3"], LABEL_TO_ID["gpt-5.5"]
    off = synthetic_train(n_prompts=40, seed=2)[["text", "model"]]
    off = off[off["model"] == "kimi-k3"].assign(text=lambda d: d["text"].str.replace(f"tell{kimi}", f"tell{other}"))
    pool["gen_reasoning"] = "high"
    off["gen_reasoning"] = "off"
    pool = pd.concat([pool, off]).assign(match_weight=1.0)
    pool.to_parquet(tmp_path / "ntl_open_pool.parquet")
    monkeypatch.setenv("NTL_POOL_FILE", str(tmp_path / "ntl_open_pool.parquet"))
    monkeypatch.setattr(experiment, "load_train", lambda _: df)
    monkeypatch.setattr(experiment, "find_data_dir", lambda: "unused")

    table = experiment.main(tmp_path).set_index(["variant", "model"])
    assert table.loc[("kimi_all", "tfidf"), "n_kimi"] == 52
    assert table.loc[("kimi_reasoning_high", "tfidf"), "n_kimi"] == 12
    assert table.loc[("kimi_reasoning_high", "tfidf"), "kimi_recall"] > 0.9
    assert table.loc[("kimi_reasoning_high", "tfidf"), "score"] >= table.loc[("kimi_all", "tfidf"), "score"]

    pool.drop(columns="gen_reasoning").to_parquet(tmp_path / "ntl_open_pool.parquet")
    with pytest.raises(KeyError, match="gen_reasoning"):
        experiment.main(tmp_path)


def test_pool_fit_saves_a_model_a_submission_loads(tmp_path, monkeypatch):
    """The saved TF-IDF predicts like one fitted in place; a missing file means fitting in place."""
    import src.pool_fit as fit
    from src.models.pool_model import PoolAugmented, SavedTfidf, SavedTfidfMean
    from src.pool import sample_pool

    df = synthetic_train(n_prompts=10)
    pool = synthetic_train(n_prompts=12, seed=1)[["text", "model"]]
    pool["match_weight"] = 1.0
    pool["w"] = np.where(np.arange(len(pool)) // len(LABELS) % 2 == 0, 1.0, 0.0)  # every other prompt
    pool.to_parquet(tmp_path / "ntl_open_pool.parquet")
    monkeypatch.setenv("NTL_POOL_FILE", str(tmp_path / "ntl_open_pool.parquet"))
    monkeypatch.setattr(fit, "load_train", lambda _: df)
    monkeypatch.setattr(fit, "find_data_dir", lambda: "unused")

    drawn = sample_pool(pool.assign(label=pool["model"].map(LABEL_TO_ID)), 6, weight="w")
    assert (drawn["w"] > 0).all() and drawn["label"].value_counts().eq(6).all()

    table = fit.main(tmp_path, per_label=10, workers=0).set_index("fit")
    assert table.loc["pool_8000_heldout", "score"] > 0.9 and table.loc["pool_8000_w_heldout", "score"] > 0.9
    assert np.load(tmp_path / "probs_pool_8000_w_heldout.npy").shape == (len(df), len(LABELS))

    test = synthetic_train(n_prompts=3, seed=2)
    monkeypatch.setenv("NTL_TFIDF_DIR", str(tmp_path))
    saved = SavedTfidf("pool_8000_tfidf").fit(df["text"], df["label"])
    assert (saved.predict(test["text"]) == test["label"]).mean() > 0.9
    assert saved.predict_proba(test["text"]).shape == (len(test), len(LABELS))

    fallback = lambda: PoolAugmented(build_tfidf_logreg, per_label=10)  # noqa: E731
    missing = SavedTfidf("no_such_model", fallback=fallback).fit(df["text"], df["label"])
    assert (missing.predict(test["text"]) == test["label"]).mean() > 0.9

    both = SavedTfidfMean().fit(df["text"], df["label"])
    one = SavedTfidfMean(("pool_8000_w_tfidf", "no_such_model")).fit(df["text"], df["label"])
    none = SavedTfidfMean(("no_such_model",), fallback=fallback).fit(df["text"], df["label"])
    assert [len(model.models_) for model in (both, one, none)] == [2, 1, 1]
    for model in (both, one, none):
        probs = model.predict_proba(test["text"])
        assert np.allclose(probs.sum(axis=1), 1) and (model.predict(test["text"]) == test["label"]).mean() > 0.9
    w_alone = SavedTfidf("pool_8000_w_tfidf").fit(df["text"], df["label"]).predict_proba(test["text"])
    mean = np.sqrt(saved.predict_proba(test["text"]) * w_alone)
    assert np.allclose(both.predict_proba(test["text"]), mean / mean.sum(axis=1, keepdims=True), atol=1e-6)


def test_a_second_run_of_a_glm_model_costs_less_than_its_first():
    from src.models.glm_model import COST, REPEAT, RUNS, fixed_cost

    assert fixed_cost(model for model, _ in RUNS[:2]) == COST["glm53_flash"][0] + COST["glm53"][0]
    assert fixed_cost(model for model, _ in RUNS) == sum(COST[m][0] + REPEAT[m] for m in COST)


def test_kimi_features_are_read_back_from_the_readers_output(tmp_path):
    from src.features.kimi import RANK_FEATURES, read_scores, token_features

    rng = np.random.default_rng(0)
    logp, entropy = -3 * rng.random(30), 3 * rng.random(30)
    variance = 2 * rng.random(30) + 0.5
    line = "\t".join(" ".join(f"{v:.5f}" for v in values) for values in (logp, -entropy, variance))
    out = tmp_path / "scores.tsv"
    out.write_text(f"7\t{line}\n8\t-1.0 -2.0\t-1.5")  # the second line was cut short
    table = read_scores(out, {"7": "x" * 200, "8": "y" * 100})
    assert list(table.index) == ["7"] and not set(RANK_FEATURES) & set(table.columns)
    direct = token_features(logp, entropy, variance + entropy**2, 200)
    assert np.allclose(table.loc["7"].to_numpy(), np.array([direct[c] for c in table.columns]), atol=1e-3)


def test_kimi_step_changes_only_its_passages_and_a_failed_run_changes_none(monkeypatch):
    import src.features.glm as glm_features
    import src.features.kimi as kimi_features
    from src.models.glm_model import GLM_LABELS
    from src.models.kimi_model import KIMI, GLMKimiBlend
    from src.segrun.features import one

    def scores_of(i):
        rng = np.random.default_rng(int(i))
        return np.column_stack([-3 * rng.random(40), 3 * rng.random(40), 12 * rng.random(40) + 9, rng.integers(0, 50, 40)])

    glm_runs = []

    def glm_score(texts, model, out_dir, ids=None, **settings):
        glm_runs.append((model, settings["variant"]))
        return pd.DataFrame.from_dict({i: one(scores_of(i), 300) for i in ids}, orient="index")

    def kimi_score(texts, out_dir, ids=None, **settings):
        tables = {i: kimi_features.token_features(*scores_of(int(i) + 1000).T[:3], 300) for i in ids}
        return pd.DataFrame.from_dict(tables, orient="index")

    def failing(*args, **settings):
        raise RuntimeError("no GPU")

    class Base:
        classes_ = np.arange(len(LABELS))
        probs = np.random.default_rng(1).dirichlet(np.ones(len(LABELS)), size=60)

        def fit(self, texts, y):
            return self

        def predict_proba(self, texts):
            return self.probs

    texts = [f"passage number {i}" for i in range(60)]
    monkeypatch.setattr(glm_features, "score", glm_score)
    monkeypatch.setattr(kimi_features, "find_kimi_weights", lambda: [])
    monkeypatch.setattr(kimi_features, "read_speed", lambda: 0.85)
    blend = GLMKimiBlend(Base, hours=1000).fit(texts, None)
    monkeypatch.setattr(kimi_features, "score", failing)
    without = blend.predict_proba(texts)
    monkeypatch.setattr(kimi_features, "score", kimi_score)
    with_kimi = blend.predict_proba(texts)

    assert np.allclose(without.sum(axis=1), 1) and np.allclose(with_kimi.sum(axis=1), 1)
    gate = np.argsort(-Base.probs[:, KIMI], kind="stable")[: round(blend.kimi_spec["fraction"] * 60)]
    changed = np.flatnonzero(~np.isclose(without, with_kimi).all(axis=1))
    assert set(changed) == set(gate)
    # outside the kimi-k3 column the step changes nothing but the scale
    others = np.delete(np.arange(len(LABELS)), KIMI)
    ratio = with_kimi[np.ix_(gate, others)] / without[np.ix_(gate, others)]
    assert np.allclose(ratio, ratio[:, :1])

    # reads as slow as our GPU sessions': Kimi is not started, and the GLM step runs all four runs
    assert len(glm_runs) == 6
    monkeypatch.setattr(kimi_features, "read_speed", lambda: 0.04)
    monkeypatch.setattr(kimi_features, "score", failing)
    slow = blend.predict_proba(texts)
    assert len(glm_runs) == 10 and np.allclose(slow.sum(axis=1), 1)
    glm_gate = np.argsort(-Base.probs[:, GLM_LABELS].sum(axis=1), kind="stable")[: round(blend.fraction * 60)]
    assert set(np.flatnonzero(~np.isclose(slow, Base.probs).all(axis=1))) <= set(glm_gate)


def test_drop_flagged_removes_only_marked_passages():
    from src.pool import FLAGS, drop_flagged

    pool = pd.DataFrame({"text": list("abcd"), FLAGS[0]: [True, False, False, None], FLAGS[1]: [False, False, True, False]})
    assert list(drop_flagged(pool)["text"]) == ["b", "d"]


def test_pool_augmented_model_trains_on_both_sources(tmp_path, monkeypatch):
    """Tell-tale words that exist only in the pool must still be learned."""
    from src.models.pool_model import PoolAugmented

    pool = synthetic_train(n_prompts=12, seed=1)[["text", "model"]]
    pool["match_weight"] = 1.0
    pool.to_parquet(tmp_path / "ntl_open_pool.parquet")
    monkeypatch.setenv("NTL_POOL_FILE", str(tmp_path / "ntl_open_pool.parquet"))

    test = synthetic_train(n_prompts=3, seed=2)
    one_class = test[test["label"] == 0]  # train.csv side knows a single model
    model = PoolAugmented(build_tfidf_logreg, per_label=10).fit(one_class["text"], one_class["label"])
    assert len(model.classes_) == len(LABELS)
    assert (model.predict(test["text"]) == test["label"]).mean() > 0.9


def test_find_saved_encoder(tmp_path, monkeypatch):
    """The submission finds the trained model by its marker file, wherever Kaggle mounts it."""
    from src.models.transformer import MARKER_FILE, find_saved_encoder

    monkeypatch.delenv("NTL_ENCODER_DIR", raising=False)
    with pytest.raises(FileNotFoundError):
        find_saved_encoder(tmp_path)
    saved = tmp_path / "notebooks" / "danalev1" / "ntl-train-deberta-pool" / "deberta_pool"
    saved.mkdir(parents=True)
    (saved / MARKER_FILE).write_text("{}")
    assert find_saved_encoder(tmp_path) == saved

    other = tmp_path / "notebooks" / "danalev1" / "ntl-train-deberta-pool-long" / "deberta_pool_long"
    other.mkdir(parents=True)
    (other / MARKER_FILE).write_text("{}")
    with pytest.raises(ValueError):
        find_saved_encoder(tmp_path)
    # By name, each of the two is found, and a missing one is reported.
    assert find_saved_encoder(tmp_path, name="deberta_pool_long") == other
    assert find_saved_encoder(tmp_path, name="deberta_pool") == saved
    with pytest.raises(FileNotFoundError):
        find_saved_encoder(tmp_path, name="deberta_pool_big")


def test_held_out_probs_never_predicts_a_passage_it_trained_on():
    import pandas as pd

    from src.data import LABELS
    from src.train_finetune import held_out_probs

    df = pd.DataFrame({"text": [f"passage {i}" for i in range(36)], "label": np.arange(36) % 18})
    folds = np.arange(36) // 12  # three folds

    class Memorizer:
        def fit(self, texts, y):
            self.seen_ = set(texts)
            self.classes_ = np.unique(y)
            return self

        def predict_proba(self, texts):
            assert not self.seen_ & set(texts), "predicted a passage it trained on"
            return np.full((len(texts), len(self.classes_)), 1 / len(self.classes_))

    probs = held_out_probs(df, folds, lambda: Memorizer())
    assert probs.shape == (36, len(LABELS))
    assert np.allclose(probs.sum(axis=1), 1)


def test_centre_within_groups():
    from src.prompts import centre_within_groups

    log_probs = np.log(np.array([[0.7, 0.3], [0.6, 0.4], [0.2, 0.8]]))
    out = centre_within_groups(log_probs, np.array([0, 0, 1]), alpha=0.5)
    assert np.allclose(out[0], log_probs[0] - 0.5 * log_probs[:2].mean(axis=0))
    assert np.allclose(out[2], log_probs[2])  # a group of one is left alone


def test_sample_chunks_keeps_prompts_together_and_respects_quotas():
    """Every sampled passage is in one chunk, chunks never mix prompts, and no model exceeds per_label."""
    from src.pool import PROMPT, REASONING, keep_real_kimi, sample_chunks

    pool = synthetic_train(n_prompts=20, seed=1)[["text", "model", "prompt_id", "label"]]
    pool = pool.rename(columns={"prompt_id": PROMPT}).assign(match_weight=1.0)
    pool[REASONING] = np.random.default_rng(0).choice(["high", "off"], size=len(pool))
    pool.loc[pool.index[:5], PROMPT] = None  # passages with no prompt are read alone

    filtered = keep_real_kimi(pool)
    kimi = filtered["label"] == LABEL_TO_ID["kimi-k3"]
    assert set(filtered.loc[kimi, REASONING]) == {"high"} and len(filtered) < len(pool)
    assert set(filtered.loc[~kimi, REASONING]) == {"high", "off"}

    sample, chunks = sample_chunks(filtered, per_label=8, size=4)
    assert sorted(i for chunk in chunks for i in chunk) == list(range(len(sample)))
    assert sample["label"].value_counts().max() <= 8 and sample["label"].nunique() == len(LABELS)
    assert max(len(chunk) for chunk in chunks) <= 4 and max(len(chunk) for chunk in chunks) > 1
    for chunk in chunks:
        prompts = sample[PROMPT].iloc[chunk]
        assert len(chunk) == 1 or (prompts.notna().all() and prompts.nunique() == 1)

    # Half the passages get a prompt of their own. Visiting the shared prompts first leaves
    # fewer passages to be read alone, with the same quotas.
    lonely = filtered.copy()
    own = np.arange(len(lonely)) % 2 == 0
    lonely.loc[own, PROMPT] = [f"own{i}" for i in range(own.sum())]
    alone = {}
    for grouped_first in (False, True):
        sample, chunks = sample_chunks(lonely, per_label=4, size=4, grouped_first=grouped_first)
        assert sample["label"].value_counts().max() <= 4 and sample["label"].nunique() == len(LABELS)
        alone[grouped_first] = sum(len(chunk) == 1 for chunk in chunks)
    assert alone[True] < 0.75 * alone[False]


def tiny_language_model(folder, words):
    """A two-layer causal language model with random weights and a word tokenizer, saved to `folder`."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2Model

    vocab = {word: i for i, word in enumerate(["[PAD]", "[UNK]", "[EOS]", *sorted(words)])}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="[PAD]", unk_token="[UNK]", eos_token="[EOS]"
    ).save_pretrained(folder)
    config = Qwen2Config(vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=512)  # fmt: skip
    Qwen2Model(config).save_pretrained(folder)
    return str(folder)


def test_group_reader_learns_and_reloads(tmp_path, monkeypatch):
    """A tiny group reader learns the tell-tale words, reads groups and alone, and survives save/load."""
    pytest.importorskip("torch")
    import src.models.transformer as transformer
    from src.models.group_reader import GroupReader, balanced_chunks, load_group_reader
    from src.pool import PROMPT, sample_chunks

    import transformers

    monkeypatch.setattr(transformer, "pick_device", lambda: "cpu")
    # AutoTokenizer would rebuild Qwen's own tokenizer from the model type and ignore our word list.
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", transformers.PreTrainedTokenizerFast.from_pretrained)
    assert [len(c) for c in balanced_chunks(range(5), 4)] == [3, 2] and balanced_chunks([], 4) == []

    pool = synthetic_train(n_prompts=20, seed=1).rename(columns={"prompt_id": PROMPT}).assign(match_weight=1.0)
    df = synthetic_train(n_prompts=4)
    words = {word for text in [*pool["text"], *df["text"]] for word in text.split()}
    base = tiny_language_model(tmp_path / "tiny", words)
    sample, chunks = sample_chunks(pool, per_label=20)

    # All weights trained: a frozen random model cannot learn the words through LoRA alone.
    model = GroupReader(base, epochs=15, lr=1e-2, head_lr_factor=3, batch_size=4, max_length=64,
                        group_size=4, readout_layers=(1, 2))  # fmt: skip
    model.fit(sample["text"], sample["label"], chunks)
    groups = df["prompt_id"].to_numpy()
    probs = model.predict_proba(df["text"], groups)
    alone = model.predict_proba(df["text"])
    assert probs.shape == (len(df), len(LABELS)) and np.allclose(probs.sum(axis=1), 1)
    assert (model.classes_[probs.argmax(axis=1)] == df["label"]).mean() > 0.8
    assert (model.classes_[alone.argmax(axis=1)] == df["label"]).mean() > 0.8
    assert not np.allclose(probs, alone)  # a passage is read differently next to others

    # The LoRA path, as on Kaggle: only the LoRA weights and the head are saved and loaded back.
    lora = GroupReader(base, epochs=1, lr=1e-2, batch_size=4, max_length=64, lora_rank=4, group_size=4, fast=True)
    lora.fit(sample["text"], sample["label"], chunks)
    order = lora._training_order(list(sample["text"]), np.random.default_rng(0))
    assert sorted(order) == list(range(len(chunks)))  # every chunk once, the longest batch first
    length = [sum(len(sample["text"][i]) for i in chunk) for chunk in chunks]
    assert max(length[c] for c in order[:4]) == max(length)
    probs = lora.predict_proba(df["text"], groups)
    again = load_group_reader(lora.save(tmp_path / "saved"), base=base)
    assert again.group_size == 4 and np.allclose(again.predict_proba(df["text"], groups), probs, atol=1e-5)

    # As a submission uses it: found by its folder, the passages grouped by clustering.
    import src.features.llm as llm
    from src.models.group_reader import SavedGroupReader
    from src.prompts import cluster_prompts

    monkeypatch.setenv("NTL_ENCODER_DIR", str(tmp_path / "saved"))
    monkeypatch.setattr(llm, "find_llm", lambda hidden_size=None: base)
    saved = SavedGroupReader(name=None).fit(df["text"], df["label"])
    assert np.array_equal(saved.classes_, lora.classes_)
    clustered = again.predict_proba(df["text"], cluster_prompts(df["text"]))
    assert np.allclose(saved.predict_proba(df["text"]), clustered, atol=1e-5)

    # Read in small groups: every clustered group cut at random into groups of at most 2.
    from src.models.group_reader import split_groups

    small = split_groups(cluster_prompts(df["text"]), 2)
    assert np.bincount(small).max() <= 2 and len(np.unique(small)) > len(np.unique(cluster_prompts(df["text"])))
    saved_small = SavedGroupReader(name=None, small=2).fit(df["text"], df["label"])
    assert np.allclose(saved_small.predict_proba(df["text"]), again.predict_proba(df["text"], small), atol=1e-5)


def test_group_encoder_continues_on_unseen_passages(tmp_path, monkeypatch):
    """A second round starts from the first round's weights and trains on passages it has not seen."""
    pytest.importorskip("torch")
    import transformers

    import src.group_encoder as experiment
    import src.models.transformer as transformer
    from src.models.group_reader import GroupReader, load_group_reader
    from src.pool import PROMPT, REASONING, drop_used, text_keys

    monkeypatch.setattr(transformer, "pick_device", lambda: "cpu")
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", transformers.PreTrainedTokenizerFast.from_pretrained)
    df = synthetic_train(n_prompts=3)
    pool = synthetic_train(n_prompts=20, seed=1)[["text", "model", "prompt_id"]]
    pool = pool.rename(columns={"prompt_id": PROMPT}).assign(match_weight=1.0)
    pool[REASONING] = np.where(np.arange(len(pool)) % 40 < 18, "off", "high")  # half of kimi-k3's are real
    pool.to_parquet(tmp_path / "ntl_open_pool.parquet")
    words = {word for text in [*pool["text"], *df["text"]] for word in text.split()}
    base = tiny_language_model(tmp_path / "tiny", words)
    monkeypatch.setenv("NTL_POOL_FILE", str(tmp_path / "ntl_open_pool.parquet"))
    monkeypatch.setattr(experiment, "load_train", lambda _: df)
    monkeypatch.setattr(experiment, "find_data_dir", lambda: "unused")
    monkeypatch.setattr(experiment, "PER_LABEL", 6)
    monkeypatch.setattr(transformer, "find_saved_encoder", lambda name: tmp_path / name)
    trained_on = []

    def build(**settings):
        settings = {k: v for k, v in settings.items() if k in ("start_from", "head_lr_factor", "epochs")}
        model = GroupReader(base, **{"epochs": 1, "lr": 1e-2, "batch_size": 4, "max_length": 64, "lora_rank": 4,
                                     "group_size": 4, **settings})  # fmt: skip
        fit = model.fit
        model.fit = lambda texts, y, chunks: (trained_on.append((list(texts), chunks, settings)), fit(texts, y, chunks))[1]
        return model

    experiment.main(tmp_path, per_label=6, name="round1", build=build)
    first = set(text_keys(trained_on[0][0]))
    assert set(np.load(tmp_path / "round1" / experiment.USED_FILE)) == first and len(first) == 6 * len(LABELS)
    (tmp_path / "round1" / experiment.USED_FILE).unlink()  # as the first real run, which saved no keys

    table = experiment.main(tmp_path, per_label=6, name="round2", start="round1", build=build)
    texts, chunks, settings = trained_on[1]
    assert settings["start_from"] == str(tmp_path / "round1") and settings["head_lr_factor"] == 1
    kimi = set(text_keys(pool.loc[pool["model"] == "kimi-k3", "text"]))
    second = set(text_keys(texts))
    assert not (second & first) - kimi  # only kimi-k3, with few real passages, has to repeat some
    assert len(second) == 6 * len(LABELS)
    assert set(np.load(tmp_path / "round2" / experiment.USED_FILE)) == first | second
    assert set(table["reading"]) == {"alone", "groups", "small"}

    real = experiment.keep_real_kimi(experiment.load_pool(extra_columns=[PROMPT, REASONING]))
    left, short = drop_used(real, np.array(sorted(first), dtype=np.uint64), 6)
    n_kimi = (real["label"] == LABEL_TO_ID["kimi-k3"]).sum()
    assert short == [LABEL_TO_ID["kimi-k3"]] and 6 < n_kimi < 12  # too few to give 6 unseen ones
    assert (left["label"] == LABEL_TO_ID["kimi-k3"]).sum() == n_kimi and len(left) == len(real) - 6 * 17

    # Continuing without a training step gives back the saved reader: the weights were loaded.
    groups = df["prompt_id"].to_numpy()
    saved = load_group_reader(tmp_path / "round2", base=base).predict_proba(df["text"], groups)
    same = build(start_from=str(tmp_path / "round2"), epochs=0)
    same.fit(texts, np.array([LABEL_TO_ID[m] for m in pool.set_index("text").loc[texts, "model"]]), chunks)
    assert np.allclose(same.predict_proba(df["text"], groups), saved, atol=1e-5)


def test_host_round_scores_every_passage_with_a_reader_that_did_not_see_its_prompt(tmp_path, monkeypatch):
    """The last round on train.csv: five fold copies give held-out predictions, a sixth is saved."""
    pytest.importorskip("torch")
    import transformers

    import src.group_encoder as first_rounds
    import src.host_round as experiment
    import src.models.transformer as transformer
    from src.data import make_folds
    from src.models.group_reader import GroupReader, load_group_reader
    from src.pool import PROMPT, REASONING, text_keys

    chunks = experiment.random_chunks(np.repeat(["a", "b", "c"], [18, 5, 1]), 4, np.random.default_rng(0))
    assert sorted(i for chunk in chunks for i in chunk) == list(range(24)) and max(map(len, chunks)) <= 4
    prompt_of = np.repeat([0, 1, 2], [18, 5, 1])
    assert all(len(set(prompt_of[chunk])) == 1 for chunk in chunks)

    monkeypatch.setattr(transformer, "pick_device", lambda: "cpu")
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", transformers.PreTrainedTokenizerFast.from_pretrained)
    df = synthetic_train(n_prompts=5)
    pool = synthetic_train(n_prompts=20, seed=1)[["text", "model", "prompt_id"]]
    pool = pool.rename(columns={"prompt_id": PROMPT}).assign(match_weight=1.0)
    pool[REASONING] = "high"
    pool.to_parquet(tmp_path / "ntl_open_pool.parquet")
    words = {word for text in [*pool["text"], *df["text"]] for word in text.split()}
    base = tiny_language_model(tmp_path / "tiny", words)
    monkeypatch.setenv("NTL_POOL_FILE", str(tmp_path / "ntl_open_pool.parquet"))
    for module in (first_rounds, experiment):
        monkeypatch.setattr(module, "load_train", lambda _: df)
        monkeypatch.setattr(module, "find_data_dir", lambda: "unused")
    monkeypatch.setattr(transformer, "find_saved_encoder", lambda name: tmp_path / name)
    trained_on = []

    def build(**settings):
        settings = {k: v for k, v in settings.items() if k in ("start_from", "head_lr_factor")}
        model = GroupReader(base, **{"epochs": 1, "lr": 1e-2, "batch_size": 4, "max_length": 64, "lora_rank": 4,
                                     "group_size": 4, **settings})  # fmt: skip
        fit = model.fit
        model.fit = lambda texts, y, chunks: (trained_on.append((list(texts), chunks, settings)), fit(texts, y, chunks))[1]
        return model

    first_rounds.main(tmp_path, per_label=6, name="pool_round", build=build)
    seen_in_pool = set(np.load(tmp_path / "pool_round" / first_rounds.USED_FILE))
    table = experiment.main(tmp_path, name="host", start="pool_round", build=build, passes=2, pool_per_label=2)

    folds = make_folds(df)
    rounds = trained_on[1:]
    assert len(rounds) == 6 and all(s["start_from"] == str(tmp_path / "pool_round") for _, _, s in rounds)
    host_texts = set(df["text"])
    for fold, (texts, chunks, _) in enumerate(rounds[:5]):
        held_out = set(df["text"][folds == fold])
        used = [text for text in texts if text in host_texts]
        assert not held_out & set(used)  # the copy that scores a fold never trains on its prompts
        assert sorted(used) == sorted(2 * list(df["text"][folds != fold]))  # every other passage, twice
        mixed_in = [text for text in texts if text not in host_texts]
        assert len(mixed_in) == 2 * len(LABELS) and not seen_in_pool & set(text_keys(mixed_in))
        assert sorted(i for chunk in chunks for i in chunk) == list(range(len(texts)))
        first_pass, second_pass = ({tuple(sorted(texts[i] for i in chunk)) for chunk in chunks
                                    if all(lo <= i < lo + len(used) // 2 for i in chunk)} for lo in (0, len(used) // 2))  # fmt: skip
        assert first_pass != second_pass  # new neighbours on the second reading
    assert sorted(t for t in rounds[5][0] if t in host_texts) == sorted(2 * list(df["text"]))

    assert set(table["reading"]) == {"alone", "groups", "small"} and len(table) == 3 * 6
    for suffix in ("", "_alone", "_small"):
        probs = np.load(tmp_path / f"probs_host{suffix}.npy")
        assert probs.shape == (len(df), len(LABELS)) and np.allclose(probs.sum(axis=1), 1, atol=1e-4)
    saved = load_group_reader(tmp_path / "host", base=base)
    assert saved.predict_proba(df["text"][:4], np.zeros(4, dtype=int)).shape == (4, len(LABELS))
    kept = set(np.load(tmp_path / "host" / first_rounds.USED_FILE))
    assert seen_in_pool < kept and len(kept) == len(seen_in_pool) + 2 * len(LABELS)
