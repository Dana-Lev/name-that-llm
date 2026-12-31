"""Build the Kaggle submission notebooks from the code in src/.

    python -m src.build_notebook

Kaggle runs submissions with internet off, so a notebook can't clone this
repo. Instead each source file becomes a `%%writefile` cell that recreates it
inside the notebook, and the last cell calls src.predict.make_submission.
Never edit the notebooks by hand: change src/ and rebuild.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Only what a submission needs, in import order.
SOURCES = [
    "src/__init__.py",
    "src/data.py",
    "src/evaluate.py",
    "src/features/__init__.py",
    "src/features/tfidf.py",
    "src/features/stylometry.py",
    "src/features/llm.py",
    "src/models/linear.py",
    "src/models/blend.py",
    "src/models/balance.py",
    "src/prompts.py",
    "src/models/centred.py",
    "src/models/offsets.py",
    "src/models/transformer.py",
    "src/pool.py",
    "src/models/pool_model.py",
    "src/models/glm_model.py",
    "src/models/glm_prefix_member.json",
    "src/models/kimi_model.py",
    "src/models/kimi_member.json",
    "src/models/__init__.py",
    "src/predict.py",
    "src/llm_experiment.py",
    "src/pool_experiment.py",
    "src/kimi_experiment.py",
    "src/pool_fit.py",
    "src/pool_encoder.py",
    "src/train_finetune.py",
    "src/models/group_reader.py",
    "src/group_encoder.py",
    "src/host_round.py",
    "src/models/family_model.py",
    "src/family_experiment.py",
    "src/segrun/segio.py",
    "src/segrun/features.py",
    "src/segrun/run_pipeline.py",
    "src/segrun/run_pipeline_prefix.py",
    "src/features/glm.py",
    "src/kimi_k3/kimi_reader.py",
    "src/kimi_k3/kimi_stage.py",
    "src/kimi_k3/kimi_prefix.txt",
    "src/features/kimi.py",
    "src/kimi_reader_check.py",
    "src/read_speed.py",
    "src/glm_experiment.py",
    "src/models/class_lm.py",
    "src/class_lm_experiment.py",
]

# notebook file name -> (title, arguments of make_submission)
NOTEBOOKS = {
    "submission_tfidf_logreg.ipynb": (
        "TF-IDF + logistic regression",
        {"model": "tfidf_logreg", "assign": False},
    ),
    "submission_blend.ipynb": (
        "TF-IDF + style features",
        {"model": "tfidf_style_blend", "assign": False},
    ),
    "submission_blend_assign.ipynb": (
        "TF-IDF + style features, one model per prompt",
        {"model": "tfidf_style_blend", "assign": True},
    ),
    # Needs a GPU session and deberta-v3-base attached as an input.
    "submission_deberta_blend.ipynb": (
        "TF-IDF + style features + fine-tuned DeBERTa",
        {"model": "tfidf_style_deberta_blend", "assign": False},
    ),
    # Needs a GPU session, deberta-v3-base and an open language model (Qwen 3 4B) attached.
    "submission_full_blend.ipynb": (
        "TF-IDF + style features + fine-tuned DeBERTa + language-model features",
        {"model": "full_blend", "assign": False},
    ),
    # As the full blend, plus the open pool dataset attached (crtproduction/name-that-llm-open-pool).
    "submission_pool_blend.ipynb": (
        "the full blend with TF-IDF trained on the public open pool",
        {"model": "pool_blend", "assign": False},
    ),
    # Needs a GPU session, Qwen 3 4B, the open pool dataset, and the output of the
    # ntl-train-deberta-pool notebook (train_deberta_pool.ipynb) attached.
    "submission_pool_deberta_blend.ipynb": (
        "TF-IDF and DeBERTa trained on the public open pool, with style and language-model features",
        {"model": "pool_deberta_blend", "assign": False},
    ),
    # Needs a GPU session, Qwen 3 4B, the open pool dataset, and the outputs of both
    # ntl-train-deberta-pool-long and ntl-train-deberta-pool-big attached.
    "submission_pool_two_deberta_blend.ipynb": (
        "TF-IDF and two DeBERTas trained on the public open pool, with style and language-model features",
        {"model": "pool_two_deberta_blend", "assign": False},
    ),
    # As above, plus the output of ntl-train-qwen-lora-pool attached.
    "submission_pool_qwen_lora_blend.ipynb": (
        "TF-IDF, two DeBERTas and a LoRA-tuned Qwen trained on the public open pool, with style "
        "and language-model features",
        {"model": "pool_qwen_lora_blend", "assign": False},
    ),
    # The 0.581 blend plus GLM likelihood on the passages it flags. Needs GPU T4 x2 and, attached:
    # the inputs of the 0.581 blend, the output of ntl-train-glm-likelihood (the train features),
    # the output of estopadilla/ntl-glm-likelihood-train (ntl-segrun) and the three segment datasets.
    "submission_pool_glm_blend.ipynb": (
        "the two-DeBERTa blend plus GLM-5.3 likelihood",
        {"model": "pool_glm_blend", "assign": False},
    ),
    # The GLM blend with its test predictions balanced over the 18 models; the same inputs.
    "submission_pool_glm_balanced_blend.ipynb": (
        "the GLM blend, balanced over the 18 models",
        {"model": "pool_glm_balanced_blend", "assign": False},
    ),
    # Same inputs as submission_pool_glm_blend.ipynb.
    "submission_pool_glm_offset_blend.ipynb": (
        "the GLM blend with fixed per-model offsets learned on train.csv",
        {"model": "pool_glm_offset_blend", "assign": False},
    ),
    # The pool_glm_blend inputs, with the output of ntl-train-deberta-pool-large in place of
    # ntl-train-deberta-pool-long.
    "submission_pool_glm_large_blend.ipynb": (
        "the GLM blend with DeBERTa-v3-large in place of the longer base DeBERTa",
        {"model": "pool_glm_large_blend", "assign": False},
    ),
    # The large-DeBERTa GLM blend with both GLM models run under two prefixes. Needs GPU T4 x2
    # and the pool_glm_large_blend inputs plus the output of estopadilla/ntl-glm-prefix-ab;
    # the output of ntl-train-glm-likelihood is no longer needed.
    "submission_pool_glm_prefix_large_blend.ipynb": (
        "the large-DeBERTa GLM blend with the GLM models run under two prompt prefixes",
        {"model": "pool_glm_prefix_large_blend", "assign": False},
    ),
    # The two-prefix blend plus the LoRA-tuned Qwen 3 8B at weight 1. Needs GPU T4 x2, the
    # inputs of the two-prefix blend, Qwen 3 8B and the output of ntl-train-qwen8b-lora-pool.
    "submission_pool_glm_prefix_qwen8b_blend.ipynb": (
        "the two-prefix GLM blend plus a LoRA-tuned Qwen 3 8B",
        {"model": "pool_glm_prefix_qwen8b_blend", "assign": False},
    ),
    # The same blend with the 8B also trained on train.csv. Needs GPU T4 x2, the inputs of the
    # two-prefix blend, Qwen 3 8B and the output of ntl-train-qwen8b-lora-tuned.
    "submission_pool_glm_prefix_qwen8b_tuned_blend.ipynb": (
        "the two-prefix GLM blend plus the Qwen 3 8B LoRA also trained on train.csv",
        {"model": "pool_glm_prefix_qwen8b_tuned_blend", "assign": False},
    ),
    # The same blend with its test predictions centred within prompt groups found by clustering;
    # the same inputs. The clustering adds a minute or two.
    "submission_pool_glm_prefix_qwen8b_tuned_centred_blend.ipynb": (
        "the 0.628 blend, centred within prompt groups",
        {"model": "pool_glm_prefix_qwen8b_tuned_centred_blend", "assign": False},
    ),
    # As above with alpha 0.5 in place of 0.25; the same inputs.
    "submission_pool_glm_prefix_qwen8b_tuned_centred_strong_blend.ipynb": (
        "the 0.628 blend, centred within prompt groups at alpha 0.5",
        {"model": "pool_glm_prefix_qwen8b_tuned_centred_strong_blend", "assign": False},
    ),
    # The same with alpha 0.75 and 0.9; the same inputs.
    "submission_pool_glm_prefix_qwen8b_tuned_centred_075_blend.ipynb": (
        "the 0.628 blend, centred within prompt groups at alpha 0.75",
        {"model": "pool_glm_prefix_qwen8b_tuned_centred_075_blend", "assign": False},
    ),
    "submission_pool_glm_prefix_qwen8b_tuned_centred_09_blend.ipynb": (
        "the 0.628 blend, centred within prompt groups at alpha 0.9",
        {"model": "pool_glm_prefix_qwen8b_tuned_centred_09_blend", "assign": False},
    ),
    # The 0.645 notebook's inputs plus Qwen 3 14B (Models: qwen-lm/qwen-3, transformers 14b) and
    # the output of ntl-train-qwen14b-lora-pool. GPU T4 x2: the 14B is split over both.
    "submission_pool_glm_prefix_qwen8b_tuned_qwen14b_centred_blend.ipynb": (
        "the 0.645 blend plus the LoRA Qwen 3 14B, centred at alpha 0.5",
        {"model": "pool_glm_prefix_qwen8b_tuned_qwen14b_centred_blend", "assign": False},
    ),
    # The 0.645 notebook's inputs plus the output of ntl-train-qwen8b-group-pool. GPU T4 x2.
    "submission_pool_glm_prefix_qwen8b_tuned_group_centred_blend.ipynb": (
        "the 0.645 blend plus the group reader, centred at alpha 0.5",
        {"model": "pool_glm_prefix_qwen8b_tuned_group_centred_blend", "assign": False},
    ),
    # The 0.649 notebook's inputs plus the output of ntl-train-qwen8b-group-pool2. GPU T4 x2.
    "submission_pool_glm_prefix_qwen8b_tuned_group2_centred_blend.ipynb": (
        "the 0.649 blend plus the second-round group reader, centred at alpha 0.5",
        {"model": "pool_glm_prefix_qwen8b_tuned_group2_centred_blend", "assign": False},
    ),
    # The second-round notebook's inputs plus the output of ntl-train-qwen8b-group-host. GPU T4 x2.
    "submission_pool_glm_prefix_qwen8b_tuned_group_host_centred_blend.ipynb": (
        "the second-round blend plus the group reader's train.csv round, centred at alpha 0.5",
        {"model": "pool_glm_prefix_qwen8b_tuned_group_host_centred_blend", "assign": False},
    ),
    # The 0.649 notebook's inputs plus the output of ntl-fit-pool-tfidf and all 8 parts of the
    # Kaggle model andy2709/kimi-k3-int3-t4. GPU T4 x2. Run experiment_kimi_reader.ipynb first.
    "submission_pool_glm_kimi_centred_blend.ipynb": (
        "the 0.649 blend with a saved TF-IDF model, three GLM runs and a Kimi-K3 step, centred at alpha 0.5",
        {"model": "pool_glm_kimi_centred_blend", "assign": False},
    ),
    # A probe, not a contender: the LoRA-tuned Qwen alone (0.547 on train.csv), to see whether
    # it holds up on the test prompts. Needs a GPU session, Qwen 3 4B and the output of
    # ntl-train-qwen-lora-pool attached; about 10 minutes.
    # The 0.581 blend plus the LoRA Qwen at weight 0.5; the same inputs as the blend above.
    "submission_pool_qwen_lora_light_blend.ipynb": (
        "the two-DeBERTa blend with the LoRA-tuned Qwen at a low weight",
        {"model": "pool_qwen_lora_light_blend", "assign": False},
    ),
    "submission_qwen_lora.ipynb": (
        "the LoRA-tuned Qwen alone",
        {"model": "qwen_lora_pool", "assign": False},
    ),
}

# Notebooks that run an experiment instead of writing a submission:
# file name -> (title, what it does, code of the last cell)
EXPERIMENTS = {
    # Needs a GPU session, deberta-v3-base and the open pool dataset attached.
    # Its output (the trained model) is an input of later submission notebooks.
    "train_deberta_pool.ipynb": (
        "DeBERTa trained on the public open pool",
        "then fine-tune DeBERTa-v3-base on the public open pool, save it, and score it on "
        "`train.csv`. This trains a model for later submissions: do not submit it.",
        "from src.pool_encoder import main\n\nmain()",
    ),
    # The same with about twice the passages and 3 epochs instead of 2: about 2.5 hours on a
    # T4, against 51 minutes for the first run, whose loss was still falling.
    "train_deberta_pool_long.ipynb": (
        "DeBERTa trained longer on the public open pool",
        "then fine-tune DeBERTa-v3-base on up to 8,000 open-pool passages per model (about "
        "136,000) for 3 epochs, save it, and score it on `train.csv`. This trains a model for "
        "later submissions: do not submit it.",
        'from src.pool_encoder import main\n\nmain(name="deberta_pool_long", per_label=8000, epochs=3)',
    ),
    # Up to 12,000 passages per model (about 192,000) for 3 epochs, about 3.2 hours on a T4.
    # The loss is weighted per model: the smallest two have only 3,500 and 4,600 passages.
    "train_deberta_pool_big.ipynb": (
        "DeBERTa trained on most of the public open pool",
        "then fine-tune DeBERTa-v3-base on up to 12,000 open-pool passages per model (about "
        "192,000) for 3 epochs, with the loss weighted so every model counts the same, save "
        "it, and score it on `train.csv`. This trains a model for later submissions: do not "
        "submit it.",
        'from src.pool_encoder import main\n\n'
        'main(name="deberta_pool_big", per_label=12000, epochs=3, balanced=True)',
    ),
    # Needs a GPU session (one T4 is used), the open pool attached and internet ON: it downloads
    # DeBERTa-v3-large from Hugging Face. Up to 8,000 passages per model (about 136,000) for 2
    # epochs; the large model costs about 3 times the base, so expect 5-7 hours. The log prints
    # the time left; the run stops at 9 hours and still saves.
    "train_deberta_pool_large.ipynb": (
        "DeBERTa-v3-large trained on the public open pool",
        "then download DeBERTa-v3-large and fine-tune it on up to 8,000 open-pool passages per "
        "model (about 136,000) for 2 epochs, with the loss weighted so every model counts the "
        "same, save it, and score it on `train.csv`. This trains a model for later submissions: "
        "do not submit it.",
        'from src.pool_encoder import download_pretrained, main\n\n'
        'main(name="deberta_pool_large", per_label=8000, epochs=2, balanced=True, lr=1e-5,\n'
        '     gradient_checkpointing=True, pretrained=download_pretrained("microsoft/deberta-v3-large"))',
    ),
    # As train_deberta_pool_large.ipynb (GPU session, the open pool attached, internet ON), on
    # the pool after it doubled: about 202,000 passages for 2 epochs, about 8 hours; it stops at
    # 9.5 hours and still saves.
    "train_deberta_pool_large2.ipynb": (
        "DeBERTa-v3-large trained on the larger open pool",
        "then download DeBERTa-v3-large and fine-tune it on up to 12,000 open-pool passages per "
        "model for 2 epochs, drawn with the pool's own weight `w`, without the passages the "
        "pool flags as close to `train.csv`'s prompts or as generated through Kaggle's "
        "Benchmarks proxy after the staff's ruling, and with kimi-k3 from reasoning \"high\" "
        "only; save it and score it on `train.csv`. This trains a model for later submissions: "
        "do not submit it.",
        'from src.pool_encoder import download_pretrained, main\n\n'
        'main(name="deberta_pool_large2", per_label=12000, epochs=2, balanced=True, lr=1e-5,\n'
        '     gradient_checkpointing=True, time_limit_hours=9.5, weight="w", clean=True, kimi=("high",),\n'
        '     pretrained=download_pretrained("microsoft/deberta-v3-large"))',
    ),
    # Needs a GPU session, Qwen 3 4B (Models: qwen-lm/qwen-3, transformers 4b) and the open
    # pool dataset attached; not deberta-v3-base. One epoch over about 71,500 passages; the
    # log prints the time left every 100 steps, and the run stops at 8 hours and still saves.
    "train_qwen_lora_pool.ipynb": (
        "Qwen 3 4B fine-tuned with LoRA on the public open pool",
        "then fine-tune the first 18 layers of Qwen 3 4B with LoRA on up to 4,000 open-pool "
        "passages per model (about 71,500), save the LoRA weights, and score it on "
        "`train.csv`. This trains a model for later submissions: do not submit it.",
        'from src.pool_encoder import build_pool_qwen_lora, main\n\n'
        'main(name="qwen_lora_pool", build=build_pool_qwen_lora)',
    ),
    # Needs a GPU session, Qwen 3 8B and the open pool attached. About 7 hours.
    "train_qwen8b_lora_pool.ipynb": (
        "Qwen 3 8B fine-tuned with LoRA on the public open pool",
        "then fine-tune the first 18 layers of Qwen 3 8B with LoRA on up to 4,000 open-pool "
        "passages per model (about 71,500), save the LoRA weights, and score it on "
        "`train.csv`. This trains a model for later submissions: do not submit it.",
        'from src.pool_encoder import build_pool_qwen8b_lora, main\n\n'
        'main(name="qwen8b_lora_pool", build=build_pool_qwen8b_lora)',
    ),
    # Needs GPU T4 x2 (the model is split over both), Qwen 3 14B (Models: qwen-lm/qwen-3,
    # transformers 14b) and the open pool attached. About 8 hours; stops at 9.5 and still saves.
    "train_qwen14b_lora_pool.ipynb": (
        "Qwen 3 14B fine-tuned with LoRA on the public open pool, read from 5 layers",
        "then fine-tune the first 24 layers of Qwen 3 14B with LoRA on up to 3,000 open-pool "
        "passages per model (about 54,000), reading each passage from layers 8, 12, 16, 20 "
        "and 24, save the LoRA weights, and score it on `train.csv`. This trains a model for "
        "later submissions: do not submit it.",
        'from src.pool_encoder import build_pool_qwen14b_lora, main\n\n'
        'main(name="qwen14b_lora_pool", build=build_pool_qwen14b_lora, per_label=3000)',
    ),
    # Needs a GPU session, Qwen 3 8B and the open pool (version 14 or later) attached. About 6
    # hours of training (stops at 7 and still saves), then about half an hour of scoring.
    "train_qwen8b_group_pool.ipynb": (
        "a group reader: Qwen 3 8B reading up to four passages of one prompt at once",
        "then fine-tune the first 18 layers of Qwen 3 8B with LoRA on up to 3,500 open-pool "
        "passages per model, read in chunks of up to four passages that answer the same prompt, "
        "with kimi-k3 limited to passages generated with reasoning on; save the LoRA weights and "
        "score it on `train.csv` read alone and in prompt groups. This trains a model for later "
        "submissions: do not submit it.",
        "from src.group_encoder import main\n\ntable = main()\ntable",
    ),
    # Needs a GPU session, Qwen 3 8B, the open pool and the output of ntl-train-qwen8b-group-pool
    # attached. About 9 hours of training (stops at 10.3 and still saves), then half an hour of scoring.
    "train_qwen8b_group_pool2.ipynb": (
        "a second round of the group reader, on pool passages it has not seen",
        "then continue the group reader of `train_qwen8b_group_pool.ipynb` for one more epoch on "
        "up to 5,500 open-pool passages per model that it was not trained on, drawn with the "
        "prompts that have several passages first so that more of them are read in groups; save "
        "the LoRA weights and score it on `train.csv` read alone and in prompt groups. This trains "
        "a model for later submissions: do not submit it.",
        'from src.group_encoder import main\n\n'
        'table = main(name="qwen8b_group_pool2", start="qwen8b_group_pool", per_label=5500)\ntable',
    ),
    # Needs a GPU session, Qwen 3 8B, the open pool and the output of ntl-train-qwen8b-group-pool2
    # attached. About 4 hours: five fold copies and one on all of train.csv.
    "train_qwen8b_group_host.ipynb": (
        "a last round of the group reader, on train.csv itself",
        "then continue the group reader of `train_qwen8b_group_pool2.ipynb` on `train.csv`, read "
        "three times in new chunks of one prompt's passages and mixed with a few open-pool "
        "passages it has not seen: five times on four fifths of the prompts, each copy scoring "
        "the fifth it did not see, then once on all of `train.csv`, which is saved. This trains a "
        "model for later submissions: do not submit it.",
        "from src.host_round import main\n\ntable = main()\ntable",
    ),
    # Needs a GPU session, Qwen 3 8B and the output of ntl-train-qwen8b-lora-pool attached.
    # About 4 hours.
    "train_qwen8b_lora_tuned.ipynb": (
        "the LoRA Qwen 3 8B trained further on train.csv",
        "then continue training the pool-trained LoRA Qwen 3 8B on `train.csv`: per fold on the "
        "other four folds (two learning rates), scoring the held-out fold, then on all of "
        "`train.csv` with the better rate, and save it. This trains a model for later "
        "submissions: do not submit it.",
        'from src.train_finetune import main\n\n'
        'main()',
    ),
    # Needs GPU T4 x2, Qwen 3 4B (Models: qwen-lm/qwen-3, transformers 4b) and the open pool
    # attached. About 2.5 hours of training on one T4 (stops at 5 hours and still saves), then
    # under an hour scoring every train.csv passage under all 18 tags on both T4s. Its output
    # (the LoRA weights and the train.csv scores) is an input of a later submission.
    "train_class_lm.ipynb": (
        "a class-tagged language model trained on the public open pool",
        "then train Qwen 3 4B with LoRA to continue a tag naming the model (\"Model: "
        "gpt-5.6-luna\") with that model's passages, on 1,000 open-pool passages per model, save "
        "the LoRA weights, and score every `train.csv` passage under each of the 18 tags. This "
        "trains a model for later submissions: do not submit it.",
        "from src.class_lm_experiment import main\n\nmain()",
    ),
    # Needs GPU T4 x2 and, attached: the output of the public notebook
    # estopadilla/ntl-glm-likelihood-train (the compiled ntl-segrun) and the segment datasets
    # jinghengwu/ntl-flash-iq3xxs-segs, ntl-glm53-iq3xxs-segs-a and ntl-glm53-iq3xxs-segs-b.
    # About an hour. Its output (the train features) is an input of a later submission.
    "train_glm_likelihood.ipynb": (
        "likelihood under GLM-5.3-Flash and GLM-5.3",
        "then score every `train.csv` passage under GLM-5.3-Flash and GLM-5.3 with José Padilla's "
        "public `ntl-segrun` (a llama.cpp patch that runs the models one layer segment at a time), "
        "save the features and cross-validate a classifier on them. This is an experiment: do not "
        "submit it.",
        "from src.glm_experiment import main\n\ntable = main()\n"
        'table.sort_values("cv_mean", ascending=False)',
    ),
    # Needs a GPU session, deberta-v3-base and the open pool attached. Trains three DeBERTa
    # family specialists (about 1.5 hours) and their TF-IDF and style counterparts. Its output
    # (the saved specialists) is an input of a later submission.
    "train_family_specialists.ipynb": (
        "family specialists trained on the public open pool",
        "then train, for the GPT, Gemini and Claude families, a DeBERTa and TF-IDF and style "
        "models on open-pool passages of that family only, save the DeBERTas and score all on "
        "`train.csv`. This trains models for later submissions: do not submit it.",
        "from src.family_experiment import main\n\ntable = main()\ntable",
    ),
    # CPU is enough. Needs the open pool dataset attached (crtproduction/name-that-llm-open-pool).
    "experiment_open_pool.ipynb": (
        "training on the public open pool",
        "then train the TF-IDF and style models on the public open pool of extra passages "
        "and score them on `train.csv`. This is an experiment: do not submit it.",
        "from src.pool_experiment import main\n\ntable = main()\n"
        'table.pivot(index="variant", columns="model", values="score").round(4)',
    ),
    # CPU is enough. Needs the open pool dataset attached. Four TF-IDF fits on about 144,000
    # passages each, two at a time: about 4 hours. Its output (the saved models) is an input of
    # later submission notebooks.
    # GPU T4 x2, all 8 parts of the Kaggle model andy2709/kimi-k3-int3-t4 and the dataset
    # droak12/ntl-four-model-likelihoods attached. About an hour.
    "experiment_kimi_reader.ipynb": (
        "the Kimi-K3 reader, timed and checked against published scores",
        "then score 800 `train.csv` passages under Kimi-K3 (every kimi-k3 passage and a random "
        "sample of the others), time it, and compare the features with the ones built from "
        "Oak's published per-token scores, which the stored kimi-k3 classifier was fitted on. "
        "This is a check before a submission relies on the reader: do not submit it.",
        "from src.kimi_reader_check import main\n\ntable = main()",
    ),
    # CPU or GPU T4 x2 session; all parts of the Kaggle model andy2709/kimi-k3-int3-t4 attached. About 8 minutes.
    "experiment_read_speed.ipynb": (
        "how fast a session reads the Kimi-K3 weights",
        "then time the Kimi reader's own reading code on one layer, alone and with the GPUs "
        "kept busy, and plain reads of the Kimi-K3 weight files in a few patterns (one stream, "
        "many streams in one file, several files), since the Kimi reader's pass takes as long "
        "as its reads. A measurement: do not submit it.",
        "from src.read_speed import main\n\nresults = main()",
    ),
    "fit_pool_tfidf.ipynb": (
        "the pool TF-IDF model, fitted ahead of the submissions",
        "then print what the open pool holds, fit the pool TF-IDF model on `train.csv` plus "
        "8,000 pool passages per model and save it, so a submission loads it instead of fitting "
        "it for 94 minutes, and do the same with the sample drawn by the pool's own weight "
        "`w`; both samples are also fitted without `train.csv` and scored on it. This fits "
        "models for later submissions: do not submit it.",
        "from src.pool_fit import main\n\ntable = main()\ntable.iloc[:, :3]",
    ),
    # CPU is enough. Needs the open pool dataset attached, version 14 or later (it has the
    # gen_reasoning column). Three TF-IDF fits on about 45,000 passages each.
    "experiment_kimi_reasoning.ipynb": (
        "which open-pool kimi-k3 passages match the real ones",
        "then train the TF-IDF and style models on the public open pool three times, with all "
        "of its kimi-k3 passages, with only those generated with reasoning on, and with all but "
        "those generated with reasoning off, and score each on `train.csv`. This is an "
        "experiment: do not submit it.",
        "from src.kimi_experiment import main\n\ntable = main()\n"
        'table.drop(columns="kimi_taken_for").round(4)',
    ),
    # Needs a GPU session and an open language model (e.g. Qwen 3) attached.
    "experiment_llm_features.ipynb": (
        "features from a frozen language model",
        "then extract language-model features for `train.csv` and cross-validate them. "
        "This is an experiment: do not submit it.",
        "from src.llm_experiment import main\n\ntable = main()\n"
        'table.sort_values("cv_mean", ascending=False)',
    ),
}

INTRO = """# Name That LLM: {title}

Generated by `python -m src.build_notebook` from
https://github.com/Dana-Lev/name-that-llm. The cells below recreate the `src/`
package, {what}"""

SUBMISSION = "then fit on `train.csv` and write `submission.parquet`."

RUN = """from src.predict import make_submission

# Under 100 test passages (Kaggle's 3-passage sample) only the inputs are checked
# and a placeholder is written; the scoring rerun on the hidden test set runs it all.
submission = make_submission(model={model!r}, assign={assign!r}, quick_below=100)
submission["model"].value_counts()"""


def cell(kind, text):
    lines = text.splitlines(keepends=True)
    if kind == "markdown":
        return {"cell_type": "markdown", "metadata": {}, "source": lines}
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": lines,
    }


def build(title, what, last_cell):
    cells = [cell("markdown", INTRO.format(title=title, what=what))]
    texts = {source: (ROOT / source).read_text() for source in SOURCES}
    # %%writefile refuses an empty body, so the setup cell creates empty files.
    empty = [source for source in SOURCES if not texts[source].strip()]
    folders = sorted({str(Path(source).parent) for source in SOURCES})
    setup = (
        "from pathlib import Path\n\n"
        f"for folder in {folders!r}:\n"
        "    Path(folder).mkdir(parents=True, exist_ok=True)\n"
        f"for empty_file in {empty!r}:\n"
        "    Path(empty_file).touch()"
    )
    cells.append(cell("code", setup))
    for source in SOURCES:
        if source not in empty:
            cells.append(cell("code", f"%%writefile {source}\n{texts[source]}"))
    cells.append(cell("code", last_cell))
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


def render(name):
    if name in EXPERIMENTS:
        notebook = build(*EXPERIMENTS[name])
    else:
        title, arguments = NOTEBOOKS[name]
        notebook = build(title, SUBMISSION, RUN.format(**arguments))
    return json.dumps(notebook, indent=1) + "\n"


if __name__ == "__main__":
    for name in [*NOTEBOOKS, *EXPERIMENTS]:
        (ROOT / "notebooks" / name).write_text(render(name))
        print(f"wrote notebooks/{name}")
