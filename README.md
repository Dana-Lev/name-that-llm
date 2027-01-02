# Name That LLM

Our entry for the Kaggle competition [Name That LLM](https://www.kaggle.com/competitions/name-that-llm):
given a short passage (40–250 words), predict which of 18 language models wrote it. The metric is
balanced accuracy.

This is a project for the Workshop in Machine Learning and Data Analysis (0368-3548) at Tel Aviv
University, Fall 2026–27. The schedule and roles are in [PLAN.md](PLAN.md); the proposal is in
[docs/](docs/).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download the competition files from the
[Data page](https://www.kaggle.com/competitions/name-that-llm/data) (you must accept the
competition rules first) and put `train.csv` and `test.csv` in `data/`. The data is not committed.

## Run

```bash
python -m pytest tests                              # checks the pipeline on synthetic data
python -m src.train --model tfidf_style_blend --owner <your name>
```

`src.train` cross-validates one model from `src/models/__init__.py`. It prints balanced accuracy per
fold, saves out-of-fold probabilities to `oof/`, and appends rows to `experiments.csv`.

## Method so far

1. **TF-IDF model.** Word and character n-gram counts into logistic regression.
2. **Style model.** 48 hand-made features (sentence lengths, punctuation rates, formatting) into
   logistic regression.
3. **Blend.** The two models' log-probabilities are added, with the style model at half weight.
4. **One model per prompt.** In `train.csv` no prompt has two passages from the same model. We
   group the test passages by topic to recover the prompts, then choose the labelling of each group
   in which no model repeats (`src/prompts.py`). This assumes the hidden test set is built like the
   training set. The leaderboard says it is not: this step added nothing there (0.355 with it,
   0.356 without), most likely because the test set has few passages per prompt.
5. **Fine-tuned DeBERTa.** The pretrained `microsoft/deberta-v3-base` encoder with one linear layer
   on top, all weights trained for 6 epochs (`src/models/transformer.py`). Added to the blend at
   half weight.
6. **Features from a frozen language model.** Each passage is run through Qwen 3 4B without
   training it; the hidden vectors of an early layer, averaged over the passage, go into logistic
   regression (`src/features/llm.py`). The features were extracted on Kaggle's GPU by
   `notebooks/experiment_llm_features.ipynb`. Added to the blend at half weight.

| Model | Plain | With one model per prompt | Public leaderboard (plain) |
|---|---|---|---|
| Style features only | 0.282 | 0.334 | |
| DeBERTa only | 0.341 | 0.473 | |
| TF-IDF only | 0.343 | 0.450 | 0.351 |
| TF-IDF + style | 0.384 | 0.496 | 0.356 |
| TF-IDF + style + DeBERTa | 0.418 | | 0.391 |
| Qwen 3 4B features only | 0.379 | | |
| TF-IDF + style + DeBERTa + Qwen features | 0.447 | | 0.411 |
| TF-IDF trained on the open pool only (scored on all of train.csv) | 0.485 | | |
| Pool TF-IDF + style + DeBERTa + Qwen features | 0.538 | | 0.492 |
| DeBERTa trained on the open pool only (scored on all of train.csv) | 0.500 | | |
| Pool TF-IDF + style + pool DeBERTa + Qwen features | 0.573 | | 0.539 |
| DeBERTa trained longer on the open pool only (scored on all of train.csv) | 0.541 | | |
| Pool TF-IDF + style + longer pool DeBERTa + Qwen features | 0.578 | | 0.574 |
| DeBERTa on 194,000 pool passages, loss weighted per model (scored on all of train.csv) | 0.542 | | |
| Pool TF-IDF + style + both pool DeBERTas + Qwen features | 0.592 | | 0.581 |
| Qwen 3 4B, first 18 layers, LoRA-tuned on the open pool only (scored on all of train.csv) | 0.547 | | |
| LoRA Qwen alone, submitted | | | 0.537 |
| Pool TF-IDF + style + both pool DeBERTas + LoRA Qwen + Qwen features | 0.609 | | 0.570 |
| As the 0.581 blend, plus LoRA Qwen at weight 0.5 | 0.599 | | 0.579 |
| Likelihood under GLM-5.3-Flash and GLM-5.3 only (glm-5.3 recall 0.62, glm-5.3-flash 0.59) | 0.227 | | |
| The 0.581 blend, plus GLM likelihood on the 30% of passages it finds most GLM-like | 0.626 | | 0.606 |
| As above, plus family specialists re-splitting GPT, Gemini and Claude (weights chosen on the other 4 folds) | 0.627 | | |
| The GLM blend, its predictions balanced over the 18 models without labels, fold by fold | 0.647 | | 0.608 |
| The GLM blend with fixed per-model offsets learned on the other folds (no assumption about the test set's make-up) | 0.641 | | 0.609 |
| DeBERTa-v3-large trained on the open pool only (scored on all of train.csv) | 0.558 | | |
| The GLM blend with DeBERTa-v3-large in place of the longer base DeBERTa (weights picked on the other folds) | 0.649 | | 0.609 |
| As above, plus fixed per-model offsets (any strength from 0.25 to 1, picked on the other folds: 0.649; not submitted, the large DeBERTa's balanced loss already removed most of the lean) | 0.651 | | |
| The large-DeBERTa GLM blend with both GLM models also run under a second prompt prefix (C and weight picked on the other folds) | 0.661 | | 0.624 |
| Qwen 3 8B, first 18 layers, LoRA-tuned on the open pool only (scored on all of train.csv) | 0.567 | | |
| The two-prefix GLM blend plus the LoRA Qwen 8B (its weight, the DeBERTas' and the GLM weight picked on the other folds; at weight 1 with the rest unchanged: 0.674, better in 4 of 5 folds) | 0.669 | | |
| The two-prefix GLM blend plus the LoRA Qwen 8B at weight 1, the rest unchanged | 0.674 | | 0.626 |
| The Qwen 8B LoRA trained 2 more epochs on train.csv (each fold on the other four; lr 5e-5, 1.5e-4 scored 0.583) | 0.586 | | |
| The 0.626 blend with that 8B in place of the pool-only one, still at weight 1 (better in 3 of 5 folds) | 0.677 | | 0.628 |
| The 0.628 blend centred within prompt groups found by clustering (alpha 0.25; better in 5 of 5 folds) | 0.693 | | 0.638 |
| As above with alpha 0.5 | 0.700 | | 0.645 |
| As above with alpha 0.75 | 0.704 | | 0.644 |
| As above with alpha 0.9 | 0.710 | | 0.637 |
| Qwen 3 14B, first 24 layers read from 5 of them, LoRA-tuned on the open pool only (scored on all of train.csv) | 0.570 | | |
| The alpha 0.5 centred blend plus the LoRA Qwen 3 14B at weight 1 (better in 5 of 5 folds) | 0.714 | | 0.633 |
| The alpha 0.5 centred blend plus the group reader (Qwen 3 8B reading a prompt's passages together) at weight 1 (better in 5 of 5 folds) | 0.711 | | 0.649 |
| The 0.649 blend plus the group reader after a second round on unseen pool passages, at weight 2 (better in 4 of 5 folds) | 0.720 | | 0.649 |
| The round 2 blend plus the group reader after a last round on `train.csv`, the two later readers at weight 1 each (better in 4 of 5 folds, inside the noise) | 0.725 | | 0.649 |

Balanced accuracy, mean of 5 prompt-grouped folds; the standard deviation across folds is 0.01–0.03.
Random guessing scores 0.056.

7. **More training data.** The public open pool
   ([crtproduction/name-that-llm-open-pool](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool),
   CC BY-SA 4.0) has about 226,000 extra passages generated by other participants from the same 18
   models; the competition rules allow public external data. TF-IDF trained on up to 8,000 pool
   passages per model, with no passage from `train.csv`, scores 0.485 on `train.csv`, against 0.344
   for TF-IDF trained on `train.csv` itself (`src/pool.py`, `src/pool_experiment.py`). The pool's
   labels are its sources' claims and were not re-verified.

## Submit

Kaggle runs submissions with internet off, so each submission notebook carries a copy of the code
it needs. The notebooks are generated from `src/`; never edit them by hand.

```bash
python -m src.build_notebook                        # rewrites the notebooks in notebooks/
```

| Notebook | What it submits |
|---|---|
| `submission_tfidf_logreg.ipynb` | TF-IDF model |
| `submission_blend.ipynb` | Blend |
| `submission_blend_assign.ipynb` | Blend with one model per prompt |
| `submission_pool_blend.ipynb` | All four models, TF-IDF trained on the open pool too. Needs a GPU session, `deberta-v3-base`, Qwen 3 4B and the open pool dataset attached |
| `submission_pool_deberta_blend.ipynb` | TF-IDF and DeBERTa trained on the open pool, plus style and Qwen features. Needs a GPU session, Qwen 3 4B, the open pool dataset and the output of `ntl-train-deberta-pool` attached |
| `submission_pool_two_deberta_blend.ipynb` | As above with both the longer and the big pool DeBERTa. Needs a GPU session, Qwen 3 4B, the open pool dataset and the outputs of `ntl-train-deberta-pool-long` and `ntl-train-deberta-pool-big` attached |
| `submission_pool_qwen_lora_blend.ipynb` | As above plus the LoRA-tuned Qwen. Also needs the output of `ntl-train-qwen-lora-pool` attached |
| `submission_pool_qwen_lora_light_blend.ipynb` | The 0.581 blend plus the LoRA-tuned Qwen at weight 0.5. Same inputs as the row above |
| `submission_pool_glm_blend.ipynb` | The 0.581 blend, then GLM likelihood on the 30% of test passages it finds most GLM-like. Needs GPU T4 x2 and, besides the 0.581 blend's inputs, the outputs of `ntl-train-glm-likelihood` and `estopadilla/ntl-glm-likelihood-train` and the three GLM segment datasets |
| `submission_pool_glm_balanced_blend.ipynb` | The GLM blend with its test predictions balanced so every model gets the same average probability (`src/models/balance.py`); assumes the test set, like `train.csv`, has about as many passages of each model. Same inputs as the row above |
| `submission_pool_glm_offset_blend.ipynb` | The GLM blend with fixed per-model offsets learned once on `train.csv` (`src/models/offsets.py`, fitted by `src/offset_experiment.py`), so it doesn't depend on how many passages of each model the test set has. Same inputs as the GLM blend |
| `submission_pool_glm_large_blend.ipynb` | The GLM blend with the large pool DeBERTa at weight 1 in place of the longer base one, and the big base one at 0.5 (`src/large_blend_experiment.py`). Same inputs as the GLM blend, with the output of `ntl-train-deberta-pool-large` in place of `ntl-train-deberta-pool-long` |
| `submission_qwen_lora.ipynb` | The LoRA-tuned Qwen alone, to check it on the test prompts. Needs a GPU session, Qwen 3 4B and the output of `ntl-train-qwen-lora-pool` attached |
| `submission_full_blend.ipynb` | All four models. Needs a GPU session, `deberta-v3-base` and Qwen 3 4B attached |
| `submission_deberta_blend.ipynb` | Blend with fine-tuned DeBERTa. Needs a GPU session and `deberta-v3-base` attached as an input |

Upload a notebook to the competition on Kaggle, attach the competition data, keep internet off,
save a version and submit it.

`train_deberta_pool.ipynb` is not a submission: it fine-tunes DeBERTa-v3-base on about 70,000
open-pool passages (GPU, `deberta-v3-base` and the open pool attached), scores it on all of
`train.csv`, and saves the model as notebook output for later submissions to load.
`train_deberta_pool_long.ipynb` does the same with up to 8,000 passages per model (about 136,000)
and 3 epochs, about 2.5 hours. `train_deberta_pool_big.ipynb` uses up to 12,000 per model (about
192,000), with the loss weighted so the two models with under 5,000 pool passages count as much as
the rest; about 3.2 hours. `train_qwen_lora_pool.ipynb` fine-tunes the first 18 layers of Qwen 3 4B
with LoRA (rank 16 on every linear layer, written in `src/models/transformer.py`) on about 71,500
pool passages in 3.7 hours; it needs Qwen 3 4B and the open pool attached and saves only the LoRA
weights, which a submission loads on top of the attached Qwen 3 4B. `train_qwen8b_lora_pool.ipynb`
does the same with the first 18 of Qwen 3 8B's 36 layers, on the same passages, so the two sizes
compare directly; each layer is about 1.9 times the work, so about 7 hours. `train_qwen8b_lora_tuned.ipynb`
(`src/train_finetune.py`) trains that 8B model further on `train.csv`, which no pool model has seen:
for each fold on the other four, scoring the held-out fold so the result compares with the model as it
was, at two learning rates, then on all of `train.csv` with the better one; it took 3.8 hours.
`train_qwen14b_lora_pool.ipynb` trains a LoRA on the first 24 of Qwen 3 14B's 40 layers. Those layers
weigh about 17 GB in 16 bits, more than one T4 holds, so the model is split over both T4s (the first 11
layers on one, the other 13 on the second). It reads each passage from the outputs of layers 8, 12, 16,
20 and 24, each averaged over the passage and scaled to the same size, instead of from the last layer
only; reading several layers is an idea of the public notebook
[areebbb/0-735-the-model-lineup](https://www.kaggle.com/code/areebbb/0-735-the-model-lineup), and the
code is ours. Each of its layers costs about 1.5 times an 8B layer, so it trains on 3,000 pool passages
per model (about 54,000); it took 8.8 hours. The first two runs, at the 8B's learning rate of 2e-4,
stopped at step 335 with a NaN loss: in 16 bits, one layer's output passed the largest representable
number, 65,504. The third run halved the rate and keeps every layer's output inside the 16-bit range
(`guard_fp16_layers`, the same guard T5 uses); its log shows layer 7 reaching that limit again and
again from step 700 on, so the guard was needed. Alone it scores 0.570 on `train.csv`, about the
same as the 8B trained on the pool (0.567), but the two name the same model for only 66% of passages.
`submission_pool_glm_prefix_qwen8b_tuned_qwen14b_centred_blend.ipynb` adds it at weight 1 to the
alpha 0.5 centred blend: 0.714 on `train.csv` against 0.700, better in all 5 folds. On the public
leaderboard it lost: 0.633 against 0.645 without the 14B. The gain on `train.csv` did not carry over
to the test set, so the 14B is left out of the final submissions. `train_deberta_pool_large.ipynb`
fine-tunes DeBERTa-v3-large, about 3 times the base model's size, on up to 8,000 pool passages per
model for 2 epochs with the per-model loss weight; it needs internet on, since it downloads the
weights, and recomputes activations in the backward pass so the model fits on one T4. A submission notebook loads
each trained model by the name of its output folder, loads it only while it predicts, and stops if
one it needs is missing.

`train_glm_likelihood.ipynb` scores every `train.csv` passage under two of the 18 models
themselves, GLM-5.3-Flash and GLM-5.3, and cross-validates a classifier on the result
(`src/features/glm.py`, `src/glm_experiment.py`). A model gives its own text higher probability,
and the two GLM labels are our weakest (recall 0.20 and 0.37). The open weights (118 GB for Flash
alone) do not fit on Kaggle's GPUs, so they run one layer segment at a time with José Padilla's
`ntl-segrun`, a patched llama.cpp (see Credits). It needs GPU T4 x2 and, attached, the output of
his notebook and the three segment datasets; about an hour.

`submission_pool_glm_prefix_large_blend.ipynb` runs the GLM models twice on the passages the blend
flags: once as above, with the passage as the answer to an empty user turn, and once as the answer to
a user turn asking for a paragraph of about its word count (prvsiyan's prefix, scored on all of
`train.csv` in José Padilla's public notebook ntl-glm-prefix-ab). On `train.csv` the second prefix
alone scores 0.654 and both together 0.661, better in 4 of 5 folds than the first prefix alone
(0.649). The train features of the second prefix exist only in two versions of that notebook's
output, so `src/glm_prefix_experiment.py` fits the classifiers here and stores them in
`src/models/glm_prefix_member.json`; the submission reads them and needs no train features. It runs
the second prefix first, and if time runs short it uses a classifier for the runs that finished.

`submission_pool_glm_prefix_qwen8b_blend.ipynb` is the same blend with the LoRA-tuned Qwen 3 8B added
at weight 1 and the GLM step unchanged: 0.674 on `train.csv` against 0.662, better in 4 of 5 folds.
The weight stays at 1, below the best local one, because the 4B LoRA's local gain turned into a
loss on the public board. It needs the two-prefix blend's inputs plus Qwen 3 8B and the output of
`train_qwen8b_lora_pool.ipynb`; the 4B, which the feature model uses, is told apart by its width.

`submission_pool_glm_prefix_qwen8b_tuned_blend.ipynb` is that blend with the 8B from
`train_qwen8b_lora_tuned.ipynb` in its place, still at weight 1: 0.677 on `train.csv` against 0.674.
It needs the same inputs with the output of that notebook in place of `train_qwen8b_lora_pool.ipynb`.

`submission_pool_glm_prefix_qwen8b_tuned_centred_blend.ipynb` is the 0.628 blend with its test
predictions centred within prompt groups (`src/models/centred.py`). The passages are grouped by topic
words as in step 4 (`src.prompts.cluster_prompts`), and each passage loses a quarter of its group's
mean log-probability, so what the prompt does to every passage's scores cancels. Unlike step 4 it
forces nothing: two passages of a group can still get the same model. On `train.csv`, with groups found
by clustering, it scores 0.693 against 0.677, better in 5 of 5 folds. The test is not a full grid like
`train.csv`, so we also kept only 3, 5 or 9 passages of each prompt and clustered those: the gain was
0.009 to 0.015, and alpha 0.25 was the safest across those sizes (0.5 gains more on large groups and
less on small ones). It needs the same inputs as the 0.628 blend. It scored 0.638 on the public
board, up from 0.628: about two thirds of the local gain held, much more than balancing kept.
`submission_pool_glm_prefix_qwen8b_tuned_centred_strong_blend.ipynb` is the same with alpha 0.5:
0.700 on `train.csv` and 0.645 on the public board. It needs the same inputs.
`..._centred_075_blend.ipynb` and `..._centred_09_blend.ipynb` use alpha 0.75 and 0.9: 0.704 and 0.710
on `train.csv`. With only 3 passages per prompt, clustered, they lose 0.005 and 0.027 to alpha 0.5, so
they were bets that the test's prompt groups are large. The bets lost: 0.644 and 0.637 on the
public board. The public score peaks between alpha 0.5 and 0.75, like the run with 5 passages per
prompt, so the test's groups are probably smaller than `train.csv`'s 18.

`train_family_specialists.ipynb` trains, for each maker (GPT, Gemini, Claude), a DeBERTa and TF-IDF and
style models on open-pool passages of that maker's models only (`src/family_experiment.py`). Most of
the GLM blend's errors are within a family: on `train.csv` it splits a GPT passage among the five GPT
models correctly 0.649 of the time, and if it always did, the blend would score 0.717 instead of
0.626. `src/models/family_model.py` keeps the blend's total for the family and re-splits it with the
specialist's opinion. GPU, `deberta-v3-base` and the open pool attached; it saves the DeBERTas.
It did not help. No specialist alone splits its family as well as the blend (GPT 0.583 against
0.649, Gemini 0.623 against 0.672, Claude 0.686 against 0.740). Weights picked on all of `train.csv`
reach 0.635, but picked on 4 folds and scored on the fifth they add 0.0004: the specialists learn
from the same pool as the blend's DeBERTas and add little they do not already know.

`train_class_lm.ipynb` trains a generative classifier (`src/models/class_lm.py`,
`src/class_lm_experiment.py`). Qwen 3 4B with LoRA learns to continue a tag that names the model,
`Model: gpt-5.6-luna` followed by a blank line, with that model's passage, on 1,000 open-pool
passages per model. A passage then gets, for each of the 18 tags, log p(passage | tag) summed over
its tokens; the passage is tokenized once and each tag put in front, so every class scores the same
tokens. With equal priors the best tag is the most likely author, as in the GLM step, but for all 18
models and not only the two with public weights. It is aimed at the errors within a lab, 63% of the
blend's errors, so the notebook also reports how well it picks the right model when the lab is
known. Every `train.csv` passage is scored under all 18 tags (held out: the LM sees only the pool),
so blends can be tried locally before a submission spends GPU time on it. GPU T4 x2, Qwen 3 4B and
the open pool attached; it trains on one T4 and scores on both.
It did not help. Alone it scores 0.413 on `train.csv` (2.6 hours on Kaggle). When the lab is known it
picks the right model 0.502 of the time (GPT 0.468, Gemini 0.400, Claude 0.593), against 0.69-0.76 for the
blend: of the blend's 548 within-lab errors it gets 192 right, but it is wrong on 734 of the 1,646 the
blend gets right. Added to the 0.628 blend in every way tried (over all 18 models, within the lab, among
the blend's top 2-4 candidates; summed or per-token log-likelihood) the best weight reaches 0.678
against 0.677, and with the weight picked on the other four folds 0.674-0.677: no gain.

`experiment_kimi_reasoning.ipynb` (`src/kimi_experiment.py`) asks why kimi-k3 is our weakest model
(recall 0.39 in the 0.645 blend, mostly taken for gpt-5.5). The open pool records how each passage was
generated, and its author found that a classifier trained on `train.csv` recognises pool kimi-k3
passages far more often when they were generated with reasoning "high" (see Credits). The notebook
trains TF-IDF and style on 2,500 pool passages per model three times; the other 17 models' passages
are the same each time and only the kimi-k3 passages change. CPU, the open pool attached; 74 minutes.

| kimi-k3 passages used | TF-IDF, all 18 | TF-IDF, kimi-k3 recall | Style, kimi-k3 recall |
|---|---|---|---|
| Any (as all our pool models were trained) | 0.450 | 0.267 | 0.153 |
| Reasoning "high" only (3,663 in the pool) | 0.461 | 0.387 | 0.327 |
| "high", "default" or unknown | 0.454 | 0.327 | 0.167 |

With reasoning "high" only, 18 more of the 150 real kimi-k3 passages are found by TF-IDF and 26 more
by the style model, and kimi-k3's precision rises too (0.354 to 0.457 for TF-IDF). The pool's 6,993
passages generated with reasoning "low" were not tested on their own.

`train_qwen8b_group_pool.ipynb` (`src/group_encoder.py`, `src/models/group_reader.py`) trains a group
reader. Every reader so far sees one passage at a time, so it cannot tell what a passage owes to its
prompt from what it owes to its author; centring corrects the scores afterwards. The group reader puts
up to four passages that answer the same prompt in one input, one after the other. A language model
reads left to right, so each passage is read knowing the ones before it; each is averaged over its own
tokens and gets its own output and loss. When predicting, a prompt group (found by clustering, as for
centring) is read twice, in order and reversed, and the two log-probabilities are averaged. It is the
LoRA Qwen 3 8B of `train_qwen8b_lora_pool.ipynb` otherwise (first 18 layers, rank 16), so the two
compare. Its training passages come from the open pool grouped by prompt (`src.pool.sample_chunks`:
up to 3,500 per model, in chunks of 1 to 4 passages of one prompt), with kimi-k3 limited to passages
generated with reasoning "high" (`src.pool.keep_real_kimi`, see the table above). It scores `train.csv`
read alone, in clustered prompt groups, and in groups of at most 5, about the size the test set seems
to have. GPU, Qwen 3 8B and the open pool attached; about 5.5 hours. The pool gave 63,000 passages in 44,825
chunks (33,781 of one passage, 5,912 of two, 3,133 of three, 1,999 of four). The first run, at the
single reader's learning rate of 2e-4, stopped at step 1,962 of 11,207: the loss was not finite on 20
batches in a row although every trained weight was, the sign of a layer output past the 16-bit limit,
as in the first 14B runs. The second run uses the 14B's remedy (layer outputs kept inside the 16-bit
range, learning rate 1e-4). It ran to the end in 337 minutes; the largest layer output was 14,296,
far from the limit of 65,504, so the guard never had to act and the lower learning rate was what
mattered.

| How `train.csv` is read | Balanced accuracy |
|---|---|
| `qwen8b_lora_tuned`, each passage alone | 0.567 |
| group reader, each passage alone | 0.552 |
| group reader, clustered prompt groups | 0.581 |
| group reader, groups of at most 5 | 0.575 |

Reading in groups is worth +0.029 to the same model, close to the +0.024 of the write-up the idea
comes from. Inside the blend the picture is different. Added to the alpha 0.5 centred blend with the
tuned 8B kept, the group reader lifts 0.7002 to 0.711-0.714 at weights 1.0 to 1.5, better in 5/5 folds
(0.7143 with the weight picked on the other folds, groups of at most 5). But its read-alone scores gain
just as much (0.7139): after centring, the blend already has what group reading adds, and the gain is
that of a second, different 8B. Replacing the tuned 8B with the group reader loses. This is the size
and kind of local gain the 14B had (0.7139), which scored 0.633 on the public board against 0.645, so
it is not a public gain until submitted.

`submission_pool_glm_prefix_qwen8b_tuned_group_centred_blend.ipynb` is the 0.645 blend with the group
reader added at weight 1 (`SavedGroupReader` in `src/models/group_reader.py`): it clusters the test
passages into prompt groups, as centring does, and reads each group together. 0.711 on `train.csv`.
Needs GPU T4 x2 and the 0.645 notebook's inputs plus the output of `ntl-train-qwen8b-group-pool`.
On the public board it scored 0.649, our best so far, against 0.645 without the group reader. The
difference of 0.004 is too small to tell from chance on the public board's roughly 1,600 passages,
so it shows the group reader does not hurt there, not yet that it helps.

`train_qwen8b_group_pool2.ipynb` is a second round for the group reader. Since the 0.624 blend, three
more readers (the 8B, its tuned version, the group reader) added 0.004 on the public board together and
a larger model (the 14B) lost, while more pool data had been worth far more earlier (the DeBERTa went
from 0.500 to 0.541 on `train.csv` with twice the passages and more epochs). So this round adds data,
not size: the trained reader continues for one more epoch on up to 5,500 pool passages per model that
it has not seen (`src.pool.drop_used`; kimi-k3 and qwen3.8-max have too few unseen ones and repeat some). The sample is
drawn with the prompts that have several passages first (`grouped_first` in `src.pool.sample_chunks`),
because in the first round 54% of the passages were read alone, and the test passages mostly are not.
The head takes the same step as the rest, and each round saves the keys of the passages it used, so a
third round can leave them out too. GPU, Qwen 3 8B, the open pool and the output of
`ntl-train-qwen8b-group-pool` attached.

It trained on 97,163 pool passages in 46,948 chunks, 18% of the passages read alone, for 441 minutes.
On `train.csv` the reader went from 0.552 to 0.591 reading each passage alone, from 0.581 to 0.626 in
clustered prompt groups and from 0.575 to 0.632 in groups of at most 5.

In the blend the gain is much smaller than the reader's own. Added to the 0.649 blend at weight 2,
read in groups of at most 5 (`SavedGroupReader(..., small=5)`), it lifts `train.csv` from 0.711 to
0.720, better in 4 of 5 folds, with 89 passages fixed and 65 broken. Weights 1.5 to 3 land between
0.718 and 0.720, and replacing the first-round reader instead of joining it gives 0.719 to 0.721. The
largest changes are claude-fable-5 (recall 0.47 to 0.54) and gpt-5.6-terra (0.70 to 0.75) up, and
gpt-5.6-sol (0.57 to 0.51) and glm-5.3 (0.70 to 0.66) down. So most of what the reader learned in its
second round the blend already had from its other members. Averaging the reader's two group readings
does not help it (0.631), and the reader alone, centred at alpha 0.5, scores 0.654.

`submission_pool_glm_prefix_qwen8b_tuned_group2_centred_blend.ipynb` is the 0.649 blend plus this
reader. Needs GPU T4 x2 and the 0.649 notebook's inputs plus the output of
`ntl-train-qwen8b-group-pool2`. Submitted on 2026-12-30: 0.649 on the public leaderboard, the same as
without the second round.

`train_qwen8b_group_host.ipynb` gives the group reader a last round on `train.csv` itself
(`src/host_round.py`). The group reader has only seen the open pool, and for some models the pool is
not like the host's text: the pool-trained readers take 26 to 69 of the host's 150 glm-5.3 passages
for claude-fable-5, against 13 and 22 for the two small models trained on `train.csv`. The same step
took the single-passage 8B from 0.567 to 0.586 (`train_qwen8b_lora_tuned.ipynb`), which added 0.003 to
the blend, so the gain expected here is small. The round reads `train.csv` three times, each time cut
into new chunks of one prompt's passages, mixed with 60 unseen pool passages per model, at the
learning rate that was better for the single-passage 8B (5e-5). It runs six times: five on four
fifths of the prompts, each copy scoring the fifth it did not see, and once on all of `train.csv`
for a submission. GPU, Qwen 3 8B, the open pool and the output of `ntl-train-qwen8b-group-pool2`
attached. It ran on 2026-12-30 in 5.1 GPU hours (306 minutes of training). Scored by the five
copies that did not see the prompt, the reader goes from 0.591 to 0.608 read alone and from 0.626 to
0.635 read in clustered groups, and stays where it was in groups of at most 5 (0.629 against
0.632). That is the small gain the single-passage 8B also got. In the blend (local, 2026-12-30): next to the
round 1 and round 2 readers, with round 2 and this reader at weight 1 each, 0.725 against 0.720 for
the submitted blend, better in 3 or 4 of 5 folds depending on the reading; with the weights picked
on the other folds, 0.723. It fixes 35 passages and breaks 21 (2.8% of predictions change), so the
gain is inside the noise. In place of the round 2 reader it scores 0.719 to 0.722.

`submission_pool_glm_prefix_qwen8b_tuned_group_host_centred_blend.ipynb` is that blend: the three
group readers at weight 1 each, the last one read in the clustered groups as they are. Needs GPU
T4 x2 and the round 2 notebook's inputs plus the output of `ntl-train-qwen8b-group-host`.
Submitted on 2026-12-30: 0.649 on the public leaderboard again. The two later rounds added 0.009 and
0.005 locally and nothing publicly, so more rounds of this reader are not what moves the score.

### After 0.649: where the errors are, and the time budget (2026-12-31)

The three-reader blend makes 742 errors on `train.csv`, 460 of them inside the right lab. The true
model is among its top two guesses for 89% of the passages and among its top three for 95%. The
weakest models are gemini-3.7-flash (recall 0.42, mostly taken for gemini-3.8-flash), kimi-k3 (0.46,
taken for gpt-5.5 and claude-fable-5), claude-fable-5 (0.51) and gpt-5.6-sol (0.55). Every member
is near chance on gemini-3.7-flash against gemini-3.8-flash (AUC 0.56 to 0.68, against 0.85 to 0.96
for the other pairs inside a lab), so that pair is left alone.

**The submission's time.** The saved run of a full submission notebook with 3 test passages shows
where the 9 hours go. Fitting the pool TF-IDF model takes 94 minutes, every time. Reading the GLM
weights takes 3.2 hours over the four runs, against 1.8 hours the code assumed
(`COST` in `src/models/glm_model.py`, now corrected, with a second run of a model costed lower than
its first). With the old numbers the 0.649 submissions most likely started all four GLM runs and
lost the fourth to the clock. Locally that costs nothing: on `train.csv`
the first two runs do the work (0.671 without the GLM step, 0.678 with one run, 0.708 with two,
0.711 with three or four), and with the three readers two runs score the same as four (0.725). So
the unfinished run did not hold the score back, but nothing new fits into the notebook as it is.
Two changes make room: `fit_pool_tfidf.ipynb` fits the TF-IDF model ahead of time (CPU, about 4
hours, no GPU quota) and `SavedTfidf` in `src/models/pool_model.py` loads it in a submission,
which saves the 94 minutes; and the GLM step on two runs takes 3.4 hours for 1,200 passages
against 6.6 for four.

**Kimi-K3 likelihood (local test, not in a submission).** Open weights of Kimi-K3 are now on Kaggle,
and Oak published the per-passage likelihood of `train.csv` under four open models
([droak12/ntl-four-model-likelihoods](https://www.kaggle.com/datasets/droak12/ntl-four-model-likelihoods),
CC BY 4.0). A logistic regression "is it kimi-k3" on those scores, fitted on four folds and scored
on the fifth, has an AUC of 0.74 on the Kimi-K3 scores alone, 0.93 with the GLM-5.3 scores as a
reference, and 0.95 with Qwen3.8-Max as well: a passage's likelihood under one model says little
until it is compared with its likelihood under another. Its decision value, added to the kimi-k3
column of the 15% most kimi-like passages before centring, lifts the 0.649 blend from 0.711 to
0.719-0.721 (better in 5 of 5 folds, kimi-k3 recall 0.41 to 0.53-0.57 at precision 0.92) and the
three-reader blend from 0.725 to 0.730-0.732. The 15% hold 120 of the 150 real kimi-k3 passages.
Without the reference model the gain is 0.001 to 0.004. For the hidden test the models have to be
run inside the notebook, on the same weights and request as the published scores; that runner is
not built.

**Kimi-K3 through `ntl-segrun`: too weak (2026-12-31).** The Kimi-K3 files that `ntl-segrun` can run
as they are (xerneas's 23 segments of unsloth's UD-Q1_0 build, about 455 GB) keep the routed experts
at about 1 bit per weight. Gazz P published the scores of 1,934 train passages under them, all 150
kimi-k3 ones included
([teddybrown414/kimi-k3-likelihood-name-that-llm](https://www.kaggle.com/datasets/teddybrown414/kimi-k3-likelihood-name-that-llm),
CC BY 4.0), with our GLM step's 24 features. On those passages the same "is it kimi-k3" head with
the GLM-5.3 scores as a reference has an AUC of 0.74, against 0.93 with Oak's Kimi-K3 scores
(a 3-bit build); with either set, Padilla's GLM-5.3 features work as the reference as well as
Oak's (0.93 and 0.93). In the blend the 1-bit scores add 0.001, inside the noise, at a cost of
about 28 minutes of loading plus 10.8 seconds per passage. So the weak link is the 1-bit build,
and this route is dropped. A 2-bit build cut for `ntl-segrun` exists (46 segments, about 670 GB)
but needs changes to the runner that nobody has published and has no published train scores.

**Kimi-K3 with a 3-bit build: a step after the GLM step (2026-12-31).** The 3-bit scores are the
ones that work, so the step uses the weights behind them:
[andy2709/kimi-k3-int3-t4](https://www.kaggle.com/models/andy2709/kimi-k3-int3-t4) (Kimi-K3 with
its routed experts at 3 bits, 8 parts) read by Siddhant Rajhans's reader (`src/kimi_k3/`, see
Credits). The model is far larger than the T4s' memory, so the reader streams it: it keeps the
hidden states of all the passages, loads one layer's weights, runs every passage through that
layer, frees the weights and loads the next. A pass over the weights therefore costs the same
whether it carries 100 passages or 900, and one pass is all a submission can afford.

What we add (`src/features/kimi.py`, `src/models/kimi_model.py`, `src/kimi_step_experiment.py`):

- *Which passages.* The 20% the blend finds most kimi-like before the GLM step (about 800 of the
  hidden test, one pass). On `train.csv` they hold 124 of the 150 kimi-k3 passages.
- *Features.* The GLM step's features of the per-token scores, minus the five that need the rank
  of the true token, which this reader does not write: 19 per passage.
- *Reference.* A model's own text is likely under it, but so is any easy text, so the same passage
  is also scored under GLM-5.3. The GLM step's GLM-5.3 run already covers most of these passages
  (233 of 404 at 15%), and the rest are added to that run.
- *Classifier.* A logistic regression "is it kimi-k3" on the Kimi features, the GLM-5.3 features
  and their differences (62 features), fitted on Oak's published scores of `train.csv` under the
  same weights and request. AUC inside the 20%: 0.77 with the Kimi features alone, 0.93 with the
  reference. Its decision value times a weight is added to the passage's kimi-k3 log-probability.

On `train.csv`, with the classifier fitted on four folds and applied to the fifth, the 0.649 blend
goes from 0.7109 to 0.7224 (C 0.1, weight 2), better in 5 of 5 folds for every C and weight
tried; kimi-k3 recall goes from 0.41 to 0.61 at precision 0.90. Weight 3 scores 0.725 to 0.726
with precision 0.87; we keep 2, since local gains of this size have not carried over to the
public leaderboard in full. `pool_glm_kimi_centred_blend` is the 0.649 blend with this step, the
pool TF-IDF model loaded from `fit_pool_tfidf.ipynb`'s output instead of fitted in place (94
minutes saved) and three GLM runs instead of four (0.711 either way), which is where the time for
Kimi comes from. Not yet shown: that our run of the reader on Kaggle reproduces Oak's scores, and
how long a pass takes. `experiment_kimi_reader.ipynb` measures both on 800 `train.csv` passages
(GPU T4 x2, the 8 parts of the model and Oak's dataset attached).

**The reader's first run on Kaggle: slow reads (2026-12-31).** `experiment_kimi_reader.ipynb` found
all 94 weight files and ran, but read them at 0.05 GB/s: about 250 seconds a layer, which makes a
pass about 6.5 hours where the reader's author plans for 30 minutes. At that speed the step cannot
share a 9-hour submission with the GLM step. The time is all waiting for the disk (11,058 of
12,236 seconds at layer 48), not computing. `experiment_read_speed.ipynb` (`src/read_speed.py`)
then timed plain reads of the same files on a CPU session, on bytes not read before:

| Pattern | GB/s |
|---|---|
| one stream | 0.21 |
| 4 streams in one file | 0.34 |
| 32 streams in one file, 8 MB pieces (what the reader does), 5 minutes on end | 0.48 to 0.87, mostly 0.83 to 0.87 |

So the weights (NFS mounts) can be read at about 0.85 GB/s, a pass in about 25 minutes, and the
0.05 GB/s belongs to that GPU session, not to the files or the reader. Our GLM runs load at about
the speed of one stream (118 GB of Flash in 2,054 seconds, 0.06 GB/s), so they say nothing about
it.

The same measurement on a GPU T4 x2 session settled it. There the files come from another
file server (192.168.5.2; the CPU session's were on 192.168.14.2) and everything is slow:

| Pattern, GPU session | GB/s |
|---|---|
| one stream | 0.014 |
| 4 streams in one file | 0.038 |
| 8 files, one stream each | 0.041 |
| 32 streams, 8 MB pieces (what the reader does), 2 minutes on end | 0.039 to 0.040 |
| the reader's own reading code on one layer's experts, nothing else running | 0.041 |
| the same with both GPUs kept busy | 0.039 |

One stream is 15 times slower than on the CPU session, and more streams stop helping at 0.04
GB/s, whatever the pattern: that is a ceiling on what the session gets from the file server, not
something the reader does wrong (keeping the GPUs busy beside the reads changes nothing either).
It was there in both of our GPU sessions that read these files, and our GLM runs have always
loaded at about that speed too (0.06 GB/s). At 0.04 GB/s the 1.19 TB of a Kimi-K3 pass take 7.5
hours, so on the sessions we get the Kimi step cannot run inside a 9-hour submission. We cannot
see how fast the hidden run of a submission reads. So the step now measures it: before the GLM
step it reads the weights for 20 seconds the way the reader does, and works out how long a pass
would take (1,190 GB at that speed, plus the 3,400 seconds of work measured in our check). If
that is more than two hours, Kimi is left out and the blend runs all four GLM runs as the 0.649
one did; otherwise the pass's time is kept back from the GLM step and Kimi runs. Either way the
reader is stopped at its time budget, so a slow session costs time and never the submission.

**The reader itself is right (2026-12-31).** The check did finish, after 7.5 hours (one pass,
26,818 seconds, 23,445 of them waiting for the files): all 800 passages scored, and every
feature agrees with the one computed from Oak's published per-token scores of the same
passages, correlation 0.988 (the 90th percentile of the token log-probabilities) to 1.000, mean
log-probability 0.9996. So the classifier fitted on the published scores can be used on what our
reader writes. Without the waiting the pass spent about 40 minutes computing; with reads at the
CPU session's speed a pass would take about an hour.

**Retraining on the larger pool.** The open pool has grown from 226,000 to 483,000
passages since the pool models were trained, and now carries a weight `w` (how host-like a passage
is, times a source and a panel weight) and flags. Our readers already drew their samples with its
`match_weight`; what is new is `w`, the flags, and the half of the pool no pool-trained member has
seen. `train_deberta_pool_large2.ipynb` trains DeBERTa-v3-large again, the member type whose gain
carried to the public leaderboard: up to 12,000 passages per model drawn with `w` (8,000 before),
without the 2,309 passages flagged as answers to prompts close to `train.csv`'s and the 22,941
generated through Kaggle's Benchmarks proxy after the staff said the proxy is not meant for that
([discussion 752084](https://www.kaggle.com/competitions/name-that-llm/discussion/752084); older
proxy passages are allowed), and with kimi-k3 from reasoning "high" only. GPU T4 x2, internet on,
the open pool attached; about 8 hours. `fit_pool_tfidf.ipynb` also fits the TF-IDF model on a
sample drawn with `w` and scores both samples on `train.csv`.
Result of that fit (5.1 hours on CPU): fitted on the
pool alone, the sample drawn with `w` scores 0.505 on `train.csv` against 0.495 for the sample
drawn as before, both on the 483,000-passage pool (our stored scores from the older pool: 0.485).
Both models are saved.
The DeBERTa run took 7.9 hours (two epochs, training loss 1.61 then 1.09) and scores 0.5917 on
`train.csv`, which it never saw, against 0.5583 for the large DeBERTa in the 0.649 blend. What
it adds inside the blend was tested afterwards (`python -m src.deberta_large2_experiment`, on the
blend with the two TF-IDF samples averaged, 0.7169):

| New large DeBERTa | Old large DeBERTa | Base-size DeBERTa | Blend | Folds better |
|---|---|---|---|---|
| 0 | 1 | 0.5 | 0.7169 (the blend as it is) | |
| 0.5 | 1 | 0.5 | 0.7128 | 2 of 5 |
| 1 | 1 | 0.5 | 0.7058 | 0 of 5 |
| 0.5 | 0 | 0.5 | 0.7187 | 3 of 5 |
| 0.5 | 0 | 0 | 0.7217 (best of 24) | 2 of 5 |
| weights picked on the other folds | | | 0.7135 | |

So the better model alone (0.592 against 0.558) adds nothing here. The two large DeBERTas name
the same model for 72% of the passages; added on top, the new one only gives the DeBERTa family
more say than the blend's other members, and the score drops. In place of the old one it looks
0.005 better at one setting, but in 2 of 5 folds only, and picking the weights honestly (on four
folds, scored on the fifth) gives 0.7135, below the blend as it is. The blend stays unchanged.
The lesson is the one from the TF-IDF samples: once the blend holds three Qwen readers and two
DeBERTas trained on the same pool, another model of a kind it already has brings little, however
good it is alone.

**Two samples of the pool, averaged (2026-12-31).** In the 0.649 blend neither sample is better
than the other: 0.7095 and 0.7084 on `train.csv` after the GLM step and centring, against 0.7109
with the stored older sample. A model's score alone says little about what it adds to a blend whose
other members already cover most of what it knows. The two averaged do help, a little
(`python -m src.tfidf_samples_experiment`):

| TF-IDF member | alone | in the 0.649 blend | with the Kimi-K3 step |
|---|---|---|---|
| stored older sample | 0.4853 | 0.7109 | 0.7224 |
| sample drawn as before | 0.4949 | 0.7095 | 0.7210 |
| sample drawn with `w` | 0.5050 | 0.7084 | 0.7202 |
| both, at 0.5 each | 0.5224 | 0.7169 | 0.7276 |
| both, at 0.75 each | 0.5224 | 0.7169 | 0.7276 |
| both and the older one, at 0.33 each | 0.5298 | 0.7161 | 0.7269 |

Each TF-IDF model is fitted on 8,000 passages per label out of up to tens of thousands, so part
of what it learns is chance: which passages it happened to draw. Averaging two models fitted on
different draws keeps what they agree on and cancels part of that chance, which is why the
average scores 0.522 alone when each scores about 0.50. In the blend the gain is 0.006, in 4 of 5
folds, which is less than half the spread between folds (0.016), so it is a small, cheap
improvement and not a sure one; a third sample adds nothing more. Since both models are already
saved and loading one takes seconds, the new blend (`pool_glm_kimi_centred_blend`) loads both and
averages them (`SavedTfidfMean` in `src/models/pool_model.py`); a model that does not load is left
out.

`python -m src.predict --model tfidf_style_blend --assign` does the
same locally.

## Credits

- Open pool: [crtproduction/name-that-llm-open-pool](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool) (CC BY-SA 4.0) and its 66 source datasets.
- GLM likelihood: `ntl-segrun` and its driver scripts, by José Padilla, from the public competition
  notebook [estopadilla/ntl-glm-likelihood-train](https://www.kaggle.com/code/estopadilla/ntl-glm-likelihood-train).
  `src/segrun/` holds three of his scripts unchanged (and a fourth, below); we use the compiled program from that
  notebook's output. Publicly shared competition code is open-source licensed under section 6b of the
  competition rules. Built on [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT).
- GLM prompt prefix: prvsiyan's user-turn prefix, and José Padilla's public notebook
  [estopadilla/ntl-glm-prefix-ab](https://www.kaggle.com/code/estopadilla/ntl-glm-prefix-ab), whose
  newer driver script is `src/segrun/run_pipeline_prefix.py` (unchanged) and whose published
  `train.csv` features our stored GLM classifiers are fitted on.
- GLM segment files: jinghengwu's quantized segments of Z.ai's open weights (MIT):
  [jinghengwu/ntl-flash-iq3xxs-segs](https://www.kaggle.com/datasets/jinghengwu/ntl-flash-iq3xxs-segs),
  [jinghengwu/ntl-glm53-iq3xxs-segs-a](https://www.kaggle.com/datasets/jinghengwu/ntl-glm53-iq3xxs-segs-a) and
  [jinghengwu/ntl-glm53-iq3xxs-segs-b](https://www.kaggle.com/datasets/jinghengwu/ntl-glm53-iq3xxs-segs-b).
  Our runs up to 2026-11-29 used jamesliebel's byte-identical mirrors of them, whose files were withdrawn on 2026-11-29.
- kimi-k3 and reasoning: Carrot Production's post
  [Open Pool v14](https://www.kaggle.com/competitions/name-that-llm/discussion/752766) found that pool
  kimi-k3 passages generated with reasoning "high" look most like the real ones, and asked for a test
  by training; `src/kimi_experiment.py` is that test.
- Likelihood scores of `train.csv` under GLM-5.3, GLM-5.3-Flash, Kimi-K3 and Qwen3.8-Max: Oak's
  [droak12/ntl-four-model-likelihoods](https://www.kaggle.com/datasets/droak12/ntl-four-model-likelihoods)
  (CC BY 4.0). Its Kimi-K3 scores are what the Kimi step's classifier is fitted on. That a
  likelihood needs a reference model is from Siddhant Rajhans's write-up (discussion 767293).
- Kimi-K3 reader: `src/kimi_k3/kimi_reader.py`, `kimi_stage.py` and `kimi_prefix.txt` are from
  Siddhant Rajhans's
  [siddhantrajhans/name-that-llm-pipeline-code](https://www.kaggle.com/datasets/siddhantrajhans/name-that-llm-pipeline-code)
  (Apache 2.0, licence in the folder), unchanged below a credit header. We use it as a tool to
  run Kimi-K3's open weights, as we use `ntl-segrun` for GLM; none of his classifiers, checkpoints
  or blend code is used. The 3-bit weights are NguyenThanhNhan's
  [andy2709/kimi-k3-int3-t4](https://www.kaggle.com/models/andy2709/kimi-k3-int3-t4), a
  re-quantised copy of Moonshot AI's Kimi-K3 (Kimi K3 License).
- The 1-bit Kimi-K3 test: scores by Gazz P (teddybrown414), segments by xerneas.
- What to expect from each stage: jp@sightsource's switch-off probes
  ([discussion 769677](https://www.kaggle.com/competitions/name-that-llm/discussion/769677)).
- Group reader: reading several passages of one prompt in a single input is the group reader of
  Siddhant Rajhans's write-up
  ([discussion 767293](https://www.kaggle.com/competitions/name-that-llm/discussion/767293)), which
  describes it in a paragraph and releases no training code; `src/models/group_reader.py` and the
  chunk sampling in `src/pool.py` are written from scratch.
- Prompt centring: the idea of a prompt-centred view of the scores comes from the public notebook
  [areebbb/0-735-the-model-lineup](https://www.kaggle.com/code/areebbb/0-735-the-model-lineup); our
  grouping (`src/prompts.py`, from step 4) and centring are our own code.
- Class-tagged language model: the idea of scoring a passage under a model-name tag comes from
  sanpier's GPT-only class LM (`ntl-classlm-gpt4`), used in the public notebook
  [areebbb/0-735-the-model-lineup](https://www.kaggle.com/code/areebbb/0-735-the-model-lineup).
  Our code in `src/models/class_lm.py` is written from scratch and covers all 18 models.

## Validation

Every experiment uses the same 5 folds from `src.data.make_folds`. All passages that answer one
prompt stay in one fold, because the hidden test set uses prompts that are not in the training set.
Scores are reported as mean ± std of balanced accuracy across folds.

## Layout

```
src/
  data.py                 labels, loading, folds
  evaluate.py             balanced accuracy, model and lab confusion tables
  features/tfidf.py       word and character n-gram features
  features/stylometry.py  hand-made style features
  models/linear.py        logistic regression on TF-IDF and on style features
  models/blend.py         adds the log-probabilities of several models
  models/group_reader.py  a reader that sees several passages of one prompt at once
  models/__init__.py      the list of models by name
  prompts.py              groups passages by prompt; one model per prompt; centring
  train.py                cross-validation entry point
  predict.py              fit on all data, write submission.parquet
  build_notebook.py       generates the Kaggle submission notebooks
tests/                    pipeline tests on synthetic data
notebooks/                the generated Kaggle submission notebooks
configs/                  one file per experiment (to come)
docs/                     proposal
experiments.csv           one row per experiment
```
