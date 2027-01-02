"""Every model that can be cross-validated or submitted, by name."""

from functools import partial

from src.models.balance import Balanced
from src.models.blend import LogProbBlend
from src.models.centred import PromptCentred
from src.models.glm_model import GatedGLMBlend, TwoPrefixGLMBlend
from src.models.linear import build_llm_logreg, build_style_logreg, build_tfidf_logreg
from src.models.offsets import GLM_BLEND_OFFSETS, Offset
from src.models.kimi_model import GLMKimiBlend
from src.models.pool_model import build_pool_tfidf_logreg, load_pool_tfidf, load_pool_tfidf_samples
from src.models.transformer import SavedEncoder, build_deberta_base, build_deberta_small


def build_tfidf_style_blend(style_weight=0.5):
    return LogProbBlend([(build_tfidf_logreg, 1.0), (build_style_logreg, style_weight)])


def build_tfidf_style_deberta_blend(style_weight=0.5, deberta_weight=0.5):
    return LogProbBlend(
        [
            (build_tfidf_logreg, 1.0),
            (build_style_logreg, style_weight),
            (build_deberta_base, deberta_weight),
        ]
    )


def build_full_blend(style_weight=0.5, deberta_weight=0.5, llm_weight=0.5):
    return LogProbBlend(
        [
            (build_tfidf_logreg, 1.0),
            (build_style_logreg, style_weight),
            (build_deberta_base, deberta_weight),
            (build_llm_logreg, llm_weight),
        ]
    )


def build_pool_blend(style_weight=0.5, deberta_weight=0.5, llm_weight=0.5):
    """The full blend with TF-IDF trained on train.csv plus the open pool."""
    return LogProbBlend(
        [
            (build_pool_tfidf_logreg, 1.0),
            (build_style_logreg, style_weight),
            (build_deberta_base, deberta_weight),
            (build_llm_logreg, llm_weight),
        ]
    )


def build_pool_deberta_blend(style_weight=0.5, deberta_weight=1.0, llm_weight=0.5):
    """TF-IDF and DeBERTa both trained on the open pool.

    The DeBERTa was trained in train_deberta_pool.ipynb and is only loaded
    here, so that notebook's output must be attached. Weights from
    src.blend_oof: the best ones lie on a flat plateau (0.573-0.576), and the
    DeBERTa trained on train.csv adds nothing once this one is in.
    """
    return LogProbBlend(
        [
            (build_pool_tfidf_logreg, 1.0),
            (build_style_logreg, style_weight),
            (SavedEncoder, deberta_weight),
            (build_llm_logreg, llm_weight),
        ]
    )


def load_deberta_pool_long():
    """DeBERTa trained on 136,000 pool passages (train_deberta_pool_long.ipynb)."""
    return SavedEncoder("deberta_pool_long")


def load_deberta_pool_big():
    """DeBERTa trained on 194,000 pool passages with a per-model loss weight
    (train_deberta_pool_big.ipynb)."""
    return SavedEncoder("deberta_pool_big")


def build_pool_two_deberta_blend(style_weight=0.5, long_weight=1.0, big_weight=1.0, llm_weight=0.5):
    """Both pool DeBERTas, which make different mistakes: the big one,
    trained with a per-model loss weight, finds the rare gemini-3.7-flash far
    more often (recall 0.44 against 0.26) and gemini-3.8-flash less often.
    Each alone in the blend scores 0.578 and 0.586, the two together 0.592
    (src.blend_oof). Needs the outputs of both training notebooks attached.
    """
    return LogProbBlend(
        [
            (build_pool_tfidf_logreg, 1.0),
            (build_style_logreg, style_weight),
            (load_deberta_pool_long, long_weight),
            (load_deberta_pool_big, big_weight),
            (build_llm_logreg, llm_weight),
        ]
    )


def load_qwen_lora_pool():
    """Qwen 3 4B, first 18 layers, LoRA-tuned on 71,500 pool passages
    (train_qwen_lora_pool.ipynb). Loads on top of the attached Qwen 3 4B."""
    return SavedEncoder("qwen_lora_pool")


def build_pool_qwen_lora_blend(
    style_weight=0.5, long_weight=0.5, big_weight=1.0, llm_weight=0.5, lora_weight=1.5
):
    """The two-DeBERTa blend plus the LoRA-tuned Qwen, our best single model
    (0.547 on train.csv). Adding it at weight 1.5 lifts the blend from 0.592
    to 0.604; halving the longer DeBERTa, which errs much like the big one,
    gives 0.609 (src.blend_oof). Needs the outputs of three training
    notebooks attached.
    """
    return LogProbBlend(
        [
            (build_pool_tfidf_logreg, 1.0),
            (build_style_logreg, style_weight),
            (load_deberta_pool_long, long_weight),
            (load_deberta_pool_big, big_weight),
            (load_qwen_lora_pool, lora_weight),
            (build_llm_logreg, llm_weight),
        ]
    )


def build_pool_qwen_lora_light_blend():
    """The 0.581 two-DeBERTa blend unchanged, plus the LoRA Qwen at weight 0.5
    (0.599 on train.csv). At weight 1.5, with the longer DeBERTa halved, the
    blend scored 0.609 on train.csv but 0.570 on the board, while the LoRA Qwen
    alone held up (0.547 and 0.537). This checks whether a light touch helps.
    """
    return build_pool_qwen_lora_blend(long_weight=1.0, lora_weight=0.5)


def build_pool_glm_blend():
    """The 0.581 two-DeBERTa blend, then the GLM likelihood on the 30% of test
    passages it thinks most likely GLM's (src/models/glm_model.py): 0.626 on
    train.csv against 0.592. Needs, besides that blend's inputs, the output of
    ntl-train-glm-likelihood, the output of estopadilla/ntl-glm-likelihood-train
    and the three GLM segment datasets, on GPU T4 x2.
    """
    return GatedGLMBlend(build_pool_two_deberta_blend)


def build_pool_glm_balanced_blend():
    """The GLM blend with its test predictions balanced over the 18 models
    (src/models/balance.py): 0.647 on train.csv against 0.626, if the test set,
    like train.csv, has about as many passages of each model. Same inputs as
    pool_glm_blend.
    """
    return Balanced(build_pool_glm_blend)


def load_deberta_pool_large():
    """DeBERTa-v3-large trained on 136,000 pool passages with a per-model loss
    weight (train_deberta_pool_large.ipynb): 0.558 on train.csv, against 0.541
    and 0.542 for the two base-size pool DeBERTas."""
    return SavedEncoder("deberta_pool_large")


def load_deberta_pool_large2():
    """DeBERTa-v3-large trained again on the pool after it doubled (train_deberta_pool_large2.ipynb):
    up to 12,000 passages per model drawn with the pool's own weight `w`, without the passages
    the pool flags as close to train.csv's prompts or as generated through Kaggle's Benchmarks
    proxy after the staff's ruling, and kimi-k3 from reasoning "high" only."""
    return SavedEncoder("deberta_pool_large2")


def build_pool_large_blend(large_weight=1.0, big_weight=0.5):
    """The 0.581 blend with the large DeBERTa in place of the longer base one,
    which errs much like it. Chosen on train.csv with the GLM step on top
    (src/large_blend_experiment.py): large 1, big 0.5 lifts the GLM blend
    from 0.626 to 0.649, better in all 5 folds, and the same weights win when
    picked on 4 folds and scored on the 5th.
    """
    return LogProbBlend(
        [
            (build_pool_tfidf_logreg, 1.0),
            (build_style_logreg, 0.5),
            (load_deberta_pool_large, large_weight),
            (load_deberta_pool_big, big_weight),
            (build_llm_logreg, 0.5),
        ]
    )


def build_pool_glm_large_blend():
    """build_pool_large_blend, then the GLM likelihood step of pool_glm_blend:
    0.649 on train.csv. Needs the pool_glm_blend inputs with the output of
    ntl-train-deberta-pool-large in place of ntl-train-deberta-pool-long.
    """
    return GatedGLMBlend(build_pool_large_blend)


def build_pool_glm_prefix_large_blend():
    """build_pool_large_blend, then the GLM step with both GLM models run
    under two prefixes (TwoPrefixGLMBlend): 0.661 on held-out folds against
    0.649. Needs the pool_glm_large_blend inputs plus the output of
    estopadilla/ntl-glm-prefix-ab, and not the glm_*_train.csv files.
    """
    return TwoPrefixGLMBlend(build_pool_large_blend)


def load_qwen8b_lora_pool():
    """Qwen 3 8B, first 18 of 36 layers, LoRA-tuned on 72,000 pool passages
    (train_qwen8b_lora_pool.ipynb): 0.567 on train.csv against 0.547 for the
    4B. Loads on top of the attached Qwen 3 8B."""
    return SavedEncoder("qwen8b_lora_pool")


def load_qwen8b_lora_tuned():
    """qwen8b_lora_pool trained 2 more epochs on all of train.csv at lr 5e-5
    (train_qwen8b_lora_tuned.ipynb): 0.586 on held-out folds of train.csv
    against 0.567. Loads on top of the attached Qwen 3 8B."""
    return SavedEncoder("qwen8b_lora_tuned")


def build_pool_qwen8b_large_blend(qwen8b_weight=1.0, qwen8b=load_qwen8b_lora_pool):
    """build_pool_large_blend plus a LoRA-tuned Qwen 3 8B (`qwen8b` loads it)."""
    return LogProbBlend(
        [
            (build_pool_tfidf_logreg, 1.0),
            (build_style_logreg, 0.5),
            (load_deberta_pool_large, 1.0),
            (load_deberta_pool_big, 0.5),
            (build_llm_logreg, 0.5),
            (qwen8b, qwen8b_weight),
        ]
    )


def build_pool_glm_prefix_qwen8b_blend():
    """pool_glm_prefix_large_blend with the LoRA-tuned Qwen 3 8B added at
    weight 1 and the GLM step unchanged: 0.674 on train.csv against 0.662,
    better in 4 of 5 folds; 0.669 with every weight picked on the other
    folds. The 4B LoRA gained as much on train.csv and lost on the board,
    so the weight is kept low. Needs the pool_glm_prefix_large_blend inputs
    plus Qwen 3 8B and the output of ntl-train-qwen8b-lora-pool.
    """
    return TwoPrefixGLMBlend(build_pool_qwen8b_large_blend)


def build_pool_glm_prefix_qwen8b_tuned_blend():
    """pool_glm_prefix_qwen8b_blend with the 8B also trained on train.csv
    (load_qwen8b_lora_tuned) in place of the pool-only one, still at weight 1:
    0.677 on held-out folds against 0.674, better in 3 of 5 folds. Weight 1.5
    scored 0.678; 1 is kept so only the 8B changes. Needs the inputs of
    pool_glm_prefix_qwen8b_blend with the output of ntl-train-qwen8b-lora-tuned
    in place of ntl-train-qwen8b-lora-pool.
    """
    return TwoPrefixGLMBlend(partial(build_pool_qwen8b_large_blend, qwen8b=load_qwen8b_lora_tuned))


def build_pool_glm_offset_blend():
    """The GLM blend with fixed per-model offsets learned on train.csv
    (src/models/offsets.py): 0.641 on held-out folds against 0.626. Unlike
    pool_glm_balanced_blend it assumes nothing about how many passages of
    each model the test set has. Same inputs as pool_glm_blend.
    """
    return Offset(build_pool_glm_blend, GLM_BLEND_OFFSETS)



def build_pool_glm_prefix_qwen8b_tuned_centred_blend():
    """The 0.628 blend with its test predictions centred within prompt groups
    (src/models/centred.py, alpha 0.25): 0.693 on train.csv against 0.677,
    better in 5 of 5 folds, with groups found by clustering."""
    return PromptCentred(build_pool_glm_prefix_qwen8b_tuned_blend, alpha=0.25)


def build_pool_glm_prefix_qwen8b_tuned_centred_strong_blend():
    """As the centred blend with alpha 0.5: 0.700 on train.csv against 0.693 at 0.25,
    which scored 0.638 on the public board. It gains more on large prompt groups and
    less on small ones."""
    return PromptCentred(build_pool_glm_prefix_qwen8b_tuned_blend, alpha=0.5)


def build_pool_glm_prefix_qwen8b_tuned_centred_075_blend():
    """As the centred blend with alpha 0.75: 0.704 on train.csv against 0.700 at 0.5
    (0.645 public); with 3 passages per prompt it loses 0.005 to 0.5."""
    return PromptCentred(build_pool_glm_prefix_qwen8b_tuned_blend, alpha=0.75)


def build_pool_glm_prefix_qwen8b_tuned_centred_09_blend():
    """As the centred blend with alpha 0.9: 0.710 on train.csv, the best on the full
    grid, but with 3 passages per prompt it loses 0.027 to 0.5."""
    return PromptCentred(build_pool_glm_prefix_qwen8b_tuned_blend, alpha=0.9)


def load_qwen14b_lora_pool():
    """Qwen 3 14B, first 24 of 40 layers, read from 5 of them, LoRA-tuned on
    54,000 pool passages (train_qwen14b_lora_pool.ipynb): 0.570 on train.csv,
    about the pool-only 8B's 0.567, but it names the same model as the tuned
    8B on only 66% of passages. Loads on top of the attached Qwen 3 14B,
    split over two GPUs."""
    return SavedEncoder("qwen14b_lora_pool")


def build_pool_qwen8b_14b_large_blend():
    """build_pool_qwen8b_large_blend with the tuned 8B, plus the 14B, both at weight 1."""
    return LogProbBlend(
        [
            (build_pool_tfidf_logreg, 1.0),
            (build_style_logreg, 0.5),
            (load_deberta_pool_large, 1.0),
            (load_deberta_pool_big, 0.5),
            (build_llm_logreg, 0.5),
            (load_qwen8b_lora_tuned, 1.0),
            (load_qwen14b_lora_pool, 1.0),
        ]
    )


def build_pool_glm_prefix_qwen8b_tuned_qwen14b_blend():
    """The 0.628 blend with the 14B added at weight 1, the rest unchanged:
    0.683 on train.csv against 0.677. Needs the 0.628 blend's inputs plus
    Qwen 3 14B and the output of ntl-train-qwen14b-lora-pool."""
    return TwoPrefixGLMBlend(build_pool_qwen8b_14b_large_blend)


def build_pool_glm_prefix_qwen8b_tuned_qwen14b_centred_blend():
    """As above, centred within prompt groups at alpha 0.5 (the 0.645 setting):
    0.714 on train.csv against 0.700 without the 14B, better in 5 of 5 folds.
    Weights 0.25 to 1.5 all gain 0.006 to 0.015; picked on the other folds, 0.715."""
    return PromptCentred(build_pool_glm_prefix_qwen8b_tuned_qwen14b_blend, alpha=0.5)


def load_qwen8b_group_pool():
    """The group reader (train_qwen8b_group_pool.ipynb): a LoRA Qwen 3 8B that reads up to
    four passages of one prompt in one input. 0.581 on train.csv read in clustered prompt
    groups, 0.552 read alone. Loads on top of the attached Qwen 3 8B."""
    from src.models.group_reader import SavedGroupReader

    return SavedGroupReader("qwen8b_group_pool")


def build_pool_qwen8b_group_large_blend():
    """build_pool_qwen8b_large_blend with the tuned 8B, plus the group reader, both at weight 1."""
    return LogProbBlend(
        [
            (build_pool_tfidf_logreg, 1.0),
            (build_style_logreg, 0.5),
            (load_deberta_pool_large, 1.0),
            (load_deberta_pool_big, 0.5),
            (build_llm_logreg, 0.5),
            (load_qwen8b_lora_tuned, 1.0),
            (load_qwen8b_group_pool, 1.0),
        ]
    )


def build_pool_glm_prefix_qwen8b_tuned_group_blend():
    """The 0.628 blend with the group reader added at weight 1, the rest unchanged. Needs the
    0.628 blend's inputs plus the output of ntl-train-qwen8b-group-pool."""
    return TwoPrefixGLMBlend(build_pool_qwen8b_group_large_blend)


def build_pool_glm_prefix_qwen8b_tuned_group_centred_blend():
    """As above, centred within prompt groups at alpha 0.5 (the 0.645 setting): 0.711 on
    train.csv against 0.700 without the group reader, better in 5 of 5 folds. The group
    reader read alone gains as much, so after centring the gain is that of a second 8B; the
    14B's equal local gain scored 0.633 on the public board against 0.645."""
    return PromptCentred(build_pool_glm_prefix_qwen8b_tuned_group_blend, alpha=0.5)



def build_pool_qwen8b_group_saved_blend():
    """build_pool_qwen8b_group_large_blend (the 0.649 blend before its GLM step) with the pool
    TF-IDF model loaded from ntl-fit-pool-tfidf's output instead of fitted in place, which
    took 94 minutes of every submission. Both of that run's models are loaded and averaged:
    0.717 on train.csv after the GLM step and centring against 0.711 with one, better in 4 of
    5 folds (src/tfidf_samples_experiment.py)."""
    return LogProbBlend(
        [
            (load_pool_tfidf_samples, 1.0),
            (build_style_logreg, 0.5),
            (load_deberta_pool_large, 1.0),
            (load_deberta_pool_big, 0.5),
            (build_llm_logreg, 0.5),
            (load_qwen8b_lora_tuned, 1.0),
            (load_qwen8b_group_pool, 1.0),
        ]
    )


def build_pool_glm_kimi_blend():
    """The 0.649 blend before centring, with the GLM step on three runs and then the Kimi-K3
    step (src/models/kimi_model.py). On train.csv the fourth GLM run adds nothing (0.711 with
    three or four), and its time goes to Kimi. The Kimi step runs only if the session reads
    its weights fast enough for a pass of at most two hours (a 20-second measurement); if not,
    the blend is the 0.649 one with the saved TF-IDF samples and all four GLM runs. Needs the
    0.649 blend's inputs plus the output of ntl-fit-pool-tfidf and all 8 parts of the Kaggle
    model andy2709/kimi-k3-int3-t4."""
    return GLMKimiBlend(build_pool_qwen8b_group_saved_blend)


def build_pool_glm_kimi_centred_blend():
    """As above, centred within prompt groups at alpha 0.5: the 0.649 blend plus the Kimi-K3
    step. 0.722 on train.csv against 0.711, better in 5 of 5 folds; kimi-k3 recall 0.41 to
    0.61 at precision 0.90 (src/kimi_step_experiment.py). With the two TF-IDF samples
    averaged: 0.728 (src/tfidf_samples_experiment.py)."""
    return PromptCentred(build_pool_glm_kimi_blend, alpha=0.5)

def load_qwen8b_group_pool2():
    """The group reader after its second round (train_qwen8b_group_pool2.ipynb): one more
    epoch on 97,163 pool passages it had not seen, most of them read in groups. Read in
    groups of at most 5 passages of a clustered prompt group: 0.632 on train.csv, against
    0.626 in the clustered groups as they are, 0.591 alone and 0.575 for the first round."""
    from src.models.group_reader import SavedGroupReader

    return SavedGroupReader("qwen8b_group_pool2", small=5)


def build_pool_qwen8b_group2_large_blend():
    """build_pool_qwen8b_group_large_blend plus the second-round group reader at weight 2."""
    return LogProbBlend(
        [
            (build_pool_tfidf_logreg, 1.0),
            (build_style_logreg, 0.5),
            (load_deberta_pool_large, 1.0),
            (load_deberta_pool_big, 0.5),
            (build_llm_logreg, 0.5),
            (load_qwen8b_lora_tuned, 1.0),
            (load_qwen8b_group_pool, 1.0),
            (load_qwen8b_group_pool2, 2.0),
        ]
    )


def build_pool_glm_prefix_qwen8b_tuned_group2_blend():
    """The 0.649 blend before centring, with the second-round group reader added at weight 2.
    Needs the 0.649 blend's inputs plus the output of ntl-train-qwen8b-group-pool2."""
    return TwoPrefixGLMBlend(build_pool_qwen8b_group2_large_blend)


def build_pool_glm_prefix_qwen8b_tuned_group2_centred_blend():
    """As above, centred within prompt groups at alpha 0.5: the 0.649 blend plus the
    second-round group reader. 0.720 on train.csv against 0.711, better in 4 of 5 folds,
    89 passages fixed and 65 broken. Weights 1.5 to 3 all land between 0.718 and 0.720, and
    replacing the first-round reader instead gives 0.719. The reader alone gained 0.05 from
    its second round, the blend 0.009: most of what it learned the blend already had."""
    return PromptCentred(build_pool_glm_prefix_qwen8b_tuned_group2_blend, alpha=0.5)


def load_qwen8b_group_host():
    """The group reader after a last round on train.csv itself (train_qwen8b_group_host.ipynb,
    src/host_round.py). Read in the clustered prompt groups as they are, its best reading:
    0.635 on train.csv by copies that did not see the prompt, against 0.629 in groups of at
    most 5, 0.608 alone, and 0.626 for the second-round reader read the same way."""
    from src.models.group_reader import SavedGroupReader

    return SavedGroupReader("qwen8b_group_host")


def build_pool_qwen8b_group_host_large_blend():
    """build_pool_qwen8b_group2_large_blend with the second-round reader at weight 1 instead
    of 2 and the train.csv-round reader added at weight 1."""
    return LogProbBlend(
        [
            (build_pool_tfidf_logreg, 1.0),
            (build_style_logreg, 0.5),
            (load_deberta_pool_large, 1.0),
            (load_deberta_pool_big, 0.5),
            (build_llm_logreg, 0.5),
            (load_qwen8b_lora_tuned, 1.0),
            (load_qwen8b_group_pool, 1.0),
            (load_qwen8b_group_pool2, 1.0),
            (load_qwen8b_group_host, 1.0),
        ]
    )


def build_pool_glm_prefix_qwen8b_tuned_group_host_blend():
    """The second-round blend before centring, with the train.csv-round group reader added.
    Needs that blend's inputs plus the output of ntl-train-qwen8b-group-host."""
    return TwoPrefixGLMBlend(build_pool_qwen8b_group_host_large_blend)


def build_pool_glm_prefix_qwen8b_tuned_group_host_centred_blend():
    """As above, centred within prompt groups at alpha 0.5. 0.725 on train.csv against 0.720
    for the second-round blend, better in 4 of 5 folds; 0.723 with the weights picked on the
    other folds. It changes 2.8% of the predictions (35 passages fixed, 21 broken), so the
    gain is inside the noise. The three group readers are rounds of one model, so they share
    most of what they know: with the train.csv reader in place of the second-round one the
    blend scores 0.719 to 0.722."""
    return PromptCentred(build_pool_glm_prefix_qwen8b_tuned_group_host_blend, alpha=0.5)

MODELS = {
    "tfidf_logreg": build_tfidf_logreg,
    "style_logreg": build_style_logreg,
    "tfidf_style_blend": build_tfidf_style_blend,
    "deberta_small": build_deberta_small,
    "deberta_base": build_deberta_base,
    "tfidf_style_deberta_blend": build_tfidf_style_deberta_blend,
    "llm_logreg": build_llm_logreg,
    "full_blend": build_full_blend,
    "pool_tfidf_logreg": build_pool_tfidf_logreg,
    "pool_blend": build_pool_blend,
    "deberta_pool": SavedEncoder,
    "pool_deberta_blend": build_pool_deberta_blend,
    "pool_two_deberta_blend": build_pool_two_deberta_blend,
    "pool_qwen_lora_blend": build_pool_qwen_lora_blend,
    "qwen_lora_pool": load_qwen_lora_pool,
    "pool_qwen_lora_light_blend": build_pool_qwen_lora_light_blend,
    "pool_glm_blend": build_pool_glm_blend,
    "pool_glm_balanced_blend": build_pool_glm_balanced_blend,
    "pool_glm_offset_blend": build_pool_glm_offset_blend,
    "deberta_pool_large": load_deberta_pool_large,
    "deberta_pool_large2": load_deberta_pool_large2,
    "pool_glm_kimi_blend": build_pool_glm_kimi_blend,
    "pool_glm_kimi_centred_blend": build_pool_glm_kimi_centred_blend,
    "pool_glm_large_blend": build_pool_glm_large_blend,
    "pool_glm_prefix_large_blend": build_pool_glm_prefix_large_blend,
    "qwen8b_lora_pool": load_qwen8b_lora_pool,
    "pool_glm_prefix_qwen8b_blend": build_pool_glm_prefix_qwen8b_blend,
    "qwen8b_lora_tuned": load_qwen8b_lora_tuned,
    "pool_glm_prefix_qwen8b_tuned_blend": build_pool_glm_prefix_qwen8b_tuned_blend,
    "pool_glm_prefix_qwen8b_tuned_centred_blend": build_pool_glm_prefix_qwen8b_tuned_centred_blend,
    "pool_glm_prefix_qwen8b_tuned_centred_strong_blend": build_pool_glm_prefix_qwen8b_tuned_centred_strong_blend,
    "pool_glm_prefix_qwen8b_tuned_centred_075_blend": build_pool_glm_prefix_qwen8b_tuned_centred_075_blend,
    "pool_glm_prefix_qwen8b_tuned_centred_09_blend": build_pool_glm_prefix_qwen8b_tuned_centred_09_blend,
    "qwen14b_lora_pool": load_qwen14b_lora_pool,
    "pool_glm_prefix_qwen8b_tuned_qwen14b_blend": build_pool_glm_prefix_qwen8b_tuned_qwen14b_blend,
    "pool_glm_prefix_qwen8b_tuned_qwen14b_centred_blend": build_pool_glm_prefix_qwen8b_tuned_qwen14b_centred_blend,
    "qwen8b_group_pool": load_qwen8b_group_pool,
    "pool_glm_prefix_qwen8b_tuned_group_blend": build_pool_glm_prefix_qwen8b_tuned_group_blend,
    "pool_glm_prefix_qwen8b_tuned_group_centred_blend": build_pool_glm_prefix_qwen8b_tuned_group_centred_blend,
    "qwen8b_group_pool2": load_qwen8b_group_pool2,
    "pool_glm_prefix_qwen8b_tuned_group2_blend": build_pool_glm_prefix_qwen8b_tuned_group2_blend,
    "pool_glm_prefix_qwen8b_tuned_group2_centred_blend": build_pool_glm_prefix_qwen8b_tuned_group2_centred_blend,
    "qwen8b_group_host": load_qwen8b_group_host,
    "pool_glm_prefix_qwen8b_tuned_group_host_blend": build_pool_glm_prefix_qwen8b_tuned_group_host_blend,
    "pool_glm_prefix_qwen8b_tuned_group_host_centred_blend": build_pool_glm_prefix_qwen8b_tuned_group_host_centred_blend,
}

# Kaggle inputs each model needs besides the competition data (see
# src.predict.find_inputs): the open pool, an open language model, the
# deberta-v3-base weights, or an encoder saved by a train_deberta_pool*
# notebook ("encoder:<name>" for one of several attached).
INPUTS = {
    "deberta_small": ("deberta",),
    "deberta_base": ("deberta",),
    "tfidf_style_deberta_blend": ("deberta",),
    "llm_logreg": ("llm",),
    "full_blend": ("deberta", "llm"),
    "pool_tfidf_logreg": ("pool",),
    "pool_blend": ("pool", "deberta", "llm"),
    "deberta_pool": ("encoder",),
    "pool_deberta_blend": ("pool", "llm", "encoder"),
    "pool_two_deberta_blend": ("pool", "llm", "encoder:deberta_pool_long", "encoder:deberta_pool_big"),
    "pool_qwen_lora_blend": (
        "pool", "llm", "encoder:deberta_pool_long", "encoder:deberta_pool_big", "encoder:qwen_lora_pool",
    ),
    "qwen_lora_pool": ("llm", "encoder:qwen_lora_pool"),
    "pool_qwen_lora_light_blend": (
        "pool", "llm", "encoder:deberta_pool_long", "encoder:deberta_pool_big", "encoder:qwen_lora_pool",
    ),
    "pool_glm_blend": (
        "pool", "llm", "encoder:deberta_pool_long", "encoder:deberta_pool_big", "segrun",
        "glm_segments:glm53_flash", "glm_segments:glm53", "glm_train:glm53_flash", "glm_train:glm53",
    ),
}
INPUTS["pool_glm_balanced_blend"] = INPUTS["pool_glm_blend"]
INPUTS["pool_glm_offset_blend"] = INPUTS["pool_glm_blend"]
INPUTS["deberta_pool_large"] = ("encoder:deberta_pool_large",)
INPUTS["deberta_pool_large2"] = ("encoder:deberta_pool_large2",)
INPUTS["pool_glm_large_blend"] = (
    "pool", "llm", "encoder:deberta_pool_large", "encoder:deberta_pool_big", "segrun",
    "glm_segments:glm53_flash", "glm_segments:glm53", "glm_train:glm53_flash", "glm_train:glm53",
)
INPUTS["pool_glm_prefix_large_blend"] = (
    "pool", "llm", "encoder:deberta_pool_large", "encoder:deberta_pool_big", "segrun", "segrun:user",
    "glm_segments:glm53_flash", "glm_segments:glm53",
)
INPUTS["qwen8b_lora_pool"] = ("llm:8b", "encoder:qwen8b_lora_pool")
INPUTS["pool_glm_prefix_qwen8b_blend"] = (
    *INPUTS["pool_glm_prefix_large_blend"], "llm:8b", "encoder:qwen8b_lora_pool",
)
INPUTS["qwen8b_lora_tuned"] = ("llm:8b", "encoder:qwen8b_lora_tuned")
INPUTS["pool_glm_prefix_qwen8b_tuned_blend"] = (
    *INPUTS["pool_glm_prefix_large_blend"], "llm:8b", "encoder:qwen8b_lora_tuned",
)
INPUTS["pool_glm_prefix_qwen8b_tuned_centred_blend"] = INPUTS["pool_glm_prefix_qwen8b_tuned_blend"]
INPUTS["pool_glm_prefix_qwen8b_tuned_centred_strong_blend"] = INPUTS["pool_glm_prefix_qwen8b_tuned_blend"]
INPUTS["pool_glm_prefix_qwen8b_tuned_centred_075_blend"] = INPUTS["pool_glm_prefix_qwen8b_tuned_blend"]
INPUTS["pool_glm_prefix_qwen8b_tuned_centred_09_blend"] = INPUTS["pool_glm_prefix_qwen8b_tuned_blend"]
INPUTS["qwen14b_lora_pool"] = ("llm:14b", "encoder:qwen14b_lora_pool")
INPUTS["pool_glm_prefix_qwen8b_tuned_qwen14b_blend"] = (
    *INPUTS["pool_glm_prefix_qwen8b_tuned_blend"], "llm:14b", "encoder:qwen14b_lora_pool",
)
INPUTS["pool_glm_prefix_qwen8b_tuned_qwen14b_centred_blend"] = INPUTS["pool_glm_prefix_qwen8b_tuned_qwen14b_blend"]
INPUTS["qwen8b_group_pool"] = ("llm:8b", "encoder:qwen8b_group_pool")
INPUTS["pool_glm_prefix_qwen8b_tuned_group_blend"] = (
    *INPUTS["pool_glm_prefix_qwen8b_tuned_blend"], "encoder:qwen8b_group_pool",
)
INPUTS["pool_glm_prefix_qwen8b_tuned_group_centred_blend"] = INPUTS["pool_glm_prefix_qwen8b_tuned_group_blend"]
INPUTS["pool_glm_kimi_blend"] = (
    *INPUTS["pool_glm_prefix_qwen8b_tuned_group_blend"], "tfidf:pool_8000_tfidf",
    "tfidf:pool_8000_w_tfidf", "kimi",
)
INPUTS["pool_glm_kimi_centred_blend"] = INPUTS["pool_glm_kimi_blend"]
INPUTS["qwen8b_group_pool2"] = ("llm:8b", "encoder:qwen8b_group_pool2")
INPUTS["pool_glm_prefix_qwen8b_tuned_group2_blend"] = (
    *INPUTS["pool_glm_prefix_qwen8b_tuned_group_blend"], "encoder:qwen8b_group_pool2",
)
INPUTS["pool_glm_prefix_qwen8b_tuned_group2_centred_blend"] = INPUTS["pool_glm_prefix_qwen8b_tuned_group2_blend"]
INPUTS["qwen8b_group_host"] = ("llm:8b", "encoder:qwen8b_group_host")
INPUTS["pool_glm_prefix_qwen8b_tuned_group_host_blend"] = (
    *INPUTS["pool_glm_prefix_qwen8b_tuned_group2_blend"], "encoder:qwen8b_group_host",
)
INPUTS["pool_glm_prefix_qwen8b_tuned_group_host_centred_blend"] = INPUTS["pool_glm_prefix_qwen8b_tuned_group_host_blend"]

# Models too heavy for a quick test: they fine-tune or run a pretrained
# network, or train on the open pool. Run them on Kaggle.
NEURAL = {
    "deberta_small",
    "deberta_base",
    "tfidf_style_deberta_blend",
    "llm_logreg",
    "full_blend",
    "pool_tfidf_logreg",
    "pool_blend",
    "deberta_pool",
    "pool_deberta_blend",
    "pool_two_deberta_blend",
    "pool_qwen_lora_blend",
    "qwen_lora_pool",
    "pool_qwen_lora_light_blend",
    "pool_glm_blend",
    "pool_glm_balanced_blend",
    "pool_glm_offset_blend",
    "deberta_pool_large",
    "deberta_pool_large2",
    "pool_glm_kimi_blend",
    "pool_glm_kimi_centred_blend",
    "pool_glm_large_blend",
    "pool_glm_prefix_large_blend",
    "qwen8b_lora_pool",
    "pool_glm_prefix_qwen8b_blend",
    "qwen8b_lora_tuned",
    "pool_glm_prefix_qwen8b_tuned_blend",
    "pool_glm_prefix_qwen8b_tuned_centred_blend",
    "pool_glm_prefix_qwen8b_tuned_centred_strong_blend",
    "pool_glm_prefix_qwen8b_tuned_centred_075_blend",
    "pool_glm_prefix_qwen8b_tuned_centred_09_blend",
    "qwen14b_lora_pool",
    "pool_glm_prefix_qwen8b_tuned_qwen14b_blend",
    "pool_glm_prefix_qwen8b_tuned_qwen14b_centred_blend",
    "qwen8b_group_pool",
    "pool_glm_prefix_qwen8b_tuned_group_blend",
    "pool_glm_prefix_qwen8b_tuned_group_centred_blend",
    "qwen8b_group_pool2",
    "pool_glm_prefix_qwen8b_tuned_group2_blend",
    "pool_glm_prefix_qwen8b_tuned_group2_centred_blend",
    "qwen8b_group_host",
    "pool_glm_prefix_qwen8b_tuned_group_host_blend",
    "pool_glm_prefix_qwen8b_tuned_group_host_centred_blend",
}
