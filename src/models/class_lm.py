"""A class-tagged language model: name the model by how likely it makes the passage.

The other models here read a passage and output 18 scores. This one is a
generative classifier instead. A causal language model (Qwen 3 4B) gets a
LoRA and is trained to continue a short tag naming the model that wrote the
text:

    Model: gpt-5.6-luna\\n\\n<passage><end of text>

so it learns how each of the 18 models writes. To classify a passage we
score it under every tag: score[c] = log p(passage | tag c), the sum over
its tokens. With equal priors, the best class is the one whose tag makes
the passage most likely (Bayes' rule), and softmax(score) is the posterior.

This is what the GLM likelihood step does with the real GLM models, made
available for the 16 models whose weights are not public. The idea of a
class-tagged LM for re-picking among sibling models comes from public
notebooks of this competition (sanpier's ntl-classlm for the GPT models);
this one is our own code and covers all 18.

The passage is tokenized once, on its own, and each tag's tokens are put in
front, so every class scores exactly the same tokens and the sums compare.
Only the passage and the end-of-text token are scored, never the tag.

torch and transformers are imported inside the functions so the rest of the
project works without them.
"""

import json
import threading
import time
from pathlib import Path

import numpy as np

from src.data import LABELS
from src.models.transformer import add_lora, pick_device

MARKER_FILE = "ntl_class_lm.json"
LORA_FILE = "ntl_class_lm_lora.pt"
PREFIX = "Model: {tag}\n\n"


class ClassTaggedLM:
    """fit(texts, y) trains the LoRA; score(texts) gives log p(text | tag) per class."""

    def __init__(
        self,
        pretrained,
        epochs=1,
        lr=1e-4,
        batch_size=4,
        score_batch_size=16,
        max_text_tokens=384,  # the longest train.csv passage is about 350 tokens
        lora_rank=16,
        lora_alpha=32,
        gradient_checkpointing=True,
        progress_every=100,
        time_limit_hours=None,
        temperature=1.0,
        seed=42,
    ):
        """time_limit_hours stops training early and keeps what was learned.
        temperature divides the scores in predict_proba; a blend weight does
        the same job, so it rarely matters."""
        self.pretrained = pretrained
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.score_batch_size = score_batch_size
        self.max_text_tokens = max_text_tokens
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.gradient_checkpointing = gradient_checkpointing
        self.progress_every = progress_every
        self.time_limit_hours = time_limit_hours
        self.temperature = temperature
        self.seed = seed

    # ---- loading ---------------------------------------------------------

    def _load_lm(self, device):
        """The frozen base model with LoRA on every linear layer of its decoder, on `device`."""
        import torch
        from transformers import AutoModelForCausalLM

        dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
        try:  # the argument was renamed from torch_dtype to dtype in newer transformers
            lm = AutoModelForCausalLM.from_pretrained(self.pretrained, dtype=dtype)
        except TypeError:
            lm = AutoModelForCausalLM.from_pretrained(self.pretrained, torch_dtype=dtype)
        lm.requires_grad_(False)
        # Not the output layer: it is 151,936 wide and tied to the input embeddings.
        trainable = add_lora(lm.get_decoder(), self.lora_rank, self.lora_alpha)
        lm.config.use_cache = False
        return lm.to(device), trainable

    def _load_tokenizer(self):
        from transformers import AutoTokenizer

        self.tokenizer_ = AutoTokenizer.from_pretrained(self.pretrained)
        self.eos_id_ = self.tokenizer_.eos_token_id
        self.pad_id_ = self.tokenizer_.pad_token_id if self.tokenizer_.pad_token_id is not None else self.eos_id_
        self.prefix_ids_ = [
            self.tokenizer_(PREFIX.format(tag=tag), add_special_tokens=False)["input_ids"] for tag in LABELS
        ]

    def _text_ids(self, texts):
        """Each passage's tokens, cut to max_text_tokens, plus end-of-text."""
        encoded = self.tokenizer_(list(texts), add_special_tokens=False)["input_ids"]
        return [ids[: self.max_text_tokens] + [self.eos_id_] for ids in encoded]

    # ---- the core: summed log-likelihood of the passage tokens ------------

    def _batch(self, pairs, device):
        """Right-padded ids, attention mask and scored-token mask for (tag, text ids) pairs."""
        import torch

        rows = [self.prefix_ids_[tag] + ids for tag, ids in pairs]
        width = max(len(row) for row in rows)
        ids = torch.full((len(rows), width), self.pad_id_, dtype=torch.long)
        attention = torch.zeros((len(rows), width), dtype=torch.long)
        scored = torch.zeros((len(rows), width), dtype=torch.bool)
        for i, ((tag, text), row) in enumerate(zip(pairs, rows)):
            ids[i, : len(row)] = torch.tensor(row)
            attention[i, : len(row)] = 1
            scored[i, len(self.prefix_ids_[tag]) : len(row)] = True
        return ids.to(device), attention.to(device), scored.to(device)

    @staticmethod
    def _token_log_probs(lm, ids, attention, scored, chunk=2048):
        """Per-row sum of log p(token | earlier tokens) over the scored tokens."""
        import torch

        hidden = lm.get_decoder()(input_ids=ids, attention_mask=attention).last_hidden_state
        # Position t predicts token t + 1.
        targets = scored[:, 1:]
        picked = hidden[:, :-1][targets]
        wanted = ids[:, 1:][targets]
        row_of = torch.arange(ids.shape[0], device=ids.device)[:, None].expand_as(targets)[targets]
        head = lm.get_output_embeddings()
        sums = torch.zeros(ids.shape[0], device=ids.device, dtype=torch.float32)
        for start in range(0, len(wanted), chunk):
            logits = head(picked[start : start + chunk]).float()
            log_p = -torch.nn.functional.cross_entropy(logits, wanted[start : start + chunk], reduction="none")
            sums = sums.index_add(0, row_of[start : start + chunk], log_p)
        return sums

    # ---- training --------------------------------------------------------

    def fit(self, texts, y):
        import torch
        from transformers import get_cosine_schedule_with_warmup

        y = np.asarray(y)
        self.classes_ = np.arange(len(LABELS))
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.device_ = pick_device()
        self._load_tokenizer()
        self.lm_, trainable_count = self._load_lm(self.device_)
        if self.gradient_checkpointing:
            self.lm_.get_decoder().gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        total = sum(p.numel() for p in self.lm_.parameters())
        print(f"class LM: training {trainable_count:,} of {total:,} weights", flush=True)

        text_ids = self._text_ids(texts)
        trainable = [p for p in self.lm_.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=self.lr, weight_decay=0.01)
        steps = self.epochs * int(np.ceil(len(text_ids) / self.batch_size))
        schedule = get_cosine_schedule_with_warmup(optimizer, int(0.05 * steps), steps)
        on_gpu = str(self.device_).startswith("cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=on_gpu)

        started, step, bad_in_a_row, recent = time.time(), 0, 0, []
        self.lm_.train()
        for epoch in range(self.epochs):
            for order in _length_grouped_batches([len(ids) for ids in text_ids], self.batch_size, rng):
                ids, attention, scored = self._batch([(y[i], text_ids[i]) for i in order], self.device_)
                with torch.autocast("cuda", dtype=torch.float16, enabled=on_gpu):
                    sums = self._token_log_probs(self.lm_, ids, attention, scored)
                loss = -sums.sum() / scored[:, 1:].sum()  # mean over scored tokens
                # 16-bit overflow gives a NaN loss: fail early, not hours later.
                bad_in_a_row = 0 if torch.isfinite(loss) else bad_in_a_row + 1
                if bad_in_a_row >= 20:
                    raise FloatingPointError(f"the loss was not finite for 20 steps in a row (step {step})")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(optimizer)
                scaler.update()
                schedule.step()
                optimizer.zero_grad()
                recent.append(loss.item())
                step += 1

                elapsed = time.time() - started
                if self.progress_every and step % self.progress_every == 0:
                    left = elapsed / step * (steps - step)
                    print(f"step {step}/{steps} (epoch {epoch + 1}): loss per token {np.mean(recent):.3f}, "
                          f"{elapsed / 60:.0f} min so far, about {left / 60:.0f} min left", flush=True)  # fmt: skip
                    recent = []
                if self.time_limit_hours and elapsed > self.time_limit_hours * 3600:
                    print(f"time limit of {self.time_limit_hours} h reached at step {step}/{steps}: "
                          "stopping early", flush=True)  # fmt: skip
                    self.lm_.eval()
                    return self
        self.lm_.eval()
        return self

    # ---- scoring ---------------------------------------------------------

    def _score_on(self, lm, device, jobs, text_ids, out, progress):
        """Fill out[row, tag] for each (tag, rows) job, on one device."""
        import torch

        lm.eval()
        on_gpu = str(device).startswith("cuda")
        with torch.no_grad():
            for tag, rows in jobs:
                for start in range(0, len(rows), self.score_batch_size):
                    chunk = rows[start : start + self.score_batch_size]
                    ids, attention, scored = self._batch([(tag, text_ids[i]) for i in chunk], device)
                    with torch.autocast("cuda", dtype=torch.float16, enabled=on_gpu):
                        sums = self._token_log_probs(lm, ids, attention, scored)
                    out[chunk, tag] = sums.cpu().numpy()
                progress(len(rows))

    def score(self, texts, candidates=None):
        """Matrix n x 18 of log p(text | tag); NaN where `candidates` (n x 18, bool) is False.

        Scoring costs one pass of the model per (passage, class) pair, so on
        the test it can be limited to a few candidate classes per passage.
        Every GPU is used: each extra one gets its own copy of the model.
        """
        import torch

        text_ids = self._text_ids(texts)
        n = len(text_ids)
        candidates = np.ones((n, len(LABELS)), dtype=bool) if candidates is None else np.asarray(candidates)
        out = np.full((n, len(LABELS)), np.nan)
        # Rows of similar length in one batch: little padding.
        by_length = np.argsort([len(ids) for ids in text_ids], kind="stable")
        jobs = [(tag, by_length[candidates[by_length, tag]]) for tag in range(len(LABELS))]
        jobs = [job for job in jobs if len(job[1])]

        devices = [self.device_]
        models = [self.lm_]
        if str(self.device_).startswith("cuda"):
            lora = {k: v for k, v in self.lm_.state_dict().items() if ".lora_" in k}
            for extra in range(1, torch.cuda.device_count()):
                copy, _ = self._load_lm(f"cuda:{extra}")
                copy.load_state_dict(lora, strict=False)
                devices.append(f"cuda:{extra}")
                models.append(copy)

        total_pairs = int(candidates.sum())
        done, lock, started = [0], threading.Lock(), time.time()

        def progress(count):
            with lock:
                before = done[0]
                done[0] += count
                # About every 10%, not after every class.
                if before * 10 // total_pairs == done[0] * 10 // total_pairs:
                    return
                elapsed = time.time() - started
                left = elapsed / done[0] * (total_pairs - done[0])
                print(f"class LM: scored {done[0]}/{total_pairs} (passage, class) pairs, "
                      f"{elapsed / 60:.0f} min so far, about {left / 60:.0f} min left", flush=True)  # fmt: skip

        shares = [jobs[k :: len(devices)] for k in range(len(devices))]
        errors = []

        def work(k):
            try:
                self._score_on(models[k], devices[k], shares[k], text_ids, out, progress)
            except BaseException as error:  # re-raised below, in the main thread
                errors.append(error)

        threads = [threading.Thread(target=work, args=(k,)) for k in range(len(devices))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        del models[1:]
        if errors:
            raise errors[0]
        return out

    def predict_proba(self, texts, candidates=None):
        scores = self.score(texts, candidates) / self.temperature
        scores = np.where(np.isnan(scores), -np.inf, scores)
        scores -= scores.max(axis=1, keepdims=True)
        probs = np.exp(scores)
        return probs / probs.sum(axis=1, keepdims=True)

    def predict(self, texts):
        return self.classes_[self.predict_proba(texts).argmax(axis=1)]

    # ---- saving ----------------------------------------------------------

    def save(self, folder):
        """The LoRA weights and settings; the base model is loaded again from its own input."""
        import torch

        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        lora = {k: v for k, v in self.lm_.state_dict().items() if ".lora_" in k}
        torch.save(lora, folder / LORA_FILE)
        settings = {"tags": LABELS, "prefix": PREFIX, "max_text_tokens": self.max_text_tokens,
                    "lora_rank": self.lora_rank, "lora_alpha": self.lora_alpha,
                    "score_batch_size": self.score_batch_size,
                    "base_hidden_size": self.lm_.config.hidden_size}  # fmt: skip
        (folder / MARKER_FILE).write_text(json.dumps(settings))
        return folder


def load_class_lm(folder, base=None):
    """A ClassTaggedLM saved with .save(), ready to score.

    `base` is the folder of its base model; by default the attached causal
    language model of the saved width (src.features.llm.find_llm).
    """
    import torch

    folder = Path(folder)
    settings = json.loads((folder / MARKER_FILE).read_text())
    if settings["tags"] != LABELS or settings["prefix"] != PREFIX:
        raise ValueError(f"{folder} was trained with other tags or another prefix")
    if base is None:
        from src.features.llm import find_llm

        base = find_llm(hidden_size=settings["base_hidden_size"])
    model = ClassTaggedLM(
        base, max_text_tokens=settings["max_text_tokens"], lora_rank=settings["lora_rank"],
        lora_alpha=settings["lora_alpha"], score_batch_size=settings["score_batch_size"],
    )  # fmt: skip
    model.classes_ = np.arange(len(LABELS))
    model.device_ = pick_device()
    model._load_tokenizer()
    model.lm_, _ = model._load_lm(model.device_)
    lora = torch.load(folder / LORA_FILE, map_location="cpu")
    missing = set(lora) - set(model.lm_.state_dict())
    assert not missing, f"LoRA weights with no place in the base model: {sorted(missing)[:3]}"
    model.lm_.load_state_dict(lora, strict=False)
    model.lm_.eval()
    return model


def _length_grouped_batches(lengths, batch_size, rng):
    """Shuffled batches of row indices, each of similar lengths (less padding)."""
    order = rng.permutation(len(lengths))
    chunk = batch_size * 64
    batches = []
    for start in range(0, len(order), chunk):
        part = order[start : start + chunk]
        part = part[np.argsort([lengths[i] for i in part], kind="stable")]
        batches += [part[i : i + batch_size] for i in range(0, len(part), batch_size)]
    return [batches[i] for i in rng.permutation(len(batches))]
