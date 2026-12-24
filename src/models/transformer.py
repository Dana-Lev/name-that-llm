"""Fine-tune a pretrained text encoder (DeBERTa-v3) to name the model.

The encoder reads the passage as tokens, we average its output vectors over
the passage and put one linear layer with 18 outputs on top. All weights are
trained, with a small learning rate for the pretrained part.

A large language model (Qwen 3) is fine-tuned the same way but with LoRA:
its own weights stay frozen in 16-bit precision, and each linear layer gets
a small trainable correction of low rank (see _lora_linear_class). Only those
corrections and the output layer are trained and saved.

torch and transformers are imported inside the class so the rest of the
project works without them.
"""

import json
import os
import time
from pathlib import Path

import numpy as np

DEFAULT_MODEL = "microsoft/deberta-v3-base"
MARKER_FILE = "ntl_encoder.json"  # written by FineTunedEncoder.save
HEAD_FILE = "ntl_head.pt"
LORA_FILE = "ntl_lora.pt"  # the LoRA weights of an encoder trained with lora_rank


def find_pretrained(name=DEFAULT_MODEL):
    """Where to load the pretrained weights from (`name` may also be a folder).

    Kaggle notebooks run without internet, so there the weights must be
    attached as an input; we look for a folder under /kaggle/input whose path
    contains the model's short name. Elsewhere the Hugging Face name is used
    (downloaded once, then cached). $NTL_PRETRAINED_DIR overrides both.
    """
    override = os.environ.get("NTL_PRETRAINED_DIR")
    if override:
        return override
    if Path(name).is_dir():
        return name
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        return find_weights_folder(kaggle_input, name)
    return name


def _squash(text):
    """Lower-case letters and digits only, so 'DeBERTa-v3-base' matches 'debertav3base'."""
    return "".join(ch for ch in text.lower() if ch.isalnum())


def find_weights_folder(root, name=DEFAULT_MODEL):
    """The folder under `root` that holds the pretrained model `name`.

    It must have a config.json next to a weights file, and its path must
    contain the model's short name (ignoring case and punctuation). An input
    that is merely called deberta-v3-base but has no weights doesn't count.
    """
    short = name.split("/")[-1]
    for config in sorted(Path(root).rglob("config.json")):
        folder = config.parent
        has_weights = any((folder / f).exists() for f in ("model.safetensors", "pytorch_model.bin"))
        if has_weights and _squash(short) in _squash(str(folder)):
            return str(folder)
    raise FileNotFoundError(
        f"no pretrained {short} weights under {root}: attach an input that contains "
        "config.json together with pytorch_model.bin or model.safetensors"
    )


_lora_class = None  # built on first use, so this module imports without torch


def _lora_linear_class():
    """A frozen nn.Linear plus a trainable low-rank correction.

    output = base(x) + (alpha / rank) * B(A(dropout(x))), with A of shape
    rank x in and B of shape out x rank. B starts at zero, so training starts
    from the pretrained model exactly. A and B are kept in 32-bit precision.
    """
    global _lora_class
    if _lora_class is not None:
        return _lora_class
    import math

    from torch import nn

    class _LoRALinear(nn.Module):
        def __init__(self, base, rank, alpha, dropout):
            super().__init__()
            self.base = base
            self.lora_a = nn.Linear(base.in_features, rank, bias=False)
            self.lora_b = nn.Linear(rank, base.out_features, bias=False)
            nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_b.weight)
            self.dropout = nn.Dropout(dropout)
            self.scale = alpha / rank

        def forward(self, x):
            correction = self.lora_b(self.lora_a(self.dropout(x.to(self.lora_a.weight.dtype))))
            return self.base(x) + (self.scale * correction).to(x.dtype)

    _lora_class = _LoRALinear
    return _lora_class


def add_lora(model, rank, alpha, dropout=0.05):
    """Freeze `model` and wrap every nn.Linear in it with LoRA.

    Returns the number of trainable weights added.
    """
    from torch import nn

    lora = _lora_linear_class()
    model.requires_grad_(False)
    targets = [
        (parent, name, child)
        for parent in model.modules()
        for name, child in parent.named_children()
        if isinstance(child, nn.Linear)
    ]
    for parent, name, child in targets:
        setattr(parent, name, lora(child, rank, alpha, dropout))
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def keep_first_layers(model, n):
    """Drop every transformer layer after the first n.

    For naming the model, early layers of a frozen Qwen 3 4B carried more
    signal than later ones (src/features/llm.py), and half the layers is half
    the compute.
    """
    model.layers = model.layers[:n]
    model.config.num_hidden_layers = n
    if getattr(model.config, "layer_types", None):
        model.config.layer_types = model.config.layer_types[:n]


def split_across(encoder, devices, first):
    """Spread a Qwen 3 encoder over two devices: the embedding and the first
    `first` layers on devices[0], the other layers and the final norm on devices[1].

    For a model too large for one 15 GB T4 (Qwen 3 14B). accelerate adds hooks
    that move each layer's inputs to its device, so the layers run one after
    the other: this saves memory, not time.
    """
    from accelerate import dispatch_model

    device_map = {"embed_tokens": devices[0], "rotary_emb": devices[0], "norm": devices[1]}
    for i in range(len(encoder.layers)):
        device_map[f"layers.{i}"] = devices[0] if i < first else devices[1]
    return dispatch_model(encoder, device_map=device_map)


FP16_LIMIT = 60000.0  # just under the largest 16-bit number, 65,504


def guard_fp16_layers(encoder):
    """Keep each layer's output inside the 16-bit range, and record its largest value.

    A frozen model run in 16 bits carries a few values in the thousands
    between layers; training a LoRA on Qwen 3 14B pushed one past 65,504,
    the output became infinite and the loss NaN (two runs stopped at step
    335). A hook on every layer replaces infinities with +-60,000 and NaN
    with 0, the same guard T5 uses in 16 bits. Returns a dict, layer number
    -> largest absolute output seen, that the hooks keep updating, so the
    training log can show how close the model runs to the limit.
    """
    import torch

    peaks = {}

    def hook_for(number):
        def hook(module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            if hidden.dtype != torch.float16:
                return None
            peak = hidden.detach().abs().amax().float()
            peaks[number] = torch.maximum(peaks[number], peak.to(peaks[number].device)) if number in peaks else peak
            fixed = torch.nan_to_num(hidden, nan=0.0, posinf=FP16_LIMIT, neginf=-FP16_LIMIT)
            fixed = fixed.clamp(-FP16_LIMIT, FP16_LIMIT)
            return (fixed, *output[1:]) if isinstance(output, tuple) else fixed

        return hook

    for number, layer in enumerate(encoder.layers, start=1):
        layer.register_forward_hook(hook_for(number))
    return peaks


def report_peaks(peaks):
    """'largest layer output 41,234 (layer 3)', and start counting afresh."""
    if not peaks:
        return ""
    values = {number: peak.item() for number, peak in peaks.items()}
    peaks.clear()
    top = max(values, key=lambda number: values[number])
    return f"; largest layer output {values[top]:,.0f} (layer {top})"


def mean_pool(hidden, mask):
    """Mean of the token vectors over real tokens only; padding has mask 0.

    Summed in 32 bits: the outputs of a language model's middle layers hold a
    few values in the thousands, and their sum over a passage passes the
    16-bit limit of 65,504 (the first 14B run failed on exactly that).
    """
    weights = mask.to(hidden.device).unsqueeze(-1).float()
    return (hidden.float() * weights).sum(1) / weights.sum(1)


def rms_normalise(x, eps=1e-6):
    """Scale each row to root-mean-square 1, in 32 bits.

    Layers of a language model differ in scale by orders of magnitude, so the
    vectors read from several layers are put on one scale before they are
    joined.
    """
    x = x.float()
    return x / (x.pow(2).mean(-1, keepdim=True) + eps).sqrt()


def pick_device():
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class FineTunedEncoder:
    """Same interface as the scikit-learn models: fit, predict_proba, classes_."""

    def __init__(
        self,
        pretrained=DEFAULT_MODEL,
        epochs=6,
        lr=3e-5,
        head_lr_factor=20,
        batch_size=16,
        max_length=512,
        label_smoothing=0.05,
        seed=42,
        verbose=False,
        fast=False,
        progress_every=0,
        time_limit_hours=None,
        balanced=False,
        lora_rank=None,
        lora_alpha=32,
        keep_layers=None,
        gradient_checkpointing=False,
        start_from=None,
        readout_layers=None,
        split_after=None,
        clamp_fp16=False,
    ):
        """fast=True is for large training sets on a GPU: 16-bit arithmetic
        and batches of passages of similar length. progress_every=N prints
        the loss and the time left every N steps. time_limit_hours stops
        training early, so a Kaggle run (killed at 12 hours) still saves.
        balanced=True weights the loss by 1 / (passages of that model), so
        models with few training passages count as much as the others, as
        they do in balanced accuracy.
        lora_rank=r trains a LoRA correction of rank r on a frozen 16-bit
        model (for a large language model) instead of all weights;
        keep_layers=n keeps only its first n layers. gradient_checkpointing
        recomputes activations in the backward pass to save GPU memory.
        start_from=folder continues training a model saved with .save()
        (same classes and settings) instead of starting a new head.
        readout_layers=(k1, k2, ...) reads the passage from the outputs of
        those layers (1 = the first; with keep_layers=n, n is the last, after
        the final norm), each averaged over the passage and scaled to one size,
        and joined, instead of from the last layer only.
        split_after=k spreads a LoRA model over two GPUs, its first k layers
        on the first (see split_across), when two are available; it also loads
        only the first keep_layers layers from disk.
        clamp_fp16=True keeps a 16-bit LoRA model's layer outputs inside the
        16-bit range (see guard_fp16_layers) and logs the largest one."""
        self.pretrained = pretrained
        self.epochs = epochs
        self.lr = lr
        self.head_lr_factor = head_lr_factor
        self.batch_size = batch_size
        self.max_length = max_length
        self.label_smoothing = label_smoothing
        self.seed = seed
        self.verbose = verbose
        self.fast = fast
        self.progress_every = progress_every
        self.time_limit_hours = time_limit_hours
        self.balanced = balanced
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.keep_layers = keep_layers
        self.gradient_checkpointing = gradient_checkpointing
        self.start_from = start_from
        self.readout_layers = list(readout_layers) if readout_layers else None
        self.split_after = split_after
        self.clamp_fp16 = clamp_fp16
        self.peaks_ = {}

    def _devices(self):
        """[first, last] devices of a model split over two GPUs, else [the one device]."""
        import torch

        if self.split_after and self.device_ == "cuda" and torch.cuda.device_count() >= 2:
            return ["cuda:0", "cuda:1"]
        return [self.device_]

    def _head_width(self):
        return self.encoder_.config.hidden_size * len(self.readout_layers or [None])

    def _load_network(self, source):
        """Tokenizer and encoder from `source`, on self.device_."""
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer_ = AutoTokenizer.from_pretrained(source)
        if self.tokenizer_.pad_token is None:
            self.tokenizer_.pad_token = self.tokenizer_.eos_token
        self.tokenizer_.padding_side = "right"  # mean pooling uses the mask, so either side works
        self.head_device_ = self.device_
        if not self.lora_rank:
            # .float(): the published DeBERTa-v3 weights are stored in 16-bit
            # precision, and training all of them in 16 bits turns the loss into NaN.
            self.encoder_ = AutoModel.from_pretrained(source).float().to(self.device_)
            if self.gradient_checkpointing:
                self.encoder_.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            return
        dtype = torch.float16 if self.device_ == "cuda" else torch.float32
        extra = {}
        if self.split_after and self.keep_layers:
            # Read only the layers kept: all 40 layers of Qwen 3 14B do not fit in memory.
            from transformers import AutoConfig

            config = AutoConfig.from_pretrained(source)
            config.num_hidden_layers = self.keep_layers
            if getattr(config, "layer_types", None):
                config.layer_types = config.layer_types[: self.keep_layers]
            extra["config"] = config
        try:  # the argument was renamed from torch_dtype to dtype in newer transformers
            encoder = AutoModel.from_pretrained(source, dtype=dtype, **extra)
        except TypeError:
            encoder = AutoModel.from_pretrained(source, torch_dtype=dtype, **extra)
        if self.keep_layers:
            keep_first_layers(encoder, self.keep_layers)
        trainable = add_lora(encoder, self.lora_rank, self.lora_alpha)
        if self.gradient_checkpointing:
            encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if self.verbose:
            total = sum(p.numel() for p in encoder.parameters())
            print(f"LoRA: training {trainable:,} of {total:,} weights", flush=True)
        devices = self._devices()
        if len(devices) > 1:
            self.encoder_ = split_across(encoder, devices, self.split_after)
            self.head_device_ = devices[-1]
            if self.verbose:
                print(f"split over {devices}: layers 1-{self.split_after} on the first", flush=True)
        else:
            self.encoder_ = encoder.to(self.device_)
        if self.clamp_fp16:
            self.peaks_ = guard_fp16_layers(self.encoder_)

    def _autocast(self):
        import contextlib

        import torch

        if self.fast and self.device_ == "cuda":
            return torch.autocast("cuda", dtype=torch.float16)
        return contextlib.nullcontext()

    def _training_order(self, texts, rng):
        """Shuffled row order for one epoch.

        With fast=True, rows are shuffled, cut into chunks of 64 batches,
        sorted by length inside each chunk, and the batches shuffled again:
        still random, but with little padding.
        """
        order = rng.permutation(len(texts))
        if not self.fast:
            return order
        chunk = self.batch_size * 64
        batches = []
        for start in range(0, len(order), chunk):
            part = order[start : start + chunk]
            part = part[np.argsort([len(texts[i]) for i in part], kind="stable")]
            batches += [part[i : i + self.batch_size] for i in range(0, len(part), self.batch_size)]
        return np.concatenate([batches[i] for i in rng.permutation(len(batches))])

    def _batches(self, texts, order):
        import torch

        for start in range(0, len(order), self.batch_size):
            rows = order[start : start + self.batch_size]
            encoded = self.tokenizer_(
                [texts[i] for i in rows],
                truncation=True,
                max_length=self.max_length,
                padding=True,
                return_tensors="pt",
            )
            yield rows, {
                "ids": encoded["input_ids"].to(self.device_),
                "mask": encoded["attention_mask"].to(self.device_),
            }

    def _n_items(self, texts):
        """How many items one epoch draws batches of batch_size from."""
        return len(texts)

    def _extra_settings(self):
        """Settings a subclass adds to the saved marker file."""
        return {}

    def _logits(self, ids, mask):
        import torch

        if self.readout_layers:
            states = self.encoder_(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
            pooled = torch.cat(
                [rms_normalise(mean_pool(states[k], mask)).to(self.head_device_) for k in self.readout_layers], dim=-1
            )
        else:
            hidden = self.encoder_(input_ids=ids, attention_mask=mask).last_hidden_state
            pooled = mean_pool(hidden, mask).to(self.head_device_)
        return self.head_(self.dropout_(pooled))

    def fit(self, texts, y):
        import torch
        from torch import nn
        from transformers import get_cosine_schedule_with_warmup

        texts = list(texts)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        targets = np.searchsorted(self.classes_, y)

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.device_ = pick_device()
        if self.start_from and not self.lora_rank:  # a full model was saved whole
            self._load_network(self.start_from)
        else:
            self._load_network(find_pretrained(self.pretrained))
        self.dropout_ = nn.Dropout(0.1)
        self.head_ = nn.Linear(self._head_width(), len(self.classes_)).to(self.head_device_)
        if self.start_from:
            self._load_saved_weights(Path(self.start_from))

        # The new layer starts from random weights, so it gets a larger step
        # than the pretrained encoder.
        # With LoRA only the corrections are trainable; the frozen weights are left out.
        trainable = [p for p in self.encoder_.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            [
                {"params": trainable, "lr": self.lr},
                {"params": self.head_.parameters(), "lr": self.lr * self.head_lr_factor},
            ],
            weight_decay=0.01,
        )
        steps = self.epochs * int(np.ceil(self._n_items(texts) / self.batch_size))
        schedule = get_cosine_schedule_with_warmup(optimizer, int(0.1 * steps), steps)
        parameters = trainable + list(self.head_.parameters())
        # 16-bit arithmetic needs the loss scaled up so small gradients survive.
        scaler = torch.amp.GradScaler("cuda", enabled=self.fast and self.device_ == "cuda")
        class_weights = None
        if self.balanced:
            counts = np.bincount(targets, minlength=len(self.classes_))
            # Mean weight 1 over the passages, so the learning rate means the same.
            class_weights = torch.tensor(len(targets) / (len(counts) * counts), dtype=torch.float32)
            class_weights = class_weights.to(self.head_device_)

        started = time.time()
        step = 0
        bad_in_a_row = 0
        for epoch in range(self.epochs):
            self.encoder_.train()
            self.dropout_.train()
            total, seen, recent = 0.0, 0, []
            for rows, inputs in self._batches(texts, self._training_order(texts, rng)):
                target = torch.tensor(targets[rows]).to(self.head_device_)
                with self._autocast():
                    logits = self._logits(**inputs)
                loss = nn.functional.cross_entropy(
                    logits.float(), target, weight=class_weights, label_smoothing=self.label_smoothing
                )
                # 16-bit overflow in the frozen model gives a NaN loss: fail early, not 8 hours later.
                bad_in_a_row = 0 if torch.isfinite(loss) else bad_in_a_row + 1
                if bad_in_a_row == 1:  # what the model looked like when it first went wrong
                    broken = sum(int(not torch.isfinite(p).all()) for p in parameters)
                    print(f"step {step}: loss not finite; learning rate {schedule.get_last_lr()[0]:.2e}, "
                          f"loss scale {scaler.get_scale():.0f}, {broken} weight tensors not finite"
                          f"{report_peaks(self.peaks_)}", flush=True)  # fmt: skip
                if bad_in_a_row >= 20:
                    raise FloatingPointError(f"the loss was not finite for 20 steps in a row (step {step})")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(parameters, 1.0)
                scaler.step(optimizer)
                scaler.update()
                schedule.step()
                optimizer.zero_grad()
                total += loss.item() * len(rows)
                seen += len(rows)
                recent.append(loss.item())
                step += 1

                elapsed = time.time() - started
                if self.progress_every and step % self.progress_every == 0:
                    left = elapsed / step * (steps - step)
                    print(f"step {step}/{steps} (epoch {epoch + 1}): loss {np.mean(recent):.3f}, "
                          f"{elapsed / 60:.0f} min so far, about {left / 60:.0f} min left"
                          f"{report_peaks(self.peaks_)}", flush=True)  # fmt: skip
                    recent = []
                if self.time_limit_hours and elapsed > self.time_limit_hours * 3600:
                    print(f"time limit of {self.time_limit_hours} h reached at step {step}/{steps}: "
                          "stopping early", flush=True)  # fmt: skip
                    return self
            if self.verbose:
                print(f"epoch {epoch + 1}/{self.epochs}: training loss {total / seen:.3f}", flush=True)
        return self

    def _load_saved_weights(self, folder):
        """The head, and for LoRA the LoRA weights, of a model saved with .save()."""
        import torch

        settings = json.loads((folder / MARKER_FILE).read_text())
        if settings["classes"] != self.classes_.tolist():
            raise ValueError(f"{folder} knows classes {settings['classes']}, not {self.classes_.tolist()}")
        for key in ("lora_rank", "keep_layers", "readout_layers"):
            if settings.get(key) != getattr(self, key):
                raise ValueError(f"{folder} was saved with {key}={settings.get(key)}, not {getattr(self, key)}")
        if self.lora_rank:
            lora = torch.load(folder / LORA_FILE, map_location="cpu")
            missing = set(lora) - set(self.encoder_.state_dict())
            assert not missing, f"LoRA weights with no place in the base model: {sorted(missing)[:3]}"
            self.encoder_.load_state_dict(lora, strict=False)
        self.head_.load_state_dict(torch.load(folder / HEAD_FILE, map_location="cpu"))

    def save(self, folder):
        """Write everything predict_proba needs; load it back with load_encoder."""
        import torch

        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        if self.lora_rank:
            # Only the LoRA weights: the frozen model is loaded again from its own input.
            lora = {k: v for k, v in self.encoder_.state_dict().items() if ".lora_" in k}
            torch.save(lora, folder / LORA_FILE)
        else:
            self.encoder_.save_pretrained(folder)
            self.tokenizer_.save_pretrained(folder)
        torch.save(self.head_.state_dict(), folder / HEAD_FILE)
        settings = {"classes": self.classes_.tolist(), "batch_size": self.batch_size,
                    "max_length": self.max_length, "fast": self.fast, "lora_rank": self.lora_rank,
                    "lora_alpha": self.lora_alpha, "keep_layers": self.keep_layers,
                    "readout_layers": self.readout_layers, "split_after": self.split_after,
                    "clamp_fp16": self.clamp_fp16, **self._extra_settings()}  # fmt: skip
        if self.lora_rank:  # which base model to load again, when two sizes are attached
            settings["base_hidden_size"] = self.encoder_.config.hidden_size
        (folder / MARKER_FILE).write_text(json.dumps(settings))
        return folder

    def predict_proba(self, texts):
        import torch

        texts = list(texts)
        self.encoder_.eval()
        self.dropout_.eval()
        probs = np.zeros((len(texts), len(self.classes_)))
        # Similar lengths in one batch means less padding, so faster.
        order = np.argsort([len(text) for text in texts], kind="stable")
        with torch.no_grad():
            for rows, inputs in self._batches(texts, order):
                with self._autocast():
                    logits = self._logits(**inputs)
                probs[rows] = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        return probs

    def predict(self, texts):
        return self.classes_[self.predict_proba(texts).argmax(axis=1)]


def free_gpu():
    """Return the memory of models no longer referenced to the GPU."""
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_encoder(folder, base=None, cls=None, **extra):
    """A FineTunedEncoder saved with .save(), ready to predict.

    A LoRA model also needs its frozen base model: `base`, or else the
    language model attached as an input (src.features.llm.find_llm).
    `cls` builds a subclass instead, with `extra` as its own settings.
    """
    import torch
    from torch import nn

    folder = Path(folder)
    settings = json.loads((folder / MARKER_FILE).read_text())
    lora_rank = settings.get("lora_rank")
    model = (cls or FineTunedEncoder)(
        str(folder), batch_size=settings["batch_size"], max_length=settings["max_length"],
        fast=settings["fast"], lora_rank=lora_rank, lora_alpha=settings.get("lora_alpha", 32),
        keep_layers=settings.get("keep_layers"), readout_layers=settings.get("readout_layers"),
        split_after=settings.get("split_after"), clamp_fp16=settings.get("clamp_fp16", False),
        **extra,
    )  # fmt: skip
    model.classes_ = np.array(settings["classes"])
    model.device_ = pick_device()
    if lora_rank:
        from src.features.llm import find_llm

        model._load_network(base or find_llm(hidden_size=settings.get("base_hidden_size")))
        lora = torch.load(folder / LORA_FILE, map_location="cpu")
        missing = set(lora) - set(model.encoder_.state_dict())
        assert not missing, f"LoRA weights with no place in the base model: {sorted(missing)[:3]}"
        model.encoder_.load_state_dict(lora, strict=False)
    else:
        model._load_network(folder)
    model.dropout_ = nn.Dropout(0.1)
    model.head_ = nn.Linear(model._head_width(), len(model.classes_))
    model.head_.load_state_dict(torch.load(folder / HEAD_FILE, map_location="cpu"))
    model.head_.to(model.head_device_)
    return model


def find_saved_encoder(root="/kaggle/input", name=None):
    """Folder of an encoder saved by .save(): $NTL_ENCODER_DIR, or the only one under `root`.

    `name` is the folder the training run saved into (deberta_pool_long,
    deberta_pool_big, ...); with it, only that encoder counts, so several
    can be attached at once. Without it, two saved encoders under `root` is
    an error rather than a guess, so a submission never silently loads the
    wrong one.
    """
    override = os.environ.get("NTL_ENCODER_DIR")
    if override and name is None:
        if not (Path(override) / MARKER_FILE).exists():
            raise FileNotFoundError(f"$NTL_ENCODER_DIR={override} has no {MARKER_FILE}")
        return Path(override)
    hits = sorted(Path(root).rglob(MARKER_FILE))
    if name is not None:
        hits = [hit for hit in hits if hit.parent.name == name]
    if not hits:
        what = f"saved encoder {name}" if name else f"saved encoder ({MARKER_FILE})"
        raise FileNotFoundError(
            f"no {what} under {root}: attach the output of the notebook that trained it "
            "(train_deberta_pool*.ipynb) as an input"
        )
    if len(hits) > 1:
        found = ", ".join(str(hit.parent) for hit in hits)
        raise ValueError(f"more than one saved encoder under {root} ({found}): attach only one")
    return hits[0].parent


class SavedEncoder:
    """An encoder trained in another notebook. fit() only loads it.

    The training passages given to fit are ignored: the model already learned
    from the open pool. This lets a submission use a model that takes hours
    to train. `name` picks one encoder when several are attached (see
    find_saved_encoder).
    """

    def __init__(self, name=None):
        self.name = name

    def fit(self, texts, y):
        self.folder_ = find_saved_encoder(name=self.name)
        settings = json.loads((self.folder_ / MARKER_FILE).read_text())
        self.classes_ = np.array(settings["classes"])
        return self

    def predict_proba(self, texts):
        # Loaded only while it predicts, then freed: a submission can use
        # several large models (two Qwen 3 4B among them), and a T4 has 15 GB.
        model = load_encoder(self.folder_)
        try:
            return model.predict_proba(texts)
        finally:
            del model
            free_gpu()

    def predict(self, texts):
        return self.classes_[self.predict_proba(texts).argmax(axis=1)]


def build_deberta_base(**kwargs):
    return FineTunedEncoder("microsoft/deberta-v3-base", lr=3e-5, **kwargs)


def build_deberta_small(**kwargs):
    return FineTunedEncoder("microsoft/deberta-v3-small", lr=5e-5, **kwargs)
