"""A reader that sees several passages of one prompt in a single input.

FineTunedEncoder reads each passage alone, so it cannot tell what a passage
owes to its prompt from what it owes to its author; centring corrects the
scores afterwards (src/models/centred.py). Here up to `group_size` passages
that answer the same prompt are put in one input, one after the other. A
language model reads left to right, so each passage is read knowing the ones
before it. Every passage is averaged over its own tokens and gets its own
18-way output and its own loss.

When predicting, each prompt group is read twice, in order and reversed, so
the passage that came first (and saw nothing) comes last the second time; the
two log-probabilities are averaged.

Reading a prompt group in one input is the "group reader" of Siddhant
Rajhans's write-up (https://www.kaggle.com/competitions/name-that-llm/discussion/767293);
this code is ours.
"""

import numpy as np

from src.models.transformer import FineTunedEncoder, SavedEncoder, free_gpu, load_encoder, rms_normalise
from src.prompts import cluster_prompts

SEPARATOR = "\n\n"  # between passages, and before the first


def balanced_chunks(members, size):
    """Cut a list into the fewest chunks of at most `size`, of nearly equal length.

    Five passages become 3 + 2, not 4 + 1: nobody is left to be read alone.
    """
    members = list(members)
    n_chunks = -(-len(members) // size)
    return [[int(i) for i in part] for part in np.array_split(members, n_chunks)] if members else []


def split_groups(groups, size, seed=0):
    """Cut every group at random into groups of at most `size`; returns new group ids."""
    rng = np.random.default_rng(seed)
    out = np.zeros(len(groups), dtype=int)
    next_id = 0
    for group in np.unique(groups):
        members = rng.permutation(np.where(groups == group)[0])
        for part in balanced_chunks(members, size):
            out[part] = next_id
            next_id += 1
    return out


def span_pool(hidden, spans):
    """Mean token vector of each passage: `spans` rows are (sequence, first token, one past the last)."""
    import torch

    return torch.stack([hidden[b, start:end].float().mean(0) for b, start, end in spans])


class GroupReader(FineTunedEncoder):
    """FineTunedEncoder that reads chunks of up to `group_size` passages; batch_size counts chunks."""

    def __init__(self, *args, group_size=4, **kwargs):
        super().__init__(*args, **kwargs)
        self.group_size = group_size

    def _extra_settings(self):
        return {"group_size": self.group_size}

    def _n_items(self, texts):
        return len(self.chunks_)

    def fit(self, texts, y, chunks):
        """`chunks`: lists of row numbers of `texts`, each list one input (see src.pool.sample_chunks)."""
        self.chunks_ = [[int(i) for i in chunk] for chunk in chunks]
        assert max(len(chunk) for chunk in self.chunks_) <= self.group_size
        return super().fit(texts, y)

    def _training_order(self, texts, rng):
        """Shuffled chunk order; with fast=True, chunks of similar length share a batch
        and the longest batch comes first."""
        order = rng.permutation(len(self.chunks_))
        if not self.fast:
            return order
        length = [sum(len(texts[i]) for i in chunk) for chunk in self.chunks_]
        block = self.batch_size * 64
        batches = []
        for start in range(0, len(order), block):
            part = order[start : start + block]
            part = part[np.argsort([length[c] for c in part], kind="stable")]
            batches += [part[i : i + self.batch_size] for i in range(0, len(part), self.batch_size)]
        batches = [batches[i] for i in rng.permutation(len(batches))]
        # The longest batch goes first: if it does not fit in GPU memory, the run fails
        # in its first minute, not hours in.
        longest = max(range(len(batches)), key=lambda b: max(length[c] for c in batches[b]) * len(batches[b]))
        batches.insert(0, batches.pop(longest))
        return np.concatenate(batches)

    def _separator_ids(self):
        ids = self.tokenizer_(SEPARATOR, add_special_tokens=False)["input_ids"]
        fallback = self.tokenizer_.eos_token_id
        return ids or [self.tokenizer_.pad_token_id if fallback is None else fallback]

    def _batches(self, texts, order, chunks=None):
        """Batches of chunks; `rows` lists the passages in the order their outputs come."""
        import torch

        chunks = self.chunks_ if chunks is None else chunks
        separator = self._separator_ids()
        for first in range(0, len(order), self.batch_size):
            rows, sequences, spans = [], [], []
            for chunk in (chunks[c] for c in order[first : first + self.batch_size]):
                tokens = []
                for row in chunk:
                    passage = self.tokenizer_(
                        texts[row], add_special_tokens=False, truncation=True, max_length=self.max_length
                    )["input_ids"]
                    # The separator comes first, so no passage holds the input's first position,
                    # whose vector is unlike all others in a language model.
                    tokens += separator
                    start = len(tokens)
                    tokens += passage or separator  # an empty passage is read as a separator
                    spans.append((len(sequences), start, len(tokens)))
                    rows.append(row)
                sequences.append(tokens)
            if all(end - start <= len(separator) for _, start, end in spans) and len(spans) > 1:
                raise ValueError("the tokenizer returned almost no tokens for a whole batch of passages")
            width = max(len(tokens) for tokens in sequences)
            ids = torch.full((len(sequences), width), self.tokenizer_.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(sequences), width), dtype=torch.long)
            for i, tokens in enumerate(sequences):
                ids[i, : len(tokens)] = torch.tensor(tokens)
                mask[i, : len(tokens)] = 1
            yield np.array(rows), {"ids": ids.to(self.device_), "mask": mask.to(self.device_), "spans": spans}

    def _logits(self, ids, mask, spans):
        import torch

        if self.readout_layers:
            states = self.encoder_(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
            pooled = torch.cat(
                [rms_normalise(span_pool(states[k], spans)).to(self.head_device_) for k in self.readout_layers], dim=-1
            )
        else:
            hidden = self.encoder_(input_ids=ids, attention_mask=mask).last_hidden_state
            pooled = span_pool(hidden, spans).to(self.head_device_)
        return self.head_(self.dropout_(pooled))

    def predict_proba(self, texts, groups=None):
        """`groups`: one prompt-group id per passage (src.prompts.cluster_prompts); None reads each alone."""
        import torch

        texts = list(texts)
        groups = np.arange(len(texts)) if groups is None else np.asarray(groups)
        members = [np.where(groups == g)[0] for g in np.unique(groups)]
        alone = all(len(m) == 1 for m in members)
        self.encoder_.eval()
        self.dropout_.eval()
        log_probs = np.zeros((len(texts), len(self.classes_)))
        orders = [lambda m: m] if alone else [lambda m: m, lambda m: m[::-1]]
        with torch.no_grad():
            for reorder in orders:
                chunks = [chunk for m in members for chunk in balanced_chunks(reorder(m), self.group_size)]
                by_length = np.argsort([sum(len(texts[i]) for i in chunk) for chunk in chunks], kind="stable")
                for rows, inputs in self._batches(texts, by_length, chunks):
                    with self._autocast():
                        logits = self._logits(**inputs)
                    log_probs[rows] += torch.log_softmax(logits.float(), dim=-1).cpu().numpy() / len(orders)
        probs = np.exp(log_probs - log_probs.max(axis=1, keepdims=True))
        return probs / probs.sum(axis=1, keepdims=True)


def load_group_reader(folder, base=None):
    """A GroupReader saved with .save(), ready to predict."""
    import json
    from pathlib import Path

    from src.models.transformer import MARKER_FILE

    settings = json.loads((Path(folder) / MARKER_FILE).read_text())
    return load_encoder(folder, base, cls=GroupReader, group_size=settings["group_size"])


class SavedGroupReader(SavedEncoder):
    """A group reader trained in another notebook (train_qwen8b_group_pool.ipynb), for a submission.

    fit() only finds it, as for SavedEncoder. predict_proba groups the passages
    by prompt with the clustering that centring uses, and reads each group
    together. The test set has no prompt ids, so the groups are a guess: a
    passage put in the wrong group is read next to passages of another prompt.
    On train.csv the clustered groups score 0.581 against 0.552 read alone.

    `small` cuts every clustered group at random into groups of at most that
    many passages before reading (split_groups), so a passage is read with
    two or three others of its prompt, as most were in training.
    """

    def __init__(self, name="qwen8b_group_pool", threshold=0.90, small=None):
        super().__init__(name)
        self.threshold = threshold
        self.small = small

    def predict_proba(self, texts):
        texts = list(texts)
        groups = cluster_prompts(texts, threshold=self.threshold)
        sizes = np.bincount(groups)
        print(f"group reader: {len(sizes)} prompt groups, {(sizes == 1).sum()} passages read alone", flush=True)
        if self.small:
            groups = split_groups(groups, self.small)
        model = load_group_reader(self.folder_)
        try:
            return model.predict_proba(texts, groups)
        finally:
            del model
            free_gpu()
