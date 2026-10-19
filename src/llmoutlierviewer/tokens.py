"""[Track 1] Token-level data for View D.

TokenCollector (eval split, residual hooks only: contract.TOKEN_VIEW_HOOKS) follows the
tracked channels and produces, for every (hook, layer, tracked channel):
  * token_acts: signed values on the display tokens (first DISPLAY_LEN positions of the
    first N_DISPLAY eval sequences), for shading the text
    -> np.ndarray contract.token_acts_shape(n_layers, n_tracked, n_tokens)
  * the top TOP_K_TRIGGERS tokens by |value| over the whole eval split (running top-k)
  * mean |value| per token category over the whole eval split (running sums and counts)

result() returns (token_acts, triggers) where triggers matches the "hooks" object of
triggers/step_<step>.json. Running totals stay on the model's device until result().

Also: frequent_token_ids() defines the "frequent" category, and build_probe_text()
writes the display tokens for probe_text.json.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import contract as C
from .hooks import Batch, Collector

POS0 = C.CATEGORIES.index("pos0")


def frequent_token_ids(eval_ids: np.ndarray, n: int) -> set[int]:
    """The n most common token ids in the eval split (ties broken by lower id)."""
    ids, counts = np.unique(eval_ids, return_counts=True)
    order = np.lexsort((ids, -counts))
    return {int(i) for i in ids[order[:n]]}


def decode_each(tokenizer, ids) -> list[str]:
    """Decode every id on its own, as the token view shows them."""
    seqs = [[int(i)] for i in ids]
    # HF tokenizers don't return [] for an empty batch, so handle it here.
    return tokenizer.batch_decode(seqs) if seqs else []


def build_probe_text(
    eval_ids: np.ndarray,
    tokenizer,
    frequent_ids: set[int],
    n_display: int = C.N_DISPLAY,
    display_len: int = C.DISPLAY_LEN,
) -> list[dict[str, Any]]:
    """Sequence dicts for probe_text.json: the display tokens, decoded and categorized."""
    out = []
    for q in range(min(n_display, len(eval_ids))):
        ids = [int(i) for i in eval_ids[q, :display_len]]
        tokens = decode_each(tokenizer, ids)
        cats = [
            C.token_category(t, pos, i, frequent_ids)
            for pos, (t, i) in enumerate(zip(tokens, ids, strict=True))
        ]
        out.append({"seq": q, "ids": ids, "tokens": tokens, "categories": cats})
    return out


def category_table(tokenizer, frequent_ids: set[int]) -> np.ndarray:
    """Category index of every vocabulary id when it is *not* at position 0."""
    texts = decode_each(tokenizer, range(len(tokenizer)))
    return np.array(
        [C.CATEGORIES.index(C.token_category(t, 1, i, frequent_ids)) for i, t in enumerate(texts)],
        dtype=np.int64,
    )


class TokenCollector(Collector):
    def __init__(
        self,
        n_layers: int,
        tracked: list[int],
        tokenizer,
        frequent_ids: set[int],
        n_display: int = C.N_DISPLAY,
        display_len: int = C.DISPLAY_LEN,
        top_k: int = C.TOP_K_TRIGGERS,
    ) -> None:
        self.n_layers = n_layers
        self.tracked = [int(c) for c in tracked]
        self.tokenizer = tokenizer
        self.n_display = n_display
        self.display_len = display_len
        self.top_k = top_k
        self.n_tokens = n_display * display_len
        self._category_np = category_table(tokenizer, frequent_ids)
        self._device = None  # set from the first batch
        self._top: dict[tuple[int, str], dict[str, Any]] = {}
        self._cat_sum: dict[tuple[int, str], Any] = {}  # [n_categories, n_tracked] float64
        self._cat_count = None  # [n_categories] tokens per category, same for every hook

    def _setup(self, device) -> None:
        import torch

        self._device = device
        self._category = torch.as_tensor(self._category_np, device=device)
        self._tracked_idx = torch.as_tensor(self.tracked, device=device)
        self._acts = torch.zeros(
            C.token_acts_shape(self.n_layers, len(self.tracked), self.n_tokens), device=device
        )
        self._cat_count = torch.zeros(len(C.CATEGORIES), dtype=torch.int64, device=device)

    def begin_batch(self, batch: Batch) -> None:
        import torch

        ids = batch.input_ids
        if self._device is None:
            self._setup(ids.device)
        n_batch, seq_len = ids.shape
        cat = self._category[ids]
        cat[:, 0] = POS0
        self._batch_cat = cat.reshape(-1)
        self._cat_count += torch.bincount(self._batch_cat, minlength=len(C.CATEGORIES))
        # Identity of every flattened token in this batch, for the top-k list.
        seq = torch.as_tensor(batch.seq_index, device=ids.device)
        self._batch_ref = {
            "id": ids.reshape(-1),
            "seq": seq.repeat_interleave(seq_len),
            "pos": torch.arange(seq_len, device=ids.device).repeat(n_batch),
        }
        # Rows of this batch that are display sequences, with their display slot.
        self._display_rows = [
            (row, int(q)) for row, q in enumerate(batch.seq_index) if q < self.n_display
        ]

    def observe(self, layer, hook, module, x) -> None:
        import torch

        if hook.name not in C.TOKEN_VIEW_HOOKS:
            return
        h = C.TOKEN_VIEW_HOOKS.index(hook.name)
        key = (layer, hook.name)
        v = x.index_select(-1, self._tracked_idx)  # [B, T, n_tracked], signed

        for row, q in self._display_rows:
            span = slice(q * self.display_len, (q + 1) * self.display_len)
            self._acts[layer, h, :, span] = v[row, : self.display_len].T

        flat = v.reshape(-1, len(self.tracked))
        mag = flat.abs()

        sums = torch.zeros(len(C.CATEGORIES), len(self.tracked), dtype=torch.float64)
        sums = sums.to(flat.device).index_add_(0, self._batch_cat, mag.double())
        self._cat_sum[key] = self._cat_sum[key] + sums if key in self._cat_sum else sums

        # Running top-k per channel: this batch's best k, merged with the best k so far.
        k = min(self.top_k, mag.shape[0])
        top_mag, idx = mag.topk(k, dim=0)  # [k, n_tracked]
        cand = {
            "mag": top_mag,
            "value": flat.gather(0, idx),
            **{name: ref[idx] for name, ref in self._batch_ref.items()},
        }
        if key in self._top:
            prev = self._top[key]
            cand = {name: torch.cat([prev[name], cand[name]]) for name in cand}
            k = min(self.top_k, cand["mag"].shape[0])
            _, keep = cand["mag"].topk(k, dim=0)
            cand = {name: t.gather(0, keep) for name, t in cand.items()}
        self._top[key] = cand

    def result(self) -> tuple[np.ndarray, dict[str, list[dict[str, Any]]]]:
        if self._device is None:
            raise ValueError("no batches observed")
        counts = self._cat_count.cpu().numpy()
        texts: dict[int, str] = {}
        triggers: dict[str, list[dict[str, Any]]] = {}
        for hook in C.TOKEN_VIEW_HOOKS:
            per_layer = []
            for layer in range(self.n_layers):
                key = (layer, hook)
                if key not in self._top:
                    raise ValueError(f"no activations observed for layer {layer}, hook {hook}")
                top = {name: t.cpu().numpy() for name, t in self._top[key].items()}
                means = self._cat_sum[key].cpu().numpy() / np.maximum(counts, 1)[:, None]
                missing = sorted({int(i) for i in top["id"].ravel()} - texts.keys())
                texts.update(zip(missing, decode_each(self.tokenizer, missing), strict=True))
                entry = {}
                for j, channel in enumerate(self.tracked):
                    entry[str(channel)] = {
                        "top": [
                            {
                                "id": int(top["id"][r, j]),
                                "text": texts[int(top["id"][r, j])],
                                "seq": int(top["seq"][r, j]),
                                "pos": int(top["pos"][r, j]),
                                "value": float(top["value"][r, j]),
                            }
                            for r in range(top["id"].shape[0])
                        ],
                        "category_mean_abs": {
                            cat: float(means[c, j]) for c, cat in enumerate(C.CATEGORIES)
                        },
                    }
                per_layer.append(entry)
            triggers[hook] = per_layer
        return self._acts.cpu().numpy(), triggers
