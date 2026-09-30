"""[Track 1] Token-level data for View D.

TokenCollector (eval split, residual hooks only: contract.TOKEN_VIEW_HOOKS):
  * token_acts: signed activations of the tracked channels on the display tokens
    (first DISPLAY_LEN positions of the first N_DISPLAY eval sequences)
    -> np.ndarray contract.token_acts_shape(n_layers, n_tracked, n_tokens)
  * top-k triggers per (hook, layer, tracked channel) over the whole eval split,
    by |value|, k = TOP_K_TRIGGERS: keep a running top-k per batch (torch.topk on
    the flattened [B*T] values, merge with the previous top-k).
  * category_mean_abs per (hook, layer, tracked channel): running sum |x| and count
    per token category (contract.token_category; frequent ids = N_FREQUENT most common
    ids in the eval split, computed once from the probe set).

result() returns (token_acts, triggers) where triggers matches the "hooks" object of
triggers/step_<step>.json.

Also: build_probe_text() -> list of sequence dicts for probe_text.json, and
choose_tracked_channels(stats_by_step) -> list[int] used by the pilot.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .hooks import Collector


def frequent_token_ids(eval_ids: np.ndarray, n: int) -> set[int]:
    raise NotImplementedError


def build_probe_text(eval_ids: np.ndarray, tokenizer, frequent_ids: set[int]) -> list[dict]:
    raise NotImplementedError


def choose_tracked_channels(stats_by_step: list[dict[str, np.ndarray]], n: int) -> list[int]:
    """Top-n residual channels by peak max_abs over (pilot step, layer, residual hook)."""
    raise NotImplementedError


class TokenCollector(Collector):
    def __init__(self, n_layers: int, tracked: list[int], tokenizer, frequent_ids: set[int]):
        self.n_layers = n_layers
        self.tracked = tracked

    def observe(self, layer, hook, module, x) -> None:
        raise NotImplementedError

    def result(self) -> tuple[np.ndarray, dict[str, list[dict[str, Any]]]]:
        raise NotImplementedError
