"""[Track 1] Per-channel activation statistics.

StatsCollector is fed by hooks.run_pass over the *eval* split. Every call to observe()
gets one hooked input x of shape [batch, seq, channels] and folds it into running
per-channel totals for that (layer, hook). Nothing is stored per token.

After the pass, result() turns the totals into the per-channel stats of the data
contract (see contract.py):
    max_abs         max_t |x[t, c]|
    rms             sqrt(mean_t x[t, c]^2)
    max_abs_nopos0  max_t |x[t, c]| over tokens at position >= 1

result() returns {hook_name: np.ndarray [n_layers, len(STATS), channels]} (float32),
ready to be stacked over steps by run.py and written with DatasetWriter.
export.summarize_channels() turns one [channels] slice into the scalar summaries.
"""

from __future__ import annotations

import numpy as np

from .contract import HOOKS, STATS
from .hooks import Collector


class StatsCollector(Collector):
    def __init__(self, n_layers: int, d_model: int) -> None:
        self.n_layers = n_layers
        self.d_model = d_model
        self.channels = {h.name: h.width_mult * d_model for h in HOOKS}
        # Running totals per (layer, hook name), kept as tensors on the model's device so
        # observe() never waits on a GPU -> CPU copy. Created on first use.
        self._max_abs: dict[tuple[int, str], object] = {}
        self._max_abs_nopos0: dict[tuple[int, str], object] = {}
        self._sum_sq: dict[tuple[int, str], object] = {}  # float64
        self._count: dict[tuple[int, str], int] = {}  # number of tokens seen

    def observe(self, layer, hook, module, x) -> None:
        import torch

        key = (layer, hook.name)
        a = x.abs()
        batch_max = a.amax(dim=(0, 1))
        # Position 0 is the first token of each sequence; run_pass always feeds whole
        # sequences, so x[:, 0] is exactly the position-0 tokens.
        batch_max_np0 = a[:, 1:].amax(dim=(0, 1)) if x.shape[1] > 1 else torch.zeros_like(batch_max)
        batch_sum_sq = x.double().square().sum(dim=(0, 1))

        if key in self._count:
            torch.maximum(self._max_abs[key], batch_max, out=self._max_abs[key])
            torch.maximum(self._max_abs_nopos0[key], batch_max_np0, out=self._max_abs_nopos0[key])
            self._sum_sq[key] += batch_sum_sq
            self._count[key] += x.shape[0] * x.shape[1]
        else:
            self._max_abs[key] = batch_max
            self._max_abs_nopos0[key] = batch_max_np0
            self._sum_sq[key] = batch_sum_sq
            self._count[key] = x.shape[0] * x.shape[1]

    def result(self) -> dict[str, np.ndarray]:
        out = {}
        for hook, channels in self.channels.items():
            arr = np.empty((self.n_layers, len(STATS), channels), dtype=np.float32)
            for layer in range(self.n_layers):
                key = (layer, hook)
                if key not in self._count:
                    raise ValueError(f"no activations observed for layer {layer}, hook {hook}")
                rms = (self._sum_sq[key] / self._count[key]).sqrt()
                arr[layer, STATS.index("max_abs")] = self._max_abs[key].cpu().numpy()
                arr[layer, STATS.index("rms")] = rms.cpu().numpy()
                arr[layer, STATS.index("max_abs_nopos0")] = self._max_abs_nopos0[key].cpu().numpy()
            out[hook] = arr
        return out
