"""[Track 1] Per-channel activation statistics.

StatsCollector is fed by hooks.run_pass over the *eval* split and accumulates, for
every (layer, hook), per-channel running values needed for:
    max_abs, rms, max_abs_nopos0      (see docs/data_contract.md)
Accumulate sums of squares in float64 (numerically safer) and a token count.

result() returns {hook_name: np.ndarray [n_layers, len(STATS), channels]} (float32),
ready to be stacked over steps by run.py and written with DatasetWriter.
export.summarize_channels() turns one [channels] slice into the scalar summaries.
"""

from __future__ import annotations

import numpy as np

from .hooks import Batch, Collector


class StatsCollector(Collector):
    def __init__(self, n_layers: int, d_model: int) -> None:
        self.n_layers = n_layers
        self.d_model = d_model

    def begin_batch(self, batch: Batch) -> None:
        raise NotImplementedError

    def observe(self, layer, hook, module, x) -> None:
        raise NotImplementedError

    def result(self) -> dict[str, np.ndarray]:
        raise NotImplementedError
