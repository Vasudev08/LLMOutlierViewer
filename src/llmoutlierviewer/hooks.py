"""Forward pre-hooks on the four linear layers of every GPT-NeoX block.

Collectors from both tracks plug into the same forward pass:

    stats = StatsCollector(...)        # Track 1 (stats.py)
    tokens = TokenCollector(...)       # Track 1 (tokens.py)
    qerr = QuantErrorCollector(...)    # Track 2 (quant.py)
    run_pass(model, probe.eval, [stats, tokens, qerr])

Each collector sees every hooked input once per batch, in FP32, and keeps whatever
running statistics it needs. Nothing is stored per token unless the collector does it.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .contract import HOOKS, HookPoint

if TYPE_CHECKING:
    import torch


@dataclass
class Batch:
    input_ids: torch.Tensor  # [B, T] on device
    seq_index: np.ndarray  # [B] row index into the split being processed
    offset: int  # seq_index[0]


class Collector:
    """Base class. Override what you need."""

    def begin_batch(self, batch: Batch) -> None:  # noqa: B027
        pass

    def observe(self, layer: int, hook: HookPoint, module, x) -> None:  # noqa: B027
        """x: FP32 tensor [B, T, channels], the input to `module` (an nn.Linear). Read-only."""

    def end_batch(self, batch: Batch, outputs) -> None:  # noqa: B027
        """outputs: the model's forward output (has .logits)."""


def iter_hook_modules(model) -> Iterator[tuple[int, HookPoint, object]]:
    """Yield (layer index, hook point, nn.Linear) for every hooked module."""
    for li, block in enumerate(model.gpt_neox.layers):
        for hook in HOOKS:
            yield li, hook, block.get_submodule(hook.module)


def iter_batches(input_ids: np.ndarray, batch_size: int, device: str) -> Iterator[Batch]:
    import torch

    for start in range(0, len(input_ids), batch_size):
        chunk = input_ids[start : start + batch_size]
        yield Batch(
            input_ids=torch.as_tensor(chunk, dtype=torch.long, device=device),
            seq_index=np.arange(start, start + len(chunk)),
            offset=start,
        )


def run_pass(
    model,
    input_ids: np.ndarray,
    collectors: Sequence[Collector],
    batch_size: int = 8,
    progress: str | None = None,
) -> None:
    """One no-grad forward pass over `input_ids`, feeding every hooked input to `collectors`."""
    import torch

    device = next(model.parameters()).device
    handles = []

    def make_hook(layer: int, hook: HookPoint):
        def pre_hook(module, args):
            x = args[0].detach().float()
            for c in collectors:
                c.observe(layer, hook, module, x)

        return pre_hook

    for layer, hook, module in iter_hook_modules(model):
        handles.append(module.register_forward_pre_hook(make_hook(layer, hook)))

    batches = iter_batches(input_ids, batch_size, str(device))
    if progress:
        from tqdm.auto import tqdm

        batches = tqdm(batches, total=-(-len(input_ids) // batch_size), desc=progress)
    try:
        with torch.no_grad():
            for batch in batches:
                for c in collectors:
                    c.begin_batch(batch)
                out = model(batch.input_ids)
                for c in collectors:
                    c.end_batch(batch, out)
    finally:
        for h in handles:
            h.remove()
