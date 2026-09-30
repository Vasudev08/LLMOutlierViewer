"""Writers for the data contract. Both the mock generator and the real pipeline use these."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from . import contract as C


def _write_f32(path: Path, array: np.ndarray, shape: tuple[int, ...]) -> None:
    if tuple(array.shape) != tuple(shape):
        raise ValueError(f"{path.name}: expected shape {shape}, got {array.shape}")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.ascontiguousarray(array, dtype="<f4").tofile(path)


def _clean(obj: Any) -> Any:
    """Make numpy scalars / NaN JSON-safe (NaN and inf become null)."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(obj), separators=(",", ":"), ensure_ascii=False))


class DatasetWriter:
    """Writes one dataset directory (visualization/data/<dataset>/)."""

    def __init__(
        self,
        out_dir: Path,
        *,
        dataset: str,
        model: str,
        source: str,
        steps: list[int],
        n_layers: int,
        d_model: int,
        tracked_channels: list[int],
        n_tokens: int,
        probe: dict[str, Any],
    ) -> None:
        self.out_dir = Path(out_dir)
        self.dataset = dataset
        self.model = model
        self.source = source
        self.steps = list(steps)
        self.n_layers = n_layers
        self.d_model = d_model
        self.tracked_channels = list(tracked_channels)
        self.n_tokens = n_tokens
        self.probe = probe
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def channels(self, hook: str) -> int:
        return next(h.width_mult for h in C.HOOKS if h.name == hook) * self.d_model

    def write_channel_stats(self, hook: str, array: np.ndarray) -> None:
        """array: [n_steps, n_layers, n_stats, channels]"""
        shape = C.channel_stats_shape(len(self.steps), self.n_layers, self.channels(hook))
        _write_f32(self.out_dir / C.channel_stats_file(hook), array, shape)

    def write_token_acts(self, step: int, array: np.ndarray) -> None:
        """array: [n_layers, n_token_view_hooks, n_tracked, n_tokens] (signed values)"""
        shape = C.token_acts_shape(self.n_layers, len(self.tracked_channels), self.n_tokens)
        _write_f32(self.out_dir / C.token_acts_file(step), array, shape)

    def write_triggers(self, step: int, hooks: dict[str, list[dict[str, Any]]]) -> None:
        _write_json(self.out_dir / C.triggers_file(step), {"step": step, "hooks": hooks})

    def write_probe_text(self, sequences: list[dict[str, Any]]) -> None:
        _write_json(
            self.out_dir / "probe_text.json",
            {"display_len": C.DISPLAY_LEN, "sequences": sequences},
        )

    def write_manifest(self, summaries: list[dict[str, Any]]) -> None:
        manifest = {
            "schema_version": C.SCHEMA_VERSION,
            "dataset": self.dataset,
            "model": self.model,
            "source": self.source,
            "steps": self.steps,
            "n_layers": self.n_layers,
            "d_model": self.d_model,
            "hooks": [
                {
                    "name": h.name,
                    "module": h.module,
                    "channels": h.width_mult * self.d_model,
                    "residual": h.residual,
                }
                for h in C.HOOKS
            ],
            "stats": list(C.STATS),
            "channel_stats": {
                "files": {h: C.channel_stats_file(h) for h in C.HOOK_NAMES},
                "layout": "[step][layer][stat][channel]",
            },
            "tracked_channels": self.tracked_channels,
            "token_view": {
                "hooks": list(C.TOKEN_VIEW_HOOKS),
                "n_tokens": self.n_tokens,
                "acts_pattern": "token_acts/step_{step}.bin",
                "acts_layout": "[layer][token_view_hook][tracked_channel][token]",
                "triggers_pattern": "triggers/step_{step}.json",
            },
            "categories": list(C.CATEGORIES),
            "probe": self.probe,
            "summaries": summaries,
        }
        _write_json(self.out_dir / "manifest.json", manifest)


def summarize_channels(max_abs: np.ndarray, rms: np.ndarray) -> dict[str, float]:
    """Scalar summaries derived from per-channel vectors (see data contract)."""
    rms = rms.astype(np.float64)
    max_abs = max_abs.astype(np.float64)
    m2 = np.mean(rms**2)
    median = float(np.median(max_abs))
    return {
        "kurtosis": float(np.mean(rms**4) / m2**2) if m2 > 0 else float("nan"),
        "max_abs": float(max_abs.max()),
        "max_over_median": float(max_abs.max() / median) if median > 0 else float("nan"),
        "n_above_6": int((max_abs > C.OUTLIER_THRESHOLD).sum()),
    }
