"""Constants and index helpers for the data contract: the files the pipeline writes
to visualization/data/<dataset>/ and the browser reads (export.py writes them,
validate.py checks them).

Keep this file, export.py, validate.py, and visualization/js/loader.js in sync.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

SCHEMA_VERSION = 1

REPO_ROOT = Path(__file__).resolve().parents[2]
VIS_DATA_DIR = REPO_ROOT / "visualization" / "data"
LOCAL_DATA_DIR = REPO_ROOT / "data"  # git-ignored scratch: probe set, pilot output, caches


@dataclass(frozen=True)
class HookPoint:
    name: str
    module: str  # relative to gpt_neox.layers[i]
    width_mult: int  # channels = width_mult * d_model
    residual: bool  # channel index shared across layers (LN output of residual stream)


HOOKS: tuple[HookPoint, ...] = (
    HookPoint("qkv_in", "attention.query_key_value", 1, True),
    HookPoint("attn_out_in", "attention.dense", 1, False),
    HookPoint("mlp_up_in", "mlp.dense_h_to_4h", 1, True),
    HookPoint("mlp_down_in", "mlp.dense_4h_to_h", 4, False),
)
HOOK_NAMES = tuple(h.name for h in HOOKS)
TOKEN_VIEW_HOOKS = tuple(h.name for h in HOOKS if h.residual)

STATS = ("max_abs", "rms", "max_abs_nopos0")
CATEGORIES = ("pos0", "newline", "punct", "frequent", "other")

SUMMARY_FIELDS = (
    "kurtosis",
    "max_abs",
    "max_over_median",
    "n_above_6",
    "act_scale",
    "rel_err_w8a8",
    "rel_err_a8",
    "rel_err_w8",
)

# Probe / display-set sizes
SEQ_LEN = 512
N_CALIB = 64
N_EVAL = 192
N_DISPLAY = 8
DISPLAY_LEN = 128
N_TRACKED = 16
TOP_K_TRIGGERS = 20
N_FREQUENT = 100
OUTLIER_THRESHOLD = 6.0


def channel_stats_file(hook: str) -> str:
    return f"channel_stats_{hook}.bin"


def token_acts_file(step: int) -> str:
    return f"token_acts/step_{step}.bin"


def triggers_file(step: int) -> str:
    return f"triggers/step_{step}.json"


def channel_stats_shape(n_steps: int, n_layers: int, channels: int) -> tuple[int, ...]:
    """Shape of channel_stats_<hook>.bin: [step][layer][stat][channel]."""
    return (n_steps, n_layers, len(STATS), channels)


def token_acts_shape(n_layers: int, n_tracked: int, n_tokens: int) -> tuple[int, ...]:
    """Shape of token_acts/step_<step>.bin: [layer][token_view_hook][tracked][token]."""
    return (n_layers, len(TOKEN_VIEW_HOOKS), n_tracked, n_tokens)


def token_category(text: str, pos: int, token_id: int, frequent_ids: set[int]) -> str:
    """Token category used by View D (first matching rule wins)."""
    if pos == 0:
        return "pos0"
    if "\n" in text:
        return "newline"
    stripped = text.strip()
    if stripped and not any(ch.isalnum() for ch in stripped):
        return "punct"
    if token_id in frequent_ids:
        return "frequent"
    return "other"
