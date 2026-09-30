"""Check a dataset directory against the data contract. Run: uv run oee validate <dir>."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import contract as C


def validate(data_dir: Path) -> list[str]:
    """Return a list of problems (empty list = valid)."""
    d = Path(data_dir)
    errors: list[str] = []

    def err(msg: str) -> None:
        errors.append(msg)

    mpath = d / "manifest.json"
    if not mpath.exists():
        return [f"missing {mpath}"]
    m = json.loads(mpath.read_text())

    if m.get("schema_version") != C.SCHEMA_VERSION:
        err(f"schema_version {m.get('schema_version')} != {C.SCHEMA_VERSION}")
    steps = m["steps"]
    if steps != sorted(steps) or len(set(steps)) != len(steps):
        err("steps must be strictly ascending")
    n_layers = m["n_layers"]
    if [h["name"] for h in m["hooks"]] != list(C.HOOK_NAMES):
        err(f"hooks must be {C.HOOK_NAMES} in order")
    if m["stats"] != list(C.STATS):
        err(f"stats must be {C.STATS}")
    if m["categories"] != list(C.CATEGORIES):
        err(f"categories must be {C.CATEGORIES}")

    for h in m["hooks"]:
        f = d / m["channel_stats"]["files"][h["name"]]
        want = len(steps) * n_layers * len(C.STATS) * h["channels"] * 4
        if not f.exists():
            err(f"missing {f.name}")
        elif f.stat().st_size != want:
            err(f"{f.name}: {f.stat().st_size} bytes, expected {want}")
        else:
            a = np.fromfile(f, dtype="<f4")
            if not np.all(np.isfinite(a)):
                err(f"{f.name}: contains NaN/inf")
            if a.min() < 0:
                err(f"{f.name}: statistics must be non-negative")

    tracked = m["tracked_channels"]
    tv = m["token_view"]
    if tv["hooks"] != list(C.TOKEN_VIEW_HOOKS):
        err(f"token_view.hooks must be {C.TOKEN_VIEW_HOOKS}")
    if not (0 < len(tracked) <= C.N_TRACKED):
        err(f"tracked_channels must have 1..{C.N_TRACKED} entries")
    if any(not 0 <= c < m["d_model"] for c in tracked):
        err("tracked_channels out of range")
    want_acts = n_layers * len(tv["hooks"]) * len(tracked) * tv["n_tokens"] * 4

    for s in steps:
        f = d / C.token_acts_file(s)
        if not f.exists():
            err(f"missing {f.relative_to(d)}")
        elif f.stat().st_size != want_acts:
            err(f"{f.relative_to(d)}: {f.stat().st_size} bytes, expected {want_acts}")
        t = d / C.triggers_file(s)
        if not t.exists():
            err(f"missing {t.relative_to(d)}")
            continue
        trig = json.loads(t.read_text())
        for hook in tv["hooks"]:
            layers = trig.get("hooks", {}).get(hook)
            if layers is None or len(layers) != n_layers:
                err(f"{t.relative_to(d)}: hook {hook} must have {n_layers} layers")

    if len(m["summaries"]) != len(steps):
        err("summaries must have one entry per step")
    for s, summ in zip(steps, m["summaries"], strict=False):
        if summ["step"] != s:
            err(f"summaries out of order at step {s}")
        if len(summ["layers"]) != n_layers:
            err(f"step {s}: summaries must have {n_layers} layers")
            continue
        for li, layer in enumerate(summ["layers"]):
            for hook in C.HOOK_NAMES:
                missing = set(C.SUMMARY_FIELDS) - set(layer.get(hook, {}))
                if missing:
                    err(f"step {s} layer {li} {hook}: missing {sorted(missing)}")

    p = d / "probe_text.json"
    if not p.exists():
        err("missing probe_text.json")
    else:
        probe = json.loads(p.read_text())
        n_tok = sum(len(sq["tokens"]) for sq in probe["sequences"])
        if n_tok != tv["n_tokens"]:
            err(f"probe_text has {n_tok} tokens, token_view.n_tokens = {tv['n_tokens']}")
        for sq in probe["sequences"]:
            if not len(sq["ids"]) == len(sq["tokens"]) == len(sq["categories"]):
                err(f"probe_text seq {sq['seq']}: ids/tokens/categories lengths differ")

    return errors
