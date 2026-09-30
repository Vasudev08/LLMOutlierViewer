"""Synthetic dataset that follows the data contract, so the frontend can be built
before real extraction finishes. Numpy only; deterministic for a given seed.

The mock imitates the expected phenomenon: a few residual-stream channels grow
large between ~2k and ~8k steps, mostly in middle layers, each preferring one
token category; attn_out_in is noisy; mlp_down_in stays tame.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import config
from . import contract as C
from .export import DatasetWriter, summarize_channels

_WORDS = (
    [" the", " of", " and", " to", " a", " in", " is", " that", " for", " it"]
    + [" model", " data", " quantum", " river", " history", " protein", " engine"]
    + [" Paris", " algorithm", " music", " theorem", " village", " market"]
    + [",", ".", ";", ":", "(", ")", '"', "-", "\n", "\n\n"]
)


def _emergence(step: int, center: float, sharpness: float = 3.0) -> float:
    """0 before `center`, rising to 1 after, on a log-step axis."""
    return float(1.0 / (1.0 + np.exp(-sharpness * (np.log1p(step) - np.log(center)))))


def generate(
    out_dir: Path,
    *,
    n_layers: int = 24,
    d_model: int = 1024,
    n_display: int = C.N_DISPLAY,
    n_tracked: int = C.N_TRACKED,
    steps: tuple[int, ...] = config.STEPS,
    seed: int = 0,
) -> Path:
    rng = np.random.default_rng(seed)
    steps = list(steps)
    n_steps = len(steps)
    layers = np.arange(n_layers)

    # --- outlier channels: index, emergence step, layer span, preferred category, amplitude
    n_out = min(6, n_tracked)
    out_idx = rng.choice(d_model, size=n_out, replace=False)
    out_center = rng.uniform(1500, 8000, size=n_out)
    out_first = rng.integers(1, max(2, n_layers // 3), size=n_out)
    out_amp = rng.uniform(20, 70, size=n_out)
    out_pref = [C.CATEGORIES[i % 4] for i in range(n_out)]  # pos0/newline/punct/frequent
    out_pos0_share = rng.uniform(0.2, 1.0, size=n_out)  # how much of the peak sits at pos 0

    def layer_profile(k: int) -> np.ndarray:
        prof = np.clip((layers - out_first[k] + 1) / 3.0, 0, 1)  # switch on after first layer
        prof *= 1.0 - 0.6 * (layers / max(1, n_layers - 1)) ** 4  # fade in final layers
        return prof

    profiles = np.stack([layer_profile(k) for k in range(n_out)])  # [n_out, n_layers]
    growth = np.array([[_emergence(s, c) for s in steps] for c in out_center])  # [n_out, n_steps]

    # --- channel statistics
    stats_arrays: dict[str, np.ndarray] = {}
    summaries = [{"step": s, "layers": [{} for _ in layers]} for s in steps]
    for hook in C.HOOKS:
        ch = hook.width_mult * d_model
        arr = np.empty((n_steps, n_layers, len(C.STATS), ch), dtype=np.float32)
        gamma = rng.lognormal(0, 0.25, size=(n_layers, ch))  # LN gain / per-channel scale
        for si, s in enumerate(steps):
            maturity = _emergence(s, 300, 2.0)  # general training progress
            rms = gamma * (0.6 + 0.4 * maturity)
            max_abs = rms * rng.uniform(3.5, 5.0, size=(n_layers, ch))
            if hook.residual:
                for k in range(n_out):
                    boost = growth[k, si] * profiles[k] * out_amp[k]
                    max_abs[:, out_idx[k]] += boost
                    rms[:, out_idx[k]] *= 1 + 0.08 * boost
            elif hook.name == "attn_out_in":
                spikes = rng.random((n_layers, ch)) < 0.004 * maturity
                max_abs += spikes * rng.uniform(4, 15, size=(n_layers, ch))
            nopos0 = max_abs.copy()
            if hook.residual:
                for k in range(n_out):
                    boost = growth[k, si] * profiles[k] * out_amp[k]
                    nopos0[:, out_idx[k]] -= out_pos0_share[k] * boost * 0.9
            arr[si, :, 0] = max_abs
            arr[si, :, 1] = rms
            arr[si, :, 2] = np.maximum(nopos0, rms)

            for li in layers:
                summ = summarize_channels(max_abs[li], rms[li])
                a8 = 0.0035 * max_abs[li].max() / rms[li].mean()
                w8 = 0.006 + 0.002 * rng.random()
                summ.update(
                    act_scale=float(max_abs[li].max() * rng.uniform(0.9, 1.05) / 127),
                    rel_err_a8=float(a8),
                    rel_err_w8=float(w8),
                    rel_err_w8a8=float(np.hypot(a8, w8)),
                )
                summaries[si]["layers"][li][hook.name] = summ
        stats_arrays[hook.name] = arr

    for si, s in enumerate(steps):
        ppl_fp = 15 + 5e4 * np.exp(-np.log1p(s) * 1.2)
        worst = max(summaries[si]["layers"][li]["qkv_in"]["rel_err_w8a8"] for li in layers)
        ratio = 1 + 2.5 * worst**1.5
        summaries[si].update(
            ppl_fp=float(ppl_fp), ppl_w8a8=float(ppl_fp * ratio), ppl_ratio=float(ratio)
        )

    # --- tracked channels: outliers first, then random fillers
    fillers = rng.choice(np.setdiff1d(np.arange(d_model), out_idx), n_tracked - n_out, False)
    tracked = [int(c) for c in np.concatenate([out_idx, fillers])]

    # --- display text
    vocab = {w: i + 100 for i, w in enumerate(_WORDS)}
    frequent_ids = {vocab[w] for w in _WORDS[:10]}
    word_p = np.array([6.0] * 10 + [1.0] * 13 + [2.5] * 8 + [1.5, 0.5])
    word_p /= word_p.sum()
    sequences, cats = [], []
    for q in range(n_display):
        words = list(rng.choice(_WORDS, size=C.DISPLAY_LEN, p=word_p))
        ids = [vocab[w] for w in words]
        c = [
            C.token_category(w, p, i, frequent_ids)
            for p, (w, i) in enumerate(zip(words, ids, strict=True))
        ]
        sequences.append({"seq": q, "ids": ids, "tokens": words, "categories": c})
        cats.extend(c)
    cats = np.array(cats)
    n_tokens = len(cats)

    writer = DatasetWriter(
        out_dir,
        dataset=Path(out_dir).name,
        model=f"mock-synthetic (d_model {d_model})",
        source="mock",
        steps=steps,
        n_layers=n_layers,
        d_model=d_model,
        tracked_channels=tracked,
        n_tokens=n_tokens,
        probe={"n_calib": 0, "n_eval": n_display, "seq_len": C.DISPLAY_LEN, "source": "mock"},
    )
    for hook, arr in stats_arrays.items():
        writer.write_channel_stats(hook, arr)

    # --- token activations and triggers
    flat_ids = np.array([i for sq in sequences for i in sq["ids"]])
    flat_text = [t for sq in sequences for t in sq["tokens"]]
    base_noise = rng.normal(0, 1, size=(len(C.TOKEN_VIEW_HOOKS), n_tracked, n_tokens))
    for si, s in enumerate(steps):
        acts = np.empty(C.token_acts_shape(n_layers, n_tracked, n_tokens), dtype=np.float32)
        noise = base_noise + rng.normal(0, 0.3, size=base_noise.shape)
        for li in layers:
            for hi in range(len(C.TOKEN_VIEW_HOOKS)):
                acts[li, hi] = noise[hi] * (0.6 + 0.4 * _emergence(s, 300, 2.0))
                for k in range(n_out):
                    boost = growth[k, si] * profiles[k, li] * out_amp[k]
                    sign = 1 if k % 2 == 0 else -1
                    acts[li, hi, k] += (
                        sign
                        * boost
                        * (
                            np.where(cats == out_pref[k], 0.8, 0.0)
                            + np.where(cats == "pos0", out_pos0_share[k], 0.0)
                        )
                    )
        writer.write_token_acts(s, acts)

        hooks_out = {}
        for hi, hook in enumerate(C.TOKEN_VIEW_HOOKS):
            per_layer = []
            for li in layers:
                entry = {}
                for j, c in enumerate(tracked):
                    a = acts[li, hi, j]
                    top = np.argsort(-np.abs(a))[: C.TOP_K_TRIGGERS]
                    entry[str(c)] = {
                        "top": [
                            {
                                "id": int(flat_ids[t]),
                                "text": flat_text[t],
                                "seq": int(t // C.DISPLAY_LEN),
                                "pos": int(t % C.DISPLAY_LEN),
                                "value": float(a[t]),
                            }
                            for t in top
                        ],
                        "category_mean_abs": {
                            cat: float(np.abs(a[cats == cat]).mean())
                            if (cats == cat).any()
                            else 0.0
                            for cat in C.CATEGORIES
                        },
                    }
                per_layer.append(entry)
            hooks_out[hook] = per_layer
        writer.write_triggers(s, hooks_out)

    writer.write_probe_text(sequences)
    writer.write_manifest(summaries)
    return Path(out_dir)
