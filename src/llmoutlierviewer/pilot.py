"""[Track 2, week 1] Go / no-go pilot.

Run a stats pass on PILOT_STEPS for the chosen model and print, per hook: max |x|,
n_above_6 and kurtosis (worst layer). Go if
  * qkv_in channels exceed 6 at the final checkpoint,
  * kurtosis clearly rises between the first and the last step,
  * mlp_down_in looks much tamer than qkv_in.
Also: save per-step stats to data/pilot/<model>.npz and write the tracked channel list
to data/pilot/<model>_tracked.json for run.py, and save a few quick plots (if matplotlib
is available: `uv run --with matplotlib oee pilot ...`).

Until Track 1's StatsCollector lands, PilotStatsCollector below is a small stand-in that
keeps only what the pilot needs (per-channel max |x| and sum of squares).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import config
from .contract import HOOK_NAMES, HOOKS, LOCAL_DATA_DIR, N_TRACKED, OUTLIER_THRESHOLD, SEQ_LEN
from .hooks import Collector

PILOT_DIR = LOCAL_DATA_DIR / "pilot"
N_PILOT_SEQS = 16
RANDOM_VOCAB = 50000  # below Pythia's 50254-token vocabulary
GO_TAMER_RATIO = 0.5  # mlp_down_in max|x| must be below this fraction of qkv_in's
GO_KURTOSIS_RISE = 1.5  # last-step peak kurtosis must exceed first-step's by this factor


class PilotStatsCollector(Collector):
    """Per-channel running max |x| and sum x^2 for every (layer, hook)."""

    def __init__(self, n_layers: int, d_model: int) -> None:
        self.n_layers = n_layers
        widths = {h.name: h.width_mult * d_model for h in HOOKS}
        self.max_abs = {h: np.zeros((n_layers, c), np.float32) for h, c in widths.items()}
        self.sum_sq = {h: np.zeros((n_layers, c), np.float64) for h, c in widths.items()}
        self.count = {h: np.zeros(n_layers, np.int64) for h in widths}

    def observe(self, layer, hook, module, x) -> None:
        flat = x.reshape(-1, x.shape[-1])
        m = flat.abs().amax(dim=0).cpu().numpy()
        self.max_abs[hook.name][layer] = np.maximum(self.max_abs[hook.name][layer], m)
        self.sum_sq[hook.name][layer] += flat.double().pow(2).sum(dim=0).cpu().numpy()
        self.count[hook.name][layer] += flat.shape[0]

    def rms(self, hook: str) -> np.ndarray:
        return np.sqrt(self.sum_sq[hook] / self.count[hook][:, None])


def kurtosis(rms: np.ndarray) -> np.ndarray:
    """mean_c(rms^4) / mean_c(rms^2)^2 per layer (docs/data_contract.md); rms is [layers, C]."""
    r2 = rms.astype(np.float64) ** 2
    return (r2**2).mean(axis=-1) / np.maximum(r2.mean(axis=-1) ** 2, 1e-30)


def pilot_token_ids(model_key: str, n_seqs: int = N_PILOT_SEQS) -> tuple[np.ndarray, str]:
    """Token ids for the pilot: Track 1's probe set if built, else a quick Pile slice."""
    from .probe_io import PROBE_PATH, load_probe

    if PROBE_PATH.exists():
        return load_probe().eval[:n_seqs], "probe set"
    try:
        from datasets import load_dataset

        from .checkpoints import load_tokenizer

        tok = load_tokenizer(model_key)
        rows = load_dataset("NeelNanda/pile-10k", split="train")
        rng = np.random.default_rng(0)
        out = []
        for i in rng.permutation(len(rows)):
            ids = tok(rows[int(i)]["text"])["input_ids"]
            if len(ids) > SEQ_LEN:
                start = int(rng.integers(0, len(ids) - SEQ_LEN))
                out.append(ids[start : start + SEQ_LEN])
            if len(out) == n_seqs:
                return np.array(out, dtype=np.int64), "pile-10k quick slice"
    except Exception as e:  # offline, dataset moved, ...
        print(f"  (could not load pile-10k: {e!r}); falling back to random token ids")
    rng = np.random.default_rng(0)
    return rng.integers(0, RANDOM_VOCAB, size=(n_seqs, SEQ_LEN)), "random token ids"


def choose_tracked(max_abs_by_step: list[dict[str, np.ndarray]], n: int = N_TRACKED) -> list[int]:
    """Top-n residual-stream channels by peak max|x| over (pilot step, layer, residual hook)."""
    peak = None
    for per_hook in max_abs_by_step:
        for h in HOOKS:
            if not h.residual:
                continue
            p = per_hook[h.name].max(axis=0)  # over layers -> [channels]
            peak = p if peak is None else np.maximum(peak, p)
    return [int(c) for c in np.argsort(-peak)[:n]]


def run_pilot(model_key: str, steps: tuple[int, ...], batch_size: int = 8) -> None:
    from .checkpoints import checkpoint
    from .hooks import run_pass

    spec = config.MODELS[model_key]
    ids, source = pilot_token_ids(model_key)
    print(f"pilot: {model_key}, steps {list(steps)}, {len(ids)} sequences ({source})")

    results = []  # per step: dict hook -> {max_abs [L,C], kurt [L], n_above_6 [L]}
    for step in steps:
        with checkpoint(model_key, step, keep=True) as model:
            col = PilotStatsCollector(spec.n_layers, spec.d_model)
            run_pass(model, ids, [col], batch_size=batch_size, progress=f"step {step}")
        results.append(
            {
                h: {
                    "max_abs": col.max_abs[h],
                    "kurtosis": kurtosis(col.rms(h)),
                    "n_above_6": (col.max_abs[h] > OUTLIER_THRESHOLD).sum(axis=1),
                }
                for h in HOOK_NAMES
            }
        )

    print_report(model_key, steps, results)
    verdict(steps, results)
    save_outputs(model_key, steps, results)


def print_report(model_key, steps, results) -> None:
    print(
        f"\n{model_key}: worst layer per hook "
        f"(max |x| / #channels > {OUTLIER_THRESHOLD:g} / kurtosis)"
    )
    print(f"{'step':>7}  {'hook':<12} {'max|x|':>9} {'n>6 (L)':>9} {'kurtosis':>9}  layer")
    for step, res in zip(steps, results, strict=True):
        for h in HOOK_NAMES:
            r = res[h]
            layer = int(r["max_abs"].max(axis=1).argmax())
            print(
                f"{step:>7}  {h:<12} {r['max_abs'].max():>9.1f} "
                f"{int(r['n_above_6'].sum()):>9d} {r['kurtosis'].max():>9.1f}  {layer}"
            )


def verdict(steps, results) -> None:
    first, last = results[0], results[-1]
    c1 = last["qkv_in"]["max_abs"].max() > OUTLIER_THRESHOLD
    k0, k1 = first["qkv_in"]["kurtosis"].max(), last["qkv_in"]["kurtosis"].max()
    c2 = k1 > GO_KURTOSIS_RISE * k0
    ratio = last["mlp_down_in"]["max_abs"].max() / last["qkv_in"]["max_abs"].max()
    c3 = ratio < GO_TAMER_RATIO
    mark = lambda ok: "PASS" if ok else "FAIL"  # noqa: E731
    print("\nGo / no-go checks")
    print(f"  [{mark(c1)}] qkv_in max|x| > 6 at step {steps[-1]}")
    print(
        f"  [{mark(c2)}] qkv_in peak kurtosis rises {steps[0]} -> {steps[-1]}: {k0:.1f} -> {k1:.1f}"
    )
    print(f"  [{mark(c3)}] mlp_down_in / qkv_in max|x| = {ratio:.2f} (< {GO_TAMER_RATIO})")
    print("  => " + ("GO" if c1 and c2 and c3 else "REVIEW (not all checks pass)"))


def save_outputs(model_key, steps, results) -> None:
    PILOT_DIR.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for step, res in zip(steps, results, strict=True):
        for h in HOOK_NAMES:
            arrays[f"step{step}/{h}/max_abs"] = res[h]["max_abs"]
            arrays[f"step{step}/{h}/kurtosis"] = res[h]["kurtosis"]
    np.savez_compressed(PILOT_DIR / f"{model_key}.npz", **arrays)

    tracked = choose_tracked([{h: r[h]["max_abs"] for h in HOOK_NAMES} for r in results])
    path = PILOT_DIR / f"{model_key}_tracked.json"
    path.write_text(json.dumps({"model": model_key, "steps": list(steps), "tracked": tracked}))
    print(f"\nsaved {PILOT_DIR / (model_key + '.npz')}\nsaved {path}  tracked={tracked}")
    plot(model_key, steps, results, PILOT_DIR)


def plot(model_key: str, steps, results, out_dir: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plots (`uv run --with matplotlib oee pilot ...`)")
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for h in HOOK_NAMES:
        axes[0].plot(
            [str(s) for s in steps], [r[h]["max_abs"].max() for r in results], "o-", label=h
        )
        axes[1].plot(
            [str(s) for s in steps], [r[h]["kurtosis"].max() for r in results], "o-", label=h
        )
    axes[0].set(title="max |x| (worst layer)", xlabel="step", yscale="log")
    axes[1].set(title="kurtosis (worst layer)", xlabel="step", yscale="log")
    axes[0].axhline(OUTLIER_THRESHOLD, color="gray", ls="--", lw=0.8)
    axes[0].legend()
    fig.suptitle(f"{model_key} pilot")
    fig.tight_layout()
    fig.savefig(out_dir / f"{model_key}_summary.png", dpi=130)

    fig, ax = plt.subplots(figsize=(8, 4))
    last = results[-1]["qkv_in"]["max_abs"].max(axis=1)
    ax.bar(range(len(last)), last)
    ax.set(title=f"{model_key} qkv_in max |x| per layer, step {steps[-1]}", xlabel="layer")
    fig.tight_layout()
    fig.savefig(out_dir / f"{model_key}_layers.png", dpi=130)
    print(f"saved plots to {out_dir}")
