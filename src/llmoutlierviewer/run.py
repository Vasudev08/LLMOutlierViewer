"""[Track 2] Full extraction over all checkpoints -> visualization/data/<model>/.

Per checkpoint (checkpoints.checkpoint() downloads, loads FP32, deletes afterwards):
  1. calibration pass (calib split):  quant.CalibrationCollector
  2. main pass (eval split): summary scalars (PilotStatsCollector) + quant.QuantErrorCollector
     + perplexity.PerplexityCollector (FP ppl) [+ Track 1's StatsCollector / TokenCollector]
  3. W8A8 perplexity pass inside quant.fake_quantize_model()
Each step's results are cached in data/runs/<model>/step_<n>.npz (resumable: existing steps
are skipped). After all steps, `assemble` writes the dataset with export.DatasetWriter and
`validate` checks it.

--only quant   scalars + quantization + perplexity; Track 1's files (per-channel stats, token
               view) are written as zero-filled placeholders and the manifest source is
               "extract-partial", so the app can load a real dataset before Track 1 lands.
--only stats   scalars + Track 1's collectors; quantization fields are null.
(default)      everything.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import config
from . import contract as C
from .contract import HOOK_NAMES, LOCAL_DATA_DIR, VIS_DATA_DIR
from .export import DatasetWriter, summarize_channels
from .pilot import PILOT_DIR, PilotStatsCollector, pilot_token_ids

RUNS_DIR = LOCAL_DATA_DIR / "runs"
SCALAR_FIELDS = ("kurtosis", "max_abs", "max_over_median", "n_above_6")
QUANT_FIELDS = ("act_scale", "rel_err_w8a8", "rel_err_a8", "rel_err_w8")


@dataclass
class ProbeSplits:
    calib: np.ndarray
    eval: np.ndarray
    source: str


def load_splits(model_key: str) -> ProbeSplits:
    """Track 1's probe set if built, else a quick Pile slice (labelled in the manifest)."""
    from .probe_io import PROBE_PATH, load_probe

    if PROBE_PATH.exists():
        p = load_probe()
        return ProbeSplits(p.calib, p.eval, "NeelNanda/pile-10k")
    ids, source = pilot_token_ids(model_key, C.N_CALIB + C.N_EVAL)
    return ProbeSplits(ids[: C.N_CALIB], ids[C.N_CALIB :], source)


def load_tracked(model_key: str) -> list[int]:
    path = PILOT_DIR / f"{model_key}_tracked.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `oee pilot --model {model_key}` first.")
    return list(json.loads(path.read_text())["tracked"])[: C.N_TRACKED]


def step_path(model_key: str, step: int, runs_dir: Path = RUNS_DIR) -> Path:
    return runs_dir / model_key / f"step_{step}.npz"


def save_step(path: Path, result: dict[str, Any]) -> None:
    """Atomic write, so a run killed mid-save never leaves a truncated cache file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **result)
    os.replace(tmp, path)


def load_step(path: Path) -> dict[str, Any]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def _wants(only: str | None) -> tuple[bool, bool]:
    """(quantization, Track 1 collectors) requested by --only."""
    return only != "stats", only != "quant"


def is_complete(result: dict[str, Any], only: str | None) -> bool:
    quant, track1 = _wants(only)
    return (not quant or "quant" in result) and (not track1 or "stats/qkv_in" in result)


def _hook_array(per_key: dict[tuple[int, str], dict[str, float]] | None, n_layers: int, field: str):
    out = np.full((n_layers, len(HOOK_NAMES)), np.nan)
    for (layer, hook), vals in (per_key or {}).items():
        out[layer, HOOK_NAMES.index(hook)] = vals[field]
    return out


def compute_step(
    model, spec, splits: ProbeSplits, batch_size: int, only: str | None, track1=None
) -> dict[str, Any]:
    """All measurements for one loaded checkpoint. `track1` = (StatsCollector, TokenCollector)."""
    from .hooks import run_pass
    from .perplexity import PerplexityCollector
    from .quant import CalibrationCollector, QuantErrorCollector, fake_quantize_model

    want_quant, want_track1 = _wants(only)
    result: dict[str, Any] = {}
    scales = None
    if want_quant:
        cal = CalibrationCollector()
        run_pass(model, splits.calib, [cal], batch_size, progress="calibration")
        scales = cal.result()

    scalars = PilotStatsCollector(spec.n_layers, spec.d_model)
    collectors: list = [scalars]
    if want_quant:
        qerr, ppl = QuantErrorCollector(scales), PerplexityCollector()
        collectors += [qerr, ppl]
    if want_track1:
        stats_col, token_col = track1
        collectors += [stats_col, token_col]
    run_pass(model, splits.eval, collectors, batch_size, progress="main pass")

    summ = np.full((spec.n_layers, len(HOOK_NAMES), len(SCALAR_FIELDS)), np.nan)
    for hi, hook in enumerate(HOOK_NAMES):
        for layer in range(spec.n_layers):
            s = summarize_channels(scalars.max_abs[hook][layer], scalars.rms(hook)[layer])
            summ[layer, hi] = [s[f] for f in SCALAR_FIELDS]
    result["scalars"] = summ

    if want_quant:
        errs = qerr.result()
        quant = np.stack([_hook_array(errs, spec.n_layers, f) for f in QUANT_FIELDS[1:]], axis=-1)
        act = np.full((spec.n_layers, len(HOOK_NAMES)), np.nan)
        for (layer, hook), sc in scales.items():
            act[layer, HOOK_NAMES.index(hook)] = sc
        result["quant"] = np.concatenate([act[..., None], quant], axis=-1)  # QUANT_FIELDS order
        result["ppl_fp"] = np.float64(ppl.result())
        with fake_quantize_model(model, scales):
            pq = PerplexityCollector()
            run_pass(model, splits.eval, [pq], batch_size, progress="W8A8 perplexity")
        result["ppl_w8a8"] = np.float64(pq.result())

    if want_track1:
        for hook, arr in stats_col.result().items():
            result[f"stats/{hook}"] = arr
        acts, triggers = token_col.result()
        result["token_acts"] = acts
        result["triggers"] = np.array(json.dumps(triggers))
    return result


def assemble(
    out_dir: Path,
    *,
    model_key: str,
    model_id: str,
    steps: list[int],
    n_layers: int,
    d_model: int,
    tracked: list[int],
    results: list[dict[str, Any]],
    probe_info: dict[str, Any],
    probe_text: list[dict[str, Any]] | None = None,
) -> Path:
    """Write the dataset directory. Anything Track 1 did not produce is a zero placeholder."""
    have_track1 = all("stats/qkv_in" in r for r in results)
    n_tokens = results[0]["token_acts"].shape[-1] if have_track1 else 0
    writer = DatasetWriter(
        out_dir,
        dataset=Path(out_dir).name,
        model=model_id,
        source="extract" if have_track1 else "extract-partial",
        steps=steps,
        n_layers=n_layers,
        d_model=d_model,
        tracked_channels=tracked,
        n_tokens=n_tokens,
        probe=probe_info,
    )
    for hook in HOOK_NAMES:
        if have_track1:
            arr = np.stack([r[f"stats/{hook}"] for r in results])
        else:
            arr = np.zeros(C.channel_stats_shape(len(steps), n_layers, writer.channels(hook)))
        writer.write_channel_stats(hook, arr)

    summaries = []
    for step, r in zip(steps, results, strict=True):
        ppl_fp, ppl_q = float(r.get("ppl_fp", np.nan)), float(r.get("ppl_w8a8", np.nan))
        layers = []
        for layer in range(n_layers):
            entry = {}
            for hi, hook in enumerate(HOOK_NAMES):
                vals = dict(zip(SCALAR_FIELDS, r["scalars"][layer, hi], strict=True))
                q = r.get("quant")
                vals.update(
                    {
                        f: (q[layer, hi, i] if q is not None else np.nan)
                        for i, f in enumerate(QUANT_FIELDS)
                    }
                )
                entry[hook] = vals
            layers.append(entry)
        summaries.append(
            {
                "step": step,
                "ppl_fp": ppl_fp,
                "ppl_w8a8": ppl_q,
                "ppl_ratio": ppl_q / ppl_fp,
                "layers": layers,
            }
        )
        if have_track1:
            writer.write_token_acts(step, r["token_acts"])
            writer.write_triggers(step, json.loads(str(r["triggers"])))
        else:
            writer.write_token_acts(step, np.zeros(C.token_acts_shape(n_layers, len(tracked), 0)))
            writer.write_triggers(
                step, {h: [{} for _ in range(n_layers)] for h in C.TOKEN_VIEW_HOOKS}
            )
    writer.write_probe_text(probe_text or [])
    writer.write_manifest(summaries)
    return Path(out_dir)


def run_all(
    model_key: str,
    steps: tuple[int, ...],
    batch_size: int = 8,
    keep_checkpoints: bool = False,
    only: str | None = None,
    out_dir: Path | None = None,
) -> None:
    from .checkpoints import checkpoint, load_tokenizer
    from .validate import validate

    spec = config.MODELS[model_key]
    steps = tuple(sorted(steps))
    splits = load_splits(model_key)
    tracked = load_tracked(model_key)
    print(f"run: {model_key}, {len(steps)} steps, only={only or 'all'}, probe={splits.source}")

    track1 = None
    if _wants(only)[1]:
        from .stats import StatsCollector
        from .tokens import TokenCollector, frequent_token_ids

        tokenizer = load_tokenizer(model_key)
        frequent = frequent_token_ids(splits.eval, C.N_FREQUENT)

        def track1_factory():
            return (
                StatsCollector(spec.n_layers, spec.d_model),
                TokenCollector(spec.n_layers, tracked, tokenizer, frequent),
            )

    results = []
    for step in steps:
        path = step_path(model_key, step)
        if path.exists() and is_complete(r := load_step(path), only):
            print(f"step {step}: cached")
            results.append(r)
            continue
        print(f"step {step}: computing")
        if _wants(only)[1]:
            track1 = track1_factory()
        try:
            with checkpoint(model_key, step, keep=keep_checkpoints) as model:
                r = compute_step(model, spec, splits, batch_size, only, track1)
        except NotImplementedError as e:
            raise SystemExit(
                f"Track 1's collectors are not implemented yet ({e}). Use `--only quant`."
            ) from e
        save_step(path, r)
        results.append(r)

    probe_text = None
    if _wants(only)[1]:
        from .tokens import build_probe_text

        probe_text = build_probe_text(splits.eval, load_tokenizer(model_key), frequent)
    out = assemble(
        out_dir or VIS_DATA_DIR / model_key,
        model_key=model_key,
        model_id=spec.repo_id,
        steps=list(steps),
        n_layers=spec.n_layers,
        d_model=spec.d_model,
        tracked=tracked,
        results=results,
        probe_info={
            "n_calib": len(splits.calib),
            "n_eval": len(splits.eval),
            "seq_len": C.SEQ_LEN,
            "source": splits.source,
        },
        probe_text=probe_text,
    )
    problems = validate(out)
    print(f"wrote {out}" + (" (valid)" if not problems else f" with {len(problems)} problems"))
    for msg in problems:
        print("  -", msg)
