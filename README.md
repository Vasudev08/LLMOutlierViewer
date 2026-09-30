<!-- personal-branch-readme: this file stays on this branch. scripts/merge_to_main.sh keeps it off main. -->
# Track 2: Emergence & Quantization

Branch `dev/emergence-quant`. You own **when outliers appear and what they cost
under INT8**, from the pilot and the full extraction run through Views A and E
and the app shell.

## 1. Set up your workspace

```bash
git clone git@github.com:Vasudev08/LLMOutlierViewer.git
cd LLMOutlierViewer
git switch dev/emergence-quant             # this branch

uv sync --all-extras          # Python env incl. torch/transformers (~3 GB download once)
uv run pytest -q              # should pass
uv run oee mock               # synthetic dataset -> visualization/data/mock/ (~160 MB, 3 s)
uv run oee serve              # http://localhost:8000
```

Check the GPU: `uv run python -c "import torch; print(torch.cuda.is_available())"`.
No local GPU? Use Colab: `!git clone -b dev/emergence-quant <repo> && cd LLMOutlierViewer && pip install -e .[extract]`,
then `!oee ...` instead of `uv run oee ...`.

For the frontend, keep `uv run oee serve` running and reload the browser.
`window.__app.state.set({...})` in the browser console drives any view by hand.
Use `--model pythia-14m` for every backend command while debugging (seconds per run).

**Daily:** `./scripts/sync_main.sh` to pull main in (keeps this README), commit, push.
**Weekly (at least):** `./scripts/merge_to_main.sh` to open a PR into main.
See `CONTRIBUTING.md` for why and for file ownership.

**Read first:** `docs/outlier_emergence_explorer.md` (the plan) and
`docs/data_contract.md` (every formula and file format you produce or consume).

## 2. What you own

| Area | Files | Delivers |
|---|---|---|
| Pilot | `src/llmoutlierviewer/pilot.py` | go/no-go numbers + `data/pilot/<model>_tracked.json` |
| Fake quantization | `src/llmoutlierviewer/quant.py` | `quantize`, `CalibrationCollector`, `QuantErrorCollector`, `fake_quantize_model` |
| Perplexity | `src/llmoutlierviewer/perplexity.py` | `PerplexityCollector` (FP and W8A8) |
| Full run | `src/llmoutlierviewer/run.py` | resumable 26-checkpoint extraction → `visualization/data/pythia-410m/` |
| View A | `visualization/js/views/emergence.js` | kurtosis heatmap + ppl-ratio line |
| View E | `visualization/js/views/quant_impact.js` | severity vs. error scatter |
| App shell | `visualization/index.html`, `js/main.js` | layout, step slider, hook selector, toggles |
| Tests | `tests/test_quant.py`, `tests/test_perplexity.py` | quantizer + errors vs. hand-computed results |

Each stub file already has the exact spec in its docstring.

## 3. What you exchange with Track 1

| You get | When | Used for |
|---|---|---|
| `StatsCollector` | **mid week 1** | the pilot |
| `probe.npz` | end of week 1 | until then use random token ids or a quick pile-10k slice |
| `TokenCollector`, `build_probe_text()` | end of week 2 | wiring into `run.py` |

| You give | When |
|---|---|
| Pilot result, locked model size, tracked-channel list | end of week 1 |
| Partial real dataset (`run.py --only stats`) | week 2 |
| Full real dataset | week 3 |
| Step slider / hook selector / layout | week 1 |

Until real data exists, build and test everything on `mock`.

## 4. Week-by-week

**Week 1**
- [ ] `pilot.py` on `pythia-14m` with a placeholder max|x| collector, then with Track 1's `StatsCollector` on `pythia-410m` at steps 1000 / 10000 / 143000. Print max|x|, n_above_6 and kurtosis per hook; save a couple of quick plots.
- [ ] Go / no-go meeting: lock the model; write the tracked-channel list.
- [ ] `quantize()` and `CalibrationCollector`, with tests (e.g. values inside ±scale·127 round-trip with error ≤ scale/2; clipping beyond).
- [ ] App shell: tidy layout, step slider label and play/animate button, hook selector.
- [ ] View A skeleton on mock: heatmap with the shared `stepScale`.

**Week 2**
- [ ] `QuantErrorCollector` (w8a8, a8, w8; cache q(W) per module; float64 sums).
      Test: on a random linear layer the three errors match a direct numpy computation.
- [ ] `PerplexityCollector` + `fake_quantize_model()` (restore weights on exit! verify
      FP perplexity is unchanged after the context manager).
- [ ] `run.py`: calibration pass → main pass (all collectors) → W8A8 ppl pass; per-step
      results cached in `data/runs/`, resumable; `--only stats|quant`; validate at the end.
- [ ] View A: kurtosis heatmap (log color, legend), ppl-ratio line chart underneath on
      the same x scale, click → `{step, layer}`, tooltips.

**Week 3**
- [ ] Full run on 410M (26 checkpoints; roughly an hour plus downloads, so run it overnight if needed).
- [ ] Sanity-check vs. literature: emergence timing (~step 3000 per the 2025 paper),
      residual hooks ≫ `mlp_down_in` (Nrusimha et al.), kurtosis rising (He et al.),
      `rel_err_a8` tracking `max_over_median` while `rel_err_w8` stays flat. Write it down.
- [ ] View E static: log x `max_over_median`, y `rel_err_w8a8`, color + shape per hook,
      legend, tooltip with a8/w8 split.

**Week 4**
- [ ] View A: `brushX` → `stepRange`, highlight `state.highlighted` rows, selected-cell outline.
- [ ] View E: `d3.transition` on step change (key points by `layer-hook`), `d3.brush` →
      `state.set({highlighted})`.

**Week 5–6**
- [ ] Linking polish across all views (with Track 1), empty states, dark mode, layout.
- [ ] Report: quantization methods & pipeline, Views A and E, interaction design, findings.
- [ ] Stretch (pick one): per-token / SmoothQuant schemes in View E; deduplicated Pythia.

## 5. Definition of done

- `uv run oee run` produces a dataset that passes `uv run oee validate`, and can resume
  after being killed mid-run.
- Views work on both `?data=mock` and real data, for every hook.
- Every mark has a tooltip; every color scale has a legend; colors come from `colors.js`.
- Tests for the quantizer and the error/perplexity math.

## 6. Pitfalls

- Symmetric INT8 uses levels −127..127 (not −128); scale = absmax / 127.
- Activation scales come from the **calibration** split only and are then fixed.
  Eval values beyond them get clipped, which is part of the real error.
- In `fake_quantize_model`, swap weights in place under `torch.no_grad()` and restore
  the originals in a `finally:` block, or later passes will silently use quantized weights.
- Step 0 cannot sit on a log axis. Always use `scales.stepScale` (ordinal).
- Never draw the perplexity ratio on a second y-axis of the heatmap: it's a separate
  small chart that shares the x scale.
- Checkpoint downloads dominate runtime. `checkpoints.checkpoint(..., keep=True)` keeps
  files if you expect to re-run (≈0.9 GB each for 410M).
