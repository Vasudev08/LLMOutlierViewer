<!-- personal-branch-readme: this file stays on this branch. scripts/merge_to_main.sh keeps it off main. -->
# Track 1: Channels & Tokens

Branch `dev/channels-tokens`. You own **which channels are outliers, where, and
which tokens trigger them**, from extraction through Views B, C and D.

## 1. Set up your workspace

```bash
git clone git@github.com:Vasudev08/LLMOutlierViewer.git
cd LLMOutlierViewer
git switch dev/channels-tokens             # this branch

uv sync --all-extras          # Python env incl. torch/transformers (~3 GB download once)
uv run pytest -q              # should pass
uv run oee mock               # synthetic dataset -> visualization/data/mock/ (~160 MB, 3 s)
uv run oee serve              # http://localhost:8000
```

Check the GPU: `uv run python -c "import torch; print(torch.cuda.is_available())"`.
No local GPU? Use Colab: `!git clone -b dev/channels-tokens <repo> && cd LLMOutlierViewer && pip install -e .[extract]`,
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
| Probe set | `src/llmoutlierviewer/probe.py` | `data/probe/probe.npz` (64 calib + 192 eval × 512 tokens) |
| Channel statistics | `src/llmoutlierviewer/stats.py` | `StatsCollector`: max_abs, rms, max_abs_nopos0 per channel |
| Token data | `src/llmoutlierviewer/tokens.py` | tracked channels, `TokenCollector` (token_acts + triggers), `probe_text.json` |
| View B | `visualization/js/views/channel_matrix.js` | channel × layer matrix (canvas) |
| View C | `visualization/js/views/trajectory.js` | one channel over training, per layer |
| View D | `visualization/js/views/tokens.js` | shaded text, category bars, top triggers |
| Tests | `tests/test_stats.py`, `tests/test_tokens.py` | collectors vs. hand-computed numpy |

Each stub file already has the exact spec in its docstring.

## 3. What you exchange with Track 2

| You give | When | They use it for |
|---|---|---|
| `StatsCollector` (at least max_abs + rms) | **mid week 1** | the pilot (`pilot.py`) |
| `probe.npz` | end of week 1 | calibration + perplexity |
| `choose_tracked_channels()` | week 1 | pilot writes the tracked list |
| `TokenCollector`, `build_probe_text()` | end of week 2 | `run.py` wires them into the full run |

| You get | When |
|---|---|
| Pilot results + tracked-channel list (`data/pilot/`) | end of week 1 |
| Real dataset (partial, then full) in `visualization/data/pythia-410m/` | weeks 2–3 |
| Shared step slider, hook selector, layout (`main.js`) | week 1 |

Until then, build and test everything on `mock`. It has the same format and size.

## 4. Week-by-week

**Week 1**
- [ ] `build_probe_set()` from `NeelNanda/pile-10k`: random-offset windows, one per document, fixed seed. Print how often newline / "," / " the" appear at position 0 vs. later.
- [ ] `StatsCollector`: per (layer, hook) running max|x|, sum x² (float64), count, and max|x| over positions ≥ 1. Test against numpy on random tensors. **Hand to Track 2 mid-week.**
- [ ] `choose_tracked_channels()`.
- [ ] View B skeleton on mock: canvas cells, step from `state.step`, click row → `state.set({channel})`.
- [ ] Go / no-go meeting.

**Week 2**
- [ ] `frequent_token_ids()`, `build_probe_text()` (decode each token individually; categories via `contract.token_category`).
- [ ] `TokenCollector`: display-token activations, running top-20 per (hook, layer, tracked channel) with `torch.topk`, per-category sum |x| and counts. Test on pythia-14m: the top-k values should match a brute-force search.
- [ ] View B complete: row threshold slider, sort by peak, magnitude legend, hover tooltip, `hidePos0` → `max_abs_nopos0`, note for non-residual hooks, highlight `state.highlighted` layers.

**Week 3**
- [ ] Sanity-check the real data: do outlier channels respond to position 0 / newlines / frequent tokens as reported (Puccetti et al. 2022; "Outlier dimensions favor frequent tokens" 2025)? Write down what you find (report material).
- [ ] View C: shared `stepScale` x, log y, all layers in `--neutral-mark` with the selected layer in `--accent`, dashed line at 6, crosshair tooltip, click → `state.set({layer})`. Residual hooks only.

**Week 4**
- [ ] View D: token `<span>`s with `divergingScale` backgrounds (symmetric domain per channel so scrubbing is comparable), category bar chart (`categoryColor`), top-trigger list, "not tracked" empty state, hide position 0. Scrubbing must feel instant (`data.prefetchAround`).

**Week 5–6**
- [ ] Polish, legends, empty states, dark mode check, performance.
- [ ] Report: probe set & statistics methods, Views B–D, token findings.
- [ ] Stretch (pick one): attention-sink timing; PolyPythias seed comparison.

## 5. Definition of done

- `uv run oee validate` passes on data produced with your collectors.
- Views work on both `?data=mock` and the real dataset, for every hook, and
  handle "no channel selected" and "channel not tracked".
- Every mark has a tooltip; every color scale has a legend; colors come from `colors.js`.
- Tests for each collector.

## 6. Pitfalls

- Hook inputs arrive as `[batch, seq, channels]` FP32 tensors. Reduce on the GPU
  and only move small results to CPU; never store full activations.
- `max_abs_nopos0` means `x[:, 1:, :]`.
- Token-view data exists only for `tracked_channels` and the two residual hooks.
  Map a channel to its tracked index with `data.isTracked()` /
  `data.tokenActivations()`.
- Channel indices are not comparable across layers for `attn_out_in` and
  `mlp_down_in`. Don't let View B imply they are.
- A 1024-row × 24-column SVG with 24k `<rect>`s will lag. Draw cells on a `<canvas>`
  and use SVG only for axes and hover outlines.
