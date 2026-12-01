# Outlier Emergence Explorer
> Linking training dynamics, layers, channels, and tokens
> to quantization error in a single interactive interface

---

## The One-Paragraph Version

A few hidden dimensions inside trained transformers carry activation values
far larger than everything else. These "outlier features" are a major reason
language models are hard to quantize to INT8. This project uses the public
Pythia training checkpoints to show **when** these outliers appear during
training, **where** they live (which layers and channels), **what triggers
them** (which tokens), and **how much quantization damage they cause**, all in
one set of linked views.

---

## Why Outliers Break Quantization

Per-tensor INT8 quantization uses a single scale for the whole tensor,
and that scale is set by the largest value.

```
Most activations:      within ±1
One outlier channel:   60

INT8 step size  = 60 / 127 ≈ 0.47
Values in ±1    → round(x / 0.47) ∈ {-2, -1, 0, 1, 2}

Nearly every value in the tensor is squeezed into 5 integer levels.
```

One channel ruins the precision of every other channel in the tensor.
That is the whole story this tool is built to make visible.

---

## Is This Actually Possible?

Yes. Everything is forward passes over public checkpoints. No training.

| Component | Tool | Difficulty |
|---|---|---|
| Load Pythia checkpoints | Hugging Face `transformers` (`revision="stepN"`) | Low |
| Record activation statistics | PyTorch forward pre-hooks | Low |
| Simulate W8A8 quantization | Plain PyTorch (fake quantization) | Low–Medium |
| Per-token triggers for outlier channels | Top-k bookkeeping in hooks | Medium |
| Emergence heatmap + channel matrix | D3.js | Medium |
| Token view (text shaded by activation) | D3.js / plain DOM | Medium |
| Linked views over step / layer / channel | D3.js shared state | Medium–High |

**Hardware:** one GPU with ~16 GB. We have an RTX 4080 (16 GB); a Colab T4
also works for Pythia-160M and 410M in FP32. Checkpoints are downloaded one at a
time (~1 GB each for 410M) and deleted after processing, so disk usage stays small.

**The hardest part** is the same as any linked-view project: keeping four
levels of detail (step → layer → channel → token) coordinated without the
interface becoming cluttered.

---

## Has This Been Done Before?

Partly, and we should say so up front.

### What is already known

- **Outlier features emerge during training and hurt quantization.**
  Dettmers et al. (LLM.int8(), 2022) identified systematic outlier features
  in large models and used a magnitude threshold of 6 to define them.
- **They appear in Pythia during training.**
  He et al. (NeurIPS 2024) measure outlier features with kurtosis-style
  metrics and show them emerging over Pythia checkpoints.
- **They appear early and live in the residual stream.**
  Nrusimha et al. (2024) show outliers developing early in Pythia 6.9B and
  OLMo 7B training. Layers that read from the residual stream (e.g., QKV
  inputs) have outlier channels; the MLP output-projection input does not.
- **They relate to frequent tokens.**
  "Outlier dimensions favor frequent tokens in language models" (2025)
  tracks outlier dimensions across Pythia checkpoints, reports a sizable
  number appearing around step 3000, and links them to frequent-token
  prediction. Earlier BERT work found outlier dimensions
  (Kovaleva et al., 2021) and tied them to token frequency
  (Puccetti et al., 2022).

### What this project adds

All of the above present results as static figures, each answering one
slice of the question. As far as we found, there is no interactive tool that
lets a user move between:

```
training step  →  layer  →  channel  →  token
                                  ↓
                        quantization error
```

in one place. The contribution is the **linked exploration**, not the
discovery that outliers emerge. The published results are an advantage:
they give us known answers to validate the pipeline against.

### Relationship to Compress and Compare (VIS 2024)

Compress and Compare's Layers tab shows activation distributions for
compressed model variants, but for fixed, fully trained models. It does not
show how those distributions formed during training, and it does not link
individual channels to the tokens that trigger them.

---

## What This Project Is

An interactive visualization that answers questions like:

```
"At what training step do outlier channels appear?
 Suddenly, or gradually?"
```

```
"Is it the same handful of channels in every layer,
 or different channels in different layers?"
```

```
"Which tokens light up an outlier channel?
 The first position? Punctuation? Newlines? Frequent words?"
```

```
"As outliers grow during training, does INT8 quantization error
 grow with them, and in which layers first?"
```

---

## What This Project Is Not

```
NOT a new quantization method
NOT a claim of real inference speedups (quantization is simulated)
NOT the first study of outlier emergence
NOT a training project (we only run forward passes on released checkpoints)
```

This is a visualization contribution.
Published findings give it grounding and a way to check correctness.

---

## Why This Instead of the Compression Explorer

- Keeps the compression theme (quantization) we were both interested in.
- Avoids the overlap with Compress and Compare, which already has a model
  provenance tree, per-layer views, and per-class behavior comparison.
- Avoids the unstructured-pruning problem: `torch.nn.utils.prune` masks
  weights but does not make the model smaller or faster, so the headline
  latency and size numbers would not have changed.
- Needs no training of our own. All data comes from public checkpoints.
- Reuses the good parts of the compression plan: the shared-state linked-view
  architecture and D3.js stack carry over directly.

---

## The Data

> The exact file formats, formulas, and sizes are specified in
> [`data_contract.md`](data_contract.md). This section explains the *why*;
> the contract is the *what*. If they disagree, the contract wins.

### Models

| Model | Layers | Hidden size | MLP size | Role |
|---|---|---|---|---|
| Pythia-14M | 6 | 128 | 512 | Debugging only (runs in seconds, even on CPU) |
| Pythia-160M | 12 | 768 | 3072 | Fast iteration |
| Pythia-410M | 24 | 1024 | 4096 | **Main model** |
| Pythia-1B / 1.4B | 16 / 24 | 2048 | 8192 | Fallback if outliers are too weak at 410M |

Every Pythia model has 154 public checkpoints: step 0, log-spaced steps
1, 2, 4, …, 512, then every 1000 steps up to 143000. Checkpoints are stored in
FP16 on the Hub; we upcast to FP32 on load.

### Checkpoint selection (26 per model)

```
Early (all log-spaced):   0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512      (11)
Dense (emergence window): 1000, 2000, 3000, 4000, 5000, 6000, 8000, 10000 (8)
Sparse (later training):  15000, 20000, 30000, 50000, 70000, 100000, 143000 (7)
```

The dense window is where prior work reports outliers appearing.
Adjust it after the pilot (defined in `config.py`).

### Probe set

**Decision:** `NeelNanda/pile-10k` (a 10k-document Pile sample on the HF Hub).
It is Pythia's own training distribution, small, and needs no special access.
WikiText-103 is the fallback.

```
64 calibration sequences   → sets the INT8 activation scales only
192 evaluation sequences   → statistics, quantization error, perplexity
× 512 tokens each          → ~98k evaluation tokens
```

Each sequence is a window starting at a **random offset** inside a different
document, with no BOS token (the Pythia tokenizer does not add one). So
position 0 is an arbitrary token, and common tokens (newline, comma, " the")
naturally occur both at position 0 and mid-sequence. This is what lets us
separate *position* effects from *token* effects. `probe.py` reports those
counts as a check.

The first 8 evaluation sequences (first 128 positions each, 1024 tokens) are
the **display text** shown in the token view. Prefer readable prose for these.

### Where to record (per transformer block)

Forward pre-hooks on the inputs to the four linear layers in each GPT-NeoX
block. These inputs are what actually gets quantized.
(Module names verified against `transformers` 5.18.)

| Hook | Module (HF GPT-NeoX) | Channels (410M) | Same coordinates across layers? | Expected |
|---|---|---|---|---|
| `qkv_in` | `attention.query_key_value` | 1024 | **Yes** (LayerNorm of residual) | Outliers |
| `attn_out_in` | `attention.dense` | 1024 | No (concatenated heads) | Check |
| `mlp_up_in` | `mlp.dense_h_to_4h` | 1024 | **Yes** (LayerNorm of residual) | Outliers |
| `mlp_down_in` | `mlp.dense_4h_to_h` | 4096 | No (MLP hidden units) | Few or none |

Pythia uses parallel attention and MLP: `qkv_in = LN1(h)` and
`mlp_up_in = LN2(h)` for the **same** residual stream `h`, with different
LayerNorm gains. So outliers in these two hooks are residual-stream outliers,
rescaled per channel by each LayerNorm's gain.

**Consequence (logic fix):** only `qkv_in` and `mlp_up_in` share one channel
coordinate system across layers. Cross-layer "stripes" (View B), a channel's
per-layer trajectories (View C), and the token view (View D) are only
meaningful for these two. For `attn_out_in` and `mlp_down_in`, channel 218 in
layer 3 has nothing to do with channel 218 in layer 7. The UI must say so
rather than silently draw misleading stripes.

The "Expected" column doubles as the pilot sanity check.

### What we record for each (checkpoint, layer, hook point)

**Per-channel vectors** (for the channel views), over all evaluation tokens
```
- max |x|                      max_abs
- RMS                          rms
- max |x| excluding position 0 max_abs_nopos0   ← new: powers the "hide position 0" toggle
```

**Scalar summaries** (for the overview)
```
- kurtosis        = mean_c(rms^4) / mean_c(rms^2)^2
                    (He et al. 2024's definition, written with RMS: near 1 when
                     channels are similar, large when a few dominate)
- max_abs         = largest channel max
- max_over_median = max_c(max_abs) / median_c(max_abs)     (View E's x-axis)
- n_above_6       = number of channels with max_abs > 6
                    (simplified from LLM.int8(), which additionally requires the
                     feature in ≥25% of layers and ≥6% of positions; say so in the
                     write-up)
```

**Token triggers** (for the token view)

*Logic fix:* the original plan took "the top ~10 channels by max magnitude"
per (step, layer, hook). But the top channels differ between steps and layers,
so the channel a user clicks in View B would usually have no token data, and
scrubbing the step would make the data appear and disappear. Instead:

```
Tracked channels: ONE fixed list of up to 16 residual-stream channels,
  chosen from the pilot (top by peak max_abs over pilot steps × layers ×
  {qkv_in, mlp_up_in}), recorded at EVERY (step, layer) for both residual hooks.

For each tracked channel, at every (step, layer, residual hook):
  - top-20 triggering tokens over the eval split (token, sequence, position, value)
  - mean |activation| per token category
      (position 0 / newline / punctuation / frequent / other; exact rules in the contract)
  - signed activation on every display token (for shading the text)
```

The View B matrix still covers *all* channels; View D shows token data when the
selected channel is tracked and says so when it is not. Limitation to state in
the report: a channel that is an outlier only mid-training and not at the
pilot steps may be missed. Mitigation: if the full run reveals one, add it to
the tracked list and re-run the token pass.

**Quantization error** (simulated W8A8)
```
Weights:      per-output-channel symmetric INT8 (abs-max), levels [-127, 127]
Activations:  per-tensor symmetric INT8, scale = max|x| on the calibration split / 127,
              eval values beyond the calibrated range are clipped

Local error per linear layer (computed inside the hook, same forward pass):
    y_fp = linear(x, W) + b
    rel_err_w8a8 = ||linear(q(x), q(W)) + b - y_fp|| / ||y_fp||
    rel_err_a8   = same with only x quantized      ← new
    rel_err_w8   = same with only W quantized      ← new
    (norms accumulated over all eval tokens as sums of squares)

End-to-end (separate pass with all four linear layers of every block fake-quantized;
embeddings and LM head stay FP):
    ppl_ratio = PPL_w8a8 / PPL_fp
```

Splitting a8 from w8 is almost free and makes the core claim testable: if
outliers are the problem, `rel_err_a8` should track `max_over_median` while
`rel_err_w8` stays flat.

Local error isolates each layer's contribution without re-running the model
once per layer. End-to-end perplexity captures how errors compound. Using a
ratio matters: early checkpoints have terrible perplexity no matter what, so
only the relative degradation is meaningful.

**Passes per checkpoint:** 3 (calibration, statistics + tokens + local error +
FP perplexity, W8A8 perplexity). On one 16 GB GPU, 410M takes on the order
of a minute or two per checkpoint plus the ~1 GB download.

### Data size (410M, 26 checkpoints)

```
channel_stats  qkv_in / attn_out_in / mlp_up_in:  26 × 24 × 3 × 1024 × 4 B ≈ 7.7 MB each
               mlp_down_in:                       26 × 24 × 3 × 4096 × 4 B ≈ 31 MB
token_acts     per step: 24 × 2 × 16 × 1024 × 4 B ≈ 3.1 MB   (loaded one step at a time)
triggers       per step: ~0.5 MB JSON
```

Stats are split **per hook** so the browser only loads the hook being viewed
(~8 MB for the default). Token data is split **per step** and prefetched around
the current step so scrubbing stays smooth.

### Data format

See [`data_contract.md`](data_contract.md). Summary:

```
visualization/data/<dataset>/
  manifest.json                    steps, hooks, tracked channels, all scalar summaries
  channel_stats_<hook>.bin         Float32 [step][layer][stat][channel]
  token_acts/step_<n>.bin          Float32 [layer][hook][tracked channel][token]
  triggers/step_<n>.json           top-k tokens + category means
  probe_text.json                  display tokens and their categories
```

`uv run oee mock` writes a synthetic dataset at full 410M size in this exact
format, so all five views can be built and performance-tested before any real
extraction finishes. `uv run oee validate <dir>` checks any dataset against the
contract.

---

## Five Views

Shared conventions (implemented on `main` in `visualization/js/`):
- **Step axis:** `scales.js` `stepScale()` is an *ordinal band* scale. Step 0
  cannot go on a log scale and the spacing changes from log to linear at 1000,
  so every view that plots steps uses this one scale and they line up.
- **Color** (`colors.js`): magnitudes use one log-scaled single-hue (blue)
  ramp in every view, so "darker = bigger" means the same thing everywhere;
  signed token activations use a blue↔red diverging scale with a gray
  midpoint; token categories and hooks use fixed categorical slots. Every
  color scale gets a legend. Dark mode is supported via CSS variables.
- **Interactivity:** every mark has a hover tooltip (`tooltip.js`).

### View A — Emergence Overview  *(Track 2)*

**What it shows:**
Heatmap. X = training step, Y = layer, color = kurtosis (log scale).
The hook selector in the header switches between hook points.
Perplexity ratio (FP vs W8A8) is drawn as a separate small line chart directly
underneath, sharing the same x-axis (two stacked charts, not a dual axis).

**What you can do:**
Brush a step range. Click a cell to select (step, layer).
Rows brushed in View E are highlighted.

**D3.js components:**
`d3.scaleBand` (shared step scale), `d3.scaleSequentialLog`,
`d3.brushX`, `d3.line`

---

### View B — Channel × Layer Matrix  *(Track 1)*

**What it shows:**
At the selected step: one row per channel, one column per layer,
color = max magnitude (`max_abs_nopos0` when "hide position 0" is on).
Residual-stream outliers that persist across layers appear as horizontal
stripes. Rows are filtered to channels above a threshold (slider) and sorted
by peak value so the matrix stays readable. For non-residual hooks a note
explains that rows are not the same coordinate across layers.

**What you can do:**
Click a row to select that channel everywhere; click a cell to also select
the layer.

**D3.js components:**
`d3.scaleBand`, `d3.scaleSequentialLog`, canvas for the cells
(1024 × 24 = 24k cells is too many for smooth SVG), SVG for axes

---

### View C — Channel Trajectory  *(Track 1)*

**What it shows:**
The selected channel's max magnitude over training, one line per layer.
The selected layer is drawn in the accent color, all other layers in muted
gray (24 lines cannot each get a distinguishable color). A dashed reference
line at magnitude 6. Residual hooks only.

**What you can do:**
Hover for a crosshair and exact values. Clicking a line selects that layer.

**D3.js components:**
`d3.line`, `d3.scaleLog` (y), shared step band scale (x)

---

### View D — Token View  *(Track 1)*

**What it shows:**
The display text with each token shaded by the selected channel's signed
activation at the selected step and layer (diverging color). Next to it, a
bar chart of mean |activation| per token category (position 0, newline,
punctuation, frequent, other), and a list of the top triggering tokens from
the full evaluation split.

**What you can do:**
Scrub the step to watch a channel start responding to specific tokens.
Toggle "hide position 0". Hover a token for its exact value.

**D3.js components:**
DOM `<span>`s joined with `d3.selectAll().data()`, `d3.scaleDiverging`,
`d3.scaleBand` for the category bars

---

### View E — Quantization Impact  *(Track 2)*

**What it shows:**
Scatter plot at the selected step. One point per (layer, hook).
X = outlier severity (`max_over_median`, log), Y = W8A8 local relative error.
Hook is shown by color *and* marker shape (4 hues on a scatter need a second
encoding to be colorblind-safe). Tooltip shows the a8 / w8 split.

**What you can do:**
Drag the step slider and watch points move as outliers grow (transitions).
Brushing points highlights those layers in Views A and B.

**D3.js components:**
`d3.scaleLog`, `d3.brush`, `d3.transition`, `d3.symbol`

---

### How the views connect

```
state = { step, stepRange, layer, hook, channel, hidePos0, highlighted }

User clicks a cell in View A
         │
         ▼
state.step = 3000, state.layer = 7
         │
         ├──► View B redraws the channel matrix for step 3000, marks layer 7
         ├──► View C highlights the layer 7 line
         ├──► View D shades tokens for (step 3000, layer 7, channel)
         └──► View E moves to step 3000, highlights layer 7

User clicks a stripe in View B
         │
         ▼
state.channel = 218
         │
         ├──► View C shows channel 218's trajectory
         └──► View D shades tokens by channel 218 (if tracked)

User changes the hook selector
         │
         ▼
state.hook = "mlp_down_in"
         ├──► View A recolors by that hook's kurtosis
         ├──► View B loads that hook's stats, shows the "not residual" note
         └──► Views C / D show "residual hooks only"
```

One shared state object (`state.js`). Views subscribe to it.
No view talks directly to another view.

---

## An Important Caveat: Channel Indices

Within one training run, channel 218 at step 5000 is the same coordinate as
channel 218 at step 100000. For the residual-stream hooks (`qkv_in`,
`mlp_up_in`) it is also the same coordinate in every layer. That is why stripes
and trajectories are meaningful. For `attn_out_in` and `mlp_down_in` it is
**not** the same coordinate across layers (see the hook table).

Across different models or different random seeds, channel indices are
arbitrary. Channel 218 in one seed has no relation to channel 218 in
another. Any cross-model or cross-seed comparison must use counts,
magnitudes, layer patterns, or triggering tokens, never indices.

---

## Week 1 Pilot (Go / No-Go)

Before building real views on real data, check that the phenomenon is strong
enough to visualize at a size we can run.

```
0. Debug the whole pipeline on Pythia-14M first (seconds per checkpoint).
1. Run Pythia-410M at steps 1000, 10000, 143000.

Go if:
  - qkv_in channels exceed magnitude 6 at the final checkpoint
  - kurtosis clearly rises between the early and final checkpoint
  - mlp_down_in inputs look much tamer than qkv_in
    (matches published results → pipeline is probably correct)

Output: go/no-go, locked model size, and the tracked-channel list for the token view.

If outliers are weak:
  - move to Pythia-1B or 1.4B (1.4B in FP32 ≈ 5.6 GB, still fits a 16 GB GPU)
```

A quick smoke test on Pythia-14M during repo setup already showed `qkv_in`
values above 20 at step 143000, so the phenomenon is present even there.

---

## Risks and Mitigations

| Risk | Mitigation |
|---|---|
| Outliers too weak at 410M | Pilot in week 1; fall back to 1B/1.4B |
| Position 0 dominates every view | No BOS; random-offset windows; `max_abs_nopos0` stat; "hide position 0" toggle |
| FP16 overflow hides the largest values | Upcast checkpoints to FP32; all statistics in FP32 (sums in FP64) |
| Early checkpoints make perplexity plots meaningless | Plot the FP / W8A8 perplexity ratio, not raw perplexity |
| Browser chokes on channel data | Per-hook binary files; per-step token files with prefetch; threshold rows in View B; canvas |
| Token data missing for the clicked channel | Fixed tracked-channel list; View D says when a channel is not tracked |
| Misleading stripes for non-residual hooks | Views B/C/D label or disable those hooks |
| Frontend blocked waiting for data | Mock dataset in the real format from day 1 |
| Partners' work does not fit together | Data contract + validator; shared hook framework; weekly merges to `main` |
| Long extraction run interrupted | `run.py` saves per-step results and resumes |
| Readers assume speedups | State clearly that quantization is simulated and measures accuracy only |
| Overlap with prior work | Cite it prominently; frame the contribution as linked exploration |

---

## Project Structure

```
LLMOutlierViewer/
├── pyproject.toml, uv.lock           uv project (package: llmoutlierviewer, CLI: oee)
├── docs/
│   ├── outlier_emergence_explorer.md this plan
│   └── data_contract.md              file formats + formulas (the backend/frontend interface)
├── src/llmoutlierviewer/
│   ├── config.py        [shared]  models, checkpoint schedule
│   ├── contract.py      [shared]  constants mirroring data_contract.md
│   ├── checkpoints.py   [shared]  download → load FP32 → delete
│   ├── hooks.py         [shared]  forward pre-hooks + Collector interface
│   ├── probe_io.py      [shared]  probe-set file format
│   ├── export.py        [shared]  writers for the data contract
│   ├── validate.py      [shared]  contract checker
│   ├── mock.py          [shared]  synthetic dataset
│   ├── cli.py           [shared]  `uv run oee ...`
│   ├── probe.py         [Track 1] build probe set
│   ├── stats.py         [Track 1] StatsCollector
│   ├── tokens.py        [Track 1] TokenCollector, tracked channels, display text
│   ├── quant.py         [Track 2] fake quantization, calibration, QuantErrorCollector
│   ├── perplexity.py    [Track 2] PerplexityCollector
│   ├── pilot.py         [Track 2] week-1 go/no-go
│   └── run.py           [Track 2] full resumable extraction
├── tests/                         pytest (each track adds tests for its modules)
├── visualization/
│   ├── index.html, style.css      layout + theme tokens
│   ├── vendor/d3.v7.min.js        D3 v7.9.0 (vendored, works offline)
│   ├── js/state.js, loader.js, scales.js, colors.js, tooltip.js, main.js   [shared]
│   ├── js/views/emergence.js      [Track 2] View A
│   ├── js/views/channel_matrix.js [Track 1] View B
│   ├── js/views/trajectory.js     [Track 1] View C
│   ├── js/views/tokens.js         [Track 1] View D
│   ├── js/views/quant_impact.js   [Track 2] View E
│   └── data/                      mock/ and real datasets (git-ignored)
├── scripts/                       branch sync / merge helpers
└── paper/                         write-up
```

---

## Technology Stack

```
Data generation     Python 3.11+ (3.14 locally), managed with uv
                    PyTorch 2.x, transformers (GPT-NeoX / Pythia)
                    datasets (probe text), numpy
                    (the ML stack is the optional "extract" extra; frontend work needs only numpy)

Visualization       D3.js v7 (required by the course; vendored)
                    Vanilla HTML/CSS/JS ES modules, no build step
                    Canvas for the channel matrix

Platform            One ~16 GB GPU (RTX 4080 16 GB available; Colab T4 also works)
                    Any modern browser, served with `uv run oee serve`
```

---

## Division of Work

Two tracks, each with a full vertical slice: backend extraction **and** D3 views.
Both tracks build their views on mock data from week 1, so neither waits on
the other.

| | **Track 1 — Channels & Tokens** | **Track 2 — Emergence & Quantization** |
|---|---|---|
| Branch | `dev/channels-tokens` | `dev/emergence-quant` |
| Backend | Probe set (`probe.py`); per-channel statistics (`stats.py`); tracked channels, token triggers, display text (`tokens.py`) | Fake W8A8 + calibration + local error (`quant.py`); perplexity (`perplexity.py`); pilot (`pilot.py`); full resumable run + export (`run.py`) |
| Views | B channel matrix (canvas); C channel trajectory; D token view | A emergence heatmap + ppl-ratio line; E quantization scatter; app shell + global controls (step slider, hook selector, toggle, layout) |
| Validation vs. literature | Position-0 / frequent-token triggers (Puccetti et al., "Outlier dimensions favor frequent tokens") | Emergence timing and layer pattern (He et al., Nrusimha et al.); a8 vs w8 error |
| Report sections | Probe set & statistics methods; views B–D; token findings | Quantization methods & pipeline; views A, E; interaction design; quantization findings |
| Stretch | Attention-sink timing; PolyPythias seeds | Per-token / SmoothQuant schemes in View E; deduplicated Pythia |

**Joint:** week-1 go/no-go decision, intro + related work, final demo,
contract changes (both review). Why this split is even: Track 1 has three
views but a smaller orchestration burden; Track 2 has two views plus the app
shell and owns the long full-dataset runs.

The detailed per-track guides are the `README.md` of each personal branch.

---

## Timeline

Both tracks run in parallel. **Merge to `main` at least at the end of every week.**

```
Week 1   T1: probe set; StatsCollector (needed by the pilot by mid-week);
             View B skeleton on mock data
         T2: pilot harness on Pythia-14M → 410M; quantize() + CalibrationCollector;
             app shell + controls; View A skeleton on mock data
         Together: go / no-go; lock model size; tracked-channel list

Week 2   T1: TokenCollector, triggers, probe_text; View B complete (canvas, filter)
         T2: QuantErrorCollector, perplexity, fake_quantize_model; run.py;
             View A heatmap + ppl-ratio line
         Milestone: first real (partial) dataset loads in the app

Week 3   T2: full 26-checkpoint run; sanity-check vs published findings
         T1: sanity-check token triggers; View C
         T2: View E (static)

Week 4   T1: View D (text shading, category bars, scrubbing)
         T2: View A brush + highlight; View E brush + transitions
         Milestone: all five views on real data, fully linked

Week 5   Both: interaction polish, legends, empty states, performance, dark mode check;
         buffer for re-runs; optional stretch goal per track

Week 6   Report + demo
```

**If time runs short:** drop the second model size first, then View E's
animation (keep the static scatter), then View C's small-multiples variant.

---

## Stretch Goals

**Seed comparison (PolyPythias)**  *(Track 1)*
```
What:  PolyPythias adds 9 new seeds for each of 5 Pythia sizes (14M–410M).
Ask:   Does outlier emergence happen at the same step across seeds?
       Do the same kinds of tokens trigger outliers?
Note:  Compare counts, timing, and token triggers, not channel indices.
```

**Which fixes work, and why**  *(Track 2)*
```
What:  Add per-token activation quantization and SmoothQuant-style
       scaling as alternative quantization schemes.
Show:  Error for each scheme side by side in View E.
Why:   Makes visible why outliers are a per-tensor problem and how
       moving the difficulty into the weights helps.
```

**Standard vs deduplicated Pythia**  *(Track 2)*
```
What:  Pythia was trained on both the standard and a deduplicated Pile.
Ask:   Does training data duplication change outlier emergence?
```

**Attention sinks**  *(Track 1)*
```
What:  Record how much attention goes to position 0.
Ask:   Do outliers appear at the same time as attention-sink behavior?
Refs:  Xiao et al. (2023); Sun et al. (2024); Bondarenko et al. (2023)
```

**Residual stream itself**  *(either)*
```
What:  Add the block output (residual stream, before LayerNorm) as a fifth,
       non-quantized "hook". This is where massive activations live (Sun et al.)
       and separates residual outliers from LayerNorm-gain effects.
```

---

## Decisions

```
1. GPU access          → RTX 4080 16 GB locally (Colab T4 as backup). Main model 410M,
                         1B/1.4B fallback decided by the pilot.
2. Probe text          → NeelNanda/pile-10k (Pile, in-distribution); WikiText-103 fallback.
3. Hook points         → keep all four. They are one forward pass, and the two
                         non-residual hooks are the "control" that shows outliers
                         are a residual-stream phenomenon. Views B/C/D focus on the
                         two residual hooks.
4. Token view scope    → in scope, limited to 16 tracked channels and 1024 display
                         tokens; attention sinks are stretch.
```

Still open (decide in week 1): the dense-window steps after the pilot; the
exact View B row threshold; whether View C uses overlaid lines or small multiples.

---

## References

```
[1] Biderman, S. et al.
    Pythia: A Suite for Analyzing Large Language Models
    Across Training and Scaling. ICML 2023. arXiv:2304.01373

[2] Dettmers, T. et al.
    LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale.
    NeurIPS 2022. arXiv:2208.07339

[3] He, B. et al.
    Understanding and Minimising Outlier Features in Transformer Training.
    NeurIPS 2024. arXiv:2405.19279

[4] Nrusimha, A. et al.
    Mitigating the Impact of Outlier Channels for Language Model
    Quantization with Activation Regularization. 2024. arXiv:2404.03605

[5] Not a Nuisance but a Useful Heuristic: Outlier Dimensions
    Favor Frequent Tokens in Language Models. 2025. arXiv:2503.21718

[6] Kovaleva, O. et al.
    BERT Busters: Outlier Dimensions that Disrupt Transformers.
    Findings of ACL 2021. arXiv:2105.06990

[7] Puccetti, G. et al.
    Outlier Dimensions that Disrupt Transformers Are Driven by Frequency.
    Findings of EMNLP 2022. arXiv:2205.11380

[8] Xiao, G. et al.
    SmoothQuant: Accurate and Efficient Post-Training Quantization
    for Large Language Models. ICML 2023. arXiv:2211.10438

[9] Sun, M. et al.
    Massive Activations in Large Language Models. COLM 2024.

[10] Bondarenko, Y. et al.
     Quantizable Transformers: Removing Outliers by Helping
     Attention Heads Do Nothing. NeurIPS 2023.

[11] Xiao, G. et al.
     Efficient Streaming Language Models with Attention Sinks.
     ICLR 2024. arXiv:2309.17453

[12] PolyPythias: Stability and Outliers across Fifty Language Model
     Pre-Training Runs. 2025. arXiv:2503.09543

[13] Boggust, A. et al.
     Compress and Compare: Interactively Evaluating Efficiency and
     Behavior Across ML Model Compression Experiments.
     IEEE TVCG 2025 (VIS 2024). arXiv:2408.03274

[14] D3.js. https://d3js.org
```
