# Track 2 walkthrough: what we built and why

This is a plain-language record of the work on branch `dev/emergence-quant`
(Track 2: *Emergence & Quantization*). It goes step by step, in the order things
happened, and explains the ideas as well as the code. Read it top to bottom once;
afterwards use the headings as a reference.

Contents

1. [The big picture](#1-the-big-picture)
2. [The ideas you need (in plain words)](#2-the-ideas-you-need-in-plain-words)
3. [Map of the code](#3-map-of-the-code)
4. [Step 1: the quantizer](#step-1-the-quantizer-quantpy)
5. [Step 2: View A skeleton and the play button](#step-2-view-a-skeleton-and-the-play-button)
6. [Step 3: the pilot (go / no-go)](#step-3-the-pilot-go--no-go)
7. [Step 4: measuring quantization damage](#step-4-measuring-quantization-damage)
8. [Step 5: run.py, the full extraction](#step-5-runpy-the-full-extraction)
9. [Step 6: View E, the scatter plot](#step-6-view-e-the-scatter-plot)
10. [Step 7: View A brush and highlight](#step-7-view-a-brush-and-highlight)
11. [Step 8: Colab, and what went wrong along the way](#step-8-colab-and-what-went-wrong-along-the-way)
12. [Results so far](#results-so-far)
13. [How to run everything yourself](#how-to-run-everything-yourself)
14. [What is not done or not tested yet](#what-is-not-done-or-not-tested-yet)
15. [Glossary](#glossary)

---

## 1. The big picture

**The question the project asks.** Large language models contain a few "outlier"
numbers that are enormously bigger than everything else. Those outliers make it
hard to shrink the model to 8-bit integers (INT8) without breaking it. We want to
*see* when those outliers appear while a model is being trained, where in the
network they live, and how much damage they do to quantization.

**How we answer it.** Nobody trains anything. EleutherAI published checkpoints of
their Pythia models saved at many points during training. We load a checkpoint,
push some text through it, and measure the activations (the numbers flowing
between layers). Then we repeat for every checkpoint and draw the results in an
interactive D3 web page with five linked views (A to E).

**Who does what.** Two people, two tracks:

| | Track 1 (your partner) | Track 2 (you, this branch) |
|---|---|---|
| Backend | probe text, per-channel statistics, token triggers | quantization, perplexity, pilot, full run |
| Views | B channel matrix, C trajectory, D tokens | **A** emergence heatmap, **E** quantization scatter, app shell |

---

## 2. The ideas you need (in plain words)

### Activations, layers, and "hooks"
A Pythia model is a stack of identical blocks ("layers"; 24 in Pythia-410M). Inside
each block there are four linear layers (matrix multiplications). We watch the
*input* to each of them. Each watch point is a **hook**:

| Hook | Input to | Residual? | Channels (410M) |
|---|---|---|---|
| `qkv_in` | attention's query/key/value projection | yes | 1024 |
| `attn_out_in` | attention's output projection | no | 1024 |
| `mlp_up_in` | the MLP's first layer | yes | 1024 |
| `mlp_down_in` | the MLP's second layer | no | 4096 |

A **channel** is one coordinate of the vector at that point. An **outlier
channel** is one that is much bigger than typical.

### What INT8 quantization does
To run faster and use less memory, you store numbers as integers from -127 to 127
plus one floating-point **scale**. A value `v` becomes:

```
q(v) = clamp( round(v / scale), -127, 127 ) * scale
```

- divide by the scale so values land near whole numbers,
- round (this is where precision is lost),
- clamp to the range (anything bigger gets cut off),
- multiply back to compare with the original.

We do not need real INT8 hardware. We *simulate* it ("fake quantization"): the
rounding error is the same as the real thing.

### Why outliers are the problem
The scale is set from the biggest value: `scale = max|x| / 127`. Suppose one channel
is 100 and everything else is around 0.5. Then the scale is about 0.79, so the
spacing between representable numbers is 0.79. Most of the ordinary values round to
0 or to one level. One outlier wrecks the precision for the whole tensor.

### Weights versus activations
- **Weights** (`W`, the learned matrix): one scale per *row* (output channel). Rows
  rarely have the outlier problem.
- **Activations** (`x`, the data flowing through): **one scale per whole tensor**,
  fixed ahead of time. This is where outliers hurt.

### Calibration
The activation scale cannot be recomputed for every input in real deployment, so it
is decided once from a **calibration split** of text (64 sequences). It is then
frozen. When the evaluation text has values beyond that range they are **clipped**,
which is part of the real error and is something we deliberately keep.

### The three error variants
For each layer we compute the true output `y_fp = x W + b` and compare it with:

| Name | What is quantized |
|---|---|
| `a8` | only the activations `x` |
| `w8` | only the weights `W` |
| `w8a8` | both (what real INT8 inference does) |

The error is **relative**: `||y_q - y_fp|| / ||y_fp||`. If `a8` is large and `w8` is
small, the outliers in the activations are to blame.

### Kurtosis (our "how outlier-y is this layer" number)
`kurtosis = mean(rms^4) / mean(rms^2)^2` over channels (rms = typical size of a
channel). If all channels are the same size it equals 1. One huge channel pushes it
way up. View A colours its heatmap by this.

### Perplexity and the ratio
Perplexity measures how well the model predicts text (lower is better). We compute it
twice: once for the normal model (`ppl_fp`) and once for the fully quantized model
(`ppl_w8a8`). `ppl_ratio = ppl_w8a8 / ppl_fp`. A ratio of 1.0 means quantization cost
nothing; 3.0 means perplexity tripled.

---

## 3. Map of the code

Files you own (Track 2) and what each one does:

| File | Purpose |
|---|---|
| `src/llmoutlierviewer/quant.py` | `quantize`, weight scales, `CalibrationCollector`, `QuantErrorCollector`, `fake_quantize_model` |
| `src/llmoutlierviewer/perplexity.py` | `PerplexityCollector` |
| `src/llmoutlierviewer/pilot.py` | the go / no-go experiment, plus a stand-in stats collector |
| `src/llmoutlierviewer/run.py` | the full resumable extraction over all checkpoints |
| `visualization/js/views/emergence.js` | View A |
| `visualization/js/views/quant_impact.js` | View E |
| `visualization/js/main.js`, `index.html`, `style.css` | app shell (controls, play button) |
| `tests/test_quant.py`, `test_perplexity.py`, `test_pilot.py`, `test_run.py` | tests for all of the above |

How a measurement happens: `hooks.run_pass(model, text, [collector, ...])` runs the
model once and calls each **collector** on the input of every hooked layer. A
collector keeps running totals and gives you a `result()` at the end. This is why
the code is built from small collectors: several can share one forward pass.

---

## Step 1: the quantizer (`quant.py`)

**What we wrote**

- `quantize(v, scale)`: the formula above. It guards against a zero scale so an
  all-zero row does not produce `0/0 = NaN`.
- `weight_scales(W)` and `quantize_weight(W)`: per-row weight scales.
- `CalibrationCollector`: keeps the running maximum `|x|` for each (layer, hook);
  `result()` returns that maximum divided by 127 (the activation scale).

**Why levels are -127..127 and not -128..127:** symmetric ranges keep zero in the
middle and make the scale `max / 127`.

**How we know it is right** (`tests/test_quant.py`): values inside the range come
back within half a step; values beyond clip to plus or minus 127 steps; every output
is a whole number of steps; zero rows stay zero; the running max works across
batches.

Commit: `37d0920`.

---

## Step 2: View A skeleton and the play button

**View A** (`emergence.js`) is the overview. It shows:

- a **heatmap**: x = training step, y = layer, colour = kurtosis (log scale),
- a **legend** so colours can be read,
- a **line chart underneath** of `ppl_ratio`, sharing the same x positions,
- **tooltips** on hover and **click to select** a (step, layer).

Two design rules from the plan, both followed: the step axis is *ordinal* (evenly
spaced labels), because step 0 cannot sit on a log axis; and the perplexity line is a
separate small chart, never a second y-axis stuck onto the heatmap.

**Play button** (`index.html`, `main.js`): steps through checkpoints every 0.6 s,
stops at the end, pauses if you grab the slider.

All colours come from `colors.js` and CSS variables so dark mode works. We tested on
the synthetic "mock" dataset first, as the plan says.

Commit: `f566653`.

---

## Step 3: the pilot (go / no-go)

**Purpose.** Before spending hours on the full run, check cheaply that outliers really
show up in the model we chose. `pilot.py` runs a stats pass at three steps (1000,
10000, 143000) and reports, per hook: the biggest activation, how many channels
exceed 6, and kurtosis.

**The three checks** (my encoding of the plan's wording):

1. `qkv_in` has activations above 6 at the final step.
2. `qkv_in` kurtosis rises clearly between the first and last step.
3. `mlp_down_in` is "much tamer" than `qkv_in` (its max below half of `qkv_in`'s).

Track 1's real `StatsCollector` did not exist yet, so `pilot.py` has its own small
`PilotStatsCollector` (per-channel max and sum of squares). It also writes
`data/pilot/<model>_tracked.json`, the 16 channels to follow in the token view.

**Results**

*Pythia-14M* (a tiny smoke-test model, runs in seconds): checks 1 and 2 pass;
check 3 fails. Not meaningful for a model that small.

*Pythia-410M* (run on Colab, read off the plots, so approximate):

| | qkv_in | mlp_down_in |
|---|---|---|
| max abs, final step | about 58 | about 108 |
| kurtosis, final step | about 130 | about 800 |

- Check 1: **pass**. Check 2: **pass** (kurtosis about 1 → about 130).
- Check 3: **fail**: `mlp_down_in` is *not* tamer.
- Per layer, `qkv_in` is above 12 everywhere and jumps in layers 20 to 23.

**How to read the failure.** Check 3 encodes a hope from the plan, and the data says
otherwise. That is a finding, not a bug: the second MLP input is where the biggest
spikes live. It also means the Week-3 "sanity check against the literature" that
expects residual hooks to dominate will likely not hold, and the report should say so
honestly. Caveats: only 16 sequences, only the worst layer, and `mlp_down_in` has 4x
more channels so its kurtosis is not directly comparable.

Tracked channels (410M): `[230, 886, 129, 646, 46, 125, 94, 588, 878, 133, 787, 357,
823, 278, 700, 130]`.

Commits: `1721f89`, `b82ecb1` (the second fixed a lint error I had pushed by mistake).

---

## Step 4: measuring quantization damage

Three pieces, all with tests.

**`QuantErrorCollector`** (`quant.py`). For every hooked layer and batch it computes
`y_fp` and the three variants `a8`, `w8`, `w8a8`, and adds up the squared differences
and the squared reference (in 64-bit floats, to avoid rounding drift). At the end,
`rel_err = sqrt(sum_err / sum_ref)`. Quantized weights are cached per layer for the
pass. The bias is never quantized.

**`fake_quantize_model`** (`quant.py`). A context manager: inside `with`, every hooked
layer runs W8A8 (weights swapped for `q(W)`, inputs quantized by a pre-hook).
**On exit the original weights are always restored**, even if an error is raised, via
a `finally` block. Embeddings and the output head stay in full precision. This is the
pitfall from the README: forget the restore and later passes silently use quantized
weights.

**`PerplexityCollector`** (`perplexity.py`). Sums the negative log-likelihood of each
next token over positions 1 to 511 and returns `exp(mean)`.

**How we know they are right**

- The error collector matches an independent numpy calculation (including a deliberate
  outlier channel and clipped values; there `a8` error is larger than `w8` error, as it
  should be).
- After `fake_quantize_model`, perplexity returns *exactly* to the full-precision value
  and every weight tensor is bit-identical; also after an exception.
- Uniform logits give perplexity equal to the vocabulary size; a manual calculation
  matches across batches.

Commit: `7d0d64c`.

---

## Step 5: `run.py`, the full extraction

This ties everything together. For each checkpoint:

1. download and load it (`checkpoints.checkpoint`, deleted afterwards),
2. **calibration pass** on 64 sequences gives the fixed activation scales,
3. **main pass** on 192 evaluation sequences measures the summary numbers (kurtosis,
   max, max/median, channels above 6), the three error variants, and normal perplexity,
4. **W8A8 pass** inside `fake_quantize_model` measures quantized perplexity.

Then:

- **Resumable.** Each step is saved to `data/runs/<model>/step_<n>.npz`, written to a
  temporary file and renamed, so a crash cannot leave a half-written cache file. A rerun
  skips finished steps (we tested this: second run printed "cached" for every step).
- **`--only quant`** (flag added to the shared `cli.py`) produces a real dataset without
  Track 1's code. The per-channel statistics and token files become zero-filled
  placeholders and the manifest says `"source": "extract-partial"`. This is what lets
  Views A and E show real numbers before Track 1 is done.
- It assembles the dataset with the shared `DatasetWriter` and runs `validate` at the
  end.

**Tested:** the whole flow on a tiny random model (two fake checkpoints, cache
round trip, assemble, validate gives no problems) and a real end-to-end run on
Pythia-14M. **Not tested:** `--only stats` and the default mode, because they call
Track 1's collectors, which are still stubs (they exit with a helpful message).

Commit: `bab82f1`.

---

## Step 6: View E, the scatter plot

One point per (layer, hook) at the selected step:

- **x** = `max_over_median` (log scale): how much bigger the biggest channel is than a
  typical one. This is the outlier severity.
- **y** = `rel_err_w8a8`: how much quantization changed the layer's output.
- **colour and shape** both identify the hook (so it still reads for colour-blind
  viewers), with a legend.
- **Tooltip** shows the activations-only (`a8`) versus weights-only (`w8`) error. This
  is how you see that outliers hurt through the *activations*.
- **Transitions:** points glide when you change the step. Axes are fixed across steps so
  the motion means something.
- **Interaction:** click selects (layer, hook); dragging a **brush** highlights a group
  of points, which other views can use.

On the real Pythia-14M data, the `mlp_down_in` points at the last step sit far to the
upper right: high outlier severity goes with high error, matching the pilot surprise.

Commit: `d15328a`.

---

## Step 7: View A brush and highlight

- **Drag** across the heatmap to select a range of steps (`stepRange` in shared state).
- A **plain click** still selects a cell (the brush layer sits on top and passes the
  click through itself).
- Rows chosen with View E's brush get **dashed outlines** in View A (for the current
  hook).
- The brush rectangle also follows the state if something else sets it.

Tested by setting the state from a temporary page and checking a screenshot; not tested
with an actual mouse drag.

Commit: `156abb6`.

---

## Step 8: Colab, and what went wrong along the way

The 410M model needs a GPU for a sensible runtime (this laptop has none).

Problems met, and fixes, in case they happen again:

| Problem | Cause | Fix |
|---|---|---|
| `git clone` failed asking for a username | repo is **private** | upload a zip made with `git archive` instead (or use a token in Colab Secrets) |
| `files.upload()` showed "widget only available..." | notebook was running in VS Code, which does not support Colab widgets | use the Colab website, or go through Google Drive |
| `unrecognized arguments: --only quant` | the zip on Drive was **older** than the commit; `git archive` only packs what was committed at that moment | rebuild the zip from the latest commit and re-upload, then `unzip -o` |
| `tracked.json not found` | `data/` is not in the zip and the fresh folder had no pilot output | restore from `MyDrive/oee_pilot` or write the 16 numbers directly |
| I started a 410M run on the laptop's CPU | I should have asked first; you had already used Colab | stopped it; no partial data was left |

On Colab, the 3-checkpoint test of `run.py` worked: each checkpoint took about 2.5
minutes on the GPU (7 s calibration, about 1m40 main pass, about 24 s W8A8 pass).
The overnight command runs all 26 checkpoints, keeps the cache on Drive, and retries on
failure. It finished: all 26 checkpoints took about 2.5 minutes each (roughly an hour).

---

## Results so far

**Pythia-14M, real extraction (`--only quant`, 3 checkpoints)**

| Step | ppl_fp | ppl_w8a8 | ratio |
|---|---|---|---|
| 1000 | 201.9 | 202.2 | 1.002 |
| 10000 | 46.5 | 47.6 | 1.022 |
| 143000 | 37.9 | 123.9 | 3.27 |

Quantization damage appears late in training, which is the story of the project.

**Pythia-410M, full extraction (`--only quant`, all 26 checkpoints, run on Colab)**

The dataset validates (`oee validate` prints OK) and loads in the viewer. It is an
`extract-partial` dataset: Track 1's files are placeholders. Probe text was a quick
Pile slice (64 calibration + 192 evaluation sequences), not Track 1's probe set.

| Step | ppl_fp | ppl_w8a8 | ratio |
|---|---|---|---|
| 0 to 5000 | 60,665 down to 15.3 | about the same | 1.00 to 1.01 |
| 8000 | 13.7 | 14.5 | 1.06 |
| 30000 | 11.4 | 13.1 | 1.15 |
| 70000 | 10.6 | 14.5 | 1.38 |
| 100000 | 10.1 | 17.7 | 1.75 |
| 143000 | 9.9 | 23.9 | **2.40** |

What the numbers say:

- **Emergence.** `mlp_down_in` max |x| starts rising around steps 2000 to 3000 (about
  5, then 9, then 20). `qkv_in` kurtosis takes off between 5000 and 10000
  (2.7, 6.4, 16, 30). Roughly consistent with "around step 3000" in the literature.
- **Activations, not weights.** At the final step, for every hook `rel_err_a8` is
  essentially equal to `rel_err_w8a8`, while `rel_err_w8` stays at 0.004 to 0.009.
- **`mlp_down_in` is the culprit.** Worst layer is layer 4: relative error 0.63,
  max/median 36.7. The other three hooks stay below 0.10. Its kurtosis reaches 734
  (qkv_in: 126). So the plan's expectation that residual hooks dominate does not hold
  here; say so in the report.
- **A twist.** `qkv_in` kurtosis peaks around steps 30000 to 50000 and then falls, but
  the perplexity ratio keeps rising to the end. The late rise comes from `mlp_down_in`.
- **Odd detail.** Steps 0 and 1 give identical numbers. Plausible (learning-rate
  warm-up barely moves the model at first) but not verified.

---

## How to run everything yourself

```bash
uv sync --all-extras              # once
uv run pytest -q                  # 21 tests
uv run ruff check src tests       # lint
uv run oee mock                   # synthetic dataset
uv run oee serve                  # then open http://localhost:8000
                                  #   ?data=mock  or  ?data=pythia-14m
uv run oee pilot --model pythia-14m
uv run oee run --model pythia-14m --only quant --steps 1000 10000 143000
```

For 410M use Colab (GPU), as in step 8.

Git: commit on `dev/emergence-quant`, `git push`, and open a pull request to `main` with
`./scripts/merge_to_main.sh` at least weekly. Do not commit `LLMOutlierViewer.zip` or
`colabSetup.ipynb` (the notebook currently fails the linter).

---

## What is not done or not tested yet

- Real Track 1 data in the 410M dataset (per-channel stats, token view); the current
  one has placeholders.
- `run.py --only stats` and the default mode: need Track 1's `StatsCollector`,
  `TokenCollector`, probe set, `build_probe_text`.
- Track 1's placeholder `tokens.js` crashes on my partial datasets (empty triggers).
  Harmless for Views A and E.
- View A brush and View E brush: tested via state and screenshots, not by hand.
- No pull request to `main` yet. The `--only` flag was added to the shared `cli.py`,
  so mention it in the PR description.
- Report writing, dark/light polish, empty states (weeks 5 and 6).
- From the plan's Week 3: write down the sanity check against published findings,
  *including* that `mlp_down_in` is not tamer here.

---

## Glossary

- **Activation**: a number computed inside the network for a given input.
- **Channel**: one coordinate of an activation vector.
- **Outlier**: a channel far larger than the rest.
- **Hook**: a point where we read the input of a layer.
- **Quantization / INT8**: storing numbers as integers in -127..127 plus a scale.
- **Fake quantization**: rounding to the INT8 grid but keeping floats, to measure error.
- **Scale**: the multiplier that maps integer levels back to real values.
- **Calibration**: choosing activation scales once from separate text, then freezing.
- **Clipping**: values beyond the scale's range are cut to the maximum level.
- **a8 / w8 / w8a8**: quantize activations / weights / both.
- **Relative error**: size of the output change divided by the size of the output.
- **Kurtosis**: one number for how "spiky" a layer's channel sizes are (1 = uniform).
- **Perplexity**: how surprised the model is by real text (lower = better).
- **ppl_ratio**: quantized perplexity divided by normal perplexity.
- **Checkpoint**: a saved copy of the model at a given training step.
- **Collector**: a small object fed during a forward pass that accumulates a statistic.
- **Mock data**: synthetic data for building the front end before real data exists.
- **Partial dataset**: real quantization data with placeholder Track 1 files.
