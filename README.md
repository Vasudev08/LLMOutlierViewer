# Outlier Emergence Explorer

An interactive D3.js visualization of **when, where, and why activation outliers
emerge while a language model trains, and how much INT8 quantization damage they
cause.**

A few hidden dimensions inside trained transformers carry activations far
larger than everything else. With per-tensor INT8 quantization, one such
channel sets the scale for the whole tensor and crushes every other value into
a handful of integer levels. Using the public [Pythia](https://github.com/EleutherAI/pythia)
training checkpoints, this project shows

- **when** outlier channels appear during training (step),
- **where** they live (layer, channel),
- **what triggers** them (which tokens), and
- **how much** simulated W8A8 quantization error they cause,

in five linked views. Everything is forward passes over released checkpoints;
no training. The contribution is the linked exploration: prior work
(LLM.int8(), He et al. 2024, Nrusimha et al. 2024, and others) reports these
effects in static figures.

| View | Shows |
|---|---|
| A · Emergence overview | Heatmap of outlier severity (kurtosis) by step × layer, with the W8A8/FP perplexity ratio underneath |
| B · Channel × layer matrix | Per-channel max magnitude at one step; persistent residual outliers show up as stripes |
| C · Channel trajectory | One channel's magnitude across training, per layer |
| D · Token view | Probe text shaded by a channel's activation; which token types trigger it |
| E · Quantization impact | Outlier severity vs. local W8A8 error for every layer and hook |

How we work: [`CONTRIBUTING.md`](CONTRIBUTING.md)

---

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and a modern browser.

```bash
git clone git@github.com:Vasudev08/LLMOutlierViewer.git
cd LLMOutlierViewer

uv sync                      # numpy + dev tools only (enough for the frontend)
uv run oee mock              # write a synthetic dataset to visualization/data/mock/
uv run oee serve             # open http://localhost:8000
```

To run extraction on real checkpoints (needs PyTorch; a CUDA GPU with ~16 GB
is recommended):

```bash
uv sync --all-extras         # adds torch, transformers, datasets
uv run oee probe             # build the probe set          -> data/probe/
uv run oee pilot             # week-1 go/no-go on 3 steps   -> data/pilot/
uv run oee run               # all 26 checkpoints           -> visualization/data/pythia-410m/
uv run oee validate visualization/data/pythia-410m
```

Then open `http://localhost:8000/?data=pythia-410m`.
Use `--model pythia-14m` on any command for a seconds-long debugging run.

### Commands

| Command | What it does |
|---|---|
| `uv run oee mock` | Synthetic dataset in the real format (full 410M size) |
| `uv run oee validate [dir]` | Check a dataset against the data contract |
| `uv run oee serve [--port N]` | Serve `visualization/` locally |
| `uv run oee probe` | Build calibration + evaluation probe set |
| `uv run oee pilot` | Go/no-go statistics on 3 checkpoints |
| `uv run oee run` | Full extraction (resumable) |
| `uv run pytest` | Tests |
| `uv run ruff check . && uv run ruff format .` | Lint + format |

---

## Repository layout

```
src/llmoutlierviewer/     Python pipeline (package; CLI entry point `oee`)
tests/                    pytest
visualization/            D3 v7 app: index.html, js/ (shared), js/views/ (one file per view)
scripts/                  branch sync / merge helpers
data/                     local scratch: probe set, pilot output, HF cache (git-ignored)
```

## How the pieces fit

```
Pythia checkpoint ──► hooks.run_pass ──► Collectors (stats, tokens, quant error, ppl)
                                              │
                                              ▼
                         export.DatasetWriter ──► visualization/data/<dataset>/
                                                          │
                                                          ▼
                              loader.js ──► state.js ◄──► views A–E (D3)
```

The Python side and the browser only share the files in
`visualization/data/<dataset>/`. The mock dataset uses the same writer, so the
views work identically on mock and real data.

## Team and work split

| | Track 1 · Channels & Tokens | Track 2 · Emergence & Quantization |
|---|---|---|
| Branch | `dev/channels-tokens` | `dev/emergence-quant` |
| Backend | probe set, per-channel stats, token triggers | fake W8A8, local error, perplexity, pilot, full run |
| Views | B, C, D | A, E, app shell + controls |

Details are in each branch's `README.md`.

## Notes

- Quantization is **simulated** (fake quantization in FP32). It measures
  accuracy effects only, not speed.
- Channel indices are only comparable within one model/seed, and across layers
  only for the residual-stream hooks (`qkv_in`, `mlp_up_in`).
- Real datasets are git-ignored while in development. For the final
  submission, commit the final dataset (~60 MB) or attach it to a GitHub
  release.

## References

- Biderman et al. Pythia: A suite for analyzing large language models across training and scaling. ICML 2023.
- Dettmers et al. LLM.int8(): 8-bit matrix multiplication for transformers at scale. NeurIPS 2022.
- He et al. Understanding and minimising outlier features in transformer training. NeurIPS 2024.
- Nrusimha et al. Mitigating the impact of outlier channels for language model quantization with activation regularization. arXiv:2404.03605, 2024.
- Sun et al. Massive activations in large language models. COLM 2024.
- Xiao et al. SmoothQuant: Accurate and efficient post-training quantization for large language models. ICML 2023.

D3.js v7.9.0 is vendored under `visualization/vendor/` (ISC license).
