# Data Contract (schema v1)

This file is the **interface between the Python pipeline and the browser**.
Both tracks code against it. The mock generator (`uv run oee mock`) and the
real pipeline (`uv run oee run`) must produce exactly this layout, and
`uv run oee validate <dir>` checks it.

**Changing the contract:** open a PR to `main` that updates this file,
`src/llmoutlierviewer/contract.py`, `export.py`/`validate.py`/`mock.py`, and
`visualization/js/loader.js` together. Bump `SCHEMA_VERSION`. Both partners review.

---

## Directory layout

One directory per dataset under `visualization/data/`:

```
visualization/data/<dataset>/        e.g. mock/, pythia-410m/
├── manifest.json
├── channel_stats_qkv_in.bin
├── channel_stats_attn_out_in.bin
├── channel_stats_mlp_up_in.bin
├── channel_stats_mlp_down_in.bin
├── probe_text.json
├── token_acts/step_<step>.bin        one per step, lazily loaded
└── triggers/step_<step>.json         one per step, lazily loaded
```

The frontend picks the dataset with `?data=<dataset>` (default `mock`).
`visualization/data/mock/` is committed; real datasets are git-ignored until
the final version (see README).

All binary files are **float32, little-endian, C order**, no header.

---

## Definitions

### Hook points

Inputs to the four linear layers of every GPT-NeoX block (forward pre-hooks).

| name | module (relative to `gpt_neox.layers[i]`) | channels | residual coords? |
|---|---|---|---|
| `qkv_in` | `attention.query_key_value` | d_model | yes (LN1 of residual) |
| `attn_out_in` | `attention.dense` | d_model | **no** (concatenated heads) |
| `mlp_up_in` | `mlp.dense_h_to_4h` | d_model | yes (LN2 of residual) |
| `mlp_down_in` | `mlp.dense_4h_to_h` | 4·d_model | **no** (MLP hidden units) |

"Residual coords" means channel *c* is the same coordinate in every layer
(both inputs are LayerNorm outputs of the shared residual stream). Only for
these hooks are cross-layer stripes (View B), per-channel trajectories across
layers (View C) and the token view (View D) meaningful. Channel *c* of
`attn_out_in` or `mlp_down_in` in layer 3 is unrelated to channel *c* in layer 7.

### Token sets

* **Probe set**: `N_calib + N_eval` sequences of `SEQ_LEN = 512` tokens,
  random windows from Pile documents, no BOS prepended.
* **Calibration split**: only used to set activation quantization scales.
* **Evaluation split**: everything else (statistics, errors, perplexity).
* **Display tokens**: the first `DISPLAY_LEN = 128` positions of the first
  `N_DISPLAY = 8` eval sequences, concatenated (1024 tokens). Their
  activations come from the normal full-length forward pass.

### Per-channel statistics (`stats` axis, in this order)

Computed over all eval tokens, in FP32, for every channel `c`:

| index | name | definition |
|---|---|---|
| 0 | `max_abs` | `max_t |x[t,c]|` |
| 1 | `rms` | `sqrt(mean_t x[t,c]^2)` |
| 2 | `max_abs_nopos0` | `max_t |x[t,c]|` over tokens with position ≥ 1 |

### Scalar summaries per (step, layer, hook)

| field | definition |
|---|---|
| `kurtosis` | `mean_c(rms^4) / mean_c(rms^2)^2` (He et al. 2024; 1 = uniform channels) |
| `max_abs` | `max_c max_abs[c]` |
| `max_over_median` | `max_c max_abs[c] / median_c max_abs[c]` |
| `n_above_6` | `#{c : max_abs[c] > 6}` (simplified LLM.int8() criterion) |
| `act_scale` | per-tensor activation scale = `max|x|` over calibration split / 127 |
| `rel_err_w8a8` | `‖Y_q − Y_fp‖_F / ‖Y_fp‖_F` over all eval tokens, W and x quantized |
| `rel_err_a8` | same, only x quantized |
| `rel_err_w8` | same, only W quantized |

Quantization is symmetric INT8 with levels in [−127, 127]:
`q(v, s) = clamp(round(v / s), −127, 127) · s`.
Weights: per-output-channel scale `max_j |W[o,j]| / 127`.
Activations: per-tensor scale `act_scale` (fixed from calibration; eval values
beyond it are clipped). Bias is added unquantized in both `Y_q` and `Y_fp`.
The Frobenius norms are accumulated as sums of squares across batches.

### Perplexity per step

`ppl = exp(mean NLL)` over all eval tokens predicting positions 1..511.
`ppl_fp`: unmodified model. `ppl_w8a8`: every block linear (all four hook
points, all layers) fake-quantized W8A8 with the calibrated scales; the
embedding and `embed_out` (LM head) stay FP. `ppl_ratio = ppl_w8a8 / ppl_fp`.

### Tracked channels

One list of residual-stream channel indices (max `N_TRACKED = 16`) used for
the token view, shared by `qkv_in` and `mlp_up_in`. Chosen **before** the full
run from the pilot checkpoints: rank channels by their peak `max_abs` over
(pilot step, layer, residual hook) and take the top `N_TRACKED`.

### Token categories (first match wins)

| category | rule |
|---|---|
| `pos0` | position 0 in its sequence |
| `newline` | decoded token contains `\n` |
| `punct` | decoded token, stripped, is non-empty and has no alphanumeric chars |
| `frequent` | token id among the 100 most frequent ids in the eval split |
| `other` | everything else |

---

## `manifest.json`

```jsonc
{
  "schema_version": 1,
  "dataset": "pythia-410m",
  "model": "EleutherAI/pythia-410m",
  "source": "extract",                  // or "mock"
  "steps": [0, 1, 2, 4, ..., 143000],   // ascending; the step axis everywhere
  "n_layers": 24,
  "d_model": 1024,
  "hooks": [
    {"name": "qkv_in", "module": "attention.query_key_value", "channels": 1024, "residual": true},
    {"name": "attn_out_in", "module": "attention.dense", "channels": 1024, "residual": false},
    {"name": "mlp_up_in", "module": "mlp.dense_h_to_4h", "channels": 1024, "residual": true},
    {"name": "mlp_down_in", "module": "mlp.dense_4h_to_h", "channels": 4096, "residual": false}
  ],
  "stats": ["max_abs", "rms", "max_abs_nopos0"],
  "channel_stats": {
    "files": {"qkv_in": "channel_stats_qkv_in.bin", "...": "..."},
    "layout": "[step][layer][stat][channel]"
  },
  "tracked_channels": [218, 7, 413, ...],
  "token_view": {
    "hooks": ["qkv_in", "mlp_up_in"],
    "n_tokens": 1024,
    "acts_pattern": "token_acts/step_{step}.bin",
    "acts_layout": "[layer][token_view_hook][tracked_channel][token]",
    "triggers_pattern": "triggers/step_{step}.json"
  },
  "categories": ["pos0", "newline", "punct", "frequent", "other"],
  "probe": {"n_calib": 64, "n_eval": 192, "seq_len": 512, "source": "NeelNanda/pile-10k"},
  "summaries": [                        // same order as "steps"
    {
      "step": 3000,
      "ppl_fp": 41.2, "ppl_w8a8": 44.9, "ppl_ratio": 1.09,
      "layers": [                       // index = layer
        {"qkv_in": {"kurtosis": 3.1, "max_abs": 21.0, "max_over_median": 12.4,
                    "n_above_6": 2, "act_scale": 0.17,
                    "rel_err_w8a8": 0.041, "rel_err_a8": 0.039, "rel_err_w8": 0.006},
         "attn_out_in": {...}, "mlp_up_in": {...}, "mlp_down_in": {...}}
      ]
    }
  ]
}
```

`ppl_*` and `rel_err_*` may be `null` if not yet computed (lets Track 1 export
statistics before Track 2's quantization is merged, and vice versa).

## `channel_stats_<hook>.bin`

`Float32Array` of length `n_steps × n_layers × n_stats × channels`.
Index: `((s * n_layers + l) * n_stats + k) * channels + c`, where `s` is the
**index** into `manifest.steps` (not the step number).

## `token_acts/step_<step>.bin`

`Float32Array` of length `n_layers × n_token_view_hooks × n_tracked × n_tokens`.
Index: `((l * n_hooks + h) * n_tracked + j) * n_tokens + t`, where `h` indexes
`token_view.hooks` and `j` indexes `tracked_channels`. Values are signed
activations (not absolute values).

## `triggers/step_<step>.json`

```jsonc
{
  "step": 3000,
  "hooks": {
    "qkv_in": [                         // index = layer
      {
        "218": {                        // tracked channel (string key)
          "top": [                      // top-k by |value| over the eval split, k ≤ 20
            {"id": 187, "text": "\n", "seq": 12, "pos": 40, "value": 23.1}
          ],
          "category_mean_abs": {"pos0": 30.2, "newline": 4.1, "punct": 3.3,
                                "frequent": 1.2, "other": 0.4}
        }
      }
    ],
    "mlp_up_in": [ ... ]
  }
}
```

## `probe_text.json`

```jsonc
{
  "display_len": 128,
  "sequences": [                        // N_DISPLAY display sequences
    {"seq": 0,                          // eval-split sequence index
     "ids": [510, 5798, ...],
     "tokens": ["The", " cat", ...],    // decoded individually
     "categories": ["pos0", "other", ...]}
  ]
}
```

Token `t` of `token_acts` is sequence `t // display_len`, position `t % display_len`.
