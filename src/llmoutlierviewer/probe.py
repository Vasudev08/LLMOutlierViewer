"""[Track 1] Build the probe set: calibration + evaluation splits.

Spec (docs/data_contract.md, "Token sets"):
  * Source: NeelNanda/pile-10k (in-distribution for Pythia). Fallback: WikiText-103.
  * Tokenize with the Pythia tokenizer (identical for all Pythia sizes/steps). No BOS.
  * N_CALIB + N_EVAL windows of SEQ_LEN tokens. Take at most one window per document,
    starting at a random offset, so position 0 is an arbitrary token (not always a
    document start). This separates position effects from token effects.
  * Make sure common tokens (newline, ",", " the") appear both at position 0 and later
    in some sequences (check and report counts).
  * The first N_DISPLAY eval sequences become the token-view text: prefer readable prose
    (skip windows that are mostly code/markup/numbers).
  * Save with probe_io.save_probe(). Fixed seed; record the seed + source in the manifest.
"""

from __future__ import annotations

from .probe_io import ProbeSet


def build_probe_set(model_key: str, seed: int = 0) -> ProbeSet:
    raise NotImplementedError("Track 1: build the probe set")
