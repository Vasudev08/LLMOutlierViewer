"""On-disk format of the probe set (built by probe.py, read by every pass).

data/probe/probe.npz
    input_ids : int32 [n_seqs, SEQ_LEN]   token ids, no BOS prepended
    split     : int8  [n_seqs]            0 = calibration, 1 = evaluation
    doc_index : int32 [n_seqs]            source document index (provenance)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .contract import LOCAL_DATA_DIR

PROBE_PATH = LOCAL_DATA_DIR / "probe" / "probe.npz"
CALIB, EVAL = 0, 1


@dataclass
class ProbeSet:
    input_ids: np.ndarray
    split: np.ndarray
    doc_index: np.ndarray

    @property
    def calib(self) -> np.ndarray:
        return self.input_ids[self.split == CALIB]

    @property
    def eval(self) -> np.ndarray:
        """Evaluation sequences. Eval-split sequence index `i` means row `i` of this array."""
        return self.input_ids[self.split == EVAL]


def save_probe(probe: ProbeSet, path: Path = PROBE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        input_ids=probe.input_ids.astype(np.int32),
        split=probe.split.astype(np.int8),
        doc_index=probe.doc_index.astype(np.int32),
    )


def load_probe(path: Path = PROBE_PATH) -> ProbeSet:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Build it with `uv run oee probe`.")
    z = np.load(path)
    return ProbeSet(z["input_ids"], z["split"], z["doc_index"])
