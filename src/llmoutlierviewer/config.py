"""Models and checkpoint schedule shared by the pilot and the full run."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    key: str
    repo_id: str
    n_layers: int
    d_model: int


MODELS: dict[str, ModelSpec] = {
    m.key: m
    for m in (
        ModelSpec("pythia-14m", "EleutherAI/pythia-14m", 6, 128),  # smoke tests only
        ModelSpec("pythia-160m", "EleutherAI/pythia-160m", 12, 768),
        ModelSpec("pythia-410m", "EleutherAI/pythia-410m", 24, 1024),
        ModelSpec("pythia-1b", "EleutherAI/pythia-1b", 16, 2048),
        ModelSpec("pythia-1.4b", "EleutherAI/pythia-1.4b", 24, 2048),
    )
}

DEFAULT_MODEL = "pythia-410m"

# All 154 public checkpoints: 0, 1, 2, 4, ..., 512, then every 1000 to 143000.
ALL_STEPS: tuple[int, ...] = (0, *(2**i for i in range(10)), *range(1000, 143001, 1000))

EARLY_STEPS = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
DENSE_STEPS = (1000, 2000, 3000, 4000, 5000, 6000, 8000, 10000)
SPARSE_STEPS = (15000, 20000, 30000, 50000, 70000, 100000, 143000)
STEPS: tuple[int, ...] = EARLY_STEPS + DENSE_STEPS + SPARSE_STEPS

PILOT_STEPS = (1000, 10000, 143000)

assert set(STEPS) <= set(ALL_STEPS)


def revision(step: int) -> str:
    """Hugging Face revision name for a Pythia checkpoint."""
    return f"step{step}"
