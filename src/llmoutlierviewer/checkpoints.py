"""Download, load, and clean up Pythia checkpoints (one revision at a time)."""

from __future__ import annotations

import gc
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from . import config
from .contract import LOCAL_DATA_DIR

HF_CACHE = LOCAL_DATA_DIR / "hf_cache"


def default_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def load_tokenizer(model_key: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(config.MODELS[model_key].repo_id, cache_dir=HF_CACHE)


@contextmanager
def checkpoint(
    model_key: str,
    step: int,
    device: str | None = None,
    keep: bool = False,
    cache_dir: Path = HF_CACHE,
) -> Iterator:
    """Yield the model at `step` in FP32 eval mode; delete its files afterwards unless `keep`.

    Pythia checkpoints are stored in FP16 on the Hub; we upcast to FP32 so that large
    activations never overflow and all statistics are computed in FP32.
    """
    import torch
    from huggingface_hub import list_repo_files, scan_cache_dir, snapshot_download
    from transformers import GPTNeoXForCausalLM

    spec = config.MODELS[model_key]
    device = device or default_device()
    rev = config.revision(step)
    files = list_repo_files(spec.repo_id, revision=rev)
    weights = "*.safetensors" if any(f.endswith(".safetensors") for f in files) else "*.bin"
    path = Path(
        snapshot_download(
            spec.repo_id,
            revision=rev,
            cache_dir=cache_dir,
            allow_patterns=["*.json", weights],
        )
    )
    model = GPTNeoXForCausalLM.from_pretrained(path, dtype=torch.float32).to(device).eval()
    assert model.config.num_hidden_layers == spec.n_layers
    assert model.config.hidden_size == spec.d_model
    try:
        yield model
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if not keep:
            commit = path.name  # .../snapshots/<commit hash>
            scan_cache_dir(cache_dir).delete_revisions(commit).execute()
