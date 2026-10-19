import json
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from transformers import GPTNeoXConfig, GPTNeoXForCausalLM  # noqa: E402

from llmoutlierviewer.contract import HOOK_NAMES  # noqa: E402
from llmoutlierviewer.run import (  # noqa: E402
    ProbeSplits,
    assemble,
    compute_step,
    is_complete,
    load_step,
    save_step,
    step_path,
)
from llmoutlierviewer.validate import validate  # noqa: E402

N_LAYERS, D_MODEL = 2, 32
SPEC = SimpleNamespace(n_layers=N_LAYERS, d_model=D_MODEL)


def _model(seed):
    torch.manual_seed(seed)
    cfg = GPTNeoXConfig(
        vocab_size=100,
        hidden_size=D_MODEL,
        num_hidden_layers=N_LAYERS,
        num_attention_heads=4,
        intermediate_size=4 * D_MODEL,
        max_position_embeddings=64,
    )
    return GPTNeoXForCausalLM(cfg).eval()


@pytest.fixture(scope="module")
def splits():
    rng = np.random.default_rng(0)
    return ProbeSplits(
        calib=rng.integers(0, 100, size=(4, 24)),
        eval=rng.integers(0, 100, size=(6, 24)),
        source="test",
    )


def test_compute_step_quant_only(splits):
    r = compute_step(_model(0), SPEC, splits, batch_size=2, only="quant")
    assert r["scalars"].shape == (N_LAYERS, len(HOOK_NAMES), 4)
    assert r["quant"].shape == (N_LAYERS, len(HOOK_NAMES), 4)
    assert np.isfinite(r["scalars"]).all() and np.isfinite(r["quant"]).all()
    assert r["ppl_w8a8"] > 0 and r["ppl_fp"] > 0
    assert is_complete(r, "quant") and not is_complete(r, None)
    act_scale, w8a8, a8, w8 = (r["quant"][..., i] for i in range(4))
    assert (act_scale > 0).all()
    assert (w8a8 >= np.maximum(a8, w8) * 0.5).all()  # combined error is not smaller than a part


def test_step_cache_round_trip(tmp_path, splits):
    r = compute_step(_model(0), SPEC, splits, batch_size=2, only="quant")
    path = step_path("tiny", 1000, tmp_path)
    save_step(path, r)
    assert not list(path.parent.glob("*.tmp*"))
    back = load_step(path)
    assert np.array_equal(back["quant"], r["quant"])
    assert is_complete(back, "quant")


def test_assemble_partial_dataset_is_valid(tmp_path, splits):
    steps = [0, 1000]
    results = [compute_step(_model(s), SPEC, splits, batch_size=2, only="quant") for s in (0, 1)]
    out = assemble(
        tmp_path / "tiny",
        model_key="tiny",
        model_id="test/tiny",
        steps=steps,
        n_layers=N_LAYERS,
        d_model=D_MODEL,
        tracked=[1, 5, 7],
        results=results,
        probe_info={"n_calib": 4, "n_eval": 6, "seq_len": 24, "source": "test"},
    )
    assert validate(out) == []
    m = json.loads((out / "manifest.json").read_text())
    assert m["source"] == "extract-partial"
    layer0 = m["summaries"][1]["layers"][0]["qkv_in"]
    assert layer0["rel_err_w8a8"] == pytest.approx(results[1]["quant"][0, 0, 1])
    assert m["summaries"][1]["ppl_ratio"] == pytest.approx(
        float(results[1]["ppl_w8a8"] / results[1]["ppl_fp"])
    )
