import numpy as np
import pytest

torch = pytest.importorskip("torch")

from llmoutlierviewer.contract import HOOKS  # noqa: E402
from llmoutlierviewer.hooks import run_pass  # noqa: E402
from llmoutlierviewer.perplexity import PerplexityCollector  # noqa: E402
from llmoutlierviewer.quant import (  # noqa: E402
    CalibrationCollector,
    QuantErrorCollector,
    fake_quantize_model,
    quantize,
    quantize_weight,
    weight_scales,
)


def test_round_trip_error_within_half_step():
    torch.manual_seed(0)
    scale = 0.05
    v = (torch.rand(10_000) * 2 - 1) * scale * 127  # strictly inside the clip range
    assert (quantize(v, scale) - v).abs().max() <= scale / 2 + 1e-6


def test_clips_beyond_range_and_is_symmetric():
    scale = 0.1
    out = quantize(torch.tensor([100.0, -100.0, 12.7, -12.7]), scale)
    assert torch.allclose(out, torch.tensor([12.7, -12.7, 12.7, -12.7]))  # 127 * 0.1


def test_levels_are_integer_multiples_of_scale():
    v = torch.randn(1000)
    scale = 0.03
    levels = quantize(v, scale) / scale
    assert torch.allclose(levels, levels.round(), atol=1e-4)
    assert levels.abs().max() <= 127


def test_weight_scales_per_output_channel():
    w = torch.tensor([[1.0, -2.0, 0.5], [0.0, 0.0, 0.0], [127.0, 3.0, -1.0]])
    s = weight_scales(w)
    assert s.shape == (3, 1)
    assert torch.allclose(s.squeeze(), torch.tensor([2 / 127, 0.0, 1.0]))
    wq = quantize_weight(w)
    assert torch.isfinite(wq).all()
    assert torch.equal(wq[1], torch.zeros(3))  # all-zero row stays zero, no NaN
    # the max-magnitude entry of each row is represented exactly
    assert torch.allclose(wq[0, 1], w[0, 1]) and torch.allclose(wq[2, 0], w[2, 0])


def test_calibration_collector_tracks_running_max():
    cal = CalibrationCollector()
    h = HOOKS[0]
    cal.observe(0, h, None, torch.tensor([[1.0, -3.0]]))
    cal.observe(0, h, None, torch.tensor([[2.0, 0.5]]))
    cal.observe(1, h, None, torch.tensor([[-12.7, 0.0]]))
    res = cal.result()
    assert res[(0, h.name)] == pytest.approx(3.0 / 127)
    assert res[(1, h.name)] == pytest.approx(12.7 / 127)


def _np_quant(v, s):
    return np.clip(np.round(v / s), -127, 127) * s


def test_quant_error_collector_matches_numpy():
    torch.manual_seed(0)
    hook = HOOKS[0]
    lin = torch.nn.Linear(32, 16)
    xs = [torch.randn(2, 8, 32) for _ in range(2)]
    xs[0][..., 5] *= 40  # an outlier channel, so a8 clips and loses precision
    scale = float(xs[0].abs().max()) / 127 * 0.8  # slightly small: forces clipping

    col = QuantErrorCollector({(3, hook.name): scale})
    with torch.no_grad():  # run_pass always calls collectors under no_grad
        for x in xs:
            col.observe(3, hook, lin, x)
    got = col.result()[(3, hook.name)]

    W, b = lin.weight.detach().double().numpy(), lin.bias.detach().double().numpy()
    Wq = _np_quant(W, np.abs(W).max(axis=1, keepdims=True) / 127)
    X = np.concatenate([x.double().numpy().reshape(-1, 32) for x in xs])
    Xq = _np_quant(X, scale)
    y = X @ W.T + b
    ref = {
        "rel_err_w8a8": Xq @ Wq.T + b,
        "rel_err_a8": Xq @ W.T + b,
        "rel_err_w8": X @ Wq.T + b,
    }
    for name, yq in ref.items():
        expected = np.linalg.norm(yq - y) / np.linalg.norm(y)
        assert got[name] == pytest.approx(expected, rel=1e-3), name
    assert got["rel_err_a8"] > got["rel_err_w8"]  # the outlier makes activations the bottleneck


def _tiny_model():
    pytest.importorskip("transformers")
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

    torch.manual_seed(0)
    cfg = GPTNeoXConfig(
        vocab_size=100,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
    )
    return GPTNeoXForCausalLM(cfg).eval()


def _scales(model, ids):
    cal = CalibrationCollector()
    run_pass(model, ids, [cal], batch_size=2)
    return cal.result()


def _ppl(model, ids):
    c = PerplexityCollector()
    run_pass(model, ids, [c], batch_size=2)
    return c.result()


def test_fake_quantize_model_restores_weights_and_ppl():
    model = _tiny_model()
    ids = np.random.default_rng(0).integers(0, 100, size=(4, 32))
    scales = _scales(model, ids)
    before = {k: v.clone() for k, v in model.state_dict().items()}

    ppl_fp = _ppl(model, ids)
    with fake_quantize_model(model, scales):
        ppl_q = _ppl(model, ids)
        w = model.gpt_neox.layers[0].attention.dense.weight
        levels = w / (w.abs().amax(dim=1, keepdim=True) / 127)
        assert torch.allclose(levels, levels.round(), atol=1e-3)  # weights are on the INT8 grid
    assert ppl_q != pytest.approx(ppl_fp, rel=1e-9)  # quantization changed the model's output
    assert _ppl(model, ids) == pytest.approx(ppl_fp, rel=1e-9)  # and exiting restored it
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())


def test_fake_quantize_model_restores_on_error():
    model = _tiny_model()
    ids = np.random.default_rng(0).integers(0, 100, size=(2, 16))
    scales = _scales(model, ids)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    with pytest.raises(RuntimeError), fake_quantize_model(model, scales):
        raise RuntimeError("boom")
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
