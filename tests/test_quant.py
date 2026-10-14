import pytest

torch = pytest.importorskip("torch")

from llmoutlierviewer.contract import HOOKS  # noqa: E402
from llmoutlierviewer.quant import (  # noqa: E402
    CalibrationCollector,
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
