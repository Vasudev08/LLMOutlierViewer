"""[Track 2] Simulated W8A8 quantization.

Spec (docs/data_contract.md, "Scalar summaries" and "Perplexity"):
  * quantize(v, scale): symmetric INT8, clamp(round(v / s), -127, 127) * s
  * weight scales: per output channel, max_j |W[o, j]| / 127
  * CalibrationCollector (calib split): per (layer, hook) running max|x|
    -> act_scale = max / 127
  * QuantErrorCollector (eval split, same pass as Track 1's collectors): for each
    (layer, hook) compute y_fp = F.linear(x, W, b) and the three variants
        a8:   F.linear(q(x, s_x), W,    b)
        w8:   F.linear(x,          q(W), b)
        w8a8: F.linear(q(x, s_x), q(W), b)
    and accumulate sum ||y - y_fp||^2 and sum ||y_fp||^2 (float64). Quantized weights
    can be computed once per module and cached for the pass.
    result() -> {(layer, hook): {"rel_err_w8a8":..., "rel_err_a8":..., "rel_err_w8":...}}
  * fake_quantize_model(model, act_scales): context manager that makes every hooked
    linear run W8A8 (swap weights for q(W), pre-hook that returns q(x)); restores the
    original weights on exit. Used by perplexity.py.
"""

from __future__ import annotations

from .hooks import Collector


def quantize(v, scale):
    raise NotImplementedError


class CalibrationCollector(Collector):
    def observe(self, layer, hook, module, x) -> None:
        raise NotImplementedError

    def result(self) -> dict[tuple[int, str], float]:
        """{(layer, hook_name): act_scale}"""
        raise NotImplementedError


class QuantErrorCollector(Collector):
    def __init__(self, act_scales: dict[tuple[int, str], float]) -> None:
        self.act_scales = act_scales

    def observe(self, layer, hook, module, x) -> None:
        raise NotImplementedError

    def result(self) -> dict[tuple[int, str], dict[str, float]]:
        raise NotImplementedError


def fake_quantize_model(model, act_scales):
    raise NotImplementedError
