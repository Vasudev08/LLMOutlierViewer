"""[Track 2] Simulated W8A8 quantization.

Spec (the per-layer errors and perplexity in manifest.json; see contract.py):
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

from contextlib import contextmanager
from typing import Any

from .hooks import Collector, iter_hook_modules

QMAX = 127  # symmetric INT8 uses levels -127..127 (not -128)
_TINY = 1e-12  # keeps an all-zero tensor/row from producing 0/0


def quantize(v, scale):
    """Fake-quantize `v`: clamp(round(v / scale), -127, 127) * scale.

    `scale` is a float or a tensor broadcastable against `v` (e.g. [out, 1] for
    per-output-channel weight scales).
    """
    import torch

    scale = torch.as_tensor(scale, dtype=v.dtype, device=v.device).clamp_min(_TINY)
    return torch.clamp(torch.round(v / scale), -QMAX, QMAX) * scale


def weight_scales(weight):
    """Per-output-channel scales max_j |W[o, j]| / 127, shape [out, 1]."""
    return weight.abs().amax(dim=1, keepdim=True) / QMAX


def quantize_weight(weight):
    return quantize(weight, weight_scales(weight))


class CalibrationCollector(Collector):
    """Running max|x| per (layer, hook) over the calibration split."""

    def __init__(self) -> None:
        self._max: dict[tuple[int, str], float] = {}

    def observe(self, layer, hook, module, x) -> None:
        key = (layer, hook.name)
        self._max[key] = max(self._max.get(key, 0.0), float(x.abs().max()))

    def result(self) -> dict[tuple[int, str], float]:
        """{(layer, hook_name): act_scale}"""
        return {k: m / QMAX for k, m in self._max.items()}


class QuantErrorCollector(Collector):
    """Relative output error of each hooked linear layer under a8 / w8 / w8a8.

    For every (layer, hook) and batch: y_fp = F.linear(x, W, b) and the three variants
    (q(x) with W, x with q(W), q(x) with q(W)); bias stays unquantized. Accumulates
    sum ||y - y_fp||^2 and sum ||y_fp||^2 in float64 across batches. Activation scales are
    the fixed calibration scales; eval values beyond them are clipped.
    """

    VARIANTS = ("w8a8", "a8", "w8")

    def __init__(self, act_scales: dict[tuple[int, str], float]) -> None:
        self.act_scales = act_scales
        self._wq: dict[int, Any] = {}  # id(module) -> q(W), valid for this pass only
        self._err: dict[tuple[int, str], dict[str, float]] = {}
        self._ref: dict[tuple[int, str], float] = {}

    def observe(self, layer, hook, module, x) -> None:
        import torch.nn.functional as F

        key = (layer, hook.name)
        w, b = module.weight, module.bias
        wq = self._wq.get(id(module))
        if wq is None:
            wq = self._wq[id(module)] = quantize_weight(w)
        xq = quantize(x, self.act_scales[key])

        y_fp = F.linear(x, w, b)
        outputs = {"w8a8": F.linear(xq, wq, b), "a8": F.linear(xq, w, b), "w8": F.linear(x, wq, b)}
        errs = self._err.setdefault(key, dict.fromkeys(self.VARIANTS, 0.0))
        for name, y in outputs.items():
            errs[name] += float((y - y_fp).double().pow(2).sum())
        self._ref[key] = self._ref.get(key, 0.0) + float(y_fp.double().pow(2).sum())

    def result(self) -> dict[tuple[int, str], dict[str, float]]:
        out = {}
        for key, errs in self._err.items():
            ref = max(self._ref[key], _TINY)
            out[key] = {f"rel_err_{name}": (e / ref) ** 0.5 for name, e in errs.items()}
        return out


@contextmanager
def fake_quantize_model(model, act_scales):
    """Run every hooked linear in W8A8: weights become q(W), inputs are quantized by a pre-hook.

    The original weights are restored in a `finally` block, so later passes never see
    quantized weights, even if the body raises. Embeddings and the LM head stay FP.
    """
    import torch

    originals: list[tuple[Any, Any]] = []
    handles = []

    def make_pre_hook(scale):
        def pre_hook(module, args):
            return (quantize(args[0], scale), *args[1:])

        return pre_hook

    try:
        with torch.no_grad():
            for layer, hook, module in iter_hook_modules(model):
                originals.append((module, module.weight.detach().clone()))
                module.weight.copy_(quantize_weight(module.weight))
                handles.append(
                    module.register_forward_pre_hook(make_pre_hook(act_scales[(layer, hook.name)]))
                )
        yield model
    finally:
        for h in handles:
            h.remove()
        with torch.no_grad():
            for module, w in originals:
                module.weight.copy_(w)
