import numpy as np
import pytest

from llmoutlierviewer.contract import HOOK_NAMES
from llmoutlierviewer.pilot import choose_tracked, kurtosis


def test_kurtosis_uniform_channels_is_one():
    assert kurtosis(np.full((3, 64), 2.5)) == pytest.approx([1.0, 1.0, 1.0])


def test_kurtosis_grows_with_one_outlier_channel():
    rms = np.ones((1, 100))
    rms[0, 7] = 50.0
    k = kurtosis(rms)[0]
    r2 = rms[0] ** 2
    assert k == pytest.approx((r2**2).mean() / r2.mean() ** 2)
    assert k > 10


def test_choose_tracked_ranks_residual_hooks_only():
    def step(peak_channel, peak, non_res_channel=None):
        d = {h: np.ones((2, 16), np.float32) for h in HOOK_NAMES}
        d["qkv_in"][1, peak_channel] = peak
        if non_res_channel is not None:
            d["mlp_down_in"][0, non_res_channel] = 1000.0  # not residual: must be ignored
        return d

    tracked = choose_tracked([step(3, 20.0), step(9, 50.0, non_res_channel=5)], n=2)
    assert tracked == [9, 3]
