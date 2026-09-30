import json

import numpy as np

from llmoutlierviewer import config
from llmoutlierviewer import contract as C
from llmoutlierviewer.export import summarize_channels
from llmoutlierviewer.mock import generate
from llmoutlierviewer.validate import validate


def test_steps_schedule():
    assert len(config.ALL_STEPS) == 154
    assert list(config.STEPS) == sorted(config.STEPS)


def test_mock_is_valid(tmp_path):
    out = generate(tmp_path / "mock", n_layers=4, d_model=64, steps=(0, 1000, 143000))
    assert validate(out) == []
    m = json.loads((out / "manifest.json").read_text())
    assert m["source"] == "mock"
    assert len(m["summaries"]) == 3


def test_validate_catches_truncated_file(tmp_path):
    out = generate(tmp_path / "mock", n_layers=2, d_model=32, steps=(0, 1000))
    f = out / C.channel_stats_file("qkv_in")
    f.write_bytes(f.read_bytes()[:-4])
    assert any("channel_stats_qkv_in" in e for e in validate(out))


def test_summaries():
    rms = np.ones(100)
    max_abs = np.full(100, 4.0)
    s = summarize_channels(max_abs, rms)
    assert s["kurtosis"] == 1.0 and s["n_above_6"] == 0 and s["max_over_median"] == 1.0
    max_abs[3], rms[3] = 60.0, 10.0
    s = summarize_channels(max_abs, rms)
    assert s["kurtosis"] > 20 and s["n_above_6"] == 1 and s["max_over_median"] == 15.0


def test_token_category():
    freq = {5}
    assert C.token_category("x", 0, 5, freq) == "pos0"
    assert C.token_category("\n\n", 3, 1, freq) == "newline"
    assert C.token_category(" ,", 3, 1, freq) == "punct"
    assert C.token_category(" the", 3, 5, freq) == "frequent"
    assert C.token_category(" cat", 3, 9, freq) == "other"
