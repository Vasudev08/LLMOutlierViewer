import numpy as np
import pytest

from llmoutlierviewer import contract as C
from llmoutlierviewer.export import summarize_channels
from llmoutlierviewer.stats import StatsCollector

torch = pytest.importorskip("torch")

N_LAYERS, D_MODEL, SEQ = 3, 16, 10


def feed(collector, batches):
    """Send every batch to every (layer, hook), the way hooks.run_pass would."""
    for x in batches:
        for layer in range(N_LAYERS):
            for hook in C.HOOKS:
                collector.observe(layer, hook, None, x[hook.name][layer])


def random_batches(n_batches, batch_size, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n_batches):
        out.append(
            {
                h.name: [
                    torch.randn(batch_size, SEQ, h.width_mult * D_MODEL, generator=g) * 2
                    for _ in range(N_LAYERS)
                ]
                for h in C.HOOKS
            }
        )
    return out


def test_matches_numpy_over_batches():
    batches = random_batches(n_batches=3, batch_size=4)
    sc = StatsCollector(N_LAYERS, D_MODEL)
    feed(sc, batches)
    res = sc.result()

    for hook in C.HOOKS:
        assert res[hook.name].shape == (N_LAYERS, len(C.STATS), hook.width_mult * D_MODEL)
        assert res[hook.name].dtype == np.float32
        for layer in range(N_LAYERS):
            x = np.concatenate([b[hook.name][layer].numpy() for b in batches])  # [N, SEQ, C]
            flat = x.reshape(-1, x.shape[-1]).astype(np.float64)
            got = res[hook.name][layer]
            np.testing.assert_allclose(got[C.STATS.index("max_abs")], np.abs(flat).max(0))
            np.testing.assert_allclose(
                got[C.STATS.index("rms")], np.sqrt((flat**2).mean(0)), rtol=1e-6
            )
            np.testing.assert_allclose(
                got[C.STATS.index("max_abs_nopos0")], np.abs(x[:, 1:]).max((0, 1))
            )


def test_position_zero_only_counts_toward_max_abs():
    batches = random_batches(n_batches=2, batch_size=2)
    batches[1]["qkv_in"][1][0, 0, 5] = -500.0  # huge value at position 0
    batches[0]["qkv_in"][1][1, 7, 9] = 80.0  # large value mid-sequence
    sc = StatsCollector(N_LAYERS, D_MODEL)
    feed(sc, batches)
    stats = sc.result()["qkv_in"][1]

    max_abs = stats[C.STATS.index("max_abs")]
    nopos0 = stats[C.STATS.index("max_abs_nopos0")]
    assert max_abs[5] == 500.0
    assert nopos0[5] < 20  # the position-0 spike is excluded
    assert max_abs[9] == nopos0[9] == 80.0  # a mid-sequence spike counts in both


def test_outlier_channel_shows_in_summaries():
    batches = random_batches(n_batches=2, batch_size=4)
    for b in batches:
        b["mlp_up_in"][2][:, :, 3] *= 40  # one channel 40x larger everywhere
    sc = StatsCollector(N_LAYERS, D_MODEL)
    feed(sc, batches)
    stats = sc.result()["mlp_up_in"]

    outlier = summarize_channels(stats[2, 0], stats[2, 1])
    normal = summarize_channels(stats[0, 0], stats[0, 1])
    assert outlier["n_above_6"] >= 1 and outlier["kurtosis"] > 5 * normal["kurtosis"]
    assert int(np.argmax(stats[2, C.STATS.index("rms")])) == 3


def test_single_token_sequences_have_zero_nopos0():
    sc = StatsCollector(1, D_MODEL)
    for hook in C.HOOKS:
        sc.observe(0, hook, None, torch.full((2, 1, hook.width_mult * D_MODEL), 3.0))
    stats = sc.result()["qkv_in"][0]
    assert np.all(stats[C.STATS.index("max_abs")] == 3.0)
    assert np.all(stats[C.STATS.index("max_abs_nopos0")] == 0.0)


def test_missing_layer_is_an_error():
    sc = StatsCollector(2, D_MODEL)
    for hook in C.HOOKS:
        sc.observe(0, hook, None, torch.ones(1, SEQ, hook.width_mult * D_MODEL))
    with pytest.raises(ValueError, match="layer 1"):
        sc.result()
