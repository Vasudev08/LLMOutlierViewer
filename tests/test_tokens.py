import numpy as np
import pytest

from llmoutlierviewer import contract as C
from llmoutlierviewer.hooks import Batch
from llmoutlierviewer.tokens import TokenCollector, build_probe_text, frequent_token_ids

torch = pytest.importorskip("torch")

VOCAB = ["\n", ",", " the", " cat", " dog", ".", " ran", " a", "!", " sat"]
N_LAYERS, D_MODEL, N_DISPLAY, DISPLAY_LEN, TOP_K = 2, 6, 2, 5, 4
TRACKED = [4, 1]


class FakeTokenizer:
    def __len__(self):
        return len(VOCAB)

    def batch_decode(self, seqs):
        return ["".join(VOCAB[i] for i in s) for s in seqs]


def make_data(n_seqs=5, seq_len=8, seed=0):
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, len(VOCAB), size=(n_seqs, seq_len))
    acts = {
        (layer, h.name): rng.normal(size=(n_seqs, seq_len, h.width_mult * D_MODEL)).astype(
            np.float32
        )
        for layer in range(N_LAYERS)
        for h in C.HOOKS
    }
    return ids, acts


def run_collector(ids, acts, frequent, batch_size=3):
    tc = TokenCollector(N_LAYERS, TRACKED, FakeTokenizer(), frequent, N_DISPLAY, DISPLAY_LEN, TOP_K)
    for start in range(0, len(ids), batch_size):  # last batch is smaller
        rows = np.arange(start, min(start + batch_size, len(ids)))
        tc.begin_batch(Batch(torch.as_tensor(ids[rows]), rows, start))
        for layer in range(N_LAYERS):
            for hook in C.HOOKS:
                tc.observe(layer, hook, None, torch.as_tensor(acts[(layer, hook.name)][rows]))
    return tc.result()


def test_frequent_token_ids_breaks_ties_by_lower_id():
    ids = np.array([[5, 5, 5, 2, 2, 7, 7, 1]])
    assert frequent_token_ids(ids, 1) == {5}
    assert frequent_token_ids(ids, 2) == {5, 2}  # 2 and 7 tie; lower id wins
    assert frequent_token_ids(ids, 10) == {1, 2, 5, 7}


def test_build_probe_text():
    ids = np.array([[3, 0, 1, 2, 4, 9], [0, 3, 5, 7, 2, 6], [1, 1, 1, 1, 1, 1]])
    seqs = build_probe_text(ids, FakeTokenizer(), {2}, n_display=2, display_len=5)
    assert [s["seq"] for s in seqs] == [0, 1]
    assert seqs[0]["tokens"] == [" cat", "\n", ",", " the", " dog"]
    assert seqs[0]["categories"] == ["pos0", "newline", "punct", "frequent", "other"]
    assert seqs[1]["categories"][0] == "pos0"  # position 0 wins over newline


def test_token_acts_are_display_tokens_of_tracked_residual_channels():
    ids, acts = make_data()
    token_acts, _ = run_collector(ids, acts, frequent={2})
    assert token_acts.shape == C.token_acts_shape(N_LAYERS, len(TRACKED), N_DISPLAY * DISPLAY_LEN)
    for layer in range(N_LAYERS):
        for h, hook in enumerate(C.TOKEN_VIEW_HOOKS):
            x = acts[(layer, hook)]
            want = x[:N_DISPLAY, :DISPLAY_LEN][..., TRACKED]  # [seq, pos, tracked]
            want = want.transpose(2, 0, 1).reshape(len(TRACKED), -1)  # [tracked, seq*pos]
            np.testing.assert_array_equal(token_acts[layer, h], want)


def test_triggers_match_brute_force():
    ids, acts = make_data(n_seqs=7, seq_len=8, seed=3)
    frequent = {2, 7}
    _, triggers = run_collector(ids, acts, frequent)

    assert set(triggers) == set(C.TOKEN_VIEW_HOOKS)
    cats = np.array(
        [[C.token_category(VOCAB[i], pos, i, frequent) for pos, i in enumerate(row)] for row in ids]
    )
    for hook in C.TOKEN_VIEW_HOOKS:
        assert len(triggers[hook]) == N_LAYERS
        for layer in range(N_LAYERS):
            x = acts[(layer, hook)]
            for channel in TRACKED:
                got = triggers[hook][layer][str(channel)]
                vals = x[..., channel]

                order = np.argsort(-np.abs(vals), axis=None)[:TOP_K]
                seqs, poss = np.unravel_index(order, vals.shape)
                want_top = [
                    (int(s), int(p), float(vals[s, p])) for s, p in zip(seqs, poss, strict=True)
                ]
                got_top = [(t["seq"], t["pos"], t["value"]) for t in got["top"]]
                assert [(s, p) for s, p, _ in got_top] == [(s, p) for s, p, _ in want_top]
                np.testing.assert_allclose([v for *_, v in got_top], [v for *_, v in want_top])
                for t in got["top"]:
                    assert t["id"] == ids[t["seq"], t["pos"]]
                    assert t["text"] == VOCAB[t["id"]]

                for cat in C.CATEGORIES:
                    mask = cats == cat
                    want = float(np.abs(vals[mask]).mean()) if mask.any() else 0.0
                    assert got["category_mean_abs"][cat] == pytest.approx(want, rel=1e-6)


def test_non_residual_hooks_are_ignored():
    ids, acts = make_data()
    for layer in range(N_LAYERS):
        acts[(layer, "attn_out_in")][:] = 1e6
        acts[(layer, "mlp_down_in")][:] = 1e6
    token_acts, triggers = run_collector(ids, acts, frequent=set())
    assert np.abs(token_acts).max() < 100
    assert all(abs(t["value"]) < 100 for t in triggers["qkv_in"][0]["4"]["top"])


def test_result_before_any_batch_is_an_error():
    tc = TokenCollector(N_LAYERS, TRACKED, FakeTokenizer(), set(), N_DISPLAY, DISPLAY_LEN, TOP_K)
    with pytest.raises(ValueError, match="no batches"):
        tc.result()
