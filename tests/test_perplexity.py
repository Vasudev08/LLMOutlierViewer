import math
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from llmoutlierviewer.hooks import Batch  # noqa: E402
from llmoutlierviewer.perplexity import PerplexityCollector  # noqa: E402


def _batch(ids):
    ids = torch.as_tensor(ids)
    return Batch(input_ids=ids, seq_index=np.arange(len(ids)), offset=0)


def test_uniform_logits_give_vocab_size():
    vocab = 50
    ids = torch.randint(0, vocab, (3, 16))
    col = PerplexityCollector()
    col.end_batch(_batch(ids), SimpleNamespace(logits=torch.zeros(3, 16, vocab)))
    assert col.result() == pytest.approx(vocab, rel=1e-5)


def test_matches_manual_nll_across_batches():
    torch.manual_seed(0)
    vocab, col = 20, PerplexityCollector()
    total, n = 0.0, 0
    for _ in range(2):
        ids = torch.randint(0, vocab, (2, 8))
        logits = torch.randn(2, 8, vocab)
        col.end_batch(_batch(ids), SimpleNamespace(logits=logits))
        logp = torch.log_softmax(logits.double(), dim=-1)
        for b in range(2):
            for t in range(7):  # position t predicts token t + 1
                total -= float(logp[b, t, ids[b, t + 1]])
                n += 1
    assert col.result() == pytest.approx(math.exp(total / n), rel=1e-5)
