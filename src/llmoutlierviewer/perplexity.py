"""[Track 2] Perplexity on the eval split, FP and W8A8.

ppl = exp(mean NLL over all eval tokens predicting positions 1..SEQ_LEN-1).
PerplexityCollector.end_batch() gets the model output (logits) and accumulates NLL,
so the FP perplexity comes for free in the statistics pass. The W8A8 perplexity is a
separate pass inside quant.fake_quantize_model(). LM head and embeddings stay FP.
"""

from __future__ import annotations

import math

from .hooks import Collector


class PerplexityCollector(Collector):
    def __init__(self) -> None:
        self._nll = 0.0  # float64 sum of per-token negative log-likelihoods
        self._count = 0

    def end_batch(self, batch, outputs) -> None:
        import torch.nn.functional as F

        logits = outputs.logits[:, :-1].float()  # position t predicts token t + 1
        targets = batch.input_ids[:, 1:]
        nll = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none"
        )
        self._nll += float(nll.double().sum())
        self._count += targets.numel()

    def result(self) -> float:
        if self._count == 0:
            raise ValueError("no batches observed")
        return math.exp(self._nll / self._count)
