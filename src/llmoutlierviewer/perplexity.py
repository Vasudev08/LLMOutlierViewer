"""[Track 2] Perplexity on the eval split, FP and W8A8.

ppl = exp(mean NLL over all eval tokens predicting positions 1..SEQ_LEN-1).
PerplexityCollector.end_batch() gets the model output (logits) and accumulates NLL,
so the FP perplexity comes for free in the statistics pass. The W8A8 perplexity is a
separate pass inside quant.fake_quantize_model(). LM head and embeddings stay FP.
"""

from __future__ import annotations

from .hooks import Collector


class PerplexityCollector(Collector):
    def end_batch(self, batch, outputs) -> None:
        raise NotImplementedError

    def result(self) -> float:
        raise NotImplementedError
