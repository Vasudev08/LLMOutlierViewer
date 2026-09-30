"""[Track 2] Full extraction over all checkpoints -> visualization/data/<model>/.

Per checkpoint (checkpoints.checkpoint() downloads, loads FP32, deletes afterwards):
  1. calibration pass (calib split):  quant.CalibrationCollector
  2. main pass (eval split): stats.StatsCollector + tokens.TokenCollector
     + quant.QuantErrorCollector + perplexity.PerplexityCollector (FP ppl)
  3. W8A8 perplexity pass inside quant.fake_quantize_model()
Then write token_acts + triggers for the step immediately, and keep the per-channel
stats + summaries in memory (small) until all steps are done; write channel_stats_*.bin,
probe_text.json and manifest.json at the end with export.DatasetWriter.

Must be resumable: save each step's results to data/runs/<model>/step_<n>.npz and skip
steps that already exist (a 26-checkpoint run can be interrupted).
Support --only stats|quant so either track can produce partial data (null fields).
Finish with validate.validate() on the output directory.
"""

from __future__ import annotations


def run_all(
    model_key: str, steps: tuple[int, ...], batch_size: int = 8, keep_checkpoints: bool = False
) -> None:
    raise NotImplementedError("Track 2: full extraction")
