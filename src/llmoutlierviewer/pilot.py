"""[Track 2, week 1] Go / no-go pilot.

Run the stats pass (Track 1's StatsCollector) on PILOT_STEPS for the chosen model and
print, per hook: max |x|, n_above_6, kurtosis for a few layers. Go if
  * qkv_in channels exceed 6 at the final checkpoint,
  * kurtosis clearly rises between 1000 and 143000,
  * mlp_down_in looks much tamer than qkv_in.
Also: save per-step stats to data/pilot/<model>.npz and write the tracked channel list
(tokens.choose_tracked_channels) to data/pilot/<model>_tracked.json for run.py, and
save a few quick matplotlib/notebook plots for the week-1 check-in.
"""

from __future__ import annotations


def run_pilot(model_key: str, steps: tuple[int, ...], batch_size: int = 8) -> None:
    raise NotImplementedError("Track 2: week-1 pilot")
