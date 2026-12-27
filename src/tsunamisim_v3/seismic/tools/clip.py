"""Clipped samples: where a channel's record reaches its digitizer's full scale.

A broadband channel records ground motion up to its digitizer's full scale (``full_scale_counts`` in the station
list); beyond it the record is clipped and no longer follows the ground. A logger's FIR filters and any decimation
smooth a clipped record, so its samples sit near full scale rather than exactly on it: a sample counts as clipped
when |x| >= 0.98 x full scale.

How the tools treat clipped channels (as observatories do; Hirshorn et al. 2019 note that "the records are often
clipped very early at short distances"):

- ``mwp`` does not use a station with a clipped sample anywhere it reads (the baseline, the SNR windows and the
  integration window): a double integral of a clipped record is meaningless.
- ``wphase`` does not use a channel with a clipped sample before the end of its W-phase window (P + 15 s per
  degree): ga-wphase's deconvolution and filters are causal, so samples after the window cannot reach it, and samples
  before it can.
- ``pick_p`` reads clipped records as they are: the onset precedes the clip, and the trigger and the AIC onset need
  only the first rise.

Each tool lists the channels it left out, e.g. ``IU.MAJO BHZ: clipped (2 samples at full scale), not used``.
"""

from __future__ import annotations

import numpy as np

CLIP_FRACTION = 0.98


def n_clipped(x, full_scale: float | None) -> int:
    """The number of samples of x with |x| >= CLIP_FRACTION x full_scale (outages, NaN, are not counted). x and
    full_scale in the same units (counts and full_scale_counts, or both divided by the sensitivity). None: no check,
    0."""
    if full_scale is None:
        return 0
    full_scale = float(full_scale)
    if not (np.isfinite(full_scale) and full_scale > 0):
        raise ValueError("full_scale must be a positive number")
    a = np.abs(np.asarray(x, float))
    return int(np.count_nonzero(np.isfinite(a) & (a >= CLIP_FRACTION * full_scale)))


def clipped_reason(n: int) -> str:
    return f"clipped ({n} sample{'' if n == 1 else 's'} at full scale)"


def not_used(channel: str, reason: str) -> str:
    """The line a tool shows for a channel it left out."""
    return f"{channel}: {reason}, not used"
