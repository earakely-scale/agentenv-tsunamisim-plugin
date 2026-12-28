"""The seismic desk's V3 configuration: the decisions in one place, for the generator and the oracle alike
(docs/v3/seismic_likelihood.md; the generator and the oracle must read the same values or the oracle is not exact).

- The W band (``"lh"``, 1 sample/s, Z/N/E): the W-phase store v1.1, the pre-P window 2 s before the store's first P
  with a 2 s raised-cosine taper (C9 B; C2 C's 10 s and 5 s before it), the node traces low-passed at 10 mHz with
  zero phase before the window (C6 C, ``store.GFStore.lowpass_hz``), the calibrated station law
  ``lik.W_BAND_ERROR`` (C1 B).
- The P band (``"pw"``, 5 samples/s, Z): the vertical P-window store v1 (docs/v3/pstore.md), the same window, no
  low-pass, its own calibrated station law (``lik.P_BAND_ERROR``, amendment 3).
- The event error shared by every station and band, on (C5 B, C7 B): ``lik.EVENT_ERROR_C5``.
- The noise model: an AR fit by Burg (``noise.fit_ar(method="burg")``) on the real hour before a hidden switch
  SWITCH_S before the origin (2a B: one switch per episode, drawn uniform over whole seconds), continued from the
  switch on; the records are real before it.
- Quiet channels are left out (option B, ``QUIET_SD_COUNTS``): a channel whose AR model has an innovation sd below
  3 counts, or whose record in the fit window is flat, is in neither the files nor the likelihood. Whole counts add
  1/12 count^2 to every sample, which the likelihood does not model; through the AR whitening that is
  (1/12)(1 + sum phi^2) of innovation variance, a share (1/12)(1 + sum phi^2) / sigma^2 (corrected 2026-12-28: the
  earlier "under 0.93 %" was wrong, it left out the 1 + sum phi^2). Measured over the world-6 scratch and pilot
  seasons on m3-2 (702 episodes, 110,539 modelled channels): median 0.44 %, 90 % quantile 7.6 %, 99 % 14.8 %, max
  26 % (docs/v3/seismic_likelihood.md, "Whole counts"). The rule reads only the record before the switch
  (``noise.quiet_reason``), and the generator and the oracle apply the same function.
- Real full scales (option B, b2; world 6): every broadband channel clips at its digitizer's range in counts. Sample k
  is clipped when the noise-free record |mean + exp(a) A x_k| passes full scale less a margin of full scale / 16
  (``lik.Clip``, ``lik.clip_thresholds``); clipped samples are published at +-full scale and are gaps in the noise.
  A channel whose noise could reach the margin is left out (``LOUD_SD``, ``noise.loud_reason``).
- The P band is continuous over the whole record (2b A): the P store's node traces fall to zero over their last
  P_END_TAPER_S (``store.PWindow.end_taper_s``), and the station responses hold P_RESP_S of the lattice, the last
  RESP_TAPER_S tapered and RESP_ZERO_S exactly zero (``world``), so the synthetic is exactly zero after them."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import lik as LK
from . import store as S

CONFIG_VERSION = "seis-config-5"           # 5: real full scales, clipping, loud channels left out (LOUD_SD, option B
                                           # b2); 4: quiet channels left out (QUIET_SD_COUNTS, option B); 3: the hidden
                                           # switch, the P band continuous (2a B, 2b A); 2: the window lead 2 s, taper
                                           # 2 s (C9 B; 1: 10 s, 5 s)
W_LOWPASS_HZ = 0.01               # C6 C: zero-phase, 4 poles, on the node traces before the window
WINDOW_PRE_S = 2.0                # C9 B: the window starts this long before the store's first P
WINDOW_TAPER_S = 2.0              # its raised-cosine taper (C9 B)
WINDOW_BASE_S = 20.0              # the trace's mean over this long before the window is removed
P_STORE_LEAD_S = 60.0             # the P store's traces start this long before its own first P (docs/v3/pstore.md)
NOISE_FIT = "burg"
SWITCH_S = (600, 3600)            # 2a B: the switch from the real record to the model, before the origin (s, inclusive)
QUIET_SD_COUNTS = 3.0             # option B: a channel whose noise model's innovation sd is below this many counts, or
#                                   whose record before the switch is flat, is left out of the files and the likelihood
#                                   (noise.quiet_reason: a function of the record before the switch only)
LOUD_SD = 10.0                    # option B (b2): a channel is left out when LOUD_SD stationary sds of its noise model
#                                   plus twice its largest deviation in the fit window plus 1 count reach the clip
#                                   margin (lik.clip_margin, full scale / 16), or its mean or a fit-window sample is
#                                   at or past the clip level (noise.loud_reason: the record before the switch only)
P_END_TAPER_S = 60.0              # 2b A: the P store's traces (P - 60 s .. P + 600 s) fall to zero over their last 60 s
P_RESP_S = 2000.0                 # 2b A: the P band's station responses on 0 .. P_RESP_S (the store ends at 1,379.2 s)
RESP_TAPER_S = 120.0              # ... their last RESP_TAPER_S + RESP_ZERO_S: a raised cosine to zero ...
RESP_ZERO_S = 20.0                # ... then exactly zero (at least the noise model's largest order of samples)
W_BAND_ERROR = LK.W_BAND_ERROR
P_BAND_ERROR: LK.ModelError | None = LK.P_BAND_ERROR
EVENT_ERROR = LK.EVENT_ERROR_C5


def window(tp_s: np.ndarray) -> S.PWindow:
    return S.PWindow(tp_s=np.asarray(tp_s, np.float64), pre_s=WINDOW_PRE_S, taper_s=WINDOW_TAPER_S,
                     base_s=WINDOW_BASE_S)


def w_store(root: str | Path, tp_s: np.ndarray) -> S.GFStore:
    """The W band's store as the desk uses it: the pinned first-P table ``tp_s`` (data/v3/seismic/
    wstore_v1_1_ptimes.json), the window and the zero-phase low-pass."""
    return S.GFStore.from_dir(root, window=window(tp_s), lowpass_hz=W_LOWPASS_HZ)


def p_store(root: str | Path) -> S.GFStore:
    """The P band's store as the desk uses it: the window from each node's first P in the store's own model
    (``p_begin_s`` in its index; the trace starts 60 s before it, on the 0.2 s lattice)."""
    gp = S.GFStore.from_pstore(root)
    tp = gp.meta.get("tp_s")
    w = window(tp if tp is not None else gp.i0 * gp.dt + P_STORE_LEAD_S)
    return S.GFStore(**{**gp.__dict__, "window": S.PWindow(tp_s=w.tp_s, pre_s=w.pre_s, taper_s=w.taper_s,
                                                           base_s=w.base_s, end_taper_s=P_END_TAPER_S)})


def model_error() -> dict:
    """{store key: law}; the P band's only once it is calibrated."""
    if P_BAND_ERROR is None:
        return {"lh": W_BAND_ERROR}
    return {"lh": W_BAND_ERROR, "pw": P_BAND_ERROR}


def describe() -> dict:
    me = model_error()
    return {"version": CONFIG_VERSION, "w_lowpass_hz": W_LOWPASS_HZ, "window": [WINDOW_PRE_S, WINDOW_TAPER_S,
            WINDOW_BASE_S], "noise_fit": NOISE_FIT, "model_error": {k: v.to_json() for k, v in me.items()},
            "event": EVENT_ERROR.to_json(), "switch_s": list(SWITCH_S), "quiet_sd_counts": QUIET_SD_COUNTS,
            "clip": {"margin_div": LK.CLIP_MARGIN_DIV, "loud_sd": LOUD_SD, "offset_in_rule": True},
            "p_band": {"continuous": True, "end_taper_s": P_END_TAPER_S, "resp_s": P_RESP_S,
                       "resp_taper_s": RESP_TAPER_S, "resp_zero_s": RESP_ZERO_S}}
