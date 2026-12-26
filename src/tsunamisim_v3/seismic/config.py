"""The seismic desk's V3 configuration: the decisions in one place, for the generator and the oracle alike
(docs/v3/seismic_likelihood.md; the generator and the oracle must read the same values or the oracle is not exact).

- The W band (``"lh"``, 1 sample/s, Z/N/E): the W-phase store v1.1, the pre-P window 2 s before the store's first P
  with a 2 s raised-cosine taper (C9 B; C2 C's 10 s and 5 s before it), the node traces low-passed at 10 mHz with
  zero phase before the window (C6 C, ``store.GFStore.lowpass_hz``), the calibrated station law
  ``lik.W_BAND_ERROR`` (C1 B).
- The P band (``"pw"``, 5 samples/s, Z): the vertical P-window store v1 (docs/v3/pstore.md), the same window, no
  low-pass, its own calibrated station law (``lik.P_BAND_ERROR``, amendment 3).
- The event error shared by every station and band, on (C5 B, C7 B): ``lik.EVENT_ERROR_C5``.
- The noise model: an AR fit by Burg on the hour before the origin (``noise.fit_ar(method="burg")``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import lik as LK
from . import store as S

CONFIG_VERSION = "seis-config-2"           # 2: the window lead 2 s, taper 2 s (C9 B; 1: 10 s, 5 s)
W_LOWPASS_HZ = 0.01               # C6 C: zero-phase, 4 poles, on the node traces before the window
WINDOW_PRE_S = 2.0                # C9 B: the window starts this long before the store's first P
WINDOW_TAPER_S = 2.0              # its raised-cosine taper (C9 B)
WINDOW_BASE_S = 20.0              # the trace's mean over this long before the window is removed
P_STORE_LEAD_S = 60.0             # the P store's traces start this long before its own first P (docs/v3/pstore.md)
NOISE_FIT = "burg"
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
    return S.GFStore(**{**gp.__dict__, "window": window(tp if tp is not None else gp.i0 * gp.dt + P_STORE_LEAD_S)})


def model_error() -> dict:
    """{store key: law}; the P band's only once it is calibrated."""
    if P_BAND_ERROR is None:
        return {"lh": W_BAND_ERROR}
    return {"lh": W_BAND_ERROR, "pw": P_BAND_ERROR}


def describe() -> dict:
    me = model_error()
    return {"version": CONFIG_VERSION, "w_lowpass_hz": W_LOWPASS_HZ, "window": [WINDOW_PRE_S, WINDOW_TAPER_S,
            WINDOW_BASE_S], "noise_fit": NOISE_FIT, "model_error": {k: v.to_json() for k, v in me.items()},
            "event": EVENT_ERROR.to_json()}
