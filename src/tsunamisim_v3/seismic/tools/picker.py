"""Arrival picks: an STA/LTA trigger with an AIC onset on a released vertical trace (docs/v3/seismic_tools.md, 2).

The picker is a fixed function of the samples it is given: a causal band-pass (Butterworth, second-order sections,
zero initial state at the first finite sample of each gap-free run), the classic STA/LTA ratio of the squared filtered
trace (Allen 1978; trailing windows, so a sample's ratio uses only earlier samples), a trigger at the first sample in
the search window whose ratio reaches the threshold, and an onset refined by the Akaike information criterion of the
raw trace around the trigger (Maeda 1985). Samples after the release time are never read, so a pick made at one
time stays the same when more data is released later, as long as the search window lies before both release times.
Meant for the P band (5 samples/s, vertical, the P wave to about 1 Hz).

Version v3pick-2 (decision T12 A, 2026-12-26) triggers at STA/LTA >= 6. v3pick-1 triggered at 4, which fired on
background noise alone in 30-33 % of 60 s search windows (6: 3-5 %; docs/v3/seismic_tools.md, 3.1). A caller may
still pass its own ``threshold``; every pick records the version and the threshold it was made with.

numpy and scipy only. Times are seconds on the trace's own clock (t0 + k dt).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.signal import butter, sosfilt

PICKER_VERSION = "v3pick-2"     # v3pick-1: THRESHOLD 4

# Defaults for a 5 samples/s P-band trace (decision S3, B).
BAND_HZ = (0.5, 2.0)      # causal band-pass of the characteristic function
FILTER_ORDER = 4
STA_S = 2.0               # short-term window
LTA_S = 60.0              # long-term window
THRESHOLD = 6.0           # trigger when STA/LTA >= this (v3pick-1: 4)
AIC_BEFORE_S = 10.0       # AIC onset search: [trigger - AIC_BEFORE_S, trigger + AIC_AFTER_S]
AIC_AFTER_S = 1.0
SNR_WINDOW_S = 10.0       # rms of the filtered trace after / before the onset, over this window each


@dataclass(frozen=True)
class Pick:
    time: float            # onset (AIC), seconds on the trace clock
    trigger_time: float    # first sample with STA/LTA >= threshold
    peak_ratio: float      # largest STA/LTA within SNR_WINDOW_S after the trigger
    snr: float             # filtered rms ratio after / before the onset (SNR_WINDOW_S each)
    threshold: float = THRESHOLD   # the STA/LTA threshold the pick was made with
    version: str = PICKER_VERSION

    def to_dict(self) -> dict:
        return asdict(self)


def finite_runs(x: np.ndarray) -> list[tuple[int, int]]:
    """[(start, stop)) index runs where ``x`` is finite (a released trace marks outages with NaN)."""
    ok = np.isfinite(np.asarray(x, float))
    if ok.size == 0:
        return []
    d = np.diff(np.concatenate([[0], ok.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist(), strict=True))


def causal_bandpass(x: np.ndarray, dt: float, band_hz=BAND_HZ, order: int = FILTER_ORDER) -> np.ndarray:
    """Causal Butterworth band-pass of every finite run separately (NaN stays NaN). The upper corner is capped at
    0.8 of the Nyquist frequency."""
    x = np.asarray(x, float)
    nyq = 0.5 / dt
    lo, hi = band_hz[0], min(band_hz[1], 0.8 * nyq)
    if not 0.0 < lo < hi:
        raise ValueError(f"band {band_hz} impossible at dt={dt}")
    sos = butter(order, [lo / nyq, hi / nyq], btype="band", output="sos")
    y = np.full_like(x, np.nan)
    for a, b in finite_runs(x):
        seg = x[a:b] - x[a]          # start from rest at the run's first sample
        y[a:b] = sosfilt(sos, seg)
    return y


def sta_lta(cf: np.ndarray, n_sta: int, n_lta: int) -> np.ndarray:
    """Classic STA/LTA of a characteristic function (NaN where the trailing LTA window is incomplete or holds NaN).

    ratio[k] = mean(cf[k - n_sta + 1 .. k]) / mean(cf[k - n_lta + 1 .. k])."""
    cf = np.asarray(cf, float)
    n = cf.size
    out = np.full(n, np.nan)
    if n < n_lta or n_sta < 1 or n_lta <= n_sta:
        return out
    bad = ~np.isfinite(cf)
    c = np.concatenate([[0.0], np.cumsum(np.where(bad, 0.0, cf))])
    nb = np.concatenate([[0], np.cumsum(bad)])
    k = np.arange(n_lta - 1, n)
    sta = (c[k + 1] - c[k + 1 - n_sta]) / n_sta
    lta = (c[k + 1] - c[k + 1 - n_lta]) / n_lta
    clean = (nb[k + 1] - nb[k + 1 - n_lta]) == 0
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(clean & (lta > 0), sta / lta, np.nan)
    out[k] = r
    return out


def aic_onset(x: np.ndarray) -> int:
    """Maeda (1985) AIC of a segment: k minimising k log var(x[:k]) + (n - k - 1) log var(x[k:])."""
    x = np.asarray(x, float)
    n = x.size
    if n < 6:
        return n // 2
    best, kbest = np.inf, n // 2
    for k in range(2, n - 2):
        v1, v2 = np.var(x[:k]), np.var(x[k:])
        if v1 <= 0 or v2 <= 0:
            continue
        a = k * np.log(v1) + (n - k - 1) * np.log(v2)
        if a < best:
            best, kbest = a, k
    return kbest


def pick_p(x, t0: float, dt: float, search: tuple[float, float], t_release: float | None = None, *,
           band_hz=BAND_HZ, sta_s: float = STA_S, lta_s: float = LTA_S, threshold: float = THRESHOLD) -> Pick | None:
    """The first P onset in ``search`` = (t_from, t_to) on a vertical trace x (samples at t0 + k dt, NaN = outage),
    using only samples at or before ``t_release`` (default: all). None when nothing triggers."""
    x = np.asarray(x, float)
    times = t0 + dt * np.arange(x.size)
    if t_release is not None:
        x = x[times <= t_release + 1e-9]
        times = times[: x.size]
    if x.size == 0:
        return None
    y = causal_bandpass(x, dt, band_hz)
    ratio = sta_lta(y * y, max(1, round(float(sta_s / dt))), max(2, round(float(lta_s / dt))))
    win = (times >= search[0] - 1e-9) & (times <= search[1] + 1e-9) & np.isfinite(ratio)
    hit = np.flatnonzero(win & (ratio >= threshold))
    if hit.size == 0:
        return None
    kt = int(hit[0])
    a = max(0, kt - round(float(AIC_BEFORE_S / dt)))
    b = min(x.size, kt + round(float(AIC_AFTER_S / dt)) + 1)
    seg = y[a:b]
    if np.all(np.isfinite(seg)) and seg.size >= 6:
        ko = a + aic_onset(seg)
    else:
        ko = kt
    nw = max(1, round(float(SNR_WINDOW_S / dt)))
    pre, post = y[max(0, ko - nw):ko], y[ko:ko + nw]
    pre, post = pre[np.isfinite(pre)], post[np.isfinite(post)]
    snr = float(np.sqrt(np.mean(post ** 2)) / np.sqrt(np.mean(pre ** 2))) if pre.size and post.size and \
        np.any(pre != 0) else float("inf")
    rwin = ratio[kt:kt + nw]
    return Pick(time=float(times[ko]), trigger_time=float(times[kt]),
                peak_ratio=float(np.nanmax(rwin)) if np.any(np.isfinite(rwin)) else float(ratio[kt]), snr=snr,
                threshold=float(threshold))
