"""Mwp, the broadband P-wave moment magnitude (Tsuboi et al. 1995), as PTWC computes it.

Written here from the published method (Apache-2.0):

- Tsuboi, Abe, Takano and Yamanaka (1995), BSSA 85:606: M0 = 4 pi rho alpha^3 r max|int u_z dt| / F^P, with
  rho = 3.4e3 kg/m^3 and alpha = 7.9 km/s (the values used by Hara and Nishimura 2011, GJI 187:1537, "following
  Tsuboi et al. (1995)"), u_z the vertical P displacement and r the epicentral distance.
- F^P is set to 1 and 0.2 is added to the magnitude to compensate on average for the radiation pattern
  (Kanjo, Furudate and Tsuboi 2006, EPS 58:121; Hirshorn et al. 2019, Encyclopedia of Complexity and Systems Science,
  doi:10.1007/978-3-642-27737-5_160-2: the rms of F^P over the focal sphere is sqrt(4/15) = 0.52).
- Mw = (log10 M0 - 9.1) / 1.5 (Kanamori 1977, M0 in N m).
- PTWC's steps (Hirshorn et al. 2019): the signal-to-noise ratio of 60 s after and before the P arrival, band-passed
  0.3-5 Hz, must exceed 5; the mean of the velocity over 300 s ending 60 s before P is removed; the velocity is
  integrated twice from P to the S arrival or P + 120 s, whichever comes first; each station's Mwp is the magnitude
  of the largest |double integral| in that window, plus 0.2; the network value is the mean of the station values,
  then the magnitude-dependent correction of Whitmore et al. (2002), Mwp' = (Mwp - 1.03) / 0.843.

Differences from PTWC, stated: the SNR band-pass is causal (Butterworth, order 4, started 60 s before the noise
window, so the onset cannot leak into it) and its upper corner is capped at 0.8 of the Nyquist frequency (2 Hz on the
5 samples/s P band); integration is the trapezoid rule from rest at the P arrival; r is the great-circle arc on a
sphere of radius 6371 km. Input is ground velocity (m/s, vertical, response removed or flat), NaN marks outages; a
station whose baseline or window holds an outage is rejected, and so is one with a clipped sample (|x| at or above
0.98 of the channel's full scale, ``clip.py``) anywhere the computation reads, from the start of the baseline to the
end of the integration and SNR windows. On the desk's P band (counts, 5 samples/s, the P wave
to about 1 Hz) a broadband channel's counts divided by its stated sensitivity are that velocity in the band PTWC
uses.

numpy and scipy only; a fixed function of the samples given (and none after ``t_release``).

v3mwp-2 adds the clip check (``full_scale``); on records without a clipped sample it gives the same values as v3mwp-1.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy.signal import butter, sosfilt

from .clip import clipped_reason, n_clipped, not_used

MWP_VERSION = "v3mwp-2"

RHO = 3.4e3               # kg/m^3 (Tsuboi et al. 1995)
ALPHA = 7.9e3             # m/s
EARTH_R = 6371.0e3        # m
RADIATION_OFFSET = 0.2    # added to each station's magnitude (F^P = 1 in the moment)
WINDOW_MAX_S = 120.0      # P to min(S, P + 120 s)
BASELINE_S = 300.0        # baseline: mean over [P - 60 - 300, P - 60]
BASELINE_GAP_S = 60.0
SNR_S = 60.0              # SNR windows before and after P
SNR_BAND_HZ = (0.3, 5.0)
SNR_LEAD_S = 60.0         # the causal SNR filter starts this long before the noise window (settling)
SNR_MIN = 5.0
WHITMORE = (1.03, 0.843)  # Mwp' = (Mwp - a) / b (Whitmore et al. 2002, as given by Hirshorn et al. 2019)


@dataclass(frozen=True)
class StationMwp:
    ok: bool
    reason: str
    mwp: float | None          # station Mwp (radiation offset included, no Whitmore correction)
    m0: float | None           # N m, F^P = 1
    peak_time: float | None    # time of the largest |double integral| (trace clock)
    snr: float | None
    window: tuple[float, float] | None
    version: str = MWP_VERSION

    def to_dict(self) -> dict:
        return asdict(self)


def mw_from_m0(m0: float) -> float:
    return (math.log10(m0) - 9.1) / 1.5


def moment_factor(distance_deg: float, rho: float = RHO, alpha: float = ALPHA) -> float:
    """4 pi rho alpha^3 r (N m per m s of integrated displacement), r the arc length on the 6371-km sphere."""
    r = EARTH_R * math.radians(distance_deg)
    return 4.0 * math.pi * rho * alpha ** 3 * r


def _cumtrapz0(x: np.ndarray, dt: float) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(0.5 * (x[1:] + x[:-1])) * dt])


def _slice(times: np.ndarray, a: float, b: float) -> slice:
    i = int(np.searchsorted(times, a - 1e-9))
    j = int(np.searchsorted(times, b + 1e-9, side="right"))
    return slice(i, j)


def station_mwp(v, t0: float, dt: float, p_time: float, s_time: float | None, distance_deg: float,
                t_release: float | None = None, full_scale: float | None = None) -> StationMwp:
    """Mwp at one station from vertical ground velocity v (m/s) sampled at t0 + k dt.

    p_time: the P onset (a pick or a predicted time) and s_time: the predicted S time (None: no S limit), both on
    the trace clock. Only samples at or before ``t_release`` are used; the window then ends at the release time if
    that comes first (a partial window gives a lower bound). full_scale: the channel's full scale in the units of v
    (full_scale_counts divided by the sensitivity when v is counts divided by the sensitivity); a station with a
    clipped sample between the start of the baseline and the end of the windows is not used. None: no clip check."""
    v = np.asarray(v, float)
    times = t0 + dt * np.arange(v.size)
    if t_release is not None:
        keep = times <= t_release + 1e-9
        v, times = v[keep], times[keep]

    def bad(reason: str, snr: float | None = None) -> StationMwp:
        return StationMwp(False, reason, None, None, None, snr, None)

    if v.size == 0 or times[-1] < p_time + dt:
        return bad("no data after P")
    t_end = p_time + WINDOW_MAX_S
    if s_time is not None:
        t_end = min(t_end, s_time)
    t_end = min(t_end, float(times[-1]))
    nc = n_clipped(v[_slice(times, p_time - BASELINE_GAP_S - BASELINE_S, max(t_end, p_time + SNR_S))], full_scale)
    if nc:
        return bad(clipped_reason(nc))
    nyq = 0.5 / dt
    hi = min(SNR_BAND_HZ[1], 0.8 * nyq)
    sb = _slice(times, p_time - SNR_S - SNR_LEAD_S, p_time + SNR_S)
    seg, tt = v[sb], times[sb]
    if seg.size < 4 or not np.all(np.isfinite(seg)) or tt[0] > p_time - SNR_S + dt:
        return bad("outage or no data around P")
    pre_mask = tt < p_time
    sos = butter(4, [SNR_BAND_HZ[0] / nyq, hi / nyq], btype="band", output="sos")
    f = sosfilt(sos, seg - seg[pre_mask].mean())       # causal: the P onset cannot leak into the noise window
    pre, post = f[pre_mask & (tt >= p_time - SNR_S)], f[~pre_mask]
    rms_pre = float(np.sqrt(np.mean(pre ** 2))) if pre.size else 0.0
    rms_post = float(np.sqrt(np.mean(post ** 2))) if post.size else 0.0
    snr = rms_post / rms_pre if rms_pre > 0 else float("inf")
    if not snr > SNR_MIN:
        return bad("snr below 5", snr)
    bsl = _slice(times, p_time - BASELINE_GAP_S - BASELINE_S, p_time - BASELINE_GAP_S)
    base = v[bsl]
    if base.size < 2 or not np.all(np.isfinite(base)) or times[bsl][0] > p_time - BASELINE_GAP_S - BASELINE_S + dt:
        return bad("outage or no data in the baseline", snr)
    ws = _slice(times, p_time, t_end)
    w = v[ws] - float(base.mean())
    if w.size < 2 or not np.all(np.isfinite(w)):
        return bad("outage between P and the end of the integration window", snr)
    disp = _cumtrapz0(w, dt)
    idisp = _cumtrapz0(disp, dt)
    k = int(np.argmax(np.abs(idisp)))
    peak = float(abs(idisp[k]))
    if not peak > 0:
        return bad("zero signal", snr)
    m0 = moment_factor(distance_deg) * peak
    return StationMwp(True, "", mw_from_m0(m0) + RADIATION_OFFSET, m0, float(times[ws][k]), snr,
                      (float(times[ws][0]), float(times[ws][-1])))


def network_mwp(stations: list[StationMwp], whitmore: bool = True, channels: list[str] | None = None) -> dict:
    """Mean of the accepted station values, and PTWC's magnitude-dependent correction (Whitmore et al. 2002).

    channels: each station's name as the desk shows it (e.g. "IU.MAJO BHZ"), in the order of ``stations``; with
    them the result lists the stations left out and why (``not_used``)."""
    if channels is not None and len(channels) != len(stations):
        raise ValueError("channels must name every station, in order")
    vals = [s.mwp for s in stations if s.ok and s.mwp is not None]
    if not vals:
        out = {"n": 0, "mwp": None, "mwp_mean": None, "sd": None}
    else:
        mean = float(np.mean(vals))
        out = {"n": len(vals), "mwp_mean": mean, "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else None}
        out["mwp"] = (mean - WHITMORE[0]) / WHITMORE[1] if whitmore else mean
    if channels is not None:
        out["not_used"] = [not_used(c, s.reason) for c, s in zip(channels, stations, strict=True) if not s.ok]
    return out
