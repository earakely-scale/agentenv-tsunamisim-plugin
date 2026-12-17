"""Truth processing for one zone's gauge (contract section 4). Pure functions, numpy only.

``zone_truth(t0, dt, raw, tide, origin, eta)`` takes the gauge's regular series (epoch-second start ``t0``, step
``dt`` seconds, raw water level and the truth tide on the same grid, NaN for gaps) and returns the zone's truth
record: H2, Z, T_z, T_end per threshold, completeness, observed and censoring, plus the despike flag log.

Steps (contract section 4):
 1. r = raw - tide; remove the mean of r over [origin - 3 h, min(origin, ETA - 1 h)).
 2. Despike: flag samples whose deviation from the 11-sample running median exceeds max(0.15 m, 6 x MAD), MAD the
    median absolute deviation from that running median within the same 11-sample window; flagged samples -> NaN.
    The despiker runs on r before the mean is removed (it is offset-invariant, so the flags are identical) so that
    the mean of step 1 is not biased by spikes.
 3. Window [T_onset, T_onset + 12 h], T_onset = max(origin, ETA - 30 min).
 4. H2 = half the largest swing between adjacent extrema of r in the window; Z = largest crest of r above zero.
    Extrema are turning points of a zig-zag with a small hysteresis (``zigzag_m``, default 0.02 m) so that one-sample
    noise wiggles on a monotone limb do not split a swing in two.
 5. T_z = first time in the window with |r| >= 0.1 m, else ETA.
 6. T_end(k) = last time the threshold quantity reaches theta_k, plus 60 min: the running half-swing for 0.3 m (the
    swing's completing extremum), the crest above tide for 1 m and 3 m. None if never.
 7. Observed if >= 90 % of samples in [T_onset, T_onset + 6 h] are valid. A gauge whose record is >= 90 % complete
    up to its last valid sample and then stops (lost) is ``censored`` with ``censor_value`` = the largest quantity
    it read (max of H2 and Z so far). Scoring (scoring.truth_arrays) then scores threshold k of a censored zone only
    where its own reading reached it, Y_zk >= theta_k (Y = H2 for 0.3 m, Z for 1 m and 3 m), and nothing after the
    loss + 1 h. A lost gauge that read less than 0.3 m has nothing scoreable and is not observed.

Optional QC (off by default; build_truth.py turns it on with 0.35 m): if the 2-hour running median of the residual
leaves zero inside the window by more than both ``qc_offset_m`` and ``qc_offset_frac`` x H2 (datum jump, failing or
destroyed sensor; a real tsunami's slow components stay well below its own half-swing) the gauge is not used, unless
the record was good before the offset began (>= 90 % complete, H2 >= 0.3 m, offset started before T_onset + 5.4 h):
then the gauge is treated as lost when the offset began and is censored there (``qc_censor`` says so). If the
record before the offset does not qualify, the 'gauge failed during the wave' test (``qc_frozen_tol_m``, off by
default; ``frozen_plateau``) still censors a record that climbs into a reading that then never changes: censored at
the plateau's first sample, that reading (and the swing into it) a lower bound, whatever the completeness before it.
Also optional: more than ``qc_max_flags`` despiked samples inside the window marks the record unreliable (not used).

Noise band (``threshold_scored``, applied by build_truth.py and read by scoring.truth_arrays): threshold k is not
scored for a zone when its reading Y_zk lies within 3 x the gauge's high-frequency noise of theta_k.

Tide QC (build_truth.py, truth v1b-2): a record whose fitted truth tide is under half the same gauge's median over the
events is a stuck or dead sensor and is not used (``qc_reject``; ``qc_tide_ratio`` is stored for every fitted record).
"""

from __future__ import annotations

import datetime as _dt
import math

import numpy as np

__all__ = [
    "THRESHOLDS",
    "despike",
    "frozen_plateau",
    "great_circle_m",
    "provisional_eta",
    "residual",
    "threshold_scored",
    "zigzag_extrema",
    "zone_truth",
]

THRESHOLDS = (0.3, 1.0, 3.0)
# v1b-1: frozen-gauge censor (Q7a) and per-threshold noise-band flags (Q7b).
# v1b-2: IOC unit check on sensors with unknown units (fetch_sealevel.py) and the tide QC (build_truth.py): a record
#        whose fitted tide is under half its gauge's median over the events is rejected.
TRUTH_VERSION = "v1b-2"


def _iso(t: float | None) -> str | None:
    if t is None or not math.isfinite(t):
        return None
    return _dt.datetime.fromtimestamp(round(t), _dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso(s: str) -> float:
    return _dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=_dt.UTC).timestamp()


def great_circle_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Haversine distance on a sphere of radius 6371 km, in metres."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371000.0 * math.asin(min(1.0, math.sqrt(a)))


def provisional_eta(origin: float, ev_lat: float, ev_lon: float, lat: float, lon: float,
                    speed_ms: float = 200.0) -> float:
    """Provisional arrival time: origin + great-circle distance / speed (used until engine travel times exist)."""
    return origin + great_circle_m(ev_lat, ev_lon, lat, lon) / speed_ms


def despike(t0: float, dt: float, r: np.ndarray, window: int = 11, floor_m: float = 0.15, k_mad: float = 6.0):
    """Return (cleaned copy of r with flagged samples NaN, flag log list)."""
    r = np.asarray(r, dtype=float)
    h = window // 2
    pad = np.concatenate([np.full(h, np.nan), r, np.full(h, np.nan)])
    win = np.lib.stride_tricks.sliding_window_view(pad, window)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(win, axis=1)
        mad = np.nanmedian(np.abs(win - med[:, None]), axis=1)
    nvalid = np.sum(np.isfinite(win), axis=1)
    thr = np.maximum(floor_m, k_mad * mad)
    dev = np.abs(r - med)
    flag = np.isfinite(r) & (nvalid >= 3) & (dev > thr)
    out = r.copy()
    out[flag] = np.nan
    log = [{"t_utc": _iso(t0 + i * dt), "value": round(float(r[i]), 4), "median": round(float(med[i]), 4),
            "threshold": round(float(thr[i]), 4)} for i in np.flatnonzero(flag)]
    return out, log


def residual(t0: float, dt: float, raw, tide, origin: float, eta: float):
    """Steps 1-2: de-tided, despiked, de-meaned residual. Returns (r, flag_log, mean_removed)."""
    raw = np.asarray(raw, dtype=float)
    tide = np.asarray(tide, dtype=float)
    r0 = raw - tide
    r, log = despike(t0, dt, r0)
    for f in log:  # also record the raw reading of every flagged sample
        i = round((_parse_iso(f["t_utc"]) - t0) / dt)
        f["raw"] = round(float(raw[i]), 4)
    t = t0 + dt * np.arange(r.size)
    a, b = origin - 3 * 3600.0, min(origin, eta - 3600.0)
    m = (t >= a) & (t < b) & np.isfinite(r)
    mean = float(np.mean(r[m])) if m.any() else float("nan")
    if math.isfinite(mean):
        r = r - mean
    return r, log, mean


def zigzag_extrema(t: np.ndarray, x: np.ndarray, delta: float = 0.02):
    """Turning points (times, values) of x with reversal hysteresis delta; NaNs are skipped."""
    ok = np.isfinite(x)
    t, x = t[ok], x[ok]
    if x.size < 2:
        return t[:0], x[:0]
    ext_t, ext_x = [], []
    i_ext = 0  # index of current candidate extremum
    direction = 0  # +1 rising (candidate is a max), -1 falling (candidate is a min)
    i_lo = i_hi = 0
    for i in range(1, x.size):
        if direction == 0:
            if x[i] > x[i_hi]:
                i_hi = i
            if x[i] < x[i_lo]:
                i_lo = i
            if x[i_hi] - x[i_lo] >= delta:
                if i_hi > i_lo:  # rose from the low: the low is the first extremum
                    ext_t.append(t[i_lo]); ext_x.append(x[i_lo])
                    direction, i_ext = 1, i_hi
                else:
                    ext_t.append(t[i_hi]); ext_x.append(x[i_hi])
                    direction, i_ext = -1, i_lo
            continue
        if direction == 1:
            if x[i] >= x[i_ext]:
                i_ext = i
            elif x[i_ext] - x[i] >= delta:
                ext_t.append(t[i_ext]); ext_x.append(x[i_ext])
                direction, i_ext = -1, i
        else:
            if x[i] <= x[i_ext]:
                i_ext = i
            elif x[i] - x[i_ext] >= delta:
                ext_t.append(t[i_ext]); ext_x.append(x[i_ext])
                direction, i_ext = 1, i
    if direction != 0:
        ext_t.append(t[i_ext]); ext_x.append(x[i_ext])
    return np.array(ext_t), np.array(ext_x)


def _window_stats(t: np.ndarray, r: np.ndarray, zigzag_m: float):
    et, ex = zigzag_extrema(t, r, zigzag_m)
    if ex.size >= 2:
        half = np.abs(np.diff(ex)) / 2.0
        i = int(np.argmax(half))
        h2 = float(half[i])
        swing = (float(et[i]), float(ex[i]), float(et[i + 1]), float(ex[i + 1]))
    else:
        half = np.array([])
        h2, swing = 0.0, None
    fin = np.isfinite(r)
    z = float(max(0.0, np.max(r[fin]))) if fin.any() else 0.0
    return h2, z, half, et, swing


def _covered(ok: np.ndarray, max_gap: int) -> np.ndarray:
    """ok with interior runs of False no longer than max_gap samples set to True."""
    ok = np.asarray(ok, dtype=bool).copy()
    if max_gap <= 0 or ok.size == 0:
        return ok
    i, n = 0, ok.size
    while i < n:
        if ok[i]:
            i += 1
            continue
        j = i
        while j < n and not ok[j]:
            j += 1
        if i > 0 and j < n and (j - i) <= max_gap:
            ok[i:j] = True
        i = j
    return ok


NOISE_BAND_K = 3.0


def threshold_scored(h2: float | None, z: float | None, hf_sigma: float | None, k: float = NOISE_BAND_K) -> dict:
    """Noise band (Q7b): {"0.3": bool, "1": bool, "3": bool}, False where the zone's reading for that threshold
    (H2 for 0.3 m, Z for 1 m and 3 m, decision D1) lies within k x the gauge's high-frequency noise of the threshold,
    |Y_zk - theta_k| < k x hf_sigma: the gauge cannot tell which side of the threshold the sea was, so that threshold
    scores neither a miss nor a false alarm. No reading or no noise estimate: every threshold is scored."""
    out = {}
    for th, y in zip(THRESHOLDS, (h2, z, z)):
        key = f"{th:g}"
        if y is None or hf_sigma is None or not math.isfinite(float(y)) or not math.isfinite(float(hf_sigma)):
            out[key] = True
        else:
            out[key] = bool(abs(float(y) - th) >= k * float(hf_sigma))
    return out


def frozen_plateau(t: np.ndarray, raw: np.ndarray, r: np.ndarray, t_on: float, t_w1: float, t_latest: float, *,
                   tol_m: float = 0.01, min_s: float = 7200.0, min_step_m: float = 0.35, max_gap_s: float = 600.0,
                   min_valid: float = 0.5, climb_frac: float = 0.5) -> dict | None:
    """The 'gauge failed during the wave' test (Q7a). Returns {"i", "value", "t_end", "r_step"} or None.

    A frozen record is unambiguous when all of these hold:
      1. Plateau: going back from the last valid sample in [t_on, t_w1], every valid raw reading lies within
         ``tol_m`` of that last reading; the plateau starts at the first valid sample of that run (index ``i``).
         A gauge that measures the sea moves by more than 1 cm in 2 h (tide, noise), so a run like this is a stuck,
         pegged or destroyed sensor, or a repeated last value.
      2. It never recovers: the plateau lasts at least ``min_s`` (2 h) to the end of the window or of the record,
         and at least ``min_valid`` of its samples are valid.
      3. Onset within the arrival window: t_on <= t[i] <= ``t_latest`` (T_onset + 5.4 h, as for a lost gauge).
      4. Sustained offset: the residual at the plateau's start, |r[i]|, is at least ``min_step_m`` (the offset QC
         limit; the pre-event level is zero after the mean removal).
      5. The record climbs into it: the last valid sample before the plateau is at most ``max_gap_s`` earlier and
         its residual has the plateau's sign and at least ``climb_frac`` of r[i]. A datum jump, a fill value or a
         restart after a gap arrives in one step from the tide level and fails this.
    """
    raw = np.asarray(raw, dtype=float)
    win = np.flatnonzero((t >= t_on) & (t <= t_w1) & np.isfinite(raw) & np.isfinite(r))
    if win.size < 2:
        return None
    i_end = int(win[-1])
    v = float(raw[i_end])
    i_p = i_end
    for j in win[::-1]:
        if abs(float(raw[j]) - v) > tol_m:
            break
        i_p = int(j)
    t_end = float(t[i_end])
    if t_end - float(t[i_p]) < min_s or not (t_on <= float(t[i_p]) <= t_latest):
        return None
    span = (t >= t[i_p]) & (t <= t_end)
    if np.isfinite(raw[span]).mean() < min_valid:
        return None
    r_step = float(r[i_p])
    if abs(r_step) < min_step_m:
        return None
    before = np.flatnonzero(np.isfinite(r[:i_p]) & np.isfinite(raw[:i_p]))
    if before.size == 0:
        return None
    i_b = int(before[-1])
    if float(t[i_p] - t[i_b]) > max_gap_s or np.sign(r[i_b]) != np.sign(r_step) or \
            abs(float(r[i_b])) < climb_frac * abs(r_step):
        return None
    return {"i": i_p, "value": v, "t_end": t_end, "r_step": r_step}


def zone_truth(t0: float, dt: float, raw, tide, origin: float, eta: float, *, zigzag_m: float = 0.02,
               onset_lead_s: float = 1800.0, window_s: float = 12 * 3600.0, obs_window_s: float = 6 * 3600.0,
               obs_frac: float = 0.9, tz_m: float = 0.1, end_pad_s: float = 3600.0, gauge: str | None = None,
               detide: str | None = None, qc_offset_m: float | None = None, qc_offset_frac: float = 0.6,
               qc_offset_window_s: float = 7200.0, qc_max_flags: int | None = None, gap_tol_s: float = 0.0,
               qc_frozen_tol_m: float | None = None, qc_frozen_min_s: float = 7200.0) -> dict:
    """Truth record for one zone (contract section 4). Times in epoch seconds; returns ISO strings."""
    raw = np.asarray(raw, dtype=float)
    r, flags, mean = residual(t0, dt, raw, tide, origin, eta)
    t = t0 + dt * np.arange(r.size)
    t_on = max(origin, eta - onset_lead_s)
    t_w1 = t_on + window_s
    w = (t >= t_on) & (t <= t_w1)
    ow = (t >= t_on) & (t < t_on + obs_window_s)
    n_obs = int(ow.sum())
    # gap_tol_s > 0: missing runs no longer than gap_tol_s count as covered (routine 5-min IOC/GOES transmission
    # gaps are far shorter than tsunami periods and do not hide a crest or trough pair).
    completeness = float(_covered(np.isfinite(r[ow]), int(gap_tol_s // dt)).mean()) if n_obs else 0.0
    observed = completeness >= obs_frac and n_obs > 0
    censored, censor_value, t_last = False, None, None
    tw, rw = t[w], r[w]
    if not observed and n_obs > 0 and np.isfinite(r[ow]).any():
        ok_idx = np.flatnonzero(np.isfinite(r[ow]))
        i_last = int(ok_idx[-1])
        upto = r[ow][: i_last + 1]
        t_last = float(t[ow][i_last])
        lost = (np.isfinite(upto).mean() >= obs_frac) and np.isfinite(r[ow][0:3]).any() and \
            (t_last < t_on + obs_window_s * obs_frac)
        if lost:
            m2 = w & (t <= t_last)
            h2p, zp, _, _, _ = _window_stats(t[m2], r[m2], zigzag_m)
            x = max(h2p, zp)
            if x >= THRESHOLDS[0]:
                observed, censored, censor_value = True, True, round(x, 3)
                tw, rw = t[m2], r[m2]
    h2, z, half, et, swing = _window_stats(tw, rw, zigzag_m)
    # QC (optional, not in contract section 4): a tsunami oscillates about the tide, so a 2-hour running median of the
    # residual far from zero means a datum jump or a failing sensor; such a gauge is not used (observed = False).
    n_off = max(3, int(round(qc_offset_window_s / dt)) | 1)  # noqa: RUF046 (dt may be a numpy float)
    hh = n_off // 2
    pad = np.concatenate([np.full(hh, np.nan), r, np.full(hh, np.nan)])
    win = np.lib.stride_tricks.sliding_window_view(pad, n_off)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rmed = np.nanmedian(win, axis=1)
    enough = np.sum(np.isfinite(win), axis=1) >= n_off // 2
    sel = enough & w & np.isfinite(rmed)
    qc_offset = float(np.max(np.abs(rmed[sel]))) if sel.any() else 0.0
    qc_reject = qc_censor = None
    if qc_offset_m is not None and observed and qc_offset > qc_offset_m and qc_offset > qc_offset_frac * h2:
        # Where did the offset start? If the record was good before it (and the gauge read >= 0.3 m by then), treat
        # the offset as the gauge failing (destroyed, stuck, datum jump) at that time: censor at t_bad, as for a
        # lost gauge. Otherwise (bad from the start of the window, or nothing scoreable before) reject the gauge.
        lim = max(qc_offset_m, qc_offset_frac * h2)
        bad = np.flatnonzero(sel & (np.abs(np.where(np.isfinite(rmed), rmed, 0.0)) > lim))
        # Locate the offset's start: the sample with the largest jump between the medians of the hour before and the
        # hour after, searched around the first time the running median left half the limit.
        calm = np.flatnonzero(sel[: bad[0]] & (np.abs(np.where(np.isfinite(rmed), rmed, np.inf))[: bad[0]] <= lim / 2))
        i_c = int(calm[-1]) if calm.size else int(np.flatnonzero(w)[0])
        best, i_step = -1.0, i_c
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for i in range(max(1, i_c - hh), min(r.size - 1, bad[0] + hh) + 1):
                d = abs(float(np.nanmedian(r[i : i + hh])) - float(np.nanmedian(r[max(0, i - hh) : i])))
                if math.isfinite(d) and d > best:
                    best, i_step = d, i
            # Refine to the step's edge: the first sample (searching from an hour before) from which the record stays
            # beyond a fifth of the jump, on the jump's side, for half an hour (a wave crest does not stay there),
            # less three samples, so no part of the offset (or a ramp into it) is kept in the record before it.
            left = float(np.nanmedian(r[max(0, i_step - 2 * hh) : max(1, i_step - hh)]))
            right = float(np.nanmedian(r[i_step : i_step + hh]))
            if math.isfinite(left) and math.isfinite(right) and best > 0:
                sgn = 1.0 if right > left else -1.0
                k = max(3, hh // 2)
                for j in range(max(0, i_step - hh), min(r.size, i_step + hh + 1)):
                    blk = r[j : j + k]
                    fin = np.isfinite(blk)
                    if np.isfinite(r[j]) and fin.sum() >= k // 2 and np.all(sgn * (blk[fin] - left) > best / 5):
                        i_step = max(0, j - 3)
                        break
        t_bad = float(t[i_step])
        m2 = w & (t < t_bad)
        if t_last is not None:
            m2 &= t <= t_last
        good_before = False
        if m2.any() and t_bad < t_on + obs_window_s * obs_frac:
            pre = ow & (t < t_bad)
            h2p, zp, _, _, _ = _window_stats(t[m2], r[m2], zigzag_m)
            clean = sel & m2 & (t < t_bad - hh * dt)  # running-median windows that end before the offset
            off_p = float(np.max(np.abs(rmed[clean]))) if clean.any() else 0.0
            x = max(h2p, zp)
            good_before = (pre.any() and np.isfinite(r[pre]).mean() >= obs_frac and h2p >= THRESHOLDS[0]
                           and off_p <= max(qc_offset_m, qc_offset_frac * h2p))
        frozen = None
        if not good_before and qc_frozen_tol_m is not None:
            frozen = frozen_plateau(t, raw, r, t_on, t_w1, t_on + obs_window_s * obs_frac, tol_m=qc_frozen_tol_m,
                                    min_s=qc_frozen_min_s, min_step_m=qc_offset_m)
        if good_before:
            observed, censored = True, True
            censor_value = round(x, 3) if censor_value is None else min(censor_value, round(x, 3))
            t_last = float(t[m2][np.flatnonzero(np.isfinite(r[m2]))[-1]])
            tw, rw = t[m2], r[m2]
            h2, z, half, et, swing = _window_stats(tw, rw, zigzag_m)
            qc_reject = None
            qc_censor = f"residual offset {qc_offset:.2f} m from {_iso(t_bad)}: gauge treated as lost there"
        elif frozen is not None:
            # Gauge failed during the wave (Q7a): the record climbs into a reading that then never changes. Censor
            # at the plateau's first sample, keeping it: the water reached at least that level, so the reading
            # there (and the swing into it) is a lower bound, whatever the completeness before the step.
            i_p = frozen["i"]
            m2 = w & (t <= t[i_p])
            h2p, zp, _, _, _ = _window_stats(t[m2], r[m2], zigzag_m)
            x = max(h2p, zp)
            if x >= THRESHOLDS[0]:
                observed, censored = True, True
                censor_value = round(x, 3)
                t_last = float(t[i_p])
                tw, rw = t[m2], r[m2]
                h2, z, half, et, swing = _window_stats(tw, rw, zigzag_m)
                qc_reject = None
                qc_censor = (f"gauge frozen at raw {frozen['value']:.3f} m from {_iso(t_last)} to "
                             f"{_iso(frozen['t_end'])} (residual {frozen['r_step']:+.2f} m at the step): censored "
                             f"there, its reading a lower bound")
            else:
                frozen = None
        if not good_before and frozen is None:
            observed, censored = False, False
            qc_reject = f"residual offset {qc_offset:.2f} m > max({qc_offset_m:g} m, {qc_offset_frac:g} x H2)"
    n_flag_win = sum(1 for f in flags if t_on <= _parse_iso(f["t_utc"]) <= t_w1)
    if qc_max_flags is not None and observed and n_flag_win > qc_max_flags:
        observed, censored = False, False
        qc_reject = f"{n_flag_win} despiked samples in the window > {qc_max_flags} (unreliable record)"
    fin = np.isfinite(rw)
    hit = np.flatnonzero(fin & (np.abs(np.where(fin, rw, 0.0)) >= tz_m))
    t_z = float(tw[hit[0]]) if hit.size else float(eta)
    t_end = {}
    for th in THRESHOLDS:
        key = f"{th:g}"
        if th == THRESHOLDS[0]:
            idx = np.flatnonzero(half >= th)
            t_end[key] = _iso(float(et[idx[-1] + 1]) + end_pad_s) if idx.size else None
        else:
            idx = np.flatnonzero(fin & (np.where(fin, rw, -np.inf) >= th))
            t_end[key] = _iso(float(tw[idx[-1]]) + end_pad_s) if idx.size else None
    out = {
        "observed": bool(observed),
        "gauge": gauge,
        "H2": round(h2, 3),
        "Z": round(z, 3),
        "T_z": _iso(t_z),
        "T_end": t_end,
        "completeness": round(completeness, 3),
        "censored": bool(censored),
        "detide": detide,
        "eta": _iso(eta),
        "T_onset": _iso(t_on),
        "mean_removed": None if not math.isfinite(mean) else round(mean, 4),
        "max_swing": None if swing is None else {"t1": _iso(swing[0]), "r1": round(swing[1], 3),
                                                  "t2": _iso(swing[2]), "r2": round(swing[3], 3)},
        "n_despiked": len(flags),
        "qc_offset": round(qc_offset, 3),
        "n_despiked_window": n_flag_win,
    }
    if qc_reject:
        out["qc_reject"] = qc_reject
    if qc_censor:
        out["qc_censor"] = qc_censor
    if censored:
        out["censor_value"] = censor_value
        out["t_lost"] = _iso(t_last)
    out["_despike_log"] = flags
    return out
