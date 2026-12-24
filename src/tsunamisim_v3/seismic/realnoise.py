"""Real seismic noise, outages and data-release latency for the seismic desk (docs/v3/seismic_tools.md, 6).

Synthetic seismograms are recorded on real days: the same real-day pool as V2's DART and gauge records
(``tsunamisim_v2.realday``, data/v2/realdays/pool.json), at real broadband stations of the open networks of decision
S4. This module holds the pure parts: the pilot's choice of days, the station book's channel choice, decimation to the
two bands, availability (the records' own gaps), noise statistics, ga-wphase's response test, and the release
latency model. The downloads are made by ``scripts/v3_fetch_seisnoise.py``.

numpy and scipy only; every function is deterministic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfiltfilt

DAY_S = 86400.0

# Decision S4: the open networks (NIED, JP, CX and PS out until their terms are verified).
NETWORKS = ("IU", "II", "US", "AK", "AT", "C1", "CN", "AU", "NZ", "G", "GE")

# Held back from downloads until their terms are settled (docs/v3/seismic_tools.md, 6.6): CN's DOI record says
# CC BY 4.0, but NRCan's End-User Agreement for Digital Data forbids redistribution.
HELD_NETWORKS = {"CN": "NRCan End-User Agreement forbids redistribution; DOI 10.7914/SN/CN says CC BY 4.0"}

# GEOFON's restricted stations (GE network page, 2026-12: the GEOFON-BMKG stations in Indonesia are not available
# outside GFZ); never used even if a query returns them.
RESTRICTED_STATIONS = {
    "GE": frozenset({"BBJI", "BKB", "BKNI", "BNDI", "FAKI", "GENI", "GSI", "JAGI", "LHMI", "LUWI", "MMRI", "MNAI",
                     "PLAI", "PMBI", "SANI", "SAUI", "SMRI", "SOEI", "TNTI", "TOLI2", "UGM"}),
}


def usable(epoch: dict) -> bool:
    """A channel epoch from a network not held back and a station not restricted."""
    return epoch["net"] not in HELD_NETWORKS and epoch["sta"] not in RESTRICTED_STATIONS.get(epoch["net"], ())


# Bands: W at 1 sample/s (decision S3), P at 5 samples/s.
W_FS, P_FS = 1.0, 5.0
W_BAND_HZ = (1.0 / 1000.0, 1.0 / 100.0)     # ga-wphase's widest corners (Mw >= 8: 200-1000 s; Mw 6.5: 100-250 s)
P_BAND_HZ = (0.5, 2.0)                       # the picker's band

# A noise day's span around an anchor day D (00:00 UTC): an origin anywhere in [D, D + 1 d) needs the hour before it
# (the picker's LTA, the Mwp baseline, ga-wphase's pre-P samples) and the store's two hours after it.
SPAN_BEFORE_S = 3600.0
SPAN_AFTER_S = 2 * 3600.0


def day_span(day_epoch: float) -> tuple[float, float]:
    return day_epoch - SPAN_BEFORE_S, day_epoch + DAY_S + SPAN_AFTER_S


def pilot_days(blocks: list[dict], n: int = 20) -> list[str]:
    """The pilot's days: the first anchor day of n blocks spread evenly over the pool (block indices
    round(k (N - 1) / (n - 1)), k = 0 .. n - 1, of the blocks sorted by start)."""
    bs = sorted(blocks, key=lambda b: b["start_utc"])
    if n >= len(bs):
        return [b["days"][0] for b in bs]
    idx = sorted({round(k * (len(bs) - 1) / (n - 1)) for k in range(n)})
    return [bs[i]["days"][0] for i in idx]


# ---------------------------------------------------------------- the station book's channel choice

LOC_PREF = ("00", "", "10", "20", "01", "02")


def loc_rank(loc: str) -> int:
    return LOC_PREF.index(loc) if loc in LOC_PREF else len(LOC_PREF)


def choose_channels(epochs: list[dict], t: float) -> dict:
    """Per usable station, the channels open at time t: W band from LHZ (else BHZ, else HHZ, decimated), P band from BHZ
    (else HHZ, decimated; never LHZ). One location code per station: the best ranked (00, '', 10, ...) that has a
    W-band channel. epochs: dicts with net, sta, loc, cha, start, end (epoch s; end None = open), sample_rate.
    Returns {"NET.STA": {"loc", "w": cha or None, "p": cha or None}}."""
    open_ = [e for e in epochs if usable(e) and e["start"] <= t and (e["end"] is None or e["end"] > t)]
    by_sta: dict[str, dict[str, set]] = {}
    for e in open_:
        by_sta.setdefault(f"{e['net']}.{e['sta']}", {}).setdefault(e["loc"], set()).add(e["cha"])
    out = {}
    for sid in sorted(by_sta):
        locs = sorted(by_sta[sid], key=lambda c: (loc_rank(c), c))
        for loc in locs:
            chans = by_sta[sid][loc]
            w = next((c for c in ("LHZ", "BHZ", "HHZ") if c in chans), None)
            p = next((c for c in ("BHZ", "HHZ") if c in chans), None)
            if w:
                out[sid] = {"loc": loc, "w": w, "p": p}
                break
    return out


def candidates(epochs: list[dict], t: float) -> dict:
    """Per usable station, every channel open at time t that could serve each band, in order of preference: location
    (00, '', 10, ...) first, then channel (W: LHZ, BHZ, HHZ; P: BHZ, HHZ), so a sensor's other streams come before
    another sensor. The first entries are choose_channels' choice; the rest are the fallbacks used where the chosen
    channel holds no data on the day. Returns {"NET.STA": {"w": [[loc, cha], ...], "p": [[loc, cha], ...]}}."""
    open_ = [e for e in epochs if usable(e) and e["start"] <= t and (e["end"] is None or e["end"] > t)]
    by_sta: dict[str, dict[str, set]] = {}
    for e in open_:
        by_sta.setdefault(f"{e['net']}.{e['sta']}", {}).setdefault(e["loc"], set()).add(e["cha"])
    out = {}
    for sid in sorted(by_sta):
        locs = sorted(by_sta[sid], key=lambda c: (loc_rank(c), c))
        out[sid] = {band: [[loc, c] for loc in locs for c in order if c in by_sta[sid][loc]]
                    for band, order in (("w", ("LHZ", "BHZ", "HHZ")), ("p", ("BHZ", "HHZ")))}
    return out


# ---------------------------------------------------------------- decimation, availability, noise statistics

def finite_runs(x: np.ndarray) -> list[tuple[int, int]]:
    ok = np.isfinite(np.asarray(x, float))
    d = np.diff(np.concatenate([[0], ok.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist(), strict=True))


RATE_TOL = 1e-4   # a record's stated rate within 100 ppm of a nominal rate is that rate (some AK dataloggers state
                  # their measured rate, up to 9 ppm off, in the record header)


def nominal_rate(fs: float) -> float | None:
    """The nominal rate (a whole number of samples per second, or one sample per whole number of seconds) within
    RATE_TOL of a record's stated rate; None if there is none."""
    if not fs > 0:
        return None
    nom = float(round(fs)) if fs >= 1.0 - RATE_TOL else 1.0 / round(1.0 / fs)
    return nom if nom > 0 and abs(fs / nom - 1.0) <= RATE_TOL else None


def decimation_stages(fs_in: float, fs_out: float) -> list[int]:
    """Integer factors (each <= 10, largest first) whose product is fs_in / fs_out."""
    r = fs_in / fs_out
    k = round(float(r))
    if abs(r - k) > 1e-9 or k < 1:
        raise ValueError(f"{fs_in} Hz -> {fs_out} Hz is not an integer decimation")
    out = []
    for f in (10, 8, 5, 4, 2, 3, 6, 7, 9):
        while k % f == 0 and k > 1:
            out.append(f)
            k //= f
    if k != 1:
        raise ValueError(f"no stage factorisation for {fs_in} -> {fs_out}")
    return out


# Output samples within this many output periods of a gap or a run's end stay gaps: the zero-phase filter's edge
# transient (measured on a 40 -> 1 sample/s test: 2.5e-2 of the signal at 2 periods, 2.3e-4 at 10, 3e-6 at 20).
EDGE_GUARD_PERIODS = 20.0


def decimate(x: np.ndarray, fs_in: float, fs_out: float, t0: float) -> tuple[np.ndarray, float]:
    """Anti-aliased decimation of a gappy series (NaN = gap) to fs_out on the lattice t0 + k / fs_out.

    Each finite run is low-passed once at the input rate (zero-phase Butterworth of order 8, second-order sections, at
    0.4 fs_out) and sampled on the output lattice; output samples within EDGE_GUARD_PERIODS output periods of a
    run's edge stay NaN. Archived noise is prepared offline, so a zero-phase filter is allowed here (the agent's tools see released data only)."""
    x = np.asarray(x, float)
    stages = decimation_stages(fs_in, fs_out)
    if not stages:
        return x.copy(), t0
    k = int(np.prod(stages))
    n_out = x.size // k
    y = np.full(n_out, np.nan)
    sos = butter(8, 0.4 * fs_out / (0.5 * fs_in), output="sos")
    guard = math.ceil(EDGE_GUARD_PERIODS * fs_in / fs_out)     # input samples spoiled by a run's edge
    for a, b in finite_runs(x):
        if b - a < 4 * guard + 16:
            continue
        seg = sosfiltfilt(sos, x[a:b] - np.mean(x[a:b])) + np.mean(x[a:b])
        i0 = -(-(a + guard) // k)                      # first output index whose input lies inside the run
        i1 = (b - guard) // k
        if i1 <= i0:
            continue
        idx = np.arange(i0, min(i1, n_out)) * k - a
        y[i0:i0 + idx.size] = seg[idx]
    return y, t0


def availability(x: np.ndarray, fs: float) -> dict:
    """Share of samples present and the outages (NaN runs) as [start_s, stop_s) offsets from the series start."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    d = np.diff(np.concatenate([[1], ok.astype(np.int8), [1]]))
    starts, stops = np.flatnonzero(d == -1), np.flatnonzero(d == 1)
    return {"share": float(ok.mean()) if x.size else 0.0, "n_gaps": int(starts.size),
            "gaps_s": [[float(a / fs), float(b / fs)] for a, b in zip(starts, stops, strict=True)]}


def band_rms(x: np.ndarray, fs: float, band_hz: tuple[float, float], order: int = 4) -> float | None:
    """rms of the band-passed series over its finite runs longer than 5 periods of the lower corner (zero-phase), or
    None if there is no such run."""
    x = np.asarray(x, float)
    nyq = 0.5 * fs
    sos = butter(order, [band_hz[0] / nyq, min(band_hz[1], 0.9 * nyq) / nyq], btype="band", output="sos")
    edge = math.ceil(2.0 / band_hz[0] * fs)
    acc, n = 0.0, 0
    for a, b in finite_runs(x):
        if b - a < 5.0 / band_hz[0] * fs:
            continue
        y = sosfiltfilt(sos, x[a:b] - np.mean(x[a:b]))[edge:-edge]
        acc += float(np.sum(y * y))
        n += y.size
    return math.sqrt(acc / n) if n else None


# ---------------------------------------------------------------- ga-wphase's response test

def wphase_response_misfit(poles, zeros, a0: float, transfer: str = "A", ta: float = 200.0,
                           tb: float = 1000.0) -> float | None:
    """ga-wphase's response check, replicated (core.wpinv and fit_instrument_response at commit 82d01638): the
    normalised PAZ amplitude at 500 periods from ta to tb, a second-order velocity seismometer fitted by its linear
    least squares (X = omega^2, Y = X^2 (1 / A^2 - 1)), and the misfit in percent; ga-wphase rejects a channel above
    5. Laplace 'B' (Hz) responses are evaluated at f / 2 pi, as ga-wphase does. None where its fit fails."""
    T = np.linspace(ta, tb, 500)
    freq = 1.0 / T
    omega = 2.0 * np.pi * freq
    fe = freq if transfer == "A" else freq / 2.0 / np.pi
    jw = 2j * np.pi * fe
    num = np.ones_like(jw)
    for z in zeros:
        num = num * (jw - z)
    den = np.ones_like(jw)
    for p in poles:
        den = den * (jw - p)
    amp = np.abs(a0 * num / den)
    with np.errstate(all="raise"):
        try:
            X = omega ** 2
            Y = X * X * (1.0 / amp / amp - 1.0)
            fit = np.polyfit(X, Y, 1)
            om0 = fit[1] ** 0.25
            h = np.sqrt(fit[0] / 4.0 / np.sqrt(fit[1]) + 0.5)
        except FloatingPointError:
            return None
    if not (np.isfinite(om0) and np.isfinite(h)):
        return None
    coef = np.abs(omega * omega / (omega * omega + 2j * h * om0 * omega - om0 * om0))
    return float(100.0 * np.linalg.norm(amp - coef) / np.linalg.norm(amp))


# ---------------------------------------------------------------- data-release latency

@dataclass(frozen=True)
class StreamLatency:
    """One station-band's release, as SeedLink delivers it (docs/v3/seismic_tools.md, 5.5): samples arrive in packets
    holding span_s seconds of data, each visible delay_s after its last sample; packet boundaries fall at
    phase_s + k span_s (absolute time, s)."""
    span_s: float
    delay_s: float
    phase_s: float

    def released_until(self, t_now: float) -> float:
        """The end of the last packet visible at time t_now: samples before it are released, none after."""
        return self.phase_s + math.floor((t_now - self.delay_s - self.phase_s) / self.span_s) * self.span_s


def draw_stream_latency(pairs: list[list[float]], u_pick: float, u_phase: float) -> StreamLatency:
    """A station-band's latency drawn from its network's measured streams: pairs is the network-band's list of
    per-stream [span_s, delay_s] medians from the capture (latency summary, sorted by stream id); u_pick in [0, 1)
    picks one stream, u_phase in [0, 1) the packet phase."""
    span, delay = pairs[min(int(u_pick * len(pairs)), len(pairs) - 1)]
    return StreamLatency(float(span), float(delay), float(u_phase) * float(span))
