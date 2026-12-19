"""Published, tsunami-constrained sources for the M1a solver test, and the first-wave statistics of M1a and M1b
(docs/v2/PLAN.md, decision 10; docs/v2/hindcast.md, round 4).

M1a runs the solver from slip models (or initial sea surfaces) that their authors inverted from tsunami records, so a
miss is the solver's and not our 2-3-DART inversion's. Each source is pinned by URL and SHA-256 in the manifest
``data/v2/hindcast/published_sources.json``. The files a run reads are bundled under ``data/v2/published/``
(``bundled: true``), so a rerun needs no download (decision D4); ``scripts/v2_m1a.py fetch`` only re-verifies the pins
against the source URLs. Sources with an explicit licence (CC0, CC-BY) have ``licence_explicit`` true; the SRCMOD ones
state no licence (their terms are quoted in ``terms_text``) and are redistributed at the maintainer's decision of
2026-12-18.

A source entry gives the event, the citation, the licence, the DARTs its authors inverted (``in_sample_darts``; the
other DARTs are held out), the file to read and how:

  - ``kind = "fsp"``: an FSP slip model (``ffm.parse_fsp``; ``fsp_fix`` declares a known conversion slip);
  - ``kind = "eta_grid"``: an initial sea-surface elevation on a regular lon/lat grid, "lon,lat,eta" rows.

``horizontal`` says whether the source's authors added the horizontal-motion term (Tanioka & Satake 1996) when they
computed its tsunami; the slip is only meaningful with the forward model it was inverted with, so M1a follows them.

First-wave peak (M1a's DART criterion, fixed 2026-12-18 before any result; the same definition as round 3's
``fw_peak_ratio_at_lag``): window [t_m0 - 5, t_m0 + 35] min around the model onset, the observed window taken at
t + L with the integer |L| <= 5 min that maximises their correlation (``inversion.best_shift``; the shift only places
the window and never scales anything), both series de-meaned over the minutes where both are finite, ratio =
max |model| / max |observed|. A DART counts when the hindcast metric marks it usable and at least 80 % of the shifted
window is observed.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from . import ffm, inversion
from .swe import Grid

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST = REPO_ROOT / "data" / "v2" / "hindcast" / "published_sources.json"
FW_MIN_COVERAGE = 0.8
RATIO_BAND_20 = (0.8, 1.2)
RATIO_BAND_50 = (0.5, 1.5)


def sha256_file(path: str | Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_sources() -> list[dict]:
    """Every source of the manifest."""
    return json.loads(MANIFEST.read_text())["sources"]


def file_entry(src: dict, name: str) -> dict:
    for f in src["files"]:
        if f["name"] == name:
            return f
    raise KeyError(f"{src['id']}: no file {name}")


def file_path(src: dict, name: str, verify: bool = True) -> Path:
    """The bundled copy of a source file (``data/v2/published/``), checked against its pin."""
    f = file_entry(src, name)
    if not f.get("bundled"):
        raise ValueError(f"{src['id']}: {name} is not bundled (pinned for re-verification only)")
    p = REPO_ROOT / f["path"]
    if verify:
        got = sha256_file(p)
        if got != f["sha256"]:
            raise ValueError(f"{p}: sha256 {got} != pin {f['sha256']}")
    return p


def cache_path(f: dict) -> Path:
    """Where ``scripts/v2_m1a.py fetch`` puts a file it re-downloads from the source (``raw/v2/published/``, never
    ``data/``)."""
    if f.get("cache_path"):
        return REPO_ROOT / f["cache_path"]
    return REPO_ROOT / f["path"].replace("data/v2/published/", "raw/v2/published/", 1)


def subfaults(src: dict) -> list[ffm.Subfault]:
    if src["kind"] != "fsp":
        raise ValueError(f"{src['id']}: not an FSP source")
    fix = src.get("fsp_fix") or {}
    return ffm.read_fsp(file_path(src, src["source_file"]), centre_rows_dz_km=fix.get("centre_rows_dz_km"))


def read_eta_grid(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """'lon,lat,eta' rows on a regular grid -> (lons ascending, lats ascending, eta[lat, lon]). Comma- or
    whitespace-separated ('#' lines are comments): Zhou et al.'s Iquique file uses commas, Santellanes et al.'s
    Sand Point H0 file spaces."""
    with open(path) as fh:
        first = next(ln for ln in fh if ln.strip() and not ln.lstrip().startswith("#"))
    a = np.loadtxt(path, delimiter="," if "," in first else None, comments="#", dtype=np.float64)
    lons, ilon = np.unique(np.round(a[:, 0], 6), return_inverse=True)
    lats, ilat = np.unique(np.round(a[:, 1], 6), return_inverse=True)
    if lons.size * lats.size != a.shape[0]:
        raise ValueError(f"{path}: {a.shape[0]} rows do not fill a {lats.size} x {lons.size} grid")
    eta = np.full((lats.size, lons.size), np.nan)
    eta[ilat, ilon] = a[:, 2]
    if not np.all(np.isfinite(eta)):
        raise ValueError(f"{path}: repeated or missing grid points")
    return lons, lats, eta


def eta_on_grid(lons: np.ndarray, lats: np.ndarray, eta: np.ndarray, grid: Grid) -> np.ndarray:
    """Bilinear interpolation of a lon/lat field onto the grid's cell centres; zero outside its extent."""
    gl = grid.lon0 + (lons - grid.lon0) % 360.0            # the grid's longitude convention
    order = np.argsort(gl)
    gl, field = gl[order], eta[:, order]
    out = np.zeros((grid.ny, grid.nx))
    glat, glon = grid.lats(), grid.lons()
    js = np.flatnonzero((glat >= lats[0]) & (glat <= lats[-1]))
    is_ = np.flatnonzero((glon >= gl[0]) & (glon <= gl[-1]))
    if js.size == 0 or is_.size == 0:
        return out
    fy = np.interp(glat[js], lats, np.arange(lats.size))
    fx = np.interp(glon[is_], gl, np.arange(gl.size))
    y0 = np.minimum(np.floor(fy).astype(int), lats.size - 2)
    x0 = np.minimum(np.floor(fx).astype(int), gl.size - 2)
    ty, tx = (fy - y0)[:, None], (fx - x0)[None, :]
    f00 = field[np.ix_(y0, x0)]
    f01 = field[np.ix_(y0, x0 + 1)]
    f10 = field[np.ix_(y0 + 1, x0)]
    f11 = field[np.ix_(y0 + 1, x0 + 1)]
    out[np.ix_(js, is_)] = (1 - ty) * ((1 - tx) * f00 + tx * f01) + ty * ((1 - tx) * f10 + tx * f11)
    return out


def mean_rake(sfs: list[ffm.Subfault]) -> float:
    """Slip x area weighted circular mean rake (degrees, -180..180)."""
    w = np.array([s.slip_m * s.length_km * s.width_km for s in sfs])
    r = np.radians([s.rake for s in sfs])
    if w.sum() <= 0:
        w = np.ones_like(w)
    return math.degrees(math.atan2(float(np.sum(w * np.sin(r))), float(np.sum(w * np.cos(r)))))


# ------------------------------------------------------------------ first-wave peaks

def fw_peak(obs: np.ndarray, mod: np.ndarray, onset_min: int) -> dict:
    """First-wave peak comparison of one DART (module docstring): lag, coverage, peaks, ratio (None if unusable)."""
    w0, w1 = inversion.first_wave_window(int(onset_min), mod.size)
    lag, c_lag, c_0 = inversion.best_shift(obs, mod, w0, w1)
    o = obs[w0 + lag:w1 + lag + 1]
    m = mod[w0:w1 + 1]
    cov = float(np.isfinite(o).mean()) if o.size else 0.0
    out = {"fw_window_min": [w0, w1], "fw_lag_min": lag, "fw_corr_at_lag": c_lag, "fw_corr_at_0": c_0,
           "fw_coverage": round(cov, 3), "fw_ratio": None}
    ok = np.isfinite(o) & np.isfinite(m)
    if cov < FW_MIN_COVERAGE or ok.sum() < 10:
        return out
    mm, oo = m[ok] - m[ok].mean(), o[ok] - o[ok].mean()
    po, pm = float(np.max(np.abs(oo))), float(np.max(np.abs(mm)))
    if po <= 0:
        return out
    out.update({"fw_obs_peak_m": po, "fw_model_peak_m": pm, "fw_ratio": pm / po})
    return out


def ratio_stats(rows: list[dict], key: str = "fw_ratio") -> dict:
    """Log-ratio statistics of model/observed peaks, with bias separated from scatter.

    - median ratio, share within 20 % ([0.8, 1.2]) and within 50 % ([0.5, 1.5]);
    - bias = exp(mean ln r); sigma_ln = std of ln r about its mean (sample form);
    - one-way random effects by event (method of moments): within-event sigma (pooled variance of ln r about each
      event's mean, events with >= 2 DARTs) and between-event sigma (variance of the event means minus the share of
      the within variance they carry, floored at 0): the event term is a source's amplitude error shared by all of
      its DARTs, the within term the DART-to-DART scatter.
    """
    rs = [r for r in rows if r.get(key) is not None and r[key] > 0]
    n = len(rs)
    out = {"n": n, "n_events": len({r["event"] for r in rs})}
    if n == 0:
        return out
    x = np.log(np.array([r[key] for r in rs]))
    ratios = np.exp(x)
    out.update({
        "median_ratio": float(np.median(ratios)),
        "within_20pct": int(np.sum((ratios >= RATIO_BAND_20[0]) & (ratios <= RATIO_BAND_20[1]))),
        "within_50pct": int(np.sum((ratios >= RATIO_BAND_50[0]) & (ratios <= RATIO_BAND_50[1]))),
        "bias_exp_mean_ln": float(math.exp(x.mean())),
        "mean_ln": float(x.mean()),
        "sigma_ln": float(x.std(ddof=1)) if n > 1 else None,
    })
    out["share_within_20pct"] = out["within_20pct"] / n
    out["share_within_50pct"] = out["within_50pct"] / n
    by_ev: dict[str, list[float]] = {}
    for r, v in zip(rs, x, strict=True):
        by_ev.setdefault(r["event"], []).append(float(v))
    ss, dof = 0.0, 0
    for v in by_ev.values():
        if len(v) >= 2:
            a = np.array(v)
            ss += float(np.sum((a - a.mean()) ** 2))
            dof += len(v) - 1
    s2w = ss / dof if dof else None
    out["sigma_within_event"] = math.sqrt(s2w) if s2w is not None else None
    out["dof_within"] = dof
    means = np.array([np.mean(v) for v in by_ev.values()])
    if means.size >= 2:
        n_h = means.size / float(np.sum([1.0 / len(v) for v in by_ev.values()]))   # harmonic mean of DARTs/event
        s2b = float(np.var(means, ddof=1)) - (s2w if s2w is not None else 0.0) / n_h
        out["sigma_between_event"] = math.sqrt(max(s2b, 0.0))
        out["event_bias"] = {e: float(math.exp(np.mean(v))) for e, v in sorted(by_ev.items())}
    return out


# ------------------------------------------------------------------ far-field dispersion (diagnosis, M1a round 4)

G = 9.81


def k_physical(omega: np.ndarray, h: np.ndarray, c_scale: float = 1.0) -> np.ndarray:
    """Wavenumber of linear water waves, omega^2 = c_scale^2 g k tanh(k h) (c_scale: the solver's speed factor, so
    that both relations share the same long-wave speed)."""
    w2 = (np.asarray(omega, float) / c_scale) ** 2
    h = np.asarray(h, float)
    k = w2 / G / np.sqrt(np.tanh(np.maximum(w2 * h / G, 1e-300)))       # Eckart (1951), then Newton
    for _ in range(4):
        th = np.tanh(k * h)
        k = k - (G * k * th - w2) / (G * th + G * k * h * (1.0 - th * th))
    return k


def k_numerical(omega: np.ndarray, h: np.ndarray, dt_s: float, dx_m: np.ndarray, dy_m: float, theta: np.ndarray,
                c_scale: float = 1.0) -> np.ndarray:
    """Wavenumber of the solver's own (non-dispersive) long waves on the staggered leapfrog C grid,
    sin^2(omega dt / 2) = (c dt)^2 [sin^2(k cos(theta) dx / 2) / dx^2 + sin^2(k sin(theta) dy / 2) / dy^2],
    c = c_scale sqrt(g h), theta the direction from east; NaN where the grid cannot carry omega."""
    omega, h, dx, th = np.broadcast_arrays(np.asarray(omega, float), np.asarray(h, float),
                                           np.asarray(dx_m, float), np.asarray(theta, float))
    c = c_scale * np.sqrt(G * np.maximum(h, 1e-6))
    lhs = np.sin(omega * dt_s / 2.0) ** 2 / (c * dt_s) ** 2
    cx, sy = np.abs(np.cos(th)), np.abs(np.sin(th))
    kmax = np.pi / np.maximum(cx * dx, sy * dy_m)                       # the first component reaching pi/2
    def rhs(k):
        return np.sin(k * cx * dx / 2.0) ** 2 / dx ** 2 + np.sin(k * sy * dy_m / 2.0) ** 2 / dy_m ** 2
    lo, hi = np.zeros_like(lhs), kmax.copy()
    ok = rhs(hi) >= lhs
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        big = rhs(mid) >= lhs
        hi, lo = np.where(big, mid, hi), np.where(big, lo, mid)
    return np.where(ok, 0.5 * (lo + hi), np.nan)


DISPERSION_MIN_DEPTH_M = 1000.0


def dispersion_delay(omega: np.ndarray, path_h: np.ndarray, path_ds: np.ndarray, path_dx: np.ndarray, dy_m: float,
                     path_theta: np.ndarray, dt_s: float, c_scale: float = 1.0,
                     min_depth_m: float = DISPERSION_MIN_DEPTH_M) -> np.ndarray:
    """Extra travel time (s) of each angular frequency along a path, physical (dispersive) minus the solver's
    numerical: sum over path steps of ds (1/c_phys(omega) - 1/c_num(omega)). Only deep-water steps count
    (h >= ``min_depth_m``): the leading wave of a far-field DART travels in the deep ocean, and a great circle that
    crosses a shelf or land is not its path; frequencies the grid cannot carry get no correction."""
    om = np.asarray(omega, float)[:, None]
    wet = np.asarray(path_h) >= min_depth_m
    h, ds, dx, th = (np.asarray(a, float)[wet][None, :] for a in (path_h, path_ds, path_dx, path_theta))
    with np.errstate(invalid="ignore", divide="ignore"):
        kp = k_physical(om, h, c_scale)
        kn = k_numerical(om, h, dt_s, dx, dy_m, th, c_scale)
        d = np.where(np.isfinite(kn), (kp - kn) / om, 0.0)
    d[~np.isfinite(d)] = 0.0
    return (d * ds).sum(axis=1)


def apply_delay(series: np.ndarray, sample_s: float, delay_fn) -> np.ndarray:
    """``series`` (finite, uniformly sampled) with every frequency delayed by delay_fn(omega) seconds (phase
    correction in the Fourier domain, zero-padded to twice the length against wrap-around)."""
    x = np.asarray(series, float)
    n = x.size
    N = 2 * n
    X = np.fft.rfft(x, N)
    om = 2.0 * np.pi * np.fft.rfftfreq(N, d=sample_s)
    tau = np.zeros_like(om)
    tau[1:] = delay_fn(om[1:])
    return np.fft.irfft(X * np.exp(-1j * om * tau), N)[:n]


def great_circle_path(lat1: float, lon1: float, lat2: float, lon2: float, n: int = 400):
    """Midpoints (lat, lon in deg), step lengths (m) and local directions from east (rad) of n equal steps along the
    great circle from point 1 to point 2."""
    p1, l1, p2, l2 = map(math.radians, (lat1, lon1, lat2, lon2))
    a = np.array([math.cos(p1) * math.cos(l1), math.cos(p1) * math.sin(l1), math.sin(p1)])
    b = np.array([math.cos(p2) * math.cos(l2), math.cos(p2) * math.sin(l2), math.sin(p2)])
    om = math.acos(max(-1.0, min(1.0, float(a @ b))))
    f = (np.arange(n + 1) / n)[:, None]
    pts = (np.sin((1 - f) * om) * a + np.sin(f * om) * b) / math.sin(om) if om > 0 else np.repeat(a[None], n + 1, 0)
    lat = np.degrees(np.arcsin(np.clip(pts[:, 2], -1, 1)))
    lon = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
    mlat, mlon = 0.5 * (lat[1:] + lat[:-1]), lon[:-1] + 0.5 * (((lon[1:] - lon[:-1]) + 180.0) % 360.0 - 180.0)
    dn = np.radians(lat[1:] - lat[:-1])
    de = np.radians(((lon[1:] - lon[:-1]) + 180.0) % 360.0 - 180.0) * np.cos(np.radians(mlat))
    ds = np.full(n, 6371000.0 * om / n)
    return mlat, mlon, ds, np.arctan2(dn, de)


# ------------------------------------------------------------------ observed-record clean-up (diagnosis only)

def despike(x: np.ndarray, half: int = 2, k: float = 5.0) -> np.ndarray:
    """Single-sample spikes set to NaN: a sample further than k robust sigmas (1.4826 MAD of the +-``half``-sample
    neighbourhood, at least 2 mm) from the neighbourhood median. A first wave rises over several minutes and is
    kept; a one-minute glitch is not."""
    x = np.asarray(x, float).copy()
    n = x.size
    out = x.copy()
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        nb = np.concatenate([x[lo:i], x[i + 1:hi]])
        nb = nb[np.isfinite(nb)]
        if not np.isfinite(x[i]) or nb.size < 2:
            continue
        med = float(np.median(nb))
        s = max(0.002, 1.4826 * float(np.median(np.abs(nb - med))))
        if abs(x[i] - med) > k * s:
            out[i] = np.nan
    return out


def fw_peak_clean(obs: np.ndarray, mod: np.ndarray, onset_min: int, pre_min: int = 60) -> dict:
    """``fw_peak`` on a cleaned observed record (diagnosis, not the gate's metric): single-sample spikes removed,
    and the observed baseline taken as a straight line fitted to the pre-arrival hour [w0 + L - pre_min, w0 + L)
    (residual tide and drift) instead of the window mean; the model is zero before its onset, so its baseline is 0.
    Falls back to the window mean when fewer than 20 pre-arrival minutes are observed."""
    obs = despike(obs)
    w0, w1 = inversion.first_wave_window(int(onset_min), mod.size)
    lag, _, _ = inversion.best_shift(obs, mod, w0, w1)
    o = obs[w0 + lag:w1 + lag + 1]
    m = mod[w0:w1 + 1]
    out = {"fwc_lag_min": lag, "fwc_ratio": None}
    cov = float(np.isfinite(o).mean()) if o.size else 0.0
    ok = np.isfinite(o) & np.isfinite(m)
    if cov < FW_MIN_COVERAGE or ok.sum() < 10:
        return out
    p0, p1 = max(0, w0 + lag - pre_min), max(0, w0 + lag)
    tp = np.arange(p0, p1)
    yp = obs[p0:p1]
    fin = np.isfinite(yp)
    if fin.sum() >= 20:
        a, b = np.polyfit(tp[fin], yp[fin], 1)
        base = a * np.arange(w0 + lag, w1 + lag + 1) + b
        oo = (o - base)[ok]
        out["fwc_baseline"] = "pre-arrival line"
    else:
        oo = o[ok] - o[ok].mean()
        out["fwc_baseline"] = "window mean"
    po, pm = float(np.max(np.abs(oo))), float(np.max(np.abs(m[ok])))
    if po > 0:
        out.update({"fwc_obs_peak_m": po, "fwc_model_peak_m": pm, "fwc_ratio": pm / po})
    return out


# ------------------------------------------------------------------ station residuals (calibration export)

def clean_window(obs: np.ndarray, w0: int, w1: int, pre: int = 60, min_pre: int = 20) -> tuple[np.ndarray, str]:
    """The observed series over samples [w0, w1] on a cleaned record: single-sample spikes removed (``despike``)
    and a baseline subtracted, a straight line fitted to the ``pre`` samples before w0 when at least ``min_pre``
    of them are observed (residual tide, drift), else the median of the window's first 10 observed samples.
    Returns (series, baseline kind)."""
    x = despike(obs)
    o = x[w0:w1 + 1].copy()
    p0 = max(0, w0 - pre)
    tp = np.arange(p0, w0)
    yp = x[p0:w0]
    fin = np.isfinite(yp)
    if fin.sum() >= min_pre:
        a, b = np.polyfit(tp[fin], yp[fin], 1)
        return o - (a * np.arange(w0, w1 + 1) + b), "pre-window line"
    first = np.flatnonzero(np.isfinite(o))[:10]
    if first.size:
        return o - float(np.median(o[first])), "window-start median"
    return o, "none"


def acf(x: np.ndarray, max_lag: int | None = None) -> np.ndarray:
    """Autocorrelation of x at lags 0..max_lag (samples): mean removed over the finite samples, products summed over
    the pairs where both are finite, each lag normalised by its pair count and the variance."""
    x = np.asarray(x, float)
    fin = np.isfinite(x)
    n = x.size
    if fin.sum() < 3:
        return np.full(1, np.nan)
    y = np.where(fin, x - x[fin].mean(), 0.0)
    w = fin.astype(float)
    var = float(np.sum(y * y)) / fin.sum()
    max_lag = n // 2 if max_lag is None else min(max_lag, n - 1)
    out = np.full(max_lag + 1, np.nan)
    if var <= 0:
        return out
    for k in range(max_lag + 1):
        cnt = float(np.sum(w[:n - k] * w[k:]))
        if cnt > 0:
            out[k] = float(np.sum(y[:n - k] * y[k:])) / cnt / var
    return out


def acf_times(x: np.ndarray, max_lag: int | None = None) -> dict:
    """Correlation times of x in samples: ``efold`` = first lag where the autocorrelation falls below 1/e, ``zero``
    = its first zero crossing (both linearly interpolated; None if not reached within max_lag)."""
    r = acf(x, max_lag)

    def first_below(level: float) -> float | None:
        idx = np.flatnonzero(np.isfinite(r) & (r < level))
        if idx.size == 0 or idx[0] == 0:
            return None
        k = int(idx[0])
        r0, r1 = r[k - 1], r[k]
        return float((k - 1) + (r0 - level) / (r0 - r1)) if r0 != r1 else float(k)

    return {"efold": first_below(1.0 / math.e), "zero": first_below(0.0)}
