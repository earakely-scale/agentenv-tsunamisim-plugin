"""Hindcast metrics: modelled vs observed DART records and tide-gauge zones (docs/v2/hindcast.md).

DART (deep water, linear regime, the solver's cleanest test):
  - observed residual = DART height minus V1's tide fit on the 3 days before the origin
    (``tsunamisim_core.dart.residual``), transmission spikes dropped, averaged into 1-minute bins (15-s samples are
    averaged, which also damps seismic noise);
  - observed minutes before the seismic coda has passed (distance / 3.5 km/s + 10 min) are dropped: near-field
    DART pressure records ring with seismic and coseismic signals that are not sea-surface waves;
  - model onset t_m0 = first minute with |eta| >= 10 % of the station's 24-h maximum modelled |eta|;
  - first-wave window W = [t_m0 - 10 min, t_m0 + 120 min] (V1's DART window is 2 h);
  - baseline: each series minus its median over the pre-arrival part of W (at least 5 observed minutes before
    t_m0, else W's first 10 observed minutes), so a tide-fit offset does not count as wave;
  - peak ratio = max |model| / max |observed| over W, used only when >= 80 % of W's minutes have observed bins and
    the observed peak exceeds 3 x the pre-origin noise and 2 cm;
  - the observed window must not be noise-dominated: its roughness, rms of the 1-min differences over the standard
    deviation (consecutive observed minutes; white noise gives sqrt 2, a sine of 6-min period 1.0, tsunami first
    waves at DARTs 0.2-1.0), must be at most 1.2 (added 2026-12-18 for M1: two records whose 1-min residual rings
    by +/- 0.1-0.8 m for an hour after the seismic mask, Chignik 46403 and Haida Gwaii 46413, passed the
    pre-origin noise test);
  - stations west of 125E and south of 5S (Indian Ocean side of Indonesia and Australia) are left out: the Pacific
    domain does not contain their wave paths;
  - arrival: the lag L (minutes, sub-minute by parabolic interpolation) maximising the normalised cross-correlation of
    observed and modelled series over the first-wave part of W, [t_m0 - 10 min, t_m0 + 60 min], within +/- 20 min; arrival error = -L / observed travel time, where the
    observed travel time is t_m0 + L - origin (negative = model early); reported only when the correlation is at
    least 0.6 and L is not at the edge of the search range.

Tide-gauge zones (V1 truth): for every zone observed in truth.json, the model's H2 and Z (same definitions and
0.02 m zig-zag as truth) over the zone's truth window [T_onset, T_onset + 12 h] clipped to the run; Aida's K and kappa
over zones with observed H2 >= 0.3 m: log K = mean log(O/M), log kappa = std of log(O/M) (population form). Zones are
left out when censored, when the observed largest swing ends after the run, or when the gauge is outside the grid.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from tsunamisim_core import dart as v1dart
from tsunamisim_core.truth import zigzag_extrema

ONSET_FRAC = 0.10
ARRIVAL_AFTER_MIN = 60
WIN_BEFORE_MIN = 10
WIN_AFTER_MIN = 120
MIN_COVERAGE = 0.8
MAX_LAG_MIN = 20
MIN_XCORR = 0.6
SEISMIC_KM_S = 3.5
SEISMIC_PAD_MIN = 10.0
OBS_MIN_PEAK_M = 0.02
MAX_ROUGHNESS = 1.2
GAUGE_MIN_H2 = 0.3


def iso_epoch(s: str) -> float:
    from datetime import UTC, datetime

    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC).timestamp()


# ------------------------------------------------------------------ Aida

def aida(obs, mod) -> dict:
    """Aida (1978) K and kappa of observed over modelled amplitudes. Pairs with a non-positive value are left out."""
    o = np.asarray(obs, dtype=float)
    m = np.asarray(mod, dtype=float)
    ok = np.isfinite(o) & np.isfinite(m) & (o > 0) & (m > 0)
    if not ok.any():
        return {"n": 0, "K": None, "kappa": None}
    lr = np.log(o[ok] / m[ok])
    mu = float(lr.mean())
    sd = float(math.sqrt(max(0.0, float(np.mean(lr * lr)) - mu * mu)))
    return {"n": int(ok.sum()), "K": math.exp(mu), "kappa": math.exp(sd)}


# ------------------------------------------------------------------ DART

def dart_observed_minutes(rec: dict, origin: float, t_end: float) -> tuple[np.ndarray, np.ndarray, float | None]:
    """(minute index since origin, mean residual in that minute, pre-origin residual std) from a V1 DART record."""
    r = v1dart.residual(rec, now=t_end + 86400.0, origin=origin)
    t, res, spike = r["t"], r["residual"], r["spike"]
    ok = np.isfinite(res) & ~spike
    pre = ok & (t < origin) & (t >= origin - 86400.0)
    sigma = float(np.std(res[pre])) if pre.sum() >= 8 else None
    post = ok & (t >= origin) & (t <= t_end)
    k = np.floor((t[post] - origin) / 60.0).astype(np.int64)
    if k.size == 0:
        return np.zeros(0, np.int64), np.zeros(0), sigma
    uk, inv = np.unique(k, return_inverse=True)
    sums = np.bincount(inv, weights=res[post])
    cnt = np.bincount(inv)
    return uk, sums / cnt, sigma


def seismic_mask_min(rec: dict) -> float | None:
    """Minutes after the origin before which the DART record is seismic coda, not sea surface."""
    if rec.get("distance_km") is None:
        return None
    return float(rec["distance_km"]) / SEISMIC_KM_S / 60.0 + SEISMIC_PAD_MIN


def dart_observed_series(rec: dict, origin: float, n: int) -> tuple[np.ndarray, float | None]:
    """Observed residual per minute since origin, minutes 0 .. n-1 (NaN where missing or in the seismic coda),
    and the pre-origin noise std: exactly the series :func:`dart_compare` compares with a run of n minutes."""
    mk, mv, sigma = dart_observed_minutes(rec, origin, origin + 60.0 * (n - 1))
    obs = np.full(n, np.nan)
    sel = (mk >= 0) & (mk < n)
    obs[mk[sel]] = mv[sel]
    t_seis = seismic_mask_min(rec)
    if t_seis is not None:
        obs[: min(n, math.ceil(t_seis))] = np.nan
    return obs, sigma


def window_roughness(x: np.ndarray) -> float | None:
    """rms of the 1-min differences (consecutive observed minutes) over the standard deviation of the observed
    minutes; None with fewer than 10 differences."""
    d = np.diff(x)
    okd = np.isfinite(d)
    okv = np.isfinite(x)
    if okd.sum() < 10:
        return None
    sd = float(np.std(x[okv]))
    return float(np.sqrt(np.mean(d[okd] ** 2))) / sd if sd > 0 else None


def _xcorr_lag(o: np.ndarray, m: np.ndarray, max_lag: int) -> tuple[float | None, float | None]:
    """Lag L (minutes) maximising corr(o(t), m(t - L)) over valid samples of o; parabolic refinement."""
    best = []
    n = o.size
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            a, b = o[lag:], m[: n - lag]
        else:
            a, b = o[: n + lag], m[-lag:]
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 10:
            best.append(-np.inf)
            continue
        aa, bb = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
        den = math.sqrt(float(np.sum(aa * aa)) * float(np.sum(bb * bb)))
        best.append(float(np.sum(aa * bb)) / den if den > 0 else -np.inf)
    c = np.array(best)
    k = int(np.argmax(c))
    if not np.isfinite(c[k]):
        return None, None
    lag = float(k - max_lag)
    if 0 < k < c.size - 1 and np.isfinite(c[k - 1]) and np.isfinite(c[k + 1]):
        den = c[k - 1] - 2 * c[k] + c[k + 1]
        if den < 0:
            lag += 0.5 * (c[k - 1] - c[k + 1]) / den
    return lag, float(c[k])


def dart_compare(rec: dict, t_s: np.ndarray, eta: np.ndarray, origin: float) -> dict:
    """Compare one DART record with the modelled series (t_s seconds after origin, 1-min sampling)."""
    out = {"station": str(rec["station"]), "distance_km": rec.get("distance_km")}
    lon360 = float(rec.get("lon", 0.0)) % 360.0
    if lon360 < 125.0 and float(rec.get("lat", 0.0)) < -5.0:
        out["status"] = "Indian Ocean station (wave path outside the Pacific domain)"
        return out
    n = t_s.size
    a = float(np.max(np.abs(eta)))
    out["model_max_24h_m"] = a
    if a < 1e-3:
        out["status"] = "model signal < 1 mm"
        return out
    i0 = int(np.flatnonzero(np.abs(eta) >= ONSET_FRAC * a)[0])
    out["model_onset_min"] = i0
    w0, w1 = max(0, i0 - WIN_BEFORE_MIN), min(n - 1, i0 + WIN_AFTER_MIN)
    if abs(float(t_s[-1]) - 60.0 * (n - 1)) > 1e-6:
        raise ValueError("dart_compare expects 1-min samples from the origin")
    obs, sigma = dart_observed_series(rec, origin, n)
    t_seis = seismic_mask_min(rec)
    if t_seis is not None:
        out["seismic_mask_min"] = round(t_seis, 1)
    ow, mw = obs[w0:w1 + 1].copy(), eta[w0:w1 + 1].copy()
    pre = np.flatnonzero(np.isfinite(ow[: i0 - w0]))
    base_idx = pre if pre.size >= 5 else np.flatnonzero(np.isfinite(ow))[:10]
    if base_idx.size:
        ob, mb = float(np.median(ow[base_idx])), float(np.median(mw[base_idx]))
        ow -= ob
        mw -= mb
        out["obs_baseline_m"] = round(ob, 4)
    cov = float(np.isfinite(ow).mean())
    out.update({"window_min": [w0, w1], "obs_coverage": round(cov, 3),
                "obs_noise_m": None if sigma is None else round(sigma, 4)})
    mod_peak = float(np.max(np.abs(mw)))
    out["model_peak_m"] = mod_peak
    if cov < MIN_COVERAGE:
        out["status"] = "observed record too sparse in the window (no event-mode data)"
        return out
    obs_peak = float(np.nanmax(np.abs(ow)))
    out["obs_peak_m"] = obs_peak
    floor = max(OBS_MIN_PEAK_M, 3.0 * (sigma or 0.0))
    if obs_peak < floor:
        out["status"] = f"observed peak below max(2 cm, 3 x noise) = {floor:.3f} m"
        return out
    rough = window_roughness(ow)
    out["obs_roughness"] = None if rough is None else round(rough, 3)
    if rough is not None and rough > MAX_ROUGHNESS:
        out["status"] = f"observed window noise-dominated (roughness {rough:.2f} > {MAX_ROUGHNESS})"
        return out
    out["peak_ratio"] = mod_peak / obs_peak
    na = min(ow.size, i0 - w0 + ARRIVAL_AFTER_MIN + 1)
    lag, corr = _xcorr_lag(ow[:na], mw[:na], MAX_LAG_MIN)
    out["xcorr"] = corr
    if lag is not None and corr is not None and corr >= MIN_XCORR and abs(lag) < MAX_LAG_MIN - 0.5:
        tt_obs_min = i0 + lag
        out["lag_min"] = lag
        out["obs_travel_min"] = tt_obs_min
        out["arrival_err_pct"] = -lag / tt_obs_min * 100.0 if tt_obs_min > 0 else None
    elif lag is not None:
        out["lag_min_unresolved"] = lag
    out["status"] = "ok"
    return out


# ------------------------------------------------------------------ gauges

def h2_z(t: np.ndarray, x: np.ndarray, zigzag_m: float = 0.02) -> tuple[float, float]:
    _, ex = zigzag_extrema(t, x, zigzag_m)
    h2 = float(np.max(np.abs(np.diff(ex))) / 2.0) if ex.size >= 2 else 0.0
    fin = np.isfinite(x)
    z = float(max(0.0, np.max(x[fin]))) if fin.any() else 0.0
    return h2, z


def gauge_compare(zone_id: str, tz: dict, t_s: np.ndarray, eta: np.ndarray, origin: float, station: dict) -> dict:
    out = {"zone": zone_id, "gauge": tz.get("gauge"), "obs_H2": tz.get("H2"), "obs_Z": tz.get("Z"),
           "cell_depth_m": station["depth_m"], "cell_offset_km": round(station["offset_km"], 2)}
    if tz.get("censored"):
        out["status"] = "censored gauge (observed value is a lower bound)"
        return out
    t_on = iso_epoch(tz["T_onset"]) - origin
    t1 = min(t_on + 12 * 3600.0, float(t_s[-1]))
    out["window_s"] = [t_on, t1]
    ms = tz.get("max_swing") or {}
    if ms.get("t2") and iso_epoch(ms["t2"]) - origin > float(t_s[-1]):
        out["status"] = "observed largest swing ends after the run"
        return out
    if t1 - t_on < 3600.0:
        out["status"] = "less than 1 h of the truth window inside the run"
        return out
    w = (t_s >= t_on) & (t_s <= t1)
    h2, z = h2_z(t_s[w], eta[w])
    out.update({"model_H2": h2, "model_Z": z, "window_frac_in_run": round((t1 - t_on) / (12 * 3600.0), 3)})
    out["ratio_H2"] = h2 / tz["H2"] if tz.get("H2") else None
    out["status"] = "ok"
    return out


# ------------------------------------------------------------------ one event

def event_metrics(run_dir: str | Path, v1_data: str | Path) -> dict:
    from .hindcast import read_npz

    run_dir = Path(run_dir)
    run = json.loads((run_dir / "run.json").read_text())
    arr = read_npz(run_dir / "series.npz")
    t_s, eta = arr["t_s"], arr["eta"]
    eid = run["event_id"]
    origin = iso_epoch(run["origin_utc"])
    edir = Path(v1_data) / "events" / eid
    idx = {s["id"]: k for k, s in enumerate(run["stations"])}
    darts = []
    for p in sorted((edir / "dart").glob("*.json")):
        rec = json.loads(p.read_text())
        sid = f"dart:{rec['station']}"
        if sid not in idx:
            darts.append({"station": rec["station"], "status": "outside the grid"})
            continue
        d = dart_compare(rec, t_s, eta[idx[sid]], origin)
        d["cell_depth_m"] = run["stations"][idx[sid]]["depth_m"]
        darts.append(d)
    truth = json.loads((edir / "truth.json").read_text())
    gauges = []
    for zid in sorted(truth["zones"]):
        tz = truth["zones"][zid]
        if not tz.get("observed"):
            continue
        gid = tz.get("gauge")
        if gid not in idx:
            gauges.append({"zone": zid, "gauge": gid, "obs_H2": tz.get("H2"), "status": "gauge not in the run"})
            continue
        gauges.append(gauge_compare(zid, tz, t_s, eta[idx[gid]], origin, run["stations"][idx[gid]]))
    ok_d = [d for d in darts if d.get("status") == "ok"]
    gate_g = [g for g in gauges if g.get("status") == "ok" and (g.get("obs_H2") or 0) >= GAUGE_MIN_H2]
    a = aida([g["obs_H2"] for g in gate_g], [g["model_H2"] for g in gate_g])
    # A gate gauge whose modelled series never swings by the zig-zag threshold has H2 = 0: log(O/M) is undefined,
    # so Aida leaves it out. Count it here so that the omission is visible (it is a model failure, not a pass).
    a["n_model_flat"] = sum(1 for g in gate_g if not (g.get("model_H2") or 0.0) > 0.0)
    arr = [d["arrival_err_pct"] for d in ok_d if d.get("arrival_err_pct") is not None]
    summary = {
        "n_dart_ok": len(ok_d),
        "dart_peak_ratio_median": float(np.median([d["peak_ratio"] for d in ok_d])) if ok_d else None,
        "dart_within_20pct": sum(1 for d in ok_d if 0.8 <= d["peak_ratio"] <= 1.2),
        "n_dart_arrival": len(arr),
        "dart_arrival_err_pct_median": float(np.median(arr)) if arr else None,
        "dart_arrival_within_3pct": sum(1 for e in arr if abs(e) <= 3.0),
        "gauge_aida_H2": a,
    }
    return {"event_id": eid, "tag": run_dir.parent.name, "d_deg": run["grid"]["d_deg"], "dt_s": run["dt_s"],
            "summary": summary, "darts": darts, "gauges": gauges}
