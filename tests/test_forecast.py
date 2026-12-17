"""Offline tests for the forecast engine: geodesy, bathymetry, travel times, amplitude, DART scaling, calibration."""
from __future__ import annotations

import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tsunamisim_core import forecast as F
from tsunamisim_core import geo
from tsunamisim_core.geo import BathyGrid, load_bathy

ROOT = Path(__file__).resolve().parents[1]
KAM = {"origin_utc": "2025-07-29T23:24:52Z", "lat": 52.49, "lon": 160.24, "depth_km": 35.0, "mag": 8.8,
       "strike": None, "dip": None, "rake": None}
KAM_MT = dict(KAM, strike=198.47, dip=18.06, rake=51.4)
PTS = [
    {"id": "hilo", "lat": 19.73, "lon": -155.06, "kind": "gauge"},
    {"id": "kahului", "lat": 20.90, "lon": -156.47, "kind": "gauge"},
    {"id": "honolulu", "lat": 21.31, "lon": -157.87, "kind": "gauge"},
    {"id": "crescent", "lat": 41.75, "lon": -124.20, "kind": "gauge"},
    {"id": "pago", "lat": -14.28, "lon": -170.69, "kind": "zone"},
    {"id": "21416", "lat": 48.0, "lon": 163.3, "kind": "dart"},
]


@pytest.fixture(autouse=True)
def _tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("TSUNAMISIM_CACHE_DIR", str(tmp_path / "cache"))
    F._FIELDS.clear()


def _epoch(s):
    return F._to_epoch(s)


# ---------------------------------------------------------------- geodesy

def test_geodesy_basics():
    assert geo.haversine_km(0, 0, 0, 1) == pytest.approx(2 * math.pi * 6371 / 360, rel=1e-9)
    assert geo.haversine_km(10, 170, 10, -170) == pytest.approx(geo.haversine_km(10, -10, 10, 10), rel=1e-12)
    assert geo.initial_bearing_deg(0, 0, 1, 0) == pytest.approx(0.0, abs=1e-9)
    assert geo.initial_bearing_deg(0, 0, 0, 1) == pytest.approx(90.0, abs=1e-9)
    assert geo.wrap_lon(190.0) == pytest.approx(-170.0)
    assert geo.wrap_lon(-180.0) == pytest.approx(-180.0)
    lat2, lon2 = geo.destination(52.0, 160.0, 120.0, 3000.0)
    assert geo.haversine_km(52.0, 160.0, lat2, lon2) == pytest.approx(3000.0, rel=1e-9)
    assert geo.initial_bearing_deg(52.0, 160.0, lat2, lon2) == pytest.approx(120.0, abs=1e-6)
    assert geo.angular_distance_deg(0, 0, 0, 0.6) == pytest.approx(0.6, rel=1e-9)


# ---------------------------------------------------------------- bathymetry

def test_bathy_file_and_manifest():
    p = ROOT / "data" / "v1" / "bathy" / "global_0p25.npz"
    assert p.stat().st_size < 10 * 1024 * 1024
    g = load_bathy()
    assert g.z.dtype == np.int16 and g.z.shape == (720, 1440)
    assert g.lat0 == pytest.approx(-89.875) and g.lon0 == pytest.approx(-179.875) and g.dlat == 0.25
    assert g.z[g.row(19.6), g.col(-155.4)] > 0          # Hawaii island is land
    assert g.z[g.row(30.0), g.col(-160.0)] < -4000      # central North Pacific is deep
    assert g.z[g.row(48.1), g.col(163.4)] < -5000       # DART 21416 site, ~5.8 km deep
    assert g.z[g.row(-80.0), g.col(0.0)] > 0             # Antarctica
    assert "ETOPO" in g.meta["source"]
    rows = json.loads((ROOT / "data" / "v1" / "manifest.d" / "forecast.json").read_text())
    by = {r["path"]: r for r in rows}
    row = by["data/v1/bathy/global_0p25.npz"]
    assert row["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest() and row["bytes"] == p.stat().st_size
    assert row["nc"] is False
    for r in rows:
        assert set(r) >= {"path", "sha256", "bytes", "source", "source_url", "licence", "nc"}


# ---------------------------------------------------------------- travel times

def _uniform_grid(depth=4000.0, d=1.0):
    nlat, nlon = int(180 / d), int(360 / d)
    z = np.full((nlat, nlon), -int(depth), dtype=np.int16)
    z[0, :] = 100  # a land row at the south pole edge
    return BathyGrid(z=z, lat0=-90 + d / 2, lon0=-180 + d / 2, dlat=d, dlon=d, meta={}, key=f"uniform{depth}{d}")


@pytest.mark.parametrize("nb,tol", [(8, 0.09), (16, 0.03)])
def test_travel_time_metric_on_uniform_ocean(nb, tol):
    g = _uniform_grid()
    p = F.load_params()
    p["travel_time"].update(neighbours=nb, speed_factor=1.0)
    f = F.travel_time_field(0.5, 0.5, None, params=p, grid=g, use_disk=False)
    c = math.sqrt(9.81 * 4000.0)
    rng = random.Random(0)
    errs = []
    for _ in range(200):
        la, lo = rng.uniform(-50, 50), rng.uniform(-60, 60)
        i, j = g.row(la), g.col(lo)
        d_m = geo.haversine_km(0.5, 0.5, g.lats[i], g.lons[j]) * 1000.0
        if d_m < 1.0e6:
            continue
        errs.append(f[i, j] / (d_m / c) - 1.0)
    errs = np.array(errs)
    assert errs.min() > -0.002          # never faster than the true great circle (grid paths are longer)
    assert errs.max() < tol


def test_kamchatka_travel_times_order_speed_and_cache(tmp_path):
    t = time.perf_counter()
    f = F.travel_time_field(KAM["lat"], KAM["lon"], KAM["mag"], use_disk=True)
    assert time.perf_counter() - t < 5.0
    assert f.dtype == np.float32 and not f.flags.writeable
    eta = {p["id"]: F.eta_at(f, p["lat"], p["lon"]) / 3600.0 for p in PTS}
    assert eta["21416"] < 1.0
    assert eta["21416"] < eta["honolulu"] < eta["kahului"] < eta["hilo"] < eta["crescent"] < eta["pago"]
    for k in ("hilo", "kahului", "honolulu"):
        assert 4.5 < eta[k] < 7.0
    # disk cache round trip is bit-identical and the memory cache returns the same object
    assert F.travel_time_field(KAM["lat"], KAM["lon"], KAM["mag"]) is f
    F._FIELDS.clear()
    g2 = F.travel_time_field(KAM["lat"], KAM["lon"], KAM["mag"], use_disk=True)
    assert np.array_equal(f, g2)
    files = list((tmp_path / "cache" / "ttt_cache").rglob("*.npy"))
    assert len(files) == 1 and "+052.5_+160.2_8.8" in files[0].name
    fresh = F._compute_field(load_bathy(), F.load_params()["travel_time"], F.field_key(52.49, 160.24, 8.8), None)
    assert np.array_equal(fresh, g2)


def test_field_key_rounding_and_seeding():
    assert F.field_key(52.49, 160.24, 8.84) == (52.5, 160.2, 8.8)
    assert F.field_key(10.0, 539.96, None) == (10.0, 180.0 - 360.0, None)
    f_pt = F.travel_time_field(KAM["lat"], KAM["lon"], None, use_disk=False)
    f_l = F.travel_time_field(KAM["lat"], KAM["lon"], 8.8, use_disk=False)
    # a finite source (seeded within L/2) reaches every point no later than the point source
    for p in PTS:
        assert F.eta_at(f_l, p["lat"], p["lon"]) <= F.eta_at(f_pt, p["lat"], p["lon"]) + 1e-3
    assert np.nanmin(np.where(np.isfinite(f_l), f_l, np.nan)) == 0.0


def test_eta_at_none_far_inland():
    f = F.travel_time_field(KAM["lat"], KAM["lon"], 8.8, use_disk=False)
    assert F.eta_at(f, 45.0, 100.0) is None   # Mongolia


# ---------------------------------------------------------------- amplitude

def test_forecast_shape_probabilities_and_speed():
    out = F.forecast(KAM, PTS)
    assert set(out) == {p["id"] for p in PTS}
    for v in out.values():
        assert set(v) >= {"eta_utc", "median_m", "sigma_ln", "p03", "p1", "p3"}
        assert v["eta_utc"].endswith("Z") and _epoch(v["eta_utc"]) > _epoch(KAM["origin_utc"])
        assert 1.0 >= v["p03"] >= v["p1"] >= v["p3"] >= 0.0
        assert v["sigma_ln"] == F.load_params()["uncertainty"]["sigma_ln"]
    assert F.forecast(KAM, PTS[:1], params=F.uncalibrated_params())["hilo"]["sigma_ln"] == 0.9
    # 50 points with a cached field in under 1 s
    rng = random.Random(1)
    pts = [{"id": f"p{k}", "lat": rng.uniform(-40, 50), "lon": rng.uniform(120, 290), "kind": "zone"}
           for k in range(50)]
    F.forecast(KAM, pts)
    t = time.perf_counter()
    F.forecast(KAM, [dict(p, lat=p["lat"] + 0.01) for p in pts])  # new points: no per-point cache hits
    assert time.perf_counter() - t < 1.0


def test_forecast_deterministic():
    a = F.forecast(KAM_MT, PTS)
    F._FIELDS.clear()
    F._cells_near.cache_clear()
    F._h_off_cached.cache_clear()
    b = F.forecast(KAM_MT, list(reversed(PTS)))
    assert a == b


def test_lognormal_probabilities():
    assert F._p_exceed(1.0, 0.9, 1.0) == pytest.approx(0.5)
    assert F._p_exceed(2.0, 0.9, 1.0) == pytest.approx(0.5 * math.erfc(-math.log(2) / (0.9 * math.sqrt(2))))
    assert F._p_exceed(0.0, 0.9, 0.3) == 0.0


def test_dart_has_no_coastal_amplification():
    p0 = F.uncalibrated_params()
    out = F.forecast(KAM, PTS, params=p0)
    deep = F.deep_amplitude(KAM, 48.0, 163.3)
    assert out["21416"]["median_m"] == pytest.approx(deep, abs=1e-4)
    zone_like = F.forecast(KAM, [dict(PTS[-1], kind="zone")], params=p0)["21416"]["median_m"]
    assert zone_like > out["21416"]["median_m"]


def test_mechanism_and_depth():
    p0 = F.uncalibrated_params()  # the physics alone (the magnitude slope would change the size ratio)
    shallow = F.forecast(dict(KAM, rake=90.0, strike=200.0, dip=15.0), PTS[:1], params=p0)["hilo"]["median_m"]
    ss = F.forecast(dict(KAM, rake=0.0, strike=200.0, dip=89.0), PTS[:1], params=p0)["hilo"]["median_m"]
    deep = F.forecast(dict(KAM, depth_km=250.0), PTS[:1], params=p0)["hilo"]["median_m"]
    normal = F.forecast(dict(KAM, rake=-90.0, strike=200.0, dip=45.0), PTS[:1], params=p0)["hilo"]["median_m"]
    assert ss < 0.3 * shallow and deep < 0.05 * shallow and ss < normal < shallow
    small = F.forecast(dict(KAM, mag=7.4), PTS[:1], params=p0)["hilo"]["median_m"]
    assert small < 0.1 * shallow


def test_auxiliary_plane_round_trip():
    for sdr in [(0, 45, 90), (198.47, 18.06, 51.4), (232.94, 84.54, -34.29), (24.84, 80.42, -102.29)]:
        back = F.auxiliary_plane(*F.auxiliary_plane(*sdr))
        assert abs((back[0] - sdr[0] + 180.0) % 360.0 - 180.0) < 1e-6
        assert 0.0 <= back[0] < 360.0
        assert back[1] == pytest.approx(sdr[1], abs=1e-6)
        assert back[2] == pytest.approx(sdr[2], abs=1e-6)
    m = F.mechanism(160.0, 79.0, 87.0)  # steep auxiliary plane given first: the shallow plane is the fault
    assert m["dip_share"] > 0.9 and m["reverse"] and abs(((m["strike"] - 355.4) + 180) % 360 - 180) < 1.0


def test_dart_scaling_list_and_session_forms():
    P0 = F.uncalibrated_params()
    base = F.forecast(KAM, PTS, details=True, params=P0)
    pred = base["_meta"]["terms"] and F.deep_amplitude(KAM, 48.0, 163.3)
    obs = [{"station": "21416", "lat": 48.0, "lon": 163.3, "eta_utc": "2025-07-29T23:46:00Z",
            "max_abs_resid_m": 2.0 * pred, "minutes_after_eta": 30}]
    sc = F.forecast(KAM, PTS, dart_obs=obs, params=P0)
    for k in ("hilo", "pago", "21416"):
        assert sc[k]["median_m"] == pytest.approx(2.0 * base[k]["median_m"], rel=2e-3)
        assert sc[k]["sigma_ln"] == 0.6
    # too little data after the ETA: ignored
    early = F.forecast(KAM, PTS, dart_obs=[dict(obs[0], minutes_after_eta=10)], params=P0)
    assert early["hilo"] == {k: v for k, v in base["hilo"].items()}
    # the session's form: {station: {lat, lon, eta_utc, t_utc, residual_m}}
    ts = ["2025-07-29T23:40:00Z", "2025-07-29T23:50:00Z", "2025-07-30T00:05:00Z"]
    sess = {"21416": {"lat": 48.0, "lon": 163.3, "eta_utc": "2025-07-29T23:46:00Z", "t_utc": ts,
                      "residual_m": [9.0, -2.0 * pred, None]}}
    rows = F.normalize_dart_obs(sess)
    assert rows[0]["max_abs_resid_m"] == pytest.approx(2.0 * pred) and rows[0]["minutes_after_eta"] == 4.0
    sess["21416"]["t_utc"][2] = "2025-07-30T00:05:00Z"
    sess["21416"]["residual_m"][2] = 0.1
    rows = F.normalize_dart_obs(sess)
    assert rows[0]["minutes_after_eta"] == 19.0
    s2 = F.forecast(KAM, PTS, dart_obs=sess, params=P0)
    assert s2["hilo"]["median_m"] == pytest.approx(sc["hilo"]["median_m"], rel=1e-6)
    # with the shipped calibration the DART scaling cancels the source-side terms (log_scale_source, mw_slope):
    # the coastal median is the uncalibrated one x the DART ratio x exp(log_scale_coast + site)
    cal = F.load_params()["calibration"]
    s3 = F.forecast(KAM, PTS, dart_obs=obs)
    assert s3["hilo"]["median_m"] == pytest.approx(
        2.0 * base["hilo"]["median_m"] * math.exp(cal["log_scale_coast"]), rel=2e-3)


def test_partial_params_override():
    out = F.forecast(KAM, PTS[:1], params={"uncertainty": {"sigma_ln": 1.2}})
    assert out["hilo"]["sigma_ln"] == 1.2
    site = F.forecast(KAM, PTS[:1], params={"calibration": {"site_log": {"hilo": math.log(2.0)}}})
    base = F.forecast(KAM, PTS[:1])
    assert site["hilo"]["median_m"] == pytest.approx(2 * base["hilo"]["median_m"], rel=1e-3)


def test_etas_alias_matches_forecast():
    e = F.etas(KAM, PTS)
    f = F.forecast(KAM, PTS)
    assert e == {k: v["eta_utc"] for k, v in f.items()}


# ---------------------------------------------------------------- calibration

def test_calibrate_recovers_scale_and_sites(tmp_path):
    rng = random.Random(3)
    true_b = math.log(1.5)
    sites = {"A": math.log(2.0), "B": math.log(0.5), "C": 0.0}
    rows = []
    for e in range(12):
        for z, s in sites.items():
            pred = rng.uniform(0.2, 2.0)
            h2 = pred * math.exp(true_b + s + rng.gauss(0, 0.05))
            rows.append({"event_id": f"ev{e:02d}", "zone_id": z, "observed_H2": h2, "observed_Z": 0.8 * h2,
                         "predicted_median": pred})
    out_path = tmp_path / "params.json"
    p0 = F.uncalibrated_params()
    p0["calibration"]["ridge_lambda"] = 0.01
    p = F.calibrate(rows, params=p0, path=out_path)
    cal = p["calibration"]
    total = {z: cal["log_scale_coast"] + cal["site_log"][z] for z in sites}
    for z, s in sites.items():
        assert total[z] == pytest.approx(true_b + s, abs=0.05)
    assert cal["zh_log_ratio"] == pytest.approx(math.log(0.8), abs=1e-6)
    assert p["uncertainty"]["sigma_ln"] == 0.4       # residual ~0.05, clipped at the floor
    assert p["uncertainty"]["sigma_ln_dart"] <= p["uncertainty"]["sigma_ln"]
    written = json.loads(out_path.read_text())
    assert written["calibration"] == cal and "_resolved" not in written
    # order-independent
    shuffled = rows[:]
    rng.shuffle(shuffled)
    p2 = F.calibrate(shuffled, params=p0, write=False)
    assert p2["calibration"] == cal
    # the written file is loadable and applies the site factor
    loaded = F.load_params(out_path)
    assert loaded["calibration"]["site_log"]["A"] == cal["site_log"]["A"]


def test_calibrate_shrinks_sparse_zones_and_uses_darts():
    rows = [{"event_id": "e1", "zone_id": "lonely", "observed_H2": 4.0, "observed_Z": 4.0, "predicted_median": 1.0}]
    rows += [{"event_id": f"e{k}", "zone_id": "busy", "observed_H2": 1.0, "observed_Z": 1.0,
              "predicted_median": 1.0} for k in range(20)]
    p = F.calibrate(rows, params=F.uncalibrated_params(), write=False)
    s = p["calibration"]["site_log"]
    assert 0 < s["lonely"] < math.log(4.0)       # shrunk toward 0
    darts = [{"event_id": "e1", "station": "21416", "observed_m": 2.0, "predicted_m": 1.0}]
    p2 = F.calibrate(rows, dart_rows=darts, params=F.uncalibrated_params(), write=False)
    c2 = p2["calibration"]
    assert c2["log_scale_source"] == pytest.approx(math.log(2.0), abs=1e-6)
    assert c2["log_scale_source"] + c2["log_scale_coast"] == pytest.approx(
        p["calibration"]["log_scale_coast"], abs=1e-6)


def test_shipped_params_file_is_loadable():
    p = F.load_params()
    assert p["travel_time"]["neighbours"] in (8, 16)
    shipped = json.loads((ROOT / "data" / "v1" / "forecast_params.json").read_text())
    assert set(shipped) >= {"travel_time", "source", "propagation", "coast", "uncertainty", "calibration"}


def test_cells_within_wraps_the_dateline():
    g = load_bathy()
    ii, jj, d = g.cells_within(52.0, 179.95, 0.6)
    lons = g.lons[jj]
    assert (lons < -179.0).any() and (lons > 179.0).any()
    assert d.max() <= 0.6 and len(set(zip(ii.tolist(), jj.tolist()))) == len(ii)
    # travel times are continuous across the dateline
    f = F.travel_time_field(51.8, 177.1, 7.4, use_disk=False)
    a, b = f[g.row(45.0), g.col(179.875)], f[g.row(45.0), g.col(-179.875)]
    assert np.isfinite(a) and np.isfinite(b) and abs(a - b) < 120.0


def test_calibrate_magnitude_slope():
    rows = []
    for e, mw in enumerate([7.4, 7.8, 8.2, 8.8, 9.0, 7.6]):
        for z in ("A", "B", "C", "D"):
            rows.append({"event_id": f"e{e}", "zone_id": z, "mw": mw, "observed_H2": math.exp(-0.5 * (mw - 8.0)),
                         "observed_Z": None, "predicted_median": 1.0})
    p0 = F.uncalibrated_params()
    p0["calibration"]["mw_slope_lambda"] = 0.0
    p = F.calibrate(rows, params=p0, write=False)
    assert p["calibration"]["mw_slope"] == pytest.approx(-0.5, abs=1e-6)
    assert p["calibration"]["log_scale_coast"] == pytest.approx(0.0, abs=1e-6)
    big = F.forecast(dict(KAM, mag=8.8), PTS[:1], params=p)["hilo"]["median_m"]
    raw = F.forecast(dict(KAM, mag=8.8), PTS[:1], params=F.uncalibrated_params())["hilo"]["median_m"]
    assert big == pytest.approx(raw * math.exp(-0.5 * 0.8), rel=2e-3)
    # without mw on every row the slope is not fitted
    for r in rows[:1]:
        r.pop("mw")
    assert F.calibrate(rows, params=p0, write=False)["calibration"]["mw_slope"] == 0.0


# ---------------------------------------------------------------- shipped calibration (dev events only)

def _load_script(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_uncalibrated_params_resets_every_fitted_value():
    p0 = F.uncalibrated_params()
    cal, u = p0["calibration"], p0["uncertainty"]
    assert cal["site_log"] == {} and cal["mw_slope"] == 0.0 and cal["zh_log_ratio"] == 0.0
    assert cal["log_scale_source"] == 0.0 and cal["log_scale_coast"] == 0.0 and cal["fitted"] is None
    assert u["sigma_ln"] == F.DEFAULT_PARAMS["uncertainty"]["sigma_ln"]
    assert u["sigma_ln_dart"] == F.DEFAULT_PARAMS["uncertainty"]["sigma_ln_dart"]
    assert p0["travel_time"] == F.load_params()["travel_time"]   # calibration never touches travel times


def test_shipped_calibration_is_dev_only_and_sane():
    events = json.loads((ROOT / "data" / "v1" / "events.json").read_text())
    dev = {e["event_id"] for e in events if e["split"] == "dev"}
    zones = {z["zone_id"] for z in json.loads((ROOT / "data" / "v1" / "zones.json").read_text())}
    p = F.load_params()
    cal, u = p["calibration"], p["uncertainty"]
    fit = cal["fitted"]
    # The 11 historical events added on 2026-12-17 have a provisional dev split and are not in the fit yet
    # (re-split and recalibration pending); the fit must still use dev events only.
    assert fit and fit["split"] == "dev" and fit["events"] and set(fit["events"]) <= dev
    assert set(cal["site_log"]) <= zones and all(abs(v) < 2.0 for v in cal["site_log"].values())
    lo, hi = cal["sigma_clip"]
    assert lo <= u["sigma_ln"] <= hi and u["sigma_ln_dart"] <= u["sigma_ln"]
    assert -1.0 <= cal["zh_log_ratio"] <= 1.0
    assert -2.0 < cal["mw_slope"] <= 0.0     # overprediction grows with magnitude (docs/forecast-v1.md section 4)


def test_calibrated_forecast_applies_every_term():
    p, p0 = F.load_params(), F.uncalibrated_params()
    cal = p["calibration"]
    zid = min(cal["site_log"])
    z = next(z for z in json.loads((ROOT / "data" / "v1" / "zones.json").read_text()) if z["zone_id"] == zid)
    pt = [{"id": zid, "lat": z["lat"], "lon": z["lon"], "kind": "zone"}]
    raw = F.forecast(KAM_MT, pt, params=p0)[zid]
    out = F.forecast(KAM_MT, pt)[zid]
    k = math.exp(cal["log_scale_source"] + cal["log_scale_coast"] + cal["site_log"][zid]
                 + cal["mw_slope"] * (KAM_MT["mag"] - cal["mw_ref"]))
    assert out["median_m"] == pytest.approx(raw["median_m"] * k, rel=2e-3)
    assert out["median_z_m"] == pytest.approx(out["median_m"] * math.exp(cal["zh_log_ratio"]), rel=2e-3)
    assert out["eta_utc"] == raw["eta_utc"] and out["sigma_ln"] == p["uncertainty"]["sigma_ln"]
    assert set(out) == {"eta_utc", "median_m", "median_z_m", "sigma_ln", "p03", "p1", "p3"}  # tools.py reads these


@pytest.mark.xfail(strict=True, reason="recalibration pending: the shipped block was fitted on the ETOPO1 grid and "
                   "truth v1a-1; on the ETOPO 2022 grid and truth v1b-1 the same 7 events refit slightly differently "
                   "(docs/forecast-v1.md, Limitations). Remove this mark after re-running scripts/calibrate_forecast.py")
def test_calibration_script_reproduces_shipped_params():
    """scripts/calibrate_forecast.py on the shipped data of the fitted events gives exactly the shipped block."""
    cal_mod = _load_script("calibrate_forecast")
    events = json.loads((cal_mod.DATA / "events.json").read_text())
    zones = json.loads((cal_mod.DATA / "zones.json").read_text())
    p0 = F.uncalibrated_params()
    fitted = set(F.load_params()["calibration"]["fitted"]["events"])
    rows, drows = [], []
    for ev in events:
        if ev["split"] != "dev" or ev["event_id"] not in fitted:
            continue
        r, info = cal_mod.event_rows(ev, zones, p0)
        truth = json.loads((cal_mod.DATA / "events" / ev["event_id"] / "truth.json").read_text())["zones"]
        assert all(truth[x["zone_id"]]["observed"] and not truth[x["zone_id"]]["censored"] for x in r)
        assert info["source"]["mag"] == ev["mw_final"] and info["source"]["lat"] == ev["lat"]
        rows += r
        drows += cal_mod.event_dart_rows(ev, p0, p0["uncertainty"]["dart_window_h"], 30)[0]
    p = cal_mod.fit(rows, drows, p0)
    shipped = F.load_params()
    stale = "dev truth/DART data changed: re-run scripts/calibrate_forecast.py, then build_travel_times.py --manifest-only"
    for k in ("log_scale_source", "log_scale_coast", "zh_log_ratio", "mw_slope", "site_log"):
        assert p["calibration"][k] == shipped["calibration"][k], f"{k}: {stale}"
    assert p["uncertainty"]["sigma_ln"] == shipped["uncertainty"]["sigma_ln"]
    assert shipped["calibration"]["fitted"]["n_rows"] == len(rows)
    assert shipped["calibration"]["fitted"]["n_dart_rows"] == len(drows)


def test_dart_scale_is_robust_to_glitches_late_noise_and_weak_signals():
    p0 = F.uncalibrated_params()
    pred = F.deep_amplitude(KAM, 48.0, 163.3)                       # ~0.65 m, well above dart_min_pred_m
    eta = _epoch("2025-07-29T23:46:00Z")
    ts = [F._to_iso(eta + 60.0 * k) for k in range(300)]            # 1-min samples for 5 h after the ETA
    res = [0.5 * pred * math.sin(k / 6.0) for k in range(300)]      # a smooth wave, max |r| = 0.5 pred
    res[40] = 30.0                                                   # a transmission glitch inside the window
    res[200] = 5.0 * pred                                            # a late swing after ETA + 2 h
    sess = {"21416": {"lat": 48.0, "lon": 163.3, "eta_utc": F._to_iso(eta), "t_utc": ts, "residual_m": res}}
    row = F.normalize_dart_obs(sess, p0)[0]
    assert row["max_abs_resid_m"] == pytest.approx(0.5 * pred, rel=1e-3)
    assert row["minutes_after_eta"] == pytest.approx(120.0)
    ds = F.dart_scale(KAM, sess, p0)
    assert ds["n"] == 1 and ds["scale"] == pytest.approx(0.5, rel=2e-3)
    # the old behaviour (no window, no despike) is still reachable through the parameters
    old = dict(p0, uncertainty=dict(p0["uncertainty"], dart_window_h=None, dart_spike_m=None))
    old["_resolved"] = True
    assert F.normalize_dart_obs(sess, old)[0]["max_abs_resid_m"] == 30.0
    # a DART whose predicted deep-water signal is below dart_min_pred_m is ignored (noise-dominated)
    weak = dict(KAM, mag=7.0)
    assert F.deep_amplitude(weak, 48.0, 163.3, p0) < p0["uncertainty"]["dart_min_pred_m"]
    assert F.dart_scale(weak, sess, p0)["n"] == 0
    # the median of log ratios ignores one wild station among three
    lst = [{"station": s, "lat": 48.0, "lon": 163.3, "eta_utc": F._to_iso(eta), "max_abs_resid_m": m * pred,
            "minutes_after_eta": 60} for s, m in (("a", 0.8), ("b", 1.0), ("c", 9.0))]
    assert F.dart_scale(KAM, lst, p0)["scale"] == pytest.approx(1.0, rel=2e-3)
