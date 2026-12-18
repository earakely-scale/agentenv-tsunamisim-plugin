"""V2 hindcast metrics: Aida K/kappa, DART peak and arrival, tide-gauge H2/Z."""

import math
from datetime import UTC, datetime

import numpy as np

from tsunamisim_v2 import metrics

ORIGIN = datetime(2020, 1, 1, tzinfo=UTC).timestamp()


def iso(t):
    return datetime.fromtimestamp(round(t), UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def test_aida_known_values():
    a = metrics.aida([1.0, 2.0, 4.0], [1.0, 1.0, 1.0])
    assert a["n"] == 3
    assert math.isclose(a["K"], 2.0, rel_tol=1e-12)
    assert math.isclose(a["kappa"], math.exp(math.log(2.0) * math.sqrt(2.0 / 3.0)), rel_tol=1e-12)
    b = metrics.aida([0.5, 0.5], [0.5, 0.5])
    assert b["K"] == 1.0 and b["kappa"] == 1.0
    assert metrics.aida([1.0, -1.0, float("nan")], [0.0, 1.0, 1.0])["n"] == 0


def wave(tmin, t0, amp=0.3, period=30.0):
    """A tsunami-like packet starting at minute t0."""
    s = np.clip(tmin - t0, 0, None)
    return amp * np.sin(2 * np.pi * s / period) * np.exp(-s / 60.0) * (tmin >= t0)


def test_xcorr_lag_recovers_shift():
    tm = np.arange(200.0)
    m = wave(tm, 50.0)
    o = wave(tm, 53.4)
    lag, c = metrics._xcorr_lag(o, m, 20)
    assert abs(lag - 3.4) < 0.25 and c > 0.9


def synthetic_dart(shift_min: float, amp_obs: float, tide_scale: float = 1.0) -> dict:
    """V1-format DART record: 3 days of 15-min tide before the origin, 1-min event mode after it."""
    def tide(t):
        th = (t - ORIGIN) / 3600.0
        return 4000.0 + tide_scale * (0.5 * np.cos(np.radians(28.9841042) * th)
                                      + 0.2 * np.cos(np.radians(15.0410686) * th + 1.0))

    samples = []
    for k in range(-3 * 96, 0):
        t = ORIGIN + 900.0 * k
        samples.append([iso(t), float(tide(t)), 15.0, iso(t + 180)])
    for k in range(24 * 60):
        t = ORIGIN + 60.0 * k
        h = tide(t) + wave(np.array([k], float), 100.0 + shift_min, amp=amp_obs)[0]
        samples.append([iso(t), float(h), 1.0, iso(t + 180)])
    return {"station": "99999", "origin_utc": iso(ORIGIN), "distance_km": 1500.0, "samples": samples}


def test_dart_compare_peak_ratio_and_arrival():
    rec = synthetic_dart(shift_min=2.0, amp_obs=0.30)
    t_s = 60.0 * np.arange(24 * 60 + 1)
    eta = wave(t_s / 60.0, 100.0, amp=0.27)
    d = metrics.dart_compare(rec, t_s, eta, ORIGIN)
    assert d["status"] == "ok"
    assert abs(d["peak_ratio"] - 0.9) < 0.03
    assert abs(d["lag_min"] - 2.0) < 0.3
    # model is 2 min early on a ~102-min travel time
    assert abs(d["arrival_err_pct"] - (-d["lag_min"] / d["obs_travel_min"] * 100)) < 1e-9
    assert -2.3 < d["arrival_err_pct"] < -1.6
    assert d["xcorr"] > 0.9


def test_dart_compare_masks_seismic_coda_and_indian_ocean():
    rec = synthetic_dart(shift_min=0.0, amp_obs=0.3)
    rec["distance_km"] = 300.0
    t_s = 60.0 * np.arange(24 * 60 + 1)
    eta = wave(t_s / 60.0, 100.0, amp=0.3)
    d = metrics.dart_compare(rec, t_s, eta, ORIGIN)
    assert math.isclose(d["seismic_mask_min"], 300.0 / 3.5 / 60.0 + 10.0, abs_tol=0.05)
    rec["lat"], rec["lon"] = -15.0, 117.0
    assert metrics.dart_compare(rec, t_s, eta, ORIGIN)["status"].startswith("Indian Ocean")


def test_dart_compare_rejects_sparse_or_quiet_records():
    rec = synthetic_dart(shift_min=0.0, amp_obs=0.005, tide_scale=0.0)
    t_s = 60.0 * np.arange(24 * 60 + 1)
    eta = wave(t_s / 60.0, 100.0, amp=0.27)
    assert metrics.dart_compare(rec, t_s, eta, ORIGIN)["status"].startswith("observed peak below")
    rec2 = synthetic_dart(shift_min=0.0, amp_obs=0.3)
    rec2["samples"] = [s for s in rec2["samples"] if s[2] == 15.0 or int(s[0][14:16]) % 15 == 0]
    assert metrics.dart_compare(rec2, t_s, eta, ORIGIN)["status"].startswith("observed record too sparse")
    assert metrics.dart_compare(rec2, t_s, 0 * eta, ORIGIN)["status"] == "model signal < 1 mm"


def test_h2_z_and_gauge_compare():
    t = 60.0 * np.arange(0, 600)
    x = np.zeros_like(t)
    x[100:103] = [0.4, 0.0, -0.6]           # swing 1.0 -> H2 0.5, Z 0.4
    h2, z = metrics.h2_z(t, x)
    assert math.isclose(h2, 0.5) and math.isclose(z, 0.4)
    tz = {"gauge": "ioc:test", "H2": 0.25, "Z": 0.2, "censored": False, "T_onset": iso(ORIGIN + 3000.0),
          "max_swing": {"t2": iso(ORIGIN + 7000.0)}}
    st = {"depth_m": 50.0, "offset_km": 3.2}
    g = metrics.gauge_compare("Z1", tz, t, x, ORIGIN, st)
    assert g["status"] == "ok" and math.isclose(g["ratio_H2"], 2.0)
    tz_late = dict(tz, max_swing={"t2": iso(ORIGIN + 90000.0)})
    assert metrics.gauge_compare("Z1", tz_late, t, x, ORIGIN, st)["status"].startswith("observed largest swing")
    assert metrics.gauge_compare("Z1", dict(tz, censored=True), t, x, ORIGIN, st)["status"].startswith("censored")


def test_window_roughness_separates_waves_from_noise():
    tm = np.arange(130.0)
    assert metrics.window_roughness(wave(tm, 10.0, period=30.0)) < 0.4
    assert metrics.window_roughness(wave(tm, 10.0, period=10.0)) < 0.8
    noise = np.random.default_rng(5).normal(size=tm.size)
    assert metrics.window_roughness(noise) > metrics.MAX_ROUGHNESS
    gappy = wave(tm, 10.0)
    gappy[::3] = np.nan                     # only consecutive observed minutes are differenced
    assert metrics.window_roughness(gappy) < 0.4
    assert metrics.window_roughness(np.full(8, 1.0)) is None
