"""Offline tests for tides.py, truth.py and the shipped sea-level data (zones, gauge files, truth)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tsunamisim_core import tides, truth

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "v1"
T0 = 1753833600.0  # 2025-07-30T00:00:00Z


def _synthetic_tide(t: np.ndarray) -> np.ndarray:
    m = tides.TideModel(
        mean=0.12,
        amp={"M2": 0.50, "S2": 0.20, "K1": 0.30, "O1": 0.18},
        phase={"M2": 40.0, "S2": 75.0, "K1": 200.0, "O1": 170.0},
        nodal={c: tides._nodal(c, float(t.mean())) for c in ("M2", "S2", "K1", "O1")},
    )
    return m.predict(t)


# ---------------------------------------------------------------------------------------------------------- tides


def test_frequencies():
    assert tides.frequency_cph("M2") == pytest.approx(1 / 12.4206012, rel=1e-6)
    assert tides.frequency_cph("S2") == pytest.approx(1 / 12.0, rel=1e-9)
    assert tides.frequency_cph("K1") == pytest.approx(1 / 23.9344697, rel=1e-6)
    assert tides.frequency_cph("O1") == pytest.approx(1 / 25.8193417, rel=1e-6)


def test_rayleigh_selection():
    kept, inferred = tides.select_constituents(7 * 24, rayleigh=1.0)
    assert "S2" not in kept and "O1" not in kept  # 7 days cannot separate M2/S2 or K1/O1 at R = 1
    kept, inferred = tides.select_constituents(7 * 24 - 1, rayleigh=0.45)
    assert {"M2", "S2", "K1", "O1", "M4", "MS4"} <= set(kept)
    assert set(inferred) == {"N2", "P1", "K2", "Q1"}
    kept, inferred = tides.select_constituents(200 * 24, rayleigh=1.0)
    assert set(kept) == set(tides.DEFAULT_NAMES) and not inferred


def test_fit_recovers_known_tide():
    t = T0 - 7 * 86400 + 60.0 * np.arange(9 * 1440)
    y = _synthetic_tide(t)
    m = tides.fit(t, y, names=("M2", "K1", "S2", "O1"), rayleigh=0.45, infer=False)
    for c, a in {"M2": 0.50, "S2": 0.20, "K1": 0.30, "O1": 0.18}.items():
        assert m.amp[c] == pytest.approx(a, abs=2e-3)
    assert np.max(np.abs(m.predict(t) - y)) < 5e-3


def test_robust_fit_ignores_tsunami_burst():
    t = T0 - 7 * 86400 + 60.0 * np.arange(9 * 1440)
    y = _synthetic_tide(t)
    burst = (t > T0 + 6 * 3600) & (t < T0 + 18 * 3600)
    y_obs = y + np.where(burst, 1.2 * np.sin(2 * np.pi * (t - T0) / 1800.0), 0.0)
    m = tides.fit(t, y_obs, names=("M2", "K1", "S2", "O1"), rayleigh=0.45, infer=False, robust=True)
    err = m.predict(t) - y
    assert np.sqrt(np.mean(err ** 2)) < 0.02


def test_model_roundtrip():
    t = T0 - 7 * 86400 + 60.0 * np.arange(8 * 1440)
    m = tides.fit(t, _synthetic_tide(t), rayleigh=0.45)
    m2 = tides.TideModel.from_dict(json.loads(json.dumps(m.to_dict())))
    tt = T0 + 60.0 * np.arange(1440)
    assert np.max(np.abs(m.predict(tt) - m2.predict(tt))) < 1e-3


def test_fit_too_short_returns_none():
    t = T0 + 60.0 * np.arange(600)
    assert tides.fit(t, np.zeros_like(t)) is None


# ---------------------------------------------------------------------------------------------------------- truth


def test_despike_flags_adak_like_spike():
    # Adak (coops:9461380), Rat Islands 2026-11-30 03:33Z: -0.477 m between neighbours of 1.116 and 1.192 m
    r = np.linspace(1.05, 1.25, 21)
    r[10] = -0.477
    r[9], r[11] = 1.116, 1.192
    clean, log = truth.despike(T0, 60.0, r)
    assert np.isnan(clean[10]) and np.isfinite(clean[9]) and np.isfinite(clean[11])
    assert len(log) == 1 and log[0]["value"] == pytest.approx(-0.477)


def test_despike_keeps_real_tsunami_waves():
    t = 60.0 * np.arange(600)
    r = 1.8 * np.sin(2 * np.pi * t / (17 * 60.0)) * np.exp(-t / 20000.0)
    clean, log = truth.despike(T0, 60.0, r)
    assert not log and np.all(np.isfinite(clean))


def test_zigzag_ignores_one_sample_wiggles():
    t = 60.0 * np.arange(40)
    x = np.concatenate([np.linspace(-1.9, 1.5, 20), np.linspace(1.5, -0.5, 20)])
    x[7] -= 0.01  # tiny wiggle on the rising limb
    _et, ex = truth.zigzag_extrema(t, x, 0.02)
    swings = np.abs(np.diff(ex))
    assert swings.max() == pytest.approx(3.4, abs=1e-9)


def _wave_case(gap=None, amp=1.2):
    dt = 60.0
    origin = T0
    t = origin - 24 * 3600 + dt * np.arange(48 * 60 + 1)
    eta = origin + 5 * 3600
    tide = 0.4 * np.cos(2 * np.pi * (t - T0) / (12.42 * 3600))
    wave = np.where(t >= eta, amp * np.sin(2 * np.pi * (t - eta) / 1800.0) * np.exp(-(t - eta) / (4 * 3600)), 0.0)
    raw = tide + wave + 0.25  # datum offset, removed by the pre-event mean
    if gap is not None:
        raw = raw.copy()
        raw[(t >= gap[0]) & (t < gap[1])] = np.nan
    return t, dt, raw, tide, origin, eta


def test_zone_truth_synthetic_wave():
    t, dt, raw, tide, origin, eta = _wave_case()
    z = truth.zone_truth(t[0], dt, raw, tide, origin, eta, gauge="x:y", detide="test")
    assert z["observed"] and not z["censored"] and z["completeness"] == 1.0
    wave = raw - tide - 0.25
    ww = (t >= eta - 1800) & (t <= eta - 1800 + 12 * 3600)
    assert z["Z"] == pytest.approx(wave[ww].max(), abs=1e-3)
    assert z["H2"] == pytest.approx(np.max(np.abs(np.diff([wave[ww].max(), wave[ww].min()]))) / 2, abs=0.02)
    assert z["mean_removed"] == pytest.approx(0.25, abs=1e-6)
    # first |r| >= 0.1 m happens just after ETA
    tz = truth._iso(t[np.flatnonzero((t >= eta) & (np.abs(wave) >= 0.1))[0]])
    assert z["T_z"] == tz
    assert z["T_end"]["0.3"] is not None and z["T_end"]["1"] is not None and z["T_end"]["3"] is None


def test_zone_truth_quiet_gauge_tz_is_eta():
    t, dt, raw, tide, origin, eta = _wave_case(amp=0.0)
    z = truth.zone_truth(t[0], dt, raw, tide, origin, eta)
    assert z["observed"] and z["H2"] < 0.05 and z["T_z"] == truth._iso(eta)
    assert z["T_end"] == {"0.3": None, "1": None, "3": None}


def test_zone_truth_gappy_gauge_not_observed():
    t, dt, raw, tide, origin, eta = _wave_case()
    raw = raw.copy()
    raw[::2] = np.nan
    z = truth.zone_truth(t[0], dt, raw, tide, origin, eta)
    assert not z["observed"] and z["completeness"] == pytest.approx(0.5, abs=0.01)


def test_zone_truth_lost_gauge_is_censored():
    t, dt, raw, tide, origin, eta = _wave_case()
    z = truth.zone_truth(t[0], dt, raw, tide, origin, eta)
    t, dt, raw, tide, origin, eta = _wave_case(gap=(eta + 2 * 3600, eta + 30 * 3600))
    zc = truth.zone_truth(t[0], dt, raw, tide, origin, eta)
    assert zc["observed"] and zc["censored"] and zc["censor_value"] >= 1.0
    assert zc["H2"] <= z["H2"] + 1e-9


def test_eta_provisional():
    d = truth.great_circle_m(0.0, 0.0, 0.0, 1.0)
    assert d == pytest.approx(111194.9, rel=1e-4)
    assert truth.provisional_eta(0.0, 0.0, 0.0, 0.0, 1.0) == pytest.approx(d / 200.0)


# ---------------------------------------------------------------------------------------------------------- data


def test_zones_file():
    p = DATA / "zones.json"
    if not p.exists():
        pytest.skip("zones.json not built")
    zones = json.loads(p.read_text())
    ids = [z["zone_id"] for z in zones]
    assert len(ids) == len(set(ids))
    for z in zones:
        assert z["region"] in ("hawaii", "intl") and len(z["gauges"]) == 1 and z["population"] == 1.0
        assert z["country"] == z["country"].upper() and z["ptwc_coast"] == z["ptwc_coast"].upper()
        assert -90 <= z["lat"] <= 90 and -180 <= z["lon"] <= 180
    assert sum(z["region"] == "hawaii" for z in zones) == 5
    extras = json.loads((DATA / "gauges_extra.json").read_text())
    zone_gauges = {z["gauges"][0] for z in zones}
    assert not zone_gauges & {x["gauge_id"] for x in extras}


def _gauge_files():
    return sorted((DATA / "events").glob("*/gauges/*.json"))


def test_gauge_files_format():
    files = _gauge_files()
    if not files:
        pytest.skip("gauge files not built")
    events = {e["event_id"]: e for e in json.loads((DATA / "events.json").read_text())}
    for p in files[:: max(1, len(files) // 40)]:
        g = json.loads(p.read_text())
        assert p.name == g["gauge_id"].replace(":", "_") + ".json"
        assert len(g["raw"]) == len(g["tide_agent"]) and g["dt_s"] in (60, 120, 180, 300, 360, 600, 900)
        assert g["nc"] == (g["source"] == "ioc")
        origin = truth_parse(events[p.parts[-3]]["origin_utc"])
        t0 = truth_parse(g["t0_utc"])
        assert t0 <= origin - 24 * 3600 and t0 + g["dt_s"] * (len(g["raw"]) - 1) >= origin + 24 * 3600 - g["dt_s"]


def truth_parse(s: str) -> float:
    import datetime as dt

    return dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.UTC).timestamp()


def _truth(event_id: str) -> dict:
    for name in ("truth.json", "truth_prelim.json"):
        p = DATA / "events" / event_id / name
        if p.exists():
            return json.loads(p.read_text())
    pytest.skip(f"no truth for {event_id}")


def test_kamchatka_2025_reference_values():
    tr = _truth("2025-07-29-kamchatka")
    zs = tr["zones"]
    assert zs["HI-KAHULUI"]["H2"] == pytest.approx(1.743, abs=0.05)
    assert zs["HI-HILO"]["H2"] == pytest.approx(1.511, abs=0.05)
    assert zs["AS-PAGOPAGO"]["H2"] == pytest.approx(0.95, abs=0.05)
    sw = zs["HI-KAHULUI"]["max_swing"]
    assert sw["t1"].startswith("2025-07-30T06:09") and sw["t2"].startswith("2025-07-30T06:26")


def test_rat_islands_adak_spike_flagged():
    # Research note (MLLW datum): -0.477 m at 03:33Z between 1.116 and 1.192 m. The gauge files use datum=MSL,
    # where the same three readings are 0.466, -1.127, 0.542 m (MSL is 0.650 m above MLLW at Adak).
    tr = _truth("2026-11-30-rat-islands")
    log = tr["despike_log"].get("coops:9461380", [])
    hits = [f for f in log if f["t_utc"].startswith("2026-11-30T03:33")]
    assert len(hits) == 1
    p = DATA / "events" / "2026-11-30-rat-islands" / "gauges" / "coops_9461380.json"
    g = json.loads(p.read_text())
    i = round((truth_parse("2026-11-30T03:33:00Z") - truth_parse(g["t0_utc"])) / g["dt_s"])
    before, spike, after = g["raw"][i - 1], g["raw"][i], g["raw"][i + 1]
    assert hits[0]["raw"] == pytest.approx(spike, abs=1e-6)
    assert before - spike == pytest.approx(1.116 + 0.477, abs=0.003)
    assert after - spike == pytest.approx(1.192 + 0.477, abs=0.003)


def test_truth_records_complete():
    files = sorted((DATA / "events").glob("*/truth_prelim.json"))
    if not files:
        pytest.skip("truth not built")
    zones = json.loads((DATA / "zones.json").read_text())
    for p in files:
        tr = json.loads(p.read_text())
        assert set(tr["zones"]) == {z["zone_id"] for z in zones}
        for rec in tr["zones"].values():
            assert set(rec["T_end"]) == {"0.3", "1", "3"}
            if rec["observed"]:
                assert rec["H2"] is not None and rec["Z"] is not None and rec["T_z"] is not None
                assert rec["completeness"] >= 0.9 or rec["censored"]
                assert not math.isnan(rec["H2"])


def test_qc_offset_rejects_datum_jump_but_not_waves():
    t, dt, raw, tide, origin, eta = _wave_case()
    z = truth.zone_truth(t[0], dt, raw, tide, origin, eta, qc_offset_m=0.35)
    assert z["observed"] and "qc_reject" not in z and z["qc_offset"] < 0.35
    jumped = raw.copy()
    jumped[(t > eta - 1800) & (t < eta + 5 * 3600)] -= 1.0  # datum jump from the start of the window
    zj = truth.zone_truth(t[0], dt, jumped, tide, origin, eta, qc_offset_m=0.35)
    assert not zj["observed"] and "offset" in zj["qc_reject"]
    zoff = truth.zone_truth(t[0], dt, jumped, tide, origin, eta)  # QC off: contract-exact
    assert zoff["observed"]


def test_qc_offset_after_good_record_censors():
    # A gauge that read the first waves and then jumped or got stuck (destroyed) is censored where the offset begins.
    t, dt, raw, tide, origin, eta = _wave_case()
    stuck = raw.copy()
    t_fail = eta + 1.5 * 3600
    stuck[t > t_fail] = stuck[np.flatnonzero(t <= t_fail)[-1]] + 1.5  # stuck high 1.5 m above its last reading
    z = truth.zone_truth(t[0], dt, stuck, tide, origin, eta, qc_offset_m=0.35)
    assert z["observed"] and z["censored"] and "qc_censor" in z and "qc_reject" not in z
    assert 1.0 <= z["censor_value"] <= 1.25
    assert truth._parse_iso(z["t_lost"]) <= t_fail + 3600


def test_qc_max_flags_rejects_spiky_record():
    t, dt, raw, tide, origin, eta = _wave_case(amp=0.0)
    spiky = raw.copy()
    idx = np.flatnonzero(t >= eta)[:600:20]  # 30 isolated spikes inside the window
    spiky[idx] += 1.5
    z = truth.zone_truth(t[0], dt, spiky, tide, origin, eta, qc_max_flags=20)
    assert not z["observed"] and "despiked" in z["qc_reject"] and z["n_despiked_window"] == 30
    assert truth.zone_truth(t[0], dt, spiky, tide, origin, eta)["observed"]  # QC off: contract-exact
