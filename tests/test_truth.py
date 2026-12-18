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
        assert z["region"] in ("hawaii", "intl") and len(z["gauges"]) == 1 and "population" not in z
        # decision D2 cost weights (scripts/derive_weights.py --write-zones)
        assert all(isinstance(z[k], int) and z[k] >= 0 for k in ("E1", "E2", "E3"))
        assert all(len(z[k]) == 3 and min(z[k]) >= 0 for k in ("M_de", "A_de_per_hour"))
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


# ------------------------------------------------------------------------------- frozen-gauge censor (decision Q7a)


def _frozen_case(t_fail_after_eta: float = 420.0, gappy: bool = True):
    """A gauge whose record is only half complete before the wave and that freezes at the first crest's reading."""
    t, dt, raw, tide, origin, eta = _wave_case()
    rec = raw.copy()
    t_on = eta - 1800
    if gappy:
        rec[(t >= t_on) & (t < eta + t_fail_after_eta) & (np.arange(t.size) % 2 == 1)] = np.nan
    t_fail = eta + t_fail_after_eta
    i_f = int(np.flatnonzero(t >= t_fail)[0])
    rec[i_f:] = rec[i_f]
    return t, dt, rec, tide, origin, eta, t_fail


def test_frozen_gauge_is_censored_at_the_step_with_its_reading_as_lower_bound():
    t, dt, rec, tide, origin, eta, t_fail = _frozen_case()
    z = truth.zone_truth(t[0], dt, rec, tide, origin, eta, qc_offset_m=0.35, qc_frozen_tol_m=0.01)
    assert z["observed"] and z["censored"] and "qc_reject" not in z
    assert "frozen" in z["qc_censor"]
    assert truth._parse_iso(z["t_lost"]) == t_fail
    crest = 1.2 * math.sin(2 * math.pi * 420.0 / 1800.0) * math.exp(-420.0 / (4 * 3600))  # frozen reading, above tide
    assert z["censor_value"] == pytest.approx(crest, abs=0.01) and z["Z"] == pytest.approx(crest, abs=0.01)
    assert z["T_end"]["1"] is not None and z["T_end"]["3"] is None
    # without the rule (and with it but a record that is not frozen) the same gauge is rejected, as before
    zr = truth.zone_truth(t[0], dt, rec, tide, origin, eta, qc_offset_m=0.35)
    assert not zr["observed"] and "offset" in zr["qc_reject"]


def test_frozen_rule_needs_an_unambiguous_step():
    t, dt, raw, tide, origin, eta = _wave_case()
    t_on = eta - 1800
    t_fail = eta + 420.0
    gappy = raw.copy()
    gappy[(t >= t_on) & (t < t_fail) & (np.arange(t.size) % 2 == 1)] = np.nan
    kw = {"qc_offset_m": 0.35, "qc_frozen_tol_m": 0.01}
    # a datum jump: the record keeps following the tide after the step -> not frozen -> rejected
    jump = gappy.copy()
    jump[t >= t_fail] += 1.5
    zj = truth.zone_truth(t[0], dt, jump, tide, origin, eta, **kw)
    assert not zj["observed"] and "offset" in zj["qc_reject"]
    # a fill value: the record jumps in one step from the tide level to a constant -> rejected
    fill = gappy.copy()
    t_quiet = eta - 600.0                                # before the wave: the residual there is ~0
    fill[t >= t_quiet] = 9.99
    zf = truth.zone_truth(t[0], dt, fill, tide, origin, eta, **kw)
    assert not zf["observed"] and "offset" in zf["qc_reject"]
    # a freeze after the arrival window (T_onset + 5.4 h) -> not this rule
    late = gappy.copy()
    late[(t >= t_fail) & (t < t_on + 6 * 3600) & (np.arange(t.size) % 2 == 1)] = np.nan
    i_l = int(np.flatnonzero(t >= t_on + 5.6 * 3600)[0])
    late[i_l:] = late[i_l] if np.isfinite(late[i_l]) else late[i_l + 1]
    zl = truth.zone_truth(t[0], dt, late, tide, origin, eta, **kw)
    assert not zl.get("censored")


def test_frozen_plateau_direct():
    t, dt, rec, tide, origin, eta, t_fail = _frozen_case()
    r, _, _ = truth.residual(t[0], dt, rec, tide, origin, eta)
    t_on = eta - 1800
    fp = truth.frozen_plateau(t, rec, r, t_on, t_on + 12 * 3600, t_on + 5.4 * 3600)
    assert fp is not None and t[fp["i"]] == t_fail and fp["r_step"] > 1.0
    # shorter than 2 h of plateau inside the window: not frozen
    assert truth.frozen_plateau(t, rec, r, t_on, t_fail + 3600, t_on + 5.4 * 3600) is None


def test_tohoku_ofunato_frozen_gauge_censored():
    z = _truth("2011-03-11-tohoku")["zones"]["JP-SANRIKU"]
    assert z["observed"] and z["censored"] and "frozen" in z.get("qc_censor", "")
    assert z["t_lost"] == "2011-03-11T06:13:00Z"
    assert 2.5 <= z["censor_value"] <= 3.5 and z["H2"] >= 1.0 and z["Z"] == z["censor_value"]


# --------------------------------------------------------------------------------------- noise band (decision Q7b)


def test_threshold_scored_noise_band():
    assert truth.threshold_scored(0.297, 0.395, 0.024) == {"0.3": False, "1": True, "3": True}
    assert truth.threshold_scored(0.365, 0.40, 0.005) == {"0.3": True, "1": True, "3": True}
    assert truth.threshold_scored(1.10, 0.98, 0.01) == {"0.3": True, "1": False, "3": True}
    assert truth.threshold_scored(0.29, 0.3, None) == {"0.3": True, "1": True, "3": True}
    assert truth.threshold_scored(None, None, 0.05) == {"0.3": True, "1": True, "3": True}


def test_noise_band_in_shipped_truth():
    rat = _truth("2026-11-30-rat-islands")["zones"]["CL-RAPANUI"]
    assert rat["H2"] == pytest.approx(0.297, abs=0.01) and rat["threshold_scored"]["0.3"] is False
    hilo = _truth("2012-10-28-haida-gwaii")["zones"]["HI-HILO"]
    assert hilo["H2"] >= 0.33 and all(hilo["threshold_scored"].values())
    mind = _truth("2026-06-07-sarangani")["zones"]["PH-MINDANAO"]
    assert mind["H2"] >= 0.6 and all(mind["threshold_scored"].values())


def test_truth_files_carry_version_and_noise_flags():
    files = sorted((DATA / "events").glob("*/truth.json"))
    if not files:
        pytest.skip("truth not built")
    for p in files:
        tr = json.loads(p.read_text())
        assert tr["truth_version"] == truth.TRUTH_VERSION
        for rec in tr["zones"].values():
            if rec["observed"]:
                ts = rec["threshold_scored"]
                assert set(ts) == {"0.3", "1", "3"}
                assert ts == truth.threshold_scored(rec["H2"], rec["Z"], rec["qc_hf_sigma"])


# ------------------------------------------------------------------------------------- IOC unit check (finding B)

def _script(name: str):
    import importlib.util

    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(f"tt_{name}", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_amplitude_rms():
    m = tides.TideModel(mean=0.0, amp={"M2": 0.5, "K1": 0.3}, phase={"M2": 0.0, "K1": 0.0},
                        nodal={"M2": (1.0, 0.0), "K1": (1.0, 0.0)})
    assert m.amplitude_rms == pytest.approx(math.sqrt(0.5 * (0.25 + 0.09)))


def test_ioc_unit_check_drops_unlisted_sensor_at_the_wrong_scale():
    """A sensor missing from the IOC station list (units unknown) is used only if its tide is within a factor 2 of
    the station's tide scale; listed sensors are never checked (Malakal 2006-07: rad 3.1 x, listed prs kept)."""
    fs = _script("fetch_sealevel")
    origin = T0
    t = origin + np.arange(-7 * 86400, 2 * 86400, 60.0)
    tide = _synthetic_tide(t)
    sensors = {"rad": (t, 3.1 * tide), "prs": (t, tide)}
    units = {"prs": "M"}
    amps = {"rad": 3.1 * 0.4, "prs": 0.4}
    assert fs.choose_ioc_sensor(sensors, origin, units)[2] == "rad"                    # preference order alone
    assert fs.choose_ioc_sensor(sensors, origin, units, amp_of=amps.get, scale=0.4)[2] == "prs"
    assert fs.choose_ioc_sensor(sensors, origin, units, amp_of=amps.get, scale=1.24)[2] == "rad"
    assert fs.choose_ioc_sensor({"rad": sensors["rad"]}, origin, {}, amp_of=amps.get, scale=0.4) is None
    assert fs.unit_check(0.2, 0.4) and fs.unit_check(0.8, 0.4) and not fs.unit_check(0.19, 0.4)
    assert fs.unit_check(None, 0.4) and fs.unit_check(0.1, None)
    amp = fs.sensor_tide_amp(t, tide, origin)
    assert amp == pytest.approx(math.sqrt(0.5 * (0.5**2 + 0.2**2 + 0.3**2 + 0.18**2)), rel=0.05)


def test_shipped_gauge_files_use_the_checked_sensors():
    ev = DATA / "events"
    if not (ev / "2006-11-15-kuril" / "gauges").exists():
        pytest.skip("gauge files not built")
    for eid in ("2006-11-15-kuril", "2007-08-15-pisco"):
        assert json.loads((ev / eid / "gauges" / "ioc_mala.json").read_text())["sensor"] == "prs"
    assert json.loads((ev / "2010-02-27-maule" / "gauges" / "ioc_mala.json").read_text())["sensor"] == "rad"
    assert json.loads((ev / "2025-09-18-kamchatka-m78" / "gauges" / "ioc_balt.json").read_text())["sensor"] == "ras"
    assert not (ev / "2021-07-29-chignik" / "gauges" / "ioc_quepo.json").exists()


# ------------------------------------------------------------------------------- tide QC (truth v1b-2, finding 3)

def test_tide_qc_in_shipped_truth():
    """Recomputed from the stored tide models alone: every fitted record's qc_tide_ratio is its tide amplitude over
    the gauge's median over the events, no observed record is below QC_TIDE_FRAC, and the rule rejects exactly the
    four dead SV-ACAJUTLA records (a drift anti-correlated with the tide in 2012, flat lines in 2014 and 2020)."""
    files = sorted((DATA / "events").glob("*/truth.json"))
    if len(files) < 29:
        pytest.skip("truth not built")
    bt = _script("build_truth")
    trs = {p.parts[-2]: json.loads(p.read_text()) for p in files}
    amps: dict[str, list[float]] = {}
    for tr in trs.values():
        for gid, m in tr["tide_models"].items():
            amps.setdefault(gid, []).append(tides.TideModel.from_dict(m).amplitude_rms)
    ref = {g: float(np.median(a)) for g, a in amps.items() if len(a) >= bt.QC_TIDE_MIN_EVENTS}
    rejected = set()
    for eid, tr in trs.items():
        assert tr["truth_version"] == truth.TRUTH_VERSION == "v1b-2"
        for sec in ("zones", "extra_gauges"):
            for k, z in tr[sec].items():
                g = z["gauge"]
                if g in ref and g in tr["tide_models"]:
                    ratio = tides.TideModel.from_dict(tr["tide_models"][g]).amplitude_rms / ref[g]
                    assert z["qc_tide_ratio"] == round(ratio, 3), (eid, k)
                    assert not z["observed"] or ratio >= bt.QC_TIDE_FRAC, (eid, k)
                else:
                    assert "qc_tide_ratio" not in z, (eid, k)
                if (z.get("qc_reject") or "").startswith("gauge does not record the tide"):
                    assert not z["observed"] and not z["censored"] and z["qc_tide_ratio"] < bt.QC_TIDE_FRAC
                    rejected.add((eid, k))
    assert rejected == {("2012-10-28-haida-gwaii", "SV-ACAJUTLA"), ("2014-04-01-iquique", "SV-ACAJUTLA"),
                        ("2014-04-03-iquique-aftershock", "SV-ACAJUTLA"), ("2020-07-22-simeonof", "SV-ACAJUTLA")}
    # the frozen-gauge censor is untouched
    san = trs["2011-03-11-tohoku"]["zones"]["JP-SANRIKU"]
    assert san["observed"] and san["censored"] and san["censor_value"] == 3.353
