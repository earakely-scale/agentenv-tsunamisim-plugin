"""V3 behaviour-model prototype: determinism, response logic, measurement model, calibration discipline."""

import builtins
import io
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from tsunamisim_v3 import behaviour as B
from tsunamisim_v3 import calibrate as C

ROOT = Path(__file__).resolve().parents[1]
P = B.Params(t_clear_min=300.0)


def zone(products, **kw):
    return B.Zone(name=kw.pop("name", "z"), weight=kw.pop("weight", 1.0), products=tuple(products), **kw)


def evac_share(products, params=P, n=20000, seed=1, **kw):
    return float(B.simulate([zone(products, **kw)], params, n_per_zone=n, seed=seed).evac.mean())


# ---------------------------------------------------------------- determinism


def test_same_seed_same_arrays_and_different_seed_differs():
    zs = [zone([(10.0, 1), (60.0, 2), (600.0, 1), (1500.0, 0)]), zone([(60.0, 2)], name="b", weight=2.0)]
    a = B.simulate(zs, P, n_per_zone=5000, seed=3)
    b = B.simulate(zs, P, n_per_zone=5000, seed=3)
    c = B.simulate(zs, P, n_per_zone=5000, seed=4)
    for f in ("evac", "t_depart", "t_arrive", "t_return", "link_delay_min", "car"):
        np.testing.assert_array_equal(getattr(a, f), getattr(b, f))
    assert not np.array_equal(np.nan_to_num(a.t_depart), np.nan_to_num(c.t_depart))


def test_zone_streams_are_independent_of_later_zones():
    z1 = zone([(60.0, 2)])
    one = B.simulate([z1], P, n_per_zone=4000, seed=9)
    two = B.simulate([z1, zone([(5.0, 3)], name="other")], P, n_per_zone=4000, seed=9)
    np.testing.assert_array_equal(one.t_depart, two.t_depart[:4000])


# ---------------------------------------------------------------- response logic


def test_level_monotone_major_warning_advisory():
    adv, warn, major = (evac_share([(30.0, lv)]) for lv in (1, 2, 3))
    assert 0.0 < adv < warn < major


def test_warning_participation_matches_structure():
    # Reference structure: rho * q_order + (reach - rho) * q_warning, nothing cancelled within the departure window.
    p = P
    expect = p.cover[2] * p.q_order + (p.reach[2] - p.cover[2]) * p.q_info[2]
    assert evac_share([(0.0, 2)], n=100000) == pytest.approx(expect, abs=0.006)


def test_cancellation_before_departure_stops_departures():
    base = evac_share([(0.0, 2)])
    early = evac_share([(0.0, 2), (5.0, 0)])
    assert early < 0.1 * base
    later = [evac_share([(0.0, 2), (tc, 0)]) for tc in (20.0, 60.0, 240.0)]
    assert early <= later[0] <= later[1] <= later[2] <= base + 1e-12


def test_downgrade_lifts_orders_and_stands_people_down():
    keep = evac_share([(0.0, 2)])
    down = evac_share([(0.0, 2), (30.0, 1)])
    assert down < keep


def test_order_never_issued_if_level_drops_first():
    ev = B._events(zone([(0.0, 2), (5.0, 1)], order_lag_min=10.0))
    assert [k for _, k, _ in ev] == ["product", "product"]
    ev = B._events(zone([(0.0, 2), (5.0, 3)], order_lag_min=10.0))
    assert [k for _, k, _ in ev] == ["product", "product", "order", "order"]


def test_prior_false_alarms_only_matter_with_gamma():
    base = evac_share([(0.0, 2)], prior_false_alarms=3)
    assert base == evac_share([(0.0, 2)])
    fatigued = evac_share([(0.0, 2)], params=replace(P, gamma_fa=-0.3), prior_false_alarms=3)
    assert fatigued < base


def test_shaking_cue_and_region_multiplier():
    assert evac_share([], shaking=True) == 0.0
    s = evac_share([], params=replace(P, q_shake=0.2), shaking=True)
    assert s == pytest.approx(0.2, abs=0.01)
    jp = B.simulate([zone([(0.0, 2)])], P, n_per_zone=20000, seed=2)
    us = B.simulate([zone([(0.0, 2)], region="US")], P, n_per_zone=20000, seed=2)
    assert np.nanmean(us.link_delay_min) > np.nanmean(jp.link_delay_min)


def test_more_road_load_more_congestion():
    z = [zone([(0.0, 2)])]
    lo = B.survey_stats(B.simulate(z, replace(P, t_clear_min=100.0), 20000, 5), P)
    hi = B.survey_stats(B.simulate(z, replace(P, t_clear_min=600.0), 20000, 5), P)
    assert hi["congestion_of_car_users"] > lo["congestion_of_car_users"]
    assert hi["S3_under_15_min"] < lo["S3_under_15_min"]


def test_earlier_warning_lowers_exposure_at_eta_and_costs_evacuee_hours():
    early = B.simulate([zone([(0.0, 2)])], P, 20000, 6)
    late = B.simulate([zone([(80.0, 2)])], P, 20000, 6)
    ce = B.cost_terms(early, 0, eta_min=90.0, population=1e4)
    cl = B.cost_terms(late, 0, eta_min=90.0, population=1e4)
    assert ce["exposed_at_eta"] < cl["exposed_at_eta"]
    assert ce["evacuee_hours"] > 0 and ce["evacuation_de"] == pytest.approx(ce["evacuee_hours"] * 2.77e-6)
    st = B.zone_states(early, 0, np.array([0.0, 60.0, 5000.0]))
    np.testing.assert_allclose(st["home"] + st["en_route"] + st["safe"], 1.0)
    assert st["home"][0] == 1.0 and st["home"][2] == 1.0


# ---------------------------------------------------------------- measurement model


def test_true_edges():
    assert B.true_edge(15, inclusive=False) == 12.5  # "15分未満": reported <= 10
    assert B.true_edge(10, inclusive=True) == 12.5  # "0～10分"
    assert B.true_edge(15, inclusive=True) == 17.5  # "15分以内"
    assert B.true_edge(15, inclusive=False, measurement="face") == 14.5
    with pytest.raises(ValueError):
        B.true_edge(15, True, "other")
    x = np.array([0.0, 12.5, 100.0])
    np.testing.assert_allclose(B.p_report_below(x, 12.5, 0.0), [1.0, 0.0, 0.0])
    assert B.p_report_below(x, 12.5, 1.0)[1] == pytest.approx(0.5)
    np.testing.assert_allclose(B.p_report_below(x, math.inf, 1.0), 1.0)


def test_params_json_round_trip():
    p = replace(P, q_info=(0.0, 0.1, 0.2, 0.3), load_mult={"JP": 1.0, "US": 3.0})
    q = B.Params.from_json(json.loads(json.dumps(p.to_json())))
    assert q == p


# ---------------------------------------------------------------- calibration


def test_departure_fit_is_exact_and_pooling_matches():
    t = C.load_tuning()
    dep = C.fit_departure(t["miyagi2025"], "heaping")
    np.testing.assert_allclose(dep["fit"]["model"], dep["fit"]["target"], atol=5e-4)
    part = C.fit_participation(t)
    assert part["pool"]["sources"] == [[121.0, 464.0], [25, 81.0]]
    assert part["pool"]["p"] == pytest.approx(0.2682, abs=5e-4)
    assert part["q_info"][2] / part["q_order"] == pytest.approx(part["sanriku_split"]["ratio"])
    pw = C.pooled_logit([(121, 464)])
    assert pw["p"] == pytest.approx(121 / 464) and pw["tau2"] == 0.0


def test_read_json_refuses_heldout_paths():
    with pytest.raises(PermissionError):
        C.read_json(ROOT / "data/v3/heldout/cao2025_kamchatka.json")
    with pytest.raises(PermissionError):
        C.read_json(ROOT / "data/v3/scenarios/kamchatka2025.json")


def test_calibration_never_opens_heldout_material(monkeypatch):
    opened = []
    real_open = builtins.open
    real_read_text, real_read_bytes = Path.read_text, Path.read_bytes

    def spy_open(f, *a, **k):
        opened.append(str(f))
        return real_open(f, *a, **k)

    def spy_text(self, *a, **k):
        opened.append(str(self))
        return real_read_text(self, *a, **k)

    def spy_bytes(self, *a, **k):
        opened.append(str(self))
        return real_read_bytes(self, *a, **k)

    monkeypatch.setattr(builtins, "open", spy_open)
    monkeypatch.setattr(io, "open", spy_open)
    monkeypatch.setattr(Path, "read_text", spy_text)
    monkeypatch.setattr(Path, "read_bytes", spy_bytes)
    p, rep = C.calibrate(n=3000, maxiter=15)
    assert opened, "the spy saw no reads"
    assert all("heldout" not in s and "kamchatka2025" not in s for s in opened), opened
    assert all("/data/v3/" in s for s in opened if s.endswith(".json"))
    assert 0 < p.q_order < 1 and rep["settings"]["measurement"] == "heaping"


def test_calibration_module_does_not_import_heldout():
    src = (ROOT / "src/tsunamisim_v3/calibrate.py").read_text()
    assert "import heldout" not in src and "from .heldout" not in src and "HELDOUT" not in src


def test_pinned_params_reproduce_their_calibration_diagnostics():
    d = json.loads(B.PARAMS_PATH.read_text())
    p = B.Params.from_json(d["params"])
    scen = C.load_cal_scenarios()
    res = B.simulate(scen["sanriku2026"], p, n_per_zone=C.FIT_N, seed=C.FIT_SEED)
    st = B.survey_stats(res, p)
    mq = d["calibration"]["mode_queue"]
    assert st["S2_car_share_of_evacuees"] == pytest.approx(mq["car_share"]["model"], abs=1e-3)
    assert st["congestion_of_car_users"] == pytest.approx(mq["congestion_car"]["sanriku2026"]["model"], abs=1e-3)
    for k, h in d["inputs"].items():
        assert C.sha256(ROOT / k) == h, f"{k} changed since calibration"


def test_heldout_stats_reads_no_survey_outcome(monkeypatch):
    opened = []
    real_read_text = Path.read_text

    def spy_text(self, *a, **k):
        opened.append(str(self))
        return real_read_text(self, *a, **k)

    monkeypatch.setattr(Path, "read_text", spy_text)
    st = B.heldout_stats(P, n_per_zone=3000, seed=1)
    assert not any("heldout/" in s for s in opened)
    for k in ("S1_evacuated", "S2_car_share_of_evacuees", "S3_under_15_min", "S4_congestion_of_evacuees"):
        assert 0.0 <= st[k] <= 1.0
    assert set(st["evacuated_by_zone"]) == {"Hokkaido", "Miyagi", "Kanagawa", "Shizuoka"}
