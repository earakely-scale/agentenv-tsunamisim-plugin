"""V2 scenario catalogue: truth records equal V1's zone_truth, scenario storage, outcomes on a toy store, stability
and Bayes-risk helpers."""

import math

import numpy as np
import pytest

from tsunamisim_core import truth
from tsunamisim_v2 import catalogue as C
from tsunamisim_v2 import faults, greens, hindcast, prior

DT = 60.0
N_T = 36 * 60 + 1


def v1_record(x, eta):
    """V1's own call on the full series: 3 h of zeros before the origin, tide 0."""
    n_pre = 180
    raw = np.concatenate([np.zeros(n_pre), x])
    r = truth.zone_truth(-n_pre * DT, DT, raw, np.zeros_like(raw), 0.0, float(eta))
    te = [truth._parse_iso(r["T_end"][k]) if r["T_end"][k] else math.nan for k in ("0.3", "1", "3")]
    return r["H2"], r["Z"], truth._parse_iso(r["T_z"]), te, r["observed"], r["censored"]


def wave(amp, t0_s, period_s=900.0, decay_s=4 * 3600.0, step=0.0, seed=0):
    t = DT * np.arange(N_T)
    rng = np.random.default_rng(seed)
    x = np.where(t >= t0_s, amp * np.sin(2 * np.pi * (t - t0_s) / period_s) * np.exp(-(t - t0_s) / decay_s), 0.0)
    x += 0.003 * amp * rng.standard_normal(N_T)
    x[0:] += step
    return x


@pytest.mark.parametrize(("amp", "eta_h", "step"), [(0.03, 2.0, 0.0), (0.06, 0.2, 0.0), (0.069, 21.0, 0.0),
                                                     (0.02, 5.0, -0.04)])
def test_small_signal_path_equals_zone_truth(amp, eta_h, step):
    x = wave(amp, eta_h * 3600.0, step=step, seed=int(amp * 1000))
    assert np.max(np.abs(x)) < C.SMALL_M
    r = C.truth_record(x, eta_h * 3600.0, DT)
    h2, z, tz, te, obs, cen = v1_record(x, eta_h * 3600.0)
    assert (r["H2"], r["Z"], r["T_z"], r["observed"], r["censored"]) == (h2, z, tz, obs, cen)
    assert all(math.isnan(a) and math.isnan(b) for a, b in zip(r["T_end"], te, strict=True))


@pytest.mark.parametrize(("amp", "eta_h", "step"), [(0.5, 1.0, 0.0), (2.5, 0.3, -0.4), (4.0, 0.0, 0.3),
                                                     (0.2, 22.0, 0.0), (1.2, 7.0, 0.0)])
def test_large_signal_path_equals_zone_truth(amp, eta_h, step):
    x = wave(amp, eta_h * 3600.0 + 600.0, step=step, seed=int(amp * 100))
    r = C.truth_record(x, eta_h * 3600.0, DT)
    h2, z, tz, te, obs, cen = v1_record(x, eta_h * 3600.0)
    assert (r["H2"], r["Z"], r["T_z"], r["observed"], r["censored"]) == (h2, z, tz, obs, cen)
    for a, b in zip(r["T_end"], te, strict=True):
        assert (math.isnan(a) and math.isnan(b)) or a == b


@pytest.fixture(scope="module")
def pr():
    return prior.Prior(prior.load_params("kuril_kamchatka"), faults.load_basis("kuril_kamchatka"))


def test_scenario_arrays_roundtrip(pr):
    a = C.draw_scenarios(pr, 3, 0, 7)
    b = C.draw_scenarios(pr, 3, 7, 12)
    sc = C.concat_scenarios([a, b])
    assert sc["indptr"][-1] == sc["units"].size == sc["slip_m"].size and len(sc["mw"]) == 12
    for k in range(12):
        s = pr.scenario(3, k)
        u, sl = C.scenario_slip(sc, k)
        assert list(u) == s.units and list(sl) == s.slip_m and sc["mw"][k] == s.mw
    assert np.array_equal(C.site_eps(pr.p, 3, 5, 4), C.site_eps(pr.p, 3, 5, 4))
    assert not np.array_equal(C.site_eps(pr.p, 3, 5, 4), C.site_eps(pr.p, 3, 6, 4))


@pytest.fixture(scope="module")
def toy_store(tmp_path_factory, pr):
    """A pack with 602 units and 2 zone gauges whose unit responses are scaled copies of one wave."""
    d = tmp_path_factory.mktemp("store")
    cfg = greens.GreensConfig(hours=36.0)
    base = wave(1.0, 3 * 3600.0, seed=1)
    rng = np.random.default_rng(0)
    G = {"G_dart": np.zeros((602, 0, N_T), np.float32),
         "G_gauge": (rng.uniform(0, 0.02, (602, 2, 1)) * base[None, None, :]).astype(np.float32),
         "G_zone": (rng.uniform(0, 0.01, (602, 1, 1)) * base[None, None, :]).astype(np.float32),
         "ids_dart": np.array([], dtype="<U1"), "ids_gauge": np.array(["g1", "g2"]), "ids_zone": np.array(["zone:Z3"]),
         "t_s": cfg.out_dt_s * np.arange(N_T)}
    hindcast._write_npz(d / "greens.npz", G)
    return greens.GreensStore(d / "greens.npz", kinds=("gauge", "zone"))


def toy_zones():
    return [{"zone_id": "Z1", "gauge": "g1", "kind": "gauge", "row": 0, "M_de": [0.01, 1.0, 10.0],
             "A_de_per_hour": [0.001, 0.01, 0.05]},
            {"zone_id": "Z2", "gauge": "g2", "kind": "gauge", "row": 1, "M_de": [0.02, 2.0, 20.0],
             "A_de_per_hour": [0.002, 0.02, 0.05]},
            {"zone_id": "Z3", "gauge": None, "kind": "zone", "row": 0, "M_de": [0.01, 0.5, 5.0],
             "A_de_per_hour": [0.001, 0.01, 0.02]}]


def test_outcomes_on_toy_store(pr, toy_store):
    sc = C.draw_scenarios(pr, 1, 0, 6)
    zones = toy_zones()
    etas = np.full((6, 3), 3 * 3600.0)
    eps = np.zeros((6, 3))
    assert C.receiver_ids_check(toy_store.ids, zones)
    assert not C.receiver_ids_check(toy_store.ids, [{**zones[0], "gauge": "g2"}])
    out = C.outcomes(toy_store, zones, sc, etas, eps, None)
    for k in range(6):
        u, s = C.scenario_slip(sc, k)
        x = toy_store.series_sparse(u, s, "gauge", [0])[0]
        h2, z, tz, _, _, _ = v1_record(x, 3 * 3600.0)
        assert (float(out["H2"][k, 0]), float(out["Z"][k, 0])) == (np.float32(h2), np.float32(z))
        assert out["T_z"][k, 0] == np.float32(tz)
    # a site term scales the signal
    out2 = C.outcomes(toy_store, zones, sc, etas, eps + math.log(2.0), None)
    assert np.all(out2["peak"] >= 1.99 * out["peak"])
    # deterministic
    out3 = C.outcomes(toy_store, zones, sc, etas, eps, None)
    assert all(np.array_equal(out[k], out3[k], equal_nan=True) for k in C.OUT_FIELDS)


def test_zone_table_on_the_committed_receivers():
    import json

    rec = json.loads((greens.DATA_GREENS / "receivers_pacific_4m.json").read_text())["receivers"]
    ids = C.receiver_ids(rec)
    zones = C.zone_table(ids)
    assert len(zones) == 46 and C.receiver_ids_check(ids, zones)
    hilo = next(z for z in zones if z["zone_id"] == "HI-HILO")
    assert hilo["kind"] == "gauge" and ids["gauge"][hilo["row"]] == "coops:1617760" and len(hilo["M_de"]) == 3


def test_exceedance_and_stability_helpers():
    rng = np.random.default_rng(0)
    n = 4000
    h2 = rng.lognormal(-2.5, 1.2, (n, 2)).astype(np.float32)
    out = {"H2": h2, "Z": 1.1 * h2, "T_z": np.zeros((n, 2)), "T_end": np.zeros((n, 2, 3)),
           "observed": np.ones((n, 2), bool), "censored": np.zeros((n, 2), bool)}
    p = C.exceedance(out)
    assert p.shape == (2, 3) and abs(p[0, 0] - np.mean(h2[:, 0] >= 0.3)) < 1e-12
    st = C.exceedance_stability(out, 2000)
    assert st["n"] == n and st["max_abs_diff"] < 0.05
    r = C.bayes_risk_stability(lambda sub: 1.0 + 1e-3 * len(sub["H2"]) / n, out, sizes=(2000, 4000))
    assert r["pass"] and abs(r["rel_change"] - 0.0005 / 1.001) < 1e-12
    r = C.bayes_risk_stability(lambda sub: float(len(sub["H2"])), out, sizes=(2000, 4000))
    assert not r["pass"]


def test_prior_bayes_risk_is_the_cheapest_level_in_expectation():
    zones = toy_zones()[:1]
    n = 3
    hour = 3600.0
    out = {"H2": np.array([[0.1], [0.5], [1.5]], np.float32), "Z": np.array([[0.1], [0.6], [1.8]], np.float32),
           "T_z": np.full((n, 1), 2 * hour, np.float32),
           "T_end": np.array([[[np.nan] * 3], [[4 * hour, np.nan, np.nan]], [[5 * hour, 5 * hour, np.nan]]],
                             np.float32),
           "observed": np.ones((n, 1), bool), "censored": np.zeros((n, 1), bool)}
    cs = C.expected_level_cost(zones, out, range(n), horizon_s=6 * hour)
    r = C.prior_bayes_risk(cs, n)
    assert cs.shape == (1, 4, 360)
    best = np.min(cs / n, axis=1).sum()
    assert abs(r["risk_de"] - best) < 1e-12
    # never warning costs the expected full misses: (M_0.3 + 0 + 0) for the 0.5 m case and M_0.3 + M_1 for 1.5 m
    assert abs(cs[0, 0].sum() / n - (0.01 + 0.01 + 1.0) / n) < 1e-9
    assert r["risk_de"] <= cs[0, 0].sum() / n + 1e-12
