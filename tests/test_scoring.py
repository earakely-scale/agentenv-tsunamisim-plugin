"""Scoring (contract section 7) on the SYNTHETIC fixture: the vectorised scorer against a plain-loop transcription of
the formula, the clairvoyant (C = 0), idle (miss only; a never-warned zone pays exactly its full-miss cost M_zk),
always-max (false alarms only), censoring and pooled skill. Costs are in deaths-equivalent from the fixture zones'
M_de and A_de_per_hour (decision D2)."""

from __future__ import annotations

import copy

import numpy as np
import pytest
from fixtures.common import EID, FIXTURE_ROOT

from tsunamisim_core import data as D
from tsunamisim_core import scoring as S

TH = (0.3, 1.0, 3.0)


def Fp(L):  # piecewise-linear F written out by hand
    if L <= 0:
        return 0.0
    if L <= 15:
        return 0.393 * L / 15
    if L <= 30:
        return 0.393 + (0.754 - 0.393) * (L - 15) / 15
    if L <= 60:
        return 0.754 + (1 - 0.754) * (L - 30) / 30
    return 1.0


def naive_cost(zones, truth, grid, levels, horizon, beta=0.5):
    total = miss = fa = 0.0
    for i, zone in enumerate(zones):
        z = truth["zones"].get(zone["zone_id"])
        if not z or not z["observed"]:
            continue
        M, A = zone["M_de"], zone["A_de_per_hour"]
        Y = (z["H2"], z["Z"], z["Z"])
        tz = D.iso_to_epoch(z["T_z"])
        for k in range(3):
            te = D.iso_to_epoch(z["T_end"][("0.3", "1", "3")[k]])
            reached = Y[k] >= TH[k]
            if z.get("censored") and not reached:
                continue
            n_post = sum(1 for t in grid if tz <= t and te is not None and t <= te)
            for j, t in enumerate(grid):
                if t < tz:
                    L = (tz - t) / 60
                    m = beta * (Fp(L) - Fp(L - 1))
                elif te is not None and t <= te:
                    m = (1 - beta) / n_post
                else:
                    m = 0.0
                ok = reached and te is not None and t <= te
                lv = levels[i, j]
                cm = M[k] * m * reached * (lv < k + 1)
                cf = (A[k] / 60) * (not ok) * (lv >= k + 1)
                miss += cm
                fa += cf
    total = miss + fa
    return total, miss, fa


@pytest.fixture(scope="module")
def setup():
    zones = D.load_zones(FIXTURE_ROOT)
    truth = D.load_truth(FIXTURE_ROOT, EID)
    origin = D.iso_to_epoch("2099-01-01T00:00:00Z")
    t0, hz = origin + 180, origin + 9 * 3600 + 15 * 60
    return zones, truth, S.minute_grid(t0, hz), hz


def ids(zones):
    return [z["zone_id"] for z in zones]


def cost(zones, key, zid):
    return next(z[key] for z in zones if z["zone_id"] == zid)


def test_F_knots():
    assert S.F(np.array([0, 15, 30, 60, 90]))[1:4].tolist() == pytest.approx([0.393, 0.754, 1.0])
    assert S.F(np.array([-5.0]))[0] == 0.0 and S.F(np.array([200.0]))[0] == 1.0


def test_grid(setup):
    _, _, grid, _ = setup
    assert grid.size == 552 and grid[1] - grid[0] == 60


def test_vectorised_matches_loop(setup):
    zones, truth, grid, hz = setup
    zids = ids(zones)
    rng = np.random.default_rng(7)
    for _ in range(5):
        lv = rng.integers(0, 4, size=(len(zids), grid.size)).astype(np.int8)
        r = S.score_levels(zids, truth, grid, lv, zones, horizon=hz)
        c, m, f = naive_cost(zones, truth, grid, lv, hz)
        assert r["C"] == pytest.approx(c, abs=1e-8)
        assert r["miss"] == pytest.approx(m, abs=1e-8)
        assert r["fa"] == pytest.approx(f, abs=1e-8)
    # the sensitivity knob: another beta re-weights the miss term only
    lv = rng.integers(0, 4, size=(len(zids), grid.size)).astype(np.int8)
    for beta in (0.3, 0.8):
        r = S.score_levels(zids, truth, grid, lv, zones, horizon=hz, beta=beta)
        assert r["C"] == pytest.approx(naive_cost(zones, truth, grid, lv, hz, beta)[0], abs=1e-8)
    assert r["units"] == "de"


def test_clairvoyant_is_zero(setup):
    zones, truth, grid, hz = setup
    zids = ids(zones)
    lv = S.clairvoyant_levels(zids, truth, grid, zones, horizon=hz)
    r = S.score_levels(zids, truth, grid, lv, zones, horizon=hz)
    assert r["C"] == 0.0
    assert lv.max() == 2        # ZA reaches 1 m but not 3 m
    assert lv[2].max() == 0     # ZC is unobserved: never needs a level


def test_idle_is_all_miss_and_always_max_all_fa(setup):
    zones, truth, grid, hz = setup
    zids = ids(zones)
    idle = S.score_levels(zids, truth, grid, np.zeros((3, grid.size), np.int8), zones, horizon=hz)
    # a zone never warned pays exactly its full-miss cost for each threshold reached (ZA 0.3 m and 1 m, ZB 0.3 m; both
    # arrive more than an hour after the page)
    M_za, M_zb = cost(zones, "M_de", "ZA"), cost(zones, "M_de", "ZB")
    assert idle["fa"] == 0 and idle["C"] == idle["miss"] == pytest.approx(M_za[0] + M_za[1] + M_zb[0], abs=1e-9)
    assert idle["per_zone"]["ZA"]["miss"] == pytest.approx(M_za[0] + M_za[1], abs=1e-9)
    full = S.score_levels(zids, truth, grid, np.full((3, grid.size), 3, np.int8), zones, horizon=hz)
    assert full["miss"] == 0
    # hand count: ZA k3 552 min, k2 after 04:05 (309 min), k1 after 07:15 (119); ZB k3 552, k2 552, k1 after 06:15 (179)
    A_za, A_zb = cost(zones, "A_de_per_hour", "ZA"), cost(zones, "A_de_per_hour", "ZB")
    exp = (119 * A_za[0] + 309 * A_za[1] + 552 * A_za[2] + 179 * A_zb[0] + 552 * A_zb[1] + 552 * A_zb[2]) / 60
    assert full["fa"] == pytest.approx(exp, abs=1e-9)
    assert "ZC" not in full["per_zone"]
    assert full["fa_zone_hours"] == pytest.approx((552 + 552) / 60, abs=1e-3)


def test_warning_lead_time_protects_F(setup):
    zones, truth, grid, hz = setup
    zids = ids(zones)
    tz = D.iso_to_epoch(truth["zones"]["ZA"]["T_z"])
    lv = S.clairvoyant_levels(zids, truth, grid, zones, horizon=hz)
    # raise ZA's warning only 15 min before T_z: the unprotected share is BETA (1 - F(15)) for k = 1, 2
    late = lv.copy()
    late[0, grid < tz - 15 * 60] = 0
    r = S.score_levels(zids, truth, grid, late, zones, horizon=hz)
    M = cost(zones, "M_de", "ZA")
    assert r["miss"] == pytest.approx(S.BETA * (1 - 0.393) * (M[0] + M[1]), abs=1e-9)
    # and with no level at all before arrival, the pre-arrival half of the full miss
    none_pre = lv.copy()
    none_pre[0, grid < tz] = 0
    r = S.score_levels(zids, truth, grid, none_pre, zones, horizon=hz)
    assert r["miss"] == pytest.approx(S.BETA * (M[0] + M[1]), abs=1e-9)


def test_censored_scores_only_established_thresholds(setup):
    zones, truth, grid, hz = setup
    zids = ids(zones)
    t2 = copy.deepcopy(truth)
    t2["zones"]["ZB"]["censored"] = True
    full = np.full((3, grid.size), 3, np.int8)
    r1 = S.score_levels(zids, truth, grid, full, zones, horizon=hz)
    r2 = S.score_levels(zids, t2, grid, full, zones, horizon=hz)
    # ZB's 1 m and 3 m false alarms are no longer scored
    assert r2["per_zone"]["ZB"]["fa"] == pytest.approx(179 * cost(zones, "A_de_per_hour", "ZB")[0] / 60, abs=1e-9)
    assert r1["per_zone"]["ZB"]["fa"] > r2["per_zone"]["ZB"]["fa"]


def test_stratum_and_skill(setup):
    _, truth, _, _ = setup
    assert S.stratum(truth) == "threat"
    assert S.stratum({"zones": {"a": {"observed": True, "H2": 0.4, "Z": 0.5}}}) == "advisory"
    assert S.stratum({"zones": {"a": {"observed": True, "H2": 0.1, "Z": 0.1}}}) == "null"
    rows = [{"C": 1.0, "C_idle": 10.0, "stratum": "threat", "fa": 0.5},
            {"C": 3.0, "C_idle": 10.0, "stratum": "advisory", "fa": 1.0},
            {"C": 0.7, "C_idle": 0.0, "stratum": "null", "fa": 0.7}]
    sk = S.skill(rows)
    assert sk["threat"]["S"] == pytest.approx(0.9) and sk["advisory"]["S"] == pytest.approx(0.7)
    assert sk["null"]["S"] is None and sk["null"]["fa"] == pytest.approx(0.7)
    assert sk["overall"]["S"] == pytest.approx(1 - 4.7 / 20)


def test_no_truth_scores_nothing(setup):
    zones, _, grid, hz = setup
    zids = ids(zones)
    r = S.score_levels(zids, None, grid, np.full((3, grid.size), 3, np.int8), zones, horizon=hz)
    assert r["C"] == 0 and r["n_scored_zones"] == 0


def test_noise_band_threshold_is_not_scored(setup):
    """Q7b: a threshold flagged unscored in truth.json (reading inside the gauge's noise band) is neither a miss nor a
    false alarm; the zone's other thresholds still score."""
    zones, truth, grid, hz = setup
    zids = ids(zones)
    t2 = copy.deepcopy(truth)
    t2["zones"]["ZB"]["threshold_scored"] = {"0.3": False, "1": True, "3": True}
    full = np.full((3, grid.size), 3, np.int8)
    r1 = S.score_levels(zids, truth, grid, full, zones, horizon=hz)
    r2 = S.score_levels(zids, t2, grid, full, zones, horizon=hz)
    # always-max: ZB's 0.3 m false alarms after T_end(0.3) (179 min) disappear, its 1 m and 3 m ones stay
    assert r1["per_zone"]["ZB"]["fa"] - r2["per_zone"]["ZB"]["fa"] == pytest.approx(
        179 * cost(zones, "A_de_per_hour", "ZB")[0] / 60, abs=1e-9)
    idle = np.zeros((3, grid.size), np.int8)
    i1 = S.score_levels(zids, truth, grid, idle, zones, horizon=hz)
    i2 = S.score_levels(zids, t2, grid, idle, zones, horizon=hz)
    assert i1["per_zone"]["ZB"]["miss"] > 0 and i2["per_zone"]["ZB"]["miss"] == 0
    ta = S.truth_arrays(zids, t2)
    assert not ta["scored"][1, 0] and ta["scored"][1, 1] and ta["scored"][0].all()
    # the clairvoyant still costs nothing
    lv = S.clairvoyant_levels(zids, t2, grid, zones, horizon=hz)
    assert S.score_levels(zids, t2, grid, lv, zones, horizon=hz)["C"] == 0.0
    assert S.SCORING_VERSION == "v1c-1"


def test_costs_are_required_and_validated(setup):
    zones, truth, grid, hz = setup
    zids = ids(zones)
    lv = np.zeros((3, grid.size), np.int8)
    with pytest.raises(ValueError, match="M_de"):
        S.score_levels(zids, truth, grid, lv, None, horizon=hz)
    with pytest.raises(ValueError, match="no cost coefficients"):
        S.score_levels(zids, truth, grid, lv, zones[:2], horizon=hz)
    bad = copy.deepcopy(zones)
    bad[0]["A_de_per_hour"] = [0.1, -1.0, 0.2]
    with pytest.raises(ValueError, match="finite numbers >= 0"):
        S.score_levels(zids, truth, grid, lv, bad, horizon=hz)
    # a mapping zone_id -> zone works as well as the list
    by_id = {z["zone_id"]: z for z in zones}
    assert S.score_levels(zids, truth, grid, lv, by_id, horizon=hz)["C"] == S.score_levels(
        zids, truth, grid, lv, zones, horizon=hz)["C"]


def test_zero_exposure_zone_costs_nothing(setup):
    """NZ-KERMADEC-like zone (exposure 0, all coefficients 0): any level there is free, and it adds nothing to C_idle."""
    zones, truth, grid, hz = setup
    zids = ids(zones)
    z0 = copy.deepcopy(zones)
    z0[0]["M_de"], z0[0]["A_de_per_hour"] = [0, 0, 0], [0, 0, 0]
    for lv in (np.zeros((3, grid.size), np.int8), np.full((3, grid.size), 3, np.int8)):
        r = S.score_levels(zids, truth, grid, lv, z0, horizon=hz)
        assert r["per_zone"]["ZA"]["cost"] == 0.0 and "ZA" in r["per_zone"]
    zc = S.zone_minute_cost(zids, truth, grid, z0, horizon=hz)
    assert (zc[0] == 0).all()
