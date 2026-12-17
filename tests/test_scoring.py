"""Scoring (contract section 7) on the SYNTHETIC fixture: the vectorised scorer against a plain-loop transcription of
the formula, the clairvoyant (C = 0), idle (miss only), always-max (false alarms only), censoring and pooled skill."""

from __future__ import annotations

import copy

import numpy as np
import pytest
from fixtures.common import EID, FIXTURE_ROOT

from tsunamisim_core import data as D
from tsunamisim_core import scoring as S

TH, W, A = (0.3, 1.0, 3.0), (1, 1, 1), (0.05, 0.005, 0.001)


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


def naive_cost(zone_ids, truth, grid, levels, horizon):
    total = miss = fa = 0.0
    for i, zid in enumerate(zone_ids):
        z = truth["zones"].get(zid)
        if not z or not z["observed"]:
            continue
        Y = (z["H2"], z["Z"], z["Z"])
        tz = D.iso_to_epoch(z["T_z"])
        for k in range(3):
            te = D.iso_to_epoch(z["T_end"][("0.3", "1", "3")[k]])
            reached = Y[k] >= TH[k]
            if z.get("censored") and not reached:
                continue
            for j, t in enumerate(grid):
                if t < tz:
                    L = (tz - t) / 60
                    m = Fp(L) - Fp(L - 1)
                elif te is not None and t <= te:
                    m = 1 / 60
                else:
                    m = 0.0
                ok = reached and te is not None and t <= te
                lv = levels[i, j]
                cm = W[k] * (1 - A[k]) * m * reached * (lv < k + 1)
                cf = W[k] * (A[k] / 60) * (not ok) * (lv >= k + 1)
                miss += cm
                fa += cf
    total = miss + fa
    return total, miss, fa


@pytest.fixture(scope="module")
def setup():
    zones = D.load_zones(FIXTURE_ROOT)
    zids = [z["zone_id"] for z in zones]
    truth = D.load_truth(FIXTURE_ROOT, EID)
    origin = D.iso_to_epoch("2099-01-01T00:00:00Z")
    t0, hz = origin + 180, origin + 9 * 3600 + 15 * 60
    return zids, truth, S.minute_grid(t0, hz), hz


def test_F_knots():
    assert S.F(np.array([0, 15, 30, 60, 90]))[1:4].tolist() == pytest.approx([0.393, 0.754, 1.0])
    assert S.F(np.array([-5.0]))[0] == 0.0 and S.F(np.array([200.0]))[0] == 1.0


def test_grid(setup):
    _, _, grid, _ = setup
    assert grid.size == 552 and grid[1] - grid[0] == 60


def test_vectorised_matches_loop(setup):
    zids, truth, grid, hz = setup
    rng = np.random.default_rng(7)
    for _ in range(5):
        lv = rng.integers(0, 4, size=(len(zids), grid.size)).astype(np.int8)
        r = S.score_levels(zids, truth, grid, lv, horizon=hz)
        c, m, f = naive_cost(zids, truth, grid, lv, hz)
        assert r["C"] == pytest.approx(c, abs=1e-5)
        assert r["miss"] == pytest.approx(m, abs=1e-5)
        assert r["fa"] == pytest.approx(f, abs=1e-5)


def test_clairvoyant_is_zero(setup):
    zids, truth, grid, hz = setup
    lv = S.clairvoyant_levels(zids, truth, grid, horizon=hz)
    r = S.score_levels(zids, truth, grid, lv, horizon=hz)
    assert r["C"] == 0.0
    assert lv.max() == 2        # ZA reaches 1 m but not 3 m
    assert lv[2].max() == 0     # ZC is unobserved: never needs a level


def test_idle_is_all_miss_and_always_max_all_fa(setup):
    zids, truth, grid, hz = setup
    idle = S.score_levels(zids, truth, grid, np.zeros((3, grid.size), np.int8), horizon=hz)
    assert idle["fa"] == 0 and idle["C"] == idle["miss"] > 10
    full = S.score_levels(zids, truth, grid, np.full((3, grid.size), 3, np.int8), horizon=hz)
    assert full["miss"] == 0
    # hand count: ZA k3 552 min, k2 after 04:05 (309 min), k1 after 07:15 (119); ZB k3 552, k2 552, k1 after 06:15 (179)
    exp = (552 * 0.001 + 309 * 0.005 + 119 * 0.05 + 552 * 0.001 + 552 * 0.005 + 179 * 0.05) / 60
    assert full["fa"] == pytest.approx(exp, abs=1e-6)
    assert "ZC" not in full["per_zone"]
    assert full["fa_zone_hours"] == pytest.approx((552 + 552) / 60, abs=1e-3)


def test_warning_lead_time_protects_F(setup):
    zids, truth, grid, hz = setup
    tz = D.iso_to_epoch(truth["zones"]["ZA"]["T_z"])
    lv = S.clairvoyant_levels(zids, truth, grid, horizon=hz)
    # raise ZA's warning only 15 min before T_z: the unprotected share is 1 - F(15) for k = 1, 2
    late = lv.copy()
    late[0, grid < tz - 15 * 60] = 0
    r = S.score_levels(zids, truth, grid, late, horizon=hz)
    assert r["miss"] == pytest.approx((1 - 0.393) * ((1 - 0.05) + (1 - 0.005)), abs=1e-6)


def test_censored_scores_only_established_thresholds(setup):
    zids, truth, grid, hz = setup
    t2 = copy.deepcopy(truth)
    t2["zones"]["ZB"]["censored"] = True
    full = np.full((3, grid.size), 3, np.int8)
    r1 = S.score_levels(zids, truth, grid, full, horizon=hz)
    r2 = S.score_levels(zids, t2, grid, full, horizon=hz)
    # ZB's 1 m and 3 m false alarms are no longer scored
    assert r2["per_zone"]["ZB"]["fa"] == pytest.approx(179 * 0.05 / 60, abs=1e-6)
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
    zids, _, grid, hz = setup
    r = S.score_levels(zids, None, grid, np.full((3, grid.size), 3, np.int8), horizon=hz)
    assert r["C"] == 0 and r["n_scored_zones"] == 0


def test_noise_band_threshold_is_not_scored(setup):
    """Q7b: a threshold flagged unscored in truth.json (reading inside the gauge's noise band) is neither a miss nor a
    false alarm; the zone's other thresholds still score."""
    zids, truth, grid, hz = setup
    t2 = copy.deepcopy(truth)
    t2["zones"]["ZB"]["threshold_scored"] = {"0.3": False, "1": True, "3": True}
    full = np.full((3, grid.size), 3, np.int8)
    r1 = S.score_levels(zids, truth, grid, full, horizon=hz)
    r2 = S.score_levels(zids, t2, grid, full, horizon=hz)
    # always-max: ZB's 0.3 m false alarms after T_end(0.3) (179 min) disappear, its 1 m and 3 m ones stay
    assert r1["per_zone"]["ZB"]["fa"] - r2["per_zone"]["ZB"]["fa"] == pytest.approx(179 * 0.05 / 60, abs=1e-6)
    idle = np.zeros((3, grid.size), np.int8)
    i1 = S.score_levels(zids, truth, grid, idle, horizon=hz)
    i2 = S.score_levels(zids, t2, grid, idle, horizon=hz)
    assert i1["per_zone"]["ZB"]["miss"] > 0 and i2["per_zone"]["ZB"]["miss"] == 0
    ta = S.truth_arrays(zids, t2)
    assert not ta["scored"][1, 0] and ta["scored"][1, 1] and ta["scored"][0].all()
    # the clairvoyant still costs nothing
    lv = S.clairvoyant_levels(zids, t2, grid, horizon=hz)
    assert S.score_levels(zids, t2, grid, lv, horizon=hz)["C"] == 0.0
    assert S.SCORING_VERSION == "v1b-1"
