"""V2 regret: hand-computed cases, the Bayes policy's zero regret, levels from a V1 log and the season ratios."""

import math

import numpy as np
import pytest

from tsunamisim_v2 import oracle as O
from tsunamisim_v2 import regret as RG


def test_regret_hand_case():
    # one zone, three minutes; EC[l] per minute
    ec = np.array([[[5.0, 1.0, 2.0],      # level 0
                    [3.0, 2.0, 2.0],      # level 1
                    [4.0, 3.0, 0.5],      # level 2
                    [9.0, 9.0, 9.0]]])    # level 3
    r = RG.regret_of_levels(ec, np.array([[0, 0, 0]]))
    # minute 0: 5 - 3; minute 1: 1 - 1; minute 2: 2 - 0.5
    assert r["R"] == pytest.approx(2.0 + 0.0 + 1.5)
    assert r["EC_policy"] == pytest.approx(8.0) and r["EC_bayes"] == pytest.approx(4.5)
    assert r["n_minutes_off_bayes"] == 2
    assert RG.regret_of_levels(ec, np.array([[1, 0, 2]]))["R"] == 0.0
    assert RG.regret_of_levels(ec, np.array([[3, 3, 3]]))["R"] == pytest.approx(6 + 8 + 8.5)
    with pytest.raises(ValueError):
        RG.regret_of_levels(ec, np.array([[4, 0, 0]]))
    with pytest.raises(ValueError):
        RG.regret_of_levels(ec, np.array([[0, 0]]))


def test_two_zone_hand_case_from_tables():
    # Z = 2, T = 2, M = 1 everywhere, A = 60 (so A / 60 = 1); beta = 1 and F linear-in-bins slopes as V1's
    t_grid = np.array([0.0, 60.0])
    tb = {k: np.zeros((2, 3, 2)) for k in O.TABLE_KEYS}
    tb["a1"][0, 0] = [0.4, 0.4]      # zone 0, 0.3 m: 40 % chance of an arrival 1-15 min ahead
    tb["b"][0, 0] = [0.6, 0.6]       # ... and 60 % chance level >= 1 is a false alarm
    tb["apost"][1, 1] = [0.0, 0.5]   # zone 1, 1 m: post-arrival miss mass in minute 1
    tb["b"][1, :] = [[0.2, 0.2], [0.1, 0.1], [0.1, 0.1]]
    w = O.Weights(M=np.ones((2, 3)), A=np.full((2, 3), 60.0), beta=0.5)
    s1 = 0.393 / 15.0
    ec = O.expected_cost(tb, w)
    # zone 0: level 0 costs the expected miss of 0.3 m, beta s1 a1; level >= 1 costs b(0.3 m) = 0.6
    assert ec[0, 0, 0] == pytest.approx(0.5 * s1 * 0.4)
    assert ec[0, 1, 0] == pytest.approx(0.6) and ec[0, 3, 0] == pytest.approx(0.6)
    # zone 1, minute 1: level 0 and 1 carry the 1 m post-arrival miss (1 - beta) apost; level 2 costs b0 + b1
    assert ec[1, 0, 1] == pytest.approx(0.25) and ec[1, 1, 1] == pytest.approx(0.2 + 0.25)
    assert ec[1, 2, 1] == pytest.approx(0.3) and ec[1, 3, 1] == pytest.approx(0.4)
    res = O.OracleResult(tables=tb, t_grid=t_grid, origin=0.0, horizon=120.0, zone_ids=["a", "b"], meta={})
    out = RG.episode_regret(res, {"idle": np.zeros((2, 2), np.int8), "bayes": O.bayes_levels(ec)}, w)
    assert out["policies"]["bayes"]["R"] == 0.0
    assert out["policies"]["idle"]["R"] == pytest.approx(0.0)      # idle is Bayes here: 0.25 < 0.3
    assert np.array_equal(out["bayes_levels"], np.zeros((2, 2)))


def test_levels_from_a_v1_log():
    t_grid = 1000.0 + 60.0 * np.arange(5)
    log = {"products": [{"seq": 1, "issued_utc": "1970-01-01T00:17:40Z", "levels": {"a": 2}},    # t = 1060
                        {"seq": 2, "issued_utc": "1970-01-01T00:19:30Z", "levels": {"a": 1, "b": 3}}]}  # t = 1170
    lv = RG.levels_from_log(log, ["a", "b"], t_grid)
    assert lv.tolist() == [[0, 2, 2, 1, 1], [0, 0, 0, 3, 3]]


def test_rho_and_its_error():
    rows = [{"R0": 10.0, "R3": 4.0}, {"R0": 0.0, "R3": 0.5}, {"R0": 30.0, "R3": 6.0}]
    r = RG.rho(rows, ["R0", "R3"])
    assert r["rho"]["R0"] == 1.0 and r["rho_se"]["R0"] == 0.0
    assert r["rho"]["R3"] == pytest.approx(10.5 / 40.0)
    q = 10.5 / 40.0
    d = np.array([4 - 10 * q, 0.5, 6 - 30 * q])
    assert r["rho_se"]["R3"] == pytest.approx(math.sqrt(1.5 * float(d @ d)) / 40.0)
    assert RG.rho([{"R0": 0.0, "R1": 1.0}], ["R1"])["rho"]["R1"] is None


def test_calibration_of_cost():
    rows = [{"C": 1.0, "EC": 0.5}, {"C": 0.0, "EC": 0.5}, {"C": 2.0, "EC": 1.5}]
    c = RG.calibration_of_cost(rows)
    assert c["mean_diff"] == pytest.approx(0.5 / 3) and c["ratio"] == pytest.approx(3.0 / 2.5)
    assert c["se"] == pytest.approx(np.std([0.5, -0.5, 0.5], ddof=1) / math.sqrt(3))


def test_se_certificate_hand_cases():
    """Minute 0: the weights sit on one row (ESS 1, every probability 0 or 1, delta-method SE 0): the smoothed Kish
    bound fails it. Minute 1: ESS 10,000 and p = 1/2: SE 0.005 passes. Minute 2: ESS 50, every probability 0:
    q~ = 0.5 / 51, SE 0.0137 passes; at ESS 40 it would be 0.0171 and fail."""
    Z, K, T = 2, 3, 3
    ess = np.array([1.0, 10000.0, 50.0])
    tb = {k: np.zeros((Z, K, T)) for k in RG.CERT_KEYS}
    tb["p"][:, :, 0] = 1.0
    tb["b"][:, :, 0] = 1.0
    tb["p"][:, :, 1] = 0.5
    tb["p_se"] = np.zeros((Z, K, T))
    tb["ess"] = ess
    c = RG.se_certificate(tb)
    se = c["se_by_minute_max"]
    assert se[0] == pytest.approx(math.sqrt(0.75 * 0.25))
    assert se[1] == pytest.approx(math.sqrt((5000.5 / 10001) * (5000.5 / 10001) / 10000))
    q = 0.5 / 51
    assert se[2] == pytest.approx(math.sqrt(q * (1 - q) / 50))
    assert not c["all_ok"] and c["first_failing_minute_index"] == 0
    assert c["share_minutes_ok"] == pytest.approx(2 / 3)
    tb["ess"] = np.array([1.0, 10000.0, 40.0])
    assert RG.se_certificate(tb)["share_minutes_ok"] == pytest.approx(1 / 3)
    tb["p_se"][0, 0, 1] = 0.02                         # the delta-method SE counts when it is the larger
    assert RG.se_certificate(tb)["share_minutes_ok"] == 0.0
