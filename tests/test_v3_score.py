"""V3's main score and task selection (decided 2026-12-29; tsunamisim_v2.regret.task_score, scripts/v3_select_tasks.py):
the score's bounds and anchors, the main set's exact cutoff, the minute-2 cut, the quiet tasks' quotas and the
reproducible draw. The score on real season files, the env's reward and the task files are tested in
tests/test_v2_score_logs.py."""

from __future__ import annotations

import math

import numpy as np
import pytest
from fixtures import v2_season_toy as T

from tsunamisim_core import scoring
from tsunamisim_v2 import regret as RG


@pytest.fixture(scope="module")
def sel():
    return T.load_script("v3_select_tasks")


def test_the_score_lies_in_0_1_and_the_raw_value_is_kept():
    rng = np.random.default_rng(5)
    for r, ri in zip(rng.exponential(2.0, 2000), rng.exponential(2.0, 2000), strict=True):
        s = RG.task_score(r, ri)
        assert 0.0 <= s["score"] <= 1.0 and s["score_raw"] <= 1.0
        assert s["score"] == min(1.0, max(0.0, s["score_raw"]))
        assert s["score_raw"] == pytest.approx(1.0 - r / max(ri, 1.0))
    assert RG.task_score(30.0, 2.0) == {"score": 0.0, "score_raw": -14.0}    # the clip hides how much worse


def test_the_oracle_scores_1_and_idle_0_where_idle_costs_one_death_or_more():
    for ri in (0.0, 0.3, 0.7, 1.0, 5.0, 1e4):
        assert RG.task_score(0.0, ri)["score"] == 1.0                         # the oracle (R = 0)
    for ri in (1.0, 1.5, 40.0, 1e4):
        assert RG.task_score(ri, ri) == {"score": 0.0, "score_raw": 0.0}      # idle, R_idle >= 1
    assert RG.task_score(0.4, 0.4)["score"] == pytest.approx(0.6)            # idle below the floor: 1 - R_idle
    assert RG.IDLE_FLOOR == 1.0 and RG.SCORE_VERSION == "v3-score-1"


def test_r_idle_zero_divides_by_the_floor():
    assert RG.task_score(0.0, 0.0)["score"] == 1.0
    assert RG.task_score(0.25, 0.0)["score"] == pytest.approx(0.75)
    assert RG.task_score(2.0, 0.0) == {"score": 0.0, "score_raw": -1.0}


def test_bad_regrets_are_refused():
    for r, ri in ((-0.1, 1.0), (1.0, -0.1), (math.nan, 1.0), (1.0, math.inf)):
        with pytest.raises(ValueError, match="finite and non-negative"):
            RG.task_score(r, ri)
    assert RG.task_score(-1e-12, 1.0)["score"] == 1.0                         # float residue of a zero regret


def test_the_main_sets_cutoff_is_exact():
    """Doing nothing scores more than 0.3 exactly when R_idle < 0.7; R_idle = 0.7 stays in the main set."""
    assert RG.in_main_set(0.7) and RG.in_main_set(0.7000000001) and RG.in_main_set(1.0) and RG.in_main_set(50.0)
    assert not RG.in_main_set(math.nextafter(0.7, 0.0)) and not RG.in_main_set(0.0) and not RG.in_main_set(0.69)
    assert RG.task_score(0.69, 0.69)["score"] > 0.3 and RG.task_score(0.71, 0.71)["score"] < 0.3
    assert RG.task_score(0.7, 0.7)["score"] == pytest.approx(0.3)


def test_the_scored_regret_leaves_out_a_v3_labels_minute_2():
    origin = 1_000_000_000.0
    t_grid = scoring.minute_grid(origin + 120.0, origin + 420.0)              # label: minutes 2..6
    grid = scoring.minute_grid(origin + 180.0, origin + 420.0)                # session: minutes 3..6
    ec = np.zeros((2, 4, t_grid.size))
    ec[0, 0, 0] = 9.0                                                          # minute 2: idle would pay 9
    ec[0, 0, 1:] = 0.5                                                         # later: idle pays 0.5 a minute
    ec[1, 1:, :] = 0.2                                                         # zone 1: idle is best
    lv = np.zeros((2, grid.size), np.int8)
    lv[1, -1] = 2                                                              # a needless warning at the end
    out = RG.scored_regret(ec, t_grid, origin, grid, lv)
    assert out["minutes_cut"] == 1
    assert out["R_idle"] == pytest.approx(0.5 * (t_grid.size - 1))           # minute 2 not counted
    assert out["R"] == pytest.approx(out["R_idle"] + 0.2)
    assert out["score"] == pytest.approx(max(0.0, 1.0 - out["R"] / max(out["R_idle"], 1.0)))
    same = RG.scored_regret(ec, t_grid, origin, t_grid, np.zeros((2, t_grid.size), np.int8))
    assert same["minutes_cut"] == 0 and same["R_idle"] == pytest.approx(9.0 + 0.5 * (t_grid.size - 1))
    with pytest.raises(ValueError, match="scored minutes"):
        RG.scored_regret(ec, t_grid, origin, grid[1:], lv[:, 1:])


def test_quiet_quotas_are_five_percent_of_the_final_count_split_by_main_counts(sel):
    q = sel.quiet_quotas({"a": 950, "b": 950})
    assert sum(q.values()) == 100 and q == {"a": 50, "b": 50}                 # 100 / (1,900 + 100) = 5 %
    q = sel.quiet_quotas({"a": 1000, "b": 300, "c": 0, "d": 600})
    assert sum(q.values()) == round(1900 * 5 / 95) == 100
    assert q["c"] == 0 and q["a"] > q["d"] > q["b"]
    for k, v in q.items():
        assert abs(v - 100 * {"a": 1000, "b": 300, "c": 0, "d": 600}[k] / 1900) < 1.0
    assert sel.quiet_quotas({"a": 0}) == {"a": 0}


def _r_idle(rng, seasons):
    return {s: {f"v2-{s}-{i:012x}": float(rng.choice([rng.uniform(0.0, 0.7), rng.uniform(0.7, 30.0)]))
                for i in range(n)} for s, n in seasons.items()}


def test_the_selection_is_the_same_from_the_same_seed_and_uses_r_idle_only(sel):
    r = _r_idle(np.random.default_rng(1), {"kk": 400, "jt": 300, "pc": 200})
    a = sel.select(r, 12345)
    shuffled = {s: dict(reversed(list(v.items()))) for s, v in r.items()}
    assert sel.select(shuffled, 12345)["tasks"] == {s: a["tasks"][s] for s in r}   # order of ids does not matter
    b = sel.select(r, 12346)
    quiet = {s: {t["episode_id"] for t in a["tasks"][s] if t["set"] == "quiet"} for s in r}
    assert quiet != {s: {t["episode_id"] for t in b["tasks"][s] if t["set"] == "quiet"} for s in r}
    for s, v in r.items():
        for t in a["tasks"][s]:
            assert t["R_idle"] == v[t["episode_id"]]
            assert (t["set"] == "main") == (v[t["episode_id"]] >= 0.7)
            if t["set"] == "quiet":
                assert v[t["episode_id"]] < 0.7
    assert a["n_final"] == a["n_main"] + a["n_quiet"] and a["shortfall"] == 0
    assert a["n_quiet"] == round(a["n_main"] * 5 / 95)
    assert abs(a["quiet_share"] - 0.05) < 0.01
    assert a["seed"] == 12345 and a["score_version"] == RG.SCORE_VERSION
    ids = sel.training_ids(a, "kk")
    assert len(ids) == sum(t["set"] in ("main", "quiet") for t in a["tasks"]["kk"])
    with pytest.raises(ValueError, match="seed"):
        sel.select(r, -1)


def test_a_season_with_too_few_dropped_tasks_reports_its_shortfall(sel):
    r = {"big": {f"b{i}": 5.0 for i in range(190)} | {"bq": 0.1},              # 190 main, 1 dropped
         "small": {f"s{i}": 5.0 for i in range(10)} | {f"sq{i}": 0.2 for i in range(9)}}
    out = sel.select(r, 7)
    by = {x["season"]: x for x in out["seasons"]}
    assert by["big"]["quiet_quota"] == 10 and by["big"]["n_quiet"] == 1 and by["big"]["shortfall"] == 9
    assert by["small"]["quiet_quota"] == 1 and by["small"]["n_quiet"] == 1 and by["small"]["shortfall"] == 0
    assert out["shortfall"] == 9 and out["n_quiet"] == 2
