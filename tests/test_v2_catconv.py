"""The catalogue-truth convergence experiment's report (scripts/v2_catalogue_convergence.py) on SYNTHETIC rows: the
paired differences, their SEs and the pre-stated rule (docs/v2/oracle.md)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from fixtures import v2_season_toy as T

SIZES = [10, 20, 40]


@pytest.fixture(scope="module")
def cc():
    return T.load_script("v2_catalogue_convergence")


def write_rows(out, R: dict[int, np.ndarray]):
    (out / "season").mkdir(parents=True)
    (out / "season" / "season.json").write_text(json.dumps({"truth_rows": 10}))
    (out / "rows").mkdir()
    n = len(R[SIZES[0]])
    for i in range(n):
        per_n = {str(s): {"R_bayes": float(R[s][i]), "C_bayes": float(R[s][i]),
                          "policies": {p: {"R": 1.0 + i + (p == "R2")} for p in ("R0", "R2", "R3")},
                          "ess": [float(s), 1.0]} for s in SIZES}
        row = {"index": i, "sizes": SIZES, "prune_nats": 50.0, "per_n": per_n, "ess_minutes": [3, 60],
               "played": {"R0": {"stratum": "advisory"}}, "seconds": {"oracle": 1.0, "play": 0.5},
               "stages": [{"t_end_min": 15.0, "kept": {str(s): 2 for s in SIZES}}]}
        (out / "rows" / f"e{i:04d}.json").write_text(json.dumps(row))


def test_paired_difference_and_se(cc):
    a = np.array([1.0, 2.0, 3.0, 4.0])
    b = a + np.array([0.1, -0.1, 0.2, 0.0])
    r = cc.paired(a, b, b)
    d = b - a
    assert r["rel"] == pytest.approx(d.mean() / b.mean())
    assert r["se_rel"] == pytest.approx(d.std(ddof=1) / 2.0 / b.mean())
    assert r["pass"] == (abs(r["rel"]) + 1.96 * r["se_rel"] < 0.02)


def test_rule_adopts_the_smallest_passing_n(cc, tmp_path):
    rng = np.random.default_rng(1)
    base = rng.uniform(1.0, 2.0, 400)
    R = {10: base, 20: base * (1 + rng.normal(0, 0.01, 400)), 40: base * (1 + rng.normal(0, 0.01, 400))}
    write_rows(tmp_path, R)
    rep = cc.report(tmp_path)
    assert rep["rule"]["pass_by_doubling"] == {"10->20": True, "20->40": True}
    assert rep["rule"]["outcome"].startswith("adopt") and rep["rule"]["N"] == 10
    assert rep["rho"]["10"]["rho"]["R3"] == pytest.approx(1.0)


def test_rule_reports_the_trend_when_the_risk_still_moves(cc, tmp_path):
    rng = np.random.default_rng(2)
    base = rng.uniform(1.0, 2.0, 400)
    R = {10: base, 20: base * 1.10, 40: base * 1.10 * 1.05}
    write_rows(tmp_path, R)
    rep = cc.report(tmp_path)
    assert rep["rule"]["pass_by_doubling"]["20->40"] is False
    a = math.log2((0.1 / 1.1) / (0.05 / 1.05))
    assert rep["rule"]["power"] == pytest.approx(a, rel=1e-6)
    assert rep["rule"]["implied_N"] == pytest.approx(20 * ((0.05 / 1.05) / 0.02) ** (1 / a), rel=1e-6)
