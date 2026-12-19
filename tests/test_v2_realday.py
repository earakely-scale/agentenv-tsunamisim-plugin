"""V2 M2 real days: the pool rule, outage masks, the AR(2) noise model and the Ljung-Box whiteness test."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from tsunamisim_v2 import realday as R

ROOT = Path(__file__).resolve().parents[1]


def test_chi2_sf_matches_scipy():
    for k in (1, 2, 8, 18, 40):
        for q in (0.01, 0.5, 3.0, 17.3, 60.0, 200.0):
            assert R.chi2_sf(q, k) == pytest.approx(stats.chi2.sf(q, k), rel=1e-7, abs=1e-14)


def test_ljung_box_matches_the_formula():
    e = np.random.Generator(np.random.PCG64(1)).standard_normal(500)
    q, p = R.ljung_box(e, 20, 2)
    z = e - e.mean()
    n = z.size
    r = np.array([np.sum(z[k:] * z[:-k]) for k in range(1, 21)]) / np.sum(z * z)
    assert q == pytest.approx(n * (n + 2) * np.sum(r * r / (n - np.arange(1, 21))))
    assert p == pytest.approx(stats.chi2.sf(q, 18))
    assert p > 0.01


def test_fit_ar_recovers_an_ar2_with_gaps():
    model = {"p": 2, "phi": [0.6, -0.25], "sigma": 0.002, "mean": 0.0}
    x = R.simulate_ar(20000, model, np.random.Generator(np.random.PCG64(2)))
    x[::97] = np.nan
    fit = R.fit_ar(x, 2)
    assert fit["phi"] == pytest.approx([0.6, -0.25], abs=0.03)
    assert fit["sigma"] == pytest.approx(0.002, rel=0.03)
    e = R.innovations(x, fit)
    assert R.ljung_box(e, 20, 2)[1] > 0.001
    assert math.isfinite(R.ar_loglik(x, fit))


def test_fit_ar_is_stationary():
    x = np.cumsum(np.random.Generator(np.random.PCG64(3)).standard_normal(3000))    # a random walk
    assert R.is_stationary(R.fit_ar(x, 2)["phi"])


def test_outage_runs_round_trip():
    ok = np.array([1, 1, 0, 0, 1, 0, 1, 1, 0], bool)
    runs = R.runs_of_false(ok)
    assert runs == [(2, 4), (5, 6), (8, 9)]
    assert np.array_equal(R.mask_from_runs(ok.size, runs), ok)


def test_select_blocks_follows_its_rule():
    quakes = [R.day_epoch(2018, 6, 1) + 3600.0, R.day_epoch(2021, 2, 10)]
    a = R.select_blocks(quakes, seed=7)
    assert a == R.select_blocks(quakes, seed=7)
    assert len(a) == R.N_BLOCKS
    starts = sorted(R.day_epoch(*map(int, (b["days"][0][:4], b["days"][0][5:7], b["days"][0][8:10]))) for b in a)
    assert min(np.diff(starts)) >= R.MIN_BLOCK_GAP_DAYS * R.DAY_S
    for s in starts:
        for q in quakes:
            assert not (s + R.SPAN_ALL[0] * R.DAY_S <= q < s + R.SPAN_ALL[1] * R.DAY_S)
    years = [b["days"][0][:4] for b in a]
    assert all(years.count(str(y)) in (7, 8) for y in range(2016, 2026))


def test_pinned_pool_matches_the_rule():
    pool = json.loads((ROOT / "data" / "v2" / "realdays" / "pool.json").read_text())
    quakes = [R.day_epoch(*map(int, (q[:4], q[5:7], q[8:10]))) + int(q[11:13]) * 3600 + int(q[14:16]) * 60
              + int(q[17:19]) for q in pool["exclusion"]["quake_times_utc"]]
    blocks = R.select_blocks(quakes, seed=pool["seed"])
    assert [b["block_id"] for b in blocks] == [b["block_id"] for b in pool["blocks"]]
    assert sum(len(b["days"]) for b in pool["blocks"]) == 365
