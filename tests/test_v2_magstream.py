"""V2 M2 magnitude-stream emulator: determinism, the exact density against the sampler, and the pinned split."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from tsunamisim_v2 import magstream as MS

ROOT = Path(__file__).resolve().parents[1]
PARAMS = json.loads((ROOT / "data" / "v2" / "magstream" / "params.json").read_text())
ORIGIN = 1.7e9


def scenario(mw=8.0):
    return MS.Scenario(mw=mw, lat=50.0, lon=157.0, depth_km=30.0, origin=ORIGIN, strike=215.0, dip=18.0, rake=90.0)


def test_sample_is_deterministic():
    a = json.dumps(MS.sample(scenario(), PARAMS, 1234), sort_keys=True)
    b = json.dumps(MS.sample(scenario(), PARAMS, 1234), sort_keys=True)
    c = json.dumps(MS.sample(scenario(), PARAMS, 1235), sort_keys=True)
    assert a == b
    assert a != c


def test_rows_are_v1_comcat_rows():
    keys = {"release_utc", "source", "product", "code", "origin_utc", "lat", "lon", "depth_km", "mag", "mag_type",
            "strike", "dip", "rake", "review_status", "withheld", "release_suspect"}
    for seed in range(50):
        rows = MS.sample(scenario(), PARAMS, seed)
        times = [r["release_utc"] for r in rows]
        assert times == sorted(times)
        for r in rows:
            assert set(r) == keys
            assert MS.channel_of(r) is not None
            assert ORIGIN < MS._epoch(r["release_utc"]) <= ORIGIN + MS.HORIZON_MIN * 60 + 1


@pytest.mark.parametrize("c", ["at", "us_ww", "us_body"])
@pytest.mark.parametrize("mw", [7.0, 7.83, 8.8])
def test_first_magnitude_pmf_sums_to_one_and_matches_cdf(c, mw):
    m, res = PARAMS["channels"][c]["mag_first"], PARAMS["channels"][c]["resolution"]
    grid = [MS._round_res(mw + k * res, res) for k in range(-60, 61)]
    pmf = [math.exp(MS.log_first_mag(x, mw, m, res)) for x in grid]
    assert sum(pmf) == pytest.approx(1.0, abs=1e-6)
    for x, p in zip(grid[50:70], pmf[50:70], strict=True):
        below, at = MS.first_mag_cdf(x, mw, m, res)
        assert at == pytest.approx(p, rel=1e-9, abs=1e-12)
        assert below == pytest.approx(sum(q for g, q in zip(grid, pmf, strict=True) if g < x - 1e-9), abs=1e-6)


@pytest.mark.parametrize("c", list(MS.CHANNELS))
def test_delay_density_integrates_to_cdf(c):
    d = PARAMS["channels"][c]["delay"]
    t = np.exp(np.linspace(math.log(0.05), math.log(MS.HORIZON_MIN), 40001))
    f = np.array([math.exp(MS.delay_logpdf(x, d, 8.1)) for x in t])
    integral = float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(t)))
    assert integral == pytest.approx(MS.delay_cdf(MS.HORIZON_MIN, d, 8.1) - MS.delay_cdf(0.05, d, 8.1), abs=2e-4)


def test_sampler_matches_the_density():
    """First W-phase magnitude frequencies and first-release delays of 3000 draws agree with log_first_mag and
    delay_cdf; the empty stream has probability prod(1 - presence)."""
    sc = scenario(8.3)
    p = PARAMS["channels"]["us_ww"]
    mags, delays = [], []
    for seed in range(3000):
        rows = MS.sample(sc, PARAMS, seed)
        rel = MS._releases_by_channel(rows, sc.origin, sc.origin + MS.HORIZON_MIN * 60)["us_ww"]
        if rel:
            mags.append(rel[0].mag)
            delays.append(rel[0].delay_min - 1 / 120)   # the sampler rounds release times up to the second
    assert len(mags) / 3000 == pytest.approx(p["presence"], abs=0.01)
    for x in (8.1, 8.2, 8.3, 8.4):
        emp = np.mean(np.isclose(mags, x))
        th = math.exp(MS.log_first_mag(x, 8.3, p["mag_first"], 0.1))
        assert emp == pytest.approx(th, abs=4 * math.sqrt(th * (1 - th) / len(mags)) + 1e-3)
    fu = MS.delay_cdf(MS.HORIZON_MIN, p["delay"], 8.3)
    ks = stats.kstest(delays, lambda t: np.array([MS.delay_cdf(x, p["delay"], 8.3) / fu for x in np.atleast_1d(t)]))
    assert ks.pvalue > 1e-3
    empty = sum(math.log(1 - PARAMS["channels"][c]["presence"]) for c in MS.CHANNELS)
    assert MS.logpdf([], sc, PARAMS) == pytest.approx(empty, abs=1e-9)


def test_logpdf_prefers_the_true_magnitude():
    """Streams drawn at Mw 8.0 are more likely under Mw 8.0 than under 7.6 or 8.4 on average (the oracle's use)."""
    mws = (7.6, 8.0, 8.4)
    lp = dict.fromkeys(mws, 0.0)
    for seed in range(200):
        rows = MS.sample(scenario(8.0), PARAMS, seed)
        for mw in mws:
            v = MS.logpdf(rows, scenario(mw), PARAMS)
            assert math.isfinite(v)
            lp[mw] += v
    assert lp[8.0] > lp[7.6] and lp[8.0] > lp[8.4]


def test_logpdf_at_an_earlier_time_only_sees_released_rows():
    sc = scenario(8.0)
    rows = MS.sample(sc, PARAMS, 7)
    t = sc.origin + 30 * 60
    early = [r for r in rows if MS._epoch(r["release_utc"]) <= t]
    assert MS.logpdf(rows, sc, PARAMS, t) == pytest.approx(MS.logpdf(early, sc, PARAMS, t))


def test_nelder_mead_finds_a_quadratic_minimum():
    x = MS._nelder_mead(lambda v: (v[0] - 1.5) ** 2 + 3 * (v[1] + 0.25) ** 2 + 1, [0.0, 0.0], [0.5, 0.5])
    assert x == pytest.approx([1.5, -0.25], abs=1e-4)


def test_ks_uniform_matches_scipy():
    u = np.random.Generator(np.random.PCG64(3)).random(60) ** 1.3
    d, p = MS._ks_uniform(u)
    ref = stats.kstest(u, "uniform")
    assert d == pytest.approx(ref.statistic, abs=1e-12)
    assert p == pytest.approx(ref.pvalue, abs=0.02)


def test_channel_of():
    base = {"mag": 7.4, "withheld": False, "release_suspect": False}
    assert MS.channel_of(dict(base, source="at", product="origin", mag_type="mi")) == "at"
    assert MS.channel_of(dict(base, source="us", product="origin", mag_type="mww")) == "us_ww"
    assert MS.channel_of(dict(base, source="us", product="moment-tensor", mag_type="Mww")) == "us_ww"
    assert MS.channel_of(dict(base, source="us", product="moment-tensor", mag_type="Mwr")) == "us_body"
    assert MS.channel_of(dict(base, source="us", product="origin", mag_type="mb")) == "us_fast"
    assert MS.channel_of(dict(base, source="us", product="finite-fault", mag_type="Mww")) == "us_ff"
    assert MS.channel_of(dict(base, source="pt", product="origin", mag_type="mi")) is None
    assert MS.channel_of(dict(base, source="at", product="origin", mag_type="mi", withheld=True)) is None


def test_split_is_pinned_and_follows_its_rule():
    split = json.loads((ROOT / "data" / "v2" / "magstream" / "split.json").read_text())
    train, held = set(split["train"]), set(split["held_out"])
    assert not train & held
    v1 = {e["comcat_id"]: e["split"] for e in json.loads((ROOT / "data" / "v1" / "events.json").read_text())}
    for cid in train | held:
        expect_held = (v1[cid] != "dev") if cid in v1 else int(hashlib.sha256(cid.encode()).hexdigest(), 16) % 3 == 0
        assert (cid in held) == expect_held, cid
    assert PARAMS["version"] == MS.VERSION
    assert PARAMS["era_start_utc"] == MS.ERA_START_UTC
