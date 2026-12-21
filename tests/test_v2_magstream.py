"""V2 M2 magnitude-stream emulator (magstream-2): determinism, every reported value's cell probabilities summing to
one and matching the sampler's frequencies, the exact density against the sampler, a unit-level SBC, and the pinned
split."""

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


@pytest.mark.parametrize("c", ["at", "us_ww", "us_mwb"])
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
    assert len(mags) / 3000 == pytest.approx(MS.presence(p, 8.3), abs=0.01)
    for x in (8.1, 8.2, 8.3, 8.4):
        emp = np.mean(np.isclose(mags, x))
        th = math.exp(MS.log_first_mag(x, 8.3, p["mag_first"], 0.1))
        assert emp == pytest.approx(th, abs=4 * math.sqrt(th * (1 - th) / len(mags)) + 1e-3)
    fu = MS.delay_cdf(MS.HORIZON_MIN, p["delay"], 8.3)
    ks = stats.kstest(delays, lambda t: np.array([MS.delay_cdf(x, p["delay"], 8.3) / fu for x in np.atleast_1d(t)]))
    assert ks.pvalue > 1e-3
    # no release in 24 h has probability 0 (the W-phase channel is always present)
    assert MS.logpdf([], sc, PARAMS) <= MS.LOG_FLOOR + 1e-6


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
    assert MS.channel_of(dict(base, source="us", product="moment-tensor", mag_type="Mwr")) == "us_mwc"
    assert MS.channel_of(dict(base, source="us", product="moment-tensor", mag_type="Mwb")) == "us_mwb"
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


# ---------------------------------------------------------------- magstream-2: reported values as cells

def _depth_models():
    ch = PARAMS["channels"]
    out = {"at_origin": ch["at"]["location"]["origin"]["depth"], "us_origin": ch["us_ww"]["location"]["origin"]["depth"]}
    for c in MS.MT_CHANNELS:
        out[f"{c}_mt"] = ch[c]["location"]["moment-tensor"]["depth"]
    return out


def _coarse(dm):
    """The model with a decimal lattice of at most 1 decimal (the code path is the same for every precision; the
    finer lattices only make the sum longer)."""
    if "decimals" not in dm["lattice"]:
        return dm
    return dict(dm, lattice={"decimals": {"0": 0.4, "1": 0.6}})


def _depth_support(dm, hi):
    lat = dm["lattice"]
    vals = set(float(m["value"]) for m in dm.get("masses", []))
    if "nodes" in lat:
        vals |= set(lat["nodes"])
    else:
        for js in lat["decimals"]:
            j = int(js)
            vals |= {round(k * 10.0 ** -j, j) for k in range(0, int(hi * 10 ** j) + 1)}
    return sorted(vals)


@pytest.mark.parametrize("name", list(_depth_models()))
@pytest.mark.parametrize("mu", [6.0, 24.0, 51.3])
def test_depth_cells_sum_to_one(name, mu):
    dm = _coarse(_depth_models()[name])
    sds = [dm["sd"]] + ([dm["wide"]["sd"]] if "wide" in dm else [])
    vals = _depth_support(dm, mu + 12 * max(sds) + 40)
    for k in (0, 1):
        p = np.array([float(np.exp(MS.depth_logp(v, mu, dm, k, mu))) for v in vals])
        assert p.sum() == pytest.approx(1.0, abs=1e-9), (name, k)
        assert min(vals[i] for i in np.flatnonzero(p > 1e-12)) >= min(5.0, dm.get("floor") or 99.0) - 1e-9


@pytest.mark.parametrize("name", list(_depth_models()))
def test_depth_sampler_matches_cells(name):
    dm = _depth_models()[name]
    rng = np.random.Generator(np.random.PCG64(11))
    n, mu, k = 20000, 21.0, 0
    draws = np.array([MS.depth_sample(rng, mu, dm, k, mu) for _ in range(n)])
    vals, cnt = np.unique(np.round(draws, 6), return_counts=True)
    for v, c in zip(vals, cnt, strict=True):
        th = float(np.exp(MS.depth_logp(float(v), mu, dm, k, mu)))
        assert c / n == pytest.approx(th, abs=5 * math.sqrt(th * (1 - th) / n) + 2e-4), (name, v)
    assert draws.min() >= 5.0 - 1e-9


def test_latlon_cells_sum_to_one_and_match_sampler():
    decs = {"1": 0.8, "3": 0.2}
    lat0, lon0, sd = 50.03, 157.06, 14.0
    lats = np.round(np.arange(48.5, 51.6, 0.001), 3)
    lons = np.round(np.arange(154.6, 159.6, 0.001), 3)
    # the cells factorise per precision: sum over each lattice separately
    tot = 0.0
    for js, q in decs.items():
        j = int(js)
        la = [x for x in lats if MS._on_lattice(x, j)]
        lo = [x for x in lons if MS._on_lattice(x, j)]
        h = 0.5 * 10.0 ** -j
        s_lat = math.degrees(sd / MS.EARTH_R_KM)
        pl = MS.log_cell(np.array(la) - h, np.array(la) + h, lat0, s_lat)
        po = MS.log_cell(np.array(lo) - h - lon0, np.array(lo) + h - lon0, 0.0, s_lat / math.cos(math.radians(lat0)))
        tot += q * float(np.exp(pl).sum() * np.exp(po).sum())
    assert tot == pytest.approx(1.0, abs=1e-6)
    rng = np.random.Generator(np.random.PCG64(5))
    draws = [MS.latlon_sample(rng, lat0, lon0, sd, decs) for _ in range(20000)]
    for v in ((50.0, 157.1), (50.1, 157.0), (49.9, 157.0)):
        emp = np.mean([d == v for d in draws])
        th = float(np.exp(MS.latlon_logp(v[0], v[1], lat0, lon0, sd, decs)))
        assert emp == pytest.approx(th, abs=5 * math.sqrt(th / 20000) + 2e-4)


@pytest.mark.parametrize("mag", [7.6, 8.3, 8.9])
def test_centroid_lag_pmf_sums_to_one_and_matches_sampler(mag):
    lg = PARAMS["channels"]["us_ww"]["centroid_lag"]
    p = np.array([math.exp(MS.lag_logp(L, mag, lg)) for L in range(0, 4000)])
    assert p.sum() == pytest.approx(1.0, abs=1e-6)
    rng = np.random.Generator(np.random.PCG64(2))
    d = np.array([MS.lag_sample(rng, mag, lg) for _ in range(20000)])
    assert np.mean(d == 0) == pytest.approx(p[0], abs=0.01)
    assert np.mean(d) == pytest.approx(float(np.sum(np.arange(4000) * p)), rel=0.03)


@pytest.mark.parametrize("c", ["at", "us_ww", "us_ff"])
def test_release_second_pmf_sums_to_one(c):
    """sum over every second of P(first release at that second) = 1, by telescoping cells: the cells
    ((u - 1)/60, u/60] of the vectorised delay_logcell over all u tile (0, top]."""
    p = PARAMS["channels"][c]
    base = 0 if MS.ANCHOR.get(c) is None else 1100
    sample = [base + 1, base + 61, base + 3601, MS.HORIZON_S]
    for s in sample:                                   # the scalar function equals the vectorised cell
        u = s - base
        top = MS.HORIZON_MIN - base / 60.0
        want = float(MS.delay_logcell((u - 1) / 60.0, u / 60.0, p["delay"], 8.2)
                     - MS.delay_logcell(0.0, top, p["delay"], 8.2))
        assert float(MS.first_release_logp(p, s, base, 8.2)) == pytest.approx(want, abs=1e-12)
    u = np.arange(1, MS.HORIZON_S - base + 1)
    sh = p["delay"]["beta"] * (8.2 - MS.MW_REF)
    tot = sum(c_["w"] * np.exp(MS.log_cell(np.log(np.maximum(u - 1, 1e-300) / 60.0), np.log(u / 60.0),
                                           c_["mu"] + sh, c_["sigma"])).sum() for c_ in p["delay"]["components"])
    top = float(np.exp(MS.delay_logcell(0.0, MS.HORIZON_MIN - base / 60.0, p["delay"], 8.2)))
    assert tot / top == pytest.approx(1.0, abs=1e-9)


def test_gap_pmf_sums_to_one():
    p = PARAMS["channels"]["us_ww"]
    s_prev = 1500
    tot = sum(math.exp(MS.gap_logp(p, s_prev, s_prev + u)) for u in range(60, 3000))
    tail = math.exp(MS.trailing_logp(p, s_prev, s_prev + 2999)) - (1 - p["continue"])
    assert tot + tail == pytest.approx(p["continue"], abs=1e-9)


def test_streams_look_like_comcat():
    """Every stream has an origin first; NEIC's first release carries its origin; depths are physical; finite faults
    copy an origin's real time; moment tensors' centroid times do not precede the origin."""
    for seed in range(300):
        sc = scenario(7.6 + 0.004 * seed)
        rows = MS.sample(sc, PARAMS, seed)
        assert rows and rows[0]["product"] == "origin"
        us = [r for r in rows if r["source"] == "us"]
        first = [r for r in us if r["release_utc"] == us[0]["release_utc"]]
        assert any(r["product"] == "origin" for r in first)
        for r in rows:
            assert r["depth_km"] >= 5.0
            o = MS._epoch(r["origin_utc"])
            if r["product"] == "finite-fault":
                assert not r["origin_utc"].endswith("T00:00:00Z") or o == sc.origin
                assert o == sc.origin
            elif r["product"] == "moment-tensor":
                assert o >= sc.origin
            if r["source"] == "at" and not MS.alaska(sc.lat, sc.lon):
                assert MS.n_decimals(r["lat"]) <= 4
                assert float(r["depth_km"]).is_integer()


def test_unit_level_sbc_of_the_stream():
    """Simulation-based calibration on a toy catalogue (Mw, hypocentre and centroid depths varying): draw a scenario
    from the uniform prior, a stream from it, the posterior over the catalogue by ``loglik``; the posterior CDF of the
    true Mw (randomised at ties) is uniform."""
    from types import SimpleNamespace

    rng = np.random.Generator(np.random.PCG64(17))
    n = 60
    mw = np.round(rng.uniform(7.5, 9.0, n), 3)
    hz = rng.uniform(10.0, 50.0, n)
    cat = SimpleNamespace(n=n, mw=mw, hypo=np.column_stack([np.full(n, 50.0), np.full(n, 157.0), hz]),
                          centroid=np.column_stack([np.full(n, 49.8), np.full(n, 157.3), hz - rng.uniform(0, 8, n)]),
                          mech=np.tile([215.0, 18.0, 90.0], (n, 1)))
    u = []
    for rep in range(250):
        i = int(rng.integers(n))
        sc = MS.Scenario(mw=float(mw[i]), lat=50.0, lon=157.0, depth_km=float(hz[i]), origin=ORIGIN, strike=215.0,
                         dip=18.0, rake=90.0, centroid=tuple(cat.centroid[i]))
        rows = MS.sample(sc, PARAMS, 9000 + rep)
        t = ORIGIN + 60.0 * float(rng.uniform(20, 1440))
        ll = MS.loglik(rows, cat, PARAMS, ORIGIN, np.array([t]))[:, 0]
        w = np.exp(ll - ll.max())
        w /= w.sum()
        below = w[mw < mw[i]].sum()
        at = w[mw == mw[i]].sum()
        u.append(below + float(rng.random()) * at)
    assert stats.kstest(u, "uniform").pvalue > 1e-3
