"""V2 M2 DART emulator: NOAA's detection weights, the detector on synthetic series, event-mode episodes, the seismic
model's density, and an end-to-end emulation released by V1's release model."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from tsunamisim_core import dart as D
from tsunamisim_v2 import dartsim as S

ROOT = Path(__file__).resolve().parents[1]
ORIGIN = 1.5e9 + 1234.0


def tide(t):
    t = np.asarray(t, float)
    return 0.8 * np.sin(2 * math.pi * t / (12.42 * 3600)) + 0.3 * np.cos(2 * math.pi * t / (23.93 * 3600)) + 5000.0


def test_weights_are_the_cubic_extrapolation():
    assert S.lagrange_weights() == pytest.approx(S.TDA_WEIGHTS, abs=1e-12)
    assert sum(S.TDA_WEIGHTS) == pytest.approx(1.0, abs=1e-12)


def test_tda_quiet_on_tide_and_detects_a_wave():
    t = np.arange(0, 8 * 3600, S.DT15_S)
    h = tide(t)
    res = S.tda(h)
    assert not res["exceed"].any()
    assert np.nanmax(np.abs(res["resid"])) < 0.01
    k0 = int(6 * 3600 / S.DT15_S)
    wave = np.where(t >= t[k0], 0.05 * np.sin(2 * math.pi * (t - t[k0]) / 1200.0), 0.0)
    res = S.tda(h + wave)
    first = int(np.argmax(res["exceed"]))
    assert res["exceed"].any()
    assert 0 < (t[first] - t[k0]) < 300.0


def test_tda_screens_a_lone_spike():
    t = np.arange(0, 6 * 3600, S.DT15_S)
    h = tide(t)
    k = int(5 * 3600 / S.DT15_S)
    h[k] += 0.15
    assert not S.tda(h)["exceed"].any()
    h[k + 1] += 0.15      # a sustained jump is not a spike
    assert S.tda(h)["exceed"][k + 1]


def test_episodes_follow_the_v1_rule():
    trig = 3600.0 * 100 + 25 * 60
    eps = S.episodes([trig], [])
    assert eps[0]["start"] == 3600.0 * 99
    assert eps[0]["end"] == 3600.0 * 103 + 59 * 60
    eps = S.episodes([trig], [trig + 3 * 3600.0])           # an exceedance inside extends the episode
    assert eps[0]["end"] == 3600.0 * 106 + 59 * 60
    eps = S.episodes([trig], [trig + 10 * 3600.0])          # one after it starts another
    assert len(eps) == 2


def test_seismic_density_integrates_to_the_trigger_probability():
    params = json.loads((ROOT / "data" / "v2" / "dartsim" / "seismic.json").read_text())
    mw, dist = 8.2, 2500.0
    t = np.linspace(0.2, 120.0, 60001)
    f = np.exp([S.seismic_logpdf(x, mw, dist, params) for x in t])
    p = S.seismic_probability(mw, dist, params)
    assert float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(t))) == pytest.approx(p, abs=1e-3)
    assert math.exp(S.seismic_logpdf(None, mw, dist, params)) == pytest.approx(1 - p)
    assert S.seismic_time_cdf(S.seismic_time_median(dist, params), dist, params) == pytest.approx(0.5, abs=1e-6)


def emulate(seed, signal=True, seismic="off"):
    params = json.loads((ROOT / "data" / "v2" / "dartsim" / "seismic.json").read_text())
    noise = {"p": 2, "phi": [0.4, 0.1], "sigma": 0.001, "n": 1000}
    g = np.arange(math.ceil((ORIGIN - 3 * 86400) / 900) * 900, ORIGIN + 30 * 3600, 900.0)
    bg = list(zip(g.tolist(), tide(g).tolist(), strict=True))
    st = ORIGIN + np.arange(0, 24 * 3600 + 1, 60.0)
    arrival = ORIGIN + 3 * 3600 + 7 * 60
    eta = np.where(st >= arrival, 0.08 * np.sin(2 * math.pi * (st - arrival) / 1800.0), 0.0)
    return S.emulate(ORIGIN, 4000.0, 8.0, bg, st if signal else None, eta if signal else None, noise, params, seed,
                     seismic=seismic), arrival


def test_emulation_is_deterministic_and_released_by_v1():
    a, arrival = emulate(11)
    b, _ = emulate(11)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert a["cause"] == "tda"
    trig = D.epoch(a["trigger_utc"])
    assert 0 <= trig + S.BURST_LEAD_S - arrival < 300
    t = np.array([D.epoch(s[0]) for s in a["samples"]])
    mode = np.array([s[2] for s in a["samples"]])
    rel = np.array([D.epoch(s[3]) for s in a["samples"]])
    burst = (mode == 0.25)
    assert burst.sum() == S.BURST_N
    assert t[burst][0] == trig
    assert np.allclose(rel[burst], t[burst] + D.LATENCY_S)
    fill = (mode == 1.0) & (t < trig)
    # back-fill from the clock hour before the trigger (V1 keeps the 15-min sample where both exist at hh:00)
    assert t[fill][0] - (math.floor(trig / 3600) * 3600 - 3600) in (0.0, 60.0)
    assert np.allclose(rel[fill], trig + D.LATENCY_S)
    quiet, _ = emulate(11, signal=False)
    assert quiet["trigger_utc"] is None


def test_seismic_draws_are_seeded():
    a, _ = emulate(5, seismic="draw")
    b, _ = emulate(5, seismic="draw")
    assert a["seismic_trigger_utc"] == b["seismic_trigger_utc"]
    m, _ = emulate(5, seismic="mode")
    assert m["cause"] in ("seismic", "tda")


# ---------------------------------------------------------------- dartsim-2: the seismic transient and its likelihood

AR = {"p": 2, "phi": [1.2, -0.35], "sigma": 0.002, "mean": 0.0}


def test_transient_profile_tapers_and_scales():
    assert [S.transient_span_min(x) for x in (0.5, 5.0, 30.0)] == [S.TR_SPAN_MIN, 10.0, S.TR_SPAN_MAX]
    L = S.transient_span_min(10.0) + 0.5
    tau = np.array([0.0, 5.0, L - 0.01, L, 200.0])
    s = S.transient_sd(tau, 10.0)
    assert s[0] == pytest.approx(S.TR_S0_M)
    assert s[1] == pytest.approx(S.TR_S0_M * 6.0 ** -S.TR_GAMMA * (1 - (5 / L) ** 2) ** 2)
    assert s[2] > 0 and s[3] == 0 and s[4] == 0
    assert S.transient_sd(np.zeros(1), 20.0)[0] == pytest.approx(S.TR_S0_M * 2.0 ** -S.TR_BETA)
    assert S.transient_sd(np.zeros(1), 0.1)[0] == S.transient_sd(np.zeros(1), 1.0)[0]       # dt clipped
    assert S.transient_sd(np.zeros(1), 10.0, fine=True)[0] == pytest.approx(S.TR_S15_M)
    t_b = 1.5e9 + 615.0
    tw, v = S.transient_window(t_b, 1.5e9)
    assert tw[0] == 1.5e9 + 660.0 and np.all(np.diff(tw) == 60.0)
    assert tw[-1] < t_b + 30.0 + 60.0 * S.transient_span_min(615.0 / 60.0) <= tw[-1] + 60.0
    assert v == pytest.approx(S.transient_sd((tw - t_b) / 60.0, 615.0 / 60.0) ** 2)


def _toy_dart(origin, t_b, bump=0.03, which=1):
    from tsunamisim_core.data import Dart

    t1 = np.arange(math.floor(origin / 60.0) * 60.0 - 7200.0, origin + 5 * 3600.0, 60.0)
    tb = t_b + S.DT15_S * np.arange(S.BURST_N)
    t = np.concatenate([t1, tb])
    mode = np.concatenate([np.ones(t1.size), np.full(tb.size, 0.25)])
    h = np.zeros(t.size)
    off = np.flatnonzero((mode == 0.25) & (np.abs(np.mod(t, 60.0)) > 1.0))
    h[off[which]] = bump
    o = np.argsort(t, kind="stable")
    return Dart(station="X", lat=0.0, lon=0.0, t=t[o], height=h[o], mode=mode[o], release=t[o] + 60.0,
                latency_s=60.0, trigger=float(t_b))


def test_seismic_bursts_reads_the_record():
    origin = 1.5e9 + 1200.0
    t_b = origin + 615.0
    d = _toy_dart(origin, t_b)
    assert S.seismic_bursts(d.t, d.height, d.mode, origin) == [t_b]
    q = _toy_dart(origin, t_b, bump=S.FINE_CAP_M + 0.001)       # fine noise plus rounding: not seismic
    assert S.seismic_bursts(q.t, q.height, q.mode, origin) == []
    assert S.seismic_bursts(d.t, d.height, d.mode, t_b + 1.0) == []      # bursts before the origin do not count


@pytest.mark.parametrize("phase", [0.0, 15.0, 30.0, 45.0])
def test_transient_leaves_the_ar_noise_alone_outside_its_minutes(phase):
    """The whole-minute noise is the AR draw itself except at the transient's minutes (which the oracle takes as AR
    noise plus white noise, ``oracle.transient_rows``); off-minute samples are as without a transient outside the
    detecting sample's minute, the minute before it and the window plus a minute (the capped cubic's stencil); in the
    detecting sample's minute, before it, they continue the minute before it, and in the minute before that they
    take no cubic (no sample before the detecting one reads the transient)."""
    from tsunamisim_v2 import oracle as O
    from tsunamisim_v2 import realday as R

    origin = 1.5e9 + 1200.0
    t_b = math.floor((origin + 600.0) / 60.0) * 60.0 + phase
    t1 = np.arange(math.floor(origin / 60.0) * 60.0 - 7200.0, origin + 5 * 3600.0, 60.0)
    t15 = np.arange(t1[0], t1[-1], S.DT15_S)
    x1 = R.simulate_ar(t1.size, AR, np.random.Generator(np.random.PCG64(1)))
    n0, w0 = S.seismic_noise(t15, t1, x1, None, origin, np.random.Generator(np.random.PCG64(2)))
    n1, w1 = S.seismic_noise(t15, t1, x1, t_b, origin, np.random.Generator(np.random.PCG64(2)))
    tw, _ = S.transient_window(t_b, origin)
    mask = np.isin(t1, tw)
    assert np.array_equal(w0, x1) and np.array_equal(w1[~mask], x1[~mask]) and np.all(w1[mask] != x1[mask])
    t_det = t_b + S.BURST_LEAD_S
    m0 = math.ceil(t_det / 60.0 - 1e-9) * 60.0 - 60.0
    outside = (t15 <= m0 - 60.0 + 1e-6) | (t15 >= tw[-1] + 120.0 - 1e-6)
    assert np.array_equal(n0[outside], n1[outside])
    whole = ~S._off_minute(t15)
    assert np.allclose(n1[whole], np.interp(t15[whole], t1, w1))
    c0 = np.zeros(t15.size)
    c0[~whole] = S.cubic_dev(t15[~whole], t1, x1)
    before = (t15 > m0 - 60.0 + 1e-6) & (t15 <= m0 + 1e-6)          # the line and the fine noise, no cubic
    assert np.allclose(n1[before], n0[before] - c0[before], atol=1e-12)
    j0 = round((m0 - t1[0]) / 60.0)
    pre = np.flatnonzero((t15 > m0 + 1e-6) & (t15 < t_det - 1e-6))
    if pre.size:                       # x1(m0) + w drift + the same fine noise: one drift for the minute
        w = (t15[pre] - m0) / 60.0
        drift = (n1[pre] - n0[pre] + c0[pre] - x1[j0] + np.interp(t15[pre], t1, x1)) / w
        assert np.allclose(drift, drift[0]) and abs(drift[0]) < 6 * S.TR_CONT_SD_M
    det = np.flatnonzero(np.abs(t15 - t_det) < 1e-6)[0]
    if whole[det]:
        assert S.TR_DET_M[0] <= abs(n1[det] - n0[det]) <= S.TR_DET_M[1] + 1e-9
    d = _toy_dart(origin, t_b)
    tr = O.dart_transient(d, origin, t1)
    assert tr["t_b"] == t_b and t1[tr["k"]].tolist() == tw.tolist() and len(tr["v"]) == tw.size
    assert tr["det"] == (int(tr["k"][0]) if phase == 30.0 else None)


def emulate_seismic(seed, dist=1000.0, mw=8.5, signal=True, transient=True):
    params = json.loads((ROOT / "data" / "v2" / "dartsim" / "seismic.json").read_text())
    noise = {"p": 2, "phi": [0.4, 0.1], "sigma": 0.001, "n": 1000}
    g = np.arange(math.ceil((ORIGIN - 3 * 86400) / 900) * 900, ORIGIN + 30 * 3600, 900.0)
    bg = list(zip(g.tolist(), tide(g).tolist(), strict=True))
    st = ORIGIN + np.arange(0, 24 * 3600 + 1, 60.0)
    arrival = ORIGIN + 3 * 3600 + 7 * 60
    eta = np.where(st >= arrival, 0.08 * np.sin(2 * math.pi * (st - arrival) / 1800.0), 0.0)
    return S.emulate(ORIGIN, dist, mw, bg, st if signal else None, eta if signal else None, noise, params, seed,
                     seismic="draw", transient=transient)


def _arrays(out):
    s = out["samples"]
    return (np.array([D.epoch(r[0]) for r in s]), np.array([np.nan if r[1] is None else r[1] for r in s], float),
            np.array([r[2] for r in s], float))


def _dart(out):
    from tsunamisim_core.data import Dart

    t, h, mode = _arrays(out)
    rel = np.array([D.epoch(r[3]) for r in out["samples"]])
    return Dart(station="X", lat=0.0, lon=0.0, t=t, height=h, mode=mode, release=rel, latency_s=D.LATENCY_S,
                trigger=None)


def test_emulated_seismic_trigger_reads_back_and_detects():
    n_tr = n_min = 0
    for seed in range(12):
        out = emulate_seismic(seed)
        t, h, mode = _arrays(out)
        got = S.seismic_bursts(t, h, mode, ORIGIN)
        if out["transient"] is None:
            assert got == []
            continue
        n_tr += 1
        t_b = D.epoch(out["transient"])
        assert got[:1] == [t_b]
        assert -0.5 <= t_b - D.epoch(out["seismic_trigger_utc"]) < S.DT15_S + 0.5     # the next 15-s sample
        t_det = t_b + S.BURST_LEAD_S
        n_min += abs(t_det / 60.0 - round(t_det / 60.0)) < 1e-9
        # the detecting sample is an exceedance-sized jump against the minute before the burst
        j = np.flatnonzero((np.abs(t - t_det) < 1e-6) & (mode < 15))[0]
        before = np.flatnonzero((mode < 15) & (t < t_b - 1e-6) & (np.abs(np.mod(t, 60.0)) < 1e-6))[-1]
        assert abs(h[j] - h[before]) > S.TR_DET_M[0] - 0.006
        no = emulate_seismic(seed, transient=False)
        assert no["transient"] is None and S.seismic_bursts(*_arrays(no), ORIGIN) == []
    assert n_tr >= 10 and n_min >= 1


def test_oracle_takes_the_transient_exactly():
    """End to end: the oracle's 1-min stream of an emulated seismic DART leaves out at most the detecting whole minute,
    replaces the window's rows by the exact rows of AR noise plus the transient (``oracle.transient_rows``), and with
    no tsunami every innovation is N(0, 1), the window's as the plain ones near it (the toy's tide fit leaves a small
    drift that both see alike: with a flat background the window's rows have mean -0.04 and variance 1.0 over 100
    seeds, the plain rows within 30 minutes 0.04 and 1.05)."""
    from tsunamisim_v2 import oracle as O

    noise = {"p": 2, "phi": [0.4, 0.1], "sigma": 0.001, "n": 1000}
    z, zw, zp, n_tr, n_det = [], [], [], 0, 0
    for seed in range(24):
        out = emulate_seismic(seed, signal=False)
        sts = O.dart_streams(_dart(out), ORIGIN, ORIGIN + 180.0, ORIGIN + 12 * 3600.0, 0, noise, None)
        st = next(x for x in sts if x.kind == "dart1")
        if out["transient"] is None:
            assert "transient" not in st.model
            continue
        n_tr += 1
        t_b = D.epoch(out["transient"])
        tr = st.model["transient"]
        assert tr["t_b"] == t_b and tr["exact"]
        tw, v = S.transient_window(t_b, ORIGIN)
        assert st.t[tr["a"]:tr["b"]].tolist() == tw.tolist() and np.allclose(tr["v"], v)
        nan_w = np.isnan(st.e[tr["a"]:tr["b"]])
        assert nan_w.sum() == tr["n_masked"] == int(tr["det"] is not None)
        n_det += tr["det"] is not None
        it = O.innovation_terms(st, ORIGIN)
        zz = it["u"] / it["sigma"]
        win = (it["k"] >= tr["a"]) & (it["k"] < tr["b"] + it["p"])
        assert win.sum() >= tw.size - 1 and np.count_nonzero(it["coef"][win], axis=1).max() > it["p"] + 1
        near = (it["k"] >= tr["a"] - 30) & (it["k"] < tr["b"] + 30) & ~win
        z += zz.tolist()
        zw += zz[win].tolist()
        zp += zz[near].tolist()
    z, zw, zp = np.array(z), np.array(zw), np.array(zp)
    assert n_tr >= 18 and n_det >= 1
    assert abs(float(z.mean())) < 0.1 and 0.85 < float(z.var()) < 1.2
    assert abs(float(zw.mean()) - float(zp.mean())) < 0.2 and 0.75 < float(zw.var()) < 1.3


def test_no_standard_samples_in_event_mode():
    for seed in range(6):
        out = emulate_seismic(seed)
        t, _, mode = _arrays(out)
        rel = np.array([D.epoch(r[3]) for r in out["samples"]])
        for e in out["episodes_model"]:
            trig, start, end = D.epoch(e["trigger"]), D.epoch(e["start"]), D.epoch(e["end"])
            q = (mode == 15.0) & (t >= trig) & (t <= end + 60.0)
            assert not q.any()
            fill = (mode == 15.0) & (t >= start) & (t < trig)
            assert np.all(rel[fill] <= trig + 1e-6) or not fill.any()


def test_off_minute_samples_without_a_transient_stay_on_the_line():
    for seed in range(4):
        out = emulate_seismic(seed, transient=False)
        t, h, mode = _arrays(out)
        ev = (mode < 15) & (np.abs(np.mod(t, 60.0)) < 1e-6)
        whole = dict(zip(np.rint(t[ev]).astype(np.int64).tolist(), h[ev].tolist(), strict=True))
        dev = []
        for i in np.flatnonzero((mode == 0.25) & (np.abs(np.mod(t, 60.0)) > 1e-6)):
            a = int(math.floor(t[i] / 60.0) * 60)
            if a in whole and a + 60 in whole:
                dev.append(h[i] - (whole[a] + (whole[a + 60] - whole[a]) * (t[i] - a) / 60.0))
        dev = np.abs(np.array(dev))
        assert dev.size and dev.max() <= S.FINE_CAP_M + S.CUBIC_CAP_M + 0.0011     # fine noise, the capped cubic, rounding
        assert dev.max() > 0.0              # fine noise: no longer exactly the line


def test_every_seismic_trigger_has_its_own_burst():
    t0 = 3600.0 * 1000
    eps = S.episodes([t0 + 125.0], [])
    rows = S.ndbc_rows(np.arange(t0 - 86400.0, t0 + 86400.0, 900.0), lambda x: np.zeros(np.size(x)),
                       lambda x: np.zeros(np.size(x)), eps, bursts=[t0 + 125.0, t0 + 1805.0])
    burst = [r[0] for r in rows if r[1] == 3]
    assert len(burst) == 2 * S.BURST_N
    assert burst[0] == S.burst_start(t0 + 125.0) and S.burst_start(t0 + 1805.0) in burst


@pytest.mark.parametrize("late_h", [7.6, 8.2, 8.7, 9.1, 9.6, 10.3])
def test_nothing_visible_before_a_later_wave_depends_on_it(late_h):
    """dartsim-4: a re-trigger's back-fill that touches the first episode is not released before that re-trigger."""
    params = json.loads((ROOT / "data" / "v2" / "dartsim" / "seismic.json").read_text())
    noise = {"p": 2, "phi": [0.4, 0.1], "sigma": 0.001, "n": 1000}
    g = np.arange(math.ceil((ORIGIN - 3 * 86400) / 900) * 900, ORIGIN + 30 * 3600, 900.0)
    bg = list(zip(g.tolist(), tide(g).tolist(), strict=True))
    st = ORIGIN + np.arange(0, 24 * 3600 + 1, 60.0)
    late = ORIGIN + late_h * 3600

    def wave(at):
        return np.where((st >= at) & (st < at + 1800), 0.08 * np.sin(2 * math.pi * (st - at) / 1800.0), 0.0)

    first = wave(ORIGIN + 3 * 3600 + 420)
    one, two = (S.emulate(ORIGIN, 4000.0, 8.0, bg, st, eta, noise, params, 11, seismic="off")
                for eta in (first, first + wave(late)))
    assert len(one["episodes_model"]) == 1 and len(two["episodes_model"]) == 2
    trig2 = S.burst_start(D.epoch(two["episodes_model"][1]["trigger"]))
    for now in np.arange(ORIGIN, late, 300.0):
        va, vb = D.visible(one["samples"], now), D.visible(two["samples"], now)
        assert va["t"].tolist() == vb["t"].tolist() and va["h"].tolist() == vb["h"].tolist()
    a = D._arrays(two["samples"])
    end1 = D.epoch(two["episodes_model"][0]["end"])
    fill = (a["mode"] == 1.0) & (a["t"] > end1) & (a["t"] < trig2)
    assert fill.any() and np.allclose(a["release"][fill], trig2 + D.LATENCY_S)


@pytest.mark.parametrize("gap", [(-600.0, 900.0), (-1500.0, 300.0)])
def test_a_missing_burst_does_not_move_the_trigger_to_the_back_fill(gap):
    """dartsim-4: with the burst in a gap of the record, neither the trigger nor any sample comes before the trigger."""
    origin = D.epoch("2026-01-01T00:20:00Z")
    trig = origin + 3.5 * 3600
    eps = S.episodes([trig], [trig + 30.0])

    def level(x):
        x = np.asarray(x, float)
        return np.where((x >= trig + gap[0]) & (x <= trig + gap[1]), np.nan, 0.0)

    rows = S.ndbc_rows(np.array([]), level, level, eps)
    known = [{"start": e["start"], "trigger": S.burst_start(e["trigger"]), "end": e["end"]} for e in eps]
    assert D.epoch(D.build_samples(rows, origin)["trigger_utc"]) < trig - 3600       # inferred: the back-fill's start
    b = D.build_samples(rows, origin, known_episodes=known)
    assert D.epoch(b["trigger_utc"]) == trig
    assert min(D.epoch(s[3]) for s in b["samples"]) >= trig + D.LATENCY_S


def test_a_burst_names_the_trigger_when_a_gap_cuts_off_the_first_back_fill_minute():
    origin = D.epoch("2026-01-01T00:20:00Z")
    trig = origin + 600.0
    eps = S.episodes([trig], [trig + 30.0])
    start = eps[0]["start"]

    def level(x):
        x = np.asarray(x, float)
        return np.where((x > start + 30.0) & (x < start + 75 * 60.0), np.nan, 0.0)

    rows = S.ndbc_rows(np.array([]), level, level, eps)
    known = [{"start": e["start"], "trigger": S.burst_start(e["trigger"]), "end": e["end"]} for e in eps]
    b = D.build_samples(rows, origin, known_episodes=known)
    assert (D.epoch(b["trigger_utc"]), b["trigger_basis"]) == (trig, "15-s burst")


def test_release_never_depends_on_a_later_wave_whatever_the_gaps():
    """Random first triggers, later waves and gaps in the record, some on whole clock hours: what is visible, and what
    is announced, before the later trigger is the same without it, and every sample comes out at its own time."""
    base = D.epoch("2026-01-01T00:00:00Z")
    rng = np.random.default_rng(20261230)

    def build(o, trig, exc, gaps):
        eps = S.episodes(trig, exc)

        def level(x):
            x = np.asarray(x, float)
            h = np.round(np.sin(x / 7000.0), 3)
            for a, b in gaps:
                h = np.where((x >= a) & (x <= b), np.nan, h)
            return h

        t15 = np.arange(math.floor((o - 86400) / 900) * 900, o + 86400, 900.0)
        known = [{"start": e["start"], "trigger": S.burst_start(e["trigger"]), "end": e["end"]} for e in eps]
        b = D.build_samples(S.ndbc_rows(t15, level, level, eps, bursts=trig), o, known_episodes=known)
        return known, b, D._arrays(b["samples"])

    for _ in range(250):
        o = base + int(rng.integers(0, 86400))
        seismic = rng.random() < 0.7
        t1 = o + (60 * rng.uniform(1, 40) if seismic else 3600 * rng.uniform(0.5, 6))
        exc = [t1 + 30.0, *(t1 + 3600 * x for x in rng.uniform(0, 3, rng.integers(0, 3)))]
        trig = [t1] if seismic else []
        late = max(exc) + 3600 * rng.uniform(1, 9)
        gaps = []
        for _ in range(int(rng.integers(0, 4))):
            a = (t1, o, late, t1 + 3600 * rng.uniform(-2, 9))[rng.integers(4)] + 60 * rng.uniform(-90, 30)
            w = 60 * (rng.uniform(1, 20) if rng.random() < 0.5 else rng.uniform(20, 180))
            if rng.random() < 0.4:
                a = math.floor(a / 3600) * 3600 - 30.0 * int(rng.integers(2))
            if rng.random() < 0.4:
                w = math.ceil((a + w) / 3600) * 3600 - a - 30.0
            gaps.append((a, a + w))
        now = late + D.LATENCY_S - 16.0
        seen, said = [], []
        for x in (exc, [*exc, late]):
            known, b, arr = build(o, trig, x, gaps)
            k = arr["release"] <= now
            seen.append([arr[c][k].tolist() for c in ("t", "h", "mode", "release")])
            tr = D.epoch(b["trigger_utc"]) if b["trigger_utc"] else None
            said.append(tr if tr is not None and tr + D.LATENCY_S <= now else None)
        assert seen[0] == seen[1] and said[0] == said[1]
        ev = arr["mode"] < 15.0
        own = [min(max(t, e["trigger"]) for e in known if e["start"] - 1 <= t <= e["end"] + 1) for t in arr["t"][ev]]
        assert np.all(np.abs(arr["release"][ev] - np.array(own) - D.LATENCY_S) <= 1.0)
