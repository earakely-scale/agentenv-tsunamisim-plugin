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
