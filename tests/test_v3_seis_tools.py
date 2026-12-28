"""V3 seismic desk tools: picker, Mwp on analytic pulses, arrivals, the W-phase job writer, and the real-noise
helpers (docs/v3/seismic_tools.md)."""

import json
import math
import os
import re
import time
from pathlib import Path

import numpy as np
import pytest

from tsunamisim_v3.seismic import realnoise as RN
from tsunamisim_v3.seismic.tools import clip as CL
from tsunamisim_v3.seismic.tools import mwp as MWP
from tsunamisim_v3.seismic.tools import picker as PK
from tsunamisim_v3.seismic.tools import wphase as WP

# ---------------------------------------------------------------- analytic far-field P pulses


def far_field_velocity(mw, dist_deg, p_time, half, n, dt, fp=1.0):
    """Vertical velocity of the whole-space far-field P displacement u = F^P M0'(t - T_P) / (4 pi rho alpha^3 r),
    with the tool's own rho, alpha and r (the case the formula inverts exactly). The moment rate is a sin^2 pulse of
    duration 2 half (unit area), so the velocity is analytic and smooth: m0 / (4 pi rho alpha^3 r) times
    (pi / T^2) sin(2 pi (t - T_P) / T) on [T_P, T_P + T]."""
    m0 = 10 ** (1.5 * mw + 9.1)
    t = dt * np.arange(n)
    big_t = 2.0 * half
    x = t - p_time
    v = np.where((x >= 0) & (x <= big_t), (2 * np.pi / big_t ** 2) * np.sin(2 * np.pi * x / big_t), 0.0)
    return t, fp * m0 * v / MWP.moment_factor(dist_deg), m0


@pytest.mark.parametrize("mw,half", [(6.5, 4.0), (7.5, 12.0), (8.0, 25.0)])
def test_mwp_recovers_moment_of_analytic_pulse(mw, half):
    dt, p, dist = 0.2, 900.0, 40.0
    _t, v, m0 = far_field_velocity(mw, dist, p, half, int(1500 / dt), dt)
    rng = np.random.default_rng(1)
    v = v + 1e-9 * rng.standard_normal(v.size) + 3e-7          # tiny noise and a constant offset (the baseline)
    s = MWP.station_mwp(v, 0.0, dt, p, p + 400.0, dist)
    assert s.ok, s.reason
    assert s.m0 == pytest.approx(m0, rel=2e-3)
    assert s.mwp == pytest.approx(mw + MWP.RADIATION_OFFSET, abs=2e-3)
    assert s.window == pytest.approx((p, p + MWP.WINDOW_MAX_S))
    net = MWP.network_mwp([s, s])
    assert net["mwp_mean"] == pytest.approx(s.mwp)
    assert net["mwp"] == pytest.approx((s.mwp - 1.03) / 0.843)


def test_mwp_radiation_offset_is_the_rms_pattern():
    # the average pattern sqrt(4/15) = 0.52 lowers Mw by 0.19; the +0.2 offset restores it to within 0.01
    dt, p, dist = 0.2, 900.0, 60.0
    _t, v, _m0 = far_field_velocity(7.0, dist, p, 6.0, int(1300 / dt), dt, fp=math.sqrt(4 / 15))
    s = MWP.station_mwp(v + 1e-10 * np.random.default_rng(2).standard_normal(v.size), 0.0, dt, p, None, dist)
    assert abs(s.mwp - 7.0) < 0.01


def test_mwp_window_ends_at_s_and_saturates():
    # a 200 s source: the window to S (P + 60 s) sees only part of the moment, so Mwp is low by construction
    dt, p, dist, mw = 0.2, 700.0, 20.0, 8.5
    _t, v, _m0 = far_field_velocity(mw, dist, p, 100.0, int(1300 / dt), dt)
    v = v + 1e-9 * np.random.default_rng(3).standard_normal(v.size)
    s = MWP.station_mwp(v, 0.0, dt, p, p + 60.0, dist)
    assert s.ok and s.window[1] == pytest.approx(p + 60.0)
    share = 60.0 / 200.0 - math.sin(2 * math.pi * 60.0 / 200.0) / (2 * math.pi)   # sin^2 area up to 60 s of 200
    assert s.m0 == pytest.approx(10 ** (1.5 * mw + 9.1) * share, rel=2e-3)
    assert s.mwp == pytest.approx(mw + math.log10(share) / 1.5 + MWP.RADIATION_OFFSET, abs=2e-3)


def test_mwp_uses_nothing_after_release():
    dt, p, dist = 0.2, 900.0, 40.0
    t, v, _ = far_field_velocity(7.5, dist, p, 12.0, int(1500 / dt), dt)
    v = v + 1e-9 * np.random.default_rng(4).standard_normal(v.size)
    rel = p + 70.0
    a = MWP.station_mwp(v, 0.0, dt, p, None, dist, t_release=rel)
    w = v.copy()
    w[t > rel] = 1e3          # garbage after the release time
    b = MWP.station_mwp(w, 0.0, dt, p, None, dist, t_release=rel)
    c = MWP.station_mwp(v[t <= rel], 0.0, dt, p, None, dist)
    assert a == b == c
    assert a.window[1] == pytest.approx(rel)


def test_mwp_rejects_noise_and_outages():
    dt, p, dist = 0.2, 900.0, 40.0
    rng = np.random.default_rng(5)
    noise = 1e-7 * rng.standard_normal(int(1300 / dt))
    assert not MWP.station_mwp(noise, 0.0, dt, p, None, dist).ok
    t, v, _ = far_field_velocity(7.5, dist, p, 12.0, int(1300 / dt), dt)
    v = v + 1e-9 * rng.standard_normal(v.size)
    g = v.copy()
    g[(t > p - 200) & (t < p - 150)] = np.nan      # outage inside the baseline
    s = MWP.station_mwp(g, 0.0, dt, p, None, dist)
    assert not s.ok and "baseline" in s.reason


# ---------------------------------------------------------------- picker


def onset_trace(dt=0.2, n=6000, t_on=800.0, amp=20.0, seed=0):
    rng = np.random.default_rng(seed)
    t = dt * np.arange(n)
    x = rng.standard_normal(n)
    s = np.where(t >= t_on, amp * np.exp(-(t - t_on) / 20.0) * np.sin(2 * np.pi * 1.0 * (t - t_on)), 0.0)
    return t, x + s


def test_pick_finds_onset():
    _t, x = onset_trace()
    pk = PK.pick_p(x, 0.0, 0.2, (700.0, 900.0))
    assert pk is not None
    assert abs(pk.time - 800.0) <= 0.6
    assert pk.trigger_time >= pk.time and pk.snr > 5


def test_pick_none_on_noise_and_deterministic():
    _t, x = onset_trace(amp=0.0, seed=7)
    assert PK.pick_p(x, 0.0, 0.2, (100.0, 1100.0)) is None
    _t, x = onset_trace(seed=8)
    assert PK.pick_p(x, 0.0, 0.2, (700.0, 900.0)) == PK.pick_p(x.copy(), 0.0, 0.2, (700.0, 900.0))


def test_pick_causal_and_release_invariant():
    t, x = onset_trace(seed=9)
    a = PK.pick_p(x, 0.0, 0.2, (700.0, 900.0), t_release=850.0)
    y = x.copy()
    y[t > 850.0] = 1e6
    assert a == PK.pick_p(y, 0.0, 0.2, (700.0, 900.0), t_release=850.0)
    # more data released later does not move an earlier pick (causal filter, trailing windows)
    assert a == PK.pick_p(x, 0.0, 0.2, (700.0, 900.0), t_release=1100.0)


def test_pick_threshold_is_six_in_v3pick2():
    """Decision T12 A: v3pick-2 triggers at STA/LTA >= 6 (v3pick-1: 4); a weak onset that peaks between the two is
    picked only when the caller asks for 4, and every pick records its threshold and version."""
    assert PK.THRESHOLD == 6.0 and PK.PICKER_VERSION == "v3pick-2"
    _t, x = onset_trace(amp=2.0, seed=100)
    weak = PK.pick_p(x, 0.0, 0.2, (700.0, 900.0), threshold=4.0)
    assert weak is not None and 4.0 <= weak.peak_ratio < 6.0 and weak.threshold == 4.0
    assert PK.pick_p(x, 0.0, 0.2, (700.0, 900.0)) is None
    _t, x = onset_trace(seed=0)
    pk = PK.pick_p(x, 0.0, 0.2, (700.0, 900.0))
    assert pk.threshold == 6.0 and pk.version == "v3pick-2" and pk.to_dict()["threshold"] == 6.0


def test_pick_skips_outage():
    t, x = onset_trace(seed=10)
    y = x.copy()
    y[(t > 780.0) & (t < 790.0)] = np.nan     # outage just before the onset: the LTA restarts after it
    pk = PK.pick_p(y, 0.0, 0.2, (700.0, 900.0))
    assert pk is None or pk.time >= 790.0 + PK.LTA_S - 1.0


def test_sta_lta_matches_direct_means():
    rng = np.random.default_rng(11)
    cf = rng.random(500)
    r = PK.sta_lta(cf, 5, 50)
    k = 321
    assert r[k] == pytest.approx(cf[k - 4:k + 1].mean() / cf[k - 49:k + 1].mean())
    assert np.all(np.isnan(r[:49]))


# ---------------------------------------------------------------- arrivals (ObsPy)


def test_obspy_is_the_seismic_extra():
    """ObsPy is declared as the package's ``seismic`` extra, and a tool that needs it says so when it is missing."""
    import tomllib

    pp = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())
    assert any(d.startswith("obspy") for d in pp["project"]["optional-dependencies"]["seismic"])
    try:
        import obspy  # noqa: F401
    except ImportError:
        from tsunamisim_v3.seismic.tools import arrivals as AR

        with pytest.raises(ImportError, match=r"seismic extra"):
            AR.travel_times(30.0, 0.0)


def test_arrivals_iasp91():
    pytest.importorskip("obspy")
    from tsunamisim_v3.seismic.tools import arrivals as AR

    tt = AR.travel_times(30.0, 0.0)
    assert 360.0 < tt["P"] < 380.0 and tt["S"] > tt["P"]
    deep = AR.travel_times(30.0, 50.0)
    assert deep["pP"] > deep["P"]
    near = AR.travel_times(5.0, 60.0)          # iasp91 names the first arrival p here, and has no P
    assert "P" not in near and 70.0 < near["p"] < 75.0 and "S" in near
    out = AR.predicted_arrivals(0.0, 0.0, 10.0, {"B.X": (30.0, 0.0), "A.Y": (0.0, 60.0)})
    assert list(out) == ["A.Y", "B.X"]
    assert out["B.X"]["distance_deg"] == pytest.approx(30.0)
    assert out["A.Y"]["azimuth"] == pytest.approx(90.0, abs=1e-6)
    assert out == AR.predicted_arrivals(0.0, 0.0, 10.0, {"B.X": (30.0, 0.0), "A.Y": (0.0, 60.0)})


# ---------------------------------------------------------------- W-phase job files (no ga-wphase run here)


def sts1_like():
    # a second-order velocity seismometer, 360 s, damping 0.707: what ga-wphase's response fit reproduces exactly
    w0 = 2 * np.pi / 360.0
    p = w0 * complex(-0.707, 0.707)
    return WP.Response(poles=[p, p.conjugate()], zeros=[0j, 0j], normalization=1.0, normalization_freq=0.02,
                       sensitivity=2.0e9, sensitivity_freq=0.02)


def test_wphase_job_files(tmp_path):
    obspy = pytest.importorskip("obspy")
    data = np.arange(100.0)
    data[40:45] = np.nan
    rec = WP.Record("XX", "AAA", "00", "LHZ", 10.0, 20.0, 5.0, 1.0e9, 1.0, data, sts1_like())
    job = WP.make_job([rec], {"latitude": 1.0, "longitude": 2.0, "depth": 30.0, "time": 1.0e9 - 600},
                      t_release=1.0e9 + 80.0, job_dir=tmp_path, gf_h5="/x/db.h5", n_workers=2)
    st = obspy.read(str(tmp_path / "waveforms.mseed"))
    assert len(st) == 2
    assert [len(tr) for tr in st] == [40, 36]                   # cut at the release time (samples 0..80)
    assert st[1].stats.starttime.timestamp == pytest.approx(1.0e9 + 45.0)
    assert np.array_equal(st[1].data, data[45:81])
    inv = obspy.read_inventory(str(tmp_path / "inventory.xml"))
    cha = inv[0][0][0]
    assert cha.response.instrument_sensitivity.value == pytest.approx(2.0e9)
    assert cha.response.get_paz().poles[0] == pytest.approx(sts1_like().poles[0])
    j = json.loads(job.read_text())
    assert j["params"]["wp_tw_factor"] == 15.0 and j["inputs"]["n_traces"] == 2
    with pytest.raises(KeyError):
        WP.make_job([rec], {"latitude": 1.0, "longitude": 2.0, "depth": 30.0, "time": 0.0}, 1.0e9, tmp_path,
                    "/x", bogus=1)


def test_wphase_errors_hide_local_paths(tmp_path):
    """A failed run returns its error with the job's directory and Green's-function path replaced."""
    job = tmp_path / "season-x" / "ep-17"
    job.mkdir(parents=True)
    gf = str(tmp_path / "gf" / "prem.hdf5")
    (job / "job.json").write_text(json.dumps({"greens_functions": gf}))
    fake = tmp_path / "fake_python.sh"
    fake.write_text(f"#!/bin/sh\necho \"Traceback: cannot open {gf} in $(pwd)\" >&2\nexit 3\n")
    fake.chmod(0o755)
    out = WP.run_job(job / "job.json", str(fake))
    assert not out["ok"] and out["error"] == "runner exit 3"
    assert "<greens-functions>" in out["stderr_tail"] and "<job>" in out["stderr_tail"]
    assert "season-x" not in out["stderr_tail"] and str(tmp_path) not in out["stderr_tail"]


_OK_RESULT = {"Error": None, "Warnings": [], "OL1": {"magnitude": 7.4, "nstations": 30},
              "MomentTensor": {"drmag": 7.27, "drmagt": "Mww", "drlat": 1.0, "drlon": 2.0, "drdepth": 30.5}}


def _fake_runner(tmp_path: Path, first_line: str) -> tuple[Path, Path]:
    """A job directory and a stand-in for the runner's interpreter: it runs ``first_line``, then writes a result."""
    job = tmp_path / "job"
    job.mkdir(parents=True)
    (job / "job.json").write_text(json.dumps({"greens_functions": "/x/db.h5"}))
    fake = tmp_path / "fake_python.sh"
    fake.write_text(f"#!/bin/sh\n{first_line}\nprintf '%s' '{json.dumps(_OK_RESULT)}' > result.json\nexit 0\n")
    fake.chmod(0o755)
    return job / "job.json", fake


def test_wphase_runner_ignores_a_hanging_git_on_the_callers_path(tmp_path, monkeypatch):
    """ObsPy's import runs `git rev-parse`; a git that hangs, first on the caller's PATH, is not the runner's: it
    gets a fixed system PATH (``RUNNER_PATH``), so the run ends at once and the fake git never starts."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    mark = tmp_path / "fake_git_ran"
    (bindir / "git").write_text(f"#!/bin/sh\ntouch '{mark}'\nsleep 30\n")
    (bindir / "git").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}:{os.environ.get('PATH', '')}")
    job, fake = _fake_runner(tmp_path, "git rev-parse --show-toplevel > /dev/null 2>&1")
    t0 = time.monotonic()
    out = WP.run_job(job, str(fake), timeout_s=10.0)
    assert out["ok"] and out["mww"] == 7.27 and not mark.exists() and time.monotonic() - t0 < 10.0
    assert WP.RUNNER_PATH == "/usr/bin:/bin:/usr/sbin:/sbin" and str(bindir) not in WP.RUNNER_PATH


def test_wphase_runner_gets_no_stdin(tmp_path):
    """The runner reads no stdin: a program in it that reads stdin sees its end at once, even when the caller's
    stdin is a pipe that stays open (as under a driver that holds one)."""
    job, fake = _fake_runner(tmp_path, "cat > /dev/null")
    r, w = os.pipe()
    saved = os.dup(0)
    try:
        os.dup2(r, 0)
        out = WP.run_job(job, str(fake), timeout_s=10.0)
    finally:
        os.dup2(saved, 0)
        for fd in (r, w, saved):
            os.close(fd)
    assert out["ok"] and out["mww"] == 7.27


def test_wphase_runner_timeout_is_an_answer_without_paths(tmp_path):
    """A run past the timeout is a failed run with a plain error, not an exception naming local paths."""
    job, fake = _fake_runner(tmp_path / "season-x", "sleep 20")
    out = WP.run_job(job, str(fake), timeout_s=1.0)
    assert out == {"ok": False, "error": "wphase: the inversion did not finish in time", "not_used": []}
    assert "runner" not in WP.TIMEOUT_ERROR and "/" not in WP.TIMEOUT_ERROR


def test_wphase_summarise_and_tensor_mw():
    m = [1.0e20, -0.5e20, -0.5e20, 0.3e20, 0.0, 0.1e20]
    res = {"Error": None, "Warnings": [], "OL1": {"magnitude": 7.4, "nstations": 30},
           "OL3": {"Mrr": m[0], "Mtt": m[1], "Mpp": m[2], "Mrt": m[3], "Mrp": m[4], "Mtp": m[5], "m0": 1e20,
                   "magnitude": 7.27, "misfit": 30.0, "depth": 30.5, "time_delay": 20.0, "used_traces": ["a", "b"],
                   "centroid": [1.0, 2.0, 30.5]},
           "MomentTensor": {"drmag": 7.27, "drmagt": "Mww", "drlat": 1.0, "drlon": 2.0, "drdepth": 30.5,
                            "str1": 1, "dip1": 2, "rake1": 3, "str2": 4, "dip2": 5, "rake2": 6, "dc": 0.9}}
    s = WP.summarise(res)
    assert s["ok"] and s["mww"] == 7.27 and s["ol3"]["n_channels"] == 2 and s["centroid"]["depth"] == 30.5
    m0 = math.sqrt(0.5 * (1 + 0.25 + 0.25 + 2 * (0.09 + 0.01))) * 1e20
    assert WP.mw_from_tensor(m) == pytest.approx((math.log10(m0) - 9.1) / 1.5)


# ---------------------------------------------------------------- clipped records (full scale)


def test_clip_rule_counts_samples_near_full_scale():
    fs = 1000.0
    x = np.array([0.0, 979.9, 980.0, -980.0, 1000.0, -1000.0, np.nan, 500.0])
    assert CL.CLIP_FRACTION == 0.98
    assert CL.n_clipped(x, fs) == 4                     # 0.98 FS and beyond, either sign; outages not counted
    assert CL.n_clipped(x.astype(np.float32), fs) == 4
    assert CL.n_clipped(np.array([5, -7], dtype=np.int32), None) == 0
    assert CL.n_clipped(np.array([8388608, 0], dtype=np.int32), 2 ** 23) == 1
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            CL.n_clipped(x, bad)
    assert CL.clipped_reason(1) == "clipped (1 sample at full scale)"
    assert CL.not_used("IU.MAJO BHZ", CL.clipped_reason(2)) == "IU.MAJO BHZ: clipped (2 samples at full scale), not used"


def _clipped_pulse(seed=21):
    dt, p, dist = 0.2, 900.0, 12.0
    t, v, _ = far_field_velocity(7.8, dist, p, 15.0, int(1500 / dt), dt)
    v = v + 1e-9 * np.random.default_rng(seed).standard_normal(v.size) + 2e-7
    fs = 0.4 * float(np.max(np.abs(v)))            # the pulse peaks at 2.5 x full scale
    return t, v, np.clip(v, -fs, fs), fs, dt, p, dist


def test_mwp_does_not_use_a_clipped_station():
    t, v, vc, fs, dt, p, dist = _clipped_pulse()
    s = MWP.station_mwp(vc, 0.0, dt, p, None, dist, full_scale=fs)
    n = int(np.count_nonzero(np.abs(vc[(t >= p - 360.0) & (t <= p + 120.0 + 1e-9)]) >= 0.98 * fs))
    assert n > 0 and not s.ok and s.mwp is None and s.reason == f"clipped ({n} samples at full scale)"
    # the same record without the check, or with a full scale above its peak, gives v3mwp-1's value
    good = MWP.station_mwp(v, 0.0, dt, p, None, dist)
    assert good.ok and MWP.station_mwp(v, 0.0, dt, p, None, dist, full_scale=10 * fs) == good
    net = MWP.network_mwp([good, s], channels=["IU.ANMO BHZ", "IU.MAJO BHZ"])
    assert net["n"] == 1 and net["mwp_mean"] == pytest.approx(good.mwp)
    assert net["not_used"] == [f"IU.MAJO BHZ: clipped ({n} samples at full scale), not used"]
    assert "not_used" not in MWP.network_mwp([good, s])
    with pytest.raises(ValueError):
        MWP.network_mwp([good, s], channels=["IU.ANMO BHZ"])
    none = MWP.network_mwp([s], channels=["IU.MAJO BHZ"])
    assert none["n"] == 0 and none["mwp"] is None and len(none["not_used"]) == 1


def test_mwp_clip_window_is_what_it_reads():
    """A clip before P - 360 s, after the windows or after the release time is not read and does not matter; one in
    the baseline (an earlier event) does."""
    t, v, _vc, fs, dt, p, dist = _clipped_pulse(seed=22)
    v = np.clip(v, -1.5 * np.max(np.abs(v)), None)          # unclipped at fs x 10 below
    big = 10 * fs
    good = MWP.station_mwp(v, 0.0, dt, p, None, dist, full_scale=big)
    assert good.ok
    for a, b in ((p - 400.0, p - 361.0), (p + 121.0, p + 200.0)):
        w = v.copy()
        w[(t >= a) & (t <= b)] = big
        assert MWP.station_mwp(w, 0.0, dt, p, None, dist, full_scale=big) == good
    w = v.copy()
    w[(t >= p - 200.0) & (t <= p - 199.0)] = -big
    s = MWP.station_mwp(w, 0.0, dt, p, None, dist, full_scale=big)
    assert not s.ok and s.reason == "clipped (6 samples at full scale)"
    rel = p + 70.0
    w = v.copy()
    w[t > rel] = big
    a = MWP.station_mwp(w, 0.0, dt, p, None, dist, t_release=rel, full_scale=big)
    assert a.ok and a == MWP.station_mwp(v, 0.0, dt, p, None, dist, t_release=rel)
    # the window ends at S when S comes first: a clip after S is not read
    w = v.copy()
    w[(t > p + 61.0) & (t < p + 110.0)] = big
    s_lim = MWP.station_mwp(w, 0.0, dt, p, p + 60.0, dist, full_scale=big)
    assert s_lim.ok and s_lim == MWP.station_mwp(v, 0.0, dt, p, p + 60.0, dist)


def test_pick_on_a_clipped_record_is_the_onset():
    """The onset comes before the clip: a record clipped from its second P sample on (an abrupt onset peaking at 10
    and 100 x full scale) is picked at the same sample as the unclipped record. Full scale is 1,000 x the noise sd
    here; a broadband's is far higher (2^23 counts against noise of tens of counts)."""
    fs = 1000.0
    for k in (10.0, 100.0):
        for seed in range(10):
            _t, x = onset_trace(amp=k * fs, seed=30 + seed)
            a = PK.pick_p(x, 0.0, 0.2, (700.0, 900.0))
            c = np.clip(x, -fs, fs)
            assert CL.n_clipped(c, fs) > 10
            b = PK.pick_p(c, 0.0, 0.2, (700.0, 900.0))
            assert a is not None and b is not None
            assert b.time == a.time and abs(b.time - 800.0) <= 0.6


def _wrec(sta, data, fs, t0=1.0e9, dt=1.0):
    return WP.Record("XX", sta, "00", "LHZ", 10.0, 20.0, 5.0, t0, dt, np.asarray(data, float), sts1_like(),
                     full_scale=fs)


def test_wphase_leaves_out_clipped_channels(tmp_path, monkeypatch):
    """A channel clipped before the end of its W-phase window is left out and listed; a clip after the window, after
    the release time, or a channel without a full scale is kept. ga-wphase never runs on an empty job."""
    hyp = {"latitude": 1.0, "longitude": 2.0, "depth": 30.0, "time": 1.0e9 - 600.0}
    t_end = 1.0e9 + 300.0
    monkeypatch.setattr(WP, "w_window_end", lambda rec, h, f: None if rec.sta == "NOP" else t_end)
    fs = 1000.0
    base = np.zeros(800)
    early = base.copy()
    early[250:253] = fs                                     # three samples at full scale inside the window
    late = base.copy()
    late[301:320] = fs                                      # after the window end (sample 300)
    after = base.copy()
    after[500:] = -fs                                       # after the release time
    edge = base.copy()
    edge[300] = 0.985 * fs                                  # the window's last sample, within 2 % of full scale
    recs = [_wrec("EARLY", early, fs), _wrec("LATE", late, fs), _wrec("AFTER", after, fs),
            _wrec("NOFS", early, None), _wrec("EDGE", edge, fs), _wrec("NOP", late, fs)]
    keep, out = WP.screen_clipped(recs, hyp, t_release=1.0e9 + 450.0)
    assert sorted(r.sta for r in keep) == ["AFTER", "LATE", "NOFS"]
    assert out == ["XX.EARLY.00.LHZ: clipped (3 samples at full scale), not used",
                   "XX.EDGE.00.LHZ: clipped (1 sample at full scale), not used",
                   "XX.NOP.00.LHZ: clipped (19 samples at full scale), not used"]
    # every channel clipped: the job says so and the runner is never started
    job = WP.make_job([recs[0], recs[4]], hyp, 1.0e9 + 450.0, tmp_path / "job", "/x/db.h5")
    j = json.loads(job.read_text())
    assert j["tool"] == "v3wp-2" and j["inputs"]["n_records"] == 0 and len(j["not_used"]) == 2
    assert not (tmp_path / "job" / "waveforms.mseed").exists()
    res = WP.run_job(job, str(tmp_path / "no-such-python"))
    assert res == {"ok": False, "error": "no channels left to invert", "warnings": [], "not_used": j["not_used"]}


def test_wphase_window_end_is_ga_wphase_rule():
    pytest.importorskip("obspy")
    from tsunamisim_v3.seismic.tools import arrivals as AR

    hyp = {"latitude": 38.3, "longitude": 142.4, "depth": 25.0, "time": 1.0e9}
    rec = _wrec("AAA", np.zeros(10), 1000.0)
    rec.lat, rec.lon = 13.5, 144.9
    d, _, _ = AR.distance_azimuth(38.3, 142.4, 13.5, 144.9)
    tp = AR.travel_times(d, 25.0, ("P",))["P"]
    assert WP.w_window_end(rec, hyp, 15.0) == pytest.approx(1.0e9 + tp + 15.0 * d, abs=0.5)


def test_wphase_job_without_clips_is_unchanged(tmp_path):
    obspy = pytest.importorskip("obspy")
    data = 100.0 * np.sin(np.arange(900.0) / 50.0)
    a = WP.Record("XX", "AAA", "00", "LHZ", 10.0, 20.0, 5.0, 1.0e9, 1.0, data, sts1_like())
    b = WP.Record("XX", "AAA", "00", "LHZ", 10.0, 20.0, 5.0, 1.0e9, 1.0, data, sts1_like(), full_scale=2.0 ** 23)
    hyp = {"latitude": 1.0, "longitude": 2.0, "depth": 30.0, "time": 1.0e9 - 600.0}
    ja = json.loads(WP.make_job([a], hyp, 1.0e9 + 800.0, tmp_path / "a", "/x/db.h5").read_text())
    jb = json.loads(WP.make_job([b], hyp, 1.0e9 + 800.0, tmp_path / "b", "/x/db.h5").read_text())
    assert ja == jb and ja["not_used"] == []
    sa, sb = obspy.read(str(tmp_path / "a" / "waveforms.mseed")), obspy.read(str(tmp_path / "b" / "waveforms.mseed"))
    assert len(sa) == len(sb) == 1 and np.array_equal(sa[0].data, sb[0].data)


# ---------------------------------------------------------------- real noise: channel choice, decimation, response test

def _ep(net, sta, loc, cha, start=0.0, end=None, fs=1.0):
    return {"net": net, "sta": sta, "loc": loc, "cha": cha, "start": start, "end": end, "sample_rate": fs}


def test_choose_channels_preference_and_exclusions():
    eps = [
        _ep("IU", "ANMO", "10", "LHZ"), _ep("IU", "ANMO", "00", "LHZ"), _ep("IU", "ANMO", "00", "BHZ", fs=20.0),
        _ep("IU", "ANMO", "00", "HHZ", fs=100.0),
        _ep("AU", "XMI", "", "HHZ", fs=100.0), _ep("AU", "XMI", "", "BHZ", fs=40.0),
        _ep("NZ", "BKZ", "10", "HHZ", fs=100.0), _ep("NZ", "BKZ", "10", "LHZ"),
        _ep("II", "OLD", "00", "LHZ", end=50.0),                       # closed before t
        _ep("CN", "FRB", "", "BHZ", fs=40.0),                          # held back
        _ep("GE", "TNTI", "", "LHZ"), _ep("GE", "WLF", "", "LHZ"),     # TNTI restricted
    ]
    ch = RN.choose_channels(eps, 100.0)
    assert ch == {
        "AU.XMI": {"loc": "", "w": "BHZ", "p": "BHZ"},
        "GE.WLF": {"loc": "", "w": "LHZ", "p": None},
        "IU.ANMO": {"loc": "00", "w": "LHZ", "p": "BHZ"},
        "NZ.BKZ": {"loc": "10", "w": "LHZ", "p": "HHZ"},
    }


def test_candidates_order_and_first_is_choice():
    eps = [_ep("II", "ASCN", "00", "LHZ"), _ep("II", "ASCN", "00", "BHZ", fs=20.0), _ep("II", "ASCN", "10", "LHZ"),
           _ep("II", "ASCN", "10", "BHZ", fs=40.0), _ep("GE", "PUL", "", "LHZ"), _ep("GE", "PUL", "", "HHZ", fs=100.0),
           _ep("GE", "PUL", "", "BHZ", fs=20.0)]
    cand = RN.candidates(eps, 100.0)
    assert cand["II.ASCN"] == {"w": [["00", "LHZ"], ["00", "BHZ"], ["10", "LHZ"], ["10", "BHZ"]],
                               "p": [["00", "BHZ"], ["10", "BHZ"]]}
    assert cand["GE.PUL"] == {"w": [["", "LHZ"], ["", "BHZ"], ["", "HHZ"]], "p": [["", "BHZ"], ["", "HHZ"]]}
    ch = RN.choose_channels(eps, 100.0)
    for sid, c in ch.items():
        assert cand[sid]["w"][0] == [c["loc"], c["w"]] and cand[sid]["p"][0] == [c["loc"], c["p"]]


def test_decimation_stages():
    assert RN.decimation_stages(40.0, 1.0) == [10, 4]
    assert RN.decimation_stages(100.0, 5.0) == [10, 2]
    assert RN.decimation_stages(1.0, 1.0) == []
    with pytest.raises(ValueError):
        RN.decimation_stages(40.0, 3.0)


def test_decimate_passes_band_rejects_alias_and_keeps_gaps():
    fs_in, fs_out, n = 40.0, 1.0, 40 * 4000
    t = np.arange(n) / fs_in
    low = np.sin(2 * np.pi * t / 200.0)                   # W band: passes
    high = np.sin(2 * np.pi * 0.95 * t)                   # aliases to 0.05 Hz unless rejected
    x = 1000.0 + low + high
    x[40 * 2000:40 * 2100] = np.nan                       # a 100 s outage
    y, t0 = RN.decimate(x, fs_in, fs_out, 7.0)
    assert t0 == 7.0 and y.size == 4000
    tt = np.arange(4000.0)
    ok = np.isfinite(y)
    assert not ok[1981:2120].any()                        # the outage and 20 s each side stay gaps
    assert ok[21:1979].all() and ok[2121:3979].all()
    err = y[ok] - (1000.0 + np.sin(2 * np.pi * tt[ok] / 200.0))
    assert np.abs(err).max() < 1e-5


def test_availability_and_band_rms():
    x = np.ones(1000)
    x[100:150] = np.nan
    x[990:] = np.nan
    av = RN.availability(x, 2.0)
    assert av["share"] == pytest.approx(0.94)
    assert av["n_gaps"] == 2 and av["gaps_s"] == [[50.0, 75.0], [495.0, 500.0]]
    t = np.arange(20000.0)
    s = 3.0 * np.sin(2 * np.pi * t / 300.0) + 5.0
    assert RN.band_rms(s, 1.0, RN.W_BAND_HZ) == pytest.approx(3.0 / math.sqrt(2.0), rel=0.02)
    assert RN.band_rms(s[:200], 1.0, RN.W_BAND_HZ) is None


def test_pilot_days_from_pool():
    pool = json.loads((Path(__file__).resolve().parents[1] / "data" / "v2" / "realdays" / "pool.json").read_text())
    days = RN.pilot_days(pool["blocks"], 20)
    starts = sorted(pool["blocks"], key=lambda b: b["start_utc"])
    assert len(days) == 20 and days == sorted(days)
    assert days[0] == starts[0]["days"][0] and days[-1] == starts[-1]["days"][0]


def test_wphase_response_misfit():
    w0, h = 2 * np.pi / 360.0, 0.707                     # an STS-1-like velocity seismometer (zeros 0, 0)
    poles = [complex(-h * w0, w0 * math.sqrt(1 - h * h)), complex(-h * w0, -w0 * math.sqrt(1 - h * h))]
    zeros = [0j, 0j]
    jw = 2j * np.pi * 0.02
    a0 = 1.0 / abs((jw - zeros[0]) * (jw - zeros[1]) / ((jw - poles[0]) * (jw - poles[1])))
    assert RN.wphase_response_misfit(poles, zeros, a0, "A") < 0.01     # percent
    extra = [*poles, complex(-2 * np.pi / 600.0, 0.0)]    # a third pole inside the W band: not a 2nd-order sensor
    jw3 = abs(jw - extra[2])
    m = RN.wphase_response_misfit(extra, zeros, a0 * jw3, "A")
    assert m is None or m > 5.0                            # ga-wphase drops the channel either way
    # the same sensor written in Hz (Laplace 'B'): ga-wphase evaluates it at f / 2 pi, as the replica does
    pb = [p / (2 * np.pi) for p in poles]
    jwb = 2j * np.pi * (0.02 / (2 * np.pi))
    a0b = 1.0 / abs(jwb * jwb / ((jwb - pb[0]) * (jwb - pb[1])))
    assert RN.wphase_response_misfit(pb, zeros, a0b, "B") == pytest.approx(
        RN.wphase_response_misfit(pb, zeros, a0b, "A", ta=200.0 * 2 * np.pi, tb=1000.0 * 2 * np.pi), rel=1e-9)


def test_stream_latency_packets():
    lat = RN.StreamLatency(span_s=200.0, delay_s=20.0, phase_s=50.0)
    ts = np.linspace(1000.0, 3000.0, 2001)
    r = np.array([lat.released_until(t) for t in ts])
    assert np.all(np.diff(r) >= 0)                                    # never un-releases
    assert np.all(r <= ts - 20.0 + 1e-9) and np.all(r > ts - 20.0 - 200.0)
    assert np.all(np.isclose((r - 50.0) % 200.0, 0.0) | np.isclose((r - 50.0) % 200.0, 200.0))
    assert lat.released_until(1069.999) == 850.0 and lat.released_until(1070.0) == 1050.0
    d = RN.draw_stream_latency([[200.0, 20.0], [10.0, 2.0]], 0.75, 0.5)
    assert d == RN.StreamLatency(10.0, 2.0, 5.0)


def test_latency_data_covers_every_open_network():
    lat = json.loads((Path(__file__).resolve().parents[1] / "data" / "v3" / "seismic" / "latency.json").read_text())
    nets = set(RN.NETWORKS) - set(RN.HELD_NETWORKS)
    assert set(lat["networks"]) == nets
    for net, rec in lat["networks"].items():
        assert rec["streams_heard"] <= rec["streams_chosen"]
        for band in ("w", "p"):
            b = rec[band]
            assert len(b["pairs"]) == len(b["stream_ids"]) == b["streams"] >= 1
            assert all(sid.split(".")[0] == net for sid in b["stream_ids"])
            assert all(span > 0 and delay > 0 for span, delay in b["pairs"])
            d = RN.draw_stream_latency(b["pairs"], 0.999999, 0.5)
            assert [d.span_s, d.delay_s] == b["pairs"][-1] and d.phase_s == 0.5 * d.span_s


def test_nominal_rate():
    assert RN.nominal_rate(49.999893) == 50.0 and RN.nominal_rate(50.000462) == 50.0
    assert RN.nominal_rate(0.999998) == 1.0 and RN.nominal_rate(100.000046) == 100.0
    assert RN.nominal_rate(0.1) == 0.1 and RN.nominal_rate(40.0) == 40.0
    assert RN.nominal_rate(49.99) is None and RN.nominal_rate(0.0) is None


def test_read_mseed_leaves_out_a_corrupt_record(tmp_path):
    obspy = pytest.importorskip("obspy")
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "fetch_seisnoise", Path(__file__).resolve().parents[1] / "scripts" / "v3_fetch_seisnoise.py")
    fs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fs)
    rng = np.random.default_rng(1)
    tr = obspy.Trace(rng.integers(-5000, 5000, 4000).astype(np.int32),
                     {"network": "NZ", "station": "TEST", "location": "10", "channel": "LHZ", "sampling_rate": 1.0,
                      "starttime": obspy.UTCDateTime(2020, 1, 1)})
    path = tmp_path / "x.mseed"
    tr.write(str(path), format="MSEED", reclen=512, encoding="STEIM2")
    good, bad = fs.read_mseed(str(path))
    assert bad == 0 and good[0].stats.npts == 4000
    raw = bytearray(path.read_bytes())
    raw[3 * 512 + 64:3 * 512 + 512] = bytes(448)          # zero the data frames of the fourth record
    path.write_bytes(bytes(raw))
    with pytest.raises(Exception):  # noqa: B017  (obspy's InternalMSEEDError)
        obspy.read(str(path), format="MSEED")
    st, bad = fs.read_mseed(str(path))
    assert bad == 1 and 0 < 4000 - sum(t.stats.npts for t in st) < 1000
    kept = np.concatenate([t.data for t in st])
    assert np.isin(kept, tr.data).all()


def test_status_reports_days_whose_requests_failed(tmp_path, capsys):
    import importlib.util
    import types

    spec = importlib.util.spec_from_file_location(
        "fetch_seisnoise", Path(__file__).resolve().parents[1] / "scripts" / "v3_fetch_seisnoise.py")
    fs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fs)

    def man(name, statuses):
        (tmp_path / name).write_text(json.dumps({"requests": [{"status": s} for s in statuses]}))

    man("manifest_2020-01-01.json", [200, 204, 404])
    man("manifest_2020-01-01_fallback.json", [200])
    man("manifest_2020-01-02.json", [200, 504])            # a 5xx after its retries: fetched again
    man("manifest_2020-01-02_fallback.json", [200])
    man("manifest_2020-01-03.json", [200])                 # no fallback manifest yet
    args = types.SimpleNamespace(raw=str(tmp_path), days="2020-01-01")
    with pytest.raises(SystemExit) as ok:
        fs.cmd_status(args)
    assert ok.value.code == 0
    args.days = "2020-01-01,2020-01-02,2020-01-03"
    with pytest.raises(SystemExit) as bad:
        fs.cmd_status(args)
    assert bad.value.code == 1
    out = capsys.readouterr().out.split("\n")
    assert "2020-01-02 incomplete" in out and "2020-01-03 incomplete" in out and out.count("2020-01-01 complete") == 2


def _script(name):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_tool_error_classes_and_cell_fit():
    te = _script("v3_seis_tool_error")
    assert [te.mech_class(r) for r in (90, 45, 135, -90, -45, -135, 0, 180, -180, 30, 150, 270)] == [
        "thrust", "thrust", "thrust", "normal", "normal", "normal", "strikeslip", "strikeslip", "strikeslip",
        "strikeslip", "strikeslip", "normal"]
    assert te.depth_class(25.0) == "le25" and te.depth_class(25.5) == "gt25"
    rows = []
    for k in range(40):
        for mech, bias in (("thrust", -0.03), ("normal", 0.05), ("strikeslip", 0.0)):
            for depth in (10.0, 50.0):
                e = (k - 19.5) / 100.0
                rows.append({"id": f"{mech}-{depth}-{k}", "ok": True, "mech": mech, "depth_km": depth, "mw": 8.0,
                             "release_s": 1200.0 if k % 2 else 7200.0, "d_mww": bias + e})
    rows.append({"id": "failed", "ok": False})
    res = te.fit(rows)
    assert res["n_jobs"] == 241 and res["n_ok"] == 240 and res["failed"] == ["failed"]
    for dc in ("le25", "gt25"):
        for mech, bias in (("thrust", -0.03), ("normal", 0.05), ("strikeslip", 0.0)):
            c = res["cells"][f"{dc}/{mech}"]
            assert c["n"] == 40 and abs(c["mean"] - bias) < 1e-12
            assert set(c["by_release_s"]) == {"1200", "7200"} and c["by_mw"]["8.0"]["n"] == 40
    sd = float(np.std([(k - 19.5) / 100.0 for k in range(40)], ddof=1))
    assert abs(res["pooled_within_cell_sd"] - sd * math.sqrt(39 * 6 / (240 - 6))) < 1e-12
    assert res["all"]["sd"] > res["pooled_within_cell_sd"]


def test_station_rule_geometry_and_greedy_coverage():
    st = _script("v3_seis_stations")
    d, az = st.dist_az(0.0, 0.0, 0.0, 90.0)
    assert abs(d - 90.0) < 1e-9 and abs(az - 90.0) < 1e-9
    d, az = st.dist_az(0.0, 0.0, 10.0, 0.0)
    assert abs(d - 10.0) < 1e-9 and abs(az) < 1e-9
    assert st.cell_of(4.9, 10.0) is None and st.cell_of(95.0, 10.0) is None
    assert st.cell_of(5.0, 10.0) == 0 and st.cell_of(30.0, 359.0) == 12 + 11 and st.cell_of(90.0, 0.0) == 24
    # two stations in one cell, one alone in another: with cover_k 2 all three are taken, the LHZ ones first
    pos = {"XX.A": (0.0, 20.0), "XX.B": (0.0, 21.0), "XX.C": (20.0, 0.0), "XX.D": (0.0, 22.0)}
    avail = {"XX.A": 0.9, "XX.B": 0.95, "XX.C": 1.0, "XX.D": 0.99}
    lhz = {"XX.A": True, "XX.B": True, "XX.C": False, "XX.D": True}
    sel = st.select(sorted(pos), avail, lhz, pos, [("z", 0.0, 0.0)])
    assert sel["chosen"][:2] == ["XX.D", "XX.B"] and sel["stage"]["XX.C"] == "coverage-other"
    assert "XX.A" in sel["chosen"] and sel["stage"]["XX.A"] == "spread"


def test_fetch_splits_a_request_answered_413(tmp_path, monkeypatch):
    fs = _script("v3_fetch_seisnoise")
    asked = []

    def fake_http(url, body=None, timeout=600.0):
        lines = body.decode().strip().split("\n")
        asked.append(len(lines))
        return (413, b"", 0.1) if len(lines) > 2 else (200, ("|".join(lines)).encode(), 0.2)

    monkeypatch.setattr(fs, "http", fake_http)
    lines = [f"NZ S{i} 10 LHZ 2020-01-01T00:00:00 2020-01-02T00:00:00" for i in range(5)]
    r = fs.fetch_one("NZ", 3, lines, "2020-01-01", tmp_path)
    assert r["status"] == 413 and r["path"] is None and [p["chunk"] for p in r["split"]] == ["03a", "03b"]
    parts = fs.flat([r])
    assert [p["chunk"] for p in parts] == ["03a", "03ba", "03bb"] and all(p["status"] == 200 for p in parts)
    assert asked == [5, 2, 3, 1, 2]
    got = b"|".join((tmp_path / p["path"]).read_bytes() for p in parts).decode().split("|")
    assert got == lines and r["bytes"] == sum(p["bytes"] for p in parts)
    (tmp_path / "manifest_2020-01-01.json").write_text(json.dumps({"requests": [r]}))
    (tmp_path / "manifest_2020-01-01_fallback.json").write_text(json.dumps({"requests": []}))
    assert fs.day_complete(tmp_path, "2020-01-01", fallback=True)
    asked.clear()
    again = fs.fetch_one("NZ", 3, lines, "2020-01-01", tmp_path)       # asked again: the parts on disk are kept
    assert asked == [5, 3] and all(p.get("cached") for p in fs.flat([again]))


def test_http_honours_retry_after_and_logs_each_retry(monkeypatch, capsys):
    import email.message
    import urllib.error

    fs = _script("v3_fetch_seisnoise")
    calls, slept = [], []

    class Resp:
        status = 200

        def read(self):
            return b"data"

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        calls.append(req.full_url)
        if len(calls) <= 2:
            h = email.message.Message()
            h["Retry-After"] = "120"
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", h, None)
        if len(calls) == 3:
            raise ConnectionResetError("reset")
        return Resp()

    monkeypatch.setattr(fs.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(fs.time, "sleep", slept.append)
    st, body, _ = fs.http("https://service.example.org/fdsnws/dataselect/1/query", b"x")
    assert (st, body) == (200, b"data") and slept == [120.0, 120.0, 45.0]
    err = capsys.readouterr().err.strip().split("\n")
    assert err == ["retry 2/6 service.example.org: HTTP 429, Retry-After 120; waiting 120 s",
                   "retry 3/6 service.example.org: HTTP 429, Retry-After 120; waiting 120 s",
                   "retry 4/6 service.example.org: ConnectionResetError; waiting 45 s"]
    calls.clear()
    monkeypatch.setattr(fs.urllib.request, "urlopen", lambda req, timeout=None: (_ for _ in ()).throw(
        urllib.error.HTTPError(req.full_url, 404, "Not Found", email.message.Message(), None)))
    assert fs.http("https://service.example.org/x")[0] == 404


def test_pcheck_source_and_record():
    from tsunamisim_v3.seismic import store as S

    pc = _script("v3_seis_pcheck")
    for h in (0.0, 4.4, 24.5, 77.0):
        r = pc.triangle_rate(h, 0.2)
        assert abs(r.sum() - 1.0) < 1e-12 and np.all(r >= 0)
    assert abs(pc.half_duration(pc.m0_of(8.0)) - 24.5) < 0.2
    rng = np.random.default_rng(3)
    g = rng.normal(size=(10, 50))
    m6 = S.fault_m6(30.0, 20.0, 90.0, 1.0)
    for az, baz in ((0.0, 180.0), (123.0, 17.0)):
        assert np.allclose(pc.vertical_step(g, m6, az), (S.g10_to_zne(m6, az, baz) @ g)[0])
    # a step at lattice sample 600 + 10: the record starts PRE_S before P with zeros, and its velocity integrates to
    # M0 once the moment rate is over
    dt, tp = 0.2, 120.0
    gstep = np.zeros(4000)
    gstep[10:] = 1.0
    ts, v = pc.record(gstep, 600, dt, 0.0, tp, 2.0e20, 5.0)
    assert abs(ts - (tp - pc.PRE_S)) < 1e-9
    k = round((0.0 + 610 * dt - ts) / dt)
    assert np.all(v[:k] == 0.0) and abs(v.sum() * dt - 2.0e20) < 1e8


def test_http_stops_asking_a_host_after_a_long_retry_after(tmp_path, monkeypatch, capsys):
    import email.message
    import urllib.error

    fs = _script("v3_fetch_seisnoise")
    calls, slept = [], []

    class Resp:
        status = 200

        def read(self):
            return b"ok"

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        calls.append(req.full_url)
        if "a.example" in req.full_url:
            h = email.message.Message()
            h["Retry-After"] = "66987"          # EarthScope's daily limit: the seconds until 00:00 UTC
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", h, None)
        return Resp()

    monkeypatch.setattr(fs.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(fs.time, "sleep", slept.append)
    monkeypatch.setattr(fs, "BLOCK_FILE", tmp_path / "blocked_hosts.json")
    monkeypatch.setattr(fs, "_BLOCKED", {})
    assert fs.http("https://a.example/fdsnws/x")[0] == 429
    assert fs.http("https://a.example/fdsnws/y")[0] == 429          # not sent
    assert fs.http("https://b.example/fdsnws/z")[:2] == (200, b"ok")
    assert calls == ["https://a.example/fdsnws/x", "https://b.example/fdsnws/z"] and slept == []
    assert "no request to it before" in capsys.readouterr().err
    # a later run on the same RAW reads the block and sends nothing to the host either
    monkeypatch.setattr(fs, "_BLOCKED", {})
    assert fs.http("https://a.example/fdsnws/w")[0] == 429 and len(calls) == 2


def test_tools_world_counts_through_a_response():
    """The world-records check's response: a displacement sine in a broadband sensor's flat band comes out as the
    stated sensitivity times its velocity, and the station's own normalisation frequency gives |H| = sensitivity."""
    tw = _script("v3_seis_tools_world")
    ep = {"poles": [[-0.0123, 0.0123], [-0.0123, -0.0123], [-39.18, 49.12], [-39.18, -49.12]], "zeros": [[0, 0], [0, 0]],
          "a0": 1.0, "sensitivity": 2.0e9, "sensitivity_freq": 0.05, "transfer": "LAPLACE (RADIANS/SECOND)"}
    assert abs(abs(tw.response_function(ep, np.array([0.05]))[0]) - 2.0e9) < 1.0
    dt, f, amp = 0.2, 0.5, 1e-6
    t = dt * np.arange(20000)
    x = amp * np.sin(2 * np.pi * f * t) * np.clip(t / 200.0, 0, 1)          # a ramped-in sine, zero at the start
    c = tw.to_counts(x, dt, ep)
    mid = slice(8000, 16000)
    assert abs(np.sqrt(2) * c[mid].std() / (2.0e9 * 2 * np.pi * f * amp) - 1.0) < 0.02


def test_tools_world_tensor_helpers():
    """The world-records report's tensor helpers: NED to ga-wphase's (r, t, p) order keeps the scalar moment, and the
    best double couple's dips come back for thrust, normal, strike-slip and oblique sources."""
    from tsunamisim_v3.seismic import store as S

    tw = _script("v3_seis_tools_world")
    for strike, dip, rake, want in ((30, 12, 90, (12.0, 78.0)), (45, 45, -90, (45.0, 45.0)), (10, 90, 0, (90.0, 90.0)),
                                    (200, 20, 90, (20.0, 70.0))):
        mt = tw._use(S.fault_m6(strike, dip, rake, 1e20))
        assert abs(tw.WP.mw_from_tensor(mt) - (20.0 - 9.1) / 1.5) < 1e-9
        assert np.allclose(tw._dips(mt), want, atol=1e-6)


# ---------------------------------------------------------------- what the agent can read (leak checks)

_TOOLS_DIR = Path(__file__).resolve().parents[1] / "src" / "tsunamisim_v3" / "seismic" / "tools"
# Words that point at design notes, a simulation, a test or the scoring, none of which a real desk's tools would name.
_LEAK_WORDS = ("docs/", ".md", "seismic_tools", "design note", "decision", "virtual", "simulat", "synthetic",
               "oracle", "benchmark", "episode", "season", "generator", "store", "gate", "scor", "truth",
               "hidden", "stand-in", "made-up", "world", "agent", "exercise", "likelihood", "tsunamisim")
_LEAK_RE = re.compile(r"\b(tests?|rows?|gates?|reference)\b")


def _agent_readable_texts():
    """Every tool module's full source (docstrings, comments, messages) and the tool descriptions."""
    from tsunamisim_v3.seismic import tools as T

    out = {f.name: f.read_text() for f in sorted(_TOOLS_DIR.glob("*.py"))}
    out.update({f"TOOL_DESCRIPTIONS[{k}]": v for k, v in T.TOOL_DESCRIPTIONS.items()})
    return out


def test_tool_texts_name_no_design_notes_simulation_or_test():
    hits = []
    for name, text in _agent_readable_texts().items():
        low = text.lower()
        for w in _LEAK_WORDS:
            for line in low.splitlines():
                if w in line and not (w == "tsunamisim" and line.strip().startswith(("from tsunamisim", "import "))):
                    hits.append((name, w, line.strip()[:100]))
        hits += [(name, m.group(0), "") for m in _LEAK_RE.finditer(low)]
    assert not hits, hits


def test_tool_descriptions_cover_the_tools_and_the_w_band_rule():
    from tsunamisim_v3.seismic import tools as T

    assert set(T.TOOL_DESCRIPTIONS) == {"predicted_arrivals", "pick_p", "mwp", "wphase"}
    assert "Use the long-period channel below 10 mHz only." in T.TOOL_DESCRIPTIONS["wphase"]
    assert "lat, lon and depth_km are required" in T.TOOL_DESCRIPTIONS["predicted_arrivals"]
    assert "below 10 mHz only" in T.__doc__ and "recorded noise" not in T.__doc__


def test_predicted_arrivals_refuses_without_the_callers_hypocentre():
    """No default, no fallback: every way of leaving the hypocentre out, or giving a value that is not a finite number
    in range, is refused before anything is computed (and before ObsPy is needed)."""
    import inspect

    from tsunamisim_v3.seismic.tools import arrivals as AR

    sig = inspect.signature(AR.predicted_arrivals)
    for p in ("src_lat", "src_lon", "depth_km", "stations"):
        assert sig.parameters[p].default is inspect.Parameter.empty
    coords = {"IU.ANMO": (34.95, -106.46), "II.KDAK": (57.78, -152.58)}
    good = {"lat": 10.0, "lon": 140.0, "depth_km": 20.0, "stations": ["IU.ANMO"]}
    for drop in ("lat", "lon", "depth_km"):
        args = {k: v for k, v in good.items() if k != drop}
        with pytest.raises(AR.HypocentreError, match=drop):
            AR.call(args, coords)
        with pytest.raises(AR.HypocentreError, match=drop):
            AR.call({**good, drop: None}, coords)
    for bad in (float("nan"), float("inf"), "10", True, [10.0]):
        with pytest.raises(AR.HypocentreError):
            AR.call({**good, "lat": bad}, coords)
    for k, v in (("lat", 91.0), ("lon", -181.0), ("depth_km", -1.0), ("depth_km", 801.0)):
        with pytest.raises(AR.HypocentreError):
            AR.call({**good, k: v}, coords)
    for args in ({}, None, {"stations": ["IU.ANMO"]}):
        with pytest.raises(AR.HypocentreError):
            AR.call(args, coords)
    with pytest.raises(AR.HypocentreError):
        AR.predicted_arrivals(None, None, None, coords)
    with pytest.raises(ValueError, match="XX.NONE"):
        AR.call({**good, "stations": ["XX.NONE"]}, coords)
    with pytest.raises(ValueError):
        AR.call({**good, "stations": []}, coords)


def test_predicted_arrivals_call_uses_the_given_hypocentre():
    pytest.importorskip("obspy")
    from tsunamisim_v3.seismic.tools import arrivals as AR

    coords = {"B.X": (30.0, 0.0), "A.Y": (0.0, 60.0), "C.Z": (-40.0, 170.0)}
    out = AR.call({"lat": 0.0, "lon": 0.0, "depth_km": 10.0, "stations": ["B.X", "A.Y"]}, coords)
    assert out == AR.predicted_arrivals(0.0, 0.0, 10.0, {"B.X": (30.0, 0.0), "A.Y": (0.0, 60.0)})
    other = AR.call({"lat": 20.0, "lon": 5.0, "depth_km": 10.0, "stations": ["B.X"]}, coords)
    assert other["B.X"]["distance_deg"] != pytest.approx(out["B.X"]["distance_deg"])


def test_wphase_processing_time_varies_deterministically_and_only_with_key_and_call():
    import inspect

    assert list(inspect.signature(WP.processing_time_s).parameters) == ["session_key", "call_index"]
    key = "k" * 32
    times = [WP.processing_time_s(key, i) for i in range(4000)]
    assert times == [WP.processing_time_s(key, i) for i in range(4000)]               # replays are exact
    q = WP.RUN_TIME_QUANTILES_S
    assert min(times) >= round(q[0], 1) and max(times) <= round(q[-1], 1)
    assert len(set(times[:50])) > 25                                                   # not one fixed time
    assert abs(float(np.median(times)) - q[10]) < 0.3                                  # the measured distribution
    assert abs(float(np.percentile(times, 25)) - q[5]) < 0.3
    assert all(t == round(t, 1) for t in times[:100])
    other = [WP.processing_time_s(b"x" * 32, i) for i in range(50)]
    assert other != times[:50]                                                         # another session, other times
    assert WP.processing_time_s(key.encode(), 7) == WP.processing_time_s(key, 7)
    for bad_key in ("short", b""):
        with pytest.raises(ValueError):
            WP.processing_time_s(bad_key, 0)
    for bad_i in (-1, 1.0, True):
        with pytest.raises(ValueError):
            WP.processing_time_s(key, bad_i)
