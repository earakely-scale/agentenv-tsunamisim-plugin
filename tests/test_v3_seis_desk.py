"""The seismic desk in the session (src/tsunamisim_v3/seismic/desk.py, src/tsunamisim_v3/present.py, prompt p7-v3s1).

On the SYNTHETIC V1 fixture event with a made-up seismic folder (three stations: two with both bands, one with no
data; noise counts and a P-band pulse):

- release: every tool reads only the samples ``world.stream_release`` has released at the session's time; the
  released part only grows; a pick made early is the same later;
- the caller's hypocentre: predicted_arrivals, mwp and wphase are refused without it, at the session level, and
  charge nothing;
- the W-phase time: each run charges ``wphase.processing_time_s(key, n)`` for the session's n-th run;
- the station list: every station in the file's order, a band without a record as no data;
- the texts the agent sees (tool descriptions, prompt paragraph, outputs and errors) hold none of the words that say
  how the data were made; dates are moved and the agent's times moved back;
- the shown clock (v3-desk-2, v3-present-2): every seismic time is the files' plus the episode's origin offset,
  traces cropped to whole 10 minutes of the shown clock; the seismograms, the alarm's origin and the solutions
  agree; no shown sample or release comes after the shown now; nothing shown sits on the files' grid; replays are
  exact;
- V1's call_tool and Session.charge are unchanged for every existing tool. No network, no ObsPy needed."""

from __future__ import annotations

import json
import math
import re

import numpy as np
import pytest
from fixtures import v2_season_toy as T
from fixtures.common import session

from tsunamisim_core import data as D
from tsunamisim_core.prompt import DESK_COSTS_S, PROMPT_VERSIONS, system_prompt
from tsunamisim_core.tools import call_tool
from tsunamisim_v2 import present as P2
from tsunamisim_v3 import present as P3
from tsunamisim_v3.seismic import desk as DK
from tsunamisim_v3.seismic import realnoise as RN
from tsunamisim_v3.seismic import world as SW
from tsunamisim_v3.seismic.tools import wphase as WP

HS = T.load_script("hub_seismic")
KEY = b"k" * 32
RESP = {"poles": [[-0.037, 0.037], [-0.037, -0.037]], "zeros": [[0.0, 0.0], [0.0, 0.0]],
        "transfer": "LAPLACE (RADIANS/SECOND)", "sensitivity_freq": 0.05, "polarity": 1.0}
STATIONS = [("IU.AAA", 40.0, 150.0), ("II.BBB", 10.0, 170.0), ("G.CCC", -20.0, -170.0)]
RELEASE = {"IU.AAA": {"w": [10.0, 20.0, 3.0], "p": [4.0, 15.0, 1.0]},
           "II.BBB": {"w": [30.0, 45.0, 7.0], "p": [2.0, 30.0, 0.5]}}
# what the agent must not read (the tools' own list, tests/test_v3_seis_tools.py, and the V2 presenter's cues)
BANNED = ("simulat", "synthetic", "oracle", "benchmark", "episode", "season", "generator", "store", "gate", "scor",
          "truth", "hidden", "stand-in", "made-up", "world", "agent", "exercis", "likelihood", "tsunamisim",
          "design note", "decision", "virtual", "drill", "budget", "harness", "catalogue", "switch")
BANNED_WORDS = ("test", "row", "reference")


@pytest.fixture(autouse=True)
def _every_window_finished(monkeypatch, request):
    """The tests written before v3-desk-6 check other rules: there every W window counts as finished and one
    station is enough. The window rule's own tests (``test_window_rule_*``) use the real split, with arrivals given."""
    if request.node.name.startswith("test_window_rule_"):
        return
    monkeypatch.setattr(DK, "WPHASE_MIN_READY", 1)
    monkeypatch.setattr(DK.WP, "split_ready", lambda recs, hyp, t, *a, **k: (list(recs), [], []))


def make_folder(d, origin: float) -> None:
    rng = np.random.default_rng(3)
    stations, traces = [], {"w": [], "p": []}
    for sid, lat, lon in STATIONS:
        bands = {}
        if sid in RELEASE:
            for band, dt in DK.BANDS.items():
                cha = "LHZ" if band == "w" else "BHZ"
                n = round(4200.0 / dt)
                x = rng.normal(0.0, 50.0, n)
                if band == "p":
                    k = round((600.0 + 300.0) / dt)                    # a pulse 300 s after the origin
                    x[k:k + 50] += 4000.0 * np.hanning(50) * np.sin(2.0 * np.pi * 0.2 * np.arange(50))  # 1 Hz
                x[round(100 / dt):round(130 / dt)] = np.nan           # an outage before the origin
                q = np.where(np.isfinite(x), np.rint(x), HS.GAP).astype(np.int32)
                traces[band].append((f"{sid}.{cha}", origin - 600.0, q))
                bands[band] = {"channel": cha, "units": "m/s", "sensitivity": 1.0e9, "response": RESP,
                               "full_scale_counts": 2**23}
                if band == "w":
                    bands[band]["lowpass_hz"] = 0.01
        stations.append({"id": sid, "lat": lat, "lon": lon, "latency_s": 15.0, "bands": bands})
    HS.write_event(d, {"noise_day": None, "stations": stations,
                       "networks": sorted({s[0].split(".")[0] for s in STATIONS})}, traces)


class FakeWphase:
    def __init__(self):
        self.calls = []

    def __call__(self, recs, hyp, t_release):
        self.calls.append((recs, hyp, t_release))
        return {"ok": True, "mww": 8.1, "n_records": len(recs)}


@pytest.fixture
def world(tmp_path):
    s = session()
    d = tmp_path / "seismic"
    make_folder(d, s.origin)
    fake = FakeWphase()
    desk = DK.SeismicDesk(d, s.origin, RELEASE, KEY, wphase_run=FakeWphase())          # the files' clock
    shown = DK.SeismicDesk(d, s.origin, RELEASE, KEY, shift_s=P2.origin_offset_s(s.event_id), wphase_run=fake)
    # the fixture event is dated 2099: the anchored presentation puts it on a 2027 day
    return s, desk, P3.Presenter(s, shown, anchor="2027-06-15"), fake, d


def test_reader_matches_the_hub_format(world):
    _s, _desk, _p, _f, d = world
    for band in DK.BANDS:
        a, b = DK.read_band(d, band), HS.read_band(d, band)
        assert sorted(a) == sorted(b)
        for k in a:
            assert a[k][0] == b[k][0]
            np.testing.assert_array_equal(a[k][1], b[k][1])
    HS.check_event(d)                      # the response is on the format's allow-list


def test_release_is_the_streams_law_and_only_grows(world):
    s, desk, _p, _f, _d = world
    for (sid, band), tr in desk.traces.items():
        span, delay, phase = RELEASE[sid][band]
        t = tr.t0 - s.origin + tr.dt * np.arange(tr.x.size)
        want = s.origin + SW.stream_release(RN.StreamLatency(span, delay, phase), t)
        np.testing.assert_array_equal(tr.rel, want)
        last = -1
        for now in s.origin + np.array([-300.0, 0.0, 17.0, 60.0, 333.3, 1200.0]):
            n = tr.n_released(now)
            assert n >= last
            assert np.all(tr.rel[:n] <= now + 1e-9) and (n == tr.x.size or tr.rel[n] > now)
            last = n


def test_seismogram_shows_only_released_samples(world):
    s, desk, _p, _f, _d = world
    now = s.origin + 120.0
    out = desk.get_seismogram(now, {"station": "IU.AAA", "band": "p", "minutes": 5})
    tr = desk.traces[("IU.AAA", "p")]
    n = tr.n_released(now)
    assert D.iso_to_epoch(out["last_sample_utc"]) == pytest.approx(tr.times(n)[-1], abs=0.01)
    assert out["step_s"] == pytest.approx(0.6) and len(out["min"]) == len(out["max"]) <= DK.MAX_POINTS
    short = desk.get_seismogram(now, {"station": "IU.AAA", "band": "w", "minutes": 5})
    assert short["samples"][-1] == int(tr.x[0]) or isinstance(short["samples"], list)
    with pytest.raises(ValueError, match="no W-band data from G.CCC"):
        desk.get_seismogram(now, {"station": "G.CCC", "band": "w"})
    with pytest.raises(ValueError, match="not on the station list"):
        desk.get_seismogram(now, {"station": "XX.NOPE"})


def test_pick_made_early_is_the_same_later_and_never_reads_ahead(world):
    s, desk, _p, _f, _d = world
    win = {"station": "IU.AAA", "search_from_utc": D.epoch_to_iso(s.origin + 200.0),
           "search_to_utc": D.epoch_to_iso(s.origin + 400.0)}
    before = desk.pick_p(s.origin + 250.0, win)                   # the pulse (300 s) is not yet released
    assert before["pick"] is None
    at = desk.pick_p(s.origin + 330.0, win)
    later = desk.pick_p(s.origin + 3000.0, win)
    assert at["pick"] is not None and at["pick"] == later["pick"]
    assert abs(D.iso_to_epoch(at["pick"]["onset_utc"]) - (s.origin + 300.0)) < 5.0


def test_station_list_is_fixed_with_no_data_bands(world):
    s, desk, _p, _f, _d = world
    out = desk.list_seismic_stations(s.origin + 60.0, {})
    assert [r["station"] for r in out["stations"]] == [x[0] for x in STATIONS]
    assert out["stations"][2]["bands"] == {"w": {"data": False}, "p": {"data": False}}
    assert out["stations"][0]["bands"]["w"]["use_below_hz"] == 0.01
    assert out["stations"][0]["bands"]["p"]["full_scale_counts"] == 2**23          # the digitizer's range is shown
    g = desk.get_seismogram(s.origin + 60.0, {"station": "IU.AAA", "band": "p"})
    assert g["full_scale_counts"] == 2**23


@pytest.mark.parametrize("name", ["predicted_arrivals", "mwp", "wphase"])
def test_tools_refuse_without_the_callers_hypocentre_and_charge_nothing(world, name):
    s, desk, p, fake, _d = world
    t0 = s.now
    base = {"stations": ["IU.AAA"], "picks": {"IU.AAA": "2027-01-01T00:00:00Z"}, "origin_utc": "2027-01-01T00:00:00Z"}
    for args in ({**base}, {**base, "lat": 10.0, "lon": 150.0}, {**base, "lat": None, "lon": 1.0, "depth_km": 10.0},
                 {**base, "lat": "10", "lon": 150.0, "depth_km": 10.0}):
        out, internal = p.call(s, name, args)
        assert internal == name and "error" in out and "hypocentre" in out["error"] or "lat" in out["error"]
        assert name in out["error"] or "must be" in out["error"]
    assert s.now == t0 and not fake.calls and p.desk.n_wphase == 0 and desk.n_wphase == 0


def test_wphase_charges_the_runs_own_time_under_the_key(world):
    s, _desk, p, fake, _d = world
    desk = p.desk
    s.now = s.origin + 900.0
    args = {"lat": 40.0, "lon": 150.0, "depth_km": 20.0, "origin_utc": p.text(D.epoch_to_iso(s.origin))}
    times = []
    for k in range(3):
        t0 = s.now
        out, _ = p.call(s, "wphase", args)
        assert out.get("mww") == 8.1, out
        times.append(s.now - t0)
        assert times[-1] == pytest.approx(WP.processing_time_s(KEY, k))
    assert desk.n_wphase == 3 and len(set(times)) > 1
    recs, hyp, t_rel = fake.calls[0]
    assert hyp == {"latitude": 40.0, "longitude": 150.0, "depth": 20.0, "time": pytest.approx(s.origin)}
    for r in recs:                                         # the released prefix only
        tr = desk.traces[(f"{r.net}.{r.sta}", "w")]
        assert r.data.size == tr.n_released(t_rel)
        assert r.response.sensitivity == 1.0e9 and r.dip == -90.0
    other = DK.SeismicDesk(_d, s.origin, RELEASE, b"x" * 32, wphase_run=FakeWphase())
    assert [other.call("wphase", s.now, args | {"origin_utc": D.epoch_to_iso(s.origin)})[1] for _ in range(3)] != times


def test_wphase_failures_read_like_a_desk_and_keep_paths_out(world):
    """A W-phase run past its timeout is an answer ("did not finish in time"), charged as a run; an exception in the
    desk reads as a console failure, its text (a local path) only in the session's record."""
    s, _desk, p, _fake, _d = world
    s.now = s.origin + 900.0
    args = {"lat": 40.0, "lon": 150.0, "depth_km": 20.0, "origin_utc": p.text(D.epoch_to_iso(s.origin))}
    p.desk._wphase_run = lambda recs, hyp, t: {"ok": False, "error": WP.TIMEOUT_ERROR, "not_used": []}
    t0 = s.now
    out, _ = p.call(s, "wphase", args)
    assert out["error"] == "wphase: the inversion did not finish in time" and out["ok"] is False
    assert s.now - t0 == pytest.approx(WP.processing_time_s(KEY, 0))
    secret = "/srv/build/venv/bin/python"

    def boom(recs, hyp, t):
        raise RuntimeError(f"Command '[{secret!r}, '-I']' timed out after 1800 seconds")

    p.desk._wphase_run = boom
    t0 = s.now
    out, _ = p.call(s, "wphase", args)
    assert out == {"error": "Console: wphase failed; try again later."} and s.now == t0
    assert s.calls[-1]["output"] == {"error": "wphase: internal error", "internal": True}
    assert secret in s.calls[-1]["internal_error"]


def test_wphase_plot_notice_is_not_shown_and_other_warnings_and_errors_are(world):
    """v3-present-3: ga-wphase's "no traces to plot" notice (exactly that line) is left out of what the agent sees and
    kept in the session's record; any other warning, and a failed run's error, still reach the agent."""
    s, _desk, p, _fake, _d = world
    s.now = s.origin + 900.0
    args = {"lat": 40.0, "lon": 150.0, "depth_km": 20.0, "origin_utc": p.text(D.epoch_to_iso(s.origin))}
    plot = P3.HIDDEN_WPHASE_WARNINGS[0]
    real = "Station IU.AAA was rejected: misfit too large"
    near = plot.replace("no traces", "2 traces")                  # not the known line: shown
    p.desk._wphase_run = lambda recs, hyp, t: {"ok": True, "mww": 8.1, "warnings": [plot, real, near], "not_used": []}
    out, _ = p.call(s, "wphase", args)
    assert out["ok"] is True and out["mww"] == 8.1
    assert out["warnings"] == [real, near]
    assert s.calls[-1]["output"]["warnings"] == [plot, real, near]
    p.desk._wphase_run = lambda recs, hyp, t: {"ok": True, "mww": 8.0, "warnings": [plot], "not_used": []}
    out, _ = p.call(s, "wphase", args)
    assert out["warnings"] == [] and s.calls[-1]["output"]["warnings"] == [plot]
    p.desk._wphase_run = lambda recs, hyp, t: {"ok": False, "error": "Inversion failed: too few channels",
                                               "warnings": [plot, real], "not_used": []}
    out, _ = p.call(s, "wphase", args)
    assert out["ok"] is False and "too few channels" in out["error"] and out["warnings"] == [real]
    assert s.calls[-1]["output"]["warnings"] == [plot, real]
    assert P3.PRESENT_VERSION == "v3-present-3" and p.record()["version"] == "v3-present-3"


def test_fixed_costs_and_the_record(world):
    s, _desk, p, _f, _d = world
    for name, args in (("list_seismic_stations", {}), ("get_seismogram", {"station": "II.BBB", "band": "w"}),
                       ("pick_p", {"station": "II.BBB", "search_from_utc": p.text(D.epoch_to_iso(s.origin)),
                                   "search_to_utc": p.text(D.epoch_to_iso(s.origin + 600))})):
        t0 = s.now
        out, _ = p.call(s, name, args)
        assert "error" not in out, out
        assert s.now - t0 == DK.COSTS_S[name]
        assert s.calls[-1]["name"] == name and s.calls[-1]["cost_s"] == DK.COSTS_S[name]
    rec = p.record()
    assert rec["version"] == P3.PRESENT_VERSION and rec["desk"]["version"] == DK.DESK_VERSION
    assert rec["tools"][-1] == "stand_by" and set(DK.TOOLS) <= set(rec["tools"])


def test_dates_are_moved_and_the_agents_times_moved_back(world):
    s, _desk, p, _f, _d = world
    s.now = s.origin + 400.0
    shown_from = p.text(D.epoch_to_iso(s.origin + 200.0))
    assert shown_from.startswith(("2027", "2028"))
    out, _ = p.call(s, "pick_p", {"station": "IU.AAA", "search_from_utc": shown_from,
                                  "search_to_utc": p.text(D.epoch_to_iso(s.origin + 400.0))})
    want = p.desk.pick_p(s.now + p.origin_offset_s, {"station": "IU.AAA",
                                                     "search_from_utc": D.epoch_to_iso(s.origin + 200.0),
                                                     "search_to_utc": D.epoch_to_iso(s.origin + 400.0)})
    assert out["pick"]["onset_utc"] == p.text(want["pick"]["onset_utc"])
    assert out["pick"]["onset_utc"].startswith(("2027", "2028"))


def _texts(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield str(k)
            yield from _texts(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _texts(v)
    elif isinstance(obj, str):
        yield obj


def _banned(text: str) -> list[str]:
    low = text.lower()
    hits = [w for w in BANNED if w in low]
    hits += [w for w in BANNED_WORDS if re.search(rf"\b{w}\b", low)]
    return hits


def test_what_the_agent_reads_names_nothing_of_how_it_was_made(world):
    s, _desk, p, _f, _d = world
    from fixtures.common import FIXTURE_ROOT  # noqa: F401 (the zones come from the session)
    texts = [json.dumps(t) for t in DK.tool_specs()]
    prompt = system_prompt(s.zones, world="v3s1")
    para = prompt[prompt.index("- The seismic desk"):prompt.index("- forecast: a fast engine")]
    texts.append(para)
    s.now = s.origin + 900.0
    calls = [("list_seismic_stations", {}), ("get_seismogram", {"station": "IU.AAA"}),
             ("get_seismogram", {"station": "G.CCC"}), ("get_seismogram", {"station": "IU.AAA", "band": "x"}),
             ("pick_p", {"station": "IU.AAA", "search_from_utc": "nope", "search_to_utc": "nope"}),
             ("pick_p", {"station": "IU.AAA", "search_from_utc": p.text(D.epoch_to_iso(s.origin + 800)),
                         "search_to_utc": p.text(D.epoch_to_iso(s.origin + 850))}),
             ("predicted_arrivals", {"stations": ["IU.AAA"]}), ("mwp", {"picks": {}}),
             ("wphase", {"lat": 1.0, "lon": 1.0, "depth_km": 1.0, "origin_utc": "x"}),
             ("wphase", {"lat": 1.0, "lon": 1.0, "depth_km": 1.0, "origin_utc": p.text(D.epoch_to_iso(s.origin)),
                         "stations": ["G.CCC"]}),
             ("get_seismogram", "{not json")]
    for name, args in calls:
        out, _ = p.call(s, name, args)
        texts.extend(_texts(out))
    bad = {t[:80]: _banned(t) for t in texts if _banned(t)}
    assert not bad, bad


def test_prompt_v3s1_is_p6_plus_the_desk_paragraph():
    s = session()
    v2, v3 = system_prompt(s.zones, world="v2t1"), system_prompt(s.zones, world="v3s1")
    para = v3[v3.index("- The seismic desk"):v3.index("- forecast: a fast engine")]
    assert v3.replace(para, "") == v2
    assert PROMPT_VERSIONS["v3s1"] == "p7-v3s1" and PROMPT_VERSIONS["v2t1"] == "p6-v2t1"
    assert DESK_COSTS_S == DK.COSTS_S


def test_call_tool_and_charge_unchanged_for_v1_tools():
    a, b = session(), session()
    for name, args in (("get_situation", {}), ("list_zones", {}), ("get_gauge", {"gauge_id": "x"})):
        oa = call_tool(a, name, args)
        ob = call_tool(b, name, args, extra={})
        assert oa == ob and a.now == b.now
    assert a.charge("forecast") == 120.0 and a.charge("forecast", 7.5) == 7.5


def test_open_desk_reads_only_the_release_and_keys_per_episode(tmp_path):
    s = session()
    d = tmp_path / "seismic"
    make_folder(d, s.origin)
    f = tmp_path / "fields.json"
    chans = [{"id": sid, "band": b, "modelled": True} for sid in RELEASE for b in ("w", "p")]
    f.write_text(json.dumps({"episode_id": s.event_id, "release": RELEASE, "switch_s": 1234, "day": "2020-01-01",
                             "channels": chans}))
    off = P2.origin_offset_s(s.event_id)
    desk = DK.open_desk(d, f, s.origin, b"s" * 16, s.event_id, shift_s=off, wphase_run=FakeWphase())
    assert desk._key == DK.session_key(b"s" * 16, s.event_id) != DK.session_key(b"s" * 16, "other")
    with pytest.raises(ValueError, match="another episode"):
        DK.open_desk(d, f, s.origin, b"s" * 16, "other", shift_s=off)
    with pytest.raises(ValueError, match="origin offset"):
        P3.Presenter(s, DK.open_desk(d, f, s.origin, b"s" * 16, s.event_id, shift_s=(off + 1) % 60),
                     anchor="2027-06-15")
    with pytest.raises(ValueError, match="at least 16 bytes"):
        DK.session_key(b"short", s.event_id)
    p = P3.Presenter(s, desk, anchor="2027-06-15")
    names = [t["function"]["name"] for t in p.tool_specs()]
    assert names == list(P3.TOOL_ORDER) and names[-7:-1] == list(DK.TOOLS)


# ---------------------------------------------------------------- the shown clock (v3-desk-2, v3-present-2)

def _mod(t: float, m: float) -> float:
    r = math.fmod(t, m)
    return min(r, m - r)


@pytest.mark.parametrize("off", [0, 1, 19, 59])
def test_shown_clock_is_the_files_plus_the_offset_on_whole_ten_minutes(tmp_path, off):
    s = session()
    d = tmp_path / "seismic"
    make_folder(d, s.origin)
    base = DK.SeismicDesk(d, s.origin, RELEASE, KEY)
    desk = DK.SeismicDesk(d, s.origin, RELEASE, KEY, shift_s=off)
    assert set(desk.traces) == set(base.traces)
    for key, tr in desk.traces.items():
        b = base.traces[key]
        assert _mod(tr.t0, 600.0) < 1e-6 and _mod(tr.t0 + tr.dt * tr.x.size, 600.0) < 1e-6
        assert _mod(tr.t0, tr.dt) < 1e-6                     # whole seconds (0.2 s): the samples' grid is kept
        k0 = round((tr.t0 - off - b.t0) / b.dt)              # shown sample i is the files' sample at shown time - off
        np.testing.assert_array_equal(tr.x, b.x[k0:k0 + tr.x.size])
        np.testing.assert_allclose(tr.rel, b.rel[k0:k0 + tr.x.size] + off, rtol=0, atol=1e-6)
        assert (b.x.size - tr.x.size) * b.dt == pytest.approx(600.0 if off else 0.0)
    with pytest.raises(ValueError, match="whole seconds"):
        DK.SeismicDesk(d, s.origin, RELEASE, KEY, shift_s=1.5)


def test_every_output_moves_by_the_offset(tmp_path):
    s = session()
    d = tmp_path / "seismic"
    make_folder(d, s.origin)
    base = DK.SeismicDesk(d, s.origin, RELEASE, KEY, wphase_run=FakeWphase())
    fake = FakeWphase()
    desk = DK.SeismicDesk(d, s.origin, RELEASE, KEY, shift_s=37, wphase_run=fake)
    t = s.origin + 400.0                                              # the session's (internal) time
    win = (s.origin + 200.0, s.origin + 400.0)

    def iso(x):
        return D.epoch_to_iso(x)

    a, _ = base.call("pick_p", t, {"station": "IU.AAA", "search_from_utc": iso(win[0]), "search_to_utc": iso(win[1])})
    b, _ = desk.call("pick_p", t, {"station": "IU.AAA", "search_from_utc": iso(win[0] + 37),
                                   "search_to_utc": iso(win[1] + 37)})
    assert a["now_utc"] == b["now_utc"] == DK.iso_ms(t)             # the session's time, for the presenter's clock
    for k in ("onset_utc", "trigger_utc"):
        assert D.iso_to_epoch(b["pick"][k]) - D.iso_to_epoch(a["pick"][k]) == pytest.approx(37.0, abs=0.21)
    ga, _ = base.call("get_seismogram", t, {"station": "II.BBB", "band": "p", "minutes": 2})
    gb, _ = desk.call("get_seismogram", t, {"station": "II.BBB", "band": "p", "minutes": 2})
    for k in ("start_utc", "last_sample_utc"):
        assert D.iso_to_epoch(gb[k]) - D.iso_to_epoch(ga[k]) == pytest.approx(37.0, abs=1e-3)
    la, _ = base.call("list_seismic_stations", t, {})
    lb, _ = desk.call("list_seismic_stations", t, {})
    for ra, rb in zip(la["stations"], lb["stations"], strict=True):
        for band in DK.BANDS:
            if ra["bands"][band].get("data"):
                assert (D.iso_to_epoch(rb["bands"][band]["last_sample_utc"])
                        - D.iso_to_epoch(ra["bands"][band]["last_sample_utc"])) == pytest.approx(37.0, abs=1e-3)
    desk.call("wphase", t + 500.0, {"lat": 40.0, "lon": 150.0, "depth_km": 20.0, "origin_utc": iso(s.origin + 37)})
    recs, hyp, t_rel = fake.calls[0]
    assert t_rel == pytest.approx(t + 537.0) and hyp["time"] == pytest.approx(s.origin + 37)
    assert all(_mod(r.t0, 600.0) < 1e-6 for r in recs)


def _shown_epoch(p, iso: str) -> float:
    """A shown time back on the internal date (whole days), still on the shown clock."""
    return D.iso_to_epoch(iso) - 86400.0 * p.offset_days


def test_seismograms_alarm_and_clock_agree_and_nothing_comes_after_the_shown_now(world):
    s, _desk, p, _f, _d = world
    off = p.origin_offset_s
    assert off == P2.origin_offset_s(s.event_id) and p.desk.shift_s == off
    sit, _ = p.call(s, "get_situation", {})
    alarm = _shown_epoch(p, sit["alarm_origin_utc"])
    assert alarm == s.origin + off == p.origin
    # the pulse leaves the internal origin 300 s before it reaches IU.AAA: shown, 300 s after the alarm's origin
    s.now = s.origin + 600.0
    out, _ = p.call(s, "pick_p", {"station": "IU.AAA", "search_from_utc": p.text(D.epoch_to_iso(alarm + 200.0)),
                                  "search_to_utc": p.text(D.epoch_to_iso(alarm + 400.0))})
    assert _shown_epoch(p, out["pick"]["onset_utc"]) - alarm == pytest.approx(300.0, abs=5.0)
    # solutions keep their V2 rules on the same displayed origin
    for row in p.display:
        if row["rule"] == "jitter":
            assert abs(row["origin_epoch"] - p.origin) <= P2.JITTER_EARLY_S[1] + 1e-6
    # no shown sample or release after the shown now, at many times
    for dt_s in (-200.0, 30.0, 95.0, 301.0, 1000.0, 3000.0):
        s.now = s.origin + dt_s
        lst, _ = p.call(s, "list_seismic_stations", {})
        now = _shown_epoch(p, lst["now_utc"])
        assert now >= s.now + off
        for r in lst["stations"]:
            for band in DK.BANDS:
                last = r["bands"][band].get("last_sample_utc")
                if last:
                    assert _shown_epoch(p, last) <= now
        for sid in ("IU.AAA", "II.BBB"):
            g, _ = p.call(s, "get_seismogram", {"station": sid, "band": "p", "minutes": 60})
            if g.get("last_sample_utc"):
                assert _shown_epoch(p, g["last_sample_utc"]) <= _shown_epoch(p, g["now_utc"])


def test_no_shown_time_sits_on_the_files_grid(world):
    s, _desk, p, _f, _d = world
    off = p.origin_offset_s
    assert off % 600 != 0                                    # the fixture's offset is not 0: the test can see a leak
    starts, ends = [], []
    for sid in ("IU.AAA", "II.BBB"):
        for band in DK.BANDS:
            s.now = s.origin + 60.0                          # the traces' shown start, a few hundred samples ago
            g, _ = p.call(s, "get_seismogram", {"station": sid, "band": band, "minutes": 60})
            assert "samples" in g and 0 < len(g["samples"]) <= DK.MAX_POINTS           # raw: start_utc is the first
            starts.append(_shown_epoch(p, g["start_utc"]))
    s.now = s.origin + 86400.0                               # every sample released: the traces' shown end
    lst, _ = p.call(s, "list_seismic_stations", {})
    for r in lst["stations"]:
        for band, dt in DK.BANDS.items():
            if r["bands"][band].get("data"):
                ends.append(_shown_epoch(p, r["bands"][band]["last_sample_utc"]) + dt)
    assert len(starts) == len(ends) == 4
    for t in starts + ends:
        assert _mod(t, 600.0) < 1e-3                         # whole 10 minutes of the shown clock
        assert _mod(t - off, 600.0) > 1.0                    # not the files' grid moved by the offset


def test_replays_are_exact(tmp_path):
    def play(root):
        s = session()
        d = root / "seismic"
        make_folder(d, s.origin)
        desk = DK.SeismicDesk(d, s.origin, RELEASE, KEY, shift_s=P2.origin_offset_s(s.event_id),
                              wphase_run=FakeWphase())
        p = P3.Presenter(s, desk, anchor="2027-06-15")
        outs = []
        for t, name, args in ((60.0, "list_seismic_stations", {}),
                              (120.0, "get_seismogram", {"station": "IU.AAA", "band": "p", "minutes": 5}),
                              (600.0, "pick_p", {"station": "IU.AAA",
                                                 "search_from_utc": p.text(D.epoch_to_iso(p.origin + 200.0)),
                                                 "search_to_utc": p.text(D.epoch_to_iso(p.origin + 400.0))}),
                              (900.0, "get_situation", {})):
            s.now = max(s.now, s.origin + t)
            outs.append(p.call(s, name, args)[0])
        return outs, p.record()

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    a, b = play(tmp_path / "a"), play(tmp_path / "b")
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


# ---------------------------------------------------------------- full scale: the clip checks (v3-desk-4)

FS = 2**23


def _clip_folder(d, origin: float) -> None:
    """make_folder with IU.AAA's P pulse clipped (two samples at +-FS, as world 6 writes them) and one W sample of
    II.BBB at -FS 300 s after the origin (inside any W-phase window)."""
    make_folder(d, origin)
    stj = json.loads((d / "stations.json").read_text())
    tr = {b: HS.read_band(d, b) for b in DK.BANDS}
    k = round((600.0 + 302.0) / DK.BANDS["p"])
    t0, x = tr["p"]["IU.AAA.BHZ"]
    x = x.copy()
    x[k], x[k + 5] = FS, -FS
    tr["p"]["IU.AAA.BHZ"] = (t0, x)
    t0, x = tr["w"]["II.BBB.LHZ"]
    x = x.copy()
    x[round(900.0 / DK.BANDS["w"])] = -FS
    tr["w"]["II.BBB.LHZ"] = (t0, x)
    traces = {b: [(cid, t0, np.where(np.isfinite(x), x, HS.GAP).astype(np.int32)) for cid, (t0, x) in tr[b].items()]
              for b in DK.BANDS}
    HS.write_event(d, {k_: v for k_, v in stj.items() if k_ != "format"}, traces)


def test_session_passes_the_full_scale_to_mwp_and_wphase_and_leaves_clipped_channels_out(tmp_path, monkeypatch):
    """At the session level (the presenter's calls): the station list shows each band's full scale; mwp refuses the
    clipped station and lists it under not_used, the unclipped one is judged on its own merits; every W-phase record
    carries its channel's full scale (with None the tools would not check clipping at all, so this fails if the
    full scale is not wired through)."""
    s = session()
    d = tmp_path / "seismic"
    _clip_folder(d, s.origin)
    HS.check_event(d)
    fake = FakeWphase()
    desk = DK.SeismicDesk(d, s.origin, RELEASE, KEY, shift_s=P2.origin_offset_s(s.event_id), wphase_run=fake)
    p = P3.Presenter(s, desk, anchor="2027-06-15")
    monkeypatch.setattr(DK.AR, "distance_azimuth", lambda *a: (30.0, 10.0, 190.0))      # no ObsPy needed
    monkeypatch.setattr(DK.AR, "travel_times", lambda dist, dep, ph=None: {"P": 360.0, "S": 650.0})
    s.now = s.origin + 1200.0
    out, _ = p.call(s, "list_seismic_stations", {})
    for r in out["stations"][:2]:
        assert r["bands"]["w"]["full_scale_counts"] == FS and r["bands"]["p"]["full_scale_counts"] == FS
    pick = p.text(D.epoch_to_iso(s.origin + 300.0))
    out, _ = p.call(s, "mwp", {"picks": {"IU.AAA": pick, "II.BBB": pick}, "lat": 40.0, "lon": 150.0,
                               "depth_km": 20.0})
    rows = {r["station"]: r for r in out["stations"]}
    assert rows["IU.AAA"]["ok"] is False and rows["IU.AAA"]["reason"] == "clipped (2 samples at full scale)"
    assert "clipped" not in (rows["II.BBB"]["reason"] or "")
    assert "IU.AAA BHZ: clipped (2 samples at full scale), not used" in out["not_used"]
    args = {"lat": 40.0, "lon": 150.0, "depth_km": 20.0, "origin_utc": p.text(D.epoch_to_iso(s.origin))}
    out, _ = p.call(s, "wphase", args)
    assert out.get("mww") == 8.1, out
    recs = fake.calls[-1][0]
    assert recs and all(r.full_scale == float(FS) for r in recs)
    left = [r.id for r in recs if WP.n_clipped(r.data, r.full_scale)]
    assert left == ["II.BBB..LHZ"]                         # what make_job would leave out


def test_a_format_3_folder_without_full_scale_is_refused(tmp_path):
    s = session()
    d = tmp_path / "seismic"
    make_folder(d, s.origin)
    stj = json.loads((d / "stations.json").read_text())
    del stj["stations"][1]["bands"]["w"]["full_scale_counts"]
    (d / "stations.json").write_text(json.dumps(stj))
    with pytest.raises(ValueError, match="full_scale_counts"):
        DK.SeismicDesk(d, s.origin, RELEASE, KEY)


# ---------------------------------------------------------------- dark channels (v3-desk-5, option A)

MARK = 1_234_567                                                   # every sample of a dark channel
STATIONS5 = STATIONS + [("IU.DDD", -35.0, 175.0), ("II.EEE", 55.0, -160.0)]
RELEASE5 = {**RELEASE, "IU.DDD": {"w": [10.0, 12.0, 2.0], "p": [4.0, 11.0, 0.5]},
            "II.EEE": {"w": [20.0, 9.0, 4.0], "p": [2.0, 25.0, 1.5]}}
DARK = {("IU.DDD", "w"), ("IU.DDD", "p"), ("II.EEE", "p"), ("II.BBB", "w")}


def make_folder5(d, origin: float, drop=frozenset()) -> None:
    """Five stations, as world.write_files writes them: G.CCC with no channel; a dark channel's samples all MARK;
    the channels in ``drop`` left out (an outage), ``latency_s`` the remaining bands' smallest delay."""
    stations, traces = [], {"w": [], "p": []}
    for k, (sid, lat, lon) in enumerate(STATIONS5):
        bands = {}
        for band, dt in DK.BANDS.items():
            if sid not in RELEASE5 or (sid, band) in drop:
                continue
            rng = np.random.default_rng([k, int(dt * 10)])
            n = round(4200.0 / dt)
            x = rng.normal(0.0, 50.0, n)
            if band == "p":
                j = round((600.0 + 200.0 + 40.0 * k) / dt)
                x[j:j + 50] += 4000.0 * np.hanning(50) * np.sin(2.0 * np.pi * 0.2 * np.arange(50))
            if (sid, band) in DARK:
                x[:] = MARK
            cha = "LHZ" if band == "w" else "BHZ"
            traces[band].append((f"{sid}.{cha}", origin - 600.0, np.rint(x).astype(np.int32)))
            bands[band] = {"channel": cha, "units": "m/s", "sensitivity": 1.0e9, "response": RESP,
                           "full_scale_counts": 2**23}
        entry = {"id": sid, "lat": lat, "lon": lon, "bands": bands}
        if bands:
            entry["latency_s"] = round(min(RELEASE5[sid][b][1] for b in bands), 1)
        stations.append(entry)
    HS.write_event(d, {"noise_day": None, "stations": stations,
                       "networks": sorted({s[0].split(".")[0] for s in STATIONS5})}, traces)


def _all_calls(desk, origin: float) -> list:
    """Every tool, at several times, on every station and band, explicit requests for each station included:
    (call, output or the refusal's text). W-phase's records are kept as their fields."""
    hyp = {"lat": 0.0, "lon": 175.0, "depth_km": 20.0}
    out = []
    ids = [x[0] for x in STATIONS5]

    def one(name, now, args):
        try:
            res = desk.call(name, now, args)
        except ValueError as e:
            res = ("refused", str(e))
        out.append((name, now, json.dumps(args, sort_keys=True), json.dumps(res, sort_keys=True, default=str)))

    for now in (origin - 300.0, origin + 120.0, origin + 900.0, origin + 3000.0):
        one("list_seismic_stations", now, {})
        for sid in ids + ["XX.NONE"]:
            for band in ("w", "p"):
                one("get_seismogram", now, {"station": sid, "band": band, "minutes": 60})
            one("pick_p", now, {"station": sid, "search_from_utc": D.epoch_to_iso(origin),
                                "search_to_utc": D.epoch_to_iso(origin + 1800.0)})
            one("mwp", now, {**hyp, "picks": {sid: D.epoch_to_iso(origin + 300.0)}})
            one("wphase", now, {**hyp, "origin_utc": D.epoch_to_iso(origin), "stations": [sid]})
        one("predicted_arrivals", now, {**hyp, "stations": ids})
        one("wphase", now, {**hyp, "origin_utc": D.epoch_to_iso(origin)})
    return out


def _records(fake) -> list:
    return [[(r.id, r.t0, r.dt, r.data.tolist(), r.full_scale) for r in recs] + [json.dumps(hyp), t]
            for recs, hyp, t in fake.calls]


def _desks(tmp_path, origin):
    full, outage = tmp_path / "full", tmp_path / "outage"
    make_folder5(full, origin)
    make_folder5(outage, origin, drop=DARK)
    fa, fb, fc = FakeWphase(), FakeWphase(), FakeWphase()
    dark = DK.SeismicDesk(full, origin, RELEASE5, KEY, shift_s=37, dark=DARK, wphase_run=fa)
    out = DK.SeismicDesk(outage, origin, RELEASE5, KEY, shift_s=37, wphase_run=fb)
    lit = DK.SeismicDesk(full, origin, RELEASE5, KEY, shift_s=37, wphase_run=fc)
    return (dark, fa), (out, fb), (lit, fc)


def test_a_dark_channel_reads_exactly_like_an_outage(tmp_path):
    """Every tool's output and refusal, at every time, for every station (a fully dark station, a partly dark one,
    a station with a real outage, an unknown id), and every record W-phase receives: the same from the folder with
    dark channels as from the folder where those channels are missing."""
    s = session()
    (dark, fa), (out, fb), _lit = _desks(tmp_path, s.origin)
    a, b = _all_calls(dark, s.origin), _all_calls(out, s.origin)
    assert a == b
    assert _records(fa) == _records(fb) and fa.calls
    assert any("no W-band data from II.BBB" in x[3] for x in a)                  # the outage's own words
    assert any("no P-band data from IU.DDD" in x[3] for x in a)
    rows = {r["station"]: r for r in dark.list_seismic_stations(s.origin + 60.0, {})["stations"]}
    assert rows["IU.DDD"] == rows["G.CCC"] | {"station": "IU.DDD", "lat": -35.0, "lon": 175.0}
    assert rows["IU.DDD"]["latency_s"] is None and rows["II.EEE"]["latency_s"] == 9.0
    assert rows["II.BBB"]["latency_s"] == 30.0                                   # the P band's delay alone


def test_no_dark_sample_reaches_any_output_or_wphase(tmp_path):
    s = session()
    (dark, fa), _out, (lit, fc) = _desks(tmp_path, s.origin)
    a, c = _all_calls(dark, s.origin), _all_calls(lit, s.origin)
    assert not any(str(MARK) in x[3] for x in a)
    assert any(str(MARK) in x[3] for x in c)                                     # served when not dark: the mark shows
    assert all(np.all(r.data != MARK) for recs, _h, _t in fa.calls for r in recs)
    assert any(np.any(r.data == MARK) for recs, _h, _t in fc.calls for r in recs)


def test_the_modelled_channels_read_the_same_with_dark_ones_left_out(tmp_path):
    """A call that touches only modelled channels gives the same output whether the dark ones are served or not."""
    s = session()
    (dark0, _fa), _out, (lit0, _fc) = _desks(tmp_path, s.origin)
    hyp = {"lat": 0.0, "lon": 175.0, "depth_km": 20.0}

    class Run:                                     # an output, or a refusal's text (mwp needs ObsPy, maybe absent)
        def __init__(self, desk):
            self.desk = desk

        def call(self, name, now, args):
            try:
                return self.desk.call(name, now, args)
            except ValueError as e:
                return "refused", str(e)

        def list_seismic_stations(self, now, args):
            return self.desk.list_seismic_stations(now, args)

    dark, lit = Run(dark0), Run(lit0)
    for now in (s.origin + 120.0, s.origin + 900.0, s.origin + 3000.0):
        for sid, band in (("IU.AAA", "w"), ("IU.AAA", "p"), ("II.BBB", "p"), ("II.EEE", "w")):
            args = {"station": sid, "band": band, "minutes": 60}
            assert dark.call("get_seismogram", now, args) == lit.call("get_seismogram", now, args)
        for sid in ("IU.AAA", "II.BBB"):
            args = {"station": sid, "search_from_utc": D.epoch_to_iso(s.origin),
                    "search_to_utc": D.epoch_to_iso(s.origin + 1800.0)}
            assert dark.call("pick_p", now, args) == lit.call("pick_p", now, args)
        args = {**hyp, "picks": {"IU.AAA": D.epoch_to_iso(s.origin + 300.0)}}
        assert dark.call("mwp", now, args) == lit.call("mwp", now, args)
        args = {**hyp, "origin_utc": D.epoch_to_iso(s.origin), "stations": ["IU.AAA", "II.EEE"]}
        assert dark.call("wphase", now, args) == lit.call("wphase", now, args)
        ra = {r["station"]: r for r in dark.list_seismic_stations(now, {})["stations"]}
        rl = {r["station"]: r for r in lit.list_seismic_stations(now, {})["stations"]}
        assert ra["IU.AAA"] == rl["IU.AAA"] and ra["G.CCC"] == rl["G.CCC"]
        assert ra["II.EEE"]["bands"]["w"] == rl["II.EEE"]["bands"]["w"]


def test_open_desk_leaves_out_the_unmodelled_channels_and_refuses_fields_without_them(tmp_path):
    s = session()
    d = tmp_path / "seismic"
    make_folder5(d, s.origin)
    chans = [{"id": sid, "band": b, "modelled": (sid, b) not in DARK}
             for sid in RELEASE5 for b in ("w", "p")]
    f = tmp_path / "fields.json"
    f.write_text(json.dumps({"episode_id": s.event_id, "release": RELEASE5, "channels": chans}))
    desk = DK.open_desk(d, f, s.origin, b"s" * 16, s.event_id, shift_s=0, wphase_run=FakeWphase())
    assert DK.dark_channels(json.loads(f.read_text())) == DARK
    assert set(desk.traces) == {(sid, b) for sid in RELEASE5 for b in ("w", "p")} - DARK
    f.write_text(json.dumps({"episode_id": s.event_id, "release": RELEASE5}))
    with pytest.raises(ValueError, match="no channels"):
        DK.open_desk(d, f, s.origin, b"s" * 16, s.event_id, shift_s=0)
    with pytest.raises(ValueError, match="not a listed station"):
        DK.SeismicDesk(d, s.origin, RELEASE5, KEY, dark={("XX.NONE", "p")})
    for bad in (("IU.AAA", "x"), ("IU.AAA", "W"), ("IU.AAA", ""), (None, "w"), ("IU.AAA", 1)):
        with pytest.raises(ValueError, match="not a station id and a band"):
            DK.SeismicDesk(d, s.origin, RELEASE5, KEY, dark={bad})


def test_a_dark_band_the_folder_no_longer_lists_counts_as_already_stripped(tmp_path):
    """The published folder (the dark channels stripped: an outage there) opened with the episode's dark list serves
    exactly what the season's folder (the dark channels still in it) serves with the same list: every tool, every
    time, every record W-phase receives. A station without any channel (G.CCC) may be named dark too."""
    s = session()
    (dark, fa), _out, _lit = _desks(tmp_path, s.origin)
    fb = FakeWphase()
    pub = DK.SeismicDesk(tmp_path / "outage", s.origin, RELEASE5, KEY, shift_s=37, dark=DARK, wphase_run=fb)
    fc = FakeWphase()
    also = DK.SeismicDesk(tmp_path / "outage", s.origin, RELEASE5, KEY, shift_s=37, dark=DARK | {("G.CCC", "w")},
                          wphase_run=fc)
    assert pub.stations == dark.stations == also.stations and set(pub.traces) == set(dark.traces)
    ref = _all_calls(dark, s.origin)                     # once per desk: each W-phase run advances the session
    assert _all_calls(pub, s.origin) == ref and _all_calls(also, s.origin) == ref
    assert _records(fb) == _records(fa) == _records(fc) and fa.calls


def test_the_wphase_run_times_keep_v3_desk_4s_key():
    import hashlib
    import hmac

    assert DK.DESK_VERSION == "v3-desk-6" and DK.WPHASE_KEY_TAG == "v3-desk-4"
    want = hmac.new(b"s" * 16, b"v3-desk-4|wphase|ev-1", hashlib.sha256).digest()
    assert DK.session_key(b"s" * 16, "ev-1") == want


# ---------------------------------------------------------------- finished W windows only (v3-desk-6)

def _window_arrivals(monkeypatch):
    """IU.AAA at 10 degrees and II.BBB at 60 from any hypocentre; P at 60 s + 10 s per degree (no ObsPy needed). The
    W windows then end 310 s (AAA) and 1,560 s (BBB) after the origin the caller gives."""
    monkeypatch.setattr(DK.AR, "distance_azimuth", lambda la, lo, sla, slo: (10.0 if sla == 40.0 else 60.0, 0.0, 0.0))
    monkeypatch.setattr(DK.AR, "travel_times", lambda dist, dep, ph=None: {"P": 60.0 + 10.0 * dist})


def _args(origin: float) -> dict:
    return {"lat": 40.0, "lon": 150.0, "depth_km": 20.0, "origin_utc": D.epoch_to_iso(origin)}


def test_window_rule_only_finished_windows_reach_the_inversion(tmp_path, monkeypatch):
    s = session()
    d = tmp_path / "seismic"
    make_folder(d, s.origin)
    _window_arrivals(monkeypatch)
    fake = FakeWphase()
    desk = DK.SeismicDesk(d, s.origin, RELEASE, KEY, wphase_run=fake, wphase_min_ready=1)
    out, cost = desk.call("wphase", s.origin + 900.0, _args(s.origin))
    assert out["ok"] is True and out["stations_given"] == 2 and out["stations_ready"] == 1
    assert [f"{r.net}.{r.sta}" for r in fake.calls[-1][0]] == ["IU.AAA"]      # BBB's window ends at 1,560 s
    assert cost == pytest.approx(WP.processing_time_s(KEY, 0)) and desk.n_wphase == 1
    out, _ = desk.call("wphase", s.origin + 2000.0, _args(s.origin))
    assert out["stations_ready"] == 2 and {r.sta for r in fake.calls[-1][0]} == {"AAA", "BBB"}
    tr = desk.traces[("II.BBB", "w")]
    assert tr.t0 + (tr.n_released(s.origin + 2000.0) - 1) * tr.dt >= s.origin + 1560.0


def test_window_rule_too_early_runs_nothing_and_says_when(tmp_path, monkeypatch):
    s = session()
    d = tmp_path / "seismic"
    make_folder(d, s.origin)
    _window_arrivals(monkeypatch)
    fake = FakeWphase()
    desk = DK.SeismicDesk(d, s.origin, RELEASE, KEY, wphase_run=fake, wphase_min_ready=2)
    out, cost = desk.call("wphase", s.origin + 900.0, _args(s.origin))
    assert out["ok"] is False and out["stations_given"] == 2 and out["stations_ready"] == 1
    assert out["error"].startswith("Too early for a W-phase solution: 1 of 2 stations have their whole W-phase window")
    assert "needs at least 2" in out["error"]
    assert out["enough_windows_utc"] == DK.iso_ms(s.origin + 1560.0)
    assert cost == DK.WPHASE_EARLY_S and desk.n_wphase == 0 and not fake.calls
    assert not _banned(" ".join(_texts(out)))
    three = DK.SeismicDesk(d, s.origin, RELEASE, KEY, wphase_run=fake, wphase_min_ready=3)
    out, _ = three.call("wphase", s.origin + 900.0, _args(s.origin))
    assert "enough_windows_utc" not in out and "Only 2 of these stations are within reach of P" in out["error"]
    assert DK.WPHASE_MIN_READY == 10 and DK.SeismicDesk(d, s.origin, RELEASE, KEY)._min_ready == 10
    with pytest.raises(ValueError):
        DK.SeismicDesk(d, s.origin, RELEASE, KEY, wphase_min_ready=0)


def test_window_rule_follows_the_callers_origin_time_only(tmp_path, monkeypatch):
    """The windows are measured from the origin time and hypocentre the caller gives: an origin given 700 s early
    makes BBB's window end at 860 s, ready at 1,000 s, where the event's own origin would not make it ready."""
    s = session()
    d = tmp_path / "seismic"
    make_folder(d, s.origin)
    _window_arrivals(monkeypatch)
    fake = FakeWphase()
    desk = DK.SeismicDesk(d, s.origin, RELEASE, KEY, wphase_run=fake, wphase_min_ready=1)
    assert desk.call("wphase", s.origin + 1000.0, _args(s.origin))[0]["stations_ready"] == 1
    assert desk.call("wphase", s.origin + 1000.0, _args(s.origin - 700.0))[0]["stations_ready"] == 2
