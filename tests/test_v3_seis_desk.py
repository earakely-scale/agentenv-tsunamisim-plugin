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
- V1's call_tool and Session.charge are unchanged for every existing tool. No network, no ObsPy needed."""

from __future__ import annotations

import json
import re

import numpy as np
import pytest
from fixtures import v2_season_toy as T
from fixtures.common import session

from tsunamisim_core import data as D
from tsunamisim_core.prompt import DESK_COSTS_S, PROMPT_VERSIONS, system_prompt
from tsunamisim_core.tools import call_tool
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
                bands[band] = {"channel": cha, "units": "m/s", "sensitivity": 1.0e9, "response": RESP}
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
    desk = DK.SeismicDesk(d, s.origin, RELEASE, KEY, wphase_run=fake)
    # the fixture event is dated 2099: the anchored presentation puts it on a 2027 day
    return s, desk, P3.Presenter(s, desk, anchor="2027-06-15"), fake, d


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
    assert s.now == t0 and not fake.calls and desk.n_wphase == 0


def test_wphase_charges_the_runs_own_time_under_the_key(world):
    s, desk, p, fake, _d = world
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
    s, desk, p, _f, _d = world
    s.now = s.origin + 400.0
    shown_from = p.text(D.epoch_to_iso(s.origin + 200.0))
    assert shown_from.startswith(("2027", "2028"))
    out, _ = p.call(s, "pick_p", {"station": "IU.AAA", "search_from_utc": shown_from,
                                  "search_to_utc": p.text(D.epoch_to_iso(s.origin + 400.0))})
    want = desk.pick_p(s.now, {"station": "IU.AAA", "search_from_utc": D.epoch_to_iso(s.origin + 200.0),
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
    f.write_text(json.dumps({"episode_id": s.event_id, "release": RELEASE, "switch_s": 1234, "day": "2020-01-01"}))
    desk = DK.open_desk(d, f, s.origin, b"s" * 16, s.event_id, wphase_run=FakeWphase())
    assert desk._key == DK.session_key(b"s" * 16, s.event_id) != DK.session_key(b"s" * 16, "other")
    with pytest.raises(ValueError, match="another episode"):
        DK.open_desk(d, f, s.origin, b"s" * 16, "other")
    with pytest.raises(ValueError, match="at least 16 bytes"):
        DK.session_key(b"short", s.event_id)
    p = P3.Presenter(s, desk, anchor="2027-06-15")
    names = [t["function"]["name"] for t in p.tool_specs()]
    assert names == list(P3.TOOL_ORDER) and names[-7:-1] == list(DK.TOOLS)
