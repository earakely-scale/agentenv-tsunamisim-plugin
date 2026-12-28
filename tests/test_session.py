"""Session, clock, wake-ups, visibility and tools (contract sections 5-6) on the SYNTHETIC fixture, plus the shell CLI."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
from fixtures.common import EID, FIXTURE_ROOT, REPO, STUB_FORECAST, session

from tsunamisim_core import data as D
from tsunamisim_core.data import epoch_to_iso
from tsunamisim_core.logs import episode_log
from tsunamisim_core.tools import TOOL_NAMES, call_tool, current_etas, current_source, tool_specs

O = D.iso_to_epoch("2099-01-01T00:00:00Z")


def mins(t):
    return (t - O) / 60.0


def test_time_helpers_roundtrip():
    assert D.epoch_to_iso(D.iso_to_epoch("2011-03-11T05:46:24Z")) == "2011-03-11T05:46:24Z"
    assert D.iso_to_epoch("2011-03-11T05:46:24+00:00") == D.iso_to_epoch("2011-03-11T05:46:24Z")
    assert D.epoch_to_iso(None) is None and D.iso_to_epoch(None) is None


def test_page_and_horizon():
    s = session()
    assert mins(s.now) == 3 and s.turn == 1
    assert mins(s.horizon) == 9 * 60 + 15        # last T_end 07:15 + 2 h
    d = s.wakes[0]["digest"]
    assert "EXERCISE" in d and "mi 7.9" in d
    assert "8.2" not in d                         # PTWC's own ("pt") solution is withheld


def test_withheld_versions_never_visible():
    s = session()
    while not s.done:
        call_tool(s, "end_turn")
    mags = [v["mag"] for v in s.visible_comcat(s.horizon)]
    assert mags == [7.9, 8.5]                     # pt 8.2 (source) and 8.6 (withheld flag) never released


def test_wake_schedule_and_reasons():
    s = session()
    seen = []
    while not s.done:
        out = call_tool(s, "end_turn")
        if not out.get("done"):
            seen.append((round(mins(s.now)), tuple(out["wake"]["reasons"])))
    # the DART trigger is announced when its first event-mode sample is released (trigger + 180 s latency)
    assert seen[:6] == [(10, ("bulletin",)), (20, ("comcat",)), (33, ("dart_trigger",)), (50, ("bulletin",)),
                        (110, ("scheduled",)), (126, ("gauge_alarm",))]
    # no look-ahead: the 04:06 heartbeat fires on its own, the ZB alarm (04:07 + latency) waits merge_s after it
    assert (246, ("scheduled",)) in seen and (251, ("gauge_alarm",)) in seen
    gaps = np.diff([0] + [t for t, _ in seen])
    assert gaps.min() >= 5 and gaps.max() <= 60
    assert s.end_reason == "horizon"


def test_dart_digest_dates_event_mode_to_the_trigger():
    """The wake-up digest says when the DART entered event mode (its trigger time) and when that became known (its
    first event-mode sample's release, trigger + latency): not that event mode began at the announcement."""
    s = session()
    while not s.done:
        out = call_tool(s, "end_turn")
        if not out.get("done") and "dart_trigger" in out["wake"]["reasons"]:
            break
    lines = [ln for ln in s.wakes[-1]["digest"].splitlines() if "DART 99001" in ln]
    assert lines == [("- DART 99001 entered event mode at 2099-01-01T00:30:00Z (announced at 2099-01-01T00:33:00Z, "
                      "when its first event-mode sample was released)")]
    assert s.wakes[-1]["t_utc"] == "2099-01-01T00:33:00Z"


def test_merge_never_looks_ahead():
    """A wake-up never waits for a later release (that would reveal the future through the wake time); a release
    within merge_s of the last wake-up waits until merge_s has passed."""
    s = session(merge_s=300)
    call_tool(s, "end_turn")                      # 00:10 bulletin
    s.reminder = s.now + 7 * 60                   # 00:17, 3 min before the 00:20 ComCat release
    out = call_tool(s, "end_turn")
    assert out["wake"]["t_utc"] == "2099-01-01T00:17:00Z"
    assert out["wake"]["reasons"] == ["reminder"]
    out = call_tool(s, "end_turn")
    assert out["wake"]["t_utc"] == "2099-01-01T00:22:00Z"   # 00:17 + merge_s
    assert "comcat" in out["wake"]["reasons"]


def test_reminder_replaces_heartbeat_and_is_clamped():
    s = session()
    for _ in range(4):
        call_tool(s, "end_turn")                  # now 00:50
    r = call_tool(s, "set_reminder", {"minutes": 2})
    assert r["minutes"] == 5 and "clamped" in r["note"]
    r = call_tool(s, "set_reminder", {"minutes": 45})
    out = call_tool(s, "end_turn")
    assert out["wake"]["t_utc"] == "2099-01-01T01:35:00Z" and "reminder" in out["wake"]["reasons"]
    call_tool(s, "set_reminder", {"minutes": 240})     # sleeps past the heartbeat; the gauge alarm still wakes
    out = call_tool(s, "end_turn")
    assert out["wake"]["t_utc"] == "2099-01-01T02:06:00Z" and out["wake"]["reasons"] == ["gauge_alarm"]


def test_tool_costs():
    s = session()
    t = s.now
    costs = {"get_situation": 30, "get_earthquake": 30, "get_bulletins": 30, "list_zones": 0, "list_gauges": 0,
             "list_darts": 0, "forecast": 120}
    for name, c in costs.items():
        call_tool(s, name, {})
        assert s.now - t == c, name
        t = s.now
    call_tool(s, "get_gauge", {"gauge_id": "coops:9000001"})
    call_tool(s, "get_dart", {"station": "99001"})
    assert s.now - t == 60
    t = s.now
    out = call_tool(s, "issue_product", {"levels": {"ZA": 1}, "headline": "x"})
    assert s.now - t == 60 and out["issued_utc"] == D.epoch_to_iso(s.now)
    bad = call_tool(s, "get_gauge", {"gauge_id": "nope"})
    assert "error" in bad and s.now - t == 60     # errors cost nothing


def test_an_unexpected_failure_reads_as_internal_error_and_stays_in_the_log(monkeypatch):
    """A tool that raises (not a ValueError about its arguments) returns "<tool>: internal error" and costs nothing;
    the exception's text, here naming local files, reaches only the call's record and the episode log."""
    from tsunamisim_core import tools as TL

    secret = "/srv/build/season-3/events/v2-x/gauges/coops.json"

    def boom(s, args):
        raise OSError(f"cannot open {secret}")

    monkeypatch.setitem(TL.IMPL, "get_gauge", boom)
    s = session()
    t = s.now
    out = call_tool(s, "get_gauge", {"gauge_id": "coops:9000001"})
    assert out == {"error": "get_gauge: internal error", "internal": True} and s.now == t
    assert s.calls[-1]["internal_error"] == f"OSError: cannot open {secret}" and s.calls[-1]["cost_s"] == 0.0
    lg = episode_log(s, "test", "t", score=False)
    rec = next(c for tr in lg["turns"] for c in tr["calls"] if c["name"] == "get_gauge")
    assert rec["output"] == out and rec["internal_error"].endswith(secret)
    monkeypatch.undo()
    bad = call_tool(s, "get_gauge", {"gauge_id": "nope"})          # an argument error reads as before
    assert "internal" not in bad and "internal error" not in bad["error"] and "internal_error" not in s.calls[-1]


def test_gauge_visibility_latency():
    s = session()
    call_tool(s, "end_turn")                      # 00:10
    g = call_tool(s, "get_gauge", {"gauge_id": "coops:9000001", "minutes": 30})
    assert g["last_visible_utc"] == "2099-01-01T00:05:00Z"       # latency 300 s
    assert g["dt_s"] == 60 and len(g["residual_m"]) == g["n"]
    assert abs(g["offset_m"] - 0.98) < 1e-3                       # datum and tide bias removed pre-event
    assert max(abs(x) for x in g["residual_m"]) < 0.01
    z = call_tool(s, "get_gauge", {"gauge_id": "ioc:sync"})
    assert "no data" in z["error"]


def test_gauge_never_shows_future_samples():
    s = session()
    while s.now < O + 3 * 3600:
        call_tool(s, "end_turn")
    g = call_tool(s, "get_gauge", {"gauge_id": "coops:9000001", "minutes": 1440})
    last = D.iso_to_epoch(g["last_visible_utc"])
    assert last + 300 <= s.now - 30 + 1e-6 or last + 300 <= s.now
    t_last = D.iso_to_epoch(g["t0_utc"]) + 60 * (g["n"] - 1)
    assert t_last == last


def test_dart_release_column():
    s = session()
    d = call_tool(s, "list_darts")["darts"][0]
    assert d["triggered"] is False
    # 15-min samples are released in 6-h batches: at 00:03 the last visible one is from the previous batch
    assert d["last_visible_utc"] == "2098-12-31T23:45:00Z"
    while s.now < O + 60 * 60:
        call_tool(s, "end_turn")
    dd = call_tool(s, "get_dart", {"station": "99001", "minutes": 60})
    ts = [D.iso_to_epoch(r[0]) for r in dd["samples"]]
    assert max(ts) + 180 <= s.now and np.all(np.diff(ts) >= 60 - 1e-6)
    assert call_tool(s, "list_darts")["darts"][0]["triggered"] is True
    assert dd["tide_method"]


def test_issue_product_validation_and_levels():
    s = session()
    assert "unknown zone_id" in call_tool(s, "issue_product", {"levels": {"XX": 1}, "headline": "h"})["error"]
    assert "integer 0..3" in call_tool(s, "issue_product", {"levels": {"ZA": 4}, "headline": "h"})["error"]
    assert "integer 0..3" in call_tool(s, "issue_product", {"levels": {"ZA": True}, "headline": "h"})["error"]
    assert "headline" in call_tool(s, "issue_product", {"levels": {"ZA": 1}, "headline": ""})["error"]
    assert not s.products
    out = call_tool(s, "issue_product", {"levels": {"ZA": 2, "ZB": 1}, "headline": "warn"})
    assert out["accepted"] and out["headline"].startswith("EXERCISE")
    call_tool(s, "issue_product", {"levels": {"ZA": 0}, "headline": "cancel A"})
    assert s.levels_now() == {"ZA": 0, "ZB": 1, "ZC": 0}


def test_forecast_uses_latest_source_and_dart():
    s = session()
    f1 = call_tool(s, "forecast", {})
    assert f1["source"]["mag"] == 7.9 and f1["used_dart"] == []
    while s.now < O + 60 * 60:
        call_tool(s, "end_turn")
    f2 = call_tool(s, "forecast", {"use_dart": True})
    assert f2["source"]["mag"] == 8.5 and f2["source"]["strike"] == 200.0
    assert f2["used_dart"] == ["99001"]
    f3 = call_tool(s, "forecast", {"use_dart": False})
    assert f3["used_dart"] == [] and f3["zones"][0]["median_m"] != f2["zones"][0]["median_m"]
    for r in f2["zones"]:
        assert set(r) >= {"zone_id", "eta_utc", "median_m", "sigma_ln", "p03", "p1", "p3"}


def test_bad_inputs():
    s = session()
    assert "unknown tool" in call_tool(s, "rm_rf", {})["error"]
    assert "not valid JSON" in call_tool(s, "get_gauge", "{bad")["error"]
    assert "error" in call_tool(s, "set_reminder", {"minutes": "ten"})
    assert len(s.calls) == 3 and s.now == s.t_start


def test_turn_cap_and_tool_cap():
    s = session(max_turns=3)
    for _ in range(5):
        call_tool(s, "end_turn")
    assert s.done and s.end_reason == "turn_cap" and s.turn == 3
    s = session(max_tool_calls=5, tool_cap_grace=0)
    for _ in range(5):
        call_tool(s, "list_zones")
    assert s.done and s.end_reason == "tool_cap" and len(s.calls) == 5
    assert "episode is over" in call_tool(s, "list_zones")["error"]


def test_tool_budget_leaves_products_until_the_hard_stop():
    """Past the budget only issue_product (and end_turn) run; every call still counts, and the episode ends at
    budget + grace calls. The digest shows the budget, and the session and its log record when it ran out."""
    s = session(max_tool_calls=5, tool_cap_grace=4)
    assert s.tool_cap == 5 and s.tool_hard_stop == 9
    assert "Tool calls used 0 of 5" in s.wakes[0]["digest"] or "tool calls used 0 of 5" in s.wakes[0]["digest"]
    for _ in range(4):
        assert "zones" in call_tool(s, "list_zones")
    assert s.tool_cap_t is None and not s.budget_exhausted()
    out = call_tool(s, "list_zones")                       # the 5th call runs and uses up the budget
    assert "zones" in out and "tool budget exhausted" in out.get("notice", "")
    assert s.budget_exhausted() and s.tool_cap_t == s.now
    refused = call_tool(s, "get_situation")
    assert refused["error"].startswith("tool budget exhausted (5/5): only issue_product is available")
    zid = s.zone_ids[0]
    issued = call_tool(s, "issue_product", {"levels": {zid: 2}, "headline": "Warning past the budget"})
    assert "error" not in issued and s.products[-1]["levels"] == {zid: 2}
    t_cap = s.tool_cap_t
    call_tool(s, "end_turn")                                # 8th call: still wakes the desk
    digest = s.wakes[-1]["digest"]
    assert not s.done and "tool budget exhausted (5/5 calls used" in digest and "after 1 more calls" in digest
    assert "error" in call_tool(s, "list_zones")           # 9th call: the hard stop
    assert s.done and s.end_reason == "tool_cap" and len(s.calls) == 9 and s.tool_cap_t == t_cap
    assert "episode is over" in call_tool(s, "issue_product", {"levels": {zid: 0}, "headline": "x"})["error"]
    log = episode_log(s, "test", "test")
    assert log["end_reason"] == "tool_cap" and log["tool_cap_utc"] == epoch_to_iso(t_cap)
    assert log["settings"]["max_tool_calls"] == 5 and log["settings"]["tool_cap_grace"] == 4


def test_budget_untouched_episode_logs_no_cap_time():
    s = session()
    call_tool(s, "list_zones")
    assert s.tool_cap == 1000 and s.tool_hard_stop == 5000 and s.tool_cap_t is None
    assert "tool calls used 0 of 1000" in s.wakes[0]["digest"]
    assert episode_log(s, "test", "test")["tool_cap_utc"] is None


def test_specs_are_openai_tools():
    specs = tool_specs()
    assert [t["function"]["name"] for t in specs] == TOOL_NAMES and len(specs) == 12
    for t in specs:
        assert t["type"] == "function" and t["function"]["parameters"]["type"] == "object"
    json.dumps(specs)


def test_session_holds_no_truth():
    import pickle

    s = session()
    blob = pickle.dumps(s)
    assert b"T_end" not in blob and b"H2" not in blob and b"operator" not in blob.lower()


def cli(*args, cwd=None):
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "desk_cli.py"), *args], capture_output=True, text=True,
                       cwd=cwd)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_cli_round_trip(tmp_path):
    d = str(tmp_path / "ep")
    out = json.loads(cli("start", "--event", EID, "--dir", d, "--data-root", str(FIXTURE_ROOT), "--forecast-module",
                         STUB_FORECAST))
    assert out["wake"]["turn"] == 1
    printed = [cli("tool", "list_zones", "{}", "--dir", d),
               cli("tool", "issue_product", '{"levels": {"ZA": 2}, "headline": "cli"}', "--dir", d),
               cli("tool", "forecast", '{"use_dart": true}', "--dir", d),
               cli("end-turn", "--dir", d), cli("status", "--dir", d)]
    assert json.loads(printed[1])["accepted"]
    for txt in printed:
        assert '"C"' not in txt and "T_end" not in txt and "H2" not in txt and "score" not in txt
    st = json.loads(printed[-1])
    assert st["turn"] == 2 and not st["done"]
    score_out = tmp_path / "harness" / "episode.json"
    score_out.parent.mkdir()
    fin = json.loads(cli("finish", "--dir", d, "--score-out", str(score_out)))
    assert fin == {"finished": True}
    log = json.loads(score_out.read_text())
    assert log["policy"] == "shell" and log["products"][0]["levels"] == {"ZA": 2}
    assert log["score"]["C"] > 0 and log["end_reason"] == "finished_by_agent"
    assert sorted(p.name for p in (tmp_path / "ep").iterdir()) == ["state.json", "system_prompt.txt", "tools.json"]


def test_fixed_horizon_default():
    """The shipped default: every episode runs to origin + 24 h, so its length says nothing about truth."""
    from fixtures.common import EID, FIXTURE_ROOT, STUB_FORECAST
    from tsunamisim_core.session import Session

    s = Session(EID, FIXTURE_ROOT, {"forecast_module": STUB_FORECAST})
    assert s.horizon_source == "fixed"
    assert s.horizon - s.origin == 24 * 3600
    assert s.settings["merge_s"] == 600


def test_current_source_never_takes_an_origin_time_from_a_moment_tensor_or_finite_fault():
    """No origin product released: the place is the latest moment-tensor centroid and the time is the event's. Before
    the fix the source fell back to the best-magnitude solution, and a finite fault's date-only ComCat time
    (00:00:00Z) moved every ETA hours early (V2 m2r1 episode c58a3e347bb2, red team 2026-12-21)."""
    s = session()
    origin = s.event["origin_utc"]
    mt = {**next(v for v in s.comcat if v["product"] == "moment-tensor"), "origin_utc": "2099-01-01T00:00:51Z"}
    ff = {**mt, "product": "finite-fault", "mag_type": "Mw", "mag": 8.61, "lat": 9.6, "lon": mt["lon"] + 0.4,
          "depth_km": 20.48, "origin_utc": "2098-12-31T00:00:00Z", "strike": None, "dip": None, "rake": None,
          "release_utc": "2099-01-01T01:30:00Z", "_release": mt["_release"] + 4200.0}
    s.comcat = [mt, ff]
    s.now = ff["_release"] + 60.0
    src = current_source(s)
    assert src["product"] == "finite-fault" and src["mag"] == 8.61          # the magnitude: the latest Mw
    assert src["origin_utc"] == origin                                       # the time: the event's
    assert (src["lat"], src["lon"], src["depth_km"]) == (mt["lat"], mt["lon"], mt["depth_km"])   # the MT's place
    assert src["strike"] == mt["strike"]
    etas = current_etas(s)["zones"]
    assert etas and min(t for t in etas.values() if t is not None) >= D.iso_to_epoch(origin)
    # no moment tensor either: the event's place and time
    s.comcat = [ff]
    src = current_source(s)
    assert src["origin_utc"] == origin and (src["lat"], src["lon"]) == (s.event["lat"], s.event["lon"])
    # a hypocentre, once released, gives both
    hypo = {**ff, "product": "origin", "lat": 10.3, "origin_utc": "2099-01-01T00:00:02Z",
            "release_utc": "2099-01-01T01:40:00Z", "_release": ff["_release"] + 600.0}
    s.comcat = [mt, ff, hypo]
    s.now = hypo["_release"]
    src = current_source(s)
    assert src["origin_utc"] == "2099-01-01T00:00:02Z" and src["lat"] == 10.3
