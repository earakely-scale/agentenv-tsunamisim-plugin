"""Session, clock, wake-ups, visibility and tools (contract sections 5-6) on the SYNTHETIC fixture, plus the shell CLI."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
from fixtures.common import EID, FIXTURE_ROOT, REPO, STUB_FORECAST, session

from tsunamisim_core import data as D
from tsunamisim_core.tools import TOOL_NAMES, call_tool, tool_specs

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
    s = session(max_tool_calls=5)
    for _ in range(6):
        call_tool(s, "list_zones")
    assert s.done and s.end_reason == "tool_cap"
    assert "episode is over" in call_tool(s, "list_zones")["error"]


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
