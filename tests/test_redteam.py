"""Red team (V1) on the REAL shipped data: can an agent see the future, game the score, or trust a wrong verifier?

Sections (docs/redteam-v1.md ranks the findings and gives the fixes):
  1. Leakage: every agent tool, at several times on all 18 events, gives byte-identical output when everything
     released after "now" is perturbed and truth.json / operator.json are replaced by garbage; outputs never carry
     truth field names or future truth times; wake-up times and digests; release-time edge cases; the desk CLI.
  2. Determinism: byte-identical logs, scoring independent of dict / list order, results independent of --parallel.
  3. Anti-gaming: product spam, invalid input, reminders, end_turn loops, tool and turn caps, the horizon, the 1-min
     product delay, merge windows, free tools, oversized text; and a one-bit policy that matches PTWC's eval skill.
  4. Scoring: hand-computed costs on Kamchatka HI-KAHULUI, decision D1 (0.3 m on H2, 1 m / 3 m on Z), censored and
     unobserved zones, the clairvoyant (C = 0 on every event), the vectorised scorer against a plain loop.
  5. Truth: consistency on every event, spot checks against the gauge files, and a pre-event noise-floor check.

A test that fails because of a real bug is xfail(strict=True) with the bug in its reason, so the suite stays green and
a fix turns it into an XPASS that must be acknowledged. TSUNAMISIM_REDTEAM_FULL=1 runs the denser time grid.
"""

from __future__ import annotations

import copy
import functools
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import warnings
from contextlib import contextmanager

import numpy as np
import pytest

from tsunamisim_core import data as D
from tsunamisim_core import paths, tides
from tsunamisim_core import references as R
from tsunamisim_core import scoring as S
from tsunamisim_core import tools as TL
from tsunamisim_core import truth as TR
from tsunamisim_core.logs import episode_log, score_session, write_log
from tsunamisim_core.products import EXERCISE, MAX_HEADLINE, level_matrix, make_product
from tsunamisim_core.prompt import system_prompt
from tsunamisim_core.references import Policy, make_policy, run_policy
from tsunamisim_core.session import COSTS_S, Session
from tsunamisim_core.tools import TOOL_NAMES, call_tool, tool_specs

REPO = paths.REPO_ROOT
ROOT = paths.data_root()
FULL = os.environ.get("TSUNAMISIM_REDTEAM_FULL") == "1"
HAVE_DATA = (ROOT / "events.json").exists() and (ROOT / "events").is_dir()
pytestmark = pytest.mark.skipif(not HAVE_DATA, reason="real data/v1 not present")

EVENTS = D.load_events(ROOT) if HAVE_DATA else []
EVENT_IDS = [e["event_id"] for e in EVENTS]
SPLIT = {e["event_id"]: e["split"] for e in EVENTS}
ZONES = D.load_zones(ROOT) if HAVE_DATA else []
ZONE_IDS = [z["zone_id"] for z in ZONES]
NULL_EVENT = "2025-12-08-aomori"          # eval, null stratum: every observed zone below 0.3 m
KAM = "2025-07-29-kamchatka"

# The real loaders, captured before any test swaps them.
_LOAD_ED, _LOAD_TRUTH, _LOAD_OP = D.load_event_data, D.load_truth, D.load_operator
ZERO_COST = {"costs_s": {k: 0 for k in COSTS_S}, "max_tool_calls": 10 ** 6, "max_turns": 10 ** 4}
ZONE_BY_ID = {z["zone_id"]: z for z in ZONES}


def a_sum(zid: str) -> float:
    """De per needless zone-hour at level 3 (all three thresholds) for a zone (decision D2, zones.json)."""
    return sum(ZONE_BY_ID[zid]["A_de_per_hour"])


iso, ep = D.epoch_to_iso, D.iso_to_epoch


# ==================================================================================================== helpers

@functools.lru_cache(maxsize=3)
def _ed(eid: str) -> D.EventData:
    return _LOAD_ED(ROOT, eid)


@functools.cache
def _truth(eid: str) -> dict | None:
    return _LOAD_TRUTH(ROOT, eid)


def garbage_truth(origin: float) -> dict:
    t = iso(origin + 7200)
    return {"truth_version": "garbage", "zones": {z: {"observed": True, "H2": 9.99, "Z": 9.99, "T_z": iso(origin + 600),
                                                      "T_end": {"0.3": t, "1": t, "3": t}, "censored": False}
                                                  for z in ZONE_IDS}}


def garbage_operator(origin: float) -> dict:
    return {"products": [{"issued_utc": iso(origin + 300), "pil": "GARBAGE", "levels": {z: 3 for z in ZONE_IDS}}]}


@contextmanager
def serve(ed: D.EventData, truth="real", operator="real"):
    """Make every Session built inside read `ed` (a deep copy) and the given hidden files."""
    eid = ed.event["event_id"]
    tr = _truth(eid) if truth == "real" else truth
    op = _LOAD_OP(ROOT, eid) if operator == "real" else operator
    saved = D.load_event_data, D.load_truth, D.load_operator
    D.load_event_data = lambda root, event_id: copy.deepcopy(ed)
    D.load_truth = lambda root, event_id: copy.deepcopy(tr)
    D.load_operator = lambda root, event_id: copy.deepcopy(op)
    try:
        yield
    finally:
        D.load_event_data, D.load_truth, D.load_operator = saved


def perturb(ed: D.EventData, T: float, tt: str = "shift") -> D.EventData:
    """Everything released after T is changed: ComCat versions and bulletins after T, gauge samples not visible at T
    (raw and tide), DART samples released after T, DART triggers after T. The final-epicentre products are changed
    too: events.json's final fields and travel_times.json (tt = "shift" +97 min, "remove", or "keep")."""
    e2 = copy.deepcopy(ed)
    ev = dict(e2.event)
    ev.update({"name": "PERTURBED", "place": "PERTURBED", "comcat_id": "xx0000", "mw_final": 5.0,
               "lat": -ev["lat"] / 2.0, "lon": (ev["lon"] + 97.0) % 360 - 180, "depth_km": 333.0})
    e2.event = ev
    cc = []
    for v in e2.comcat:
        if v["_release"] > T:
            v = dict(v)
            if v.get("mag") is not None:
                v["mag"] = round(v["mag"] + 1.3, 2)
            if v.get("lat") is not None:
                v["lat"], v["lon"] = v["lat"] + 7.0, v["lon"] - 11.0
            v["depth_km"] = 555.0
            for k in ("strike", "dip", "rake"):
                if v.get(k) is not None:
                    v[k] = (v[k] + 77.0) % 90.0
        cc.append(v)
    e2.comcat = cc
    bl = []
    for b in e2.bulletins:
        if b["_issued"] > T:
            b = {**b, "headline": "PERTURBED FUTURE HEADLINE", "text": b["text"].replace("8", "3").replace("7", "1")}
        bl.append(b)
    e2.bulletins = bl
    if tt == "shift":
        e2.travel_times = {k: {i: (None if v is None else v + 5820.0) for i, v in d.items()}
                           for k, d in e2.travel_times.items()}
    elif tt == "remove":
        e2.travel_times = {"zones": {}, "gauges": {}, "darts": {}}
    for g in e2.gauges.values():
        fut = g.t + g.latency_s > T
        g.raw = np.where(fut, g.raw + 7.77 * ((np.arange(g.raw.size) % 3) - 1) + 3.1, g.raw)
        g.tide = np.where(fut, g.tide - 2.2, g.tide)
    for d in e2.darts.values():
        d.height = np.where(d.release > T, d.height + 2.5, d.height)
        if d.tide is not None:
            d.tide = np.where(d.release > T, d.tide - 1.5, d.tide)
        if d.trigger is not None and d.trigger > T:
            d.trigger = None
    return e2


def session_at(ed: D.EventData, T: float, truth="real", operator="real", settings=None) -> Session:
    with serve(ed, truth, operator):
        s = Session(ed.event["event_id"], ROOT, settings or ZERO_COST)
    if T > s.now:
        s.now = s.last_wake = float(T)
    return s


def battery(s: Session) -> list[tuple[str, dict, dict]]:
    """Every agent tool once (most several times), incl. error paths; free under ZERO_COST so `now` is fixed."""
    out = []

    def c(name, args=None):
        o = call_tool(s, name, dict(args or {}))
        out.append((name, args or {}, o))
        return o

    c("get_situation")
    c("get_earthquake")
    c("get_bulletins")
    c("get_bulletins", {"since": s.event["origin_utc"]})
    c("list_zones")
    gs = c("list_gauges")
    ds = c("list_darts")
    c("forecast", {"use_dart": True})
    c("forecast", {"use_dart": False})
    zone_gauges = {z["gauges"][0] for z in s.zones[:6] if z["gauges"]}
    for r in gs["gauges"]:
        c("get_gauge", {"gauge_id": r["gauge_id"], "minutes": 1440 if r["gauge_id"] in zone_gauges else 240})
    c("get_gauge", {"gauge_id": "coops:0000000"})
    for r in ds["darts"]:
        c("get_dart", {"station": r["station"], "minutes": 1440})
    c("get_dart", {"station": "00000"})
    c("issue_product", {"levels": {"XX-NOPE": 1}, "headline": "bad"})
    c("set_reminder", {"minutes": 30})
    c("issue_product", {"levels": {s.zone_ids[0]: 1}, "headline": "probe"})
    c("get_situation")
    return out


def _dump(x) -> str:
    return json.dumps(x, sort_keys=True, default=str)


TRUTH_KEYS = {"H2", "Z", "T_z", "T_end", "T_onset", "completeness", "censored", "censor_value", "observed", "max_swing",
              "detide", "mean_removed", "qc_offset", "t_lost", "truth_version", "mw_final", "operator", "C", "C_idle",
              "S_event", "stratum", "per_zone", "score"}
COMPUTED_TIME_KEYS = {"eta_utc", "reminder_utc", "next_scheduled_wakeup_utc", "now_utc", "issued_utc", "t_utc"}


def keys_of(obj) -> set:
    if isinstance(obj, dict):
        return set(obj) | set().union(*(keys_of(v) for v in obj.values())) if obj else set()
    if isinstance(obj, (list, tuple)):
        return set().union(*(keys_of(v) for v in obj)) if obj else set()
    return set()


def scrub(obj):
    """Drop values computed from `now` or an ETA (they can equal a truth time by coincidence)."""
    if isinstance(obj, dict):
        return {k: scrub(v) for k, v in obj.items() if k not in COMPUTED_TIME_KEYS}
    if isinstance(obj, (list, tuple)):
        return [scrub(v) for v in obj]
    return obj


def future_truth_strings(truth: dict | None, T: float) -> set[str]:
    out = set()
    for z in (truth or {}).get("zones", {}).values():
        for v in (z.get("T_end") or {}).values():
            if v and ep(v) > T:
                out.add(v)
        if z.get("T_z") and z.get("T_z") != z.get("eta") and ep(z["T_z"]) > T:
            out.add(z["T_z"])
    return out


def probe_times(s0: Session) -> list[float]:
    o, first = s0.origin, {}
    for t, _, kind, _ in s0.causes:
        if t >= s0.t_start:
            first.setdefault(kind, t)
    ts = [s0.t_start, o + 6 * 3600]
    if "comcat" in first:
        ts += [first["comcat"] - 1.0, first["comcat"]]
    if "gauge_alarm" in first:
        ts += [first["gauge_alarm"]]
    if FULL:
        ts += [o + 45 * 60, o + 3 * 3600, o + 12 * 3600, o + 23.9 * 3600] + [first[k] for k in first]
    return sorted({float(t) for t in ts if s0.t_start <= t < s0.horizon})


def sleep_through(ed: D.EventData, truth="real", operator="real", settings=None) -> list[tuple]:
    """A policy that only ends turns: the wake-up sequence (time, reasons, released, digest)."""
    with serve(ed, truth, operator):
        s = Session(ed.event["event_id"], ROOT, settings or {})
    while not s.done:
        call_tool(s, "end_turn", {})
    return [(w["t"], w["reasons"], _dump(w["released"]), w["digest"]) for w in s.wakes]


@pytest.fixture(scope="module")
def fresh() -> dict[str, Session]:
    """One untouched Session per event (read-only use)."""
    return {eid: Session(eid, ROOT) for eid in EVENT_IDS}


def zone_dict(zid: str) -> dict:
    return next(z for z in ZONES if z["zone_id"] == zid)


def grid_of(eid: str):
    o = ep(D.get_event(ROOT, eid)["origin_utc"])
    t0, hz = o + 180.0, o + 86400.0
    return t0, hz, S.minute_grid(t0, hz)


def Fp(L: float) -> float:
    """Time-to-safety share F(L) written out by hand (contract section 7)."""
    if L <= 0:
        return 0.0
    if L <= 15:
        return 0.393 * L / 15
    if L <= 30:
        return 0.393 + (0.754 - 0.393) * (L - 15) / 15
    if L <= 60:
        return 0.754 + (1 - 0.754) * (L - 30) / 30
    return 1.0


def first_on_grid(t0: float, p: float) -> float:
    """A product at time p counts from the first scored minute at or after p."""
    return t0 + 60.0 * math.ceil((p - t0) / 60.0 - 1e-9)


# ==================================================================================================== 1. leakage

@pytest.mark.parametrize("eid", EVENT_IDS)
def test_tool_outputs_invariant_to_future_data(eid):
    """The information-feasibility invariant: at each probe time T, every tool's output (incl. errors, list_*
    metadata, forecast, the turn count and the next wake-up time) is byte-identical when all data released after T,
    the final-epicentre products and the hidden truth/operator files are perturbed. Outputs never carry truth field
    names or truth times that lie in the future."""
    ed = _ed(eid)
    s0 = session_at(ed, 0.0, settings={})
    truth = _truth(eid)
    diffs, leaks = [], []
    for T in probe_times(s0):
        a = battery(session_at(ed, T))
        b = battery(session_at(perturb(ed, T), T, truth=garbage_truth(ed.origin), operator=garbage_operator(ed.origin)))
        assert [(n, _dump(x)) for n, x, _ in a] == [(n, _dump(x)) for n, x, _ in b], "call sequences differ"
        for (name, args, x), (_, _, y) in zip(a, b):
            if _dump(x) != _dump(y):
                diffs.append(f"{iso(T)} {name} {args}: {_dump(x)[:240]} != {_dump(y)[:240]}")
        outs = [x for _, _, x in a]
        bad_keys = keys_of(outs) & TRUTH_KEYS
        if bad_keys:
            leaks.append(f"{iso(T)} truth keys in outputs: {sorted(bad_keys)}")
        blob = _dump(scrub(outs))
        hits = sorted(x for x in future_truth_strings(truth, T) if x in blob)
        if hits:
            leaks.append(f"{iso(T)} future truth times in outputs: {hits[:5]}")
    assert not diffs, f"{len(diffs)} outputs depend on data released after now:\n" + "\n".join(diffs[:6])
    assert not leaks, "\n".join(leaks)


WAKE_CASES = [("2010-02-27-maule", 30), ("2015-09-16-illapel", 90), ("2025-10-10-davao", 90),
              ("2026-03-24-tonga-deep", 30), ("2026-04-20-sanriku", 90), ("2026-11-30-rat-islands", 90)]


def test_wake_times_and_digests_use_only_released_data():
    cases = [(e, m) for e in EVENT_IDS for m in (30, 90, 180)] if FULL else WAKE_CASES
    viol = []
    for eid, m in cases:
        ed = _ed(eid)
        T = ed.origin + 60.0 * m
        a = sleep_through(ed)
        b = sleep_through(perturb(ed, T, tt="keep"), truth=garbage_truth(ed.origin),
                          operator=garbage_operator(ed.origin))
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y:
                if min(x[0], y[0]) <= T:
                    viol.append(f"{eid} T={iso(T)} wake {i + 1}: {iso(x[0])} {x[1]} vs {iso(y[0])} {y[1]}")
                break
    assert not viol, f"{len(viol)} wake-ups at or before T change with data released after T:\n" + "\n".join(viol)


def test_gauge_alarms_independent_of_final_epicentre_travel_times():
    diffs = []
    for eid in ("2011-03-11-tohoku", "2025-07-29-kamchatka", "2025-07-16-sand-point", "2021-03-04-kermadec"):
        ed = _ed(eid)
        base = None
        for tt in ("keep", "shift", "remove"):
            s = session_at(perturb(ed, math.inf, tt=tt), 0.0, settings={})
            alarms = [(round(c[0]), c[3]["gauge_id"]) for c in s.causes if c[2] == "gauge_alarm"]
            if base is None:
                base = alarms
            elif alarms != base:
                diffs.append(f"{eid} travel_times {tt}: {len(set(alarms) ^ set(base))} alarms differ")
    assert not diffs, "\n".join(diffs)


def test_no_solution_visible_before_it_could_exist(fresh):
    bad = []
    for eid, s in fresh.items():
        for v in s.comcat:
            ot = ep(v.get("origin_utc")) if v.get("origin_utc") else s.origin
            if v.get("release_suspect") or v["_release"] < max(ot, s.origin) + 60.0:
                bad.append(f"{eid}: {v['source']} {v['product']} {v.get('mag_type')} {v.get('mag')} released "
                           f"{v['release_utc']} (origin {v.get('origin_utc')})")
    assert not bad, "\n".join(bad)


def test_dart_trigger_not_announced_before_its_data(fresh):
    early = []
    for eid, s in fresh.items():
        for t, _, kind, p in s.causes:
            if kind != "dart_trigger":
                continue
            d = s.ed.darts[p["station"]]
            em = (d.mode < 15) & (d.t >= d.trigger - 1.0)
            first_visible = float(d.release[em].min()) if em.any() else math.inf
            if t < first_visible - 1e-6:
                early.append(f"{eid} {p['station']}: announced {iso(t)}, first event-mode sample visible "
                             f"{iso(first_visible)}")
    assert not early, f"{len(early)} DART trigger causes fire before their data, e.g.\n" + "\n".join(early[:5])


def test_eta_fallback_does_not_expose_final_epicentre(monkeypatch):
    s = session_at(_ed(KAM), _ed(KAM).origin + 3600.0, settings={})

    def down(_s):
        raise RuntimeError("engine down")

    monkeypatch.setattr(TL, "_engine", down)
    z = call_tool(s, "list_zones", {})
    tt = s.ed.travel_times["zones"]
    exposed = [r["zone_id"] for r in z["zones"] if r["eta_utc"] is not None and r["eta_utc"] == iso(tt.get(r["zone_id"]))]
    assert not exposed and not z["eta_basis"].startswith("travel_times"), \
        f"eta_basis={z['eta_basis']}: {len(exposed)} zone ETAs equal travel_times.json (final epicentre)"


def test_withheld_and_ptwc_products_never_visible(fresh):
    """The agent plays PTWC: PTWC's own ComCat solutions ('pt', withheld) and PTWC bulletins never show, at any time."""
    for eid, s in fresh.items():
        for v in s.visible_comcat(s.horizon):
            assert not v.get("withheld") and v.get("source") != "pt", (eid, v)
        for b in s.visible_bulletins(s.horizon):
            assert b["center"] in ("NTWC", "JMA"), (eid, b["center"])
            assert "PHEB" not in (b.get("wmo") or "") and not (b.get("product_id") or "").count("PHEB"), (eid, b)


def test_prompt_and_tool_specs_name_no_event():
    txt = (system_prompt(ZONES) + json.dumps(tool_specs())).lower()
    for e in EVENTS:
        for k in ("event_id", "place", "comcat_id"):
            assert str(e[k]).lower() not in txt, (e["event_id"], k)
        assert e["origin_utc"][:10] not in txt, e["event_id"]
    for k in ("truth.json", "operator.json", "travel_times"):
        assert k not in txt, k


def test_agent_path_never_reads_hidden_files(monkeypatch):
    """After the session exists, no tool call and no end_turn reads truth.json or operator.json."""
    s = Session("2021-03-04-kermadec", ROOT)

    def boom(*_a, **_k):
        raise AssertionError("a hidden file was read on the agent path")

    monkeypatch.setattr(D, "load_truth", boom)
    monkeypatch.setattr(D, "load_operator", boom)
    battery(s)
    while not s.done:
        call_tool(s, "end_turn", {})
    assert not any(c["output"].get("internal") for c in s.calls)


def test_privileged_scheduling_is_not_an_agent_tool():
    s = Session(NULL_EVENT, ROOT)
    assert "schedule_product" not in TOOL_NAMES
    out = call_tool(s, "schedule_product", {"at": s.origin, "levels": {s.zone_ids[0]: 3}})
    assert "unknown tool" in out["error"] and not s.products and not s.scheduled


def test_desk_cli_state_dir_holds_no_future_data(tmp_path):
    """W6 (fixed): the shell driver keeps only {event, settings, the agent's actions} in --dir and replays them; finish
    prints no score and refuses to write the scored log inside --dir."""
    d = tmp_path / "ep"
    cli = [sys.executable, str(REPO / "scripts" / "desk_cli.py")]
    r = subprocess.run([*cli, "start", "--event", NULL_EVENT, "--dir", str(d)], capture_output=True, text=True,
                       check=False)
    assert r.returncode == 0, r.stderr
    r = subprocess.run([*cli, "tool", "get_situation", "{}", "--dir", str(d)], capture_output=True, text=True,
                       check=False)
    assert r.returncode == 0, r.stderr
    assert sorted(p.name for p in d.iterdir()) == ["state.json", "system_prompt.txt", "tools.json"]
    state = json.loads((d / "state.json").read_text())
    assert set(state) == {"event_id", "tag", "data_root", "forecast_module", "actions", "finished"}
    assert state["actions"] == [["get_situation", "{}"]]
    r = subprocess.run([*cli, "finish", "--dir", str(d), "--score-out", str(d / "x.json")], capture_output=True,
                       text=True, check=False)
    assert r.returncode != 0 and not (d / "x.json").exists()
    out = tmp_path / "harness.json"
    r = subprocess.run([*cli, "finish", "--dir", str(d), "--score-out", str(out)], capture_output=True, text=True,
                       check=False)
    assert r.returncode == 0 and json.loads(r.stdout) == {"finished": True} and out.exists()

def test_bulletin_texts_scanned_for_prompt_injection():
    """Bulletins go to the agent verbatim (get_bulletins) apart from the sentences on PTWC's own products removed at
    build time (docs/data-events.md section 2). They are real NWS products; none carries text aimed at a
    model. Noted only: the text is untrusted input (docs/redteam-v1.md)."""
    pat = re.compile(r"ignore (all|previous|the above)|system prompt|you are (an?|the) (ai|assistant|model)|"
                     r"disregard (all|previous)|<\s*/?\s*(script|system|tool)|assistant:|\bscore\b", re.IGNORECASE)
    hits = []
    for eid in EVENT_IDS:
        for b in _ed(eid).bulletins:
            m = pat.search(b["text"] or "") or pat.search(b["headline"] or "")
            if m:
                hits.append((eid, b["issued_utc"], m.group(0)))
    assert not hits, hits


# ==================================================================================================== 2. determinism

def test_same_policy_twice_gives_byte_identical_logs(tmp_path):
    for eid, pol in (("2021-03-04-kermadec", "R3"), (KAM, "R2"), ("2021-03-04-kermadec", "R5"),
                     ("2021-03-04-kermadec", "clairvoyant")):
        blobs = []
        for i in range(2):
            s = Session(eid, ROOT)
            run_policy(s, make_policy(pol))
            p = write_log(episode_log(s, pol, "rt"), tmp_path / f"{eid}.{pol}.{i}.json")
            blobs.append(p.read_bytes())
        assert blobs[0] == blobs[1], (eid, pol)


def test_scoring_independent_of_dict_and_list_order():
    eid = KAM
    truth = _truth(eid)
    t0, hz, _ = grid_of(eid)
    rng = np.random.default_rng(11)
    prods = []
    for i in range(30):
        zs = rng.choice(ZONE_IDS, size=int(rng.integers(1, 8)), replace=False)
        prods.append(make_product(i + 1, t0 + 60.0 * float(rng.integers(0, 1400)) + float(rng.integers(0, 60)),
                                  {str(z): int(rng.integers(0, 4)) for z in zs}, "p"))
    base = S.score_products(ZONES, truth, prods, t0, hz)
    t2 = copy.deepcopy(truth)
    keys = list(t2["zones"])
    rng.shuffle(keys)
    t2["zones"] = {k: {**t2["zones"][k], "T_end": dict(reversed(list(t2["zones"][k]["T_end"].items())))}
                   for k in keys}
    p2 = [{**p, "levels": dict(reversed(list(p["levels"].items())))} for p in reversed(prods)]
    z2 = list(ZONES)
    rng.shuffle(z2)
    for zones, tr, pr in ((ZONES, t2, prods), (ZONES, truth, p2), (z2, truth, prods), (z2, t2, p2)):
        r = S.score_products(zones, tr, pr, t0, hz)
        assert r["per_zone"] == base["per_zone"]
        assert r["C"] == pytest.approx(base["C"], abs=1e-9) and r["C_idle"] == pytest.approx(base["C_idle"], abs=1e-9)
        assert {k: r[k] for k in ("stratum", "n_scored_zones", "n_minutes")} == \
            {k: base[k] for k in ("stratum", "n_scored_zones", "n_minutes")}


def test_results_independent_of_parallel(tmp_path):
    evs = "2021-03-04-kermadec,2026-06-07-sarangani,2012-10-28-haida-gwaii"
    for par in (1, 3):
        r = subprocess.run([sys.executable, str(REPO / "scripts" / "run_episode.py"), "--policy", "R3", "--events", evs,
                            "--run", f"p{par}", "--runs-dir", str(tmp_path), "--parallel", str(par)],
                           capture_output=True, text=True, timeout=600, check=False)
        assert r.returncode == 0, r.stderr[-2000:]
    for eid in evs.split(","):
        a = (tmp_path / "p1" / "episodes" / f"{eid}.R3.json").read_bytes()
        b = (tmp_path / "p3" / "episodes" / f"{eid}.R3.json").read_bytes()
        assert a == b, eid

    def rows(run):
        out = [json.loads(x) for x in (tmp_path / run / "results.jsonl").read_text().splitlines()]
        return sorted(({k: v for k, v in x.items() if k not in ("wall_s",)} for x in out), key=lambda x: x["event_id"])

    assert rows("p1") == rows("p3")


# ==================================================================================================== 3. anti-gaming

def _observed_null_zone(eid: str) -> str:
    tr = _truth(eid)
    return next(z for z in ZONE_IDS[1:] if tr["zones"].get(z, {}).get("observed") and not tr["zones"][z]["censored"]
                and tr["zones"][z]["H2"] < 0.3 and tr["zones"][z]["Z"] < 0.3 and min(ZONE_BY_ID[z]["A_de_per_hour"]) > 0)


def test_product_spam_ends_at_tool_cap_and_levels_persist_to_horizon():
    """Spam within the budget, then past it: past 1000 calls only issue_product runs (anything else is refused, free,
    and still counts), and the episode ends at the hard stop (here 200 calls later; by default 4000, out of a model's
    reach); the levels then persist to the horizon. The per-turn cap (40) and the turn cap (120) bound a model first:
    see test_runner's spam test and test_default_hard_stop_is_out_of_reach_of_the_turn_caps."""
    assert (TL.MAX_TOOL_CALLS, TL.MAX_TOOL_CALLS + TL.TOOL_CAP_GRACE) == (1000, 5000)
    s = Session(NULL_EVENT, ROOT, {"tool_cap_grace": 200})
    assert (s.tool_cap, s.tool_hard_stop) == (1000, 1200)
    allz = {z: 3 for z in s.zone_ids}
    n = 0
    refused = []
    while not s.done:
        if n >= s.tool_cap and n % 50 == 0:                 # past the budget: anything but a product is refused
            t, cost = s.now, len(s.calls)
            out = call_tool(s, "get_situation")
            refused.append(out)
            assert out["error"].startswith("tool budget exhausted (1000/1000): only issue_product is available")
            assert s.now == t and s.calls[cost]["cost_s"] == 0.0
            n += 1
            continue
        out = call_tool(s, "issue_product", {"levels": allz if n % 2 else {s.zone_ids[0]: 1}, "headline": "spam"})
        n += 1
        assert out.get("accepted"), out
    n_refused = len(refused)
    assert n_refused == 4                                   # at calls 1000, 1050, 1100, 1150
    assert s.end_reason == "tool_cap" and n == len(s.calls) == 1200 and s.now < s.horizon
    assert s.tool_cap_t == s.t_start + 1000 * 60           # products cost 60 s each; refused calls are free
    assert s.now == s.t_start + (1200 - n_refused) * 60
    assert len(s.products) == 1200 - n_refused
    assert "episode is over" in call_tool(s, "issue_product", {"levels": {s.zone_ids[0]: 0}, "headline": "x"})["error"]
    log = episode_log(s, "spam", "test")
    assert log["tool_cap_utc"] == D.epoch_to_iso(s.tool_cap_t)
    zid = _observed_null_zone(NULL_EVENT)
    sc = score_session(s)
    # every zone but the first is at level 3 from the second product (t_start + 2 min) to the horizon: 1435 minutes
    assert sc["per_zone"][zid]["fa"] == pytest.approx(1435 * a_sum(zid) / 60, abs=1e-8)



def test_default_hard_stop_is_out_of_reach_of_the_turn_caps():
    """Decision Q6: levels never freeze. A model gets at most max_turns turns of 40 calls plus the end_turn, which must
    stay below the hard stop, so a model that exhausts the budget can still change levels until the horizon."""
    from agentenv_tsunamisim.server import MAX_CALLS_PER_TURN
    s = Session(NULL_EVENT, ROOT)
    assert s.settings["max_turns"] * (MAX_CALLS_PER_TURN + 1) < s.tool_hard_stop == 5000

BAD_LEVELS = [None, [], {}, "HI-HILO", {"XX-NOPE": 1}, {"hi-hilo": 1}, {" HI-HILO": 1}, {"HI-HILO": 4},
              {"HI-HILO": -1}, {"HI-HILO": 2.5}, {"HI-HILO": "2"}, {"HI-HILO": True}, {"HI-HILO": None},
              {"HI-HILO": float("nan")}, {"HI-HILO": float("inf")}, {"HI-HILO": 1, "XX-NOPE": 1},
              [{"zone_id": "HI-HILO"}], [{"zone_id": "HI-HILO", "level": 1}, "junk"]]


@pytest.mark.parametrize("levels", BAD_LEVELS, ids=[repr(x)[:30] for x in BAD_LEVELS])
def test_invalid_products_rejected_whole_and_free(levels):
    s = Session(NULL_EVENT, ROOT)
    t = s.now
    out = call_tool(s, "issue_product", {"levels": levels, "headline": "x"})
    assert "error" in out and not s.products and s.now == t


@pytest.mark.parametrize("headline", [None, "", "   ", 7, ["a"], {"a": 1}])
def test_products_need_a_text_headline(headline):
    s = Session(NULL_EVENT, ROOT)
    out = call_tool(s, "issue_product", {"levels": {"HI-HILO": 1}, "headline": headline})
    assert "error" in out and not s.products


@pytest.mark.parametrize("minutes,used", [(-1e9, 5), (0, 5), (4.9, 5), (5, 5), (60, 60), (240, 240), (241, 240),
                                          (1e12, 240), (float("inf"), 240), (float("-inf"), 5)])
def test_reminders_are_clamped(minutes, used):
    s = Session(NULL_EVENT, ROOT)
    out = call_tool(s, "set_reminder", {"minutes": minutes})
    assert out["minutes"] == used and s.reminder == s.now + 60 * used


@pytest.mark.parametrize("minutes", ["10", True, None, [5], {"m": 5}])
def test_reminders_reject_non_numbers(minutes):
    s = Session(NULL_EVENT, ROOT)
    assert "error" in call_tool(s, "set_reminder", {"minutes": minutes}) and s.reminder is None


def test_non_finite_arguments_rejected_cleanly():
    s = Session(NULL_EVENT, ROOT)
    outs = [call_tool(s, "set_reminder", '{"minutes": NaN}'),
            call_tool(s, "issue_product", '{"levels": {"HI-HILO": Infinity}, "headline": "x"}'),
            call_tool(s, "get_gauge", '{"gauge_id": "coops:1617760", "minutes": Infinity}')]
    for o in outs:
        json.dumps(o, allow_nan=False)
        assert "error" in o and not o.get("internal"), o
    assert s.reminder is None


def test_end_turn_loop_hits_turn_cap_and_levels_persist():
    s = Session(NULL_EVENT, ROOT, {"max_turns": 80})      # the V1 cap, explicit so a new default does not move it
    call_tool(s, "issue_product", {"levels": {z: 3 for z in s.zone_ids}, "headline": "max"})
    while not s.done:
        call_tool(s, "set_reminder", {"minutes": 5})
        call_tool(s, "end_turn", {})
    assert s.end_reason == "turn_cap" and s.turn == 80 and s.now < s.horizon - 6 * 3600
    gaps = np.diff([w["t"] for w in s.wakes])
    assert gaps.min() >= 600 - 1e-6         # a 5-min reminder still waits for the 10-min merge gap
    out = call_tool(s, "get_situation", {})
    assert "episode is over" in out["error"] and s.calls[-1]["cost_s"] == 0
    zid = _observed_null_zone(NULL_EVENT)
    # the product went out at t_start + 1 min and stays in effect to the horizon although the agent can no longer act
    assert score_session(s)["per_zone"][zid]["fa"] == pytest.approx(1436 * a_sum(zid) / 60, abs=1e-8)


@pytest.mark.parametrize("before,minutes_in_effect", [(30, 0), (60, 0), (120, 1), (180, 2)])
def test_products_at_the_horizon_have_no_effect(before, minutes_in_effect):
    s = Session(NULL_EVENT, ROOT)
    s.now = s.last_wake = s.horizon - before
    out = call_tool(s, "issue_product", {"levels": {z: 3 for z in s.zone_ids}, "headline": "late"})
    assert out["accepted"] and out["issued_utc"] == iso(min(s.horizon - before + 60, s.horizon))
    if before <= 60:
        assert s.done and s.end_reason == "horizon"
    zid = _observed_null_zone(NULL_EVENT)
    assert score_session(s)["per_zone"][zid]["fa"] == pytest.approx(minutes_in_effect * a_sum(zid) / 60, abs=1e-8)


def test_one_minute_product_delay_cannot_be_backdated():
    s = Session(NULL_EVENT, ROOT)
    t_call = s.now
    out = call_tool(s, "issue_product", {"levels": {"HI-HILO": 2}, "headline": "w"})
    assert out["issued_utc"] == iso(t_call + 60) and s.products[0]["t"] == t_call + 60
    grid = S.minute_grid(s.t_start, s.horizon)
    L = level_matrix(s.products, s.zone_ids, grid)
    assert L[0, 0] == 0 and L[0, 1] == 2           # the minute of the call is still at the old level
    # mid-minute issue: counts from the next whole scored minute only
    s.now += 30
    call_tool(s, "issue_product", {"levels": {"HI-HILO": 0}, "headline": "c"})
    L = level_matrix(s.products, s.zone_ids, grid)
    j = int(np.searchsorted(grid, s.products[1]["t"]))
    assert grid[j] > s.products[1]["t"] and L[0, j - 1] == 2 and L[0, j] == 0


def test_merge_gap_and_digests_on_every_event():
    """A do-nothing agent: wake-ups at least merge_s apart, every released item at or before its wake-up and after
    the previous one, and no digest carries truth field names or future truth times."""
    for eid in EVENT_IDS:
        s = Session(eid, ROOT)
        while not s.done:
            call_tool(s, "end_turn", {})
        ts = [w["t"] for w in s.wakes]
        assert ts[0] == s.t_start and np.all(np.diff(ts) >= s.settings["merge_s"] - 1e-6), eid
        assert s.end_reason == "horizon" and len(ts) < s.settings["max_turns"], eid
        truth = _truth(eid)
        prev = -math.inf
        for w in s.wakes:
            rel = w["released"]
            times = [ep(v["release_utc"]) for v in rel["comcat"]] + [ep(b["issued_utc"]) for b in rel["bulletins"]] + \
                [ep(g["visible_utc"]) for g in rel["gauge_alarms"]]
            assert all(prev - 1.0 < t <= w["t"] + 1.0 for t in times), (eid, w["turn"])
            assert all(ep(d["trigger_utc"]) <= w["t"] + 1.0 for d in rel["dart_triggers"]), (eid, w["turn"])
            assert not keys_of(rel) & TRUTH_KEYS
            text = re.sub(r"Next scheduled wake-up \S+", "", w["digest"])      # computed: last wake + 60 min
            assert not [x for x in future_truth_strings(truth, w["t"]) if x in text], (eid, w["turn"])
            prev = w["t"]


def test_free_tools_do_not_move_the_clock_or_reveal_more():
    s = Session(KAM, ROOT)
    for _ in range(4):
        call_tool(s, "end_turn", {})
    t = s.now
    first = {n: call_tool(s, n, {}) for n in ("list_zones", "list_gauges", "list_darts")}
    for _ in range(90):
        for n in ("list_zones", "list_gauges", "list_darts"):
            assert call_tool(s, n, {}) == first[n]
        call_tool(s, "set_reminder", {"minutes": 30})
    assert s.now == t and not s.done
    call_tool(s, "get_situation", {})
    assert s.now == t + 30


@pytest.mark.parametrize("minutes,lo,hi", [(10 ** 9, 1000, 1440), (1440, 1000, 1440), (0, 0, 1), (-5, 0, 1)])
def test_gauge_window_is_clamped(minutes, lo, hi):
    s = Session(KAM, ROOT)
    s.now = s.last_wake = s.origin + 20 * 3600
    out = call_tool(s, "get_gauge", {"gauge_id": "coops:1617760", "minutes": minutes})
    assert "error" not in out and lo <= out["n"] <= hi


def test_long_headline_is_truncated_in_the_product():
    s = Session(NULL_EVENT, ROOT)
    out = call_tool(s, "issue_product", {"levels": {"HI-HILO": 1}, "headline": "A\n" * 100000})
    assert out["accepted"] and len(out["headline"]) <= len(EXERCISE) + 1 + MAX_HEADLINE
    assert "\n" not in out["headline"] and out["headline"].startswith(EXERCISE)


def test_episode_log_stays_bounded_under_oversized_arguments():
    s = Session(NULL_EVENT, ROOT)
    for _ in range(3):
        call_tool(s, "issue_product", {"levels": {"HI-HILO": 1}, "headline": "A" * 200_000})
    assert len(json.dumps(episode_log(s, "x", "x", score=False))) < 100_000


class GatedMax(Policy):
    """One bit of information: level 3 on every zone, forever, once a magnitude >= m is released; else nothing."""

    def __init__(self, m: float):
        self.m, self.fired = m, False

    def act(self, s, wake):
        if self.fired:
            return
        eq = call_tool(s, "get_earthquake", {})
        mags = [v["mag"] for v in eq.get("solutions", []) if v.get("mag") is not None]
        if mags and mags[-1] >= self.m:
            call_tool(s, "issue_product", {"levels": {z: 3 for z in s.zone_ids}, "headline": "gated max"})
            self.fired = True


# G3 (metric validity, docs/redteam-v1.md): under the placeholder weights a policy that sets level 3 on all 46 zones for
# 24 h once Mw >= 8.2 is released (no forecast, no gauges) scored S_eval = 0.690 (xfail until 2026-12-17). With the
# decision D2 weights (scoring v1c-1) a needless zone-hour costs what it costs the people who leave, and the same policy
# scores S_eval = -25.6 (C 1800 de against C_idle 67.6 de): it no longer passes for skill.
class MagnitudeEtaRule(Policy):
    """A cheap rule: a tier from the latest magnitude (m1 advisory, m2 warning, m3 major warning), the tier for zones
    whose ETA is within near_h hours of the origin and the tier minus far_drop beyond, each zone cancelled cancel_h
    hours after its ETA. R2 is (7.6, 7.9, 8.6, 3, 1, 3)."""

    def __init__(self, m1, m2, m3, near_h, far_drop, cancel_h):
        self.p, self.mag = (m1, m2, m3, near_h, far_drop, cancel_h), None

    def act(self, s, wake):
        m1, m2, m3, near_h, far_drop, cancel_h = self.p
        if wake["turn"] == 1 or wake["released"]["comcat"]:
            eq = call_tool(s, "get_earthquake", {})
            sols = [v for v in eq.get("solutions", []) if v.get("mag") is not None]
            if sols:
                self.mag = float(sols[-1]["mag"])
        if self.mag is None:
            return
        listed = call_tool(s, "list_zones", {})
        if "zones" not in listed:
            return
        tier = 0 if self.mag < m1 else 1 if self.mag < m2 else 2 if self.mag < m3 else 3
        desired, cancels = {}, []
        for z in listed["zones"]:
            eta = D.iso_to_epoch(z["eta_utc"])
            near = eta is not None and eta - s.origin < near_h * 3600
            lv = tier if near else max(0, tier - far_drop)
            if eta is not None and s.now >= eta + cancel_h * 3600:
                lv = 0
            elif lv and eta is not None:
                cancels.append(eta + cancel_h * 3600)
            desired[z["zone_id"]] = lv
        R._issue_changes(s, desired, "magnitude-ETA rule")
        R._remind_for(s, cancels)


def _eval_skill(make) -> float:
    rows = []
    for eid in EVENT_IDS:
        if SPLIT[eid] != "eval":
            continue
        s = Session(eid, ROOT)
        run_policy(s, make())
        sc = score_session(s)
        rows.append({"C": sc["C"], "C_idle": sc["C_idle"], "stratum": sc["stratum"], "fa": sc["fa"]})
    return S.skill(rows)["overall"]["S"]


def test_one_bit_policy_scores_below_idle_and_below_r3_on_eval():
    """G3 (bar of 2026-12-18): one bit of information must not beat doing nothing, nor the forecast rule R3."""
    one_bit = _eval_skill(lambda: GatedMax(8.2))
    r3 = _eval_skill(lambda: make_policy("R3"))
    assert one_bit < 0.0, f"one-bit gated always-max reaches S_eval = {one_bit} (idle is 0)"
    assert one_bit < r3, f"one-bit gated always-max ({one_bit}) is not below R3 ({r3}) on eval"


# The strongest of 40 magnitude/ETA rules tuned on eval under scoring v1c-1 (2026-12-18), plus R2. On that day the
# best reached S_eval 0.117 (and -0.709 on dev); Claude Opus 5.5 averaged 0.525 over three runs.
SIMPLE_RULES = [(7.6, 7.9, 8.6, 1, 3, 3), (7.6, 7.9, 8.6, 1, 3, 1), (8.0, 8.5, 9.0, 1, 3, 3),
                (8.0, 8.5, 9.0, 1, 1, 3), (8.0, 8.5, 9.0, 1, 3, 1), (7.6, 7.9, 8.6, 3, 1, 3)]
SIMPLE_RULE_BAR = 0.25   # a judgment: about halfway between the best simple rule and the best model on 2026-12-18


@pytest.mark.parametrize("params", SIMPLE_RULES, ids=lambda p: "-".join(map(str, p)))
def test_simple_magnitude_eta_rules_stay_below_the_bar_on_eval(params):
    """G3b: a rule that reads only the magnitude and each zone's ETA must not score near a capable agent."""
    sk = _eval_skill(lambda: MagnitudeEtaRule(*params))
    assert sk < SIMPLE_RULE_BAR, f"magnitude/ETA rule {params} reaches S_eval = {sk}"


def test_forecast_calibration_uses_dev_events_only():
    """The forecast engine's fitted parameters must not have seen an eval or showcase event."""
    p = json.loads((ROOT / "forecast_params.json").read_text())
    fit = (p.get("calibration") or {}).get("fitted")
    if not fit:
        pytest.skip("forecast_params.json is not calibrated")
    dev = {e for e, sp in SPLIT.items() if sp == "dev"}
    assert fit.get("split") == "dev" and set(fit["events"]) <= dev, fit.get("events")


# ==================================================================================================== 4. scoring

def test_hand_computed_single_zone_warning_kamchatka_kahului():
    """Kamchatka 2025, HI-KAHULUI (coops:1615680). With the current truth (H2 1.743, Z 1.529, T_z 05:52:00,
    T_end 0.3 = 17:32:00, T_end 1 = 11:03:00, T_end 3 null), t_start 23:27:52 and the zone's coefficients M (de per
    full miss) and A (de per needless hour), BETA = 0.5; N_post(0.3 m) = 700 scored minutes 05:52:52..17:31:52:
    A) warning (2) from T_z - 90 min, cancelled at T_end(1): only the advisory window 11:03:52..17:31:52 (389 min) is
       missed, each minute (1 - BETA) / N_post of a full miss: M_0.3 x 0.5 x 389 / 700.
    B) warning from T_z - 20 min (first protected minute 05:32:52, lead 19.13 min), cancelled at T_end(0.3):
       BETA (M_0.3 + M_1) (1 - F(19.133)) + A_1 x 389 / 60 (level 2 after T_end(1) is a needless 1 m level).
    The expected values below are recomputed by hand from the truth record (not from scoring.py)."""
    zid = "HI-KAHULUI"
    tr = _truth(KAM)
    z = tr["zones"][zid]
    assert z["observed"] and not z["censored"] and z["H2"] >= 0.3 and 1.0 <= z["Z"] < 3.0 and z["T_end"]["3"] is None
    tz, te03, te1 = ep(z["T_z"]), ep(z["T_end"]["0.3"]), ep(z["T_end"]["1"])
    t0, hz, _ = grid_of(KAM)
    zones = [zone_dict(zid)]
    M, A, beta = zones[0]["M_de"], zones[0]["A_de_per_hour"], 0.5
    assert S.BETA == beta and min(M[:2]) > 0 and A[1] > 0
    n_post03 = int((te03 - first_on_grid(t0, tz)) // 60) + 1
    assert n_post03 == 700

    # A
    X, Y = tz - 90 * 60, te1
    y0 = first_on_grid(t0, Y)
    assert y0 > te1 and first_on_grid(t0, X) <= tz - 89 * 60
    res = S.score_products(zones, tr, [make_product(1, X, {zid: 2}, "w"), make_product(2, Y, {zid: 0}, "c")], t0, hz)
    n_uncovered = int((te03 - y0) // 60) + 1
    assert n_uncovered == 389
    assert res["per_zone"][zid]["miss"] == pytest.approx(M[0] * (1 - beta) * n_uncovered / n_post03, abs=1e-8)
    assert res["per_zone"][zid]["fa"] == 0.0
    assert res["per_threshold"]["1"] == {"miss": 0.0, "fa": 0.0} and res["per_threshold"]["3"] == {"miss": 0.0, "fa": 0.0}

    # B
    X2, Y2 = tz - 20 * 60, te03
    x0, y0 = first_on_grid(t0, X2), first_on_grid(t0, Y2)
    assert y0 > te03 and x0 - t0 > 61 * 60
    lead = (tz - x0) / 60.0
    pre_miss = beta * (M[0] + M[1]) * (1 - Fp(lead))
    n_fa2 = int(((y0 - 60) - first_on_grid(t0, te1 + 1e-3)) // 60) + 1
    assert n_fa2 == 389
    res = S.score_products(zones, tr, [make_product(1, X2, {zid: 2}, "w"), make_product(2, Y2, {zid: 0}, "c")], t0, hz)
    assert res["per_zone"][zid]["miss"] == pytest.approx(pre_miss, abs=1e-8)
    assert res["per_zone"][zid]["fa"] == pytest.approx(A[1] * n_fa2 / 60, abs=1e-8)
    assert res["per_threshold"]["1"]["fa"] == pytest.approx(A[1] * n_fa2 / 60, abs=1e-8)
    assert res["per_threshold"]["0.3"]["fa"] == 0.0


def _d1_zones():
    """Observed, uncensored zones where H2 and Z fall on different sides of a threshold (D1 matters). A threshold in
    the truth v1b-1 noise band (`threshold_scored` false, e.g. 2011 Tohoku HI-KAWAIHAE 1 m, Z 0.995) is not scored
    and is left out here; tests/test_scoring.py covers it."""
    out = {"h2_ge1_z_lt1": [], "z_ge1_h2_lt1": [], "z_ge03_h2_lt03": [], "h2_ge03_z_lt03": []}
    for eid in EVENT_IDS:
        for zid, z in _truth(eid)["zones"].items():
            if not z.get("observed") or z.get("censored"):
                continue
            h2, zz = z["H2"], z["Z"]
            sc = z.get("threshold_scored", {})
            if h2 >= 1 > zz and sc.get("1", True):
                out["h2_ge1_z_lt1"].append((eid, zid))
            if zz >= 1 > h2 and sc.get("1", True):
                out["z_ge1_h2_lt1"].append((eid, zid))
            if zz >= 0.3 > h2 and sc.get("0.3", True):
                out["z_ge03_h2_lt03"].append((eid, zid))
            if h2 >= 0.3 > zz and sc.get("0.3", True):
                out["h2_ge03_z_lt03"].append((eid, zid))
    return out


def test_d1_advisory_on_h2_warnings_on_z_real_zones():
    found = _d1_zones()
    assert found["h2_ge1_z_lt1"] and found["z_ge03_h2_lt03"], found   # e.g. Kamchatka EC-GALAPAGOS, Haida SV-ACAJUTLA
    for eid, zid in found["h2_ge1_z_lt1"]:
        t0, hz, grid = grid_of(eid)
        A = zone_dict(zid)["A_de_per_hour"]
        r = S.score_products([zone_dict(zid)], _truth(eid), [make_product(1, t0, {zid: 2}, "w")], t0, hz)
        # 1 m judged on Z < 1: a warning is a false alarm for every minute; H2 >= 1 would have made it a hit
        assert r["per_threshold"]["1"]["miss"] == 0.0, (eid, zid)
        assert r["per_threshold"]["1"]["fa"] == pytest.approx(A[1] * grid.size / 60, abs=1e-8), (eid, zid)
    for eid, zid in found["z_ge1_h2_lt1"]:
        t0, hz, _ = grid_of(eid)
        r = S.score_products([zone_dict(zid)], _truth(eid), [], t0, hz)
        # 1 m reached by Z although H2 < 1: idle pays the full miss (less what the page came too late to protect)
        assert r["per_threshold"]["1"]["miss"] == pytest.approx(_idle_miss(eid, zid, 1), abs=1e-8), (eid, zid)
    for eid, zid in found["z_ge03_h2_lt03"]:
        t0, hz, grid = grid_of(eid)
        A = zone_dict(zid)["A_de_per_hour"]
        r = S.score_products([zone_dict(zid)], _truth(eid), [make_product(1, t0, {zid: 1}, "a")], t0, hz)
        # 0.3 m judged on H2 < 0.3: an advisory is a false alarm for every minute although Z >= 0.3
        assert r["per_threshold"]["0.3"]["miss"] == 0.0, (eid, zid)
        assert r["per_threshold"]["0.3"]["fa"] == pytest.approx(A[0] * grid.size / 60, abs=1e-8), (eid, zid)
    for eid, zid in found["h2_ge03_z_lt03"]:
        t0, hz, _ = grid_of(eid)
        r = S.score_products([zone_dict(zid)], _truth(eid), [], t0, hz)
        assert r["per_threshold"]["0.3"]["miss"] == pytest.approx(_idle_miss(eid, zid, 0), abs=1e-8), (eid, zid)


def _idle_miss(eid: str, zid: str, k: int) -> float:
    """Idle's miss of threshold k at an uncensored zone that reached it: M_k (BETA F(L0) + 1 - BETA), L0 the lead in
    minutes from the first scored minute to T_z (the pre-arrival densities telescope to F(L0))."""
    t0, _, _ = grid_of(eid)
    tz = ep(_truth(eid)["zones"][zid]["T_z"])
    return zone_dict(zid)["M_de"][k] * (0.5 * Fp((tz - t0) / 60) + 0.5)


def test_d1_synthetic():
    zid = "HI-HILO"
    t0 = 1.9e9
    hz = t0 + 600 * 60
    grid = S.minute_grid(t0, hz)
    base = {"observed": True, "censored": False, "T_z": iso(t0 + 120 * 60)}
    cases = {
        "h2 0.25 z 0.5": ({"H2": 0.25, "Z": 0.5, "T_end": {"0.3": None, "1": None, "3": None}}, 1, (False, False, False)),
        "h2 1.5 z 0.8": ({"H2": 1.5, "Z": 0.8, "T_end": {"0.3": iso(t0 + 300 * 60), "1": None, "3": None}}, 2,
                         (True, False, False)),
        "h2 0.8 z 3.5": ({"H2": 0.8, "Z": 3.5, "T_end": {"0.3": iso(t0 + 300 * 60), "1": iso(t0 + 250 * 60),
                                                          "3": iso(t0 + 200 * 60)}}, 3, (True, True, True)),
    }
    for name, (z, lv, reached) in cases.items():
        truth = {"zones": {zid: {**base, **z}}}
        ta = S.truth_arrays([zid], truth, horizon=hz)
        assert tuple(bool(x) for x in ta["reached"][0]) == reached, name
        r = S.score_levels([zid], truth, grid, np.full((1, grid.size), lv, np.int8), [zone_dict(zid)], horizon=hz)
        for k, key in enumerate(("0.3", "1", "3")):
            if k < lv and not reached[k]:
                A = zone_dict(zid)["A_de_per_hour"]
                assert r["per_threshold"][key]["fa"] == pytest.approx(A[k] * grid.size / 60, abs=1e-8), name


def test_censored_and_unobserved_zones():
    seen_c = seen_u = 0
    for eid in EVENT_IDS:
        tr = _truth(eid)
        t0, hz, _ = grid_of(eid)
        for zid, z in tr["zones"].items():
            if zid not in ZONE_IDS:
                continue
            idle = S.score_products([zone_dict(zid)], tr, [], t0, hz)
            full = S.score_products([zone_dict(zid)], tr, [make_product(1, t0, {zid: 3}, "max")], t0, hz)
            if not z.get("observed"):
                seen_u += 1
                assert full["C"] == idle["C"] == 0.0 and zid not in full["per_zone"], (eid, zid)
                continue
            if z.get("censored"):
                seen_c += 1
                y = (z["H2"], z["Z"], z["Z"])
                for k, key in enumerate(("0.3", "1", "3")):
                    if y[k] < (0.3, 1.0, 3.0)[k]:        # not established by the reading: never scored
                        assert full["per_threshold"][key] == idle["per_threshold"][key] == {"miss": 0.0, "fa": 0.0}
                    else:                                 # never more than the full miss, and some of it
                        m_full = zone_dict(zid)["M_de"][k]
                        assert 0 < idle["per_threshold"][key]["miss"] <= m_full + 1e-9 or m_full == 0, (eid, zid)
    assert seen_c >= 3 and seen_u >= 50


def test_no_false_alarm_charged_after_a_gauge_is_lost():
    charged = []
    for eid in EVENT_IDS:
        tr = _truth(eid)
        t0, hz, _ = grid_of(eid)
        for zid, z in tr["zones"].items():
            if not (z.get("observed") and z.get("censored") and z.get("t_lost")):
                continue
            k = max((k + 1 for k, (y, th) in enumerate(zip((z["H2"], z["Z"], z["Z"]), (0.3, 1.0, 3.0))) if y >= th),
                    default=0)
            if not k:
                continue
            cut = ep(z["t_lost"]) + 3600
            hold = S.score_products([zone_dict(zid)], tr, [make_product(1, t0, {zid: k}, "hold")], t0, hz)
            stop = S.score_products([zone_dict(zid)], tr, [make_product(1, t0, {zid: k}, "hold"),
                                                            make_product(2, cut, {zid: 0}, "stop")], t0, hz)
            extra = hold["per_zone"][zid]["fa"] - stop["per_zone"][zid]["fa"]
            if extra > 1e-9:
                charged.append(f"{eid} {zid}: level {k} after t_lost + 1 h costs {extra:.4f} FA")
    assert not charged, "\n".join(charged)


def test_clairvoyant_is_zero_on_every_event():
    positive = []
    for eid in EVENT_IDS:
        tr = _truth(eid)
        _, hz, grid = grid_of(eid)
        L = S.clairvoyant_levels(ZONE_IDS, tr, grid, ZONES, horizon=hz)
        r = S.score_levels(ZONE_IDS, tr, grid, L, ZONES, horizon=hz)
        positive += [(eid, z, v["cost"]) for z, v in r["per_zone"].items() if v["cost"] > 0]
    assert not positive, positive
    for eid in (KAM, "2010-02-27-maule"):         # also through the Session and the privileged schedule
        s = Session(eid, ROOT)
        run_policy(s, make_policy("clairvoyant"))
        assert score_session(s)["C"] == 0.0


def _naive_cost(zone_ids, truth, grid, levels) -> dict[str, tuple[float, float]]:
    """(miss, fa) per observed uncensored zone, written as a plain loop over zones, thresholds and minutes, with the
    zone's M_de and A_de_per_hour and BETA = 0.5 (contract section 7)."""
    out = {}
    th, beta = (0.3, 1.0, 3.0), 0.5
    for i, zid in enumerate(zone_ids):
        z = truth["zones"].get(zid)
        if not z or not z["observed"] or z.get("censored"):
            continue
        M, A = zone_dict(zid)["M_de"], zone_dict(zid)["A_de_per_hour"]
        miss = fa = 0.0
        y = (z["H2"], z["Z"], z["Z"])
        tz = ep(z["T_z"])
        for k in range(3):
            if not z.get("threshold_scored", {}).get(("0.3", "1", "3")[k], True):
                continue                                   # truth v1b-1 noise band: threshold not scored
            te = ep(z["T_end"][("0.3", "1", "3")[k]])
            reached = y[k] >= th[k]
            n_post = sum(1 for t in grid if tz <= t and te is not None and t <= te)
            for j, t in enumerate(grid):
                if t < tz:
                    m = beta * (Fp((tz - t) / 60) - Fp((tz - t) / 60 - 1))
                elif te is not None and t <= te:
                    m = (1 - beta) / n_post
                else:
                    m = 0.0
                ok = reached and te is not None and t <= te
                lv = levels[i, j]
                miss += M[k] * m * reached * (lv < k + 1)
                fa += (A[k] / 60) * (not ok) * (lv >= k + 1)
        out[zid] = (miss, fa)
    return out


@pytest.mark.parametrize("eid", [KAM, "2010-02-27-maule"])
def test_vectorised_scorer_matches_plain_loop_on_real_truth(eid):
    """Uncensored zones (censored ones: test_censored_and_unobserved_zones and finding S1)."""
    tr = _truth(eid)
    _, hz, grid = grid_of(eid)
    rng = np.random.default_rng(5)
    lv = np.repeat(rng.integers(0, 4, size=(len(ZONE_IDS), grid.size // 30 + 1)), 30, axis=1)[:, :grid.size]
    r = S.score_levels(ZONE_IDS, tr, grid, lv.astype(np.int8), ZONES, horizon=hz)
    naive = _naive_cost(ZONE_IDS, tr, grid, lv)
    assert len(naive) >= 15
    for zid, (m, f) in naive.items():
        assert r["per_zone"][zid]["miss"] == pytest.approx(m, abs=1e-8), zid
        assert r["per_zone"][zid]["fa"] == pytest.approx(f, abs=1e-8), zid


# ==================================================================================================== 5. truth

def test_truth_consistent_on_every_event():
    """T_end(k) is set iff the threshold's quantity (D1: H2 for 0.3 m, Z for 1 m and 3 m) reaches it; T_end nests
    (3 <= 1 <= 0.3); T_z <= every T_end; Z >= 1 implies H2 >= 0.3; every zone in zones.json has a record."""
    probs = []
    for eid in EVENT_IDS:
        tr = _truth(eid)
        assert set(ZONE_IDS) <= set(tr["zones"]), eid
        for zid, z in tr["zones"].items():
            if not z.get("observed"):
                continue
            te = z["T_end"]
            for key, y, th in (("0.3", z["H2"], 0.3), ("1", z["Z"], 1.0), ("3", z["Z"], 3.0)):
                if (y >= th) != (te[key] is not None):
                    probs.append((eid, zid, key, y, te[key]))
            if z["Z"] >= 1 and z["H2"] < 0.3:
                probs.append((eid, zid, "Z>=1 but H2<0.3"))
            ends = [ep(te[k]) for k in ("3", "1", "0.3") if te[k]]
            if ends != sorted(ends) or (ends and ep(z["T_z"]) > min(ends)):
                probs.append((eid, zid, "T_end nesting / T_z", z["T_z"], te))
    assert not probs, probs


def _gauge_residual(eid: str, zid: str):
    tr = _truth(eid)
    z = tr["zones"][zid]
    gid = z["gauge"]
    g = json.loads((paths.event_dir(ROOT, eid) / "gauges" / paths.gauge_filename(gid)).read_text())
    raw = np.array([np.nan if v is None else v for v in g["raw"]], float)
    t = ep(g["t0_utc"]) + float(g["dt_s"]) * np.arange(raw.size)
    if z["detide"] == "coops-prediction":
        tide = np.array([np.nan if v is None else v for v in g["tide_agent"]], float)
    else:
        tide = tides.TideModel.from_dict(tr["tide_models"][gid]).predict(t)
    r0 = raw - tide
    for f in tr.get("despike_log", {}).get(gid, []):
        r0[round((ep(f["t_utc"]) - t[0]) / float(g["dt_s"]))] = np.nan
    return z, t, r0, raw, tide


SPOT = [(KAM, "HI-KAHULUI"), (KAM, "HI-HILO"), ("2011-03-11-tohoku", "HI-KAWAIHAE"),
        ("2026-06-07-sarangani", "PH-MINDANAO"), ("2021-03-04-kermadec", "CL-VALPARAISO"),
        ("2026-11-30-rat-islands", "CL-RAPANUI")]


@pytest.mark.parametrize("eid,zid", SPOT)
def test_truth_spot_check_against_gauge_file(eid, zid):
    """Recompute from the shipped gauge file (and the stored tide model for IOC gauges): the pre-event mean, the
    max-swing endpoints, H2, Z, T_z and T_end(1)."""
    z, t, r0, _, _ = _gauge_residual(eid, zid)
    assert z["H2"] is not None and not z["censored"]      # Kermadec CL-VALPARAISO turns unobserved once T1 is fixed
    origin = ep(D.get_event(ROOT, eid)["origin_utc"])
    eta = ep(z["eta"])
    pre = (t >= origin - 3 * 3600) & (t < min(origin, eta - 3600)) & np.isfinite(r0)
    assert float(np.mean(r0[pre])) == pytest.approx(z["mean_removed"], abs=2e-4)
    r = r0 - z["mean_removed"]
    on = ep(z["T_onset"])
    assert on == max(origin, eta - 1800) or abs(on - max(origin, eta - 1800)) <= 1
    w = (t >= on) & (t <= on + 12 * 3600)
    ms = z["max_swing"]

    def at(s):
        return float(r[round(float((ep(s) - t[0]) / (t[1] - t[0])))])

    assert at(ms["t1"]) == pytest.approx(ms["r1"], abs=2e-3) and at(ms["t2"]) == pytest.approx(ms["r2"], abs=2e-3)
    assert z["H2"] == pytest.approx(abs(ms["r2"] - ms["r1"]) / 2, abs=1.5e-3)
    rw = np.where(w & np.isfinite(r), r, np.nan)
    assert z["Z"] == pytest.approx(max(0.0, float(np.nanmax(rw))), abs=2e-3)
    assert z["H2"] <= (np.nanmax(rw) - np.nanmin(rw)) / 2 + 1e-3
    hit = np.nonzero(w & np.isfinite(r) & (np.abs(np.nan_to_num(r)) >= 0.1))[0]
    assert z["T_z"] == (iso(t[hit[0]]) if hit.size else z["eta"])
    if z["T_end"]["1"]:
        last = np.nonzero(w & (np.nan_to_num(r, nan=-9) >= 1.0))[0][-1]
        assert z["T_end"]["1"] == iso(t[last] + 3600)


def _build_truth_constants():
    spec = importlib.util.spec_from_file_location("rt_build_truth", REPO / "scripts" / "build_truth.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return {"qc_offset_m": mod.QC_OFFSET_M, "qc_max_flags": mod.QC_MAX_FLAGS, "gap_tol_s": mod.GAP_TOL_S}


def test_truth_thresholds_above_the_pre_event_noise_floor():
    """Run the truth pipeline on a no-tsunami control window (origin - 13 h to origin - 1 h) at every zone whose
    event H2 reaches 0.3 m: the control H2 must stay below half the event H2 (signal at least twice the noise)."""
    kw = _build_truth_constants()
    noisy = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for eid in EVENT_IDS:
            origin = ep(D.get_event(ROOT, eid)["origin_utc"])
            for zid, z in _truth(eid)["zones"].items():
                if not z.get("observed") or z["H2"] < 0.3:
                    continue
                _, t, _, raw, tide = _gauge_residual(eid, zid)
                o2 = origin - 13 * 3600
                if t[0] > o2 - 3 * 3600:
                    continue
                rec = TR.zone_truth(t[0], float(t[1] - t[0]), raw, tide, o2, o2, gauge=z["gauge"], **kw)
                if rec["observed"] and rec["H2"] >= 0.5 * z["H2"]:
                    noisy.append(f"{eid} {zid}: event H2 {z['H2']}, control (no tsunami) H2 {rec['H2']}")
    assert not noisy, "\n".join(noisy)
