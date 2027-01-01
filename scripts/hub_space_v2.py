"""The V2 Hugging Face Space: replays of simulated Tier-1 episodes, with what the agent saw and the oracle's
posterior, beside replays of the real-event track. Nothing is uploaded. Run through scripts/hub_space.py:

    .venv/bin/python scripts/hub_space.py --config hub/v2/release.json [--out build/hf-space] [--no-isochrones]

Writes, under --out: the viewer (hub/v2/space/index.html, style.css, app.js), data/land.json, data/index.json,
data/prompts.json (each season's system prompt and tools as the agent saw them), data/replays/<id>__<tag>.json and
README.md with the Space front matter (docs/hub.md, "V2").

A simulated replay (schema tsunamisim-replay/2, ``simulated: true``) has everything a real-event replay has (the
zones with the simulated truth, the levels, the received gauge record at each zone gauge, isochrones, the desk log
in the log's internal words, the score) plus:

- ``agent_view``: the pages and console results as the agent saw them, rebuilt by playing the log's calls again
  through a fresh Session and the presentation layer of the log's world (tsunamisim_v2.present, or
  tsunamisim_v3.present for v3s1: V3's clock with the origin offset): dates moved, console words, the displayed
  clock. A v3s1 log's seismic desk requests are not run again: each answers with the log's own output and takes the
  log's own time (``_LoggedDesk``), and the presentation shows that output as the agent saw it. ``fidelity`` counts
  the calls whose re-run output differs from the logged one (0 when the session is unchanged); ``matches_log_present``
  compares the rebuilt presentation record with the log's ``harness.present`` (None when the log has none: it was
  played before the presentation layer, and the view shows what the current layer would have shown). A replay whose
  outputs differ from its log, or whose presentation record differs in anything but its version strings, stops the
  build; a release build also refuses any log not played with the season's world (``log_issues``).
- ``oracle``: P(Y >= 0.3 m), P(Y >= 1 m), P(Y >= 3 m) at each zone (integer percent, 5-min steps, zones whose
  largest probability reaches 5%), and the Bayes action's level changes.
- ``regret``: the player's regret R against the Bayes action, idle's R(R0), and R per zone.
- ``compare``: every reference's regret and cost on the episode (the season's play rows) and every model's.

With ``real_track.ptwc`` true (V3), a real-event replay of an event with PTWC's real products (the R5 reference)
also carries ``ptwc``: PTWC's levels at the seven zones PTWC warns directly, and the 7-zone cost, misses, false
alarms, first alert, first warning and highest level of the player, of PTWC's real warnings and of idle
(scripts/v3_ptwc_warnings.py, docs/v3/model-runs.md, "PTWC's real warnings"). It is shown beside the score, never as
a human score.

A season is read only through scripts/hub_seasons.py, from its public view."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import hub_seasons as HSN
import hub_seismic as SEIS
import hub_space as HS

from tsunamisim_core import data as D
from tsunamisim_core import paths

VIEWER_FILES = ("index.html", "style.css", "app.js")
POST_STEP_S = 300
POST_MIN = 0.05
RESULT_CHARS = 700
SCHEMA = "tsunamisim-replay/2"
REF_NAMES = {"R0": "R0 idle (reference)", "R1": "R1 always level 3 (reference)", "R2": "R2 magnitude rule (reference)",
             "R3": "R3 forecast rule (reference)", "bayes": "Bayes action (the oracle)"}


def rnd(x, nd=3):
    v = HS.rnd(x, nd)
    return v + 0.0 if isinstance(v, float) else v          # no -0.0 in a table


# ---------------------------------------------------------------- what the agent saw

class _LoggedDesk:
    """The seismic desk of a replay: a request answers with the log's own output and takes the log's own time; nothing
    is computed again. A logged refusal is raised again as one, a logged internal error as one. The W-phase runs are
    counted as the desk counts them: an inversion ran (not a refusal, not "too early", not an internal error)."""

    def __init__(self, shift_s: int):
        from tsunamisim_v3.seismic import desk as DK

        self.shift_s = shift_s
        self.n_wphase = 0
        self.tools = DK.TOOLS
        self._next = None
        self._wphase, self._early = DK.WPHASE, DK.TOO_EARLY.split(":")[0]

    def serve(self, call: dict) -> None:
        self._next = call

    def call(self, name: str, _now: float, _args: dict) -> tuple[dict, float]:
        import copy

        c, self._next = self._next, None
        if c is None or c.get("name") != name:
            raise SystemExit(f"replay: the desk was asked for {name}, the log has {None if c is None else c.get('name')}")
        out = c.get("output")
        if not isinstance(out, dict):
            raise SystemExit(f"replay: the log's {name} output is not an object")
        if out.get("internal") or c.get("internal_error") is not None:
            raise RuntimeError("the logged request failed inside the desk")
        if set(out) == {"error"} and not c.get("cost_s"):        # a refusal (call_tool logs it free, as {"error"})
            raise ValueError(out["error"])
        if name == self._wphase and not str(out.get("error", "")).startswith(self._early):
            self.n_wphase += 1
        return copy.deepcopy(out), float(c.get("cost_s") or 0.0)


def _presenter(s, log: dict):
    """(presenter, desk) of the log's world: V2's, or V3's on a ``_LoggedDesk`` (None for V2)."""
    hz = log.get("harness") or {}
    anchor = (hz.get("present") or {}).get("anchor_date")     # an anchored log is replayed on its anchor
    if hz.get("world") == "v3s1":
        from tsunamisim_v2 import present as P2
        from tsunamisim_v3 import present as P3

        desk = _LoggedDesk(P2.origin_offset_s(s.event_id))
        return P3.Presenter(s, desk, anchor), desk
    from tsunamisim_v2 import present as P2

    return P2.Presenter(s, anchor), None


def present_differs(logged: dict | None, rec: dict) -> bool:
    """Whether a rebuilt presentation record differs from the log's in anything but its version strings (the
    presentation's and the desk's, which ``log_issues`` checks against the season's world)."""
    if logged is None:
        return False

    def strip(r):
        r = {k: v for k, v in r.items() if k != "version"}
        if isinstance(r.get("desk"), dict):
            r["desk"] = {k: v for k, v in r["desk"].items() if k != "version"}
        return r

    return strip(logged) != strip(rec)


def agent_view(root: Path, log: dict, origin: float, texts: dict[str, str] | None = None) -> dict:
    """Play the log's calls again through a fresh Session and the presentation layer of the log's world, page by
    page (v3s1: desk requests answered from the log, ``_LoggedDesk``). A desk answer the log keeps as the agent
    received it (``shown``, long ones in the side file's ``texts``) is shown as that text, and must be what the
    presentation gives for the log's output when that output is not cut; a long one is left out of the page and
    named by ``full`` (sha256, bytes), its text in ``full_texts`` for the build to write apart."""
    from tsunamisim_core.logs import shown_text, tool_text, truncate
    from tsunamisim_core.session import Session
    from tsunamisim_core.tools import call_tool

    eid = log["event"]["event_id"]
    s = Session(eid, root, dict(log.get("settings") or {}))
    pres, desk = _presenter(s, log)
    PRES = HSN.presentation("v2t1")                            # the console's words (V3 shows V2's)
    PW = HSN.presentation("v3s1" if desk is not None else "v2t1")      # the world's names and versions
    pages, n_calls, bad, first_bad, logged_only, from_log, cut, full = [], 0, 0, None, 0, 0, 0, 0
    full_texts: dict[str, str] = {}
    for t in log.get("turns", []):
        if s.done:
            break
        w = s.wakes[-1]
        if w["turn"] != t["turn"] or w["t_utc"] != t["t_utc"]:
            bad += 1
            first_bad = first_bad or f"page {t['turn']}: the session woke at {w['t_utc']}, the log at {t['t_utc']}"
            break
        text = pres.digest(s, w)
        agent = t.get("agent") or {}
        page = {"turn": t["turn"], "t": HS.rel(origin, t["t_utc"]), "shown_utc": pres.page_utc, "text": text,
                "requests": [], "notes": [HS.trim(x, 900) for x in agent.get("text") or [] if x and x.strip()]}
        console = []
        if agent.get("nudges"):
            console.append(f"{PRES.NUDGE} (x{agent['nudges']})")
        calls = t.get("calls") or []
        for i, c in enumerate(calls):
            last = i == len(calls) - 1
            if c["name"] == "end_turn" and last and (agent.get("implicit_end_turn") or agent.get("forced_end_turn")):
                call_tool(s, "end_turn", {})
                console.append(PRES.NOTE_IMPLICIT_END if agent.get("implicit_end_turn") else PRES.NOTE_FORCED_END)
                continue
            # a logged end_turn that ran is the agent's stand_by; one with an error is the agent writing the V1 name
            ran_ok = not (isinstance(c.get("output"), dict) and "error" in c["output"])
            shown = PRES.STAND_BY if c["name"] == "end_turn" and ran_ok else c["name"]
            if c["name"] in SEIS.TOOLS and c["name"] not in PW.NAMES:
                # a log of a world without the desk that has desk requests (the stand-in's typed-in ones): show the
                # log's own output (internal times); a release refuses it
                logged_only += 1
                res = json.dumps(c.get("output"), separators=(",", ":"), ensure_ascii=False)
                page["requests"].append({"name": shown, "args": c.get("args"), "logged_only": True,
                                         "result": res if len(res) <= RESULT_CHARS else res[:RESULT_CHARS] + " …"})
                continue
            before = len(s.calls)
            served = desk is not None and c["name"] in desk.tools        # all six of the desk's, not the four of SEIS
            if served:
                desk.serve(c)
            out, _ran = pres.call(s, shown, c.get("args") or {})
            n_calls += 1
            got = s.calls[-1]["output"] if len(s.calls) > before else None
            # a re-run output is cut as the log cut it; a desk answer is the log's own (a cut one is not cut again)
            if got is None or (got != c.get("output") and truncate(got) != c.get("output")):
                bad += 1
                first_bad = first_bad or f"page {t['turn']}, request {i + 1} ({c['name']}): output differs from the log"
            res = json.dumps(out, separators=(",", ":"), ensure_ascii=False)
            req = {"name": shown, "args": c.get("args"),
                   "result": res if len(res) <= RESULT_CHARS else res[:RESULT_CHARS] + " …"}
            if served:
                from_log += 1
                text = shown_text(c, texts)
                was_cut = isinstance(c.get("output"), dict) and "_truncated" in c["output"]
                if text is not None:                # the answer as the agent received it, uncut
                    full += 1
                    if not was_cut and tool_text(out) != text:
                        bad += 1
                        first_bad = first_bad or (f"page {t['turn']}, request {i + 1} ({c['name']}): the presented "
                                                  "answer differs from the one the agent received")
                    if len(text) <= RESULT_CHARS:
                        req["result"] = text
                    else:                           # loaded by the viewer only when the request is opened
                        req["result"] = text[:RESULT_CHARS] + " …"
                        req["full"] = {"sha256": c["shown"]["sha256"], "bytes": c["shown"]["bytes"]}
                        full_texts[c["shown"]["sha256"]] = text
                elif was_cut:
                    cut += 1                       # the log keeps its first bytes only, in the internal clock
                    req["cut_in_log"] = True
            page["requests"].append(req)
        if console:
            page["console"] = console
        pages.append(page)
    logged = (log.get("harness") or {}).get("present")
    rec = pres.record()
    return {"present_version": PW.PRESENT_VERSION, "world": PW.WORLD,
            "present_record_in_log": logged is not None,
            "matches_log_present": None if logged is None else logged == rec,
            "present_differs": present_differs(logged, rec),
            "offset_days": rec["offset_days"], "alarm_origin_utc": pres.text(pres.origin_iso),
            "fidelity": {"calls": n_calls, "differ": bad, "first": first_bad, "logged_only": logged_only,
                         "desk_from_log": from_log, "desk_full": full, "desk_cut_in_log": cut},
            "full_texts": full_texts,
            "note": (None if logged is not None else
                     "This log was played before the presentation layer existed: the pages below are what the current "
                     "layer shows for the same calls, not necessarily what the model saw."),
            "pages": pages}


def prompt_of(root: Path, eid: str, world: str = "v2t1") -> dict:
    """The system prompt and tools of the season's world as the agent is given them (v3s1: with the seismic desk's
    paragraph and its six tools; hub_seasons.view_presenter)."""
    from tsunamisim_core.prompt import PROMPT_VERSIONS, system_prompt
    from tsunamisim_core.session import Session

    PRES = HSN.presentation(world)
    s = Session(eid, root)
    pres = HSN.view_presenter(s, world)
    return {"prompt_version": PROMPT_VERSIONS[PRES.WORLD], "present_version": PRES.PRESENT_VERSION,
            "system_prompt": pres.text(system_prompt(s.zones, s.settings, 40, context_note=True, world=PRES.WORLD)),
            "tools": [{"name": t["function"]["name"], "description": t["function"]["description"]}
                      for t in pres.tool_specs()]}


def log_issues(log: dict, world: str = "v2t1", texts: dict[str, str] | None = None) -> list[str]:
    """Why a model log may not stand for the current episode of a season of ``world`` (a release build refuses any).
    v2t1: its world, prompt and presentation versions, as before v3s1 existed; v3s1: the one exact set of world,
    prompt, presentation, desk and runner log versions (v2_season_report.world_expect), a presentation record in the
    log, and every desk answer kept as the agent received it (in the log, or its side file's ``texts``)."""
    from tsunamisim_core.prompt import PROMPT_VERSIONS
    from tsunamisim_v2 import present as PRES

    hz = log.get("harness") or {}
    if world == "v3s1":
        import v2_season_report as rep

        out = [f"played with {x}" for x in rep.version_issues(log, world)]
        if not hz.get("present"):
            out.append("the log records no presentation (played before the presentation layer)")
        n = rep.desk_answers_missing(log, texts)
        if n:
            out.append(f"{n} seismic desk answers not kept as the agent received them (a log before "
                       f"{rep.SHOWN_RUNNER}, or its side file missing)")
        return out
    out = []
    if hz.get("world") != PRES.WORLD:
        out.append(f"played on world {hz.get('world')!r}, not {PRES.WORLD}")
    elif hz.get("prompt_version") != PROMPT_VERSIONS[PRES.WORLD]:
        out.append(f"played with prompt {hz.get('prompt_version')}, not the current {PROMPT_VERSIONS[PRES.WORLD]}"
                   + (": p5-v2t1 told the agent the event was simulated" if hz.get("prompt_version") == "p5-v2t1"
                      else ""))
    if not hz.get("present"):
        out.append("the log records no presentation (played before the presentation layer)")
    elif (hz["present"] or {}).get("version") != PRES.PRESENT_VERSION:
        out.append(f"presentation {(hz['present'] or {}).get('version')}, not the current {PRES.PRESENT_VERSION}")
    return out


# ---------------------------------------------------------------- the oracle and regret

def oracle_block(stage: Path, eid: str, origin: float, logs: list[dict]) -> tuple[dict, dict, dict]:
    """(oracle block, idle regret, {tag: regret of that log}) for one episode, over the logs' scored minutes as
    score-logs takes them (``regret.log_cut``): a V3 label starts at minute 2, a session at minute 3, so that first
    label minute is cut from the expected costs, the grid and the probabilities shown. The idle regret of the cut
    minutes is ``idle["cut"]``, which play's reference rows (scored over the label's every minute) carry and
    ``sim_compare`` takes off. The logs of one episode must share their minutes."""
    from tsunamisim_v2 import oracle as O
    from tsunamisim_v2 import regret as RG

    res = O.read_result(stage / "oracle" / f"{eid}.npz")
    zones = D.load_zones(stage / "root")
    zone_ids = [z["zone_id"] for z in zones]
    if zone_ids != res.zone_ids:
        raise SystemExit(f"{eid}: zones.json order differs from the oracle's zones")
    ec_all = res.ec(O.Weights.from_zones(zones, zone_ids))
    tg_all = np.asarray(res.t_grid, np.float64)
    cuts = {RG.log_cut(lg, tg_all, res.origin) for lg in logs}
    if len(cuts) > 1:
        raise SystemExit(f"{eid}: the logs' scored minutes differ from each other (label minutes cut: {sorted(cuts)})")
    k = cuts.pop() if cuts else 0
    ec, tg = ec_all[:, :, k:], tg_all[k:]
    cut = RG.regret_of_levels(ec_all[:, :, :k], np.zeros((ec.shape[0], k), np.int8))["R"] if k else 0.0
    bl = O.bayes_levels(ec)
    idx = np.arange(0, tg.size, max(1, POST_STEP_S // 60))
    p = np.asarray(res.tables["p"], np.float64)[:, :, k:]
    post = {}
    for z, zid in enumerate(zone_ids):
        if p[z].max() >= POST_MIN:
            post[zid] = [[round(100 * float(v)) for v in p[z, i, idx]] for i in range(3)]
    bayes = {}
    for z, zid in enumerate(zone_ids):
        row = bl[z]
        if row.max() == 0:
            continue
        ch = [[round(float(tg[0] - origin)), int(row[0])]]
        for j in np.flatnonzero(np.diff(row)) + 1:
            ch.append([round(float(tg[j] - origin)), int(row[j])])
        bayes[zid] = ch
    idle = RG.regret_of_levels(ec, np.zeros((ec.shape[0], ec.shape[2]), np.int8))
    regs = {}
    for lg in logs:
        r = RG.log_regret(lg, ec, zone_ids, tg)
        regs[lg["tag"]] = {"R": r["R"], "EC": r["EC_policy"], "EC_bayes": r["EC_bayes"], "R_idle": idle["R"],
                           **RG.task_score(r["R"], idle["R"]), "score_version": RG.SCORE_VERSION,
                           "per_zone": {zid: float(v) for zid, v in zip(zone_ids, r["per_zone"], strict=True)}}
    blk = {"version": res.meta.get("oracle_version"), "mode": res.meta.get("mode"), "step_s": POST_STEP_S,
           "t0": round(float(tg[0] - origin)), "thresholds_m": [0.3, 1.0, 3.0], "p": post, "bayes_levels": bayes,
           "note": "P(Y >= threshold) at each zone given everything released by that minute (Y: half-swing H2 for "
                   "0.3 m, crest Z for 1 and 3 m); percent; zones whose largest probability reaches 5%"}
    return blk, {"R": idle["R"], "EC": idle["EC_policy"], "cut": cut, "minutes_cut": k}, regs


# ---------------------------------------------------------------- one simulated event

def sim_context(root: Path, eid: str, t_end: float, with_isochrones: bool) -> dict:
    """The zones with the simulated truth (noise-free: the wave the scorer judges), the received record of each zone
    gauge (de-tided as the agent's tools de-tide it), isochrones from the true epicentre."""
    ev = D.get_event(root, eid)
    origin = D.iso_to_epoch(ev["origin_utc"])
    truth = D.load_truth(root, eid) or {"zones": {}}
    zones, series = [], {}
    for z in D.load_zones(root):
        zid = z["zone_id"]
        zt = truth["zones"].get(zid) or {}
        gauge = (z.get("gauges") or [None])[0]
        tz = D.iso_to_epoch(zt["T_z"]) if zt.get("T_z") else None
        row = {"id": zid, "name": z["name"], "lat": z["lat"], "lon": z["lon"], "region": z["region"],
               "country": z.get("country"), "gauge": gauge, "eta": None if tz is None else round(tz - origin)}
        if zt.get("observed"):
            te = zt.get("T_end") or {}
            row["truth"] = {"observed": True, "H2": rnd(zt.get("H2")), "Z": rnd(zt.get("Z")),
                            "level": HS.truth_level(zt.get("H2"), zt.get("Z")), "T_z": HS.rel(origin, zt.get("T_z")),
                            "T_end": {k: HS.rel(origin, te.get(k)) for k in ("0.3", "1", "3")},
                            "censored": bool(zt.get("censored")), "simulated": True}
            if gauge:
                s = HS.gauge_series(root, eid, gauge, origin, tz if tz is not None else origin, t_end, None)
                if s is not None:
                    s["detide"] = "received record, de-tided as the agent's tools do"
                    series[zid] = s
        else:
            row["truth"] = {"observed": False, "level": 0, "T_z": None, "reason": zt.get("reason") or "not scored"}
        zones.append(row)
    iso = HS.event_isochrones(ev, t_end) if with_isochrones else []
    return {"event": ev, "origin": origin, "zones": zones, "series": series, "isochrones": iso}


def sim_compare(row: dict | None, logs: list[dict], regs: dict, labels: dict, cut: float = 0.0,
                r_idle: float | None = None) -> list[dict]:
    """The comparison table: play's reference rows, then the logs. ``cut``: ``oracle_block``'s idle regret of the label
    minutes the logs leave out, taken off each reference's regret (play scores a reference over the label's every
    minute, holding level 0 before its session's first page) so that all rows cover the same minutes, as score-logs
    does (``v2_season_report._refs``). ``r_idle``: idle's regret over those minutes; with it every row has the main
    score and the same value before the floor at 0 (``regret.task_score``)."""
    from tsunamisim_v2 import regret as RG

    def main_score(r: float) -> dict:
        if r_idle is None:
            return {"score": None, "score_raw": None}
        ts = RG.task_score(max(r, 0.0), r_idle)
        return {"score": rnd(ts["score"], 4), "score_raw": rnd(ts["score_raw"], 4)}

    out = []
    for p, v in ((row or {}).get("policies") or {}).items():
        out.append({"tag": p, "name": REF_NAMES.get(p, p), "kind": "reference", "R": rnd(v["R"] - cut, 4),
                    **main_score(v["R"] - cut),
                    "C": rnd(v["C"], 4), "fa": rnd(v.get("fa"), 4),
                    "miss": rnd(v["C"] - v["fa"], 4) if v.get("fa") is not None else None,   # C = miss + fa
                    "fa_zone_hours": rnd(v.get("fa_zone_hours"), 2),
                    "S": rnd(1.0 - v["C"] / v["C_idle"], 4) if v.get("C_idle") else None,
                    "n_products": v.get("n_products"), "end_reason": v.get("end_reason")})
    for lg in logs:
        sc = lg.get("score") or {}
        p = HS.player_info(lg, labels)
        out.append({"tag": p["tag"], "name": p["name"], "kind": p["kind"], "R": rnd(regs[lg["tag"]]["R"], 4),
                    **main_score(regs[lg["tag"]]["R"]),
                    "C": rnd(sc.get("C"), 4), "miss": rnd(sc.get("miss"), 4), "fa": rnd(sc.get("fa"), 4),
                    "fa_zone_hours": rnd(sc.get("fa_zone_hours"), 2), "S": rnd(sc.get("S_event"), 4),
                    "n_products": len(lg.get("products") or []), "end_reason": lg.get("end_reason")})
    return out


def sim_label(ev: dict, season: str, label: str) -> str:
    zone = (ev.get("place") or "").split(" subduction zone")[0].split(" (")[0] or ev["name"]
    tag = " · DRY RUN" if label == "DRY RUN" else ""
    return f"Simulated · {zone}, M{ev.get('mw_final')} · season {season}{tag}"


# ---------------------------------------------------------------- README

README = """---
title: TsunamiSimEnv
emoji: 🌊
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
license: cc-by-nc-4.0
short_description: Replays of an AI duty scientist at a tsunami warning desk
---

# TsunamiSimEnv · the PTWC desk, replayed

An AgentEnv environment in which the agent plays the duty scientist at the Pacific Tsunami Warning Center (PTWC).
Earthquake solutions, DART deep-ocean buoys and tide gauges arrive on a virtual clock, and the agent keeps a threat
level (none, advisory, warning, major warning) in effect for each of {n_zones} coastal zones.

**Most replays here are of simulated events.** The earthquakes and tsunamis of the simulated seasons never happened:
each is drawn from a published prior for one subduction zone, propagated by linear long-wave physics, and recorded on
a real day's gauge and DART records (real tides, noise and outages). **The agent playing was not told the event was
simulated**: what it saw passes through a presentation layer that moves dates into 2027-2028 and speaks in console
words, so that its behaviour is not that of a model that knows it is being tested. Each simulated replay shows both
what the logs record and what the agent saw. The real-event replays rebuild real Pacific earthquakes from archived
data on their real clock; there the agent is told it is a replay.

**This Space holds replays only.** Nothing here calls a model or issues anything. TsunamiSimEnv is a research
simulation, not a warning service and not for operational use.

## What you see

- **The map:** each zone coloured by the level the player had in effect; after the wave reached the zone, an outer
  ring in the colour the zone's truth called for. Pale lines are 1-hour travel-time isochrones.
- **The tide gauge:** click a zone. The line is the de-tided water level at its gauge, with the 0.3, 1 and 3 m
  thresholds and the player's level as a shaded band. On simulated events it is the record the agent received
  (a real day's record plus the simulated wave); the truth is the noise-free simulated wave.
- **The oracle's posterior** (simulated events): at the selected zone, the probability of reaching 0.3, 1 and 3 m
  given everything released so far, with the best level (the Bayes action) and the player's level beneath.
- **What the agent saw** (simulated events): each page and console result as the agent received them.
- **The desk log:** every page, request and product in the log's own words, in time order.
- **Every player on this event:** regret R against the Bayes action (simulated events), cost C and its parts, and
  skill S = 1 - C / C(idle).

Open a replay directly with `?event=<id>&player=<tag>&t=<seconds after origin>`.

## Players

{players}

{n_replays} replays over {n_events} events: {events}. The default view is {default}.

## How it is scored

On a simulated event the oracle knows the prior and the physics, so it can compute, at every minute, the posterior
expected cost of each level given everything released by then. A player's **regret** R is the sum over zones and
minutes of its level's expected cost minus the cheapest level's: 0 for the Bayes action, never negative. A season
pools it as rho = sum R(player) / sum R(idle), so 0 is the oracle and 1 is doing nothing. The cost itself (in
deaths-equivalent, de) is the same on both tracks: a missed threat costs what the late warning could no longer
protect, and a needless warning hour costs what an evacuation there costs (decision D2). Details are in the
dataset card and in the repository's `docs/CONTRACT-v2.md`.

## Links

- Code, the environment and this viewer: [agentenv-tsunamisim-plugin]({repo}) (Apache-2.0).
- The seasons, the oracle tables, every run and the leaderboard: [the dataset]({dataset}).
- Built on the [AgentEnv Framework](https://www.agentenvframework.com).

## Data and attribution

- Simulated events: TsunamiSimEnv's prior and physics on USGS Slab2 fault geometry (public domain), recorded on real
  days of NOAA CO-OPS (public domain), IOC Sea Level Station Monitoring Facility (UNESCO-IOC / VLIZ,
  doi:10.14284/482, CC BY-NC 4.0) and NOAA NDBC DART (public domain; some stations owned by other agencies) records.
- Real events: USGS ComCat (public domain), the gauges and DARTs above, and NWS warning products via the Iowa
  Environmental Mesonet's text archive.
- Bathymetry: NOAA NCEI ETOPO 2022 (public domain, doi:10.25921/fd45-gt74). Coastlines: Natural Earth (public domain).

No agency named here is affiliated with this work or endorses it: not NOAA, the NWS, PTWC, NTWC, NDBC, USGS or
UNESCO-IOC.

## Licence

The replays contain gauge series derived in part from IOC SLSMF data, which are CC BY-NC 4.0, so this Space is
published under CC BY-NC 4.0 (non-commercial). The viewer code is Apache-2.0 in the GitHub repository.
"""


def readme(index: dict, n_zones: int, template: Path | None = None) -> str:
    """The Space's README: ``template`` when the release's viewer folder has one, else the text above."""
    players = {}
    for r in index["runs"]:
        players.setdefault(r["tag"], r)
    lines = []
    for tag, r in sorted(players.items(), key=lambda kv: HS.player_order(kv[0], kv[1]["kind"], kv[1]["name"])):
        n = sum(1 for x in index["runs"] if x["tag"] == tag)
        lines.append(f"- `{tag}`: {r['name']}, {n} event{'s' if n != 1 else ''}")
    n_sim = sum(1 for e in index["events"] if e["track"] == "simulated")
    n_real = len(index["events"]) - n_sim
    evs = f"{n_sim} simulated and {n_real} real"
    d = index.get("default") or {}
    lab = next((e["label"] for e in index["events"] if e["id"] == d.get("event")), d.get("event"))
    pl = next((r["name"] for r in index["runs"] if r["tag"] == d.get("player") and r["event"] == d.get("event")),
              d.get("player"))
    text = template.read_text() if template is not None and template.exists() else README
    return text.format(n_zones=n_zones, players="\n".join(lines) or "-", n_replays=len(index["runs"]),
                         n_events=len(index["events"]), events=evs, default=f"{lab}, played by {pl}", repo=HS.REPO,
                         dataset=HS.DATASET)


# ---------------------------------------------------------------- build

def _filtered_runs(run_dirs: list[Path], events: list[str] | None, tmp: Path) -> list[Path]:
    if not events:
        return run_dirs
    out = []
    for rd in run_dirs:
        d = tmp / "real-runs" / rd.name
        (d / "episodes").mkdir(parents=True)
        for p in sorted((rd / "episodes").glob("*.json")):
            if p.name.split(".")[0] in events:
                os.symlink(p.resolve(), d / "episodes" / p.name)
        out.append(d)
    return out


def seismic_blocks(ev_dir: Path, ev: dict, origin: float, logs: list[dict], out: Path) -> dict[str, dict]:
    """{tag: the replay's ``seismic`` block}; the seismograms, the same for every player, go once to
    data/seismic/<event>.json."""
    sols = [{"t": HS.rel(origin, v["release_utc"]), "mw": v["mag"], "kind": v.get("mag_type") or "M",
             "by": v.get("source") or "network"}
            for v in HSN.read_json(ev_dir / "comcat_versions.json") if v.get("mag") is not None]
    blocks = {lg["tag"]: SEIS.calls_block(lg, origin, sols, ev.get("mw_final")) for lg in logs}
    used = [p["id"] for b in blocks.values() for p in b["picks"]]
    waves = SEIS.waves_block(ev_dir / "seismic", ev["lat"], ev["lon"], origin, used)
    rel = f"data/seismic/{ev['event_id']}.json"
    (out / "data" / "seismic").mkdir(exist_ok=True)
    (out / rel).write_text(json.dumps(waves, separators=(",", ":")) + "\n")
    return {t: {"waves": rel, "stand_in": waves["stand_in"], **b} for t, b in blocks.items()}


def build(cfg: dict, out: Path, isochrones: bool = True, quiet: bool = False,
          allow_placeholders: bool = False) -> dict:
    from tsunamisim_core.logs import public_log, read_shown, shown_path

    if not allow_placeholders:
        HSN.require_filled(cfg)
    viewer = Path(cfg.get("hub") or HSN.HUB) / "space"
    space = cfg.get("space") or {}
    # a replay that differs from its log stops every build, unless a dry run names why its logs cannot replay
    allow_differ = space.get("allow_replay_differences")
    if allow_differ and (cfg.get("release") or not cfg.get("dry_run")):
        raise SystemExit("space.allow_replay_differences is for a dry run only")
    labels = cfg.get("labels") or {}
    if out.exists():
        shutil.rmtree(out)
    (out / "data" / "replays").mkdir(parents=True)
    for f in VIEWER_FILES:
        shutil.copy2(viewer / f, out / f)
    shutil.copy2(ROOT / "hub" / "space" / "data" / "land.json", out / "data" / "land.json")
    events, runs, sizes, prompts = [], [], {}, {}
    n_zones = None
    with tempfile.TemporaryDirectory(prefix="hub-v2-space-") as tmp:
        tmp = Path(tmp)
        for spec in cfg["seasons"]:
            season = HSN.Season(spec)
            report = HSN.labelled_report(season, cfg)
            sel = season.select()
            stage = HSN.stage_public(season, sel, report, tmp / spec.name)
            label = "DRY RUN" if report.get("dry_run") else "season"
            rows = {r["episode_id"]: HSN.read_json(stage / "rows" / f"{r['episode_id']}.json") for r in sel}
            # a model run's label in the config names it here as in the dataset
            labels_s = {**labels, **{mr.tag: mr.label for mr in spec.model_runs if mr.tag and mr.label}}
            by_ep: dict[str, list[dict]] = {}
            sides: dict[tuple[str, str], dict | None] = {}        # the desk's long answers as received, per log
            for mr in spec.model_runs:
                for p in sorted((mr.dir / "episodes").glob("*.json")):
                    lg = public_log(json.loads(p.read_text()))
                    if mr.tag and lg["tag"] != mr.tag:
                        continue
                    if lg["event"]["event_id"] in rows:
                        by_ep.setdefault(lg["event"]["event_id"], []).append(lg)
                        sides[(lg["event"]["event_id"], lg["tag"])] = read_shown(shown_path(p))
            want = space.get("simulated_episodes")           # None: every episode with a model log
            eids = [e for e in (want or [r["episode_id"] for r in sel]) if e in by_ep]
            if eids:
                prompts[spec.name] = prompt_of(stage / "root", eids[0], HSN.world_of(spec))
            n_zones = n_zones or len(D.load_zones(stage / "root"))
            for eid in eids:
                logs = sorted(by_ep[eid], key=lambda lg: lg["tag"])
                world = HSN.world_of(spec)
                for lg in logs:
                    issues = log_issues(lg, world, sides.get((eid, lg["tag"])))
                    if issues and cfg.get("release"):
                        raise SystemExit(f"{eid} {lg['tag']}: not for a release: {'; '.join(issues)}")
                ev = D.get_event(stage / "root", eid)
                origin = D.iso_to_epoch(ev["origin_utc"])
                t_end = max((HS.rel(origin, lg.get("horizon_utc")) or 86400) for lg in logs)
                ctx = sim_context(stage / "root", eid, t_end, isochrones)
                blk, idle, regs = oracle_block(stage, eid, origin, logs)
                seis = {}
                if spec.seismic is not None:
                    seis = seismic_blocks(stage / "root" / "events" / eid, ev, origin, logs, out)
                    if cfg.get("release") and any(b["stand_in"] for b in seis.values()):
                        raise SystemExit(f"{eid}: stand-in seismograms, not for a release build")
                cmp_rows = sim_compare(rows.get(eid), logs, regs, labels_s, idle["cut"], idle["R"])
                for lg in logs:
                    rep = HS.replay(lg, ctx, cmp_rows, labels_s)
                    rep["schema"] = SCHEMA
                    rep["track"] = "simulated"
                    rep["simulated"] = True
                    rep["season"] = {"name": spec.name, "zone": spec.zone, "role": spec.role, "label": label}
                    rep["event"]["split"] = spec.role
                    rep["oracle"] = blk
                    rg = regs[lg["tag"]]
                    rep["regret"] = {"R": rnd(rg["R"], 4), "R_idle": rnd(idle["R"], 4),
                                     "ratio": rnd(rg["R"] / idle["R"], 4) if idle["R"] > 0 else None,
                                     "EC": rnd(rg["EC"], 4), "EC_bayes": rnd(rg["EC_bayes"], 4),
                                     "score": rnd(rg["score"], 4), "score_raw": rnd(rg["score_raw"], 4),
                                     "score_version": rg["score_version"],
                                     "per_zone": {z: rnd(v, 4) for z, v in rg["per_zone"].items() if v > 1e-9}}
                    rep["agent_view"] = av = agent_view(stage / "root", lg, origin, sides.get((eid, lg["tag"])))
                    for sha, text in av.pop("full_texts").items():      # fetched by the viewer when opened
                        (out / "data" / "shown").mkdir(exist_ok=True)
                        (out / "data" / "shown" / f"{sha}.txt").write_text(text)
                    if (av["fidelity"]["differ"] or av["present_differs"]) and not allow_differ:
                        raise SystemExit(f"{eid} {lg['tag']}: the replayed view differs from the log ("
                                         f"{av['fidelity']['first'] or 'its presentation record'})")
                    if lg["tag"] in seis:
                        rep["seismic"] = seis[lg["tag"]]
                    if rep["agent_view"]["fidelity"]["logged_only"] and cfg.get("release"):
                        raise SystemExit(f"{eid} {lg['tag']}: seismic calls this checkout's session cannot replay, so "
                                         "the agent's view is not checked: not for a release")
                    rep["warnings"] = log_issues(lg, world, sides.get((eid, lg["tag"])))
                    txt, steps = fit_size(rep)
                    fname = f"{eid}__{lg['tag']}.json"
                    (out / "data" / "replays" / fname).write_text(txt + "\n")
                    sizes[fname] = len(txt.encode())
                    p = rep["player"]
                    runs.append({"event": eid, "tag": p["tag"], "name": p["name"], "kind": p["kind"], "file": fname,
                                 "track": "simulated", "R": rep["regret"]["R"], "score": rep["regret"]["score"],
                                 "score_raw": rep["regret"]["score_raw"], "C": rep["score"]["C"],
                                 "S": rep["score"]["S"], "fidelity_differ": rep["agent_view"]["fidelity"]["differ"]})
                    if steps and not quiet:
                        print(f"note: {fname} shortened ({steps} step(s))", file=sys.stderr)
                events.append({"id": eid, "label": sim_label(ev, spec.name, label), "split": spec.role,
                               "track": "simulated", "season": spec.name})
                if not quiet:
                    print(f"{eid}: {len(logs)} replays, {len(ctx['series'])} gauge series", file=sys.stderr)
        real_runs = (cfg.get("real_track") or {}).get("runs") or []
        if real_runs and space.get("real_track", True):
            rd = _filtered_runs(real_runs, space.get("real_events"), tmp)
            res = HS.build(rd, tmp / "real-space", (cfg.get("real_track") or {}).get("data_root"), False, isochrones,
                           labels, space.get("real_default_event", HS.DEFAULT_EVENT), quiet=True)
            pw = (ptwc_overlay(res["runs"], (cfg.get("real_track") or {}).get("data_root"))
                  if (cfg.get("real_track") or {}).get("ptwc") else {})
            for r in res["index"]["runs"]:
                rep = json.loads((tmp / "real-space" / "data" / "replays" / r["file"]).read_text())
                rep["track"] = "real"
                rep["simulated"] = False
                blk = ptwc_of(pw.get(r["event"]), r["tag"])
                if blk:
                    rep["ptwc"] = blk
                txt = json.dumps(rep, separators=(",", ":"), ensure_ascii=False)
                (out / "data" / "replays" / r["file"]).write_text(txt + "\n")
                sizes[r["file"]] = len(txt.encode())
                runs.append({**r, "track": "real"})
            for e in res["index"]["events"]:
                events.append({**e, "track": "real", "label": f"Real · {e['label']}"})
    if not runs:
        raise SystemExit("no replays: no model log on any published simulated episode and no real-event run")
    d = space.get("default") or {}
    if not d:
        sim = [r for r in runs if r["track"] == "simulated" and r["kind"] == "model"]
        first = sim[0] if sim else runs[0]
        d = {"event": first["event"], "player": first["tag"]}
    index = {"title": "TsunamiSimEnv", "default": d, "events": events, "runs": runs,
             "runs_from": sorted({str(m.dir.name) for s in cfg["seasons"] for m in s.model_runs}),
             "simulated_note": "Simulated events never happened. The agent was not told they were simulated."}
    (out / "data" / "index.json").write_text(json.dumps(index, indent=1, ensure_ascii=False) + "\n")
    (out / "data" / "prompts.json").write_text(json.dumps(prompts, indent=1, ensure_ascii=False) + "\n")
    (out / "README.md").write_text(readme(index, n_zones or 46, viewer / "README.md"))
    return {"index": index, "sizes": sizes}


def ptwc_overlay(runs: dict, data_root=None) -> dict[str, dict]:
    """PTWC's real warnings on each real event with an R5 log: its levels at the seven zones (seconds after the
    origin, zones it ever put above none) and, per player on the event, the 7-zone numbers of
    scripts/v3_ptwc_warnings.py from the same log the replay shows. ``runs`` is hub_space.load_runs' result."""
    import v3_ptwc_warnings as PW

    root = paths.data_root(data_root)
    zones = [z for z in D.load_zones(root) if z["zone_id"] in PW.ZONES]
    if sorted(z["zone_id"] for z in zones) != sorted(PW.ZONES):
        raise SystemExit(f"zones.json lacks some of {PW.ZONES}")
    out = {}
    for (eid, tag), e in sorted(runs.items()):
        if tag != "R5":
            continue
        ev = D.get_event(root, eid)
        origin = D.iso_to_epoch(ev["origin_utc"])
        truth = D.load_truth(root, eid)
        levels = {}
        for zid, steps in (e["log"].get("levels_timeline") or {}).items():
            st = [[HS.rel(origin, ts), int(lv)] for ts, lv in steps]
            if zid in PW.ZONES and any(lv > 0 for _, lv in st):
                levels[zid] = st
        rows = {}
        for (eid2, tag2), e2 in runs.items():
            if eid2 == eid:
                s = PW.score_log(e2["log"], zones, truth, origin)
                rows[tag2] = {"C": rnd(s["C"], 4), "miss": rnd(s["miss"], 4), "fa": rnd(s["fa"], 4),
                              "first_alert_min": s["first_alert_min"], "first_warning_min": s["first_warning_min"],
                              "highest_level": s["highest_level"]}
        out[eid] = {"reading": PW.READING_VERSION, "zones": list(PW.ZONES), "levels": levels, "rows": rows}
    return out


def ptwc_of(block: dict | None, tag: str) -> dict | None:
    """A replay's ``ptwc``: PTWC's levels, and the 7-zone rows of this player, PTWC's real warnings and idle."""
    if not block or tag not in block["rows"]:
        return None
    rows = block["rows"]
    return {"reading": block["reading"], "zones": block["zones"], "levels": block["levels"],
            "self": rows[tag], "ptwc": rows["R5"], "idle": rows.get("R0")}


def fit_size(rep: dict, limit: int = HS.MAX_REPLAY_BYTES * 2) -> tuple[str, int]:
    """Compact JSON; if over the limit (twice V1's: a simulated replay also carries the agent's view and the
    posterior), shorten console results, then the desk log as V1 does, then thin the posterior to 10-min steps."""
    txt = json.dumps(rep, separators=(",", ":"), ensure_ascii=False)
    steps = 0
    while len(txt.encode()) > limit and steps < 4:
        steps += 1
        if steps == 1:
            for pg in rep["agent_view"]["pages"]:
                for q in pg["requests"]:
                    q["result"] = q["result"][:200] + (" …" if len(q["result"]) > 200 else "")
        elif steps == 2:
            for e in rep["log"]:
                if e["kind"] in ("tool", "wake"):
                    e["detail"] = ""
        elif steps == 3:
            o = rep["oracle"]
            o["p"] = {z: [v[::2] for v in vs] for z, vs in o["p"].items()}
            o["step_s"] *= 2
        else:
            rep["isochrones"] = rep["isochrones"][1::2]
        txt = json.dumps(rep, separators=(",", ":"), ensure_ascii=False)
    return txt, steps
