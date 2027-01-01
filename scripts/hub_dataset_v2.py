"""The V2 Hugging Face dataset: the simulated Tier-1 seasons and the real-event track, built into a folder to read
before anything is pushed. Nothing is uploaded. Run through scripts/hub_dataset.py:

    .venv/bin/python scripts/hub_dataset.py --config hub/v2/release.json [--out build/hf-dataset]
        [--allow-placeholders] [--no-data] [--tasks all|none|N]

Writes, under --out (docs/hub.md, "V2"):

- README.md: the card, hub/v2/dataset/README.md with its <!-- blocks --> filled and its {{PLACEHOLDERS}} kept (a
  release build refuses a card with a placeholder left; --allow-placeholders writes the draft).
- leaderboard.csv / leaderboard.json: the main score when the season rows carry it (v3-score-1: the mean over the
  main set's tasks, with do nothing, always max and R3 on the same tasks and the quiet tasks apart; the config's
  "selection" says which tasks are which), then the Tier-1 regret ratio rho and V1 skill S on the simulated truth
  over the same tasks (per season, and pooled over the train and the held-out seasons); pooled S on the real-event
  track. leaderboard.json adds the selection's rule and counts (never its seed or task list).
- seasons/<season>/: season_index.json (the public index), report.json, sbc.json, rows.jsonl (the references'
  regret and cost per episode), root/events.json, zones.json, gauges_extra.json, root/events-NNNNN.tar.gz (event
  folders), oracle/oracle-NNNNN.tar (oracle tables), files.jsonl.gz (one row per file inside the shards, with its
  sha256 and terms), tasks/task_common.json and tasks/pages.jsonl (what the agent sees, as presented), and
  models/<label>/ (results.jsonl, episodes/*.json.gz, score.json from v2_season_report.score_logs on the public
  view).
- real/: the real-event track as scripts/hub_dataset.py builds it (tasks, results, runs, leaderboard, data/ with its
  manifest), without its card.
- data/v2/: the repository's pinned V2 inputs.
- manifest.json: one row per file in the dataset (shards as one row each, their members in files.jsonl.gz):
  dataset_path, repo_path, sha256, bytes, source, source_url, licence, nc, and terms_text / removal_note where they
  apply.
- NOTICE, LICENSE-data and LICENSES/: the repository's attributions, data terms and licence texts.

A season is read only through scripts/hub_seasons.py (its manifest.json, season.json and manifest.d/ are never
opened). Model runs are scored by v2_season_report.score_logs on the season's public view, so every published regret
can be recomputed from published files (hub_seasons.py unpack)."""

from __future__ import annotations

import csv
import gzip
import io
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import hub_seasons as HSN

from tsunamisim_core import scoring

CARD = ROOT / "hub" / "v2" / "dataset" / "README.md"
KNOWN_GAPS = ROOT / "docs" / "v3" / "known-gaps.md"
REPO = "https://github.com/earakely-scale/agentenv-tsunamisim-plugin"
DATASET_ID = "earakely-scale/TsunamiSimEnv-AgentEnv"
SPACE = "https://huggingface.co/spaces/earakely-scale/TsunamiSimEnv-AgentEnv"
REFS = ("R1", "R2", "R3", "bayes")
# The main score leads (v3-score-1: score, its SE, the mean before the floor at 0 and the tasks below 0, do nothing /
# always max / R3 on the same tasks, the quiet tasks apart); rho, S and C follow over the same tasks. Rows played before the score carry None there.
LB_COLUMNS = ("track", "label", "slice", "role", "zone", "player", "name", "kind", "model", "n", "score", "score_se",
              "score_raw", "n_below_0", "score_idle", "score_max", "score_r3", "n_quiet", "score_quiet", "rho", "rho_se", "S", "C",
              "C_idle", "fa", "fa_zone_hours", "warnings")
SCORE_REFS = {"score_idle": "R0", "score_max": "R1", "score_r3": "R3"}     # the headline's companions, same tasks
SCORE_KEYS = ("score", "score_se", "score_raw", "n_below_0", *SCORE_REFS, "n_quiet", "score_quiet")
# what a published summary of the hidden selection keeps: the rule and the counts, never the seed or the task list
SELECTION_PUBLIC = ("selection_version", "score_version", "rule", "n_main", "n_quiet", "n_final", "quiet_share",
                    "shortfall")
REF_NAMES = {"R0": "R0 idle", "R1": "R1 always level 3", "R2": "R2 magnitude rule", "R3": "R3 forecast rule",
             "bayes": "Bayes action (the oracle)"}
# words that would tell the agent the event is simulated or an exercise (maintainer decision 2026-12-21)
AGENT_BANNED = re.compile(r"simulat|synthetic|\bexercise\b|\bdrill\b|tier[- ]?1|\bseason\b|\breplay|\bv2-", re.IGNORECASE)
YAML = """---
license: cc-by-nc-4.0
pretty_name: 'TsunamiSimEnv: the PTWC tsunami warning desk on simulated and real events'
language:
- en
task_categories:
- reinforcement-learning
- text-generation
size_categories:
- {size}
tags:
- tsunami
- agents
- reinforcement-learning
- agentenv
- earth-science
- tool-use
- simulation
- synthetic-data
- real-world-data
- natural-hazards
configs:
{configs}
---

"""


def rel_sorted_files(d: Path) -> list[Path]:
    return sorted(p for p in d.rglob("*") if p.is_file())


def gz_bytes(raw: bytes) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0, compresslevel=9) as f:
        f.write(raw)
    return buf.getvalue()


def size_category(n: int) -> str:
    for lim, name in ((1_000, "n<1K"), (10_000, "1K<n<10K"), (100_000, "10K<n<100K"), (1_000_000, "100K<n<1M")):
        if n < lim:
            return name
    return "1M<n<10M"


# ---------------------------------------------------------------- what the agent sees, as published

def _task_page(job: tuple[Path, dict, str]) -> tuple[dict, dict]:
    """One episode's task: the settings, tools and system prompt as presented in the season's world (v2t1, or v3s1 with
    the seismic desk; hub_seasons.view_presenter) and its first page. Refuses any agent-visible word that says
    simulated or exercise, and any episode id in what the agent sees."""
    from tsunamisim_core.prompt import PROMPT_VERSIONS, system_prompt
    from tsunamisim_core.session import Session

    root, r, world = job
    PRES = HSN.presentation(world)
    eid = r["episode_id"]
    s = Session(eid, root)
    pres = HSN.view_presenter(s, world)
    system = pres.text(system_prompt(s.zones, s.settings, 40, context_note=True, world=PRES.WORLD))
    tools = pres.tool_specs()
    page = pres.digest(s, s.wakes[-1])
    st = {k: v for k, v in s.settings.items() if k not in ("forecast_module", "forecast_params")}
    c = {"world": PRES.WORLD, "prompt_version": PROMPT_VERSIONS[PRES.WORLD], "present_version": PRES.PRESENT_VERSION,
         "settings": st, "tools": tools, "system_prompt": system}
    seen = json.dumps({"system": system, "tools": tools, "page": page})
    bad = sorted({m.group(0) for m in AGENT_BANNED.finditer(seen)})
    if bad or eid in seen or (s.event.get("comcat_id") and s.event["comcat_id"] in seen):
        raise SystemExit(f"{eid}: what the agent sees would say {bad or 'the episode id'} (no eval awareness)")
    return c, {"episode_id": eid, "index": r["index"], "page_utc": pres.page_utc, "page_message": page}


def season_tasks(stage: Path, selected: list[dict], mode, world: str = "v2t1") -> tuple[dict | None, list[dict]]:
    """task_common.json (system prompt, tools and settings as presented) and one row per episode with its first page
    as presented in the season's world (tsunamisim_v2.present, or tsunamisim_v3.present for v3s1), in the selection's
    order; episodes are presented in parallel processes
    ($HUB_WORKERS, default the CPU count up to 32), with the same result. Refuses any agent-visible word that says
    simulated or exercise, and any episode id in what the agent sees."""
    if mode == "none":
        return None, []
    sel = selected if mode == "all" else selected[: int(mode)]
    jobs = [(stage / "root", r, world) for r in sel]
    n = int(os.environ.get("HUB_WORKERS") or min(32, os.cpu_count() or 1))
    if n <= 1 or len(jobs) < 2:
        done = [_task_page(j) for j in jobs]
    else:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=min(n, len(jobs))) as ex:
            done = list(ex.map(_task_page, jobs, chunksize=max(1, len(jobs) // (4 * n))))
    common, pages = None, []
    for (c, page), r in zip(done, sel, strict=True):
        if common is None:
            common = c
        elif c != common:
            raise SystemExit(f"{r['episode_id']}: the presented prompt or tools differ between episodes of one season")
        pages.append(page)
    return common, pages


# ---------------------------------------------------------------- model runs

def model_run(stage: Path, mr: HSN.ModelRun, published: set[str], rep, dest: Path, labels: dict,
              selection: dict | None = None, world: str = "v2t1") -> list[dict]:
    """One run folder on one season: copy its logs (gzipped, mtime 0) and rows for the published episodes, score it
    with v2_season_report.score_logs on the public view (with the task selection, when there is one, and the
    season's world, whose versions every log must carry), and write score.json. One entry per tag. A log is published without its private keys (tsunamisim_core.logs.public_log_bytes)."""
    import hub_space as HS

    from tsunamisim_core.logs import public_log_bytes, shown_path

    logs, results = rep.read_run(mr.dir)
    tags = [mr.tag] if mr.tag else sorted(logs)
    outs = []
    for tag in tags:
        if tag not in logs:
            raise SystemExit(f"{mr.dir}: no logs with tag {tag!r}")
        mine = [lg for lg in logs[tag] if lg["event"]["event_id"] in published]
        if len(mine) != len(logs[tag]):
            other = sorted({lg["event"]["event_id"] for lg in logs[tag]} - published)
            raise SystemExit(f"{mr.dir} tag {tag}: logs of episodes not published in this season: {other[:5]}")
        lg0 = mine[0]
        label = mr.label or labels.get(tag) or HS.model_label(lg0.get("model"), tag)
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in label)
        score = rep.score_logs(stage, mr.dir, tag, safe, selection=selection, world=world)[0]
        out = dest / safe
        (out / "episodes").mkdir(parents=True, exist_ok=True)
        rows = []
        for lg in sorted(mine, key=lambda x: x["event"]["event_id"]):
            eid = lg["event"]["event_id"]
            src = mr.dir / "episodes" / f"{eid}.{tag}.json"
            (out / "episodes" / f"{eid}.{tag}.json.gz").write_bytes(gz_bytes(public_log_bytes(src.read_bytes())))
            if shown_path(src).exists():      # the desk's long answers as the agent received them (already gzipped)
                (out / "episodes" / shown_path(src).name).write_bytes(shown_path(src).read_bytes())
            row = dict(results.get((eid, tag)) or {"event_id": eid, "tag": tag})
            row["log"] = f"episodes/{eid}.{tag}.json.gz"
            rows.append(row)
        (out / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        score = {**score, "model_label": label, "run": mr.dir.name}
        (out / "score.json").write_text(HSN.dumps(score))
        outs.append({"label": label, "dir": safe, "tag": tag, "score": score})
    return outs


# ---------------------------------------------------------------- the leaderboard

def _skill(rows: list[dict]) -> dict:
    return scoring.skill([{k: r[k] for k in ("C", "C_idle", "stratum", "fa", "fa_zone_hours")} for r in rows])["overall"]


def split_sets(rows: list[dict], sets: dict[str, str] | None) -> tuple[list[dict], list[dict]]:
    """Play rows by task set: the main set (every row without a selection) and the quiet tasks; the other dropped
    tasks are in neither."""
    if sets is None:
        return rows, []
    return ([r for r in rows if sets.get(r["episode_id"]) == "main"],
            [r for r in rows if sets.get(r["episode_id"]) == "quiet"])


def _mean_se(x: list[float]) -> tuple[float | None, float | None]:
    if not x:
        return None, None
    return statistics.fmean(x), (statistics.stdev(x) / math.sqrt(len(x)) if len(x) > 1 else None)


def ref_scores(main: list[dict], quiet: list[dict], p: str) -> dict:
    """Reference ``p``'s main score over the main set's play rows (the mean of each task's score, v3-score-1), with
    do nothing, always max and R3 on the same tasks, and its mean on the quiet tasks apart. None for rows played
    before the score existed."""
    out = dict.fromkeys(SCORE_KEYS)
    if not main or any("score" not in r["policies"].get(p, {}) for r in main + quiet):
        return out
    out["score"], out["score_se"] = _mean_se([r["policies"][p]["score"] for r in main])
    out["score_raw"] = statistics.fmean(r["policies"][p]["score_raw"] for r in main)
    out["n_below_0"] = sum(r["policies"][p]["score_raw"] < 0 for r in main)
    for k, ref in SCORE_REFS.items():
        if all("score" in r["policies"].get(ref, {}) for r in main):
            out[k] = statistics.fmean(r["policies"][ref]["score"] for r in main)
    out["n_quiet"] = len(quiet)
    out["score_quiet"] = statistics.fmean(r["policies"][p]["score"] for r in quiet) if quiet else None
    return out


def ref_rows(rows: list[dict], label: str, slice_: str, role: str, zone: str,
             sets: dict[str, str] | None = None) -> list[dict]:
    """The references over the main set's play rows (every row without a selection): the main score, then rho = sum R
    / sum R(R0) (regret.rho) and pooled V1 skill S over the same tasks; the quiet tasks' score apart."""
    from tsunamisim_v2 import regret as RG

    main, quiet = split_sets(rows, sets)
    pols = [p for p in REFS if main and all(p in r["policies"] for r in main)]
    if not main or not all("R0" in r["policies"] for r in main):
        return []
    rh = RG.rho([{p: r["policies"][p]["R"] for p in ("R0", *pols)} for r in main], pols)
    out = []
    for p in ("R0", *pols):
        pr = [r["policies"][p] for r in main]
        sk = _skill(pr)
        out.append({"track": "tier1", "label": label, "slice": slice_, "role": role, "zone": zone, "player": p,
                    "name": REF_NAMES[p], "kind": "reference", "model": None, "n": len(main),
                    **ref_scores(main, quiet, p),
                    "rho": 1.0 if p == "R0" and rh["R_baseline"] > 0 else rh["rho"].get(p),
                    "rho_se": 0.0 if p == "R0" else rh["rho_se"].get(p), "S": sk["S"], "C": sk["C"],
                    "C_idle": sk["C_idle"], "fa": sk.get("fa"), "fa_zone_hours": sk.get("fa_zone_hours"),
                    "warnings": ""})
    return out


def model_lb_row(eps: list[dict], label: str, slice_: str, role: str, zone: str, name: str, model, warnings,
                 rep) -> dict:
    """A model over its finished episodes (score.json's ``episodes``): the main score over those in the main set
    (every one without a selection), with do nothing, always max and R3 on the same tasks, and the quiet tasks' mean
    apart; rho, S and C over the same main-set episodes. Episodes on other dropped tasks are counted in a warning."""
    fin = [e for e in eps if e["finished"]]
    main = [e for e in fin if e.get("set") in ("main", None)]
    quiet = [e for e in fin if e.get("set") == "quiet"]
    other = len(fin) - len(main) - len(quiet)
    pooled = rep.pool_model(main) if main else {}
    sk = (pooled.get("skill") or {}).get("model") or {}
    sc = dict.fromkeys(SCORE_KEYS)
    if main and all("score" in e for e in main + quiet):
        pm, pq = rep.pool_score(main), rep.pool_score(quiet)
        sc.update(score=pm["mean"], score_se=pm.get("se"), score_raw=pm["mean_raw"], n_below_0=pm["n_below_0"],
                  n_quiet=len(quiet),
                  score_quiet=pq.get("mean"),
                  **{k: (pm.get("refs") or {}).get(ref) for k, ref in SCORE_REFS.items()})
    warn = list(warnings or [])
    if other:
        warn.append(f"{other} finished episode(s) on tasks outside the main set and the quiet tasks, not scored here")
    return {"track": "tier1", "label": label, "slice": slice_, "role": role, "zone": zone, "player": name,
            "name": name, "kind": "model", "model": model, "n": len(main), **sc,
            "rho": (pooled.get("rho") or {}).get("model"), "rho_se": (pooled.get("rho_se") or {}).get("model"),
            "S": sk.get("S"), "C": sk.get("C"), "C_idle": sk.get("C_idle"), "fa": sk.get("fa"),
            "fa_zone_hours": sk.get("fa_zone_hours"), "warnings": "; ".join(warn)}


def leaderboard(seasons: list[dict], real_lb: list[dict], rep) -> list[dict]:
    lb: list[dict] = []
    for s in seasons:
        lb += ref_rows(s["rows"], s["label"], s["name"], s["role"], s["zone"], s.get("sets"))
        for m in s["models"]:
            sc = m["score"]
            lb.append(model_lb_row(sc["episodes"], s["label"], s["name"], s["role"], s["zone"], m["label"],
                                   ", ".join(sc.get("models") or []), sc.get("warnings"), rep))
    for role in HSN.ROLES:
        grp = [s for s in seasons if s["role"] == role]
        if len(grp) < 2:              # one season: its own rows already say it
            continue
        label = "DRY RUN" if any(s["label"] == "DRY RUN" for s in grp) else "season"
        zones = ", ".join(sorted({s["zone"] for s in grp}))
        sets = None if all(s.get("sets") is None for s in grp) else {
            k: v for s in grp for k, v in (s.get("sets") or {r["episode_id"]: "main" for r in s["rows"]}).items()}
        lb += ref_rows([r for s in grp for r in s["rows"]], label, f"pooled {role}", role, zones, sets)
        by_label: dict[str, list] = {}
        for s in grp:
            for m in s["models"]:
                by_label.setdefault(m["label"], []).append((s, m))
        for name, items in by_label.items():
            eps = [e for _, m in items for e in m["score"]["episodes"]]
            if len(items) < len(grp):
                warn = [f"played {len(items)} of the {len(grp)} {role} seasons"]
            else:
                warn = []
            models = sorted({x for _, m in items for x in (m["score"].get("models") or [])})
            lb.append(model_lb_row(eps, label, f"pooled {role}", role, zones, name, ", ".join(models),
                                   warn + sorted({w for _, m in items for w in (m["score"].get("warnings") or [])}),
                                   rep))
    for r in real_lb:
        lb.append({"track": "real", "label": "real events", "slice": r["split"], "role": None, "zone": None,
                   "player": r["player"], "name": r["name"], "kind": r["kind"], "model": r.get("model"),
                   "n": r["n_events"], **dict.fromkeys(SCORE_KEYS), "rho": None, "rho_se": None, "S": r["S"],
                   "C": r["C"], "C_idle": r["C_idle"], "fa": r.get("fa"), "fa_zone_hours": r.get("fa_zone_hours"),
                   "warnings": ""})
    return lb


# ---------------------------------------------------------------- the card

def _f(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def _slices(rows: list[dict]) -> list[str]:
    out: list[str] = []
    for r in rows:
        if r["slice"] not in out:
            out.append(r["slice"])
    return out


def _pm(x, se, nd=3) -> str:
    if x is None:
        return "-"
    if not se:
        return f"{x:.{nd}f}"
    return f"{x:.{nd}f} ± " + (f"{se:.{nd}f}" if se >= 0.5 * 10 ** -nd else f"{se:.1g}")   # a tiny SE keeps a digit


def tier1_md(lb: list[dict]) -> str:
    """The simulated seasons' tables: the main score first when the rows carry it (rho's table otherwise, for seasons
    played before the score existed)."""
    rows = [r for r in lb if r["track"] == "tier1"]
    if not rows:
        return "_No season in this build._"
    if not any(r.get("score") is not None for r in rows):
        return rho_md(rows)
    out = []
    for sl in _slices(rows):
        sel = [r for r in rows if r["slice"] == sl]
        head = next((r for r in sel if r["kind"] == "reference"), sel[0])
        tag = " **(DRY RUN: not a result)**" if head["label"] == "DRY RUN" else ""
        title = f"**{sl}** ({head['role']}; {head['zone']}; {head['n']} tasks in the main set for the references){tag}"
        cols = ("| Player | Score (± SE) | Before the floor at 0 | Tasks below 0 | Do nothing | Always max | "
                "R3 forecast rule | Tasks | rho (± SE) | S on simulated truth | C (de) |")
        out += [title, "", cols, "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in sorted(sel, key=lambda r: (r["kind"] != "model", -(r["score"] if r["score"] is not None else -9e9))):
            warn = f" ⚠ {r['warnings']}" if r["warnings"] else ""
            nb = "-" if r.get("n_below_0") is None else r["n_below_0"]
            out.append(f"| {r['name']}{warn} | {_pm(r['score'], r['score_se'])} | {_f(r['score_raw'])} | {nb} | "
                       f"{_f(r['score_idle'])} | "
                       f"{_f(r['score_max'])} | {_f(r['score_r3'])} | {r['n']} | {_pm(r['rho'], r['rho_se'])} | "
                       f"{_f(r['S'])} | {_f(r['C'], 1)} |")
        quiet = [r for r in sel if r.get("score_quiet") is not None]
        if quiet:
            out += ["", "Quiet tasks, not in the score above:", "", "| Player | Score on the quiet tasks | Quiet tasks |",
                    "|---|---:|---:|"]
            for r in sorted(quiet, key=lambda r: (r["kind"] != "model", -r["score_quiet"])):
                out.append(f"| {r['name']} | {_f(r['score_quiet'])} | {r['n_quiet']} |")
        out.append("")
    return "\n".join(out)


def rho_md(rows: list[dict]) -> str:
    """rho's table, for seasons whose rows carry no main score."""
    out = []
    for sl in _slices(rows):
        sel = [r for r in rows if r["slice"] == sl]
        head = sel[0]
        tag = " **(DRY RUN: not a result)**" if head["label"] == "DRY RUN" else ""
        out += [f"**{sl}** ({head['role']}; {head['zone']}; {head['n']} episodes for the references){tag}", "",
                "| Player | rho (± SE) | S on simulated truth | C (de) | C(idle) (de) | Episodes |",
                "|---|---:|---:|---:|---:|---:|"]
        for r in sorted(sel, key=lambda r: (r["kind"] != "model", r["rho"] if r["rho"] is not None else 9e9)):
            rho = "-" if r["rho"] is None else f"{r['rho']:.3f}" + ("" if not r["rho_se"] else f" ± {r['rho_se']:.3f}")
            warn = f" ⚠ {r['warnings']}" if r["warnings"] else ""
            out.append(f"| {r['name']}{warn} | {rho} | {_f(r['S'])} | {_f(r['C'], 1)} | {_f(r['C_idle'], 1)} | {r['n']} |")
        out.append("")
    return "\n".join(out)


def selection_public(selection: dict | None) -> dict | None:
    """The hidden selection's public summary: the rule and the counts per season, without the seed or the tasks."""
    if selection is None:
        return None
    keep = ("season", "n_labelled", "n_unlabelled", "n_main", "n_dropped", "quiet_quota", "n_quiet", "shortfall")
    return {**{k: selection.get(k) for k in SELECTION_PUBLIC},
            "seasons": [{k: x.get(k) for k in keep if k in x} for x in selection.get("seasons") or []]}


def selection_md(seasons: list[dict], selection: dict | None) -> str:
    """The card's task selection table: per season, the labelled tasks, the main set and the quiet tasks."""
    if selection is None:
        return "_No task selection in this build: every task counts in the main set._"
    by = {x["season"]: x for x in selection["seasons"]}
    out = ["| Season | Source zone | Labelled tasks | Main set | Quiet tasks | Quiet tasks missing |",
           "|---|---|---:|---:|---:|---:|"]
    for s in seasons:
        x = by.get(s["name"])
        if x is None:
            out.append(f"| `{s['name']}` | {s['zone']} | not in the selection | | | |")
            continue
        out.append(f"| `{s['name']}` | {s['zone']} | {x['n_labelled']:,} | {x['n_main']:,} | {x['n_quiet']:,} | "
                   f"{x['shortfall']:,} |")
    return "\n".join(out)


def real_md(lb: list[dict]) -> str:
    rows = [r for r in lb if r["track"] == "real"]
    if not rows:
        return "_The real-event track is not in this build._"
    out = ["| Slice | Player | S (pooled) | C (de) | C(idle) (de) | Events |", "|---|---|---:|---:|---:|---:|"]
    for r in rows:
        out.append(f"| {r['slice']} | {r['name']} | {_f(r['S'])} | {_f(r['C'], 2)} | {_f(r['C_idle'], 2)} | {r['n']} |")
    return "\n".join(out)


def _and(xs: list[str]) -> str:
    return "none" if not xs else xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def zones_md(seasons: list[dict], deferred: list[dict]) -> str:
    """The zones the release holds, by role, and the zones deferred with their reasons (from the config)."""
    train = [s["zone"] for s in seasons if s["role"] == "train"]
    held = [s["zone"] for s in seasons if s["role"] == "held-out"]
    out = f"Train: {_and(train)}. Held out: {_and(held)}."
    for d in deferred:
        out += f" {d['zone']} ({d['role'].replace('-', ' ')}) is not in this release: {d['reason'].rstrip('.')}."
    return out


def seasons_md(seasons: list[dict], deferred: list[dict] | None = None) -> str:
    out = ["| Season | Source zone | Role | Episodes published (of the season) | Truth mode | Oracle tables | rho(R3) on the season | Label | Note |",
           "|---|---|---|---:|---|---|---:|---|---|"]
    for s in seasons:
        rp = s["report"]
        kinds = Counter(e["oracle"]["kind"] for e in s["index"]["episodes"])
        rho3 = (rp.get("rho") or {}).get("R3")
        out.append(f"| `{s['name']}` | {s['zone']} | {s['role']} | {s['index']['n_episodes']} "
                   f"({rp.get('n_episodes_manifest')}) | {rp.get('mode')} | "
                   + ", ".join(f"{v} {k}" for k, v in sorted(kinds.items())) + f" | {_f(rho3)} | {s['label']} | "
                   f"{(s.get('note') or '').replace('|', '/')} |")
    for d in deferred or []:
        out.append(f"| - | {d['zone']} | {d['role']} | not in this release | | | | | deferred: "
                   f"{d['reason'].replace('|', '/')} |")
    return "\n".join(out)


_TAKES = re.compile(r"^Takes [^.]*\. ")


def agent_tools(world: str) -> list[tuple[dict, str]]:
    """Every tool the agent of a simulated episode in ``world`` is given, in its order, as (the schema the agent gets,
    the clock cost as the card says it). The schemas are the presentation's own ``tool_specs`` (the seismic desk's
    six included in v3s1); the costs are the session's (``session.COSTS_S``) and the desk's (``desk.COSTS_S``; a
    W-phase run takes its own time, the measured run times' range)."""
    from tsunamisim_core.session import COSTS_S

    PRES = HSN.presentation(world)
    desk = {}
    if world == "v3s1":
        from tsunamisim_v3.seismic import desk as DK
        from tsunamisim_v3.seismic.tools import wphase as WP

        q = WP.RUN_TIME_QUANTILES_S
        desk = {**{n: (f"{c / 60:g} min" if c % 30 == 0 else f"{c:g} s") if c else "none"
                   for n, c in DK.COSTS_S.items()},
                DK.WPHASE: f"{q[0]:.0f}–{q[-1]:.0f} s ({DK.WPHASE_EARLY_S} s when it is too early)"}
    out = []
    for t in PRES.tool_specs():
        n = t["function"]["name"]
        if n in desk:
            out.append((t, desk[n]))
        else:
            c = COSTS_S.get(PRES.NAMES.get(n, n), 0)
            out.append((t, "none" if c == 0 else f"{c / 60:g} min"))
    return out


def tool_rows(tools: list[tuple[dict, str]]) -> list[str]:
    """One table row per tool: its call as the agent sees it (optional arguments marked ?), its clock cost and what it
    returns (the agent's description, less the time it takes, which the cost column gives, and less a leading copy
    of the call)."""
    out = []
    for t, cost in tools:
        fn = t["function"]
        args = ", ".join(f"{k}?" if k not in fn["parameters"].get("required", []) else k
                         for k in fn["parameters"]["properties"])
        desc = re.sub(rf"^{re.escape(fn['name'])}\([^)]*\): ", "", _TAKES.sub("", fn["description"])).replace("|", "/")
        out.append(f"| `{fn['name']}({args})` | {cost} | {desc} |")
    return out


def tools_md(world: str = "v2t1") -> str:
    """The card's table of every tool the agent of a simulated episode is given (``agent_tools``)."""
    return "\n".join(["| Tool (as the agent sees it) | Clock cost | Returns |", "|---|---|---|",
                      *tool_rows(agent_tools(world))])


def seismic_tools_md() -> str:
    """The README's table of the seismic desk's tools (``README.md``, "Seismic tools"), from the same schemas."""
    from tsunamisim_v3.seismic import desk as DK

    return "\n".join(["| Tool | Clock cost | What it returns |", "|---|---:|---|",
                      *tool_rows([x for x in agent_tools("v3s1") if x[0]["function"]["name"] in DK.TOOLS])])


def card_world(seasons: list[dict]) -> str:
    """The one world of a card's simulated seasons (their tools table describes it)."""
    worlds = {s.get("world", "v2t1") for s in seasons}
    if len(worlds) > 1:
        raise SystemExit(f"seasons of different worlds in one card ({sorted(worlds)}): one tools table cannot "
                         "describe them all")
    return worlds.pop() if worlds else "v2t1"


def inside_md(seasons: list[dict], real: dict | None, n_manifest: int, n_members: int) -> str:
    lines = ["| Path | What |", "|---|---|",
             "| `leaderboard.csv`, `leaderboard.json` | the simulated seasons' score (main set, with do nothing, always max and R3 on the same tasks, and the quiet tasks apart), then rho and S, per season and pooled over the train and held-out seasons; S per slice on the real-event track (the default config, `leaderboard`). `leaderboard.json` also holds the task selection's rule and counts |",
             "| `seasons/<season>/season_index.json` | the season's public index: episode ids, play order, oracle tables and their sha256, the hash of `root/events.json` |",
             "| `seasons/<season>/rows.jsonl` | per episode, each reference's regret R, posterior expected cost EC, realised cost C, C(idle), stratum and false-alarm cost"
             + (", each reference's score and the episode's idle regret R_idle"
                if any("score_version" in r for s in seasons for r in s["rows"]) else "")
             + (", and its task set (`main`, `quiet` or `dropped`)" if any(s.get("sets") for s in seasons) else "")
             + " (the `seasons` config) |",
             "| `seasons/<season>/root/` | `events.json`, `zones.json`, `gauges_extra.json` and `events-NNNNN.tar.gz`: the event folders the session plays (earthquake solutions, gauge and DART records, truth) |",
             "| `seasons/<season>/oracle/oracle-NNNNN.tar` | the oracle's tables per episode (`.npz`: posterior probabilities per zone, threshold and scored minute) |",
             f"| `seasons/<season>/files.jsonl.gz` | one row per file inside the shards ({n_members} in this build): path, shard, sha256, bytes, source, licence, `nc` |",
             "| `seasons/<season>/tasks/` | `task_common.json` (system prompt, tools, settings, as the agent sees them) and `pages.jsonl` (each episode's first page, as the agent sees it) |",
             "| `seasons/<season>/models/<label>/` | `results.jsonl`, the episode logs (`episodes/*.json.gz`; the seismic desk's answers longer than 4 kB, as the agent received them, in `episodes/*.shown.json.gz`) and `score.json` (score and regret per episode and pooled, from `scripts/v2_season_report.py score-logs`) |",
             "| `seasons/<season>/report.json`, `sbc.json` | the season report (rho of the references, the headroom gate, cost calibration) and the oracle's calibration check |"]
    if any(s.get("seismic") for s in seasons):
        lines += ["| `seasons/<season>/seismic/seismic-NNNNN.tar` | the seismograms per episode (`stations.json`, `w.npz`, `p.npz`; `scripts/hub_seismic.py` reads them). Large: download them only if you need them |"]
    if real:
        lines += ["| `real/` | the real-event track: `tasks/`, `results/<split>.jsonl`, `runs/<run>/`, `leaderboard.csv`, and `data/` (the events, zones, gauges, DARTs, truth and the forecast engine's grid, with `data/manifest.json`) |"]
    lines += ["| `data/v2/` | the pinned inputs of the simulated track: fault bases, prior, emulator and noise parameters, Green's-function and catalogue manifests, the published finite-fault sources |",
              f"| `manifest.json` | {n_manifest} rows, one per file of the dataset (a shard is one row; its members are in the season's `files.jsonl.gz`): sha256, bytes, source, source URL, licence, `nc`, and the terms text and removal note where they apply |",
              "| `NOTICE`, `LICENSE-data`, `LICENSES/` | the attributions, the data terms per source and the licence texts |"]
    lines += ["", "```bash", f"git clone {REPO} && cd agentenv-tsunamisim-plugin",
              "uv venv --python 3.11 .venv && uv pip install -e '.[dev]'",
              "# a season back as a playable folder (event folders, oracle tables, play rows):",
              ".venv/bin/python scripts/hub_seasons.py unpack --dataset <this dataset> --season <season> --dest seasons/<season>",
              "# score your own model's logs (the score, regret and cost), beside the references on the same tasks:",
              ".venv/bin/python scripts/v2_season_report.py score-logs --season <season> --out seasons/<season> --runs runs/<run>"
              + (" \\" if any(s.get("sets") for s in seasons) else "")]
    if any(s.get("sets") for s in seasons):
        lines += ["    --selection seasons/<season>/selection.json     # the published task sets: the headline is the main set's"]
    lines += ["```"]
    return "\n".join(lines)


def networks_md() -> str:
    """The seismic networks behind the background noise: citation, DOI and terms (hub/v3/networks.json)."""
    import hub_seismic as SEIS

    d = json.loads(SEIS.NETWORKS.read_text())
    out = ["| Network | Stations | Citation | Terms |", "|---|---:|---|---|"]
    for n in d["networks"]:
        out.append(f"| {n['code']} | {n['stations']} | {n['citation']} "
                   f"[doi:{n['doi']}](https://doi.org/{n['doi']}) | {n['licence']} |")
    out += ["", d["archive_acknowledgement"]]
    out += [n["acknowledgement"] for n in d["networks"] if n.get("acknowledgement")]
    return "\n".join(out)


def seismograms_md(seasons: list[dict]) -> str:
    """How many episodes have their seismograms here, per season, and their size (from the build)."""
    out = ["| Season | Episodes with seismograms | Shards | Size (GB) |", "|---|---:|---:|---:|"]
    for s in seasons:
        q = s.get("seismic") or {"episodes": 0, "shards": 0, "bytes": 0}
        out.append(f"| `{s['name']}` | {q['episodes']:,} of {s['index']['n_episodes']:,} | {q['shards']} | "
                   f"{q['bytes'] / 1e9:.2f}{' (STAND-IN data)' if q.get('stand_in') else ''} |")
    return "\n".join(out)


def licences_md(manifest: list[dict], members: Counter) -> str:
    cnt = Counter()
    for r in manifest:
        cnt[(r["licence"], r["nc"])] += 1
    for (lic, nc), n in members.items():
        cnt[(lic, nc)] += n
    out = ["| Licence | nc | Files |", "|---|---|---:|"]
    for (lic, nc), n in sorted(cnt.items(), key=lambda kv: -kv[1]):
        out.append(f"| {lic.replace('|', '/')} | {'yes' if nc else 'no'} | {n} |")
    rem = sum(1 for r in manifest if r.get("removal_note"))
    out += ["", (f"{rem} file(s) carry a removal note (bundled without an explicit licence, or against the source's "
                 "terms, at the maintainer's decision); each is withdrawn on the rights holder's request, and its "
                 "citation, source URL and SHA-256 stay in `manifest.json`.")]
    return "\n".join(out)


def known_gaps_md(path: Path = KNOWN_GAPS) -> str:
    """docs/v3/known-gaps.md without its title: the card carries the same text as the repository."""
    title, _, text = path.read_text().partition("\n")
    if title.strip() != "# Known gaps" or not text.strip():
        raise SystemExit(f"{path}: expected the title '# Known gaps' and a text under it")
    return text.strip()


def card(lb, seasons, real, manifest, members, n_members, allow_placeholders: bool, configs: list[str],
         n_episodes: int, deferred: list[dict] | None = None, template: Path = CARD,
         selection: dict | None = None) -> str:
    body = template.read_text()
    blocks = {"leaderboard_tier1": tier1_md(lb), "leaderboard_real": real_md(lb),
              "seasons": seasons_md(seasons, deferred), "zones": zones_md(seasons, deferred or []),
              "tools": tools_md(card_world(seasons)), "inside": inside_md(seasons, real, len(manifest), n_members),
              "licences": licences_md(manifest, members)}
    for k, v in blocks.items():
        marker = f"<!-- {k} -->"
        if marker not in body:
            raise SystemExit(f"card template has no {marker}")
        body = body.replace(marker, v)
    for k, f in (("networks", networks_md), ("seismograms", lambda: seismograms_md(seasons))):
        if f"<!-- {k} -->" in body:                      # only a card with a seismic desk has these
            body = body.replace(f"<!-- {k} -->", f())
    if "<!-- known_gaps -->" in body:
        body = body.replace("<!-- known_gaps -->", known_gaps_md())
    if "<!-- task_selection -->" in body:              # only a card with the main score has it
        body = body.replace("<!-- task_selection -->", selection_md(seasons, selection))
    left = sorted(set(HSN.PLACEHOLDER.findall(body)))
    if left and not allow_placeholders:
        raise SystemExit(f"the card has unfilled placeholders: {', '.join(left)} (scripts/hub_placeholders.py fill, "
                         "or --allow-placeholders for a draft)")
    return YAML.format(size=size_category(n_episodes), configs="\n".join(configs)) + body


# ---------------------------------------------------------------- the seismograms

def check_seismic(dirs: list[Path]) -> list[dict]:
    """hub_seismic.check_event on every published event, in parallel processes ($HUB_WORKERS, as the shards)."""
    import hub_seismic as SEIS

    n = int(os.environ.get("HUB_WORKERS") or min(32, os.cpu_count() or 1))
    if n <= 1 or len(dirs) < 2:
        return [SEIS.check_event(d) for d in dirs]
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=min(n, len(dirs))) as ex:
        return list(ex.map(SEIS.check_event, dirs, chunksize=max(1, len(dirs) // (8 * n))))


# ---------------------------------------------------------------- data/v2 and the manifest

def tracked(prefix: str) -> list[str]:
    try:
        out = subprocess.run(["git", "ls-files", prefix], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        files = [ln for ln in out.splitlines() if ln.strip()]
    except (OSError, subprocess.CalledProcessError):
        files = []
    if not files:
        files = [p.relative_to(ROOT).as_posix() for p in rel_sorted_files(ROOT / prefix)
                 if "__pycache__" not in p.parts and p.name != ".DS_Store"]
    return sorted(files)


def manifest_rows(out: Path, rules: dict, pub: dict, shard_rows: dict[str, dict], real_rows: dict[str, dict]) -> list[dict]:
    rows = []
    for p in rel_sorted_files(out):
        rel = p.relative_to(out).as_posix()
        if rel == "manifest.json":
            continue
        if rel.startswith("seasons/"):
            HSN.assert_public(rel.split("/", 2)[2])           # a season's own path never names a private file
        base = {"dataset_path": rel, "repo_path": None, "sha256": HSN.sha256_file(p), "bytes": p.stat().st_size}
        if rel in shard_rows:
            row = {**base, **shard_rows[rel]}
        elif rel.startswith("real/data/") and rel[len("real/"):] in real_rows:
            r = real_rows[rel[len("real/"):]]
            row = {**base, "repo_path": r.get("path"), "source": r.get("source"), "source_url": r.get("source_url"),
                   "licence": r.get("licence"), "nc": bool(r.get("nc"))}
        elif rel.startswith(("data/v2/", "data/v3/", "hub/v3/")):
            row = {**base, "repo_path": rel, **HSN.licence_row(rel, p, rules, pub)}
        elif rel.startswith("LICENSES/"):
            row = {**base, "source": "the licences' own texts, unchanged", "source_url": REPO,
                   "licence": "the licence texts themselves, copied verbatim as their publishers allow", "nc": False}
        elif (rel in ("NOTICE", "LICENSE-data", "real/data/LICENSE", "real/NOTICE", "real/data/manifest.json")
              or rel.startswith("real/data/manifest.d/")):
            row = {**base, "source": "TsunamiSimEnv: the attributions, the data terms per source and the real-event "
                                     "track's manifest", "source_url": REPO,
                   "licence": "Apache-2.0 (the texts; each source's own terms are quoted as stated)", "nc": False}
        else:
            row = {**base, **HSN.licence_row(rel, p, rules, pub)}
        rows.append(row)
    return rows


# ---------------------------------------------------------------- build

def build(cfg: dict, out: Path, allow_placeholders: bool = False, with_data: bool = True, tasks="all",
          quiet: bool = False) -> dict:
    import hub_dataset as HD
    import v2_season_report as rep

    if not allow_placeholders:
        HSN.require_filled(cfg)
    hub = Path(cfg.get("hub") or HSN.HUB)
    rules = HSN.load_licence_rules(hub / "licences.json")
    pub = HSN.published_sources()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    release = bool(cfg.get("release"))
    selection = rep.load_selection(cfg["selection"]) if cfg.get("selection") else None
    shard_rows: dict[str, dict] = {}
    seasons, member_lic, n_members, n_episodes = [], Counter(), 0, 0
    with tempfile.TemporaryDirectory(prefix="hub-v2-stage-") as tmp:
        for spec in cfg["seasons"]:
            season = HSN.Season(spec)
            report = HSN.labelled_report(season, cfg)
            sel = season.select()
            stage = HSN.stage_public(season, sel, report, Path(tmp) / spec.name)
            index = HSN.read_json(stage / "season_index.json")
            label = "DRY RUN" if index["dry_run"] else "season"
            if release and label == "DRY RUN":
                raise SystemExit(f"season {spec.name} is a dry run: not for a release build")
            sd = out / "seasons" / spec.name
            (sd / "root").mkdir(parents=True)
            for f in HSN.ROOT_FILES:
                shutil.copy2(season.path(f"root/{f}"), sd / "root" / f)
            members, jobs = [], []
            for k, chunk in enumerate(HSN.chunks(sel, spec.episodes_per_shard)):
                for kind, name, files in (
                        ("events", f"root/events-{k:05d}.tar.gz",
                         [x for r in chunk for x in season.event_files(r["episode_id"])]),
                        ("oracle", f"oracle/oracle-{k:05d}.tar",
                         [(f"oracle/{r['episode_id']}.npz", r["oracle_path"]) for r in chunk])):
                    jobs.append((chunk, kind, name, files))
            seis_ids = season.seismic_ids(sel)
            checks = check_seismic([stage / "root" / "events" / e / "seismic" for e in seis_ids])
            stand_in = any(c["stand_in"] for c in checks)
            if release and stand_in:
                raise SystemExit(f"season {spec.name}: stand-in seismograms, not for a release build")
            for k, ids in enumerate(HSN.chunks(seis_ids, spec.seismic_per_shard)):
                jobs.append(([{"episode_id": e} for e in ids], "seismogram", f"seismic/seismic-{k:05d}.tar",
                             [x for e in ids for x in season.seismic_files(e, stage / "root")]))
            infos = HSN.write_tars([(files, sd / name, name.endswith(".gz")) for _c, _k, name, files in jobs])
            for (chunk, kind, name, files), info in zip(jobs, infos, strict=True):
                lic = Counter()
                for rel, p in files:
                    row = HSN.licence_row(f"seasons/{spec.name}/{rel}", p, rules, pub)
                    members.append({"path": rel, "shard": name, "sha256": HSN.sha256_file(p),
                                    "bytes": p.stat().st_size, **row})
                    lic[(row["licence"], row["nc"])] += 1
                    member_lic[(row["licence"], row["nc"])] += 1
                shard_rows[f"seasons/{spec.name}/{name}"] = {
                    "source": (f"Shard of season {spec.name}: {info['members']} {kind} files of {len(chunk)} "
                               f"episodes; each member's source and terms are in seasons/{spec.name}/files.jsonl.gz"),
                    "source_url": None,
                    "licence": ("mixed: " + "; ".join(f"{n} {lc}" for (lc, _nc), n in sorted(lic.items(),
                                                                                        key=lambda kv: -kv[1]))),
                    "nc": any(nc for (_lc, nc) in lic), "members": info["members"]}
            seis = None
            if spec.seismic is not None:
                shards = [i for (_c, kind, _n, _f), i in zip(jobs, infos, strict=True) if kind == "seismogram"]
                seis = {"episodes": len(seis_ids), "shards": len(shards), "bytes": sum(i["bytes"] for i in shards),
                        "stand_in": stand_in}
            n_members += len(members)
            (sd / "files.jsonl.gz").write_bytes(gz_bytes("".join(json.dumps(m, ensure_ascii=False) + "\n"
                                                                 for m in members).encode()))
            rows = [HSN.read_json(stage / "rows" / f"{r['episode_id']}.json") for r in sel]
            sets = rep.selection_sets(selection, spec.name) if selection is not None else None
            if sets is not None:
                missing = [r["episode_id"] for r in rows if r["episode_id"] not in sets]
                if missing:
                    raise SystemExit(f"season {spec.name}: {len(missing)} published episode(s) are not in the task "
                                     f"selection (another selection, or one made before these labels): {missing[:3]}")
                rows = [{**r, "set": sets[r["episode_id"]]} for r in rows]     # the scoring files carry it, as the stratum
            elif release and any("score_version" in r for r in rows):
                raise SystemExit(f"season {spec.name}: the main score needs the task selection (the config's "
                                 "\"selection\", scripts/v3_select_tasks.py) for a release build")
            (sd / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            shutil.copy2(stage / "season_index.json", sd / "season_index.json")
            (sd / "report.json").write_text(HSN.dumps(report))
            sbc = season.sbc()
            if sbc is not None:
                (sd / "sbc.json").write_text(HSN.dumps(sbc))
            common, pages = season_tasks(stage, sel, tasks, HSN.world_of(spec))
            if common is not None:
                (sd / "tasks").mkdir()
                (sd / "tasks" / "task_common.json").write_text(HSN.dumps(common))
                (sd / "tasks" / "pages.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n"
                                                                  for p in pages))
            models = []
            published = {r["episode_id"] for r in sel}
            for mr in spec.model_runs:
                models += model_run(stage, mr, published, rep, sd / "models", cfg["labels"], selection,
                                    HSN.world_of(spec))
            if release:
                bad = [(m["label"], m["score"]["warnings"]) for m in models if m["score"].get("warnings")]
                if bad:
                    raise SystemExit(f"season {spec.name}: model runs with warnings, not for a release: {bad}")
                unasked = [m["label"] for m in models
                           if not (m["score"].get("awareness_probe") or {}).get("asked")
                           or (m["score"].get("awareness_probe") or {}).get("not_asked")]
                if unasked:
                    raise SystemExit(f"season {spec.name}: model runs without the awareness probe (run_episode.py "
                                     f"--awareness-probe), not for a release: {unasked}")
            n_episodes += len(sel)
            seasons.append({"name": spec.name, "zone": spec.zone, "role": spec.role, "label": label, "report": report,
                            "index": index, "rows": rows, "models": models, "note": spec.note, "seismic": seis,
                            "sets": sets, "world": HSN.world_of(spec)})
            if not quiet:
                print(f"season {spec.name}: {len(sel)} episodes, {len(members)} shard members, {len(models)} model "
                      f"run(s) [{label}]", file=sys.stderr)
    real = None
    real_lb: list[dict] = []
    real_rows: dict[str, dict] = {}
    rt = cfg["real_track"]
    if rt.get("runs"):
        labels = {**cfg["labels"], **(rt.get("labels") or {})}
        real = HD.build(rt["runs"], out / "real", rt.get("data_root"), rt.get("gzip", "auto"), labels, None,
                        False, with_data, HD.CUTOFFS, HD.RECALL_DIR)
        (out / "real" / "README.md").unlink()
        real_lb = real["leaderboard"]
        if (out / "real" / "data" / "manifest.json").exists():
            for r in HSN.read_json(out / "real" / "data" / "manifest.json"):
                if r.get("dataset_path"):
                    real_rows[r["dataset_path"]] = r
        n_episodes += real["rows"]
    if with_data:
        extra = tracked("data/v3/seismic") + ["hub/v3/networks.json"] if any(s["seismic"] for s in seasons) else []
        for rel in tracked("data/v2") + extra:
            dst = out / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / rel, dst)
    for src, dst in ((ROOT / "NOTICE", out / "NOTICE"), (ROOT / "data" / "LICENSE", out / "LICENSE-data")):
        if src.exists():
            shutil.copy2(src, dst)
    shutil.copytree(ROOT / "LICENSES", out / "LICENSES")
    lb = leaderboard(seasons, real_lb, rep)
    with (out / "leaderboard.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LB_COLUMNS)
        w.writeheader()
        for r in lb:
            w.writerow({k: ("" if r.get(k) is None else r[k]) for k in LB_COLUMNS})
    scored = any(r.get("score") is not None for r in lb if r["track"] == "tier1")
    (out / "leaderboard.json").write_text(HSN.dumps({
        "metric": {"tier1": ("score: the mean over the main set's tasks of clip(1 - R / max(R_idle, 1), 0, 1) "
                             "(tsunamisim_v2.regret.task_score, v3-score-1; 1 is the oracle), with do nothing, always "
                             "max and R3 on the same tasks and the quiet tasks' mean apart; score_raw, the same mean "
                             "before the floor at 0 (1 - R / max(R_idle, 1)), and n_below_0, the tasks below 0; then rho = sum R(player) / "
                             "sum R(R0 idle) and V1 skill S = 1 - sum C / sum C(idle) on the simulated truth, over the "
                             "same main-set tasks" if scored else
                             "rho = sum R(player) / sum R(R0 idle) over the same episodes (tsunamisim_v2.regret), "
                             "with V1 skill S = 1 - sum C / sum C(idle) on the simulated truth"),
                   "real": "pooled skill S = 1 - sum C / sum C(idle) (tsunamisim_core.scoring.skill)"},
        "selection": selection_public(selection),
        "units": "de", "seasons": [{"name": s["name"], "zone": s["zone"], "role": s["role"], "label": s["label"],
                                    "note": s["note"], **({"seismograms": s["seismic"]} if s["seismic"] else {})}
                                   for s in seasons],
        "deferred": cfg.get("deferred") or [],
        "rows": lb}))
    configs = ["- config_name: leaderboard", "  default: true", "  data_files:", "  - split: all",
               "    path: leaderboard.csv"]
    if seasons:
        configs += ["- config_name: seasons", "  data_files:"]
        for s in seasons:
            configs += [f"  - split: {s['name']}", f"    path: seasons/{s['name']}/rows.jsonl"]
    if real and real.get("split_rows"):
        configs += ["- config_name: real_results", "  data_files:"]
        for sp in real["split_rows"]:
            configs += [f"  - split: {sp}", f"    path: real/results/{sp}.jsonl"]
    # the card needs the manifest's licence counts, and the manifest lists the card: write a draft card first
    (out / "README.md").write_text("draft\n")
    man = manifest_rows(out, rules, pub, shard_rows, real_rows)
    (out / "README.md").write_text(card(lb, seasons, real, man, member_lic, n_members, allow_placeholders, configs,
                                        n_episodes, cfg.get("deferred") or [], hub / "dataset" / "README.md",
                                        selection_public(selection)))
    man = manifest_rows(out, rules, pub, shard_rows, real_rows)
    (out / "manifest.json").write_text(HSN.dumps(man))
    return {"seasons": [{k: s[k] for k in ("name", "zone", "role", "label")} | {"n": s["index"]["n_episodes"],
                                                                                "models": [m["label"] for m in s["models"]]}
                        for s in seasons],
            "real": None if real is None else {"rows": real["rows"], "data_check": real["data_check"]},
            "leaderboard": lb, "manifest_rows": len(man), "shard_members": n_members,
            "placeholders_left": sorted(set(HSN.PLACEHOLDER.findall((out / "README.md").read_text())))}
