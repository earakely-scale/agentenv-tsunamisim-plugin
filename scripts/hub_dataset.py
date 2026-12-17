"""Build the Hugging Face dataset (tasks, the shipped data, the runs and the leaderboard) into a folder, to read
before anything is pushed. Nothing is uploaded.

    .venv/bin/python scripts/hub_dataset.py runs/refs [runs/<model-run> ...] [--out build/hf-dataset]
        [--data-root data/v1] [--gzip auto|all|none] [--label TAG=NAME ...] [--note TEXT] [--card-only] [--no-data]

Writes, under --out:

- README.md: the dataset card. The prose is hub/dataset/README.md; the script adds the YAML front matter (licence,
  tags, configs) and fills the generated blocks: the leaderboard, the tools table, the events, the file list, the data
  sources and the known gaps.
- leaderboard.csv / leaderboard.json: pooled skill S = 1 - sum C / sum C_idle per player and split
  (tsunamisim_core.scoring.skill), with C, miss, false-alarm cost, false-alarm zone-hours and S per stratum.
- results/<split>.jsonl: one row per episode with a fixed set of columns (the `results` config).
- runs/<run>/results.jsonl and runs/<run>/episodes/*.json[.gz]: the run folders as given, less duplicate rows for the
  same event and tag (the last row kept) and rows a later run folder replaces. Each row's `log` is its path in the
  dataset. --gzip auto gzips a run's episode logs when they total more than 8 MB (gzip mtime 0: reproducible bytes).
- tasks/<event_id>.json: what the agent knows when it is paged (task id, origin time, page time, horizon, settings,
  zones, tools, system prompt and the page message). No truth, no epicentre, no magnitude.
- data/: a copy of data/v1 plus data/manifest.json, the rows of data/v1/manifest.d/*.json merged, each checked
  against the file's bytes and sha256 (the check is reported, nothing is rewritten).

When the same (event, tag) appears in several run folders, the last folder given wins."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import hub_space as HS

from tsunamisim_core import data as D
from tsunamisim_core import paths
from tsunamisim_core.scoring import skill

CARD = ROOT / "hub" / "dataset" / "README.md"
REPO = HS.REPO
DATASET = HS.DATASET
SPACE = "https://huggingface.co/spaces/earakely-scale/TsunamiSimEnv-AgentEnv"
SPLITS = ("eval", "dev", "showcase")
GZIP_AUTO_BYTES = 8 * 1024 * 1024
RESULT_COLUMNS = ("run", "task_id", "event_id", "split", "player", "name", "kind", "policy", "model",
                  "reasoning_effort", "end_reason", "n_turns", "n_tool_calls", "n_products", "C", "miss", "fa",
                  "fa_zone_hours", "C_idle", "S_event", "stratum", "has_truth", "wall_s", "prompt_tokens",
                  "completion_tokens", "reasoning_tokens", "api_calls", "error", "log")
LB_COLUMNS = ("split", "player", "name", "kind", "model", "n_events", "S", "C", "C_idle", "miss", "fa",
              "fa_zone_hours", "S_threat", "S_advisory", "n_null", "fa_null", "runs")
TRUTH_KEYS = ("H2", "Z", "T_z", "T_end", "observed", "truth", "mw_final", "comcat_id", "lat", "lon", "depth_km")
YAML = """---
license: cc-by-nc-4.0
pretty_name: 'TsunamiSimEnv: the PTWC tsunami warning desk on real events'
language:
- en
task_categories:
- reinforcement-learning
- text-generation
size_categories:
- n<1K
tags:
- tsunami
- agents
- reinforcement-learning
- agentenv
- earth-science
- tool-use
- simulation
- real-world-data
- natural-hazards
configs:
{configs}
---

"""


# ---------------------------------------------------------------- runs and results

def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]


def load_results(run_dirs: list[Path]) -> tuple[list[dict], dict]:
    """Rows of every run's results.jsonl (episode logs stand in when it is missing), deduplicated by (event, tag):
    within a run the last row wins, across runs the last run wins. Returns (rows, stats)."""
    from tsunamisim_core.logs import result_row

    by_key: dict[tuple, dict] = {}
    stats = {"rows_read": 0, "duplicates_dropped": 0, "replaced_across_runs": 0, "score_mismatches": []}
    for rd in run_dirs:
        p = rd / "results.jsonl"
        if p.exists():
            rows = read_jsonl(p)
        else:
            rows = []
            for lp in sorted((rd / "episodes").glob("*.json")):
                log = json.loads(lp.read_text())
                rows.append({**result_row(log), "log": f"episodes/{lp.name}"})
        stats["rows_read"] += len(rows)
        seen: dict[tuple, dict] = {}
        for r in rows:
            k = (r["event_id"], r["tag"])
            if k in seen:
                stats["duplicates_dropped"] += 1
            seen[k] = {**r, "_run": rd.name, "_run_dir": str(rd)}
        for k, r in seen.items():
            if k in by_key:
                stats["replaced_across_runs"] += 1
            by_key[k] = r
    for r in by_key.values():
        lp = Path(r["_run_dir"]) / (r.get("log") or f"episodes/{r['event_id']}.{r['tag']}.json")
        if lp.exists():
            log = json.loads(lp.read_text())
            if log.get("reasoning_effort") and not r.get("reasoning_effort"):
                r["reasoning_effort"] = log["reasoning_effort"]
            sc = log.get("score") or {}
            if sc.get("C") is not None and r.get("C") is not None and abs(sc["C"] - r["C"]) > 1e-6:
                stats["score_mismatches"].append(f"{r['event_id']}.{r['tag']}: results C {r['C']} != log C {sc['C']}")
    rows = sorted(by_key.values(), key=lambda r: (SPLITS.index(r["split"]) if r["split"] in SPLITS else 9,
                                                  r["event_id"], r["tag"]))
    return rows, stats


def normalize(r: dict, labels: dict | None, log_path: str | None) -> dict:
    u = r.get("usage") or {}
    effort = r.get("reasoning_effort")
    out = {
        "run": r["_run"], "task_id": r.get("task_id"), "event_id": r["event_id"], "split": r.get("split"),
        "player": r["tag"], "name": HS.player_name(r["tag"], r.get("policy"), r.get("model"), effort, labels),
        "kind": "model" if r.get("policy") == "model" else "reference", "policy": r.get("policy"),
        "model": r.get("model"), "reasoning_effort": effort, "end_reason": r.get("end_reason"),
        "n_turns": r.get("n_turns"), "n_tool_calls": r.get("n_tool_calls"), "n_products": r.get("n_products"),
        "C": r.get("C"), "miss": r.get("miss"), "fa": r.get("fa"), "fa_zone_hours": r.get("fa_zone_hours"),
        "C_idle": r.get("C_idle"), "S_event": r.get("S_event"), "stratum": r.get("stratum"),
        "has_truth": r.get("has_truth"), "wall_s": r.get("wall_s"),
        "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
        "reasoning_tokens": u.get("reasoning_tokens"), "api_calls": u.get("calls"),
        "error": r.get("error"), "log": log_path,
    }
    for k in ("C", "miss", "fa", "C_idle", "S_event"):
        if out[k] is not None:
            out[k] = float(out[k])
    if out["fa_zone_hours"] is not None:
        out["fa_zone_hours"] = float(out["fa_zone_hours"])
    if out["wall_s"] is not None:
        out["wall_s"] = float(out["wall_s"])
    return {k: out[k] for k in RESULT_COLUMNS}


def leaderboard(rows: list[dict]) -> list[dict]:
    """Pooled skill per (split, player) over the normalized result rows."""
    groups: dict[tuple, list] = defaultdict(list)
    for r in rows:
        if r["C"] is None or r["C_idle"] is None:
            continue
        groups[(r["split"], r["player"])].append(r)
    out = []
    for (split, player), rs in groups.items():
        sk = skill([{"C": r["C"], "C_idle": r["C_idle"], "stratum": r["stratum"], "fa": r["fa"] or 0.0,
                     "fa_zone_hours": r["fa_zone_hours"] or 0.0} for r in rs])
        o = sk["overall"]
        live = [r for r in rs if (r["C_idle"] or 0) > 0]
        s_live = (round(sum(max(-1.0, 1.0 - r["C"] / r["C_idle"]) for r in live) / len(live), 4) if live else None)
        out.append({"S_mean_live": s_live, "n_live": len(live),"split": split, "player": player, "name": rs[0]["name"], "kind": rs[0]["kind"],
                    "model": rs[0]["model"], "n_events": o["n"], "S": o["S"], "C": o["C"], "C_idle": o["C_idle"],
                    "miss": round(sum(r["miss"] or 0.0 for r in rs), 4), "fa": o["fa"],
                    "fa_zone_hours": o["fa_zone_hours"], "S_threat": sk["threat"]["S"],
                    "S_advisory": sk["advisory"]["S"], "n_null": sk["null"]["n"], "fa_null": sk["null"]["fa"],
                    "runs": " ".join(sorted({r["run"] for r in rs}))})
    out.sort(key=lambda r: (SPLITS.index(r["split"]) if r["split"] in SPLITS else 9,
                            -(r["S"] if r["S"] is not None else -1e9), r["C"], r["player"]))
    return out


# ---------------------------------------------------------------- tasks

def task_record(root: Path, event_id: str) -> dict:
    """What the agent knows when it is paged: nothing from truth, no epicentre, no magnitude."""
    from tsunamisim_core.prompt import system_prompt
    from tsunamisim_core.session import Session
    from tsunamisim_core.tools import tool_specs

    s = Session(event_id, root)
    st = {k: v for k, v in s.settings.items() if k not in ("forecast_module", "forecast_params")}
    st.setdefault("max_tool_calls", 400)
    zones = [{k: z.get(k) for k in ("zone_id", "name", "region", "country", "lat", "lon", "gauges", "population")}
             for z in s.zones]
    return {"task_id": f"tsunamisim-v1/{event_id}", "event_id": event_id, "split": s.event["split"],
            "origin_utc": s.event["origin_utc"], "page_utc": D.epoch_to_iso(s.t_start),
            "horizon_utc": D.epoch_to_iso(s.horizon), "settings": st, "zones": zones, "tools": tool_specs(),
            "system_prompt": system_prompt(s.zones, s.settings), "page_message": s.wakes[0]["digest"]}


def truth_leaks(task: dict) -> list[str]:
    """Keys that must never be in a task file (truth, the final solution); checked recursively."""
    bad = []

    def walk(o, where):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in TRUTH_KEYS and where != "zones":
                    bad.append(f"{where}.{k}")
                walk(v, k if where != "zones" else "zone")
        elif isinstance(o, list):
            for v in o:
                walk(v, where)

    walk({k: v for k, v in task.items() if k != "tools"}, "task")
    return bad


# ---------------------------------------------------------------- data and manifest

def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def merged_manifest(root: Path) -> tuple[list[dict], dict]:
    rows = []
    for p in sorted((root / "manifest.d").glob("*.json")):
        part = json.loads(p.read_text())
        rows += part if isinstance(part, list) else part.get("files", [])
    repo = root.parent.parent
    seen, check = set(), {"rows": len(rows), "duplicates": 0, "missing": [], "mismatch": [], "not_in_manifest": []}
    out = []
    for r in sorted(rows, key=lambda r: r["path"]):
        if r["path"] in seen:
            check["duplicates"] += 1
            continue
        seen.add(r["path"])
        fp = repo / r["path"]
        rel_v1 = Path(r["path"]).relative_to("data/v1") if r["path"].startswith("data/v1/") else None
        row = {**r, "dataset_path": f"data/{rel_v1.as_posix()}" if rel_v1 else None}
        if not fp.exists():
            check["missing"].append(r["path"])
        elif fp.stat().st_size != r.get("bytes") or sha256(fp) != r.get("sha256"):
            check["mismatch"].append(r["path"])
        out.append(row)
    for fp in sorted(root.rglob("*")):
        if fp.is_file() and "manifest.d" not in fp.parts and fp.name != ".DS_Store" and "__pycache__" not in fp.parts:
            rp = fp.relative_to(repo).as_posix()
            if rp not in seen:
                check["not_in_manifest"].append(rp)
    return out, check


def gz_bytes(raw: bytes) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0, compresslevel=9) as f:
        f.write(raw)
    return buf.getvalue()


# ---------------------------------------------------------------- the card

def _f(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def leaderboard_md(lb: list[dict], rows: list[dict], note: str | None) -> str:
    parts = []
    strata = {}
    for r in rows:
        strata.setdefault(r["split"], {})[r["event_id"]] = r["stratum"]
    titles = {"eval": "Held-out events (eval, 2025-2026)", "dev": "Development events (dev)",
              "showcase": "Showcase (2011 Tohoku; never in a headline)"}
    for split in SPLITS:
        sel = [r for r in lb if r["split"] == split]
        if not sel:
            continue
        cnt = Counter(strata.get(split, {}).values())
        live = sorted(e for e, s in strata.get(split, {}).items() if s != "null")
        n_ev = len(strata.get(split, {}))
        parts.append(f"**{titles[split]}:** {n_ev} event{'s' if n_ev != 1 else ''}, {cnt.get('threat', 0)} threat, "
                     f"{cnt.get('advisory', 0)} advisory, {cnt.get('null', 0)} null"
                     + (f"; idle has a cost only on {', '.join(live)}" if live and cnt.get("null") else "") + ".")
        parts.append("")
        parts.append("| Player | Events | S | Mean S, non-null | C | C(idle) | Miss | False alarm | FA zone-h | S threat "
                     "| S advisory | FA on null events |")
        parts.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in sel:
            parts.append(f"| {r['name']} | {r['n_events']} | {_f(r['S'])} | {_f(r['S_mean_live'])} | {_f(r['C'], 2)} "
                         f"| {_f(r['C_idle'], 2)} "
                         f"| {_f(r['miss'], 2)} | {_f(r['fa'], 2)} | {_f(r['fa_zone_hours'], 1)} | "
                         f"{_f(r['S_threat'])} | {_f(r['S_advisory'])} | {_f(r['fa_null'], 2)} |")
        parts.append("")
    runs = sorted({r["run"] for r in rows})
    parts.append(f"From the run folders {', '.join(f'`{x}`' for x in runs)} ({len(rows)} episodes). "
                 "S = 1 - Σ C / Σ C(idle) pooled over the split's events; C, miss and false-alarm costs are summed. "
                 "Mean S, non-null = the mean of per-event S over events where idling has a cost (each clipped at -1): "
                 "pooled S is dominated by the largest event (Kamchatka 2025 holds 98% of the eval idle cost), so read "
                 "both, and the false-alarm cost on null events. Each row is one run of each event. In the `leaderboard` and `results` configs.")
    if note:
        parts += ["", note]
    return "\n".join(parts)


def tools_md() -> str:
    from tsunamisim_core.session import COSTS_S
    from tsunamisim_core.tools import tool_specs

    out = ["| Tool | Cost | Returns |", "|---|---|---|"]
    for t in tool_specs():
        fn = t["function"]
        args = ", ".join(f"{k}?" if k not in fn["parameters"].get("required", []) else k
                         for k in fn["parameters"]["properties"])
        desc = fn["description"]
        for pre in ("Free. ", "Costs "):
            if desc.startswith(pre):
                desc = desc[len(pre):] if pre == "Free. " else desc.split(". ", 1)[1]
        c = COSTS_S.get(fn["name"], 0)
        cost = "free" if c == 0 else f"{c / 60:g} min"
        out.append(f"| `{fn['name']}({args})` | {cost} | {desc.replace('|', '/')} |")
    return "\n".join(out)


def comcat_in_real_time(root: Path, ev: dict) -> bool:
    """As the session decides (session.py): some non-PTWC ComCat version released within 24 h of the origin."""
    from tsunamisim_core.session import DEFAULTS

    origin = D.iso_to_epoch(ev["origin_utc"])
    vs = D.load_comcat(paths.event_dir(root, ev["event_id"]))
    return any(v["_release"] <= origin + 86400 for v in vs
               if not v.get("withheld") and v.get("source") not in DEFAULTS["withheld_sources"])


def events_md(root: Path, rows: list[dict]) -> str:
    strat = {r["event_id"]: r["stratum"] for r in rows}
    out = ["| Event | Origin (UTC) | Mw (final) | Split | Stratum | Earthquake solutions |",
           "|---|---|---:|---|---|---|"]
    for ev in sorted(D.load_events(root), key=lambda e: (SPLITS.index(e["split"]), e["origin_utc"])):
        sol = "USGS ComCat as released" if comcat_in_real_time(root, ev) else "NTWC bulletin parameters"
        out.append(f"| `{ev['event_id']}` {ev['name']} | {ev['origin_utc']} | {ev['mw_final']} | {ev['split']} "
                   f"| {strat.get(ev['event_id'], '-')} | {sol} |")
    return "\n".join(out)


def inside_md(n_tasks: int, runs: dict, data_check: dict | None, split_files: dict, gz: dict) -> str:
    lines = [
        "| Path | What |", "|---|---|",
        ("| `leaderboard.csv`, `leaderboard.json` | pooled skill per player and split (the default config, "
         "`leaderboard`) |"),
        ("| `results/<split>.jsonl` | one row per episode: player, cost C and its parts, C(idle), per-event S, stratum, "
         "turns, tool calls, tokens for models, the episode log's path (the `results` config: "
         + ", ".join(f"{k} {v}" for k, v in split_files.items()) + " rows) |"),
        (f"| `tasks/<event_id>.json` | {n_tasks} tasks: what the agent knows when paged (task id, origin time, page "
         "time, horizon, settings, zones, tool definitions, system prompt, page message); no truth |"),
    ]
    for run, n in runs.items():
        ext = ".json.gz" if gz.get(run) else ".json"
        lines.append(f"| `runs/{run}/` | `results.jsonl` and {n} episode logs `episodes/<event_id>.<tag>{ext}` "
                     "(schema `tsunamisim-episode/1`: every wake-up, tool call with arguments and output, product, "
                     "the level timeline and the score) |")
    if data_check is not None:
        lines.append("| `data/` | the environment's data, a copy of the repository's `data/v1/`: events, zones, per-event "
                     "ComCat versions, bulletins, PTWC products (`operator.json`, reference R5 only), gauges, DARTs, "
                     "travel times and truth, the bathymetry grid and the forecast parameters |")
        lines.append(f"| `data/manifest.json` | {data_check['rows']} rows, one per data file: path, sha256, bytes, "
                     "source, source URL, licence and `nc` (true for IOC-derived, non-commercial files) |")
        lines.append("| `data/LICENSE`, `NOTICE` | the data terms per source and the attributions, from the "
                     "repository |")
    lines += ["", "```python", "from datasets import load_dataset",
              'lb = load_dataset("earakely-scale/TsunamiSimEnv-AgentEnv", "leaderboard", split="all")',
              'res = load_dataset("earakely-scale/TsunamiSimEnv-AgentEnv", "results", split="eval")', "```", "",
              (f"Run the environment from the code ([agentenv-tsunamisim-plugin]({REPO}), Apache-2.0); the replays "
               f"of every episode are in the [viewer Space]({SPACE}):"), "",
              "```bash", f"git clone {REPO} && cd agentenv-tsunamisim-plugin",
              "python -m venv .venv && .venv/bin/pip install -e '.[dev]'",
              ".venv/bin/python scripts/run_episode.py --policy R3 --split dev --run refs",
              ".venv/bin/python scripts/score_run.py runs/refs", "```"]
    return "\n".join(lines)


SOURCES = """| Source | What it gives | Licence |
|---|---|---|
| USGS ComCat (earthquake catalogue, superseded versions included) | earthquake solutions as released: origins, moment tensors, finite faults | public domain (USGS) |
| NWS National Tsunami Warning Center products, via the Iowa Environmental Mesonet's text archive | the bulletins the agent reads; for 2010-2012, the earthquake parameters | public domain (NWS products) |
| NWS Pacific Tsunami Warning Center products, via the Iowa Environmental Mesonet | PTWC's real products, mapped to the zones: reference R5 only, never shown to the agent | public domain (NWS products) |
| NOAA NDBC DART | deep-ocean bottom pressure, triggers | public domain (U.S. Government work); stations owned by the Australian Bureau of Meteorology, India's NIOT and INCOIS, Thailand's NDWC, Chile's SHOA, Russia's FERHRI and Colombia's DIMAR are distributed openly by NDBC with no separate licence stated |
| NOAA CO-OPS | water level and official tide predictions: Hawaii, American Samoa, Guam and NTWC-area observation gauges | public domain (U.S. Government work) |
| IOC Sea Level Station Monitoring Facility (UNESCO-IOC / VLIZ), doi:10.14284/482 | water level at the international gauges | **CC BY-NC 4.0** (non-commercial) |
| NOAA NGDC ETOPO1 | the 0.25° bathymetry grid behind the travel times | public domain; cite Amante & Eakins (2009) |
| TsunamiSimEnv, derived: `truth.json` | per-zone H2, Z, arrival and end times from the gauges | CC BY-NC 4.0 (derived in part from IOC data) |
| TsunamiSimEnv, derived: travel times, forecast parameters, zone and gauge metadata | the forecast engine's outputs and settings | Apache-2.0 |
| TsunamiSimEnv: tasks, runs, results, leaderboard | this dataset's own files | CC BY-NC 4.0 (episode logs carry gauge values derived from IOC data) |

The dataset as a whole is published under **CC BY-NC 4.0** because it contains IOC-derived files; the public-domain
files keep their terms, and each file's source and licence are in `data/manifest.json` (`nc: true` marks the
non-commercial ones). The code is Apache-2.0 in the [GitHub repository]({repo}). No agency named here endorses this
work.{nc_line}"""


def gaps_md(rows: list[dict]) -> str:
    ev = [r for r in rows if r["split"] == "eval"]
    st = {r["event_id"]: r["stratum"] for r in ev}
    cnt = Counter(st.values())
    live = ", ".join(f"{e} ({s})" for e, s in sorted(st.items()) if s != "null")
    eval_line = (f"- **A mostly near-null eval set.** {cnt.get('null', 0)} of the {len(st)} held-out events are null "
                 f"(no observed zone reached 0.3 m), so their idle cost is zero and they add only false-alarm cost; "
                 f"pooled eval skill rests on {live or 'none'}. A policy can score well on eval by handling one large "
                 "event and staying quiet otherwise. Dev and the showcase have more threat events.") if st else \
        "- **A mostly near-null eval set** (no eval runs in this build to count it)."
    items = [
        ("- **ETOPO1, not ETOPO 2022.** Travel times run on a 0.25° grid built from ETOPO1 (ETOPO 2022 was unavailable "
         "when the grid was built). Islands narrower than about 15 km vanish, and engine ETAs run about 5-30 min early."),
        ("- **No JMA bulletins.** There is no public archive of JMA's tsunami bulletins for these dates, so the "
         "bulletins are NTWC's only."),
        ("- **Present-day IOC latencies.** Each IOC gauge's transmission latency is today's (from the station list) and "
         "is applied to every event, including 2010-2015."),
        ("- **Bulletin-derived solutions before 2014.** ComCat re-released every version of the 2010 Maule, 2011 Tohoku "
         "and 2012 Haida Gwaii solutions years later, so those events use the earthquake parameters NTWC's bulletins "
         "broadcast at their issue times (source `at-bulletin`, magnitude type `M`): real numbers, but later and "
         "coarser than a real-time ComCat feed."),
        eval_line,
        ("- **One gauge per zone and equal weights.** Each zone is judged on one gauge, every zone has the same "
         "population weight (P_z = 1), and zones whose gauge is under 90% complete are not scored (for example 2011 "
         "Tohoku at Ofunato, whose gauge failed in the first wave)."),
        ("- **A simple forecast engine.** Amplitudes come from a scaling-law source and great-circle spreading with "
         "per-zone site factors, not a propagation model; the source is a circle around the epicentre."),
        ("- **Gaps in the archives.** Some old events miss individual PTWC or NTWC messages in the archive (listed in "
         "the repository's `docs/data-events.md`), which affects reference R5 and the bulletins shown."),
        "- **One run per policy or model per event.** The references are deterministic; model runs are single samples.",
    ]
    return "\n".join(items)


def card(lb, rows, n_tasks, runs, data_check, split_files, gz, root: Path, note: str | None) -> str:
    cfg = ["- config_name: leaderboard", "  default: true", "  data_files:", "  - split: all",
           "    path: leaderboard.csv"]
    if split_files:
        cfg += ["- config_name: results", "  data_files:"]
        for sp in split_files:
            cfg += [f"  - split: {sp}", f"    path: results/{sp}.jsonl"]
    body = CARD.read_text()
    n_nc = sum(1 for r in (data_check or {}).get("_rows", []) if r.get("nc"))
    nc_line = (f" In this build {n_nc} of {data_check['rows']} data files are marked `nc: true`."
               if data_check is not None else "")
    blocks = {
        "n_zones": str(len(D.load_zones(root))),
        "leaderboard": leaderboard_md(lb, rows, note),
        "tools": tools_md(),
        "events": events_md(root, rows),
        "inside": inside_md(n_tasks, runs, data_check, split_files, gz),
        "sources": SOURCES.format(repo=REPO, nc_line=nc_line),
        "gaps": gaps_md(rows),
    }
    for k, v in blocks.items():
        marker = f"<!-- {k} -->"
        if marker not in body:
            raise SystemExit(f"card template has no {marker}")
        body = body.replace(marker, v)
    return YAML.format(configs="\n".join(cfg)) + body


# ---------------------------------------------------------------- main

def build(run_dirs: list[Path], out: Path, data_root=None, gzip_mode: str = "auto", labels: dict | None = None,
          note: str | None = None, card_only: bool = False, with_data: bool = True) -> dict:
    root = paths.data_root(data_root)
    rows_raw, stats = load_results(run_dirs)
    if not rows_raw:
        raise SystemExit("no results found")
    if out.exists() and not card_only:
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    gz, runs_n, logpath = {}, {}, {}
    for rd in run_dirs:
        eps = sorted((rd / "episodes").glob("*.json"))
        total = sum(p.stat().st_size for p in eps)
        gz[rd.name] = gzip_mode == "all" or (gzip_mode == "auto" and total > GZIP_AUTO_BYTES)
    # the latest run wins per (event, tag): copy only the logs the rows point at
    for r in rows_raw:
        rd = Path(r["_run_dir"])
        src = rd / (r.get("log") or f"episodes/{r['event_id']}.{r['tag']}.json")
        if not src.exists():
            logpath[id(r)] = None
            continue
        name = src.name + (".gz" if gz[rd.name] else "")
        dst_rel = f"runs/{rd.name}/episodes/{name}"
        logpath[id(r)] = dst_rel
        runs_n[rd.name] = runs_n.get(rd.name, 0) + 1
        if not card_only:
            dst = out / dst_rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            raw = src.read_bytes()
            dst.write_bytes(gz_bytes(raw) if gz[rd.name] else raw)
    rows = [normalize(r, labels, logpath.get(id(r))) for r in rows_raw]
    lb = leaderboard(rows)
    split_files = {}
    for sp in SPLITS:
        sel = [r for r in rows if r["split"] == sp]
        if sel:
            split_files[sp] = len(sel)
    tasks = []
    events = D.load_events(root)
    data_check = None
    if not card_only:
        for rd in run_dirs:
            sel = [r for r in rows_raw if r["_run"] == rd.name]
            if sel:
                p = out / "runs" / rd.name / "results.jsonl"
                p.parent.mkdir(parents=True, exist_ok=True)
                keep = [{k: v for k, v in r.items() if not k.startswith("_")} for r in sel]
                for r, k in zip(sel, keep, strict=True):
                    k["log"] = logpath.get(id(r))
                p.write_text("".join(json.dumps(k) + "\n" for k in keep))
        (out / "results").mkdir(exist_ok=True)
        for sp in split_files:
            (out / "results" / f"{sp}.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows if r["split"] == sp))
        with (out / "leaderboard.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=LB_COLUMNS)
            w.writeheader()
            for r in lb:
                w.writerow({k: ("" if r[k] is None else r[k]) for k in LB_COLUMNS})
        (out / "leaderboard.json").write_text(json.dumps(
            {"metric": "pooled skill S = 1 - sum C / sum C_idle (tsunamisim_core.scoring.skill)",
             "runs": [d.name for d in run_dirs], "rows": lb}, indent=1) + "\n")
        (out / "tasks").mkdir(exist_ok=True)
        for ev in events:
            t = task_record(root, ev["event_id"])
            leaks = truth_leaks(t)
            if leaks:
                raise SystemExit(f"task {ev['event_id']} would carry truth or final-solution keys: {leaks}")
            (out / "tasks" / f"{ev['event_id']}.json").write_text(json.dumps(t, indent=1, ensure_ascii=False) + "\n")
            tasks.append(t["task_id"])
        if with_data:
            shutil.copytree(root, out / "data", ignore=shutil.ignore_patterns("__pycache__", ".DS_Store"))
            for src, dst in ((root.parent / "LICENSE", out / "data" / "LICENSE"), (ROOT / "NOTICE", out / "NOTICE")):
                if src.exists():
                    shutil.copy2(src, dst)
            man, data_check = merged_manifest(root)
            (out / "data" / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
            data_check["_rows"] = man
    n_tasks = len(tasks) or len(events)
    (out / "README.md").write_text(card(lb, rows, n_tasks, runs_n, data_check, split_files, gz, root, note))
    if data_check is not None:
        data_check.pop("_rows", None)
    return {"rows": len(rows), "leaderboard": lb, "stats": stats, "tasks": n_tasks, "data_check": data_check,
            "gzip": gz, "split_rows": split_files}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run folders, each with results.jsonl and/or episodes/*.json")
    ap.add_argument("--out", default=str(ROOT / "build" / "hf-dataset"))
    ap.add_argument("--data-root")
    ap.add_argument("--gzip", choices=("auto", "all", "none"), default="auto")
    ap.add_argument("--label", action="append", default=[], help="TAG=Display name (repeatable)")
    ap.add_argument("--note", help="a paragraph added under the leaderboard")
    ap.add_argument("--card-only", action="store_true", help="write README.md only")
    ap.add_argument("--no-data", action="store_true", help="skip the copy of data/v1")
    a = ap.parse_args(argv)
    res = build([Path(r) for r in a.runs], Path(a.out), a.data_root, a.gzip, dict(x.split("=", 1) for x in a.label),
                a.note, a.card_only, not a.no_data)
    dc = res["data_check"]
    print(json.dumps({
        "out": a.out, "rows": res["rows"], "tasks": res["tasks"], "split_rows": res["split_rows"], "gzip": res["gzip"],
        "duplicates_dropped": res["stats"]["duplicates_dropped"],
        "replaced_across_runs": res["stats"]["replaced_across_runs"],
        "score_mismatches": res["stats"]["score_mismatches"][:20],
        "manifest": None if dc is None else {"rows": dc["rows"], "duplicates": dc["duplicates"],
                                             "missing": dc["missing"][:20], "mismatch": dc["mismatch"][:20],
                                             "n_mismatch": len(dc["mismatch"]),
                                             "not_in_manifest": dc["not_in_manifest"][:20]},
        "leaderboard": [{k: r[k] for k in ("split", "player", "S", "C")} for r in res["leaderboard"]],
    }, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
