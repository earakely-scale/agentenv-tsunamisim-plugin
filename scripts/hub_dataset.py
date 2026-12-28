"""Build the Hugging Face dataset (tasks, the shipped data, the runs and the leaderboard) into a folder, to read
before anything is pushed. Nothing is uploaded.

    .venv/bin/python scripts/hub_dataset.py runs/refs [runs/<model-run> ...] [--out build/hf-dataset]
        [--data-root data/v1] [--gzip auto|all|none] [--label TAG=NAME ...] [--note TEXT] [--card-only] [--no-data]

Writes, under --out:

- README.md: the dataset card. The prose is hub/dataset/README.md; the script adds the YAML front matter (licence,
  tags, configs) and fills the generated blocks: the leaderboard, the tools table, the events, the file list, the data
  sources and the known gaps.
- leaderboard.csv / leaderboard.json: pooled skill S = 1 - sum C / sum C_idle per player and slice (the splits, plus
  "recent": the eval events from 2025-01-01 on; tsunamisim_core.scoring.skill), with C, miss, false-alarm cost,
  false-alarm zone-hours and S per stratum, costs in deaths-equivalent (de). leaderboard.json also holds the weights
  note (decision D2, adopted), the weight sensitivity (re-scored from the episode logs: false-alarm costs at the Monte
  Carlo 5th and 95th percentile of the false-alarm:miss ratio in hub/weights/d2_proposal.json, a precaution multiplier
  of 3 on misses, and beta 0.3 and 0.8), the before/after training-cutoff comparison (hub/model_cutoffs.json) and,
  when runs/recall exists, the recall probe's pooled results (scripts/recall_probe.py).
- results/<split>.jsonl: one row per episode with a fixed set of columns (the `results` config).
- runs/<run>/results.jsonl and runs/<run>/episodes/*.json[.gz]: the run folders as given, less duplicate rows for the
  same event and tag (the last row kept) and rows a later run folder replaces. Each row's `log` is its path in the
  dataset. --gzip auto gzips a run's episode logs when they total more than 8 MB (gzip mtime 0: reproducible bytes).
- tasks/<event_id>.json: what the agent knows when it is paged (task id, origin time, page time, horizon, settings,
  zones, tools, system prompt and the page message). No truth, no epicentre, no magnitude.
- data/: a copy of data/v1 plus data/manifest.json, the rows of data/v1/manifest.d/*.json merged, each checked
  against the file's bytes and sha256 (the check is reported, nothing is rewritten).

When the same (event, tag) appears in several run folders, the last folder given wins.

V2 (the simulated Tier-1 seasons beside this real-event track): --config hub/v2/release.json builds the whole V2
dataset instead, the real-event track under real/ (scripts/hub_dataset_v2.py; docs/hub.md, "V2"):

    .venv/bin/python scripts/hub_dataset.py --config hub/v2/release.json [--out build/hf-dataset]
        [--allow-placeholders] [--no-data] [--tasks all|none|N]"""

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
CUTOFFS = ROOT / "hub" / "model_cutoffs.json"
RECALL_DIR = ROOT / "runs" / "recall"
REPO = HS.REPO
DATASET = HS.DATASET
SPACE = "https://huggingface.co/spaces/earakely-scale/TsunamiSimEnv-AgentEnv"
SPLITS = ("eval", "dev", "showcase")
LB_SLICES = ("eval", "recent", "dev", "showcase")     # "recent": eval events with origin_utc >= RECENT_FROM
RECENT_FROM = "2025-01-01"
CUTOFF_SPLITS = ("eval", "dev")                      # the showcase never enters a headline
D2_JSON = ROOT / "hub" / "weights" / "d2_proposal.json"
WEIGHTS_NOTE = ("**Adopted weights (decision D2, 2026-12-17).** Costs are in deaths-equivalent (de): one statistical "
                "death, with injuries, lost time and disruption converted to it at one value of a statistical life. "
                "Each zone has, per threshold, the cost of a full miss (M_de) and of a needless hour at that level "
                "(A_de_per_hour), derived from measured costs of needless warnings and of missed threats and from "
                "the people exposed (the repository's docs/weights-d2.md). Outside review is welcome; the "
                "weight-sensitivity table shows how far the ranking moves with the least certain choices.")
GZIP_AUTO_BYTES = 8 * 1024 * 1024
RESULT_COLUMNS = ("run", "task_id", "event_id", "split", "player", "name", "kind", "policy", "model",
                  "reasoning_effort", "end_reason", "n_turns", "n_tool_calls", "n_products", "C", "miss", "fa",
                  "fa_zone_hours", "C_idle", "S_event", "stratum", "has_truth", "tool_cap_utc", "wall_s",
                  "prompt_tokens",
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
        "has_truth": r.get("has_truth"), "tool_cap_utc": r.get("tool_cap_utc"), "wall_s": r.get("wall_s"),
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


def slices_of(r: dict, origins: dict | None) -> list[str]:
    """The leaderboard slices a result row counts in: its split, and "recent" for an eval event from RECENT_FROM on."""
    out = [r["split"]]
    if r["split"] == "eval" and origins and (origins.get(r["event_id"]) or "") >= RECENT_FROM:
        out.append("recent")
    return out


def slice_order(name: str) -> int:
    return LB_SLICES.index(name) if name in LB_SLICES else 9


def leaderboard(rows: list[dict], origins: dict | None = None) -> list[dict]:
    """Pooled skill per (slice, player) over the normalized result rows; ``origins`` (event id -> origin_utc) adds the
    "recent" slice."""
    groups: dict[tuple, list] = defaultdict(list)
    for r in rows:
        if r["C"] is None or r["C_idle"] is None:
            continue
        for sl in slices_of(r, origins):
            groups[(sl, r["player"])].append(r)
    out = []
    for (split, player), rs in groups.items():
        sk = skill([{"C": r["C"], "C_idle": r["C_idle"], "stratum": r["stratum"], "fa": r["fa"] or 0.0,
                     "fa_zone_hours": r["fa_zone_hours"] or 0.0} for r in rs])
        o = sk["overall"]
        live = [r for r in rs if (r["C_idle"] or 0) > 0]
        s_live = (round(sum(max(-1.0, 1.0 - r["C"] / r["C_idle"]) for r in live) / len(live), 4) if live else None)
        out.append({"S_mean_live": s_live, "n_live": len(live),"split": split, "player": player, "name": rs[0]["name"], "kind": rs[0]["kind"],
                    "model": rs[0]["model"], "n_events": o["n"], "S": o["S"], "C": o["C"], "C_idle": o["C_idle"],
                    "miss": round(sum(r["miss"] or 0.0 for r in rs), 6), "fa": o["fa"],
                    "fa_zone_hours": o["fa_zone_hours"], "S_threat": sk["threat"]["S"],
                    "S_advisory": sk["advisory"]["S"], "n_null": sk["null"]["n"], "fa_null": sk["null"]["fa"],
                    "runs": " ".join(sorted({r["run"] for r in rs}))})
    out.sort(key=lambda r: (slice_order(r["split"]), -(r["S"] if r["S"] is not None else -1e9), r["C"], r["player"]))
    return out


# ---------------------------------------------------------------- weight sensitivity (decision D2)

def d2_variants(path: Path = D2_JSON) -> list[dict]:
    """The weight-sensitivity variants of decision D2, each a (miss factor, false-alarm factor, beta) applied to the
    adopted costs: false-alarm costs at the Monte Carlo 5th and 95th percentile of the false-alarm:miss ratio against
    its central value (hub/weights/d2_proposal.json, monte_carlo "A2/M2 factor"), a precaution multiplier of 3 on
    misses (the same S as false-alarm costs / 3), and the pre-arrival share beta at 0.3 and 0.8."""
    from tsunamisim_core.scoring import BETA

    mc = json.loads(Path(path).read_text())["monte_carlo"]["A2/M2 factor"]
    return [
        {"key": "fa_p05", "label": "FA ratio p05", "miss_factor": 1.0, "fa_factor": float(mc["p05"]), "beta": BETA,
         "what": f"every A_de_per_hour x {mc['p05']:.3g} (Monte Carlo 5th percentile of the false-alarm:miss ratio)"},
        {"key": "fa_p95", "label": "FA ratio p95", "miss_factor": 1.0, "fa_factor": float(mc["p95"]), "beta": BETA,
         "what": f"every A_de_per_hour x {mc['p95']:.3g} (Monte Carlo 95th percentile of the false-alarm:miss ratio)"},
        {"key": "precaution_3", "label": "precaution × 3", "miss_factor": 3.0, "fa_factor": 1.0, "beta": BETA,
         "what": "every M_de x 3 (a precaution multiplier on misses; the same S as false-alarm costs / 3)"},
        {"key": "beta_0.3", "label": "β = 0.3", "miss_factor": 1.0, "fa_factor": 1.0, "beta": 0.3,
         "what": "30% of a full miss before arrival, 70% after (adopted: 50/50)"},
        {"key": "beta_0.8", "label": "β = 0.8", "miss_factor": 1.0, "fa_factor": 1.0, "beta": 0.8,
         "what": "80% of a full miss before arrival, 20% after"},
    ]


def rescore_log(log: dict, root: Path, variants: list[dict] | None = None, _idle_cache: dict | None = None) -> dict | None:
    """Re-score an episode log's products against the data root's truth and zones.json costs, for the policy and for
    idle: {"base": (C, C_idle), variant key: (C, C_idle), ...}. None when the event has no truth."""
    import numpy as np

    from tsunamisim_core.products import level_matrix
    from tsunamisim_core.scoring import BETA, minute_grid, score_levels

    eid = log["event"]["event_id"]
    truth = D.load_truth(root, eid)
    if truth is None:
        return None
    zone_ids = [z["zone_id"] for z in log["zones"]]
    zones = D.load_zones(root)
    t0, hz = D.iso_to_epoch(log["t_start_utc"]), D.iso_to_epoch(log["horizon_utc"])
    grid = minute_grid(t0, hz)
    prods = [{"seq": p["seq"], "t": D.iso_to_epoch(p["issued_utc"]), "levels": p["levels"]} for p in log["products"]]
    levels = level_matrix(prods, zone_ids, grid)
    cache = _idle_cache if _idle_cache is not None else {}
    parts: dict[float, tuple] = {}
    for beta in sorted({BETA, *(v["beta"] for v in (variants or []))}):
        r = score_levels(zone_ids, truth, grid, levels, zones, hz, beta=beta)
        key = (eid, tuple(zone_ids), t0, hz, beta)
        if key not in cache:
            i = score_levels(zone_ids, truth, grid, np.zeros((len(zone_ids), grid.size), dtype=np.int8), zones, hz,
                             beta=beta)
            cache[key] = (i["miss"], i["fa"])
        parts[beta] = ((r["miss"], r["fa"]), cache[key])
    pol, idle = parts[BETA]
    out = {"base": (pol[0] + pol[1], idle[0] + idle[1])}
    for v in variants or []:
        pol, idle = parts[v["beta"]]
        out[v["key"]] = tuple(v["miss_factor"] * m + v["fa_factor"] * f for m, f in (pol, idle))
    return out


def read_log(path: Path) -> dict | None:
    if not path.exists():
        return None
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def weight_sensitivity(rows_raw: list[dict], rows: list[dict], root: Path, origins: dict | None,
                       variants: list[dict] | None = None) -> dict:
    """Pooled S per (slice, player) re-scored from the episode logs under the adopted costs and under each D2 variant
    (d2_variants). ``rows`` are the normalized rows of ``rows_raw``, in the same order. The re-score as adopted uses
    the current truth and zones.json, so it matches the leaderboard unless either changed after the run (max_abs_dC
    says by how much)."""
    variants = d2_variants() if variants is None else variants
    groups: dict[tuple, list] = defaultdict(list)
    max_dc = 0.0
    n_logs = 0
    cache: dict = {}
    for raw, r in zip(rows_raw, rows, strict=True):
        if r["C"] is None or r["C_idle"] is None:
            continue
        log = read_log(Path(raw["_run_dir"]) / (raw.get("log") or f"episodes/{raw['event_id']}.{raw['tag']}.json"))
        res = rescore_log(log, root, variants, cache) if log else None
        if res is None:
            continue
        n_logs += 1
        max_dc = max(max_dc, abs(res["base"][0] - r["C"]))
        for sl in slices_of(r, origins):
            groups[(sl, r["player"])].append((r, res))
    out = []
    for (sl, player), items in groups.items():
        row = {"split": sl, "player": player, "name": items[0][0]["name"], "kind": items[0][0]["kind"],
               "n_events": len(items)}
        for key in ["base"] + [v["key"] for v in variants]:
            c = sum(res[key][0] for _, res in items)
            ci = sum(res[key][1] for _, res in items)
            sfx = "" if key == "base" else f"_{key}"
            row[f"C{sfx}"] = round(c, 6)
            row[f"C_idle{sfx}"] = round(ci, 6)
            row[f"S{sfx}"] = round(1.0 - c / ci, 4) if ci > 0 else None
        out.append(row)
    out.sort(key=lambda r: (slice_order(r["split"]), -(r["S"] if r["S"] is not None else -1e9), r["player"]))
    return {"variants": variants,
            "method": ("each episode's products re-scored against truth with the zones' adopted costs "
                       "(scoring.score_levels, at the variant's beta) for the player and for idle; a variant scales "
                       "the miss part by miss_factor and the false-alarm part by fa_factor, which is exact for this "
                       "scorer (both parts are linear in their coefficients)"),
            "n_logs": n_logs, "max_abs_dC": round(max_dc, 9), "rows": out}


# ---------------------------------------------------------------- training cutoffs and recall

def load_cutoffs(path: Path | None) -> dict:
    if path is None or not Path(path).exists():
        return {}
    return json.loads(Path(path).read_text())


def cutoff_boundary(cutoff: str) -> str:
    """The first day of the month after the cutoff month: events from then on are "after" the cutoff (an event in the
    cutoff month itself counts as before, since the model may know it)."""
    y, m = (int(x) for x in cutoff.split("-")[:2])
    y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return f"{y:04d}-{m:02d}-01"


def side_stats(rows: list[dict]) -> dict:
    """Per-event mean C over a player's runs, then pooled S, mean non-null S (each event's S clipped at -1) and the
    false-alarm cost on null events."""
    by_ev: dict[str, list] = defaultdict(list)
    for r in rows:
        by_ev[r["event_id"]].append(r)
    c = ci = fa_null = 0.0
    live = []
    for rs in by_ev.values():
        mc = sum(r["C"] for r in rs) / len(rs)
        cid = rs[0]["C_idle"]
        c += mc
        ci += cid
        if cid > 0:
            live.append(max(-1.0, 1.0 - mc / cid))
        else:
            fa_null += sum(r["fa"] or 0.0 for r in rs) / len(rs)
    return {"n_events": len(by_ev), "n_runs": len(rows), "S": round(1.0 - c / ci, 4) if ci > 0 else None,
            "S_mean_non_null": round(sum(live) / len(live), 4) if live else None, "fa_null": round(fa_null, 4)}


def _diff(a, b):
    return None if a is None or b is None else round(a - b, 4)


def cutoff_comparison(rows: list[dict], origins: dict, cutoffs: dict, refs=("R5", "R3")) -> list[dict]:
    """Per model with a known cutoff: its skill on eval and dev events before and after the cutoff, R5's and R3's on
    the same events, and the differences (model minus reference)."""
    out = []
    models = sorted({r["model"] for r in rows if r["kind"] == "model" and r["model"]})
    for m in models:
        info = cutoffs.get(m) or {}
        if not info.get("cutoff"):
            continue
        boundary = cutoff_boundary(info["cutoff"])
        mine = [r for r in rows if r["model"] == m and r["kind"] == "model" and r["split"] in CUTOFF_SPLITS
                and r["C"] is not None and r["C_idle"] is not None]
        name = next((r["name"] for r in mine), None) or HS.model_label(m, m.split("/")[-1])
        entry = {"model": m, "name": name, "cutoff": info["cutoff"],
                 "source": info.get("source"), "after_from": boundary, "splits": list(CUTOFF_SPLITS),
                 "players": sorted({r["player"] for r in mine}), "sides": {}}
        for side in ("before", "after"):
            sel = [r for r in mine if ((origins.get(r["event_id"]) or "") >= boundary) == (side == "after")]
            events = sorted({r["event_id"] for r in sel})
            st = side_stats(sel) if sel else {"n_events": 0, "n_runs": 0, "S": None, "S_mean_non_null": None,
                                              "fa_null": 0.0}
            n_live = len({r["event_id"] for r in sel if r["C_idle"] > 0})
            block = {"events": events, "n_events": len(events), "n_non_null": n_live, "model": st}
            for ref in refs:
                rr = [r for r in rows if r["player"] == ref and r["event_id"] in events and r["C"] is not None]
                rs = side_stats(rr) if rr else None
                block[ref] = rs
                # The difference is taken on the events both played: where the reference lacks some of the model's
                # events, the model's side is re-pooled on the shared ones (and the missing ones are listed).
                shared = {r["event_id"] for r in rr}
                missing = [e for e in events if e not in shared]
                block[f"{ref}_missing_events"] = missing
                ms = st if not missing else side_stats([r for r in sel if r["event_id"] in shared]) if shared else None
                block[f"diff_vs_{ref}"] = None if rs is None or ms is None else {
                    "S": _diff(ms["S"], rs["S"]), "S_mean_non_null": _diff(ms["S_mean_non_null"], rs["S_mean_non_null"]),
                    "fa_null": _diff(ms["fa_null"], rs["fa_null"]), "n_events": rs["n_events"]}
            block["too_few"] = n_live < 2
            block["note"] = (None if n_live >= 2 else "no non-null event: too few to compare skill" if n_live == 0
                             else "only 1 non-null event: too few to compare skill")
            entry["sides"][side] = block
        out.append(entry)
    return out


def load_recall(recall_dir: Path | None) -> list[dict]:
    """The recall probe's rows (scripts/recall_probe.py), the last row per (tag, event)."""
    if recall_dir is None or not Path(recall_dir).is_dir():
        return []
    rows = []
    for p in sorted(Path(recall_dir).glob("*/results.jsonl")):
        last = {}
        for ln in p.read_text().splitlines():
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            last[r.get("event_id")] = r
        rows += last.values()
    return rows


def recall_summary(recall_rows: list[dict], origins: dict, cutoffs: dict) -> list[dict]:
    """Pooled recall per (model, tag): overall and, with a known cutoff, before and after it."""
    if not recall_rows:
        return []
    import recall_probe as RP

    out = []
    groups: dict[tuple, list] = defaultdict(list)
    for r in recall_rows:
        groups[(r.get("model"), r.get("tag"))].append(r)
    for (m, tag), rs in sorted(groups.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))):
        e = {"model": m, "tag": tag, "name": HS.model_label(m, tag or ""), **RP.summary(rs)}
        cut = (cutoffs.get(m) or {}).get("cutoff")
        if cut:
            b = cutoff_boundary(cut)
            e["after_from"] = b
            for side in ("before", "after"):
                sel = [r for r in rs if ((origins.get(r["event_id"]) or r.get("origin_utc") or "") >= b)
                       == (side == "after")]
                e[side] = {"n_events": len({r["event_id"] for r in sel if not r.get("error")}),
                           "height": RP.pooled(sel, "height"), "ptwc_level": RP.pooled(sel, "ptwc_level")}
        out.append(e)
    return out


# ---------------------------------------------------------------- tasks

def task_record(root: Path, event_id: str) -> dict:
    """What the agent knows when it is paged: nothing from truth, no epicentre, no magnitude."""
    from tsunamisim_core.prompt import system_prompt
    from tsunamisim_core.session import Session
    from tsunamisim_core.tools import tool_specs

    s = Session(event_id, root)
    st = {k: v for k, v in s.settings.items() if k not in ("forecast_module", "forecast_params")}
    st.setdefault("max_tool_calls", 1000)
    zones = [{k: z.get(k) for k in ("zone_id", "name", "region", "country", "lat", "lon", "gauges", "E1", "E2", "E3",
                                    "M_de", "A_de_per_hour")} for z in s.zones]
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


def leaderboard_md(lb: list[dict], rows: list[dict], note: str | None, origins: dict | None = None) -> str:
    parts = [WEIGHTS_NOTE, ""]
    strata = {}
    for r in rows:
        for sl in slices_of(r, origins):
            strata.setdefault(sl, {})[r["event_id"]] = r["stratum"]
    yrs = sorted(e[:4] for e in strata.get("eval", {}))
    titles = {"eval": "Held-out events (eval" + (f", {yrs[0]}-{yrs[-1]})" if yrs else ")"), "dev": "Development events (dev)",
              "recent": f"Recent events (eval events from {RECENT_FROM} on)",
              "showcase": "Showcase (2011 Tohoku; never in a headline)"}
    for split in LB_SLICES:
        sel = [r for r in lb if r["split"] == split]
        if not sel:
            continue
        if split == "recent" and set(strata.get("recent", {})) == set(strata.get("eval", {})):
            parts += [(f"**{titles[split]}:** the same {len(strata['recent'])} events as eval in this build, so the "
                       "same table (the `recent` rows of the leaderboard repeat the eval rows)."), ""]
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
        names = Counter(r["name"] for r in sel)
        for r in sel:
            name = r["name"] if names[r["name"]] == 1 else f"{r['name']} `{r['player']}`"
            parts.append(f"| {name} | {r['n_events']} | {_f(r['S'])} | {_f(r['S_mean_live'])} | {_f(r['C'])} "
                         f"| {_f(r['C_idle'])} "
                         f"| {_f(r['miss'])} | {_f(r['fa'])} | {_f(r['fa_zone_hours'], 1)} | "
                         f"{_f(r['S_threat'])} | {_f(r['S_advisory'])} | {_f(r['fa_null'])} |")
        parts.append("")
    runs = sorted({r["run"] for r in rows})
    parts.append(f"From the run folders {', '.join(f'`{x}`' for x in runs)} ({len(rows)} episodes). "
                 "S = 1 - Σ C / Σ C(idle) pooled over the split's events; C, miss and false-alarm costs are summed, in "
                 "deaths-equivalent (de). Mean S, non-null = the mean of per-event S over events where idling has a "
                 "cost (each clipped at -1): pooled S is dominated by the largest event"
                 + _largest_idle_share(rows, origins) + ", so read both, and the false-alarm cost on null events. "
                 "Each row is one run of each event. In the `leaderboard` and `results` configs.")
    if note:
        parts += ["", note]
    return "\n".join(parts)


def _largest_idle_share(rows: list[dict], origins: dict | None) -> str:
    """" (<event> holds N% of the eval idle cost)" for the eval slice, or "" when there is no eval idle cost."""
    idle = {r["event_id"]: r["C_idle"] or 0.0 for r in rows if "eval" in slices_of(r, origins)}
    tot = sum(idle.values())
    if tot <= 0:
        return ""
    eid, c = max(idle.items(), key=lambda kv: kv[1])
    return f" ({eid} holds {100 * c / tot:.0f}% of the eval idle cost)"


def sensitivity_md(sens: dict | None) -> str:
    rows = (sens or {}).get("rows", [])
    split = next((sp for sp in ("eval", "dev", "showcase") if any(r["split"] == sp for r in rows)), None)
    if split is None:
        return "No episodes with logs in this build, so no weight-sensitivity table."
    sel = [r for r in rows if r["split"] == split]
    vs = sens["variants"]
    lead = "" if split == "eval" else f"(No eval episodes in this build: {split} shown.) "
    out = [(f"{lead}Pooled {split} S re-scored from the same episode logs under the adopted costs and under each of "
            "the least certain choices of decision D2, everything else unchanged:"), "",
           "| Player | Events | S (adopted) | " + " | ".join(f"S ({v['label']})" for v in vs) + " |",
           "|---|---:|---:|" + "---:|" * len(vs)]
    names = Counter(r["name"] for r in sel)
    for r in sel:
        name = r["name"] if names[r["name"]] == 1 else f"{r['name']} `{r['player']}`"
        out.append(f"| {name} | {r['n_events']} | {_f(r['S'])} | "
                   + " | ".join(_f(r[f"S_{v['key']}"]) for v in vs) + " |")
    out += [""] + [f"- **{v['label']}**: {v['what']}." for v in vs]
    out += ["", ("Each episode's products are re-scored against the current truth for the player and for idle; the "
                 "miss and false-alarm parts are linear in their coefficients, so scaling them is exact for this "
                 "scorer. Indicative only: agents told other costs would act differently. Each row is one player tag "
                 "(a model's repeat runs are separate rows), as in the leaderboard.")]
    if sens.get("max_abs_dC", 0) > 1e-4:
        out.append(f"(The re-score as adopted differs from the logged C by up to {sens['max_abs_dC']:.4f}: truth or "
                   "zones.json changed after some runs.)")
    return "\n".join(out)


def contamination_md(cmp: list[dict], recall: list[dict], cutoffs: dict) -> str:
    out = [("The agent sees the real origin time of a real earthquake, so a model may remember the outcome. Three "
            "things bound this. The agent has **no internet**: its only tools are the desk's twelve (the runner sends "
            "no other tool; on AgentEnv the agent is deployed with its own tools off). Skill on events **after a "
            "model's training cutoff** is compared with skill before it, next to the references on the same events. "
            "And a **recall probe** asks each model, with no tools, for the wave heights and PTWC levels of each "
            "event from memory.")]
    if cmp:
        out += ["", ("| Model | Cutoff | Side | Events (non-null) | S | Mean S, non-null | FA on null | S - R5 "
                     "| Mean S non-null - R5 | S - R3 | Mean S non-null - R3 |"),
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        notes = []
        for e in cmp:
            for side in ("before", "after"):
                b = e["sides"][side]
                m = b["model"]
                d5, d3 = b.get("diff_vs_R5") or {}, b.get("diff_vs_R3") or {}
                out.append(f"| {e['name']} | {e['cutoff']} | {side} | {b['n_events']} ({b['n_non_null']}) "
                           f"| {_f(m['S'])} | {_f(m['S_mean_non_null'])} | {_f(m['fa_null'], 2)} | {_f(d5.get('S'))} "
                           f"| {_f(d5.get('S_mean_non_null'))} | {_f(d3.get('S'))} | {_f(d3.get('S_mean_non_null'))} |")
                if b["note"]:
                    notes.append(f"{e['name']}, {side} the cutoff: {b['note']}.")
                for ref in ("R5", "R3"):
                    if b.get(f"{ref}_missing_events"):
                        notes.append(f"{e['name']}, {side} the cutoff: {ref} has no run on "
                                     f"{', '.join(b[ref + '_missing_events'])}, so the difference from {ref} is taken "
                                     "on the shared events only.")
            notes.append(f"{e['name']}: cutoff {e['cutoff']} ({e['source']}); events from {e['after_from']} on count "
                         "as after.")
        out += ["", ("Eval and dev events (the showcase is left out); a model's repeat runs are averaged per event "
                     "before pooling; S is pooled skill, mean S non-null the mean per-event S over events where idling "
                     "has a cost (clipped at -1), FA on null the false-alarm cost on null events; the differences are "
                     "the model minus the reference on the same events. An event in the cutoff month counts as "
                     "before.")] + [""] + [f"- {n}" for n in notes]
    else:
        known = ", ".join(f"`{k}`" for k, v in cutoffs.items() if v.get("cutoff")) or "none"
        out += ["", f"No model run in this build has a known training cutoff (known: {known}; `hub/model_cutoffs.json`)."]
    if recall:
        out += ["", "**Recall probe** (`scripts/recall_probe.py`; definitions in the repository's `docs/runner.md`):", "",
                ("| Model | Events | Recognized | Heights answered | Height accuracy | Baseline | Height recall "
                 "| PTWC answered | PTWC accuracy | PTWC recall | Height recall before / after cutoff |"),
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for e in recall:
            h, lv = e.get("height") or {}, e.get("ptwc_level") or {}
            ba = "-"
            if "before" in e:
                hb, hf = (e["before"].get("height") or {}), (e["after"].get("height") or {})
                ba = (f"{_f(hb.get('recall'))} ({e['before']['n_events']} ev) / "
                      f"{_f(hf.get('recall'))} ({e['after']['n_events']} ev)")
            out.append(f"| {e['name']} | {e['n_events']} | {e['n_recognized']} | {_f(h.get('share_answered'), 2)} "
                       f"| {_f(h.get('accuracy'), 2)} | {_f(h.get('baseline_accuracy'), 2)} | {_f(h.get('recall'))} "
                       f"| {_f(lv.get('share_answered'), 2)} | {_f(lv.get('accuracy'), 2)} | {_f(lv.get('recall'))} "
                       f"| {ba} |")
        out += ["", ("Recall = (accuracy - baseline) / (1 - baseline), where the baseline always answers the event's "
                     "most common truth bin (0.3 / 1 / 3 m) on the same zones: 0 is no better than knowing the "
                     "event's typical outcome, 1 is every answered zone right.")]
    else:
        out += ["", "No recall-probe results in this build (`scripts/recall_probe.py` writes `runs/recall/`)."]
    return "\n".join(out)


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
| NOAA NCEI ETOPO 2022 (15 arc-second global relief model) | the 0.25° bathymetry grid behind the travel times | public domain; cite NOAA NCEI (2022), doi:10.25921/fd45-gt74 |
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
    eval_line = (f"- **Many near-null eval events.** {cnt.get('null', 0)} of the {len(st)} held-out events are null "
                 f"(no observed zone reached 0.3 m), so their idle cost is zero and they add only false-alarm cost; "
                 f"pooled eval skill rests on {live or 'none'}, and the largest of them carry most of the idle cost. "
                 "Dev has a single threat event, so the forecast calibration has seen no earthquake above Mw 8 "
                 "(engine amplitudes for the largest eval events run 1.5-2.1x low).") if st else \
        "- **Many near-null eval events** (no eval runs in this build to count them)."
    items = [
        ("- **A coarse travel-time grid.** Travel times run on a 0.25° grid built from ETOPO 2022 (ETOPO1 before "
         "2026-12-17). Islands narrower than about 15 km vanish, and engine ETAs run about 5-30 min early."),
        ("- **No JMA bulletins.** There is no public archive of JMA's tsunami bulletins for these dates, so the "
         "bulletins are NTWC's only."),
        ("- **Present-day IOC latencies.** Each IOC gauge's transmission latency is today's (from the station list) and "
         "is applied to every event, including 2010-2015."),
        ("- **Bulletin-derived solutions before 2014.** ComCat re-released every version of the 2010 Maule, 2011 Tohoku "
         "and 2012 Haida Gwaii solutions years later, so those events use the earthquake parameters NTWC's bulletins "
         "broadcast at their issue times (source `at-bulletin`, magnitude type `M`): real numbers, but later and "
         "coarser than a real-time ComCat feed."),
        eval_line,
        ("- **One gauge per zone.** Each zone is judged on one gauge, and zones whose gauge is under 90% complete are "
         "not scored (for example 2011 Tohoku at Ofunato, whose gauge failed in the first wave)."),
        ("- **A simple forecast engine.** Amplitudes come from a scaling-law source and great-circle spreading with "
         "per-zone site factors, not a propagation model; the source is a circle around the epicentre."),
        ("- **Gaps in the archives.** Some old events miss individual PTWC or NTWC messages in the archive (listed in "
         "the repository's `docs/data-events.md`), which affects reference R5 and the bulletins shown."),
        "- **One run per policy or model per event.** The references are deterministic; model runs are single samples.",
        ("- **Weights rest on stated assumptions.** The adopted costs (decision D2) use measured costs where they "
         "exist, but the share of an evacuation zone that a 1-3 m or a 3 m crest floods, the advisory's drowning rate "
         "and the modelled exposure of large urban zones are assumptions; the weight-sensitivity table shows how much "
         "the ranking moves. The score is pure expected deaths-equivalent, with no precaution premium, so it rewards "
         "warning far less readily than real centres do."),
        ("- **Possible recall.** The agent sees a real origin time, and events before a model's training cutoff may be "
         "in its training data; see the training-cutoff comparison and the recall probe."),
    ]
    return "\n".join(items)


def card(lb, rows, n_tasks, runs, data_check, split_files, gz, root: Path, note: str | None, origins=None,
         sens=None, cmp=None, recall=None, cutoffs=None) -> str:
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
        "leaderboard": leaderboard_md(lb, rows, note, origins),
        "sensitivity": sensitivity_md(sens),
        "contamination": contamination_md(cmp or [], recall or [], cutoffs or {}),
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
          note: str | None = None, card_only: bool = False, with_data: bool = True, cutoffs_path: Path | None = CUTOFFS,
          recall_dir: Path | None = RECALL_DIR) -> dict:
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
    # the latest run wins per (event, tag): copy only the logs the rows point at, as published (public_log_bytes)
    from tsunamisim_core.logs import public_log_bytes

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
            raw = public_log_bytes(src.read_bytes())
            dst.write_bytes(gz_bytes(raw) if gz[rd.name] else raw)
    rows = [normalize(r, labels, logpath.get(id(r))) for r in rows_raw]
    events = D.load_events(root)
    origins = {e["event_id"]: e["origin_utc"] for e in events}
    lb = leaderboard(rows, origins)
    sens = weight_sensitivity(rows_raw, rows, root, origins)
    cutoffs = load_cutoffs(cutoffs_path)
    cmp = cutoff_comparison(rows, origins, cutoffs)
    recall = recall_summary(load_recall(recall_dir), origins, cutoffs)
    split_files = {}
    for sp in SPLITS:
        sel = [r for r in rows if r["split"] == sp]
        if sel:
            split_files[sp] = len(sel)
    tasks = []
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
             "units": "de", "weights": {"decision": "D2", "status": "adopted", "adopted": "2026-12-17",
                                        "note": WEIGHTS_NOTE.replace("**", "")},
             "slices": list(LB_SLICES), "recent_from": RECENT_FROM,
             "runs": [d.name for d in run_dirs], "rows": lb, "weight_sensitivity": sens,
             "cutoff_comparison": cmp, "recall_probe": recall}, indent=1, ensure_ascii=False) + "\n")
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
    (out / "README.md").write_text(card(lb, rows, n_tasks, runs_n, data_check, split_files, gz, root, note, origins,
                                        sens, cmp, recall, cutoffs))
    if data_check is not None:
        data_check.pop("_rows", None)
    return {"rows": len(rows), "leaderboard": lb, "stats": stats, "tasks": n_tasks, "data_check": data_check,
            "gzip": gz, "split_rows": split_files, "weight_sensitivity": sens, "cutoff_comparison": cmp,
            "recall_probe": recall}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", help="run folders, each with results.jsonl and/or episodes/*.json")
    ap.add_argument("--config", help="V2: a release config (hub/v2/release.json); the runs come from it")
    ap.add_argument("--allow-placeholders", action="store_true", help="V2: write a draft card with {{PLACEHOLDERS}} left")
    ap.add_argument("--tasks", default="all", help="V2: presented first pages per season: all, none or a count")
    ap.add_argument("--out", default=str(ROOT / "build" / "hf-dataset"))
    ap.add_argument("--data-root")
    ap.add_argument("--gzip", choices=("auto", "all", "none"), default="auto")
    ap.add_argument("--label", action="append", default=[], help="TAG=Display name (repeatable)")
    ap.add_argument("--note", help="a paragraph added under the leaderboard")
    ap.add_argument("--card-only", action="store_true", help="write README.md only")
    ap.add_argument("--no-data", action="store_true", help="skip the copy of data/v1")
    ap.add_argument("--cutoffs", default=str(CUTOFFS), help="model training cutoffs (JSON: model -> cutoff, source)")
    ap.add_argument("--recall-dir", default=str(RECALL_DIR), help="the recall probe's output (runs/recall)")
    a = ap.parse_args(argv)
    if a.config:
        import hub_dataset_v2 as V2
        import hub_seasons as HSN

        cfg = HSN.load_config(a.config, a.allow_placeholders)
        res = V2.build(cfg, Path(a.out), a.allow_placeholders, not a.no_data,
                       a.tasks if a.tasks in ("all", "none") else int(a.tasks))
        print(json.dumps({k: v for k, v in res.items() if k != "leaderboard"}, indent=1))
        return 0
    if not a.runs:
        ap.error("give run folders, or --config")
    res = build([Path(r) for r in a.runs], Path(a.out), a.data_root, a.gzip, dict(x.split("=", 1) for x in a.label),
                a.note, a.card_only, not a.no_data, Path(a.cutoffs), Path(a.recall_dir))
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
