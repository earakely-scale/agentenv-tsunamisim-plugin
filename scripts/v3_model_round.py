#!/usr/bin/env python3
"""A paired round of model runs, under a hard spending cap (docs/v3/model-runs.md).

    .venv/bin/python scripts/v3_model_round.py plan --selection <hidden>/selection.json --eval-set <hidden>/evalset.json
                                                     [--config hub/v3/model_rounds.json] [--seasons <seasons>]
    TSUNAMI_API_KEY="$(cat <key file>)" .venv/bin/python scripts/v3_model_round.py run --selection <hidden>/selection.json \\
        --eval-set <hidden>/evalset.json --seasons <seasons> --base-url https://<endpoint>/v1 \\
        --desk-secret-file <secret> --wphase-gf <h5> --wphase-python <py> --go [--max-pairs 2]
    .venv/bin/python scripts/v3_model_round.py status
    .venv/bin/python scripts/v3_model_round.py exclude --selection <hidden>/selection.json --eval-set <hidden>/evalset.json \\
        --episode <id> --reason "<why>"

``plan`` lists the episodes, the reserves, how many tasks of each kind each model plays, the projected cost against
the part of the cap that new simulated episodes may use (from the ledger's measured costs once there are any, as after
the smoke pairs), the task list's SHA-256 and what is missing; it calls no model. ``--out`` writes the list (hidden).
The task list is fixed by rule before any play: ``run --go`` refuses unless the config's ``episodes_sha256`` is the
plan's, so it is committed once the selection is made, and more pairs, if money allows, follow the same list.

**The tasks.** A simulated pick plays only tasks of the task selection (scripts/v3_select_tasks.py, hidden): main-set
tasks, and a quiet task where a pick says ``"set": "quiet"``, never a dropped one. Each pick takes the next tasks of its
season, set and stratum (if it names one) in the season's index order that no earlier pick took, so the episodes depend
on the selection and the order only, never on a score. On a held-out season (the config's ``eval_set.seasons``) a pick
takes the next tasks of the eval set (``--eval-set``, hidden) in its list order instead, and those tasks are scored on
their eval key (``evalkey-1``), which ``run --go`` wants in the season folder before it plays one; the other seasons'
tasks are scored on label A. The config pins the selection's and the eval set's SHA-256, and ``plan`` refuses other
files and any drawn task that is not of its pick's set in the selection. A simulated episode is played in world v3s1 (prompt
``prompt_version``, the seismic desk) and asked the awareness probe after play. A real-event pick (``"track": "real"``)
takes the next events of its ``split`` in ``data/v1/events.json`` order, or the ``events`` it names: V1's real-event
track as V3 plays it (world v1, prompt ``real_prompt_version``, no seismic desk, no probe: its prompt says the event is
real). ``plan`` and ``run`` refuse a simulated pick without a selection or on a season it does not hold, and ``run``
refuses a ledger started with another selection. The set is never passed to the runner: the prompt, the desk and the
run's logs do not carry it, and the ledger records the selection's SHA-256 only. ``run`` without ``--go`` prints the
commands and calls no model. With ``--go`` it plays one episode with every model before the next episode, by
scripts/run_episode.py, one process at a time. This script never reads, prints or passes on the key: run_episode.py
takes TSUNAMI_API_KEY from the environment it inherits, so the key is set for the one command that needs it and stays
in its file otherwise. The desk's secret file is passed to the runner by path and never read here.

**The cap.** Cost is counted from the tokens the endpoint reports and the config's prices. An episode is started only
if every model still to play it fits: spent + the models' reserves <= the limit, a reserve being ``reserve_factor``
times the dearest episode of that model so far (the config's ``tokens_seen`` before the first). The limit is the cap
less its ``hold_back`` share for a simulated episode's first attempt, and the whole cap for a real-event episode and a
rerun: the hold-back pays for failures, and simulated episodes are cut before any real event. While an episode runs
its cost is read after every turn. Near the cap (within ``turn_reserve_usd``) its process gets SIGTERM: it stops at its
next model call, the attempt is ``stopped: round cap`` and the round ends. Past ``episode_cap_usd`` it gets SIGUSR1, the
runner's budget stop: the agent is not called again and the day runs out with the products it issued, so the episode
is finished and scored (``finished: episode cap``). Tokens of failed requests are not reported by an endpoint, and one
turn can cost more than the turn reserve, so set a spending limit on the key too.

**Failures, fixed before the round.** The model's (scored, never rerun): an episode that ends at the horizon or at one
of the session's caps with no error, whatever the agent did in it (no tool calls, refusals, invalid arguments, the turn
and tool caps), and the budget stop. Infrastructure (recorded, then rerun once): an endpoint failure after the runner's
own retries, an interrupted process, a runner crash or a missing result row, and a tool answer that is an
internal error (the tool failed inside the desk, not the agent). Every infrastructure failure stops the round, so a person looks first;
``run`` again reruns that episode once, as attempt 2, after moving attempt 1's log to ``<runs>/rounds/<round>/failed/``.
A second infrastructure failure breaks the pair for good. A failure before any token (a wrong key or address) is void
and is run again; a finished episode with another prompt version stops the round and is not a result.

Every attempt is a line in the ledger, ``<runs>/rounds/<round>/ledger.jsonl``, once when it starts, at its reserve, and
once when it ends, at its cost. An attempt with no end line (a crash) keeps its reserve as spent and counts as an
infrastructure failure. ``run`` again goes on where it stopped: a finished episode is not played twice. ``exclude``
takes a pair out (the smoke pair, if anything had to change after it): its rows say so, its cost stays spent, its logs
move to ``<runs>/rounds/<round>/excluded/``, and it is never played again. An episode that some model did not finish
is in no comparison."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "hub" / "v3" / "model_rounds.json"
KINDS = ("input", "cached", "cache_write", "output")
PROGRESS = re.compile(r"\bin=(\d+) out=(\d+) cached=(\d+) cache_write=(\d+)")
FINISHED = ("horizon", "turn_cap", "tool_cap")         # scripts/run_episode.py FINISHED
REAL = "v3real"                                       # the run-directory prefix of the round's real-event episodes
SETS = ("main", "quiet")
DESK_PATHS = ("desk_secret_file", "wphase_gf", "wphase_python")


def load_config(path: Path) -> dict:
    cfg = json.loads(Path(path).read_text())
    tags = [m["tag"] for m in cfg["models"]]
    if len(set(tags)) != len(tags) or len(tags) < 2:
        raise SystemExit("a paired round needs at least two models with different tags")
    for k in ("cap_usd", "episode_cap_usd", "turn_reserve_usd"):
        if not cfg[k] > 0:
            raise SystemExit(f"{k} must be above 0")
    if cfg["reserve_factor"] < 1:
        raise SystemExit("reserve_factor must be at least 1")
    if not 0 <= cfg.get("hold_back", 0) < 1:
        raise SystemExit("hold_back is a share of the cap, from 0 to below 1")
    return cfg


def missing(cfg: dict) -> list[str]:
    """What must be filled in before a run."""
    out = [f"{m['tag']}: price of {k} tokens" for m in cfg["models"] for k in KINDS if m["usd_per_mtok"].get(k) is None]
    out += [] if cfg.get("prompt_version") else ["prompt_version"]
    if any(p.get("track") == "real" for p in cfg.get("picks", [])) and not cfg.get("real_prompt_version"):
        out.append("real_prompt_version")
    return out


def cost(tokens: dict, price: dict) -> float:
    return sum(tokens[k] * price[k] for k in KINDS) / 1e6


def tokens_of(prompt: int, completion: int, cached: int, cache_write: int) -> dict:
    """The runner's counts as the four priced kinds (its prompt count includes the cached and the written tokens)."""
    return {"input": max(0, prompt - cached - cache_write), "cached": cached, "cache_write": cache_write,
            "output": completion}


def usage_tokens(u: dict) -> dict:
    return tokens_of(*(int(u.get(k) or 0) for k in ("prompt_tokens", "completion_tokens", "cached_tokens",
                                                   "cache_write_tokens")))


def real_events(path: Path | None = None) -> list[dict]:
    """V1's real events in file order (``data/v1/events.json``)."""
    return json.loads((path or ROOT / "data" / "v1" / "events.json").read_text())


def load_pinned(path: str | Path | None) -> dict | None:
    """A hidden JSON file (the eval set's pick file) with the SHA-256 of its bytes."""
    if not path:
        return None
    b = Path(path).read_bytes()
    return {**json.loads(b), "sha256": hashlib.sha256(b).hexdigest()}


def check_pins(cfg: dict, selection: dict | None, eval_set: dict | None) -> None:
    """The config pins the files the task list comes from: the task selection (``selection.sha256``) and the eval set
    (``eval_set.sha256``). Another file is refused, so the list cannot move with a file."""
    for name, doc in (("selection", selection), ("eval_set", eval_set)):
        want = (cfg.get(name) or {}).get("sha256")
        if doc is not None and want and doc["sha256"] != want:
            raise SystemExit(f"the {name.replace('_', ' ')} file's SHA-256 is {doc['sha256']}, the config pins {want}")


def season_name(season_dir: Path, pick_season: str) -> str:
    """The season's name: its manifest's where the season folder has one, else the pick's folder name."""
    for name in ("manifest.json", "season_index.json"):
        if (season_dir / name).exists():
            return json.loads((season_dir / name).read_text())["season"]["season"]
    return pick_season


def plan(cfg: dict, seasons: Path, selection: dict | None, events: list[dict] | None = None,
         eval_set: dict | None = None) -> list[dict]:
    """The round's episodes in play order. A simulated pick: the next tasks of its season, task set (``main`` unless
    the pick says ``quiet``) and stratum (if it names one; V1's threat / advisory / null from the play rows), in index
    order, that no earlier pick took. On a held-out season (the config's ``eval_set.seasons``) a pick takes the next
    tasks of the eval set instead, in the eval set's list order, with no stratum: those tasks are scored on their eval
    key (``evalkey-1``), the other seasons' on label A. Every task drawn is checked against the selection: a dropped
    task, or an eval-set task of another set, stops the plan. A real-event pick (``"track": "real"``): the ``events``
    it names, or the next events of its ``split`` in events.json order. ``selection``: the task selection
    (``v2_season_report.load_selection``); ``eval_set``: the eval set's hidden pick file (``load_pinned``). The order
    of a season comes from the selection's ``index`` where every task has one, so no season folder is needed to plan;
    a stratum needs the season's play rows."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import v2_season_report as rep

    check_pins(cfg, selection, eval_set)
    held = set((cfg.get("eval_set") or {}).get("seasons") or [])
    taken: set[tuple[str, str]] = set()
    out = []
    for p in cfg["picks"]:
        if p.get("track") == "real":
            evs = real_events() if events is None else events
            split = {e["event_id"]: e["split"] for e in evs}
            if "events" in p:
                ids = list(p["events"])
                bad = [e for e in ids if e not in split or (REAL, e) in taken]
                if bad:
                    raise SystemExit(f"real-event pick: {bad} are not V1 events or were taken by an earlier pick")
            else:
                ids = [e["event_id"] for e in evs if e["split"] == p["split"] and (REAL, e["event_id"]) not in taken]
                ids = ids[:p["n"]]
                if len(ids) < p["n"]:
                    raise SystemExit(f"the real-event track has {len(ids)} {p['split']} events left for a pick of "
                                     f"{p['n']}")
            taken.update((REAL, e) for e in ids)
            out += [{"track": "real", "season": REAL, "stratum": None, "episode": e, "set": f"real {split[e]}"}
                    for e in ids]
            continue
        if selection is None:
            raise SystemExit("the round needs the task selection (--selection): it plays main-set and quiet tasks only")
        want, st = p.get("set", "main"), p.get("stratum")
        if want not in SETS:
            raise SystemExit(f"a pick's set is one of {SETS}, not {want!r}")
        sd = seasons / p["season"]
        name = season_name(sd, p["season"])
        sets = rep.selection_sets(selection, name)
        if p["season"] in held:
            if st:
                raise SystemExit(f"{p['season']} is held out: its tasks come from the eval set in list order, with no "
                                 "stratum")
            if eval_set is None:
                raise SystemExit(f"{p['season']} is held out: its tasks come from the eval set (--eval-set)")
            listed = ((eval_set.get("seasons") or {}).get(name) or {}).get(want)
            if listed is None:
                raise SystemExit(f"the eval set has no {want} tasks for {name}")
            for k, t in enumerate(listed):
                if sets.get(t["episode_id"]) != want:
                    raise SystemExit(f"the eval set's {name} {want} task at position {k} is "
                                     f"{sets.get(t['episode_id'], 'not in the season')!r} in the selection")
            order = [t["episode_id"] for t in listed]
        elif not st and (tasks := selection["tasks"][name]) and all("index" in t for t in tasks):
            order = [t["episode_id"] for t in sorted(tasks, key=lambda t: t["index"])]
        else:
            order = rep.pick(sd, sys.maxsize, [st] if st else None)
        ids = [e for e in order if sets.get(e) == want and (p["season"], e) not in taken][:p["n"]]
        if len(ids) < p["n"]:
            raise SystemExit(f"{p['season']} has {len(ids)} {want}{' ' + st if st else ''} tasks left for a pick of "
                             f"{p['n']}{' in the eval set' if p['season'] in held else ''}")
        taken.update((p["season"], e) for e in ids)
        label = "evalkey-1" if p["season"] in held else "label A"
        out += [{"track": "sim", "season": p["season"], "stratum": st or stratum_of(sd, e), "episode": e, "set": want,
                 "label": label} for e in ids]
    bad = [e for e in out if e["track"] == "sim" and
           rep.selection_sets(selection, season_name(seasons / e["season"], e["season"])).get(e["episode"]) != e["set"]]
    if bad:                                           # never reached by the rules above: a guard, not a rule
        raise SystemExit(f"{len(bad)} task(s) of the list are not of their pick's set in the selection")
    return out


def stratum_of(season_dir: Path, episode: str) -> str | None:
    """The episode's stratum from its play row (R0's), or None before ``play``."""
    rp = season_dir / "rows" / f"{episode}.json"
    return json.loads(rp.read_text())["policies"]["R0"]["stratum"] if rp.exists() else None


def per_model(cfg: dict, eps: list[dict]) -> dict:
    """How many tasks of each kind each model plays (the same tasks: the round is paired)."""
    kinds = list(dict.fromkeys([*SETS, *(e["set"] for e in eps)]))
    n = {k: sum(1 for e in eps if e["set"] == k) for k in kinds}
    return {m["tag"]: {k: v for k, v in n.items() if v or k in SETS} for m in cfg["models"]}


def expected(cfg: dict, eps: list[dict], led: Ledger | None = None) -> dict:
    """The round's projected cost against the cap less its hold-back: how many simulated pairs the budget leaves after
    the real-event episodes still to play. Per model and track an episode costs the mean of that model's finished
    episodes on the track in the ledger, where there are any (``basis`` says so), else the config's ``expected_usd``."""
    tags = [m["tag"] for m in cfg["models"]]
    per = {m["tag"]: dict(m.get("expected_usd") or {}) for m in cfg["models"]}
    basis = {t: {k: "config" for k in per[t]} for t in tags}
    done: set[str] = set()
    if led is not None:
        for t in tags:
            for k in ("sim", "real"):
                xs = [r["usd"] for (_e, x, _a), r in led.rows.items()
                      if x == t and r.get("track", "sim") == k and scored(r["state"])]
                if xs:
                    per[t][k], basis[t][k] = sum(xs) / len(xs), f"measured, {len(xs)} episode(s)"
        done = {e["episode"] for e in eps
                if all(scored((led.latest(e["episode"], t) or {}).get("state")) for t in tags)}
    spent = led.spent() if led is not None else 0.0
    todo = [e for e in eps if e.get("episode") not in done]
    budget = cfg["cap_usd"] * (1 - cfg.get("hold_back", 0))
    real = sum(per[t].get("real", 0.0) for e in todo if e["track"] == "real" for t in tags)
    pair = sum(per[t].get("sim", 0.0) for t in tags)
    n_sim = sum(1 for e in todo if e["track"] == "sim")
    room = budget - spent - real
    fit = min(n_sim, int(room // pair)) if pair > 0 and room > 0 else 0
    return {"usd_per_episode": {t: {k: round(v, 2) for k, v in per[t].items()} for t in tags}, "basis": basis,
            "spent_usd": round(spent, 2), "real_events_to_play": sum(1 for e in todo if e["track"] == "real"),
            "real_events_usd": round(real, 2), "sim_pair_usd": round(pair, 2),
            "planned_within_usd": round(budget, 2), "held_back_usd": round(cfg["cap_usd"] - budget, 2),
            "sim_pairs_listed": n_sim, "sim_pairs_expected": fit,
            "expected_total_usd": round(spent + real + fit * pair, 2), "real_fits": spent + real <= budget,
            "real_fits_cap": spent + real <= cfg["cap_usd"]}


def episodes_sha256(eps: list[dict]) -> str:
    """SHA-256 of the round's task list in play order (track, season, episode; never a task's set or stratum). The
    config's ``episodes_sha256`` fixes the list before any play: ``run --go`` refuses another list."""
    rows = [[e.get("track", "sim"), e["season"], e["episode"]] for e in eps]
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def run_dir(runs: Path, ep: dict, tag: str) -> Path:
    return runs / f"{ep['season']}-{tag}"


class Ledger:
    """The round's ledger: one row per attempt and event (started, then its end), an attempt's last row winning. A torn
    line stops the read: a ledger that cannot be read is not trusted."""

    def __init__(self, path: Path):
        self.path = path
        self.rows: dict[tuple[str, str, int], dict] = {}
        for line in path.read_text().splitlines() if path.exists() else []:
            r = json.loads(line)
            self.rows[(r["episode"], r["tag"], int(r.get("attempt", 1)))] = r

    def add(self, **row) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        row.setdefault("attempt", 1)
        row["at"] = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
        with self.path.open("a") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.rows[(row["episode"], row["tag"], row["attempt"])] = row

    def spent(self) -> float:
        return sum(r["usd"] for r in self.rows.values())

    def latest(self, episode: str, tag: str) -> dict | None:
        rs = [r for (e, t, _a), r in self.rows.items() if e == episode and t == tag]
        return max(rs, key=lambda r: int(r.get("attempt", 1))) if rs else None

    def reserve(self, m: dict, factor: float) -> float:
        seen = [r["usd"] for (_e, t, _a), r in self.rows.items() if t == m["tag"] and r["state"] != "started"]
        return factor * max([cost(m["tokens_seen"], m["usd_per_mtok"]), *seen])


def scored(state: str | None) -> bool:
    return bool(state) and state.startswith("finished")


def next_attempt(row: dict | None) -> int | None:
    """The attempt to play for one model and episode: 1 (or the same one again after a void one), 2 after one
    infrastructure failure or a crash; None when it is done (finished) or can no longer be (a second infrastructure
    failure, the round cap, a wrong prompt, an exclusion)."""
    if row is None:
        return 1
    a, st = int(row.get("attempt", 1)), row["state"]
    if st == "void":
        return a
    if st.startswith(("infra", "started")) and a == 1:
        return 2
    return None


def command(cfg: dict, m: dict, ep: dict, seasons: Path, runs: Path, base_url: str, desk: dict | None = None) -> list[str]:
    cmd = [sys.executable, str(ROOT / "scripts" / "run_episode.py"), "--model", m["model"], "--base-url", base_url,
           "--reasoning-effort", cfg["reasoning_effort"]]
    if ep.get("track") == "real":                     # V1's real-event track: its own data, no desk, no probe
        return [*cmd, "--world", "v1", "--events", ep["episode"], "--runs-dir", str(runs), "--run", f"{REAL}-{m['tag']}",
                "--tag", m["tag"], "--parallel", "1", "--progress"]
    d = desk or {}
    sd = seasons / ep["season"]
    return [*cmd, "--world", "v3s1", "--data-root", str(sd / "root"), "--seismic-fields", str(sd / "seismic"),
            *(x for k in DESK_PATHS if d.get(k) for x in (f"--{k.replace('_', '-')}", str(d[k]))),
            "--events", ep["episode"], "--runs-dir", str(runs), "--run", f"{ep['season']}-{m['tag']}", "--tag", m["tag"],
            "--parallel", "1", "--progress", "--awareness-probe"]


def result(runs: Path, ep: dict, tag: str) -> dict | None:
    """The runner's last row for the episode, with the awareness probe's tokens added from the log, and what the log
    says about internal errors (a tool that failed inside the desk; the agent was shown a generic error) and the budget
    stop."""
    d = run_dir(runs, ep, tag)
    rp = d / "results.jsonl"
    rows = [json.loads(x) for x in rp.read_text().splitlines() if x.strip()] if rp.exists() else []
    row = next((r for r in reversed(rows) if r.get("event_id") == ep["episode"] and r.get("tag") == tag), None)
    if row is None:
        return None
    tok = usage_tokens(row.get("usage") or {})
    p = d / "episodes" / f"{ep['episode']}.{tag}.json"
    lg = json.loads(p.read_text()) if p.exists() else {}
    extra = usage_tokens((lg.get("awareness_probe") or {}).get("usage") or {})
    return {"tokens": {k: tok[k] + extra[k] for k in KINDS}, "error": row.get("error"),
            "end_reason": row.get("end_reason"), "prompt_version": row.get("prompt_version"), "log": p.exists(),
            "internal_errors": sum(1 for w in lg.get("turns") or [] for c in w.get("calls") or []
                                   if "internal_error" in c),
            "budget_stop": (lg.get("harness") or {}).get("budget_stop")}


def classify(res: dict | None, why: str | None, want_prompt: str) -> str:
    """The attempt's state, by the rules fixed before the round (module docstring, "Failures")."""
    if why == "round cap":
        return "stopped: round cap"
    if res is None:
        return "infra: no result row (the runner ended without writing one)"
    err = res["error"]
    if err:
        kind = ("endpoint" if str(err).startswith("APIError") else "interrupted" if str(err).startswith("Interrupted")
                else "runner")
        return f"infra: {kind}: {str(err)[:200]}"
    if res["end_reason"] not in FINISHED or not res["log"]:
        return f"infra: runner: end {res['end_reason']}, log {'written' if res['log'] else 'missing'}"
    if res["internal_errors"]:
        return f"infra: desk: {res['internal_errors']} tool answer(s) were internal errors"
    if res["prompt_version"] != want_prompt:
        return f"failed: prompt {res['prompt_version']}, the round's is {want_prompt}"
    return "finished: episode cap" if (why == "episode cap" or res["budget_stop"]) else "finished"


def play(cmd: list[str], price: dict, spent: float, cfg: dict) -> tuple[dict, str | None]:
    """Run one episode and watch its cost: (the last token counts seen, why it was signalled or None). Near the round's
    cap: SIGTERM (it stops at its next model call). Past the episode's cap: SIGUSR1 (the runner's budget stop: no more
    model calls, the day runs out). Only the process started here is ever signalled."""
    tok, why = dict.fromkeys(KINDS, 0), None
    proc = subprocess.Popen(cmd, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True, cwd=ROOT)
    try:
        for line in proc.stderr:
            print(line, end="", file=sys.stderr)
            m = PROGRESS.search(line)
            if not m or why == "round cap":
                continue
            tok = tokens_of(*map(int, m.groups()))
            usd = cost(tok, price)
            if spent + usd + cfg["turn_reserve_usd"] > cfg["cap_usd"]:
                why = "round cap"
                proc.send_signal(signal.SIGTERM)
            elif why is None and usd + cfg["turn_reserve_usd"] > cfg["episode_cap_usd"]:
                why = "episode cap"
                proc.send_signal(signal.SIGUSR1)
        proc.wait()
    except BaseException:
        proc.terminate()
        proc.wait()
        raise
    return tok, why


def set_aside(runs: Path, cfg: dict, ep: dict, tag: str, attempt: int, where: str) -> list[str]:
    """Move an attempt's log (and its side file) out of the run's episodes/ into <runs>/rounds/<round>/<where>/, so a
    rerun never writes over it and score-logs never reads it."""
    src = run_dir(runs, ep, tag) / "episodes"
    dst = runs / "rounds" / cfg["round"] / where
    moved = []
    for suffix in (".json", ".shown.json.gz"):
        p = src / f"{ep['episode']}.{tag}{suffix}"
        if p.exists():
            dst.mkdir(parents=True, exist_ok=True)
            q = dst / f"{ep['episode']}.{tag}.a{attempt}{suffix}"
            if q.exists():
                raise SystemExit(f"{q} exists: the ledger and the folder disagree")
            p.rename(q)
            moved.append(str(q.relative_to(runs)))
    return moved


def run(cfg: dict, eps: list[dict], seasons: Path, runs: Path, base_url: str, go: bool, make=command,
        selection_sha: str | None = None, max_pairs: int | None = None, desk: dict | None = None) -> dict:
    todo = missing(cfg)
    if todo:
        raise SystemExit("not ready: " + "; ".join(todo))
    if go and cfg.get("episodes_sha256") != episodes_sha256(eps):
        raise SystemExit(f"the round's task list is fixed by rule before any play: this plan's is {episodes_sha256(eps)}"
                         f", the config's {cfg.get('episodes_sha256')}. Commit plan's episodes_sha256 in the config "
                         "first, once the selection is made")
    led = Ledger(runs / "rounds" / cfg["round"] / "ledger.jsonl")
    other = {r["selection_sha256"] for r in led.rows.values() if r.get("selection_sha256") not in (None, selection_sha)}
    if other:
        raise SystemExit("this round's ledger was started with another task selection: its episodes were picked "
                         "before the first model run, so go on with that selection or start a new round")
    planned = cfg["cap_usd"] * (1 - cfg.get("hold_back", 0))
    pairs = 0
    for ep in eps:
        if max_pairs is not None and pairs >= max_pairs:
            break
        last = {m["tag"]: led.latest(ep["episode"], m["tag"]) for m in cfg["models"]}
        nxt = {t: next_attempt(r) for t, r in last.items()}
        lost = [t for t in nxt if nxt[t] is None and not scored(last[t]["state"])]
        left = [m for m in cfg["models"] if nxt[m["tag"]] is not None]
        if lost or not left:
            continue                                  # played already, or a pair that can no longer be complete
        need = sum(led.reserve(m, cfg["reserve_factor"]) for m in left)
        track = ep.get("track", "sim")
        limit = planned if track == "sim" and all(nxt[m["tag"]] == 1 for m in left) else cfg["cap_usd"]
        if led.spent() + need > limit:
            print(f"stop: spent ${led.spent():.2f}, the next episode needs up to ${need:.2f}, its limit is "
                  f"${limit:.2f} (cap ${cfg['cap_usd']:.2f})")
            break
        want = cfg["real_prompt_version"] if track == "real" else cfg["prompt_version"]
        if go and ep.get("label") == "evalkey-1" and not (seasons / ep["season"] / "evalkey" /
                                                          f"{ep['episode']}.npz").exists():
            raise SystemExit(f"stop before {ep['season']}'s next episode: it is an eval-set task, and its eval key is "
                             "not in the season folder, so it would be scored on label A. Put the keys in place first")
        for m in left:
            cmd = make(cfg, m, ep, seasons, runs, base_url, desk)
            if not go:
                print(" ".join(cmd))
                continue
            attempt = nxt[m["tag"]]
            moved = set_aside(runs, cfg, ep, m["tag"], 1, "failed") if attempt == 2 else []
            before = led.spent()
            row = {"track": track, "season": ep["season"], "stratum": ep["stratum"], "episode": ep["episode"],
                   "tag": m["tag"], "attempt": attempt,
                   **({"selection_sha256": selection_sha} if selection_sha else {})}      # never the task's set
            led.add(**row, state="started", usd=round(led.reserve(m, cfg["reserve_factor"]), 4),
                    **({"set_aside": moved} if moved else {}))
            tok, why = play(cmd, m["usd_per_mtok"], before, cfg)
            res = result(runs, ep, m["tag"])
            if res:                                   # never less than was seen while it ran
                tok = {k: max(tok[k], res["tokens"][k]) for k in KINDS}
            state = classify(res, why, want)
            if state.startswith("infra") and not any(tok.values()):
                led.add(**row, state="void", usd=0.0)
                raise SystemExit(f"{ep['episode']} {m['tag']}: {state}; no tokens were used. Fix the cause and run "
                                 "again")
            led.add(**row, state=state, usd=round(cost(tok, m["usd_per_mtok"]), 4), tokens=tok)
            print(f"{ep['episode']} {m['tag']} (attempt {attempt}): {state}, "
                  f"${led.rows[(ep['episode'], m['tag'], attempt)]['usd']:.2f}; "
                  f"round ${led.spent():.2f} of ${cfg['cap_usd']:.2f}")
            if state == "stopped: round cap":
                return status(cfg, led)
            if not scored(state):
                more = ("run again to rerun it once, as attempt 2" if attempt == 1 and state.startswith("infra")
                        else "its pair is out of every comparison")
                raise SystemExit(f"stop: {ep['episode']} {m['tag']}: {state}. A person looks first; {more}")
        if go and all(scored((led.latest(ep["episode"], m["tag"]) or {}).get("state")) for m in cfg["models"]):
            pairs += 1
    return status(cfg, led)


def exclude(cfg: dict, runs: Path, eps: list[dict], episode: str, reason: str) -> dict:
    """Take a pair out of the round (the smoke pair, when something had to change after it): a row per model saying
    so, its cost kept as spent, its logs moved to <runs>/rounds/<round>/excluded/. The episode is never played again."""
    led = Ledger(runs / "rounds" / cfg["round"] / "ledger.jsonl")
    ep = next((e for e in eps if e["episode"] == episode), None)
    if ep is None:
        raise SystemExit(f"{episode} is not an episode of this round")
    for m in cfg["models"]:
        last = led.latest(episode, m["tag"])
        if last is None:
            continue
        moved = set_aside(runs, cfg, ep, m["tag"], int(last.get("attempt", 1)), "excluded")
        led.add(**{k: v for k, v in last.items() if k not in ("state", "at", "set_aside")},
                state=f"excluded: {reason}", set_aside=moved)
    return status(cfg, led)


def status(cfg: dict, led: Ledger) -> dict:
    """The spending, the complete pairs, every attempt that did not finish, and the config lines the dataset build
    needs."""
    tags = [m["tag"] for m in cfg["models"]]
    eps: dict[str, dict] = {}
    for (e, _t, _a), r in led.rows.items():
        eps.setdefault(e, r)
    whole = [e for e in eps if all(scored((led.latest(e, t) or {}).get("state")) for t in tags)]
    sims = [e for e in whole if eps[e].get("track", "sim") == "sim"]
    return {"round": cfg["round"], "spent_usd": round(led.spent(), 2), "cap_usd": cfg["cap_usd"],
            "complete_pairs": [{k: eps[e].get(k) for k in ("track", "season", "stratum", "episode")} for e in whole],
            "episode_cap_stops": {f"{e} {t}": r["usd"] for (e, t, _a), r in led.rows.items()
                                  if r["state"] == "finished: episode cap"},
            "not_complete": {f"{e} {t} a{a}": r["state"] for (e, t, a), r in led.rows.items()
                             if not scored(r["state"])},
            "usd_per_episode": {t: [r["usd"] for (_e, x, _a), r in led.rows.items() if x == t] for t in tags},
            "dates_utc": sorted({r["at"][:10] for r in led.rows.values()}),
            "model_runs": {s: [{"dir": f"runs/{s}-{t}"} for t in tags] for s in sorted({eps[e]["season"] for e in sims})},
            "real_runs": [f"runs/{REAL}-{t}" for t in tags] if len(whole) > len(sims) else []}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["plan", "run", "status", "exclude"])
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--seasons", default=str(ROOT / "runs" / "v2" / "seasons"), help="the folder of generated seasons")
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--base-url", default="", help="the model endpoint (.../v1)")
    ap.add_argument("--go", action="store_true", help="really call the models; without it, run prints its commands")
    ap.add_argument("--max-pairs", type=int, default=None,
                    help="end after this many pairs are complete in this call (the smoke run)")
    ap.add_argument("--selection", default=None,
                    help="the task selection (scripts/v3_select_tasks.py; hidden): simulated picks need it")
    ap.add_argument("--eval-set", default=None,
                    help="the eval set's pick file (hidden): picks on the config's held-out seasons need it")
    ap.add_argument("--desk-secret-file", help="run: the seismic desk's secret, passed to the runner by path")
    ap.add_argument("--wphase-gf", help="run: ga-wphase's Green's-function database")
    ap.add_argument("--wphase-python", help="run: the interpreter with ga-wphase installed")
    ap.add_argument("--out", help="plan: write the task list (hidden: it names the selected tasks) to this file")
    ap.add_argument("--episode", help="exclude: the episode to take out")
    ap.add_argument("--reason", help="exclude: why, in a few words (kept in the ledger)")
    a = ap.parse_args(argv)
    cfg = load_config(Path(a.config))
    runs, seasons = Path(a.runs_dir).resolve(), Path(a.seasons).resolve()
    led = Ledger(runs / "rounds" / cfg["round"] / "ledger.jsonl")
    if a.cmd == "status":
        print(json.dumps(status(cfg, led), indent=1))
        return 0
    sys.path.insert(0, str(ROOT / "scripts"))
    import v2_season_report as rep

    selection = rep.load_selection(a.selection) if a.selection else None
    eval_set = load_pinned(a.eval_set)
    eps = plan(cfg, seasons, selection, eval_set=eval_set)
    if a.cmd == "exclude":
        if not (a.episode and a.reason):
            raise SystemExit("exclude needs --episode and --reason")
        print(json.dumps(exclude(cfg, runs, eps, a.episode, a.reason), indent=1))
        return 0
    if a.cmd == "plan":
        todo = missing(cfg)
        priced = [m for m in cfg["models"] if None not in m["usd_per_mtok"].values()]
        print(json.dumps({"episodes": eps, "tasks_per_model": per_model(cfg, eps),
                          "selection": None if selection is None else
                          {"version": selection.get("selection_version"), "sha256": selection["sha256"]},
                          "eval_set": None if eval_set is None else
                          {"sha256": eval_set["sha256"], "seasons": (cfg.get("eval_set") or {}).get("seasons")},
                          "cap_usd": cfg["cap_usd"], "spent_usd": round(led.spent(), 2), "missing": todo,
                          "reserve_usd": {m["tag"]: round(led.reserve(m, cfg["reserve_factor"]), 2) for m in priced},
                          "episodes_sha256": episodes_sha256(eps),
                          "episodes_sha256_committed": cfg.get("episodes_sha256") == episodes_sha256(eps),
                          "expected": expected(cfg, eps, led)}, indent=1))
        if a.out:
            Path(a.out).write_text(json.dumps({"round": cfg["round"], "episodes_sha256": episodes_sha256(eps),
                                               "episodes": [{k: e[k] for k in ("track", "season", "episode",
                                                                               "label") if k in e}
                                                            for e in eps]}, indent=1) + "\n")
        return 1 if todo else 0
    if not a.base_url:
        raise SystemExit("run needs --base-url")
    desk = {k: getattr(a, k) for k in DESK_PATHS}
    if a.go and any(e["track"] == "sim" for e in eps) and not all(desk.values()):
        raise SystemExit("simulated episodes need --desk-secret-file, --wphase-gf and --wphase-python")
    if a.go and not os.environ.get("TSUNAMI_API_KEY"):
        raise SystemExit('set the key for this command only: TSUNAMI_API_KEY="$(cat <key file>)" .venv/bin/python '
                         "scripts/v3_model_round.py run ...")
    print(f"tasks per model: {json.dumps(per_model(cfg, eps))}", file=sys.stderr)
    print(json.dumps(run(cfg, eps, seasons, runs, a.base_url, a.go, selection_sha=None if selection is None else
                         selection["sha256"], max_pairs=a.max_pairs, desk=desk), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
