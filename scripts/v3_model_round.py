#!/usr/bin/env python3
"""A paired round of model runs on the simulated seasons, under a hard spending cap (docs/v3/model-runs.md).

    .venv/bin/python scripts/v3_model_round.py plan   --selection <hidden>/selection.json [--config hub/v3/model_rounds.json]
                                                        [--seasons runs/v2/seasons]
    .venv/bin/python scripts/v3_model_round.py run    --selection <hidden>/selection.json --base-url https://<endpoint>/v1 --go
    .venv/bin/python scripts/v3_model_round.py status

``plan`` lists the episodes, the reserves, how many main-set and quiet tasks each model plays, and what is missing; it
calls no model.

**The tasks.** The round plays only tasks of the task selection (scripts/v3_select_tasks.py, hidden): main-set tasks,
and a quiet task where a pick says ``"set": "quiet"``, never a dropped one. Each pick takes the next tasks of its season,
set and stratum (if it names one) in the season's index order that no earlier pick took, so the episodes depend on the
selection and the order only, never on a score. ``plan`` and ``run`` refuse without a selection or on a season it does
not hold, and ``run`` refuses a ledger started with another selection. The set is never passed to the runner: the
prompt, the desk and the run's logs do not carry it, and the ledger records the selection's SHA-256 only. Score-logs
with the same selection puts a quiet task in the quiet row, never in the headline. ``run`` without ``--go`` prints the
commands and calls no model either. With ``--go`` it plays one episode with every model before the next episode, by
scripts/run_episode.py, one process at a time. This script never reads, prints or passes on a key: run_episode.py
takes it from its own environment.

**The cap.** Cost is counted from the tokens the endpoint reports and the config's prices. An episode is started only
if every model can play it inside the cap: spent + the models' reserves <= cap, a reserve being ``reserve_factor`` times
the dearest episode of that model so far (the config's ``tokens_seen`` before the first). While an episode runs, its
cost is read after every turn, and its process is asked to stop when the round comes within ``turn_reserve_usd`` of the
cap or the episode passes ``episode_cap_usd``. Tokens of failed requests are not reported by an endpoint and are not
counted, and one turn can cost more than the turn reserve, so set a spending limit on the key as well.

Every episode is a line in the ledger, ``<runs>/rounds/<round>/ledger.jsonl``: once when it starts, at its reserve, and
once when it ends, at its cost. An episode with no end line (a crash) keeps its reserve as spent. ``run`` again goes on
where it stopped: a finished episode is not played twice; one that was stopped or failed after using
tokens is not retried; one that failed before any (a wrong key or address) stops the round and can be. An episode that
some model did not finish is in no comparison."""

from __future__ import annotations

import argparse
import datetime as dt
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
    return cfg


def missing(cfg: dict) -> list[str]:
    """What must be filled in before a run."""
    out = [f"{m['tag']}: price of {k} tokens" for m in cfg["models"] for k in KINDS if m["usd_per_mtok"].get(k) is None]
    return out + ([] if cfg.get("prompt_version") else ["prompt_version"])


def cost(tokens: dict, price: dict) -> float:
    return sum(tokens[k] * price[k] for k in KINDS) / 1e6


def tokens_of(prompt: int, completion: int, cached: int, cache_write: int) -> dict:
    """The runner's counts as the four priced kinds (its prompt count includes the cached and the written tokens)."""
    return {"input": max(0, prompt - cached - cache_write), "cached": cached, "cache_write": cache_write,
            "output": completion}


def usage_tokens(u: dict) -> dict:
    return tokens_of(*(int(u.get(k) or 0) for k in ("prompt_tokens", "completion_tokens", "cached_tokens",
                                                   "cache_write_tokens")))


SETS = ("main", "quiet")


def plan(cfg: dict, seasons: Path, selection: dict | None) -> list[dict]:
    """The round's episodes in play order: for each pick the next tasks of that season, task set (``main`` unless the
    pick says ``quiet``) and stratum (if the pick names one; V1's threat / advisory / null from the play rows), in index
    order, that no earlier pick took. ``selection``: the task selection (``v2_season_report.load_selection``)."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import v2_season_report as rep

    if selection is None:
        raise SystemExit("the round needs the task selection (--selection): it plays main-set and quiet tasks only")
    taken: set[tuple[str, str]] = set()
    out = []
    for p in cfg["picks"]:
        want, st = p.get("set", "main"), p.get("stratum")
        if want not in SETS:
            raise SystemExit(f"a pick's set is one of {SETS}, not {want!r}")
        sd = seasons / p["season"]
        sets = rep.selection_sets(selection, rep.load_manifest(sd)["season"]["season"])
        ids = [e for e in rep.pick(sd, sys.maxsize, [st] if st else None)
               if sets.get(e) == want and (p["season"], e) not in taken][:p["n"]]
        if len(ids) < p["n"]:
            raise SystemExit(f"{p['season']} has {len(ids)} {want}{' ' + st if st else ''} tasks left for a pick of "
                             f"{p['n']}")
        taken.update((p["season"], e) for e in ids)
        out += [{"season": p["season"], "stratum": st or stratum_of(sd, e), "episode": e, "set": want} for e in ids]
    return out


def stratum_of(season_dir: Path, episode: str) -> str | None:
    """The episode's stratum from its play row (R0's), or None before ``play``."""
    rp = season_dir / "rows" / f"{episode}.json"
    return json.loads(rp.read_text())["policies"]["R0"]["stratum"] if rp.exists() else None


def per_model(cfg: dict, eps: list[dict]) -> dict:
    """How many main-set and quiet tasks each model plays (the same tasks: the round is paired)."""
    n = {k: sum(1 for e in eps if e["set"] == k) for k in SETS}
    return {m["tag"]: dict(n) for m in cfg["models"]}


class Ledger:
    def __init__(self, path: Path):
        self.path = path
        self.rows: dict[tuple[str, str], dict] = {}
        for line in path.read_text().splitlines() if path.exists() else []:
            r = json.loads(line)                    # a torn line stops here: a ledger that cannot be read is not trusted
            self.rows[(r["episode"], r["tag"])] = r

    def add(self, **row) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        row["at"] = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
        with self.path.open("a") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.rows[(row["episode"], row["tag"])] = row

    def spent(self) -> float:
        return sum(r["usd"] for r in self.rows.values())

    def reserve(self, m: dict, factor: float) -> float:
        seen = [r["usd"] for (_e, t), r in self.rows.items() if t == m["tag"] and r["state"] != "started"]
        return factor * max([cost(m["tokens_seen"], m["usd_per_mtok"]), *seen])


def command(cfg: dict, m: dict, ep: dict, seasons: Path, runs: Path, base_url: str) -> list[str]:
    return [sys.executable, str(ROOT / "scripts" / "run_episode.py"), "--model", m["model"], "--base-url", base_url,
            "--reasoning-effort", cfg["reasoning_effort"], "--data-root", str(seasons / ep["season"] / "root"),
            "--events", ep["episode"], "--runs-dir", str(runs), "--run", f"{ep['season']}-{m['tag']}", "--tag", m["tag"],
            "--parallel", "1", "--progress", "--awareness-probe"]


def result(runs: Path, ep: dict, tag: str) -> dict | None:
    """The runner's row for the episode, with the awareness probe's tokens added from the log."""
    d = runs / f"{ep['season']}-{tag}"
    rows = [json.loads(x) for x in (d / "results.jsonl").read_text().splitlines()] if (d / "results.jsonl").exists() else []
    row = next((r for r in reversed(rows) if r.get("event_id") == ep["episode"] and r.get("tag") == tag), None)
    if row is None:
        return None
    tok = usage_tokens(row.get("usage") or {})
    p = d / "episodes" / f"{ep['episode']}.{tag}.json"
    probe = (json.loads(p.read_text()).get("awareness_probe") or {}) if p.exists() else {}
    extra = usage_tokens(probe.get("usage") or {})
    return {"tokens": {k: tok[k] + extra[k] for k in KINDS}, "error": row.get("error"),
            "prompt_version": row.get("prompt_version")}


def play(cmd: list[str], price: dict, spent: float, cfg: dict) -> tuple[dict, str | None]:
    """Run one episode and watch its cost: (the last token counts seen, why it was stopped or None). Only the process
    started here is ever signalled."""
    tok, why = dict.fromkeys(KINDS, 0), None
    proc = subprocess.Popen(cmd, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True, cwd=ROOT)
    try:
        for line in proc.stderr:
            print(line, end="", file=sys.stderr)
            m = PROGRESS.search(line)
            if not m or why:
                continue
            i, o, c, w = map(int, m.groups())
            tok = tokens_of(i, o, c, w)
            usd = cost(tok, price)
            if spent + usd + cfg["turn_reserve_usd"] > cfg["cap_usd"]:
                why = "round cap"
            elif usd + cfg["turn_reserve_usd"] > cfg["episode_cap_usd"]:
                why = "episode cap"
            if why:
                proc.send_signal(signal.SIGTERM)         # run_episode.py stops at its next model call and writes its log
        proc.wait()
    except BaseException:
        proc.terminate()
        proc.wait()
        raise
    return tok, why


def run(cfg: dict, eps: list[dict], seasons: Path, runs: Path, base_url: str, go: bool, make=command,
        selection_sha: str | None = None) -> dict:
    todo = missing(cfg)
    if todo:
        raise SystemExit("not ready: " + "; ".join(todo))
    led = Ledger(runs / "rounds" / cfg["round"] / "ledger.jsonl")
    other = {r["selection_sha256"] for r in led.rows.values() if r.get("selection_sha256") not in (None, selection_sha)}
    if other:
        raise SystemExit("this round's ledger was started with another task selection: its episodes were picked "
                         "before the first model run, so go on with that selection or start a new round")
    for ep in eps:
        states = {m["tag"]: led.rows.get((ep["episode"], m["tag"]), {}).get("state", "void") for m in cfg["models"]}
        left = [m for m in cfg["models"] if states[m["tag"]] == "void"]
        broken = [t for t, x in states.items() if x not in ("void", "finished")]
        if not left or broken:
            continue                                  # played already, or a pair that can no longer be complete
        need = sum(led.reserve(m, cfg["reserve_factor"]) for m in left)
        if led.spent() + need > cfg["cap_usd"]:
            print(f"stop: spent ${led.spent():.2f}, the next episode needs up to ${need:.2f}, cap ${cfg['cap_usd']:.2f}")
            break
        for m in left:
            cmd = make(cfg, m, ep, seasons, runs, base_url)
            if not go:
                print(" ".join(cmd))
                continue
            before = led.spent()
            row = {"season": ep["season"], "stratum": ep["stratum"], "episode": ep["episode"], "tag": m["tag"],
                   **({"selection_sha256": selection_sha} if selection_sha else {})}      # never the task's set
            led.add(**row, state="started", usd=round(led.reserve(m, cfg["reserve_factor"]), 4))
            tok, why = play(cmd, m["usd_per_mtok"], before, cfg)
            res = result(runs, ep, m["tag"])
            if res:                                   # never less than was seen while it ran
                tok = {k: max(tok[k], res["tokens"][k]) for k in KINDS}
            state = ("stopped: " + why if why else "failed: no result" if res is None else
                     "failed: " + str(res["error"])[:200] if res["error"] else "finished")
            if state == "finished" and res["prompt_version"] != cfg["prompt_version"]:
                state = f"failed: prompt {res['prompt_version']}, the round's is {cfg['prompt_version']}"
            if state.startswith("failed") and not any(tok.values()):
                led.add(**row, state="void", usd=0.0)
                raise SystemExit(f"{ep['episode']} {m['tag']}: {state}; no tokens were used. Fix the cause and run again")
            led.add(**row, state=state, usd=round(cost(tok, m["usd_per_mtok"]), 4), tokens=tok)
            print(f"{ep['episode']} {m['tag']}: {state}, ${led.rows[(ep['episode'], m['tag'])]['usd']:.2f}; "
                  f"round ${led.spent():.2f} of ${cfg['cap_usd']:.2f}")
            if state != "finished":                   # the pair is broken: do not pay for its other half
                break
        if any(r["state"] == "stopped: round cap" for r in led.rows.values()):
            break
    return status(cfg, led)


def status(cfg: dict, led: Ledger) -> dict:
    """The spending, the complete pairs, and the config lines the dataset build needs."""
    tags = [m["tag"] for m in cfg["models"]]
    eps = {e: r for (e, _t), r in led.rows.items()}
    whole = [e for e in eps if all(led.rows.get((e, t), {}).get("state") == "finished" for t in tags)]
    return {"round": cfg["round"], "spent_usd": round(led.spent(), 2), "cap_usd": cfg["cap_usd"],
            "complete_pairs": [{k: eps[e][k] for k in ("season", "stratum", "episode")} for e in whole],
            "not_complete": {f"{e} {t}": r["state"] for (e, t), r in led.rows.items() if e not in whole},
            "usd_per_episode": {t: [r["usd"] for (_e, x), r in led.rows.items() if x == t] for t in tags},
            "dates_utc": sorted({r["at"][:10] for r in led.rows.values()}),
            "model_runs": {s: [{"dir": f"runs/{s}-{t}"} for t in tags]
                           for s in sorted({eps[e]["season"] for e in whole})}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["plan", "run", "status"])
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--seasons", default=str(ROOT / "runs" / "v2" / "seasons"), help="the folder of generated seasons")
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--base-url", default="", help="the model endpoint (.../v1)")
    ap.add_argument("--go", action="store_true", help="really call the models; without it, run prints its commands")
    ap.add_argument("--selection", default=None,
                    help="the task selection (scripts/v3_select_tasks.py; hidden): plan and run refuse without it")
    a = ap.parse_args(argv)
    cfg = load_config(Path(a.config))
    runs, seasons = Path(a.runs_dir).resolve(), Path(a.seasons).resolve()
    led = Ledger(runs / "rounds" / cfg["round"] / "ledger.jsonl")
    if a.cmd == "status":
        print(json.dumps(status(cfg, led), indent=1))
        return 0
    sys.path.insert(0, str(ROOT / "scripts"))
    import v2_season_report as rep

    selection = rep.load_selection(a.selection)
    eps = plan(cfg, seasons, selection)
    if a.cmd == "plan":
        todo = missing(cfg)
        priced = [m for m in cfg["models"] if None not in m["usd_per_mtok"].values()]
        print(json.dumps({"episodes": eps, "tasks_per_model": per_model(cfg, eps),
                          "selection": {"version": selection.get("selection_version"), "sha256": selection["sha256"]},
                          "cap_usd": cfg["cap_usd"], "spent_usd": round(led.spent(), 2), "missing": todo,
                          "reserve_usd": {m["tag"]: round(led.reserve(m, cfg["reserve_factor"]), 2) for m in priced},
                          "expected_usd": {m["tag"]: round(cost(m["tokens_seen"], m["usd_per_mtok"]), 2)
                                           for m in priced}}, indent=1))
        return 1 if todo else 0
    if not a.base_url:
        raise SystemExit("run needs --base-url")
    print(f"tasks per model: {json.dumps(per_model(cfg, eps))}", file=sys.stderr)
    print(json.dumps(run(cfg, eps, seasons, runs, a.base_url, a.go, selection_sha=selection["sha256"]), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
