"""A stateful shell CLI so a shell-driven agent can work one TsunamiSimEnv episode, one command at a time.

  desk_cli.py start --event ID --dir D [--tag T] [--data-root R]   # page the agent: prints the first wake-up
  desk_cli.py prompt --dir D                                       # the system prompt (role, zones, scoring, tools)
  desk_cli.py tools --dir D                                        # the tool definitions (JSON)
  desk_cli.py tool NAME '{"json": "args"}' --dir D                 # run a tool at the current virtual time
  desk_cli.py end-turn --dir D                                     # end the turn: prints the next wake-up or done
  desk_cli.py status --dir D                                       # virtual time, turn, done (never the score)
  desk_cli.py finish --dir D --score-out PATH                      # end the episode; the scored log goes to PATH

State in D is only {event, settings, the agent's actions so far} as JSON (state.json); every command rebuilds the
session by replaying those actions, which is deterministic. Nothing about future data, truth or scores is ever written
to D or printed: `finish` prints {"finished": true} and writes the scored episode log to --score-out, which the harness
should place outside the agent's reach (red team W6: an earlier version pickled the whole session, future data
included, into D, and printed the score).

For a scored run the harness, not the agent, must choose the event and directory, and the agent must not be able to
read data/v1 (it holds truth.json) or run this script with `start` itself. For hard isolation use the AgentEnv server
(docs/agentenv.md), where truth never leaves the environment container.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tsunamisim_core.logs import episode_log, result_row, write_log
from tsunamisim_core.prompt import system_prompt
from tsunamisim_core.session import Session
from tsunamisim_core.tools import call_tool, tool_specs

STATE = "state.json"


def emit(obj) -> None:
    sys.stdout.write(json.dumps(obj, separators=(",", ":"), ensure_ascii=False) + "\n")


def load(d: Path) -> tuple[Session, dict]:
    if not (d / STATE).exists():
        raise SystemExit(f"no episode in {d}: run `start` first")
    meta = json.loads((d / STATE).read_text())
    s = new_session(meta)
    for name, args in meta["actions"]:
        call_tool(s, name, args)
    return s, meta


def new_session(meta: dict) -> Session:
    st = {"forecast_module": meta["forecast_module"]} if meta.get("forecast_module") else {}
    return Session(meta["event_id"], meta.get("data_root"), st)


def save(d: Path, meta: dict) -> None:
    tmp = d / (STATE + ".tmp")
    tmp.write_text(json.dumps(meta))
    tmp.replace(d / STATE)


def wake_view(w: dict) -> dict:
    return {"turn": w["turn"], "t_utc": w["t_utc"], "reasons": w["reasons"], "digest": w["digest"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("start")
    p.add_argument("--event", required=True)
    p.add_argument("--tag", default="shell")
    p.add_argument("--data-root")
    p.add_argument("--forecast-module")
    p.add_argument("--force", action="store_true", help="overwrite an existing episode in --dir")
    for name in ("prompt", "tools", "end-turn", "status"):
        sub.add_parser(name)
    p = sub.add_parser("finish")
    p.add_argument("--score-out", help="where the scored episode log goes (outside --dir)")
    p = sub.add_parser("tool")
    p.add_argument("name")
    p.add_argument("args", nargs="?", default="{}")
    for sp in sub.choices.values():
        sp.add_argument("--dir", required=True)
    a = ap.parse_args(argv)
    d = Path(a.dir)

    if a.cmd == "start":
        if (d / STATE).exists() and not a.force:
            raise SystemExit(f"{d} already holds an episode (use --force to replace it)")
        d.mkdir(parents=True, exist_ok=True)
        meta = {"event_id": a.event, "tag": a.tag, "data_root": a.data_root, "forecast_module": a.forecast_module,
                "actions": [], "finished": False}
        s = new_session(meta)
        (d / "system_prompt.txt").write_text(system_prompt(s.zones, s.settings))
        (d / "tools.json").write_text(json.dumps(tool_specs(), indent=1))
        save(d, meta)
        emit({"event_id": a.event, "prompt_file": str(d / "system_prompt.txt"), "tools_file": str(d / "tools.json"),
              "wake": wake_view(s.wakes[-1])})
        return 0

    s, meta = load(d)
    if a.cmd == "prompt":
        sys.stdout.write(system_prompt(s.zones, s.settings))
        return 0
    if a.cmd == "tools":
        emit(tool_specs())
        return 0
    if a.cmd == "status":
        emit({**s.status(), "next_scheduled_wakeup_utc": None if s.done else call_free_timer(s)})
        return 0
    if meta.get("finished"):
        raise SystemExit("this episode is finished; see episode.json")
    if a.cmd in ("tool", "end-turn"):
        name = "end_turn" if a.cmd == "end-turn" else a.name
        args = a.args if a.cmd == "tool" else {}
        out = call_tool(s, name, args)
        meta["actions"].append([name, args])
        save(d, meta)
        emit(out)
        return 0
    if a.cmd == "finish":
        if not a.score_out:
            raise SystemExit("finish needs --score-out PATH (a harness-owned path outside the agent's reach)")
        out_path = Path(a.score_out).resolve()
        if d.resolve() in out_path.parents:
            raise SystemExit("--score-out must not be inside --dir")
        if not s.done:
            s._finish("finished_by_agent")
        log = episode_log(s, "shell", meta["tag"])
        write_log(log, out_path)
        out_path.with_suffix(".result.json").write_text(json.dumps(result_row(log)))
        meta["finished"] = True
        save(d, meta)
        emit({"finished": True})
        return 0
    return 2


def call_free_timer(s: Session) -> str | None:
    from tsunamisim_core.data import epoch_to_iso
    return epoch_to_iso(s.timer())


if __name__ == "__main__":
    sys.exit(main())
