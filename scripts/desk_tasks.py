"""Write the TsunamiSimEnv V1 task bundle: bundles/tsunamisim/{README.md, artifacts/, tasks/<event_id>.json}, one task
per event with data under data/v1 (agentenv_tsunamisim.desk_tasks builds each task). Nothing is registered anywhere: run
the bundle with `agent-env run bundles/tsunamisim --task <event_id>` or scripts/desk_e2e.py.

    .venv/bin/python scripts/desk_tasks.py                      # every event, into bundles/tsunamisim
    .venv/bin/python scripts/desk_tasks.py --split eval         # the eval split only
    .venv/bin/python scripts/desk_tasks.py --events 2021-03-04-kermadec --agent <a2a agent id> --out /tmp/b
    .venv/bin/python scripts/desk_tasks.py --egress-allow <model endpoint host> --out /tmp/b   # + egress allowlist

A V2 season's tasks (--data-root <season>/root) take the run's date from the run's seed (ptwc_date, ptwc_next_date):
--seed-out writes it, for today or --anchor-date, as a context JSON (agent-env task run --context-json) or a .csv
(agent-env task run-batch --seeds), and writes no bundle. `agent-env run` passes no seed: for it, write the bundle with
--anchor-date on the day it runs, which renders the tasks on that day.

    .venv/bin/python scripts/desk_tasks.py --data-root <season>/root --out /tmp/v2     # the V2 tasks
    .venv/bin/python scripts/desk_tasks.py --seed-out /tmp/run-seed.json                # today's seed

Every task deploys the agent with its own tools off (no shell, files, web search or fetch: the env's tools are its
only ones). --egress-allow also writes an egress allowlist (deploy_agent network_policy) for sandbox providers that
enforce one; local Docker does not (it refuses an allowlist with hosts), so the default bundle has none.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from agentenv_tsunamisim import desk_tasks


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=REPO / "bundles" / desk_tasks.BUNDLE)
    ap.add_argument("--events", nargs="+", help="event ids (default: every event with data)")
    ap.add_argument("--split", nargs="+", choices=["dev", "showcase", "eval"], help="only these splits")
    ap.add_argument("--agent", help="a2a_agent_id for deploy_agent (default: the framework's default agent)")
    ap.add_argument("--data-root", help="data root (default: $TSUNAMISIM_DATA or data/v1)")
    ap.add_argument("--settings", type=json.loads, help="session settings JSON passed to the env's load")
    ap.add_argument("--clean", action="store_true", help="remove --out's tasks/ first (drop tasks of removed events)")
    ap.add_argument("--egress-allow", nargs="+", metavar="HOST",
                    help="hosts the agent's sandbox may reach (deploy_agent network_policy allowlist), e.g. the model "
                         "endpoint's host; the provider adds its own tunnel hosts for the env")
    ap.add_argument("--anchor-date", metavar="YYYY-MM-DD",
                    help="V2 episodes: render the tasks on this day (for agent-env run, which passes no seed); with "
                         "--seed-out, the seed's day. Default: the tasks take the run's date from the run's seed")
    ap.add_argument("--seed-out", type=Path, metavar="FILE",
                    help="write a run's seed for the V2 tasks (today, UTC, or --anchor-date) to FILE, a context JSON "
                         "or a .csv, and nothing else")
    a = ap.parse_args(argv)
    if a.seed_out:
        print(json.dumps(desk_tasks.write_seed(a.seed_out, a.anchor_date)))
        return 0
    events = a.events
    if a.split:
        in_split = desk_tasks.event_ids(a.data_root, a.split)
        events = [e for e in (events or in_split) if e in in_split]
    if a.clean and (a.out / "tasks").is_dir():
        shutil.rmtree(a.out / "tasks")
    written = desk_tasks.generate(a.out, events=events, data_root=a.data_root, agent=a.agent, settings=a.settings,
                                  egress_allow=a.egress_allow, anchor_date=a.anchor_date)
    print(f"wrote {len(written)} tasks to {a.out}")
    for event_id in written:
        print(f"  tasks/{event_id}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
