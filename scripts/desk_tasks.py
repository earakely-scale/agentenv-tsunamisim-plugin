"""Write the TsunamiSimEnv V1 task bundle: bundles/tsunamisim/{README.md, artifacts/, tasks/<event_id>.json}, one task
per event with data under data/v1 (agentenv_tsunamisim.desk_tasks builds each task). Nothing is registered anywhere: run
the bundle with `agent-env run bundles/tsunamisim --task <event_id>` or scripts/desk_e2e.py.

    .venv/bin/python scripts/desk_tasks.py                      # every event, into bundles/tsunamisim
    .venv/bin/python scripts/desk_tasks.py --split eval         # the eval split only
    .venv/bin/python scripts/desk_tasks.py --events 2021-03-04-kermadec --agent <a2a agent id> --out /tmp/b
    .venv/bin/python scripts/desk_tasks.py --egress-allow <model endpoint host> --out /tmp/b   # + egress allowlist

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
                    help="V2 episodes: the day each event happens on, as the agent sees it (default: today, UTC; write "
                         "the bundle on the day it runs)")
    a = ap.parse_args(argv)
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
