"""TsunamiSimEnv events as a folder bundle: one task per event on the tsunamisim env, its clock armed frozen at the page
time (origin + 3 min), played on tsunamisim_core's system prompt from the page digest, woken between turns by the
tsunamisim-hook post-turn hook and graded by tsunamisim-verifier through the env's hidden grade tool.

The step DAG is GridSim desk's: deploy_env, apply_server_config (load the event), modify_env_tool_access (show the
hidden tools to the hook role; hide the gateway's get_time from the agent), deploy_agent, sync_env_clock (frozen),
prompt_agent with the post-turn hook, env_outcome_verifier."""

from __future__ import annotations

import json
from pathlib import Path

from tsunamisim_core import data as D
from tsunamisim_core import paths
from tsunamisim_core.prompt import system_prompt
from tsunamisim_core.session import Session

from .server import ENV, HIDDEN, HOOK_ROLE, LOAD_URI, clock_iso

HOOK = "tsunamisim-hook"
VERIFIER = "tsunamisim-verifier"
ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
ARTIFACT_FILES = {HOOK: "hook.py", VERIFIER: "verify.py"}
CLOCK_TOOL = "get_time"
MODEL_PARAMS = {"max_tokens": 8192}
EFFORT = "high"
PLAY_SECONDS = 6 * 3600
BUNDLE = "tsunamisim"
LICENCE = ("Data: USGS ComCat earthquake solutions and NWS PTWC/NTWC products (public domain); NOAA NDBC DART and "
           "CO-OPS tide gauges (public domain); IOC Sea Level Station Monitoring Facility gauges and the truth derived "
           "from them (CC BY-NC 4.0, non-commercial, DOI 10.14284/482). The image carries data/v1 unchanged; "
           "data/LICENSE and data/v1/manifest.d/*.json give every file's source and terms.")


def steps(event_id: str, *, data_root: str | None = None, settings: dict | None = None,
          agent: str | None = None) -> list[dict]:
    """The task for one event. ``settings`` are passed to the env's load as they are (the env refuses unknown keys)."""
    s = Session(event_id, data_root, settings)
    page = s.wakes[0]
    load_args = {"event_id": event_id} | ({"settings": settings} if settings else {})
    return [
        {"id": "deploy", "type": "deploy_env", "env_id": ENV},
        {"id": "load-event", "type": "apply_server_config", "env_id": ENV,
         "directives": [{"service": ENV, "uri": LOAD_URI, "args": load_args}]},
        {"id": "hook-tools", "type": "modify_env_tool_access", "env_id": ENV, "action": "enable", "role": HOOK_ROLE,
         "tools": list(HIDDEN)},
        {"id": "hide-clock", "type": "modify_env_tool_access", "env_id": ENV, "action": "disable", "role": "default",
         "tools": [CLOCK_TOOL]},
        {"id": "deploy-agent", "type": "deploy_agent", "env_ids": [ENV]} | ({"a2a_agent_id": agent} if agent else {}),
        {"id": "clock", "type": "sync_env_clock", "env_id": ENV, "virtual_time": clock_iso(page["t"]),
         "virtual_seconds_per_real_second": 0, "tolerate_missing_sync_time": False},
        {"id": "play", "type": "prompt_agent", "prompt_id": f"tsunamisim-v1-{event_id}",
         "system_prompt": system_prompt(s.zones, s.settings), "prompt": page["digest"],
         "max_conversation_turns": s.settings["max_turns"], "model_params": MODEL_PARAMS, "effort": EFFORT,
         "timeout_seconds": PLAY_SECONDS, "post_turn_hooks": [{"file_artifact_id": HOOK, "params": {"env_id": ENV}}]},
        {"id": "grade", "type": "env_outcome_verifier", "env_id": ENV, "file_artifact_id": VERIFIER,
         "verifier_id": "tsunamisim", "score_aggregator": "weighted_average"},
    ]


def event_ids(data_root: str | None = None, splits: list[str] | None = None) -> list[str]:
    """Every event of events.json with data on disk, in its order, of ``splits`` if given."""
    root = paths.data_root(data_root)
    return [e["event_id"] for e in D.load_events(root) if (splits is None or e["split"] in splits)
            and paths.event_dir(root, e["event_id"]).exists()]


def readme(rows: list[dict]) -> str:
    lines = [
        "# TsunamiSimEnv V1 tasks",
        "",
        ("Each task replays one real tsunami event on the `tsunamisim` env (`agent-env tsunamisim setup` registers it "
         "on the gateway provider): the agent is the PTWC duty scientist, paged at origin + 3 min, and issues threat "
         "levels per forecast zone until origin + 24 h. The env's twelve desk tools are the agent's; `next_wakeup`, "
         "`advance_to`, `episode` and `grade` are hidden by default and answer the `hook` role only, and the gateway's "
         "`get_time` is hidden from the agent. The clock is armed frozen at the page time; after each turn the "
         f"`{HOOK}` post-turn hook moves it to the desk's next wake-up and wakes the agent with the wake digest. "
         f"`{VERIFIER}` reads the grade through the hidden `grade` tool: the score is S_event = 1 - C / C_idle, or "
         "1 - C / C_max on a null event (C_idle = 0), with C, miss and fa in the result's metadata. The run's "
         "score is clipped to [0, 1] by the weighted_average aggregator; the raw reward is in the metadata."),
        "",
        ("Written by `scripts/desk_tasks.py`; `scripts/desk_e2e.py` plays one end to end with a scripted reference "
         "policy and checks it against an in-process Session. The tasks deploy the framework's default agent; "
         "`scripts/desk_tasks.py --agent <id>` writes them for another."),
        "",
        "| task | event | split |",
        "|---|---|---|",
    ]
    lines += [f"| `{r['event_id']}` | {r.get('name') or r.get('place') or ''} | {r['split']} |" for r in rows]
    return "\n".join(lines + ["", LICENCE, ""])


def generate(out: Path, *, events: list[str] | None = None, data_root: str | None = None, agent: str | None = None,
             settings: dict | None = None) -> list[str]:
    """Write the bundle into ``out``: README.md, the hook, the verifier and tasks/<event_id>.json for ``events`` or
    every event with data, in events.json's order."""
    known = event_ids(data_root)
    events = known if events is None else events
    if unknown := [e for e in events if e not in known]:
        raise ValueError(f"no data for events {unknown}")
    by_id = {e["event_id"]: e for e in D.load_events(paths.data_root(data_root))}
    _write(out / "README.md", readme([by_id[e] for e in events]).encode())
    for artifact, name in ARTIFACT_FILES.items():
        _write(out / "artifacts" / artifact / name, (ARTIFACTS / artifact / name).read_bytes())
    for event_id in events:
        task = steps(event_id, data_root=data_root, settings=settings, agent=agent)
        _write(out / "tasks" / f"{event_id}.json", (json.dumps(task, indent=2, ensure_ascii=False) + "\n").encode())
    return events


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


__all__ = ["ARTIFACTS", "BUNDLE", "HOOK", "VERIFIER", "event_ids", "generate", "steps"]
