"""TsunamiSimEnv events as a folder bundle: one task per event on the tsunamisim env, its clock armed frozen at the page
time (origin + 3 min), played on tsunamisim_core's system prompt from the page digest, woken between turns by the
tsunamisim-hook post-turn hook and graded by tsunamisim-verifier through the env's hidden grade tool.

The step DAG is GridSim desk's: deploy_env, apply_server_config (load the event), modify_env_tool_access (show the
hidden tools to the hook role; hide the gateway's get_time from the agent), deploy_agent, sync_env_clock (frozen),
prompt_agent with the post-turn hook, env_outcome_verifier.

No internet for the agent (contract section 0): deploy_agent turns off every tool of the agent's own
(builtin_tools {"disable": "*"}: no shell, files, web search or fetch; only the MCP servers the task gives it, i.e.
the env), its own web tools (web_tools false) and the peer_agents tools (peer_tools false). The framework refuses to
deploy an agent whose card can't take these, so no agent it deploys runs a task with tools of its own (an outside
agent played through the Episode API, behind an in-process proxy, does not get these fields: docs/agentenv.md). An
egress allowlist (network_policy) can be added with ``egress_allow``, for sandbox providers that enforce one."""

from __future__ import annotations

import json
from pathlib import Path

from tsunamisim_core import data as D
from tsunamisim_core import paths
from tsunamisim_core.prompt import system_prompt, world_of
from tsunamisim_core.session import Session
from tsunamisim_v2 import present as PRES

from .server import ENV, HIDDEN, HOOK_ROLE, LOAD_URI, clock_iso

HOOK = "tsunamisim-hook"
VERIFIER = "tsunamisim-verifier"
ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
ARTIFACT_FILES = {HOOK: "hook.py", VERIFIER: "verify.py"}
CLOCK_TOOL = "get_time"
MODEL_PARAMS = {"max_tokens": 8192}
EFFORT = "high"
PLAY_SECONDS = 6 * 3600
# The agent's own tools are all off; the env's MCP tools are its only ones (no internet: contract section 0).
AGENT_TOOLS = {"builtin_tools": {"disable": "*"}, "web_tools": False, "peer_tools": False}
BUNDLE = "tsunamisim"
LICENCE = ("Data: USGS ComCat earthquake solutions and NWS PTWC/NTWC products (public domain); NOAA NDBC DART and "
           "CO-OPS tide gauges (public domain); IOC Sea Level Station Monitoring Facility gauges and the truth derived "
           "from them (CC BY-NC 4.0, non-commercial, DOI 10.14284/482). The image carries data/v1 unchanged; "
           "data/LICENSE and data/v1/manifest.d/*.json give every file's source and terms.")


def network_policy(egress_allow: list[str] | None) -> dict | None:
    """An egress allowlist for the agent's sandbox: only ``egress_allow`` (the model endpoint's host, typically; each
    provider adds its own tunnel hosts, through which the agent reaches the env). None leaves egress to the provider."""
    if not egress_allow:
        return None
    hosts = list(dict.fromkeys(h.strip() for h in egress_allow if h and h.strip()))
    if not hosts or "*" in hosts:
        raise ValueError(f"egress_allow must name hosts, not {egress_allow!r}")
    return {"mode": "allowlist", "allow_hosts": hosts, "allow_cidrs": []}


def steps(event_id: str, *, data_root: str | None = None, settings: dict | None = None,
          agent: str | None = None, egress_allow: list[str] | None = None) -> list[dict]:
    """The task for one event. ``settings`` are passed to the env's load as they are (the env refuses unknown keys);
    ``egress_allow`` adds an egress allowlist to the agent's sandbox (``network_policy``). A V2 episode (world v2t1)
    gets the V2 prompt and its first page as tsunamisim_v2.present shows them (the env renders the same page when it
    loads the episode); the prompt has no per-turn-cap or context note, as for a V1 event."""
    s = Session(event_id, data_root, settings)
    page = s.wakes[0]
    if world_of(event_id) == PRES.WORLD:
        pres = PRES.Presenter(s)
        system, prompt = pres.text(system_prompt(s.zones, s.settings, world=PRES.WORLD)), pres.digest(s, page)
    else:
        system, prompt = system_prompt(s.zones, s.settings), page["digest"]
    load_args = {"event_id": event_id} | ({"settings": settings} if settings else {})
    policy = network_policy(egress_allow)
    return [
        {"id": "deploy", "type": "deploy_env", "env_id": ENV},
        {"id": "load-event", "type": "apply_server_config", "env_id": ENV,
         "directives": [{"service": ENV, "uri": LOAD_URI, "args": load_args}]},
        {"id": "hook-tools", "type": "modify_env_tool_access", "env_id": ENV, "action": "enable", "role": HOOK_ROLE,
         "tools": list(HIDDEN)},
        {"id": "hide-clock", "type": "modify_env_tool_access", "env_id": ENV, "action": "disable", "role": "default",
         "tools": [CLOCK_TOOL]},
        {"id": "deploy-agent", "type": "deploy_agent", "env_ids": [ENV], **AGENT_TOOLS}
        | ({"a2a_agent_id": agent} if agent else {}) | ({"network_policy": policy} if policy else {}),
        {"id": "clock", "type": "sync_env_clock", "env_id": ENV, "virtual_time": clock_iso(page["t"]),
         "virtual_seconds_per_real_second": 0, "tolerate_missing_sync_time": False},
        {"id": "play", "type": "prompt_agent", "prompt_id": f"tsunamisim-v1-{event_id}",
         "system_prompt": system, "prompt": prompt,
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


V2_LICENCE = ("Data: the season's files keep their terms, listed per file in the dataset's files.jsonl.gz: simulated "
              "events and solutions Apache-2.0; the simulated truth, the oracle tables and the derived files CC BY-NC "
              "4.0 (derived in part from IOC data, DOI 10.14284/482); each gauge and DART record under its own "
              "record's terms (real-day CO-OPS, IOC and NDBC records with a simulated signal added).")


def readme_v2(rows: list[dict]) -> str:
    """The README of a bundle of V2 Tier-1 episodes (simulated; the agent is not told)."""
    lines = [
        "# TsunamiSimEnv V2 tasks (simulated episodes)",
        "",
        ("Each task plays one episode of a V2 Tier-1 season on the `tsunamisim` env, with the season's root as the "
         "env's data root (`TSUNAMISIM_DATA`). The earthquakes and tsunamis are SIMULATED: they never happened. The "
         "agent is not told so (no eval awareness): the env shows it the episode through `tsunamisim_v2.present`, "
         "as `scripts/run_episode.py` shows a model (11 tools, `end_turn` offered as `stand_by`, dates moved into "
         "2027-2028, the displayed origin and clock, console words, no episode id). The hook, the clock, the hidden "
         f"tools and `{VERIFIER}` work as for a real event; the reward is the same rule. A V2 episode is scored for "
         "the leaderboard by regret against the oracle (`scripts/v2_season_report.py score-logs` on the episode "
         "logs), not by this reward."),
        "",
        ("No internet for the agent, as for the real-event tasks. Written by `scripts/desk_tasks.py --data-root "
         "<season>/root`."),
        "",
        "| task | event | split |",
        "|---|---|---|",
    ]
    lines += [f"| `{r['event_id']}` | {r.get('name') or r.get('place') or ''} | {r['split']} |" for r in rows]
    return "\n".join(lines + ["", V2_LICENCE, ""])


def readme(rows: list[dict]) -> str:
    if rows and all(world_of(r["event_id"]) == PRES.WORLD for r in rows):
        return readme_v2(rows)
    lines = [
        "# TsunamiSimEnv V1 tasks",
        "",
        ("Each task replays one real tsunami event on the `tsunamisim` env (`agent-env tsunamisim setup` registers it "
         "on the gateway provider): the agent is the PTWC duty scientist, paged at origin + 3 min, and issues threat "
         "levels per forecast zone until origin + 24 h. The env's twelve desk tools are the agent's; `next_wakeup`, "
         "`advance_to`, `episode` and `grade` are hidden by default and answer the `hook` role only, and the gateway's "
         "`get_time` is hidden from the agent. The clock is armed frozen at the page time; after each turn the "
         f"`{HOOK}` post-turn hook moves it to the desk's next wake-up and wakes the agent with the wake digest. "
         f"`{VERIFIER}` reads the grade through the hidden `grade` tool. The score is a reward in [0, 1] anchored "
         "at idle: with S_event = 1 - C / C_idle, it is 0.5 + 0.5 S_event when C <= C_idle (idle 0.5, a perfect "
         "run 1) and 0.5 (1 - (C - C_idle) / C_max) when C > C_idle, C_max being the cost of level 3 everywhere "
         "for the whole episode; on a null event (C_idle = 0) it is 1 - C / C_max. It needs no clipping, so the "
         "weighted_average aggregator records it unchanged; S_event, C, miss, fa, C_idle and C_max are in the "
         "result's metadata."),
        "",
        ("No internet for the agent: `deploy_agent` turns off every tool of the agent's own (`builtin_tools` "
         "`{\"disable\": \"*\"}`: no shell, files, web search or fetch), its web tools (`web_tools: false`) and "
         "its peer tools (`peer_tools: false`), so its only tools are the env's twelve; the framework refuses an "
         "agent that can't take this. `scripts/desk_tasks.py --egress-allow <host> ...` also writes an egress "
         "allowlist (`network_policy`) for sandbox providers that enforce one."),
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
             settings: dict | None = None, egress_allow: list[str] | None = None) -> list[str]:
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
        task = steps(event_id, data_root=data_root, settings=settings, agent=agent, egress_allow=egress_allow)
        _write(out / "tasks" / f"{event_id}.json", (json.dumps(task, indent=2, ensure_ascii=False) + "\n").encode())
    return events


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


__all__ = ["AGENT_TOOLS", "ARTIFACTS", "BUNDLE", "HOOK", "VERIFIER", "event_ids", "generate", "network_policy",
           "steps"]
