"""Play one TsunamiSimEnv episode end to end on AgentEnv: the event's task (agentenv_tsunamisim.desk_tasks) deploys the
tsunamisim env on the gateway (local Docker), loads the event, arms the clock frozen at the page time and prompts the
agent with the page digest; the tsunamisim-hook post-turn hook wakes it between turns; tsunamisim-verifier grades it
through the hidden grade tool. The agent is played through the framework's Episode API (an in-process proxy agent), so
its tool calls reach the env through the gateway as an agent's do. It is a scripted tsunamisim_core reference policy
(R0 idle, R1 always-max, R2 magnitude rule, R3 forecast rule; no model, $0), each of its calls sent through the turn's
tools, and each turn closed with end_turn.

A shadow Session plays the same calls in process in lockstep. It fails unless every tool output matches the shadow's
byte for byte, every prompt is the shadow's wake digest (the first the page digest, with core's system prompt), the
agent is offered exactly the twelve desk tools (no hidden tool, no get_time), the hook woke the agent at each of the
shadow's wake-ups with its reasons and ended the conversation with episode_over once, the verifier's grade equals the
shadow's (tsunamisim_core scoring) and the env's episode log equals the shadow's.

Run it from the checkout after `agent-env tsunamisim setup` (Docker; local stores, no hub). The image carries the data
it was built with: rebuild after data/v1 changes, or the shadow (which reads data/v1) and the env disagree.

    .venv/bin/python scripts/desk_e2e.py --event 2021-03-04-kermadec [--policy R3] [--out report.json]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from agent_env.bundle.run import prepare_bundle
from agent_env.store.routing import namespace_routing
from agent_env.task import EpisodeSpec
from agent_env.task.store import get_task_instance_store

from agentenv_tsunamisim import desk_tasks
from agentenv_tsunamisim.grading import grade
from agentenv_tsunamisim.server import LOG_POLICY, LOG_TAG, TOOL_ORDER, clock_iso, dumps
from agentenv_tsunamisim.shadow import PLAYABLE, Shadow, make_policy
from tsunamisim_core.logs import episode_log
from tsunamisim_core.prompt import system_prompt
from tsunamisim_core.session import Session
from tsunamisim_core.tools import call_tool

TURN_SECONDS = 1800
VERIFIER_ID = "tsunamisim"


def _text(result) -> str:
    return "".join(c["text"] if isinstance(c, dict) else c.text for c in result.content)


async def run(bundle: Path, event_id: str, policy_name: str) -> dict:
    report: dict = {"event_id": event_id, "policy": policy_name, "problems": [], "wakes": []}
    shadow_session = Session(event_id)
    loop = asyncio.get_running_loop()
    tools_now: dict = {}

    async def send_async(name: str, args: dict) -> str:
        return _text(await tools_now["tools"].call(name, args))

    def send(name: str, args: dict) -> str:
        return asyncio.run_coroutine_threadsafe(send_async(name, args), loop).result()

    shadow = Shadow(shadow_session, send)
    policy = make_policy(policy_name)
    replies: dict[int, str] = {}
    started = time.monotonic()
    with namespace_routing():
        [(_, task)] = prepare_bundle(bundle, tasks=[event_id], played=True).tasks
        episode = await EpisodeSpec.from_task(task, turn_timeout=TURN_SECONDS).start()
        try:
            wake = shadow_session.wakes[-1]
            while True:
                turn = await episode.next_turn()
                if wake is None:
                    if turn is not None:
                        report["problems"].append(f"a turn after the episode ended: {turn.prompt[:200]!r}")
                        await turn.end("the episode is over")
                    break
                if turn is None:
                    report["problems"].append(f"the conversation ended before the wake at {wake['t_utc']}")
                    break
                k = shadow_session.turn
                report["wakes"].append({"turn": k, "t_utc": wake["t_utc"], "reasons": wake["reasons"]})
                if turn.prompt != wake["digest"]:
                    report["problems"].append(f"turn {k}: the prompt {turn.prompt[:300]!r} is not the shadow's wake "
                                              f"digest {wake['digest'][:300]!r}")
                if k == 1 and turn.system_prompt != system_prompt(shadow_session.zones, shadow_session.settings):
                    report["problems"].append("the system prompt is not tsunamisim_core's")
                async with turn.tools() as tools:
                    tools_now["tools"] = tools
                    offered = [t.name for t in tools.list()]
                    if offered != TOOL_ORDER:
                        report["problems"].append(f"turn {k}: offered {offered}, not {TOOL_ORDER}")
                    await asyncio.to_thread(shadow.act, policy, wake)
                    if not shadow_session.done:
                        ended = await send_async("end_turn", {})
                        if ended != dumps({"ended_turn": True}):
                            report["problems"].append(f"turn {k}: end_turn answered {ended[:200]!r}")
                replies[k] = f"turn {k}: {policy_name} acted at {wake['t_utc']}"
                await turn.end(replies[k])
                if not shadow_session.done:
                    call_tool(shadow_session, "end_turn", {})
                wake = None if shadow_session.done else shadow_session.wakes[-1]
            scores = await episode.result()
        except BaseException:
            await episode.abandon("desk_e2e failed")
            raise
        ctx = get_task_instance_store().get(episode.id).context or {}
    report["problems"] += shadow.problems
    m = ctx.get("metadata") or {} if isinstance(ctx, dict) else getattr(ctx, "metadata", {}) or {}
    hooks = [e for entries in (m.get("post_turn_hooks") or {}).values() for e in entries]
    woke = [(e["session_turn"], e["at"], e["reasons"]) for e in hooks if "reasons" in e]
    want = [(w["turn"], clock_iso(w["t"]), w["reasons"]) for w in shadow_session.wakes[1:]]
    if woke != want:
        report["problems"].append(f"the hook woke {woke}, the shadow {want}")
    ends = [e for e in hooks if "end" in e]
    if len(ends) != 1 or ends[0]["end"] != "episode_over" or ends[0].get("end_reason") != shadow_session.end_reason:
        report["problems"].append(f"the hook's ends: {ends} (the shadow ended by {shadow_session.end_reason})")
    g = grade(shadow_session)
    v = (m.get("verifications") or {}).get(VERIFIER_ID)
    if not v:
        report["problems"].append(f"no {VERIFIER_ID} verification in the run's context: {sorted(m)}")
    else:
        row = v["results"][0]
        if row["metadata"]["grade"] != json.loads(dumps(g)) or row["score"] != g["reward"]:
            report["problems"].append(f"the verifier's grade {row['metadata']['grade']} != the shadow's {g}")
        notes = {turn: {"text": [text]} for turn, text in replies.items()}
        want_log = json.loads(dumps(episode_log(shadow_session, LOG_POLICY, LOG_TAG, score=True, turn_notes=notes)))
        if row.get("episode") != want_log:
            report["problems"].append("the env's episode log differs from the shadow's")
    report.update({"instance": episode.id, "scores": scores, "reward": g["reward"], "reward_basis": g["reward_basis"],
                   "S_event": g["S_event"], "C": g["C"], "miss": g["miss"], "fa": g["fa"],
                   "end_reason": shadow_session.end_reason, "turns": shadow_session.turn, "calls": shadow.calls,
                   "hook": hooks, "seconds": round(time.monotonic() - started, 1)})
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.partition("\n\n")[0])
    parser.add_argument("--event", default="2021-03-04-kermadec", help="the event id")
    parser.add_argument("--policy", choices=PLAYABLE, default="R3", help="the scripted reference policy")
    parser.add_argument("--out", type=Path, help="write the report here")
    args = parser.parse_args()
    if args.event.startswith("v2-"):
        sys.exit("desk_e2e plays the real-event track against core's outputs; a V2 episode's outputs go through the "
                 "presentation layer (parity with run_episode: tests/test_agentenv_v2.py)")
    with tempfile.TemporaryDirectory() as tmp:
        desk_tasks.generate(Path(tmp), events=[args.event])
        report = asyncio.run(run(Path(tmp), args.event, args.policy))
    if args.out:
        args.out.write_text(json.dumps(report, indent=1, default=str) + "\n")
    print(json.dumps({k: report[k] for k in ("instance", "event_id", "policy", "reward", "reward_basis", "S_event", "C",
                                             "miss", "fa", "end_reason", "turns", "calls", "scores", "seconds",
                                             "problems")}, indent=1, default=str))
    for w in report["wakes"]:
        print(f"  turn {w['turn']:>2}  {w['t_utc']}  {','.join(w['reasons'])}")
    if report["problems"]:
        sys.exit(f"{len(report['problems'])} problems")


if __name__ == "__main__":
    main()
