"""The TsunamiSimEnv post-turn hook: after each agent turn, move the PTWC desk to its next wake-up on the env's frozen
clock and wake the agent with the wake digest, the message tsunamisim_core's runner gives a model at that wake-up.

It reads the desk's next step through the hidden next_wakeup tool (as the hook role), advances the gateway clock to
it, and has the desk end the turn there through the hidden advance_to tool, which returns the digest. When the desk
has nothing left (the horizon, the turn cap or the tool-call cap) the conversation ends with episode_over; an episode
that ended inside the turn still gets the agent's reply as the turn's note (advance_to at the desk's own time). After
the conversation's last turn it still runs the desk to its end without waking anyone, so the episode is graded whole.
Based on the GridSim desk hook and the framework's next-env-event example.

Params, all optional: env_id (the desk env, when the task deploys more than one) and role (the role its hidden tools
are shown to, "hook" by default)."""

import json
from datetime import UTC, datetime

CLOCK = "urn:agentenv:clock/v1"
PARAMS = ("env_id", "role")


def check_params(params):
    _params(params)


async def post_turn(turn, params):
    env_id, role = _params(params)
    env = _desk(turn, env_id)
    reply, passed = turn.agent_reply, []
    while True:
        nxt = await _tool(env, "next_wakeup", role)
        if nxt["done"]:
            if reply:   # the episode ended inside the turn: nothing moves, the reply is still the turn's note
                await _tool(env, "advance_to", role, {"virtual_time": nxt["now_utc"], "reply": reply})
            turn.record({"end": "episode_over", "end_reason": nxt["end_reason"], "passed": passed})
            return None if turn.last else {"end": "episode_over"}
        target = nxt["advance_utc"]
        await _advance(env, target)
        out = await _tool(env, "advance_to", role, {"virtual_time": target, **({"reply": reply} if reply else {})})
        reply = None
        if out["done"]:
            turn.record({"end": "episode_over", "at": target, "end_reason": out["end_reason"], "passed": passed})
            return None if turn.last else {"end": "episode_over"}
        entry = {"at": target, "session_turn": out["wake"]["turn"], "reasons": out["wake"]["reasons"]}
        if turn.last:
            passed.append(entry)
            continue
        turn.record(entry | {"passed": passed})
        return {"message": out["message"]}


def _params(params):
    unknown = sorted(set(params) - set(PARAMS))
    if unknown:
        raise ValueError(f"tsunamisim-hook takes {list(PARAMS)}, not {unknown}")
    role = params.get("role", "hook")
    if not isinstance(role, str) or not role:
        raise ValueError(f"role must be a non-empty string, got {role!r}")
    env_id = params.get("env_id")
    if env_id is not None and (not isinstance(env_id, str) or not env_id):
        raise ValueError(f"env_id must be a non-empty string, got {env_id!r}")
    return env_id, role


def _desk(turn, env_id):
    envs = [env for env in turn.envs if env_id in (None, env.env_id)]
    if len(envs) != 1:
        raise RuntimeError(f"tsunamisim-hook needs one desk env; found {[e.env_id for e in turn.envs]} (set env_id)")
    return envs[0]


async def _advance(env, target):
    """Move the gateway's frozen clock forward to ``target``; an env without the clock is left alone (the desk then has
    no clock to check against)."""
    if not env.supports(CLOCK, "advance"):
        return
    clock = await env.invoke(CLOCK, "state")
    if clock.get("armed") and _utc(clock["virtual_time"]) < _utc(target):
        await env.invoke(CLOCK, "advance", {"virtual_time": target})


async def _tool(env, name, role, args=None):
    """A hidden desk tool's JSON output, called as ``role`` through the gateway's /step."""
    result = await env.call_tool(name, args or {}, role)
    content = result.get("content") or []
    body = "".join(c.get("text", "") for c in content if c.get("type") == "text")
    if result.get("isError") or result.get("error"):
        raise RuntimeError(f"{env.env_id}: {name} failed: {result.get('error') or body}")
    return json.loads(body)


def _utc(text):
    return datetime.fromisoformat(text).astimezone(UTC)
