"""Score a TsunamiSimEnv episode, read through the env's hidden grade and episode tools as the hook role.

The score is the reward, anchored at idle. On an event where idling costs something (C_idle > 0), with
S_event = 1 - C / C_idle: 0.5 + 0.5 * S_event when C <= C_idle (idle 0.5, a perfect run 1), and
0.5 * (1 - (C - C_idle) / C_max) when C > C_idle; on a null event (C_idle = 0, where S_event is undefined)
1 - C / C_max. C_max is the cost of level 3 in every zone for the whole episode. The reward lies in [0, 1] by
construction, so the framework's weighted_average records it unchanged; S_event, C, miss, fa, C_idle and C_max ride
along in the metadata and as weight-0 rows. An episode that is not over raises, so the run is not scored.

A simulated season's episode (reward_basis "main_score") is scored by V3's main score instead: clip(1 - R / max(R_idle,
1), 0, 1), R and R_idle the expected-cost regrets of the agent's levels and of idle against the episode's label (1 is
the oracle). Its result is true when the agent's regret is below idle's; R, R_idle and the score before the clip are
weight-0 rows."""

import json

import httpx

ROLE = "hook"


async def verify(mcp_url: str) -> list[dict]:
    grade = await _hidden(mcp_url, "grade")
    episode = await _hidden(mcp_url, "episode")
    reward, s_event, basis = grade["reward"], grade["S_event"], grade["reward_basis"]
    ms = grade.get("main_score") if basis == "main_score" else None
    if ms is not None:
        passed = ms["R"] < ms["R_idle"]
        what = ("V3's main score: clip(1 - R / max(R_idle, 1), 0, 1), R and R_idle the expected-cost regrets of the "
                "agent's levels and of idle against the episode's label (1 = the oracle)")
    else:
        passed = (s_event is not None and s_event > 0) if basis == "anchored_idle" else grade["C"] == 0
        what = ("reward anchored at idle: 0.5 + 0.5 S_event if C <= C_idle, 0.5 (1 - (C - C_idle) / C_max) if "
                "C > C_idle; on a null event (C_idle = 0) 1 - C / C_max (C_max: level 3 everywhere, all episode)")
    details = {k: grade.get(k) for k in ("S_event", "C", "miss", "fa", "C_idle", "C_max", "fa_zone_hours", "stratum",
                                        "reward", "reward_basis")}
    extra = [] if ms is None else [
        {"criterion": "R", "description": "expected-cost regret against the label (deaths-equivalent)",
         "result": ms["R"] == 0, "score": ms["R"], "weight": 0.0},
        {"criterion": "R_idle", "description": "idle's regret over the same minutes", "result": True,
         "score": ms["R_idle"], "weight": 0.0},
        {"criterion": "score_raw", "description": "1 - R / max(R_idle, 1), before the clip", "result": passed,
         "score": ms["score_raw"], "weight": 0.0}]
    return [{"criterion": "tsunamisim", "description": what,
             "result": passed, "score": reward, "weight": 1.0, "metadata": {"grade": grade, **details},
             "episode": episode},
            *extra,
            {"criterion": "S_event", "description": "1 - C / C_idle (null when C_idle = 0)",
             "result": s_event is not None and s_event > 0, "score": s_event if s_event is not None else 0.0,
             "weight": 0.0},
            {"criterion": "C", "description": "total cost: miss + false alarm", "result": grade["C"] == 0,
             "score": grade["C"], "weight": 0.0},
            {"criterion": "miss", "description": "miss cost", "result": grade["miss"] == 0, "score": grade["miss"],
             "weight": 0.0},
            {"criterion": "fa", "description": "false-alarm cost", "result": grade["fa"] == 0, "score": grade["fa"],
             "weight": 0.0}]


async def _hidden(mcp_url: str, tool: str) -> dict:
    async with httpx.AsyncClient() as http:
        r = await http.post(f"{mcp_url.removesuffix('/mcp')}/step", headers={"AgentEnv-Role": ROLE}, timeout=300,
                            json={"action": "call_tool", "tool_name": tool, "arguments": {}})
    if r.status_code >= 400:
        raise RuntimeError(f"the desk's {tool} failed (HTTP {r.status_code}): {r.text[:500]}")
    body = r.json()
    out = "".join(c.get("text", "") for c in body.get("content") or [] if c.get("type") == "text")
    if body.get("isError"):
        raise RuntimeError(f"the desk's {tool} failed: {out[:500]}")
    return json.loads(out)
