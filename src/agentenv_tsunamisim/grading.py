"""The grade of a finished episode: tsunamisim_core's score (contract section 7) and the reward the verifier reports.

The reward is the event's skill S_event = 1 - C / C_idle whenever doing nothing costs something (C_idle > 0: an event
with a threat or an advisory somewhere). On a null event (C_idle = 0: no observed zone reached 0.3 m) S_event is
undefined, so the reward is 1 - C / C_max instead, where C_max is the cost of level 3 in every zone for the whole
episode, the largest false-alarm cost the event allows: 1 for staying silent, 0 for always-max. Both are computed by
tsunamisim_core.scoring on the episode's own minute grid; nothing here re-implements the scorer."""

from __future__ import annotations

import numpy as np

from tsunamisim_core import data as D
from tsunamisim_core.logs import score_session
from tsunamisim_core.scoring import minute_grid, score_levels
from tsunamisim_core.session import Session

REWARD_BASIS = {"S_event": "S_event = 1 - C / C_idle",
                "null": "null event (C_idle = 0): 1 - C / C_max, C_max = level 3 in every zone for the whole episode"}


def always_max_cost(s: Session) -> float:
    """C of level 3 in every zone at every scored minute of the episode."""
    truth = D.load_truth(s.root, s.event_id)
    grid = minute_grid(s.t_start, s.horizon)
    pops = {z["zone_id"]: float(z.get("population", 1.0)) for z in s.zones}
    levels = np.full((len(s.zone_ids), grid.size), 3, dtype=np.int8)
    return float(score_levels(s.zone_ids, truth, grid, levels, pops, s.horizon)["C"])


def grade(s: Session) -> dict:
    """The score of the session's products against truth, and the reward. Raises ValueError for an event without
    truth.json (nothing to grade against)."""
    score = score_session(s)
    if not score.get("has_truth"):
        raise ValueError(f"event {s.event_id!r} has no truth.json: it cannot be graded")
    out = {"event_id": s.event_id, "split": s.event.get("split"), "end_reason": s.end_reason, "n_turns": s.turn,
           "n_tool_calls": len(s.calls), "n_products": len(s.products), "stratum": score["stratum"],
           "S_event": score["S_event"], "C": score["C"], "miss": score["miss"], "fa": score["fa"],
           "fa_zone_hours": score["fa_zone_hours"], "C_idle": score["C_idle"],
           "n_scored_zones": score["n_scored_zones"]}
    if score["C_idle"] > 0:
        out.update(reward=score["S_event"], reward_basis="S_event", C_max=None)
    else:
        c_max = always_max_cost(s)
        reward = 1.0 if c_max <= 0 else round(1.0 - score["C"] / c_max, 6)
        out.update(reward=reward, reward_basis="null", C_max=round(c_max, 6))
    out["score"] = score
    return out
