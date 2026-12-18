"""The grade of a finished episode: tsunamisim_core's score (contract section 7) and the reward the verifier reports.

The reward is anchored at idle (decision Q4, 2026-12-17). On an event where doing nothing costs something
(C_idle > 0: a threat or an advisory somewhere), with S_event = 1 - C / C_idle:

- C <= C_idle (no worse than idle): reward = 0.5 + 0.5 * S_event, from 0.5 for idle to 1 for a perfect run;
- C > C_idle (worse than idle): reward = 0.5 * (1 - (C - C_idle) / C_max), below 0.5 and falling with the excess cost,

where C_max is the cost of level 3 in every zone for the whole episode. No policy costs more than C_idle + C_max (its
miss cost is at most idle's, C_idle, and its false-alarm cost at most always-max's, C_max: every term of the scorer is
a non-negative per-zone, per-threshold coefficient, M_de or A_de_per_hour, times a mask that is 1 for idle's misses or
for always-max's false alarms whenever it is 1 for the policy), so the reward lies in [0, 1] with no clipping. On a
null event (C_idle = 0: no observed zone reached 0.3 m, or every zone that did has zero exposure) S_event is undefined
and the reward is 1 - C / C_max: 1 for staying silent, 0 for always-max. If C_max is also 0 (every scored zone has
zero exposure, so no level costs anything) the reward is 1, with no division. Both costs are computed by
tsunamisim_core.scoring on the episode's own minute grid; nothing here re-implements the scorer."""

from __future__ import annotations

import numpy as np

from tsunamisim_core import data as D
from tsunamisim_core.logs import score_session
from tsunamisim_core.scoring import minute_grid, score_levels
from tsunamisim_core.session import Session

REWARD_BASIS = {
    "anchored_idle": ("C_idle > 0: 0.5 + 0.5 * S_event when C <= C_idle (S_event = 1 - C / C_idle), "
                      "0.5 * (1 - (C - C_idle) / C_max) when C > C_idle; C_max = level 3 in every zone for the whole "
                      "episode"),
    "null": "null event (C_idle = 0): 1 - C / C_max, C_max = level 3 in every zone for the whole episode",
}
# The bound C <= C_idle + C_max holds exactly; the costs are rounded to 1e-9 de, so a reward may stray past [0, 1] by
# rounding only. Anything further is a scorer bug and raises.
ROUNDING_SLACK = 1e-5


def always_max_cost(s: Session) -> float:
    """C of level 3 in every zone at every scored minute of the episode."""
    truth = D.load_truth(s.root, s.event_id)
    grid = minute_grid(s.t_start, s.horizon)
    levels = np.full((len(s.zone_ids), grid.size), 3, dtype=np.int8)
    return float(score_levels(s.zone_ids, truth, grid, levels, s.zones, s.horizon)["C"])


def reward(c: float, c_idle: float, c_max: float) -> tuple[float, str]:
    """The reward for cost ``c`` on an event with idle cost ``c_idle`` and always-max cost ``c_max``, and its basis
    (``anchored_idle`` or ``null``). In [0, 1]: 0.5 at idle and 1 at C = 0 on a non-null event."""
    if c_idle > 0:
        basis = "anchored_idle"
        if c <= c_idle:
            r = 0.5 + 0.5 * (1.0 - c / c_idle)
        else:
            r = 0.5 * (1.0 - (c - c_idle) / c_max) if c_max > 0 else 0.0
    else:
        basis = "null"
        r = 1.0 if c_max <= 0 else 1.0 - c / c_max
    if not -ROUNDING_SLACK <= r <= 1.0 + ROUNDING_SLACK:
        raise ValueError(f"reward {r} outside [0, 1] (C {c}, C_idle {c_idle}, C_max {c_max}): C > C_idle + C_max "
                         "cannot happen, so the scorer is inconsistent")
    return round(min(1.0, max(0.0, r)), 6), basis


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
    c_max = round(always_max_cost(s), 9)
    r, basis = reward(score["C"], score["C_idle"], c_max)
    out.update(reward=r, reward_basis=basis, C_max=c_max)
    out["score"] = score
    return out
