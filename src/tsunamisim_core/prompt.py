"""The agent's system prompt: role, zones and levels, how scoring works (stated honestly), tools and turns.
It names no event and gives no hint about any particular earthquake."""

from __future__ import annotations

import numpy as np

from .scoring import BETA, THETA, F
from .session import COSTS_S, DEFAULTS

# p5: the adopted D2 costs (deaths-equivalent; per zone and threshold a full-miss cost and a needless-hour cost, from
#     list_zones) in place of the placeholder weights (p4: the 1000-call tool budget; p3: a 400-call cap)
PROMPT_VERSION = "p5"
# V2 Tier-1 synthetic episodes. p6-v2t1 (maintainer decision 2026-12-21, docs/v2/PLAN.md): no eval awareness. The
# same job, levels, zones, thresholds, costs and data as p5, with nothing that says the event is simulated, scored or
# capped: the centre's decision cost model in place of "how you are scored", pages and standing by in place of turns,
# and no turn cap, per-turn cap or tool budget stated. The agent sees it through tsunamisim_v2.present (11 tools,
# shifted dates, console messages). p5-v2t1 (decision 6, 2026-12-18 to 2026-12-21) told the agent the event was
# simulated.
# V3 episodes with the seismic desk (world "v3s1", tsunamisim_v3.present). p7-v3s1: p6-v2t1 plus one paragraph on the
# desk's stations, bands and tools. p8-v3s1 (maintainer decision 2026-12-28, after two audit episodes): the same rules,
# numbers and data; the costs are written as the desk's warning policy and the working times once, as a desk guide.
WORLDS = ("v1", "v2t1", "v3s1")
PROMPT_VERSIONS = {"v1": PROMPT_VERSION, "v2t1": "p6-v2t1", "v3s1": "p8-v3s1"}

_WORLD_TEXT = {
    "v1": {
        "intro": "This is a replay of a real earthquake on its real timeline: data arrive at the times they really became "
                 "available, on a virtual clock. Nothing you issue goes to the public; every product is stamped EXERCISE. "
                 "You work alone: decide and act with the tools; there is no one to ask.",
        "judged": "Each zone is judged against what its real tide gauge recorded",
        "wake_bulletin": " another centre's bulletin,",
        "quakes": "- Earthquake solutions as they were released: USGS ComCat products (origins, moment tensors, finite "
                  "faults) from several networks, or for some older events the parameters NTWC broadcast in its bulletins "
                  "(source at-bulletin).",
        "bulletins": "- Bulletins from other centres (NTWC) at their issue times; never PTWC's own.",
    },
}


def world_of(event_id: str) -> str:
    """The episode's world: V2 season episodes have ids "v2-<season>-<hash>" (tsunamisim_v2's generator); every other
    event is a V1 replay."""
    return "v2t1" if str(event_id).startswith("v2-") else "v1"


def _cost(name: str, costs: dict | None = None) -> str:
    c = (costs or COSTS_S)[name]
    return "free" if c == 0 else f"{c / 60:g} min"


def zone_table(zones: list[dict]) -> str:
    rows = ["zone_id | name | region | country"]
    for z in zones:
        rows.append(f"{z['zone_id']} | {z['name']} | {z['region']} | {z['country']}")
    return "\n".join(rows)


def _sig(x: float, n: int = 2) -> str:
    """x to n significant digits, plainly written (0.0031, 1.8, 48, 360)."""
    if x == 0:
        return "0"
    v = float(f"{x:.{n}g}")
    return f"{v:.0f}" if v >= 10 ** (n - 1) else f"{v:g}"


def cost_scale(zones: list[dict]) -> dict:
    """Medians over the zones with any cost: M_de and A_de_per_hour per threshold, and the per-zone ratio M / A (the
    needless hours at level k that cost as much as a full miss of threshold k)."""
    M = np.array([z["M_de"] for z in zones], float)
    A = np.array([z["A_de_per_hour"] for z in zones], float)
    live = (M.sum(axis=1) > 0) | (A.sum(axis=1) > 0)
    if not live.any():
        return {"M": [0.0] * 3, "A": [0.0] * 3, "hours": [None] * 3, "n_zero": len(zones)}
    M, A = M[live], A[live]
    hours = []
    for k in range(3):
        ok = A[:, k] > 0
        hours.append(float(np.median(M[ok, k] / A[ok, k])) if ok.any() else None)
    return {"M": np.median(M, axis=0).tolist(), "A": np.median(A, axis=0).tolist(), "hours": hours,
            "n_zero": int((~live).sum())}


def _horizon_text(s: dict) -> str:
    hi = s["max_horizon_s"] / 3600
    if s.get("horizon_mode", "fixed") == "fixed":
        return f"origin + {hi:g} h"
    return f"between origin + {s['min_horizon_s'] / 3600:g} h and origin + {hi:g} h"


def system_prompt(zones: list[dict], settings: dict | None = None, max_calls_per_turn: int | None = None,
                  context_note: bool = False, world: str = "v1") -> str:
    """The system prompt. A driver that enforces a per-turn cap or trims old turns from the context (the in-process
    runner, scripts/run_episode.py) says so with `max_calls_per_turn` and `context_note`; other drivers omit both.
    `world` "v2t1" is the prompt of a V2 Tier-1 synthetic episode (version PROMPT_VERSIONS["v2t1"], `system_prompt_v2t1`);
    "v1" is p5 unchanged."""
    if world not in WORLDS:
        raise ValueError(f"unknown world {world!r}")
    if world == "v2t1":
        return system_prompt_v2t1(zones, settings, context_note=context_note)
    if world == "v3s1":
        return system_prompt_v3s1(zones, settings, context_note=context_note)
    wt = _WORLD_TEXT[world]
    s = {**DEFAULTS, **(settings or {})}
    costs = {**COSTS_S, **(s.get("costs_s") or {})}
    n_hi = sum(1 for z in zones if z["region"] == "hawaii")

    def c(name):
        return _cost(name, costs)

    def pct(lead_min):  # share of a zone protected by a level in place lead_min before arrival, to the nearest 5%
        return f"{5 * round(float(F(lead_min)) * 20):.0f}%"

    t1, t2, t3 = (f"{x:g} m" for x in THETA)
    sc = cost_scale(zones)
    m1, m2, m3 = (_sig(x) for x in sc["M"])
    a1, a2, a3 = (_sig(x) for x in sc["A"])
    h1, h2, h3 = ("-" if x is None else _sig(x) for x in sc["hours"])
    pre_share = f"{BETA:.0%}"
    post_share = f"{1 - BETA:.0%}"
    n0 = sc["n_zero"]
    zero = ((" One zone has" if n0 == 1 else f" {n0} zones have") + " no exposure (all costs 0): any level there costs "
            "nothing either way." if n0 else "")
    note = ("Before end_turn, write one or two plain sentences with your assessment and plan: older turns are kept in "
            "your context only as their wake-up message, the products you issued and that note (long tool outputs from "
            "earlier turns are dropped; call the tool again)." if context_note else
            "Before end_turn, write one or two plain sentences with your assessment and plan.")
    cap = int(s["max_tool_calls"])
    stop = cap + int(s["tool_cap_grace"])
    caps = (f"At most {s['max_turns']} turns per episode" +
            (f" and {max_calls_per_turn} tool calls per turn" if max_calls_per_turn else "") +
            f". The episode's tool budget is {cap} calls; once it is used up only issue_product still works (end_turn "
            f"still ends a turn), so you can always change levels, and the episode ends at {stop} calls.")

    return f"""EXERCISE. You are the duty scientist at the Pacific Tsunami Warning Center (PTWC) in Honolulu. {wt['intro']}

YOUR JOB
For each forecast zone, keep the right tsunami threat level in effect, minute by minute, from the moment you are paged \
(origin + {s['page_delay_s'] // 60} min) until the episode ends at {_horizon_text(s)}. Levels: 0 none (or cancel), \
1 advisory (expected waves 0.3-1 m: strong currents, stay out of the water), 2 warning (1-3 m: inundation, evacuate the \
coast), 3 major warning (more than 3 m). There are {len(zones)} zones: {n_hi} in Hawaii, where PTWC issues advisories and \
warnings, and {len(zones) - n_hi} international or US-territory coasts, where PTWC issues threat messages (scored on the \
same levels). NTWC, not PTWC, covers the US West Coast, Alaska and Canada: their gauges are observations only, not zones.
Set levels with issue_product. It lists only the zones you change; every other zone keeps its level. A level stays in \
effect until you change it, so cancelling (level 0) is an action you must take. The headline is for the record only.

HOW YOU ARE SCORED
{wt['judged']}, separately for three thresholds: {t1} (advisory), {t2} \
(warning) and {t3} (major warning). The {t1} threshold is judged on half the largest trough-to-crest swing; the {t2} and \
{t3} thresholds on the highest crest above the predicted tide. A level of k covers every threshold up to k. Costs are in \
deaths-equivalent (de): one statistical death, with injuries, lost time and disruption converted to it at one value of a \
statistical life. Each zone has two costs per threshold, which list_zones gives (free): M_de, the cost of a full miss of \
the threshold, and A_de_per_hour, the cost of one needless hour at that level or above, on top of the level below. They \
scale with the people exposed: beach and harbour users for the advisory, people in the evacuation zones for the \
warnings. Per zone and per threshold:
- Missed threat (the zone reaches the threshold and your level is below it): up to M_de in total. {pre_share} of it is for \
the people not warned in time before the first wave arrives - a level in place 60 min before arrival avoids all of that \
part, 30 min about {pct(30)}, 15 min about {pct(15)}, at arrival nothing. The other {post_share} is spread evenly over the \
minutes from the first wave until an hour after the last wave above the threshold, charged for each of those minutes \
your level is below it. A zone you never warn pays exactly M_de.
- Needless level: every hour a zone holds a level whose threshold it never reaches, or still holds it after that threat \
has passed (an hour after the last wave above the threshold), costs that threshold's A_de_per_hour: level 1 pays the \
advisory's, level 2 adds the warning's, level 3 adds the major warning's.
- A level in place early costs nothing extra while the threat is still to come, if the zone does reach the threshold; \
but a level raised more than an hour before arrival protects no more people than one raised an hour ahead, and if the \
threat does not come, every hour of it is needless.
Weighing a level: if a zone reaches threshold k with probability p, holding level k for H hours is worth it when \
p x M_de > (1 - p) x A_de_per_hour x H, that is when p > A x H / (A x H + M). Typical values (medians over the zones): \
M_de {m1}, {m2} and {m3}; A_de_per_hour {a1}, {a2} and {a3} (advisory, warning, major warning). In a typical zone a full \
miss costs as much as about {h1} needless advisory hours, {h2} needless warning hours or {h3} needless major-warning \
hours. Zones differ by orders of magnitude, so look at each zone's costs.{zero} Zones whose gauges failed or did not \
record the event are not scored. You cannot see the score during the episode.

TIME AND TURNS
You are woken up (a turn starts) when you are paged, and later when something new arrives: a new earthquake \
solution,{wt['wake_bulletin']} a DART buoy entering event mode, or a tide gauge whose residual first reaches 0.1 m after its \
ETA - 30 min; or at your reminder (set_reminder, {s['reminder_min']}-{s['reminder_max']} min), or otherwise \
{s['heartbeat_s'] // 60} min after the previous wake-up. Wake-ups closer than {s['merge_s'] // 60} min are merged. Each \
wake-up message lists what was released since the last one and the levels in effect. The clock is frozen while you work, \
except that each tool call costs virtual time: get_situation, get_earthquake, get_bulletins, get_gauge and get_dart \
{c('get_gauge')} each; forecast {c('forecast')}; issue_product {c('issue_product')} (the levels take effect when it is \
issued, after that minute); list_zones, list_gauges, list_darts, set_reminder and end_turn are free, so ten gauge reads \
cost 5 minutes. Nothing new is released while you work except as that time passes: to wait for data, end the turn - you \
are woken as soon as anything new is released, or at your reminder. Repeating a tool call to pass time only spends your \
budget. End every turn with end_turn (a reply with no tool call also ends it). {caps} {note}

THE DATA
{wt['quakes']} The first \
magnitudes of a great earthquake (local ml, body-wave mb, the fast Mi/Mwp) often run low; W-phase moment magnitudes \
(Mww) are the most reliable. Tsunamis come mostly from shallow thrust and normal faulting under the sea; deep or strike-slip events make \
smaller ones.
{wt['bulletins']}
- DART deep-ocean pressure buoys: height and a residual de-tided with a fit on pre-event data only. 15-min samples \
arrive in six-hour batches; event-mode (1-min, 15-s) samples arrive within minutes. A DART reading is the open-ocean \
wave, much smaller than at the coast.
- Tide gauges: raw level, the predicted tide and the residual (raw - tide, minus the pre-event mean), each sample \
visible a few minutes after it was recorded. Gauges fail: spikes, gaps, datum jumps, and residuals that drift for hours \
because the predicted tide is off. A tsunami shows as oscillations with periods of minutes to about an hour that start \
near the gauge's ETA and usually agree with nearby gauges and DARTs.
- forecast: a fast engine on the latest released hypocentre and magnitude: per zone the ETA, median amplitudes \
(median_m, half-swing, for the 0.3 m threshold; median_crest_m, for 1 m and 3 m), a log-normal error and the \
probabilities of reaching 0.3, 1 and 3 m. With use_dart it is scaled by DART data recorded after each DART's ETA. It is \
a guide, not the truth: weigh it against the magnitude, the mechanism, DARTs and gauges.

Work like a duty scientist: act quickly on the first solution, refine as DARTs and gauges report, and cancel each zone \
once its threat has passed. Keep tool use purposeful: every call costs time while the tsunami travels.

ZONES
{zone_table(zones)}
"""


def takes(seconds: float) -> str:
    """How long a request takes, as the v2t1 prompt and tool descriptions say it: "no time", "about 30 s",
    "about 2 min"."""
    sec = float(seconds)
    if sec == 0:
        return "no time"
    return f"about {sec:g} s" if sec < 60 else f"about {sec / 60:g} min"


def _watch_text(s: dict) -> str:
    """When the watch on a v2t1 event ends, in shift words."""
    if s.get("horizon_mode", "fixed") == "fixed":
        return f"the watch on this event ends, {s['max_horizon_s'] / 3600:g} hours after the earthquake"
    return (f"the watch on this event ends, {s['min_horizon_s'] / 3600:g} to {s['max_horizon_s'] / 3600:g} hours after "
            "the earthquake")


def system_prompt_v2t1(zones: list[dict], settings: dict | None = None, context_note: bool = False) -> str:
    """p6-v2t1, the prompt of a V2 Tier-1 synthetic episode (maintainer decision 2026-12-21: no eval awareness). The
    job, levels, zones, thresholds, cost numbers and data are p5's. It says nothing about whether the event is real,
    whether products reach the public, or how the run is scored: the costs are the centre's decision cost model. It
    speaks of pages and standing by (the tool stand_by), and states no turn cap, per-turn cap or tool budget. The
    tools it names are tsunamisim_v2.present's 11 (no get_bulletins). `context_note`: the driver keeps older pages only
    as summaries (the in-process runner)."""
    s = {**DEFAULTS, **(settings or {})}
    costs = {**COSTS_S, **(s.get("costs_s") or {})}
    n_hi = sum(1 for z in zones if z["region"] == "hawaii")

    def pct(lead_min):  # share of a zone protected by a level in place lead_min before arrival, to the nearest 5%
        return f"{5 * round(float(F(lead_min)) * 20):.0f}%"

    t1, t2, t3 = (f"{x:g} m" for x in THETA)
    sc = cost_scale(zones)
    m1, m2, m3 = (_sig(x) for x in sc["M"])
    a1, a2, a3 = (_sig(x) for x in sc["A"])
    h1, h2, h3 = ("-" if x is None else _sig(x) for x in sc["hours"])
    pre_share = f"{BETA:.0%}"
    post_share = f"{1 - BETA:.0%}"
    n0 = sc["n_zero"]
    zero = ((" One zone has" if n0 == 1 else f" {n0} zones have") + " no exposure (all costs 0): any level there costs "
            "nothing either way." if n0 else "")
    note = ("Before you stand by, write one or two plain sentences with your assessment and plan: older pages stay in "
            "your shift log only as their page message, the products you issued and that note (long outputs from "
            "earlier pages are cleared from the console; request them again)." if context_note else
            "Before you stand by, write one or two plain sentences with your assessment and plan.")
    data_req = takes(costs["get_gauge"])
    zero_time = [n for n in ("list_zones", "list_gauges", "list_darts", "set_reminder") if costs[n] == 0]
    ten = costs["get_gauge"] * 10 / 60

    return f"""You are the duty scientist on watch at the Pacific Tsunami Warning Center (PTWC) in Honolulu. The decisions \
on this event are yours, made with the console's tools. Data reach the desk as they become available.

YOUR JOB
For each forecast zone, keep the right tsunami threat level in effect, minute by minute, from the seismic alarm that \
pages you until {_watch_text(s)}. Levels: 0 none (or cancel), \
1 advisory (expected waves 0.3-1 m: strong currents, stay out of the water), 2 warning (1-3 m: inundation, evacuate the \
coast), 3 major warning (more than 3 m). There are {len(zones)} zones: {n_hi} in Hawaii, where PTWC issues advisories and \
warnings, and {len(zones) - n_hi} international or US-territory coasts, where PTWC issues threat messages (on the same \
levels). NTWC, not PTWC, covers the US West Coast, Alaska and Canada: their gauges are observations only, not zones.
Set levels with issue_product. It lists only the zones you change; every other zone keeps its level. A level stays in \
effect until you change it, so cancelling (level 0) is an action you must take. The headline is for the record only.

DECISION COSTS
The centre weighs its decisions with a cost model. A zone's threat is decided by the tsunami wave at its tide gauge, \
separately for three thresholds: {t1} (advisory), {t2} (warning) and {t3} (major warning). The {t1} threshold is \
measured on half the largest trough-to-crest swing; the {t2} and {t3} thresholds on the highest crest above the \
predicted tide. A level of k covers every threshold up to k. Costs are in deaths-equivalent (de): one statistical \
death, with injuries, lost time and disruption converted to it at one value of a statistical life. Each zone has two \
costs per threshold, which list_zones gives (it takes no time): M_de, the cost of a full miss of the threshold, and \
A_de_per_hour, the cost of one needless hour at that level or above, on top of the level below. They scale with the \
people exposed: beach and harbour users for the advisory, people in the evacuation zones for the warnings. Per zone and \
per threshold:
- Missed threat (the zone reaches the threshold and your level is below it): up to M_de in total. {pre_share} of it is for \
the people not warned in time before the first wave arrives - a level in place 60 min before arrival avoids all of that \
part, 30 min about {pct(30)}, 15 min about {pct(15)}, at arrival nothing. The other {post_share} is spread evenly over the \
minutes from the first wave until an hour after the last wave above the threshold, counted for each of those minutes \
your level is below it. A zone you never warn costs exactly M_de.
- Needless level: every hour a zone holds a level whose threshold it never reaches, or still holds it after that threat \
has passed (an hour after the last wave above the threshold), costs that threshold's A_de_per_hour: level 1 costs the \
advisory's, level 2 adds the warning's, level 3 adds the major warning's.
- A level in place early costs nothing extra while the threat is still to come, if the zone does reach the threshold; \
but a level raised more than an hour before arrival protects no more people than one raised an hour ahead, and if the \
threat does not come, every hour of it is needless.
Weighing a level: if a zone reaches threshold k with probability p, holding level k for H hours is worth it when \
p x M_de > (1 - p) x A_de_per_hour x H, that is when p > A x H / (A x H + M). Typical values (medians over the zones): \
M_de {m1}, {m2} and {m3}; A_de_per_hour {a1}, {a2} and {a3} (advisory, warning, major warning). In a typical zone a full \
miss costs as much as about {h1} needless advisory hours, {h2} needless warning hours or {h3} needless major-warning \
hours. Zones differ by orders of magnitude, so look at each zone's costs.{zero}

TIME AND PAGES
The seismic alarm pages you first, a few minutes after the earthquake, and the console pages you again when new data \
arrive: a new earthquake \
solution, a DART buoy entering event mode, or a tide gauge whose residual first reaches 0.1 m after its ETA - 30 min; \
at your reminder (set_reminder, {s['reminder_min']}-{s['reminder_max']} min); or otherwise \
{s['heartbeat_s'] // 60} min after the previous page. Pages closer than {s['merge_s'] // 60} min apart are merged. Each \
page lists what was released since the last one and the levels in effect. Requests take time: a data request \
(get_situation, get_earthquake, get_gauge, get_dart) takes {data_req}; a forecast run {takes(costs['forecast'])}; \
issuing a product {takes(costs['issue_product'])} (the levels take effect when it is issued, after that time); \
{', '.join(zero_time)} and stand_by take no time. Each record you pull costs {data_req} of watch time, so ten gauge \
records cost {ten:g} minutes: choose what to read. New data come with the next page: to wait for data, stand by \
(stand_by) - you are paged as soon as anything new is released, or at your reminder. Data arrive on the networks' \
schedules, so asking for a record again does not make new samples or solutions arrive sooner. When you have done what \
you can for now, stand by (a reply with no request also stands by). {note}

THE DATA
- USGS ComCat solutions as they are released (origins, moment tensors, finite faults) from several networks. The first \
magnitudes of a great earthquake (local ml, body-wave mb, the fast Mi/Mwp) often run low; W-phase moment magnitudes \
(Mww) are the most reliable. Tsunamis come mostly from shallow thrust and normal faulting under the sea; deep or \
strike-slip events make smaller ones.
- DART deep-ocean pressure buoys: height and a residual de-tided with a fit on pre-event data only. 15-min samples \
arrive in six-hour batches; event-mode (1-min, 15-s) samples arrive within minutes. A DART reading is the open-ocean \
wave, much smaller than at the coast.
- Tide gauges: raw level, the predicted tide and the residual (raw - tide, minus the pre-event mean), each sample \
reaching the desk a few minutes after it was recorded. Gauges fail: spikes, gaps, datum jumps, and residuals that drift for hours \
because the predicted tide is off. A tsunami shows as oscillations with periods of minutes to about an hour that start \
near the gauge's ETA and usually agree with nearby gauges and DARTs.
- forecast: a fast engine on the latest released hypocentre and magnitude: per zone the ETA, median amplitudes \
(median_m, half-swing, for the 0.3 m threshold; median_crest_m, for 1 m and 3 m), a log-normal error and the \
probabilities of reaching 0.3, 1 and 3 m. With use_dart it is scaled by DART data recorded after each DART's ETA. It is \
a guide, not the truth: weigh it against the magnitude, the mechanism, DARTs and gauges.

Act quickly on the first solution, refine as DARTs and gauges report, and cancel each zone once its threat has passed. \
Keep requests purposeful: every request takes time while the tsunami travels.

ZONES
{zone_table(zones)}
"""


DESK_COSTS_S = {"list_seismic_stations": 0, "get_seismogram": 30, "predicted_arrivals": 10, "pick_p": 10, "mwp": 30}
_FORECAST_BULLET = "- forecast: a fast engine"


def _policy_v3s1(zones: list[dict]) -> str:
    """p8-v3s1's WARNING POLICY: p6-v2t1's DECISION COSTS (every rule and number) in a watch desk's words."""
    def pct(lead_min):
        return f"{5 * round(float(F(lead_min)) * 20):.0f}%"

    t1, t2, t3 = (f"{x:g} m" for x in THETA)
    sc = cost_scale(zones)
    m1, m2, m3 = (_sig(x) for x in sc["M"])
    a1, a2, a3 = (_sig(x) for x in sc["A"])
    h1, h2, h3 = ("-" if x is None else _sig(x) for x in sc["hours"])
    n0 = sc["n_zero"]
    zero = ((" One zone has" if n0 == 1 else f" {n0} zones have") + " nobody exposed (all figures 0): any level there "
            "is harmless either way." if n0 else "")
    return f"""WARNING POLICY
Two kinds of harm are weighed: people caught by a wave they were not warned of in time, and the injuries, lost time and \
disruption of clearing a coast that did not need it. A zone's threat is the tsunami wave at its tide gauge, taken \
separately at three thresholds: {t1} (advisory), {t2} (warning) and {t3} (major warning). The {t1} threshold is \
measured on half the largest trough-to-crest swing; the {t2} and {t3} thresholds on the highest crest above the \
predicted tide. A level of k covers every threshold up to k. Both harms are estimated in deaths-equivalent (de): one \
statistical death, with injuries, lost time and disruption converted to it at one value of a statistical life. \
list_zones gives each zone's estimates, two per threshold: M_de, the harm if the threshold is reached and the zone is \
never warned, and A_de_per_hour, the harm of each hour at that level or above when it is not needed, on top of the \
level below. They follow the people exposed: beach and harbour users for the advisory, people in the evacuation zones \
for the warnings. For each zone and threshold:
- Warning too late or too low (the zone reaches the threshold and your level is below it): up to M_de in total. \
{BETA:.0%} of it falls on people not warned before the first wave arrives - a level in place 60 min before arrival \
avoids all of that part, 30 min about {pct(30)}, 15 min about {pct(15)}, at arrival nothing. The other {1 - BETA:.0%} \
is spread evenly over the minutes from the first wave until an hour after the last wave above the threshold, for each \
of those minutes your level is below it. A zone never warned suffers exactly M_de.
- Level not needed: every hour a zone holds a level whose threshold it never reaches, or still holds it after that \
threat has passed (an hour after the last wave above the threshold), adds that threshold's A_de_per_hour: level 1 adds \
the advisory's, level 2 also the warning's, level 3 also the major warning's.
- Raising a level early does no extra harm while the threat is still to come, if the zone does reach the threshold; \
but a level raised more than an hour before arrival protects no more people than one raised an hour ahead, and if the \
threat does not come, every hour of it was not needed.
Rule of thumb: if a zone reaches threshold k with probability p, holding level k for H hours is right when \
p x M_de > (1 - p) x A_de_per_hour x H, that is when p > A x H / (A x H + M). Typical values (medians over the zones): \
M_de {m1}, {m2} and {m3}; A_de_per_hour {a1}, {a2} and {a3} (advisory, warning, major warning). In a typical zone a \
missed threat does as much harm as about {h1} unneeded advisory hours, {h2} unneeded warning hours or {h3} unneeded \
major-warning hours. Zones differ by orders of magnitude, so look at each zone's figures.{zero}

"""


def _desk_v3s1(s: dict, costs: dict, context_note: bool) -> str:
    """p8-v3s1's WORKING THE DESK: p6-v2t1's TIME AND PAGES (every rule and number) in a watch desk's words. It is the
    only place that gives the V2 tools' times: v3-present-3's tool descriptions leave them out."""
    note = ("Before you stand by, write one or two plain sentences with your assessment and plan: older pages stay in "
            "your shift log only as their page message, the products you issued and that note (long outputs from "
            "earlier pages are cleared from the console; request them again)." if context_note else
            "Before you stand by, write one or two plain sentences with your assessment and plan.")
    if any(costs[n] for n in ("list_zones", "list_gauges", "list_darts", "set_reminder")):
        raise ValueError("p8-v3s1 says the lists and set_reminder take no time")
    return f"""WORKING THE DESK
The seismic alarm pages you first, a few minutes after the earthquake. The console pages you again when something new \
arrives: a new earthquake solution, a DART buoy entering event mode, or a tide gauge whose residual first reaches 0.1 m \
after its ETA - 30 min; at your reminder (set_reminder, {s['reminder_min']}-{s['reminder_max']} min); or otherwise \
{s['heartbeat_s'] // 60} min after the previous page. Pages closer than {s['merge_s'] // 60} min apart are merged. Each \
page lists what came in since the last one and the levels in effect.
The clock runs while you work. Pulling up and reading one record (get_situation, get_earthquake, get_gauge, get_dart) \
takes {takes(costs['get_gauge'])}, so ten gauges take {costs['get_gauge'] * 10 / 60:g} minutes: choose what to read. A \
forecast run takes {takes(costs['forecast'])}. Writing and sending a product takes {takes(costs['issue_product'])}, and \
its levels take effect when it goes out. The lists (list_zones, list_gauges, list_darts) are always up on the console \
and take no time, and neither does set_reminder or standing by. Data arrive on the networks' schedules, so asking for a record again does not make \
new samples or solutions arrive sooner. When you have done what you can for now, stand by (stand_by): you are paged as \
soon as anything new is released, or at your reminder. A reply with no request also stands by. {note}

"""


def _swap_section(text: str, head: str, next_head: str, new: str) -> str:
    if text.count(f"\n{head}\n") != 1 or text.count(f"\n{next_head}\n") != 1:
        raise ValueError(f"p6-v2t1 changed: no single {head!r} section before {next_head!r}")
    a, b = text.index(f"\n{head}\n") + 1, text.index(f"\n{next_head}\n") + 1
    if b <= a:
        raise ValueError(f"p6-v2t1 changed: {next_head!r} comes before {head!r}")
    return text[:a] + new + text[b:]


def system_prompt_v3s1(zones: list[dict], settings: dict | None = None, context_note: bool = False,
                       desk_costs: dict | None = None) -> str:
    """p8-v3s1, the prompt of a V3 episode with the seismic desk: p6-v2t1 (``system_prompt_v2t1``) with DECISION COSTS
    and TIME AND PAGES reworded (``_policy_v3s1``, ``_desk_v3s1``: same rules and numbers) and one more paragraph under
    THE DATA, before the forecast's, on the desk's stations, bands and tools (tsunamisim_v3.present).
    ``desk_costs``: the desk's request times (tsunamisim_v3.seismic.desk.COSTS_S, which this copy must equal)."""
    c = {**DESK_COSTS_S, **(desk_costs or {})}
    base = system_prompt_v2t1(zones, settings, context_note=context_note)
    s = {**DEFAULTS, **(settings or {})}
    costs = {**COSTS_S, **(s.get("costs_s") or {})}
    base = _swap_section(base, "DECISION COSTS", "TIME AND PAGES", _policy_v3s1(zones))
    base = _swap_section(base, "TIME AND PAGES", "THE DATA", _desk_v3s1(s, costs, context_note))
    if base.count(_FORECAST_BULLET) != 1:
        raise ValueError("p6-v2t1 changed: the seismic desk's paragraph has no place")
    desk = (
        "- The seismic desk: broadband seismograms from a fixed set of stations around the Pacific and beyond, each "
        "sample reaching the desk with its station's delay. Each station has up to two vertical channels: w, the "
        "long-period channel at 1 sample/s (use it below 10 mHz only), and p, at 5 samples/s. list_seismic_stations "
        f"takes {takes(c['list_seismic_stations'])} and get_seismogram {takes(c['get_seismogram'])}. The analysis "
        f"tools read only the samples received so far: predicted_arrivals ({takes(c['predicted_arrivals'])}) from a "
        f"hypocentre you give, pick_p ({takes(c['pick_p'])}), mwp from your picks and hypocentre "
        f"({takes(c['mwp'])}), and wphase, the W-phase moment tensor from your hypocentre and origin time (a run takes "
        "some seconds). Amplitudes and times at single stations are often off by tens of percent and some seconds.\n")
    return base.replace(_FORECAST_BULLET, desk + _FORECAST_BULLET)

