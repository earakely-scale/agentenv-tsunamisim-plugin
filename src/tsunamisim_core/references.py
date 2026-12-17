"""Reference policies (contract section 8). Each runs through the same Session and tools API as an agent, so the
same code scores it and writes its episode log.

- R0 idle: never issues.
- R1 always-max: level 3 for every zone at the first wake-up, never cancels.
- R2 magnitude rule (doctrine): at each new magnitude, Mw < 7.6 -> 0; 7.6-7.8 -> 1 for zones with ETA < 3 h;
  7.9-8.5 -> 2 within 3 h of ETA and 1 elsewhere; >= 8.6 -> 3 within 3 h and 2 elsewhere; cancels at ETA + 3 h.
- R3 forecast rule (SIFT-lite): every wake-up, forecast(use_dart=true); each zone gets the highest k with
  P(Y >= th_k) >= a_k; a zone is cancelled 3 h after its ETA unless a visible gauge in it still shows a residual
  >= 0.3 m in the last 60 min.
- R5 operator: PTWC's real products from operator.json at their real issue times (privileged schedule).
- clairvoyant: knows truth; issues the per-minute cheapest level at the exact minute (privileged schedule); C = 0.

R5 and the clairvoyant act at times the agent's wake-ups cannot reach, so they use Session.schedule_product, which
records ordinary products (by = "operator" / "clairvoyant") in the same product list the scorer reads."""

from __future__ import annotations

import numpy as np

from . import data as D
from .products import levels_at
from .scoring import ALPHA, clairvoyant_levels, minute_grid
from .session import Session
from .tools import call_tool

THREE_H = 3 * 3600.0


class Policy:
    name = "base"

    def act(self, s: Session, wake: dict) -> None:  # one turn; the driver ends it
        raise NotImplementedError


def _issue_changes(s: Session, desired: dict[str, int], headline: str) -> None:
    cur = s.levels_now()
    diff = {z: lv for z, lv in desired.items() if cur.get(z, 0) != lv}
    if diff:
        call_tool(s, "issue_product", {"levels": diff, "headline": headline})


def _remind_for(s: Session, times: list[float]) -> None:
    """Set a reminder for the earliest future time in `times` if it is sooner than the default wake-up."""
    fut = [t for t in times if t > s.now]
    if not fut:
        return
    dt_min = (min(fut) - s.now) / 60.0
    if dt_min < 60.0:
        call_tool(s, "set_reminder", {"minutes": int(np.ceil(max(dt_min, 5.0)))})


class Idle(Policy):
    name = "R0"

    def act(self, s, wake):
        return None


class AlwaysMax(Policy):
    name = "R1"

    def act(self, s, wake):
        if wake["turn"] == 1:
            call_tool(s, "issue_product", {"levels": {z: 3 for z in s.zone_ids},
                                           "headline": "Major tsunami warning for all zones (R1 always-max)"})


def magnitude_tier(mw: float) -> int:
    if mw < 7.6:
        return 0
    if mw < 7.9:
        return 1
    if mw < 8.6:
        return 2
    return 3


class MagnitudeRule(Policy):
    name = "R2"

    def __init__(self):
        self.mag = None

    def act(self, s, wake):
        if wake["turn"] == 1 or wake["released"]["comcat"]:
            eq = call_tool(s, "get_earthquake", {})
            sols = [v for v in eq.get("solutions", []) if v.get("mag") is not None]
            if sols:
                self.mag = float(sols[-1]["mag"])
        if self.mag is None:
            return
        listed = call_tool(s, "list_zones", {})
        if "zones" not in listed:      # refused (the tool budget is used up): keep the levels in effect
            return
        zones = listed["zones"]
        origin = s.origin
        tier = magnitude_tier(self.mag)
        desired, cancel_times = {}, []
        for z in zones:
            eta = D.iso_to_epoch(z["eta_utc"])
            near = eta is not None and eta - origin < THREE_H
            if tier == 0:
                lv = 0
            elif tier == 1:
                lv = 1 if near else 0
            else:
                lv = tier if near else tier - 1
            if eta is not None and s.now >= eta + THREE_H:
                lv = 0
            elif lv and eta is not None:
                cancel_times.append(eta + THREE_H)
            desired[z["zone_id"]] = lv
        _issue_changes(s, desired, f"R2 magnitude rule: Mw {self.mag:g}")
        _remind_for(s, cancel_times)


def alpha_level(row: dict) -> int:
    """Highest k with P(Y >= th_k) >= a_k (0 if none)."""
    lv = 0
    for k, key in enumerate(("p03", "p1", "p3")):
        p = row.get(key)
        if p is not None and p >= ALPHA[k]:
            lv = k + 1
    return lv


class ForecastRule(Policy):
    name = "R3"

    def act(self, s, wake):
        fc = call_tool(s, "forecast", {"use_dart": True})
        if "error" in fc:
            return
        cur = s.levels_now()
        desired, cancel_times = {}, []
        for row in fc["zones"]:
            zid = row["zone_id"]
            lv = alpha_level(row)
            eta = D.iso_to_epoch(row["eta_utc"])
            if eta is not None and s.now >= eta + THREE_H:
                if cur.get(zid, 0) == 0 or not self._gauge_active(s, zid):
                    lv = 0
            elif lv and eta is not None:
                cancel_times.append(eta + THREE_H)
            desired[zid] = lv
        _issue_changes(s, desired, "R3 forecast rule (alpha-exceedance)")
        _remind_for(s, cancel_times)

    @staticmethod
    def _gauge_active(s: Session, zid: str) -> bool:
        for gid in s.zone_by_id[zid]["gauges"]:
            if gid not in s.ed.gauges:
                continue
            g = call_tool(s, "get_gauge", {"gauge_id": gid, "minutes": 60})
            vals = [abs(x) for x in g.get("residual_m", []) if x is not None]
            if vals and max(vals) >= 0.3:
                return True
        return False


class Operator(Policy):
    name = "R5"

    def __init__(self):
        self.notes: list[str] = []

    def act(self, s, wake):
        if wake["turn"] != 1:
            return
        op = D.load_operator(s.root, s.event_id) or {"products": []}
        for p in op["products"]:
            levels = {z: int(v) for z, v in p["levels"].items() if z in s.zone_by_id}
            unknown = sorted(set(p["levels"]) - set(levels))
            if unknown:
                self.notes.append(f"{p.get('pil', '')} {p['issued_utc']}: unknown zones {unknown}")
            if levels:
                s.schedule_product(D.iso_to_epoch(p["issued_utc"]), levels,
                                   f"{p.get('pil', '')} {p.get('headline', '')}".strip(), by="operator")


class Clairvoyant(Policy):
    name = "clairvoyant"

    def act(self, s, wake):
        if wake["turn"] != 1:
            return
        truth = D.load_truth(s.root, s.event_id)
        grid = minute_grid(s.t_start, s.horizon)
        pops = {z["zone_id"]: float(z.get("population", 1.0)) for z in s.zones}
        L = clairvoyant_levels(s.zone_ids, truth, grid, pops, s.horizon)
        prev = np.zeros(len(s.zone_ids), dtype=np.int8)
        for j in range(grid.size):
            ch = np.nonzero(L[:, j] != prev)[0]
            if ch.size:
                s.schedule_product(grid[j], {s.zone_ids[i]: int(L[i, j]) for i in ch}, "clairvoyant", by="clairvoyant")
            prev = L[:, j]


POLICIES = {"R0": Idle, "R1": AlwaysMax, "R2": MagnitudeRule, "R3": ForecastRule, "R5": Operator,
            "clairvoyant": Clairvoyant}


def make_policy(name: str) -> Policy:
    if name not in POLICIES:
        raise KeyError(f"unknown reference {name!r}; choose from {sorted(POLICIES)}")
    return POLICIES[name]()


def run_policy(s: Session, policy: Policy) -> Session:
    """Drive a session to the end with a reference policy (act, then end the turn, until done)."""
    wake = s.wakes[-1]
    while not s.done:
        policy.act(s, wake)
        if s.done:
            break
        call_tool(s, "end_turn", {})
        if not s.done:
            wake = s.wakes[-1]
    return s


def levels_now(s: Session) -> dict[str, int]:
    return levels_at(s.products, s.now, s.zone_ids)
