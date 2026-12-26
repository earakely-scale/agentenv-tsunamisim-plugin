"""The PTWC desk session (contract section 5): the frozen virtual clock, tool costs, wake-ups and visibility.

An episode runs from origin + 3 min (the agent is paged) to the horizon. The clock is frozen while the agent works
except that every tool call costs virtual time. When the agent ends a turn the clock jumps to the next wake-up: the
earliest of a new ComCat version, a new bulletin, a DART trigger, a gauge alarm (the first time a gauge's agent-visible
residual reaches 0.1 m), the agent's reminder, or 60 min after the previous wake-up. A wake-up never comes sooner than 10 min after the previous one and never waits for a later release (no look-ahead).

Visibility: a gauge sample at t is visible from t + latency_s; a DART sample from its release time (4th column, else
t + latency_s); a ComCat version from release_utc; a bulletin from issued_utc. Deterministic: no randomness and no wall
clock. The session never holds truth: it reads truth once to fix the horizon and keeps only that number."""

from __future__ import annotations

import copy
import importlib
import importlib.util
import sys
from pathlib import Path

import numpy as np

from . import data as D
from . import paths
from .products import describe_levels, gauge_offset, levels_at, make_product

COSTS_S = {
    "get_situation": 30, "get_earthquake": 30, "get_bulletins": 30, "list_zones": 0, "get_gauge": 30,
    "list_gauges": 0, "get_dart": 30, "list_darts": 0, "forecast": 120, "issue_product": 60, "set_reminder": 0,
    "end_turn": 0,
}

DEFAULTS = {
    "page_delay_s": 180,          # the agent is paged at origin + 3 min
    "heartbeat_s": 3600,          # default wake-up 60 min after the previous one
    "merge_s": 600,               # wake-ups closer than 10 min merge
    "max_turns": 120,
    "max_tool_calls": 1000,       # runaway guard: past it only issue_product runs (end_turn still ends a turn)
    "tool_cap_grace": 4000,       # hard stop at max_tool_calls + this (5000): above 120 turns x (40 calls + end_turn),
                                  # so a driver that ends a turn after 40 calls never reaches it and levels never freeze
    "min_horizon_s": 6 * 3600,
    "max_horizon_s": 24 * 3600,
    "horizon_pad_s": 2 * 3600,    # last T_end + 2 h (horizon_mode "truth" only)
    "horizon_mode": "fixed",      # "fixed": origin + 24 h for every event, so episode length reveals nothing
    "alarm_m": 0.1,
    "reminder_min": 5,
    "reminder_max": 240,
    "withheld_sources": ["pt"],   # PTWC's own ComCat contributions: the agent is PTWC, it must make its own call
    "forecast_module": "tsunamisim_core.forecast",
    "forecast_params": None,
    "costs_s": COSTS_S,
}


class EpisodeOver(RuntimeError):
    pass


def episode_horizon(origin: float, truth: dict | None, s: dict) -> tuple[float, str]:
    """Fixed mode (default): origin + 24 h. Truth mode (diagnostics only, it leaks the hazard's end through the
    episode length): min(origin + 24 h, last T_end over observed zones + 2 h), at least origin + 6 h."""
    hi = origin + s["max_horizon_s"]
    if s.get("horizon_mode", "fixed") == "fixed":
        return hi, "fixed"
    lo = origin + s["min_horizon_s"]
    if truth is None:
        return hi, "no-truth"
    last = None
    for z in truth.get("zones", {}).values():
        if not z.get("observed"):
            continue
        for v in (z.get("T_end") or {}).values():
            t = D.iso_to_epoch(v)
            if t is not None:
                last = t if last is None else max(last, t)
    if last is None:
        return lo, "no-threshold"
    return float(min(hi, max(lo, last + s["horizon_pad_s"]))), "truth"


def load_module(spec: str):
    """Import a module by dotted name or by .py file path (the test fixture's stub forecast)."""
    if spec.endswith(".py"):
        p = Path(spec)
        name = "tsunamisim_ext_" + p.stem
        if name in sys.modules:
            return sys.modules[name]
        sp = importlib.util.spec_from_file_location(name, p)
        mod = importlib.util.module_from_spec(sp)
        sys.modules[name] = mod
        sp.loader.exec_module(mod)
        return mod
    return importlib.import_module(spec)


class Session:
    def __init__(self, event_id: str, data_root: str | Path | None = None, settings: dict | None = None):
        s = copy.deepcopy(DEFAULTS)
        for k, v in (settings or {}).items():
            if k == "costs_s":
                s["costs_s"] = {**COSTS_S, **v}
            else:
                s[k] = v
        self.settings = s
        self.root = paths.data_root(data_root)
        self.ed = D.load_event_data(self.root, event_id)
        self.event = self.ed.event
        self.event_id = event_id
        self.zones = D.load_zones(self.root)
        self.zone_ids = [z["zone_id"] for z in self.zones]
        self.zone_by_id = {z["zone_id"]: z for z in self.zones}
        self.extra_gauges = D.load_gauges_extra(self.root)
        self.origin = self.ed.origin
        self.t_start = self.origin + s["page_delay_s"]
        self.horizon, self.horizon_source = episode_horizon(self.origin, D.load_truth(self.root, event_id), s)
        withheld = set(s["withheld_sources"])
        self.comcat = [v for v in self.ed.comcat if not v.get("withheld") and not v.get("release_suspect")
                       and v.get("source") not in withheld]
        self.bulletins = self.ed.bulletins
        # Pre-2014 events: ComCat re-released every version years later, so no solution is visible in real time.
        # Fall back to the parameters the NTWC bulletins broadcast at the time (contract section 3).
        self.comcat_source = "comcat"
        if not any(v["_release"] <= self.origin + 86400 for v in self.comcat):
            derived = D.bulletin_solutions(self.bulletins)
            if derived:
                self.comcat = derived + [v for v in self.comcat if v["_release"] > self.origin + 86400]
                self.comcat_source = "ntwc-bulletins"
        self.offsets = {gid: gauge_offset(g, self.origin, self.t_start) for gid, g in self.ed.gauges.items()}
        self.causes = self._causes()
        # mutable state
        self.now = self.t_start
        self.turn = 0
        self.done = False
        self.end_reason: str | None = None
        self.tool_cap_t: float | None = None   # when the tool budget (max_tool_calls) was used up
        self.calls_in_flight = 0                # 1 while tools.call_tool runs end_turn, so its digest counts that call
        self.products: list[dict] = []
        self.scheduled: list[dict] = []      # privileged products (references R5, clairvoyant) at fixed times
        self.reminder: float | None = None
        self.last_wake = self.t_start
        self.digested_to = -np.inf
        self.wakes: list[dict] = []
        self.calls: list[dict] = []
        self.cache: dict = {}
        self._wake(self.t_start, ["paged"])

    # ------------------------------------------------------------ the schedule of data-driven wake-ups

    def gauge_residual(self, gid: str) -> np.ndarray:
        g = self.ed.gauges[gid]
        return g.raw - g.tide - self.offsets[gid][0]

    def _causes(self) -> list[tuple[float, int, str, dict]]:
        out = []
        for i, v in enumerate(self.comcat):
            out.append((v["_release"], 0, "comcat", {"i": i}))
        for i, b in enumerate(self.bulletins):
            out.append((b["_issued"], 1, "bulletin", {"i": i}))
        for st, d in sorted(self.ed.darts.items()):
            if d.trigger is not None:
                out.append((d.trigger + d.latency_s, 2, "dart_trigger", {"station": st}))
        tt, t_src = self._alarm_etas()   # never travel_times.json: it is built from the final epicentre (W2)
        for gid, g in sorted(self.ed.gauges.items()):
            eta = tt.get(gid)
            start = max(self.origin, eta - 1800.0) if eta is not None else self.origin
            r = self.gauge_residual(gid)
            t = g.t
            with np.errstate(invalid="ignore"):
                hit = np.nonzero((t >= start) & (np.abs(r) >= self.settings["alarm_m"]))[0]
            if hit.size:
                j = int(hit[0])
                out.append((max(float(t[j] + g.latency_s), t_src), 3, "gauge_alarm",
                            {"gauge_id": gid, "sample_t": float(t[j]), "residual_m": round(float(r[j]), 3)}))
        out.sort(key=lambda c: (c[0], c[1], str(c[3])))
        return out

    def _alarm_etas(self) -> tuple[dict, float]:
        """Gauge ETAs from the first released located solution (forecast engine), and its release time."""
        vis = [v for v in self.comcat if v.get("lat") is not None and v.get("mag") is not None]
        if not vis:
            return {}, self.origin
        v0 = min(vis, key=lambda v: v["_release"])
        src = {"lat": v0["lat"], "lon": v0["lon"], "depth_km": v0["depth_km"], "mag": v0["mag"],
               "mag_type": v0.get("mag_type"),
               # never a moment tensor's or a finite fault's origin time (date-only in ComCat): tools.current_source
               "origin_utc": (v0.get("origin_utc") if v0.get("product") not in ("moment-tensor", "finite-fault")
                              else None) or self.event["origin_utc"],
               "strike": None, "dip": None, "rake": None}
        pts = [{"id": gid, "lat": g.lat, "lon": g.lon, "kind": "gauge"} for gid, g in sorted(self.ed.gauges.items())]
        try:
            res = load_module(self.settings["forecast_module"]).etas(src, pts, self.settings["forecast_params"])
        except Exception:  # noqa: BLE001 - no gating rather than final-epicentre gating
            return {}, v0["_release"]
        return {i: D.iso_to_epoch(t) for i, t in res.items()}, v0["_release"]

    def timer(self) -> float:
        """The next scheduled (not data-driven) wake-up: the reminder if set, else 60 min after the last wake-up."""
        if self.reminder is not None and self.reminder > self.now:
            return self.reminder
        return max(self.last_wake + self.settings["heartbeat_s"], self.now + self.settings["merge_s"])

    def _next_wake(self) -> tuple[float, list[str]]:
        merge = self.settings["merge_s"]
        pending = [c for c in self.causes if c[0] > self.now]
        tm = self.timer()
        first = min([tm] + [c[0] for c in pending[:1]])
        # No look-ahead: wake at the first pending cause (or timer), but never sooner than merge_s after the last
        # wake-up. Merging forward to later causes would reveal future releases through the wake time (red team W1).
        w = max(first, self.last_wake + merge)
        reasons = sorted({c[2] for c in pending if c[0] <= w})
        if self.reminder is not None and self.reminder <= w:
            reasons.append("reminder")
        elif tm <= w:
            reasons.append("scheduled")
        return w, reasons

    # ------------------------------------------------------------ wake-ups and the digest

    def released_between(self, a: float, b: float) -> dict:
        """Everything released in (a, b]."""
        rel = {"comcat": [], "bulletins": [], "dart_triggers": [], "gauge_alarms": []}
        for t, _, kind, p in self.causes:
            if not (a < t <= b):
                continue
            if kind == "comcat":
                rel["comcat"].append(self.solution(self.comcat[p["i"]]))
            elif kind == "bulletin":
                bl = self.bulletins[p["i"]]
                rel["bulletins"].append({"issued_utc": bl["issued_utc"], "center": bl["center"], "pil": bl["pil"],
                                         "headline": bl["headline"]})
            elif kind == "dart_trigger":
                # event mode began at the trigger; the trigger is known (announced) once its first event-mode sample
                # is released, latency_s later (t)
                d = self.ed.darts[p["station"]]
                rel["dart_triggers"].append({"station": p["station"], "trigger_utc": D.epoch_to_iso(d.trigger),
                                             "announced_utc": D.epoch_to_iso(t)})
            elif kind == "gauge_alarm":
                g = self.ed.gauges[p["gauge_id"]]
                rel["gauge_alarms"].append({"gauge_id": p["gauge_id"], "name": g.name,
                                            "sample_utc": D.epoch_to_iso(p["sample_t"]),
                                            "residual_m": p["residual_m"], "visible_utc": D.epoch_to_iso(t)})
        return rel

    def _wake(self, t: float, reasons: list[str]) -> dict:
        self.now = t
        self.turn += 1
        rel = self.released_between(self.digested_to, t)
        self.digested_to = t
        self.last_wake = t
        if self.reminder is not None and self.reminder <= t:
            self.reminder = None
        self._apply_scheduled()
        w = {"turn": self.turn, "t_utc": D.epoch_to_iso(t), "t": t, "reasons": reasons, "released": rel}
        w["digest"] = self.digest_text(w)
        self.wakes.append(w)
        return w

    def digest_text(self, w: dict) -> str:
        t = w["t"]
        rel = w["released"]
        lines = []
        mins = (t - self.origin) / 60.0
        if w["turn"] == 1:
            lines.append(f"EXERCISE. You are paged at {w['t_utc']} (origin + {mins:.1f} min): a large earthquake has "
                         f"occurred at {self.event['origin_utc']}. You are the PTWC duty scientist.")
        else:
            why = ", ".join(w["reasons"]) or "scheduled"
            lines.append(f"Wake-up {w['turn']} at {w['t_utc']} (origin + {mins:.1f} min). Reason: {why}.")
        if rel["comcat"]:
            lines.append("New earthquake solutions:" if w["turn"] > 1 else "Earthquake solutions released so far:")
            for v in rel["comcat"]:
                if v.get("lat") is None or v.get("lon") is None:
                    mag = f"{v.get('mag_type')} {v.get('mag')}" if v.get("mag") is not None else "no magnitude"
                    lines.append(f"- {v['source']} {v['product']} update ({mag}, no location; released "
                                 f"{v['release_utc']})")
                    continue
                lines.append(f"- {v['source']} {v['mag_type']} {v['mag']} at {v['lat']:.2f}, {v['lon']:.2f}, depth "
                             f"{v['depth_km']} km ({v['product']}, released {v['release_utc']})")
        elif w["turn"] == 1:
            lines.append("No earthquake solution has been released yet.")
        for b in rel["bulletins"]:
            lines.append(f"- Bulletin {b['center']} {b['pil']} issued {b['issued_utc']}: {b['headline']}")
        for d in rel["dart_triggers"]:
            lines.append(f"- DART {d['station']} entered event mode at {d['trigger_utc']} (announced at "
                         f"{d['announced_utc']}, when its first event-mode sample was released)")
        for g in rel["gauge_alarms"]:
            lines.append(f"- Gauge alarm: {g['gauge_id']} ({g['name']}) residual {g['residual_m']:+.2f} m at "
                         f"{g['sample_utc']}")
        if w["turn"] > 1 and not any(rel.values()):
            lines.append("No new data releases since the last wake-up.")
        cur = describe_levels(levels_at(self.products, t))
        if cur:
            lines.append("Levels in effect: " + "; ".join(f"{k}: {', '.join(v)}" for k, v in cur.items())
                         + "; all other zones none.")
        else:
            lines.append("Levels in effect: none (no zone has an advisory or warning).")
        lines.append(f"Turn {w['turn']} of at most {self.settings['max_turns']}; {self.budget_text()}. Next scheduled "
                     f"wake-up {D.epoch_to_iso(self.timer())} (sooner if new data arrives). Call end_turn when done.")
        return "\n".join(lines)

    # ------------------------------------------------------------ the tool budget (runaway guard)

    @property
    def tool_cap(self) -> int:
        return int(self.settings["max_tool_calls"])

    @property
    def tool_hard_stop(self) -> int:
        return self.tool_cap + int(self.settings["tool_cap_grace"])

    def budget_exhausted(self) -> bool:
        """True once max_tool_calls calls have been made: from then on only issue_product runs (and end_turn ends a
        turn), until the episode ends at the horizon, the turn cap, or tool_hard_stop calls (end reason tool_cap)."""
        return len(self.calls) >= self.tool_cap

    def budget_text(self) -> str:
        """The budget line of a wake-up digest. It counts the end_turn call that led to the wake-up."""
        n, cap = len(self.calls) + self.calls_in_flight, self.tool_cap
        if n < cap:
            return f"tool calls used {n} of {cap}"
        at = D.epoch_to_iso(self.tool_cap_t if self.tool_cap_t is not None else self.now)
        return (f"tool budget exhausted ({cap}/{cap} calls used, at {at}): only issue_product runs now (end_turn still "
                f"ends a turn), and the episode ends after {max(self.tool_hard_stop - n, 0)} more calls of any kind")

    # ------------------------------------------------------------ clock and turns

    def charge(self, name: str, cost_s: float | None = None) -> float:
        """Advance the clock by the tool's cost (``cost_s``: this call's own, for a tool whose time varies by call);
        ends the episode at the horizon."""
        cost = float(self.settings["costs_s"].get(name, 0)) if cost_s is None else float(cost_s)
        self.now = min(self.now + cost, self.horizon)
        self._apply_scheduled()
        if self.now >= self.horizon:
            self._finish("horizon")
        return cost

    def end_turn(self) -> dict:
        if self.done:
            raise EpisodeOver(self.end_reason)
        if self.turn >= self.settings["max_turns"]:
            self._finish("turn_cap")
            return {"done": True, "reason": self.end_reason}
        w, reasons = self._next_wake()
        if w >= self.horizon:
            self.now = self.horizon
            self._finish("horizon")
            return {"done": True, "reason": self.end_reason}
        return self._wake(w, reasons)

    def _finish(self, reason: str) -> None:
        if not self.done:
            self.done = True
            self.end_reason = reason
            self._apply_scheduled(until=self.horizon)

    def set_reminder(self, minutes: float) -> tuple[float, float]:
        lo, hi = self.settings["reminder_min"], self.settings["reminder_max"]
        m = float(min(max(float(minutes), lo), hi))
        self.reminder = self.now + 60.0 * m
        return m, self.reminder

    # ------------------------------------------------------------ products

    def issue(self, levels: dict[str, int], headline: str, at: float, by: str = "agent") -> dict:
        p = make_product(len(self.products) + 1, at, levels, headline, by)
        self.products.append(p)
        return p

    def schedule_product(self, at: float, levels: dict[str, int], headline: str, by: str) -> None:
        """Privileged (references only): a product that takes effect at a fixed time, applied when the clock gets
        there (or at the end). Not available to the agent."""
        self.scheduled.append({"t": float(at), "levels": dict(levels), "headline": headline, "by": by})
        self.scheduled.sort(key=lambda p: p["t"])
        self._apply_scheduled()

    def _apply_scheduled(self, until: float | None = None) -> None:
        lim = self.now if until is None else until
        while self.scheduled and self.scheduled[0]["t"] <= lim:
            p = self.scheduled.pop(0)
            if p["t"] < self.horizon:
                self.issue(p["levels"], p["headline"], p["t"], p["by"])

    def levels_now(self) -> dict[str, int]:
        return levels_at(self.products, self.now, self.zone_ids)

    # ------------------------------------------------------------ visibility

    def visible_comcat(self, t: float | None = None) -> list[dict]:
        t = self.now if t is None else t
        return [v for v in self.comcat if v["_release"] <= t]

    def latest_solution(self) -> dict | None:
        vis = self.visible_comcat()
        return vis[-1] if vis else None

    @staticmethod
    def solution(v: dict) -> dict:
        keys = ("release_utc", "source", "product", "lat", "lon", "depth_km", "mag", "mag_type", "strike", "dip",
                "rake")
        return {k: v.get(k) for k in keys}

    def visible_bulletins(self, t: float | None = None) -> list[dict]:
        t = self.now if t is None else t
        return [b for b in self.bulletins if b["_issued"] <= t]

    def gauge_visible_mask(self, gid: str, t: float | None = None) -> np.ndarray:
        g = self.ed.gauges[gid]
        t = self.now if t is None else t
        return g.t + g.latency_s <= t

    def dart_visible_mask(self, st: str, t: float | None = None) -> np.ndarray:
        d = self.ed.darts[st]
        t = self.now if t is None else t
        return d.release <= t

    def status(self) -> dict:
        return {"event_id": self.event_id, "now_utc": D.epoch_to_iso(self.now),
                "minutes_since_origin": round((self.now - self.origin) / 60.0, 1), "turn": self.turn,
                "done": self.done, "end_reason": self.end_reason, "n_products": len(self.products),
                "n_tool_calls": len(self.calls)}
