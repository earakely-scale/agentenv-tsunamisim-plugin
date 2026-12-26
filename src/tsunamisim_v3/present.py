"""What the agent sees in a V3 episode with the seismic desk (world "v3s1"): V2's presentation (tsunamisim_v2.present,
every rule unchanged) plus the desk's six tools (tsunamisim_v3.seismic.desk).

- **Tools.** V2's 11 and, before stand_by, list_seismic_stations, get_seismogram, predicted_arrivals, pick_p, mwp and
  wphase. The four analysis tools are described by ``seismic.tools.TOOL_DESCRIPTIONS`` (after the time a request
  takes; wphase's time is its run's own, which its text says).
- **Runs through V1's session.** A desk call goes through ``call_tool`` like every other request (the same budget,
  the same call record, the same errors), at the session's current time; it charges the desk's time for it
  (``desk.COSTS_S``, and for wphase ``tools.wphase.processing_time_s`` under the session's private key).
- **Times.** Desk outputs carry the samples' own times; dates are moved like every other date the agent sees, and a
  time the agent gives (a search window, a pick, an origin time) is moved back before the desk reads it.
- **The caller's hypocentre.** predicted_arrivals, mwp and wphase take the location (and wphase the origin time)
  from the call's arguments only; a call without them is refused.

Version: PRESENT_VERSION. The log's record adds the desk's version and the number of W-phase runs."""

from __future__ import annotations

import re

from tsunamisim_core import data as D
from tsunamisim_core.session import Session
from tsunamisim_core.tools import call_tool
from tsunamisim_v2 import present as V2

from .seismic import desk as DK

PRESENT_VERSION = "v3-present-1"
WORLD = "v3s1"
TOOL_ORDER = (*V2.TOOL_ORDER[:-1], *DK.TOOLS, V2.STAND_BY)
NAMES = {n: V2.ALIASES.get(n, n) for n in TOOL_ORDER}
_ISO_TIME = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T")


def tool_specs(costs: dict | None = None, desk_costs: dict | None = None) -> list[dict]:
    """V2's tools and the desk's, in TOOL_ORDER."""
    v2 = {t["function"]["name"]: t for t in V2.tool_specs(costs)}
    dk = {t["function"]["name"]: t for t in DK.tool_specs(desk_costs)}
    return [v2[n] if n in v2 else dk[n] for n in TOOL_ORDER]


class Presenter(V2.Presenter):
    """V2's presentation of one episode with its seismic desk (``desk``: a ``seismic.desk.SeismicDesk``)."""

    world = WORLD
    names = NAMES

    def __init__(self, s: Session, desk: DK.SeismicDesk, anchor=None):
        super().__init__(s, anchor)
        self.desk = desk
        self._extra = {n: self._desk_tool(n) for n in DK.TOOLS}

    def record(self) -> dict:
        rec = super().record()
        rec.update(version=PRESENT_VERSION, tools=list(TOOL_ORDER),
                   desk={"version": DK.DESK_VERSION, "wphase_runs": self.desk.n_wphase})
        return rec

    def tool_specs(self) -> list[dict]:
        return tool_specs(self.costs)

    def _internal_time(self, v):
        """A time the agent gave, moved back to internal dates (strings that are not times pass unchanged)."""
        if isinstance(v, str) and _ISO_TIME.match(v):
            try:                                   # unshift_iso, to the millisecond
                return DK.iso_ms(D.iso_to_epoch(v) - 86400.0 * self.offset_days)
            except (ValueError, TypeError):
                return v
        if isinstance(v, dict):
            return {k: self._internal_time(x) for k, x in v.items()}
        if isinstance(v, list):
            return [self._internal_time(x) for x in v]
        return v

    def _desk_tool(self, name: str):
        def run(s: Session, args: dict) -> dict:
            out, cost = self.desk.call(name, s.now, self._internal_time(args))
            return {**out, "_cost_s": cost}
        return run

    def call(self, s: Session, name: str, args) -> tuple[dict, str | None]:
        """Run the agent's call through V1's call_tool under the v3s1 names, the desk's tools beside V1's. Returns
        the presented output and the Session's name of the tool that ran (None for a name outside the list)."""
        internal = NAMES.get(name)
        out = call_tool(s, name, args, names=NAMES, extra=self._extra)
        if internal == "end_turn":
            return (self.result(name, out) if "error" in out else dict(V2.STOOD_BY)), internal
        return self.result(name, out), internal
