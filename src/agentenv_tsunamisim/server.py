"""TsunamiSimEnv on AgentEnv: tsunamisim_core's PTWC desk served as an MCP environment behind the AgentEnv gateway.

One env plays one episode. urn:tsunamisim:load-event/v1 loads an event (and optional session settings) into a
tsunamisim_core Session, paged at origin + 3 min. The agent's twelve tools are tsunamisim_core.tools' own: the same
names, descriptions and input schemas, each call handed to tools.call_tool with the arguments as sent and answered with
its output as compact JSON, the bytes scripts/run_episode.py hands a model. As in that runner's model driver, end_turn
only closes the turn ({"ended_turn": true}; later calls in the turn are not run) and a turn is closed after 40 tool
calls; the clock moves to the next wake-up between turns, never inside one.

Four tools are hidden by default and answer the hook role only (the AgentEnv-Role header, or the role a gateway stamps
on the call): next_wakeup and advance_to, with which the tsunamisim-hook post-turn hook moves the session to its next
wake-up on the gateway's frozen clock and wakes the agent with the wake digest, and episode and grade, which the
tsunamisim-verifier reads. No agent tool returns truth or a score; grade refuses until the episode is over.

urn:agentenv:clock/v1 sync_time follows the gateway's virtual clock: the task arms it frozen at the session's page time,
the hook advances it to each wake-up, and advance_to refuses to move the session to a time the gateway clock is not at.

The data root is $TSUNAMISIM_DATA, else the repo's data/v1, else the copy packaged with tsunamisim_core (the
image's).

A V2 Tier-1 episode (an id "v2-<season>-<hash>", tsunamisim_core.prompt.world_of: world v2t1, on a V2 season's data
root) is shown to the agent through tsunamisim_v2.present, as scripts/run_episode.py shows it to a model: the 11 tools
(no get_bulletins; end_turn offered as stand_by, which closes the turn and answers {"standing_by": true}), dates
moved onto the anchor date (the load's anchor_date: a V2 task passes the run's date from the run's seed, which also
fills its first page; else today in UTC: the event happens on the day the agent's harness states; an anchor_date
the run's seed did not fill is refused, so a page with an unfilled date never reaches the agent), the displayed origin
and clock, console words, the episode ids scrubbed, and the runner's console
messages (after stand_by, at the 40-call limit, and the note on the next page when a turn ended without stand_by or at
the limit). The Session, the hook's view (next_wakeup, advance_to's wake), the log and the grade stay in internal time.
Before a load the env lists the tools of its data root's world (V2 when every event of the root is a V2 episode).
A V1 event (the real-event track) is served exactly as before."""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import UTC, date, datetime, timedelta

import httpx
from agentenv_protocol import AgentEnvEnvironment, DataPart, environment_card, extension, get_data, reset_data, tool
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.server.middleware import Middleware
from fastmcp.tools import ToolResult
from mcp.types import CallToolResult, TextContent

from tsunamisim_core import data as D
from tsunamisim_core import paths
from tsunamisim_core.logs import episode_log
from tsunamisim_core.prompt import PROMPT_VERSIONS, world_of
from tsunamisim_core.session import DEFAULTS, Session
from tsunamisim_core.tools import TOOL_SPECS, call_tool
from tsunamisim_v2 import present as PRES

from .grading import grade as grade_session

ENV = "tsunamisim"
LOAD_URI = "urn:tsunamisim:load-event/v1"
CLOCK_URI = "urn:agentenv:clock/v1"
HOOK_ROLE = "hook"
HIDDEN = ("next_wakeup", "advance_to", "episode", "grade")
SPECS = {t["function"]["name"]: t["function"] for t in TOOL_SPECS}
TOOL_ORDER = list(SPECS)
MAX_CALLS_PER_TURN = 40          # scripts/run_episode.py ends a model's turn after 40 tool calls
TURN_OVER = "the turn has ended; this call was not run"    # what run_episode.py answers then
SETTING_KEYS = frozenset(DEFAULTS) | {"max_tool_calls"}
CLOCK_TOLERANCE_S = 1e-3
LOG_POLICY, LOG_TAG = "agent", "agentenv"
V2_WORLD = PRES.WORLD


def dumps(obj) -> str:
    """Compact JSON, as run_episode.py serialises a tool output for the model."""
    return json.dumps(obj, separators=(",", ":"))


_DAY = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def check_anchor(anchor_date: str | None, next_date: str | None) -> None:
    """Refuse a load's anchor_date or next_date that is not a date, typically a placeholder the run's seed did not fill
    (the task's first page then holds it too, so the run must stop before the agent is prompted), and a next_date
    that is not the day after anchor_date."""
    for name, value in (("anchor_date", anchor_date), ("next_date", next_date)):
        if value is None:
            continue
        try:
            ok = bool(_DAY.fullmatch(str(value))) and date.fromisoformat(str(value)) is not None
        except ValueError:
            ok = False
        if not ok:
            raise ValueError(f"{name} {value!r} is not a date (YYYY-MM-DD): a V2 task takes the run's date from the "
                             "run's seed, ptwc_date and ptwc_next_date (the day after), which also fill its first page; "
                             "pass them (docs/agentenv.md, \"The run's date\")")
    if next_date is not None and (anchor_date is None or
                                  date.fromisoformat(next_date) != date.fromisoformat(anchor_date) + timedelta(days=1)):
        raise ValueError(f"next_date {next_date!r} is not the day after anchor_date {anchor_date!r}")


def clock_iso(t: float | None) -> str | None:
    """Epoch seconds as RFC 3339 UTC, to the microsecond when the time has a fraction (the gateway clock's form)."""
    if t is None:
        return None
    dt = datetime.fromtimestamp(float(t), tz=UTC)
    return dt.isoformat(timespec="microseconds" if dt.microsecond else "seconds").replace("+00:00", "Z")


def parse_time(text: str) -> float:
    if not isinstance(text, str) or not text:
        raise ValueError(f"expected an RFC 3339 time, got {text!r}")
    dt = datetime.fromisoformat(text.strip().replace("Z", "+00:00").replace("z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError(f"{text!r} has no UTC offset")
    return dt.timestamp()


@environment_card(name=ENV)
class TsunamiSimEnv(AgentEnvEnvironment):
    def __init__(self, data_root: str | None = None, http_transport: httpx.AsyncBaseTransport | None = None,
                 labels_dir: str | None = None):
        """``data_root`` overrides where events are read from (tests use the synthetic fixture);
        ``http_transport`` is the transport the gateway clock is read through (tests mock it); ``labels_dir``: a
        simulated season's labels (``<episode id>.npz``; default $TSUNAMISIM_LABELS), which grade reads for the
        main score. They stay in the env's container: no agent tool reads them."""
        self.data_root = data_root
        self.labels_dir = labels_dir
        self.time_url: str | None = None
        self._http_transport = http_transport
        self.loaded = False
        self.app: FastMCP | None = None
        self._root_world: str | None = None
        self.reset()

    def create_app(self) -> FastMCP:
        app = self.mount(FastMCP(ENV, middleware=[DeskTools(self)]))
        for name, spec in SPECS.items():
            app.tool(_stub, name=name, description=spec["description"])
        self.app = app
        if self.world() == V2_WORLD:
            self._add_stand_by()
        return app

    def world(self) -> str:
        """The loaded episode's world; before a load, the data root's (v2t1 when every event of the root is a V2
        episode, else v1)."""
        if self.session is not None:
            return self.episode_world
        if self._root_world is None:
            try:
                ids = [e["event_id"] for e in D.load_events(paths.data_root(self.data_root))]
            except Exception:  # noqa: BLE001 - an unreadable root lists V1's tools; load reports the error
                ids = []
            self._root_world = V2_WORLD if ids and all(world_of(i) == V2_WORLD for i in ids) else "v1"
        return self._root_world

    def agent_specs(self) -> dict[str, dict]:
        """The agent tools in the order and words the agent sees them: core's twelve, or a V2 episode's eleven."""
        if self.world() != V2_WORLD:
            return SPECS
        specs = self.pres.tool_specs() if self.pres is not None else PRES.tool_specs()
        return {t["function"]["name"]: t["function"] for t in specs}

    def _add_stand_by(self) -> None:
        if self.app is not None and PRES.STAND_BY not in self._registered:
            spec = {t["function"]["name"]: t["function"] for t in PRES.tool_specs()}[PRES.STAND_BY]
            self.app.tool(_stub, name=PRES.STAND_BY, description=spec["description"])
            self._registered.add(PRES.STAND_BY)

    # ------------------------------------------------------------ extensions

    @extension(LOAD_URI, description="Load one event's episode: the session paged at origin + 3 min, on the frozen "
                                     "virtual clock. settings are tsunamisim_core session settings; an env plays "
                                     "one episode. anchor_date (YYYY-MM-DD, a V2 episode only) is the day its "
                                     "displayed origin falls on; default: today (UTC). next_date, when given, must "
                                     "be the day after anchor_date.")
    def load(self, event_id: str, settings: dict | None = None, anchor_date: str | None = None,
             next_date: str | None = None) -> dict:
        if self.loaded:
            raise ValueError("an episode was already loaded in this env: each episode needs a new deploy")
        if (anchor_date is not None or next_date is not None) and world_of(event_id) != V2_WORLD:
            raise ValueError("anchor_date is for a V2 episode; a real event keeps its own dates")
        check_anchor(anchor_date, next_date)
        settings = dict(settings or {})
        if unknown := sorted(set(settings) - SETTING_KEYS):
            raise ValueError(f"unknown session settings {unknown}; known: {sorted(SETTING_KEYS)}")
        try:
            s = Session(event_id, self.data_root, settings)
        except (KeyError, FileNotFoundError) as e:
            raise ValueError(f"unknown event {event_id!r}: {e}") from e
        self.reset()
        self.session, self.loaded = s, True
        self.episode_world = world_of(event_id)
        out = {"event_id": event_id, "virtual_time": clock_iso(s.now), "t_start_utc": clock_iso(s.t_start),
               "horizon_utc": clock_iso(s.horizon), "horizon_source": s.horizon_source, "n_zones": len(s.zones),
               "solution_source": s.comcat_source, "turn": s.turn}
        if self.episode_world == V2_WORLD:
            # the displayed origin falls on the anchor: the task's (the run's date from its seed, which also filled the
            # first page; or the day desk_tasks rendered it for), else today by the run's clock, so the event happens
            # on the day the agent's harness states
            anchor = anchor_date or datetime.now(UTC).date().isoformat()
            try:
                self.pres = PRES.Presenter(s, anchor)
            except ValueError as e:
                self.reset()
                self.loaded = False
                raise ValueError(f"anchor_date {anchor!r}: {e}") from e
            # the first page is the task's prompt (desk_tasks.steps renders it the same way, on the same anchor);
            # rendering it here starts the presentation's clock on the same page
            self.first_page = self.pres.digest(s, s.wakes[-1])
            self._add_stand_by()
            out |= {"world": V2_WORLD, "prompt_version": PROMPT_VERSIONS[V2_WORLD],
                    "present_version": PRES.PRESENT_VERSION, "anchor_date": anchor}
        return out

    @extension(CLOCK_URI, description="Follow the gateway's frozen virtual clock: it must read the session's time, and "
                                      "advance_to refuses to move the session to a time the clock is not at.")
    async def sync_time(self, env_get_time_url: str) -> dict:
        now = await self.gateway_time(env_get_time_url)
        out = {"env_get_time_url": env_get_time_url, "virtual_time": now}
        if self.session is not None:
            out["session_time"] = clock_iso(self.session.now)
            if abs(parse_time(now) - self.session.now) > CLOCK_TOLERANCE_S:
                raise ValueError(f"the gateway clock reads {now}, the session {out['session_time']}: arm the clock "
                                 "frozen at the session's time")
        self.time_url = env_get_time_url
        return out

    # ------------------------------------------------------------ hidden tools (hook role)

    @tool(hidden_by_default=True, description="The desk's next wake-up as {at_utc, reasons}, at_utc null when the "
                                              "next step ends the episode (end: horizon, turn_cap, or tool_cap when "
                                              "that end_turn is the tool budget's hard stop); advance_utc is "
                                              "the time advance_to must be called with, done whether the episode is "
                                              "over. Hook role only.")
    def next_wakeup(self) -> str:
        return dumps({k: v for k, v in self.next_step().items() if not k.startswith("_")})

    @tool(hidden_by_default=True, description="Close the agent's turn (with its reply text) and move the session to "
                                              "advance_utc from next_wakeup, which the gateway clock must read: "
                                              "returns {wake, message, done}, message being the wake digest that is "
                                              "the agent's next user message (null once the episode is over). On an "
                                              "episode that ended inside the turn (the tool cap, or tool time reaching "
                                              "the horizon) it takes next_wakeup's now_utc, moves nothing and only "
                                              "records the reply. Hook role only.")
    async def advance_to(self, virtual_time: str, reply: str | None = None) -> str:
        s = self._session()
        nxt = self.next_step()
        try:
            at = parse_time(virtual_time)
        except ValueError as e:
            raise ToolError(f"advance_to: {e}") from e
        if nxt["done"]:
            if abs(at - s.now) > CLOCK_TOLERANCE_S:
                raise ToolError(f"the episode is over ({s.end_reason}) at {nxt['now_utc']}: nothing to advance")
            if reply and s.turn not in self.replies:
                self.replies[s.turn] = [reply]
            return dumps({"wake": None, "message": None, "done": True, "end_reason": s.end_reason})
        want = nxt["_advance"]
        if abs(at - want) > CLOCK_TOLERANCE_S:
            raise ToolError(f"advance_to {virtual_time}: the desk's next step is at {nxt['advance_utc']}")
        if self.time_url is not None:
            now = await self.gateway_time()
            if abs(parse_time(now) - want) > CLOCK_TOLERANCE_S:
                raise ToolError(f"the gateway clock reads {now}, not {nxt['advance_utc']}: advance it first")
        if reply:
            self.replies.setdefault(s.turn, []).append(reply)
        closing = s.turn
        call_tool(s, "end_turn", {})
        carry = self._carry()
        if carry is not None:          # a V2 turn that ended without stand_by: the log says how, as run_episode's does
            self.end_flags[closing] = "forced_end_turn" if self.closed_by == "cap" else "implicit_end_turn"
        self.turn_closed, self.calls_this_turn, self.closed_by = False, 0, None
        if s.done:
            return dumps({"wake": None, "message": None, "done": True, "end_reason": s.end_reason})
        w = s.wakes[-1]
        if self.pres is None:
            message = w["digest"]
        else:
            page = self.pres.digest(s, w)
            message = page if carry is None else f"{carry}\n\n{page}"
        return dumps({"wake": {"turn": w["turn"], "t_utc": w["t_utc"], "virtual_time": clock_iso(w["t"]),
                               "reasons": w["reasons"]}, "message": message, "done": False, "end_reason": None})

    @tool(hidden_by_default=True, description="The episode log (tsunamisim-episode/1) so far, with the score once the "
                                              "episode is over. Hook role only.")
    def episode(self) -> str:
        s = self._session()
        extra = None
        if self.pres is not None:      # how the episode was shown to the agent, as run_episode.py records it
            events = paths.data_root(self.data_root) / "events.json"
            extra = {"harness": {"driver": "agentenv", "world": V2_WORLD, "prompt_version": PROMPT_VERSIONS[V2_WORLD],
                                 "events_sha256": hashlib.sha256(events.read_bytes()).hexdigest()
                                 if events.exists() else None,
                                 "max_calls_per_turn": MAX_CALLS_PER_TURN, "present": self.pres.record()}}
        return dumps(episode_log(s, LOG_POLICY, LOG_TAG, score=s.done, turn_notes=self.turn_notes(), extra=extra))

    @tool(hidden_by_default=True, description="The episode's grade once it is over: S_event, C, miss, fa, C_idle, the "
                                              "stratum and the reward. Hook role only.")
    def grade(self) -> str:
        s = self._session()
        if not s.done:
            raise ToolError("the episode is not over: run it to its end with advance_to first")
        try:
            return dumps(grade_session(s, self.labels_dir))
        except ValueError as e:
            raise ToolError(str(e)) from None

    def on_tool_call(self, context):
        """The hidden tools answer the hook role only, whatever the gateway shows to whom."""
        if context.tool in HIDDEN and context.role != HOOK_ROLE:
            return CallToolResult(isError=True, content=[TextContent(
                type="text", text=f"{context.tool} answers the {HOOK_ROLE!r} role only")])
        return None

    # ------------------------------------------------------------ data plane

    @reset_data
    def reset(self) -> None:
        self.session: Session | None = None
        self.turn_closed = False
        self.calls_this_turn = 0
        self.replies: dict[int, list[str]] = {}
        self.episode_world = "v1"
        self.pres: PRES.Presenter | None = None     # a V2 episode's presentation
        self.first_page: str | None = None
        self.closed_by: str | None = None            # why the turn closed: "stand_by" (end_turn) or "cap"
        self.end_flags: dict[int, str] = {}           # V2: turns that ended without stand_by (implicit or at the cap)
        if not hasattr(self, "_registered"):
            self._registered: set[str] = set()

    @get_data
    def get(self) -> list[DataPart]:
        s = self.session
        return [DataPart(data={"event_id": s.event_id if s else None, "loaded": self.loaded,
                               "done": bool(s and s.done), "end_reason": s.end_reason if s else None,
                               "turn": s.turn if s else None, "virtual_time": clock_iso(s.now) if s else None,
                               "n_tool_calls": len(s.calls) if s else 0, "n_products": len(s.products) if s else 0})]

    # ------------------------------------------------------------ the desk

    def call(self, name: str, args: dict) -> str:
        """One agent tool call: core's output as JSON text."""
        s = self.session
        if s is None:
            return dumps({"error": f"no_episode: load an event with {LOAD_URI} first"})
        if self.pres is not None:
            return self._call_v2(s, name, args)
        if self.turn_closed:
            return dumps({"error": TURN_OVER})
        if name == "end_turn":
            self.turn_closed = True
            return dumps({"error": f"the episode is over ({s.end_reason})"} if s.done else {"ended_turn": True})
        out = call_tool(s, name, args)
        self.calls_this_turn += 1
        if self.calls_this_turn >= MAX_CALLS_PER_TURN and not s.done:
            self.turn_closed = True
        return dumps(out)

    def _call_v2(self, s: Session, name: str, args: dict) -> str:
        """A V2 episode's call, as scripts/run_episode.py answers it: after stand_by (or once the episode is over)
        and past the 40-call limit, the console's messages; stand_by closes the turn (the hook moves the clock);
        every other name goes through the presentation layer, a name outside the 11 getting its console error."""
        p = self.pres
        if self.turn_closed or s.done:
            return dumps({"error": p.cap_error if self.closed_by == "cap" else p.after_stand_by})
        if PRES.NAMES.get(name) == "end_turn":
            self.turn_closed, self.closed_by = True, "stand_by"
            return dumps(dict(PRES.STOOD_BY))
        out, _ = p.call(s, name, args)
        self.calls_this_turn += 1
        if self.calls_this_turn >= MAX_CALLS_PER_TURN and not s.done:
            self.turn_closed, self.closed_by = True, "cap"
        return dumps(out)

    def _carry(self) -> str | None:
        """A V2 page's console note on how the last turn ended: none after stand_by, the limit's note after the 40th
        call, else (a reply with no stand_by) the implicit stand-by's."""
        if self.pres is None or self.closed_by == "stand_by":
            return None
        return self.pres.note_forced_end if self.closed_by == "cap" else self.pres.note_implicit_end

    def next_step(self) -> dict:
        """What ending the turn now does, without doing it (Session.end_turn's logic, read-only)."""
        s = self._session()
        out = {"now_utc": clock_iso(s.now), "turn": s.turn, "done": s.done, "end_reason": s.end_reason,
               "horizon_utc": clock_iso(s.horizon), "at_utc": None, "reasons": [], "end": None,
               "advance_utc": None, "_advance": None}
        if s.done:
            pass
        elif len(s.calls) + 1 >= s.tool_hard_stop:      # this end_turn is the hard stop (tools.call_tool)
            out.update(end="tool_cap", _advance=s.now)
        elif s.turn >= s.settings["max_turns"]:
            out.update(end="turn_cap", _advance=s.now)
        else:
            w, reasons = s._next_wake()
            if w >= s.horizon:
                out.update(end="horizon", _advance=s.horizon)
            else:
                out.update(at_utc=clock_iso(w), reasons=reasons, _advance=w)
        out["advance_utc"] = clock_iso(out["_advance"])
        return out

    def turn_notes(self) -> dict:
        notes = {turn: {"text": texts} for turn, texts in self.replies.items()}
        for turn, flag in self.end_flags.items():
            notes.setdefault(turn, {"text": []})[flag] = True
        return notes

    async def gateway_time(self, url: str | None = None) -> str:
        async with httpx.AsyncClient(transport=self._http_transport) as http:
            response = await http.get(url or self.time_url, timeout=10)
            response.raise_for_status()
        return response.json()["virtual_time"]

    def _session(self) -> Session:
        if self.session is None:
            raise ToolError(f"no episode loaded: load an event with {LOAD_URI} first")
        return self.session


def _stub() -> str:
    raise RuntimeError("the desk's tools are answered by its middleware")


class DeskTools(Middleware):
    """Hands every agent-tool call to the Session with the arguments as sent, so a malformed call gets core's own
    answer rather than a schema error; lists the agent tools in core's order with core's descriptions and input
    schemas (a V2 episode: the presentation's eleven, in its order and words), then the hidden ones."""

    def __init__(self, env: TsunamiSimEnv):
        self.env = env

    async def on_call_tool(self, context, call_next):
        name = context.message.name
        if name not in SPECS and name != PRES.STAND_BY:
            return await call_next(context)
        out = self.env.call(name, dict(context.message.arguments or {}))
        return ToolResult(content=[TextContent(type="text", text=out)], structured_content={"result": out})

    async def on_list_tools(self, context, call_next):
        tools = {t.name: t for t in await call_next(context)}
        listed = [tools[n].model_copy(update={"description": s["description"], "parameters": s["parameters"]})
                  for n, s in self.env.agent_specs().items() if n in tools]
        return listed + [tools[n] for n in HIDDEN if n in tools]


def main() -> None:
    TsunamiSimEnv(os.environ.get("TSUNAMISIM_DATA")).create_app().run(
        transport="http", host=os.environ.get("MCP_HOST", "0.0.0.0"), port=int(os.environ.get("MCP_PORT", "18765")),
        show_banner=False)


if __name__ == "__main__":
    main()
