"""Parity: a tsunamisim_core reference policy played through the env, with a shadow Session in process in lockstep.

Every tool call the policy makes goes to ``send(name, args)`` (the env, which answers with its output text) and is
played on the shadow Session with tools.call_tool too; the two outputs must match byte for byte (the shadow's
serialised as the env serialises it), and the policy acts on the env's answer. The policies read the session's state
(levels in effect, the clock, zones and gauges) from the shadow, which the matching outputs keep equal to the env's.
R0, R1, R2 and R3 play through tools; R5 and the clairvoyant schedule products no tool can, so they don't."""

from __future__ import annotations

import json
from collections.abc import Callable
from unittest import mock

from tsunamisim_core import references
from tsunamisim_core.session import Session
from tsunamisim_core.tools import call_tool

from .server import dumps

PLAYABLE = ("R0", "R1", "R2", "R3")


class Shadow:
    def __init__(self, session: Session, send: Callable[[str, dict], str]):
        self.session, self.send = session, send
        self.calls = 0
        self.problems: list[str] = []

    def call(self, s: Session, name: str, args: dict | None = None) -> dict:
        if s is not self.session:
            raise RuntimeError("a policy called a tool on a session other than the shadow")
        args = dict(args or {})
        got = self.send(name, args)
        want = dumps(call_tool(s, name, args))
        self.calls += 1
        if got != want:
            self.problems.append(f"turn {s.turn} {name}({json.dumps(args)[:200]}): env {got[:300]!r} != "
                                 f"session {want[:300]!r}")
        return json.loads(got)

    def act(self, policy: references.Policy, wake: dict) -> None:
        """One turn of ``policy``, its calls through the env and on the shadow."""
        with mock.patch.object(references, "call_tool", self.call):
            policy.act(self.session, wake)


def make_policy(name: str) -> references.Policy:
    if name not in PLAYABLE:
        raise ValueError(f"{name!r} can't be played through tools; choose from {PLAYABLE}")
    return references.make_policy(name)
