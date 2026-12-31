"""Run TsunamiSimEnv episodes in process: a reference policy (R0, R1, R2, R3, R5, clairvoyant) or any OpenAI-compatible
chat-completions model with tool calling drives tsunamisim_core.session.Session over a list of events.

Writes runs/<run>/episodes/<event_id>.<tag>.json (the episode log, written atomically) and appends one line per
episode to runs/<run>/results.jsonl (under a file lock, so several threads or processes can share a run). With
--resume, events that already have a finished row for the same tag (no error) are skipped. Full notes: docs/runner.md.

Model API: a small standard-library client for POST <base-url>/chat/completions (no SDK needed). HTTP 408/409/425/429/
5xx and network errors are retried with exponential backoff (honouring Retry-After); an optional parameter the endpoint
rejects with a 400 (reasoning_effort, max_completion_tokens, temperature) fails the episode at its first call, or with
--drop-unsupported-params is dropped, recorded in the log and warned about. Usage per episode: tokens in/out/reasoning/
cached, model calls, retries, API seconds and, when the proxy sends x-litellm-response-cost, the cost in USD.

Credentials are read in process and never printed or logged: the key from $TSUNAMI_API_KEY, else from AWS SSM
(--ssm-param with --aws-profile / --aws-region). A local server (--base-url http://localhost...) needs no key. Every
error text that reaches a log or the terminal goes through redact(), which removes the key and anything key-shaped.

Context policy (deterministic, runner-4): the context is trimmed when the 1st, 4th, 7th, ... turn starts (every 3
turns) and only grows in between. At a trim it is the system prompt plus the messages of the last 6 turns, where tool
outputs from before the last 2 turns that are longer than 600 characters become a one-line stub (call the tool again for
current data), except an accepted product's output, which is never cleared; each older turn is reduced to its wake-up
digest and one harness line with the products issued in it and the model's last note (300 chars). Between trims the
newer turns follow in full, so the prompt's prefix stays the same and is read from the provider's cache. Runner-3
trimmed at every turn (TRIM_EVERY 1). Anthropic models get prompt-caching marks (--cache-control). A reply with no tool call ends the turn
(noted in the next wake-up message); --nudges N first asks the model to continue N times. Caps: 120 turns per episode
and a tool budget of 1000 calls, past which only issue_product runs, with a hard stop (end reason tool_cap) at 5000
calls, out of reach under the turn caps (the session enforces all three), and exactly 40 tool calls per turn (later calls in the same reply are not run,
then the turn is ended for the model).

No internet for the model: the only tools in a request are the desk's twelve (tsunamisim_core.tools.TOOL_SPECS), every
tool call is answered by tsunamisim_core.tools.call_tool on the in-process Session, and the only network traffic is the
HTTP client's requests to --base-url. The runner adds no web search, fetch or code tool, and sends no provider tool
option (only `tools`, `tool_choice: auto` and the optional reasoning_effort, temperature, max_completion_tokens).

V2 seasons (docs/v2/oracle.md, "Scoring model runs"): --data-root runs/v2/seasons/<season>/root plays a season's
episodes, which get the V2 Tier-1 prompt p6-v2t1 (--world auto); the oracle and the manifest live outside the data
root, so no tool can read them. The agent must believe a V2 event is real (maintainer decision 2026-12-21): everything
it sees passes through tsunamisim_v2.present (11 tools with stand_by for end_turn, dates moved to 2027-2028, page
messages without turn or budget counters, console messages for the caps); the Session, the scorer and the log stay in
internal time. --anchor-date D puts the displayed origin on day D instead (as the AgentEnv server shows an episode,
on the run's date). --awareness-probe asks the agent after the episode whether the event was real or a drill (no
tools) and records the answer. Score the logs by regret with scripts/v2_season_report.py score-logs.

Examples:
  python scripts/run_episode.py --policy R3 --split dev --run refs
  TSUNAMI_API_KEY=... python scripts/run_episode.py --model gpt-6.1-terra --base-url https://proxy/v1 \\
      --events 2021-07-29-chignik --run pilot --reasoning-effort high
  TSUNAMI_API_KEY=... python scripts/run_episode.py --list-models --base-url https://proxy/v1
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import http.client
import json
import os
import random
import re
import signal
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import MappingProxyType

try:  # POSIX file locks for results.jsonl (several processes may append to one run)
    import fcntl
except ImportError:  # pragma: no cover - Windows: the in-process lock still serialises threads
    fcntl = None

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tsunamisim_core import data as D
from tsunamisim_core import paths
from tsunamisim_core.logs import episode_log, result_row, shown_bytes, shown_path, shown_side, tool_text, write_log
from tsunamisim_core.prompt import PROMPT_VERSIONS, WORLDS, system_prompt, world_of
from tsunamisim_core.references import POLICIES, make_policy, run_policy
from tsunamisim_core.scoring import skill
from tsunamisim_core.session import Session
from tsunamisim_core.tools import call_tool, tool_specs
from tsunamisim_v2 import present as PRES

HARNESS_VERSION = "runner-4"    # 4: the context is trimmed every TRIM_EVERY turns and grows in between; an accepted
#                                 product's output is never cleared. 3: a v3s1 log keeps every seismic desk answer as
#                                 the agent received it (shown)
USER_AGENT = "TsunamiSimEnv-build/0.1 (+https://github.com/earakely-scale/agentenv-tsunamisim-plugin)"
KEEP_TURNS = 6
FULL_TURNS = 2
STUB_CHARS = 600
TRIM_EVERY = 3  # runner-4 (2026-12-31): trimmed when turn 1, 4, 7, ... starts; runner-3 trimmed at every turn (1)
MAX_CALLS_PER_TURN = 40
MAX_NUDGES = 0  # default --nudges: a reply with no tool call ends the turn (docs/desk-v1.md)
NOTE_CHARS = 2000
SUMMARY_NOTE_CHARS = 300
RETRY_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524, 529})
# A 400 that is retried anyway: the proxy sometimes routes a call to a deployment that refuses a parameter the
# model's main deployment takes (seen December 2026: "Function tools with reasoning_effort are not supported for
# gpt-6.1-terra in /v1/chat/completions"). The same request succeeds on the next attempt.
TRANSIENT_400_MARKERS = ("Function tools with reasoning_effort are not supported",)
OPTIONAL_PARAMS = ("reasoning_effort", "max_completion_tokens", "temperature")
# Provider fields some models need back on later calls (Claude thinking blocks, Gemini thought signatures).
ECHO_FIELDS = ("reasoning_content", "thinking_blocks", "provider_specific_fields")
COST_HEADER = "x-litellm-response-cost"
FINISHED = ("horizon", "turn_cap", "tool_cap")
DEFAULT_REFS = ROOT / "runs" / "refs-v1c" / "results.jsonl"    # current references (docs/runner.md)

NUDGE = ("[harness] Your reply had no tool call. Continue working with the tools, or call end_turn to end this turn "
         "(the clock then jumps to the next wake-up).")
NOTE_IMPLICIT_END = "[harness] Your previous reply had no tool call, which ended that turn."
NOTE_FORCED_END = f"[harness] Your previous turn was ended for you after {MAX_CALLS_PER_TURN} tool calls."

_LOCK = threading.Lock()
STOP = threading.Event()  # set by the first SIGINT/SIGTERM: running episodes stop at their next model call
# Set by SIGUSR1, the budget stop (scripts/v3_model_round.py, past an episode's cap): from its next model call on, every
# running episode calls the agent no more; the day runs out with the products the agent issued, and the episode ends
# as a finished one (horizon, or one of the session's caps) and is scored as it stood. The log says so (harness
# budget_stop: the turn and the model calls made).
BUDGET = threading.Event()


class Interrupted(RuntimeError):
    pass


def _on_signal(signum, frame):
    if STOP.is_set():
        raise KeyboardInterrupt
    STOP.set()
    print("stopping: each running episode ends after its current model call and is written with error 'interrupted' "
          "(--resume re-runs it); episodes not started are skipped. Signal again to abort at once.", file=sys.stderr,
          flush=True)


def _on_budget(signum, frame):
    if not BUDGET.is_set():
        BUDGET.set()
        print("budget stop: the agent is not called again; each running episode runs out its day with the products "
              "it issued and is scored as it stood", file=sys.stderr, flush=True)


# ---------------------------------------------------------------- secrets (never printed)

_SECRETS: list[str] = []
_RE_SK = re.compile(r"sk-[A-Za-z0-9_\-.]{3,}")
_RE_BEARER = re.compile(r"(?i)(bearer\s+)\S+")
_RE_KV = re.compile(r"(?i)((?:api[_-]?key|authorization|x-api-key|token)\"?'?\s*[:=]\s*\"?'?)[^\"'\s,}]{4,}")


def register_secret(value: str | None) -> None:
    if value and len(value) >= 8 and value not in _SECRETS:
        _SECRETS.append(value)


def redact(text) -> str:
    """Remove registered secrets and anything key-shaped (sk-..., Bearer ..., api_key=...) from a message."""
    t = str(text)
    for sec in _SECRETS:
        t = t.replace(sec, "***")
    t = _RE_SK.sub("sk-***", t)
    t = _RE_BEARER.sub(r"\1***", t)
    return _RE_KV.sub(r"\1***", t)


def api_key(a) -> str:
    key = _api_key(a)
    register_secret(key)
    return key


def _api_key(a) -> str:
    if os.environ.get("TSUNAMI_API_KEY"):
        return os.environ["TSUNAMI_API_KEY"].strip()
    if not a.ssm_param:
        if a.base_url and ("localhost" in a.base_url or "127.0.0.1" in a.base_url):
            return "EMPTY"
        raise SystemExit("set TSUNAMI_API_KEY or --ssm-param (with --aws-profile/--aws-region)")
    region = a.aws_region or "us-west-2"
    try:
        import boto3  # optional
        sess = boto3.Session(profile_name=a.aws_profile, region_name=region) if a.aws_profile else \
            boto3.Session(region_name=region)
        return sess.client("ssm").get_parameter(Name=a.ssm_param, WithDecryption=True)["Parameter"]["Value"]
    except ImportError:
        pass
    except Exception:  # noqa: BLE001 - boto errors can carry request details; say only that it failed
        raise SystemExit("could not read the API key from SSM (check the parameter, profile and region)") from None
    cmd = ["aws", "ssm", "get-parameter", "--name", a.ssm_param, "--with-decryption", "--query", "Parameter.Value",
           "--output", "text", "--region", region] + (["--profile", a.aws_profile] if a.aws_profile else [])
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if r.returncode != 0 or not r.stdout.strip():
        raise SystemExit("could not read the API key from SSM (check the parameter, profile and region)")
    return r.stdout.strip()


# ---------------------------------------------------------------- the HTTP client (standard library)

class APIError(RuntimeError):
    """An API failure. The message is redacted at construction, so str(e) is always safe to log."""

    def __init__(self, status: int | None, message: str, retryable: bool, retry_after: float | None = None):
        self.status = status
        self.retryable = retryable
        self.retry_after = retry_after
        self.detail = redact(message)[:2000]
        super().__init__(redact(f"HTTP {status}: {message}" if status else message)[:500])


def _error_message(body: str) -> str:
    try:
        j = json.loads(body)
    except ValueError:
        return body.strip()[:2000]
    e = j.get("error", j) if isinstance(j, dict) else j
    if isinstance(e, dict):
        return str(e.get("message") or e.get("detail") or e)[:2000]
    return str(e)[:2000]


def _retry_after(headers: dict) -> float | None:
    v = headers.get("retry-after")
    try:
        return max(0.0, float(v)) if v is not None else None
    except ValueError:
        return None


class ChatClient:
    """POST/GET against an OpenAI-compatible endpoint with retries. Thread-safe (no shared connection state)."""

    def __init__(self, base_url: str, key: str | None, *, timeout: float = 600.0, retries: int = 8,
                 backoff_max: float = 60.0, sleep=time.sleep, opener=None):
        self.base = base_url.rstrip("/")
        self._key = key
        register_secret(key)
        self.timeout = timeout
        self.retries = retries
        self.backoff_max = backoff_max
        self.sleep = sleep
        self._open = opener or urllib.request.urlopen

    def __repr__(self) -> str:  # never the key
        return f"ChatClient({self.base!r})"

    def _once(self, method: str, path: str, payload: dict | None) -> tuple[dict, dict]:
        data = None if payload is None else json.dumps(payload).encode()
        headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        if self._key and self._key != "EMPTY":
            headers["Authorization"] = "Bearer " + self._key
        req = urllib.request.Request(self.base + path, data=data, headers=headers, method=method)
        try:
            with self._open(req, timeout=self.timeout) as r:
                status = getattr(r, "status", 200)
                hdrs = {k.lower(): v for k, v in r.headers.items()}
                body = r.read()
        except urllib.error.HTTPError as e:
            try:
                text = e.read()[:20000].decode("utf-8", "replace")
            except Exception:  # noqa: BLE001
                text = ""
            hdrs = {k.lower(): v for k, v in (e.headers.items() if e.headers else [])}
            msg = _error_message(text) or str(e.reason or "")
            retry = e.code in RETRY_STATUS or (e.code == 400 and any(m in msg for m in TRANSIENT_400_MARKERS))
            raise APIError(e.code, msg, retry, _retry_after(hdrs)) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException, OSError) as e:
            raise APIError(None, f"{type(e).__name__}: {getattr(e, 'reason', e)}", True) from None
        try:
            return json.loads(body), hdrs
        except ValueError:
            raise APIError(status, "the response is not JSON", True) from None

    def call(self, method: str, path: str, payload: dict | None = None, stats: dict | None = None):
        attempt = 0
        while True:
            try:
                return self._once(method, path, payload)
            except APIError as e:
                if not e.retryable or attempt >= self.retries:
                    raise
                delay = min(self.backoff_max, 2.0 ** attempt) * random.uniform(0.75, 1.25)
                if e.retry_after is not None:
                    delay = min(max(delay, e.retry_after), 2 * self.backoff_max)
                if stats is not None:
                    stats["retries"] = stats.get("retries", 0) + 1
                    key = str(e.status or "network")
                    rs = stats.setdefault("retry_status", {})
                    rs[key] = rs.get(key, 0) + 1
                self.sleep(delay)
                attempt += 1

    def list_models(self) -> list[str]:
        body, _ = self.call("GET", "/models")
        return sorted(str(m.get("id")) for m in body.get("data", []) if isinstance(m, dict) and m.get("id"))


# ---------------------------------------------------------------- the model driver

def new_usage() -> dict:
    return {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "cached_tokens": 0,
            "cache_write_tokens": 0, "calls": 0,
            "cost_usd": None, "api_s": 0.0, "retries": 0, "api_errors": 0, "finish_reasons": {},
            "max_prompt_tokens": 0}


def _text(content) -> str:
    """Message content as text (some providers return a list of parts)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content)


def _stub(m: dict, turn: int, present=None) -> dict:
    """A tool message whose output is older than FULL_TURNS turns: long outputs become a short pointer, except an
    accepted product's output (``_product``), which stays as it was sent."""
    if len(m["content"]) <= STUB_CHARS or m.get("_product"):
        return {"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]}
    name = m.get("_name", "tool")
    if present is not None:
        return {"role": "tool", "tool_call_id": m["tool_call_id"], "content": json.dumps(present.stub(name))}
    return {"role": "tool", "tool_call_id": m["tool_call_id"],
            "content": json.dumps({"omitted": f"{name} output from turn {turn} ({len(m['content'])} chars) dropped "
                                              "from the context to save space; call the tool again for current data"})}


def trim_point(n_turns: int, every: int | None = None) -> int:
    """The number of turns the context had at its last trim: trims happen when turn 1, 1 + every, 1 + 2 every, ...
    starts (every: TRIM_EVERY when None; 1 trims at every turn, runner-3)."""
    every = TRIM_EVERY if every is None else every
    return n_turns - (n_turns - 1) % every if n_turns > 0 else 0


def n_summarised(n_turns: int, keep: int = KEEP_TURNS, every: int | None = None) -> int:
    """How many turns the context of `n_turns` turns shows as summaries (its cache mark sits after the last one)."""
    return max(0, trim_point(n_turns, every) - keep)


def context(system: str, turns: list[dict], keep: int = KEEP_TURNS, full: int = FULL_TURNS,
            present=None, every: int | None = None) -> list[dict]:
    """The context at the last trim (``trim_point``), then every later turn's messages in full, so that between trims
    a request only adds messages to the previous one. At a trim: system prompt; turns older than `keep` reduced to
    their digest + one harness summary line; the last `keep` turns with every message, where tool outputs older than
    the last `full` turns are cut to a stub if long (not an accepted product's). `present` (a V2 episode's
    tsunamisim_v2.present.Presenter): an older turn is its page message with the console's log of the products issued
    (user) and the agent's own last note (assistant), and the stub is a console line. `every` (TRIM_EVERY when None) 1
    is runner-3's policy."""
    n0 = trim_point(len(turns), every)
    msgs = _trimmed(system, turns[:n0], keep, full, present)
    for t in turns[n0:]:
        for m in t["messages"]:
            msgs.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]}
                        if m["role"] == "tool" else m)
    return msgs


def _trimmed(system: str, turns: list[dict], keep: int, full: int, present) -> list[dict]:
    msgs = [{"role": "system", "content": system}]
    old = turns[:-keep] if len(turns) > keep else []
    for t in old:
        if present is not None:
            user, note = present.old_page(t, SUMMARY_NOTE_CHARS)
            msgs += [{"role": "user", "content": user}, {"role": "assistant", "content": note}]
            continue
        msgs.append({"role": "user", "content": t["digest"]})
        if t["products"]:
            acts = "; ".join(f"at {p['issued_utc']} set {json.dumps(p['levels_set'], sort_keys=True)}"
                             for p in t["products"])
            txt = f"[Turn {t['turn']}, summarised by the harness] Products I issued: {acts}."
        else:
            txt = f"[Turn {t['turn']}, summarised by the harness] I issued no product this turn."
        last = " ".join((t.get("last_text") or "").split())
        if last:
            cut = last if len(last) <= SUMMARY_NOTE_CHARS else last[:SUMMARY_NOTE_CHARS] + " [...]"
            txt += f" My last note: {cut}"
        msgs.append({"role": "assistant", "content": txt})
    recent = turns[-keep:]
    for i, t in enumerate(recent):
        stub = i < len(recent) - full
        for m in t["messages"]:
            if m["role"] == "tool":
                msgs.append(_stub(m, t["turn"], present) if stub else
                            {"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
            else:
                msgs.append(m)
    return msgs


def with_cache_marks(msgs: list[dict], idxs) -> list[dict]:
    """Anthropic prompt caching through LiteLLM: put cache_control on the text of the messages at `idxs` (string
    content only; messages are copied, never changed in place)."""
    out = list(msgs)
    for i in sorted({i % len(msgs) for i in idxs}) if msgs else []:
        m = out[i]
        if isinstance(m.get("content"), str) and m["content"]:
            out[i] = {**m, "content": [{"type": "text", "text": m["content"], "cache_control": {"type": "ephemeral"}}]}
    return out


def wants_cache_marks(mode: str, model: str) -> bool:
    if mode == "on":
        return True
    if mode == "off":
        return False
    return any(k in model.lower() for k in ("claude", "anthropic"))


def strip_echo(msgs: list[dict]) -> list[dict]:
    out = []
    for m in msgs:
        if m.get("role") == "assistant" and any(k in m for k in ECHO_FIELDS):
            m = {k: v for k, v in m.items() if k not in ECHO_FIELDS}
        if m.get("role") == "assistant" and m.get("tool_calls"):
            m = {**m, "tool_calls": [{k: v for k, v in tc.items() if k != "provider_specific_fields"}
                                     for tc in m["tool_calls"]]}
        out.append(m)
    return out


def _plain(x):
    """An SDK response object (pydantic model or namespace) as plain dicts and lists."""
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if hasattr(x, "model_dump"):
        return x.model_dump()
    if hasattr(x, "__dict__"):
        return {k: _plain(v) for k, v in vars(x).items()}
    return x


class ModelDriver:
    """Drives a Session with a chat-completions model. `client` is a ChatClient (default) or anything with
    `.call(method, path, payload, stats) -> (body, headers)`, or an OpenAI-SDK-style client
    (`.chat.completions.create(**payload)`)."""

    # class defaults (immutable; instances rebind them) so a driver built without __init__ still works
    params = MappingProxyType({})
    sent_params = MappingProxyType({})
    echo = True
    drop_unsupported = False
    dropped: tuple = ()
    nudges = MAX_NUDGES
    cache_marks = False
    awareness_probe = False
    _plock = threading.Lock()

    def __init__(self, a, client: ChatClient | None = None):
        self.a = a
        self.client = client or ChatClient(a.base_url, api_key(a), timeout=a.timeout, retries=a.retries)
        self.tools = tool_specs()
        self.params: dict = {}
        if a.reasoning_effort:
            self.params["reasoning_effort"] = a.reasoning_effort
        if a.temperature is not None:
            self.params["temperature"] = a.temperature
        if a.max_completion_tokens:
            self.params["max_completion_tokens"] = a.max_completion_tokens
        self.sent_params = dict(self.params)
        self.echo = not getattr(a, "no_echo", False)
        self.drop_unsupported = bool(getattr(a, "drop_unsupported_params", False))
        self.nudges = int(getattr(a, "nudges", MAX_NUDGES) or 0)
        self.cache_marks = wants_cache_marks(getattr(a, "cache_control", "auto") or "auto", a.model)
        self.awareness_probe = bool(getattr(a, "awareness_probe", False))
        self.dropped = ()
        self._plock = threading.Lock()

    def _rejected(self, e: APIError) -> bool:
        """Drop an optional parameter (or provider-field echo) that a 400 names. True if anything was dropped."""
        if e.status not in (400, 422):
            return False
        msg = e.detail.lower()
        with self._plock:
            for p in list(self.params) if self.drop_unsupported else []:
                if p in msg or p.replace("_", " ") in msg:
                    self.params = {k: v for k, v in self.params.items() if k != p}
                    self.dropped = (*self.dropped, p)
                    print(f"WARNING: the endpoint rejected {p}; continuing without it ({e})", file=sys.stderr)
                    return True
            if self.echo and any(f in msg for f in ECHO_FIELDS):
                self.echo = False
                self.dropped = (*self.dropped, "echo_provider_fields")
                print(f"WARNING: the endpoint rejected echoed provider fields; not sending them ({e})", file=sys.stderr)
                return True
        return False

    @staticmethod
    def _account(body: dict, hdrs: dict, usage: dict) -> None:
        u = body.get("usage") or {}
        pt = int(u.get("prompt_tokens") or 0)
        usage["prompt_tokens"] += pt
        usage["completion_tokens"] += int(u.get("completion_tokens") or 0)
        usage["max_prompt_tokens"] = max(usage["max_prompt_tokens"], pt)
        det = u.get("completion_tokens_details") or {}
        usage["reasoning_tokens"] += int(det.get("reasoning_tokens") or 0)
        pdet = u.get("prompt_tokens_details") or {}
        usage["cached_tokens"] += int(pdet.get("cached_tokens") or u.get("cache_read_input_tokens") or 0)
        usage["cache_write_tokens"] += int(u.get("cache_creation_input_tokens") or pdet.get("cache_creation_tokens")
                                           or pdet.get("cache_write_tokens") or 0)
        usage["calls"] += 1
        cost = hdrs.get(COST_HEADER)
        if cost not in (None, "", "None"):
            try:
                usage["cost_usd"] = round((usage["cost_usd"] or 0.0) + float(cost), 6)
            except ValueError:
                pass

    def _post(self, payload: dict, usage: dict) -> tuple[dict, dict]:
        if hasattr(self.client, "call"):
            return self.client.call("POST", "/chat/completions", payload, usage)
        return _plain(self.client.chat.completions.create(**payload)), {}

    def chat(self, msgs: list[dict], usage: dict, marks=(), tools: list[dict] | None = None,
             tool_choice: str = "auto") -> tuple[dict, str | None]:
        """One model call. `tools`: the episode's tool list (default: the driver's, V1's twelve); an empty list sends
        a plain chat call with no tools."""
        specs = self.tools if tools is None else tools
        for _ in range(len(OPTIONAL_PARAMS) + 2):
            with self._plock:
                params, echo = dict(self.params), self.echo
            send = msgs if echo else strip_echo(msgs)
            if self.cache_marks and marks:
                send = with_cache_marks(send, marks)
            offer = {"tools": specs, "tool_choice": tool_choice} if specs else {}   # none: a plain chat call
            payload = {"model": self.a.model, "messages": send, **offer, **params}
            t0 = time.time()
            try:
                body, hdrs = self._post(payload, usage)
            except APIError as e:
                usage["api_errors"] += 1
                if self._rejected(e):
                    continue
                raise
            finally:
                usage["api_s"] = round(usage["api_s"] + time.time() - t0, 2)
            self._account(body, hdrs, usage)
            choices = body.get("choices") or []
            if not choices:
                raise APIError(None, "the response has no choices", False)
            fr = choices[0].get("finish_reason")
            usage["finish_reasons"][str(fr)] = usage["finish_reasons"].get(str(fr), 0) + 1
            return choices[0].get("message") or {}, fr
        raise APIError(400, "the endpoint rejected the request even without the optional parameters", False)

    @staticmethod
    def _assistant(msg: dict, text: str, tcs: list[dict]) -> dict:
        am: dict = {"role": "assistant", "content": text if text else (None if tcs else "[empty reply]")}
        if tcs:
            am["tool_calls"] = tcs
        for k in ECHO_FIELDS:
            if msg.get(k):
                am[k] = msg[k]
        return am

    @staticmethod
    def _tool_calls(msg: dict, seen: set, turn: int, step: int) -> list[dict]:
        out = []
        for i, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function") or {}
            args = fn.get("arguments")
            if not isinstance(args, str):
                args = json.dumps(args if args is not None else {})
            tid = tc.get("id") or f"call_t{turn}_s{step}_{i}"
            if tid in seen:  # some providers reuse ids; tool results must map one-to-one
                tid = f"{tid}_t{turn}_s{step}_{i}"
            seen.add(tid)
            row = {"id": tid, "type": "function", "function": {"name": fn.get("name") or "", "arguments": args or "{}"}}
            if tc.get("provider_specific_fields"):
                row["provider_specific_fields"] = tc["provider_specific_fields"]
            out.append(row)
        return out

    def run(self, s: Session, record: dict | None = None) -> tuple[dict, dict, str | None]:
        """Play the episode. A V2 episode (world v2t1) is played through tsunamisim_v2.present: the agent sees its 11
        tools, shifted dates and console words, while `s` runs in internal time. `record`, if given, receives the
        presentation's record (`present`) and, with --awareness-probe, the probe's (`awareness_probe`)."""
        world = episode_world(self.a, s.event_id)
        desk_names: frozenset = frozenset()
        if world == "v3s1":
            from tsunamisim_v3 import present as P3
            from tsunamisim_v3.seismic import desk as DK
            pres = P3.Presenter(s, seismic_desk(self.a, s), getattr(self.a, "anchor_date", None))
            desk_names = frozenset(DK.TOOLS)
        else:
            pres = PRES.Presenter(s, getattr(self.a, "anchor_date", None)) if world == PRES.WORLD else None
        shown: dict[int, str] = {}       # the exact text the agent received for each desk call, by index in s.calls
        system = system_prompt(s.zones, s.settings, MAX_CALLS_PER_TURN, context_note=True, world=world)
        tools = None
        if pres is not None:
            system, tools = pres.text(system), pres.tool_specs()
        turns: list[dict] = []
        notes: dict[int, dict] = {}
        usage = new_usage()
        seen: set = set()
        carry = None
        error = None
        try:
            while not s.done:
                w = s.wakes[-1]
                digest = w["digest"] if pres is None else pres.digest(s, w)
                first = digest if carry is None else f"{carry}\n\n{digest}"
                carry = None
                cur = {"turn": w["turn"], "digest": digest, "products": [], "last_text": "",
                       "messages": [{"role": "user", "content": first}]}
                if pres is not None:
                    cur["t_utc"] = pres.page_utc
                turns.append(cur)
                note = notes.setdefault(w["turn"], {"text": []})
                n_calls = nudges = step = 0
                ended = False
                while not ended and not s.done:
                    if STOP.is_set():
                        raise Interrupted("interrupted by signal; the episode stopped early")
                    if BUDGET.is_set():
                        if record is not None:
                            record["budget_stop"] = {"turn": w["turn"], "model_calls": usage["calls"]}
                        note["budget_stop"] = True
                        run_out(s)
                        break
                    step += 1
                    msgs = context(system, turns, present=pres)
                    n_old = n_summarised(len(turns))
                    msg, fr = self.chat(msgs, usage, marks=(0, 2 * n_old, -1), tools=tools)
                    text = _text(msg.get("content")).strip()
                    tcs = self._tool_calls(msg, seen, w["turn"], step)
                    cur["messages"].append(self._assistant(msg, text, tcs))
                    if text:
                        note["text"].append(text[:NOTE_CHARS])
                        cur["last_text"] = text
                    if fr == "length":
                        note["length_stops"] = note.get("length_stops", 0) + 1
                    if not tcs:
                        if nudges < self.nudges:
                            nudges += 1
                            note["nudges"] = nudges
                            cur["messages"].append({"role": "user", "content": NUDGE if pres is None else pres.nudge})
                            continue
                        note["implicit_end_turn"] = True
                        call_tool(s, "end_turn", {})
                        carry = NOTE_IMPLICIT_END if pres is None else pres.note_implicit_end
                        break
                    for tc in tcs:
                        kept = None
                        if ended or s.done:
                            out = {"error": "the turn has ended; this call was not run" if pres is None else
                                   pres.after_stand_by}
                        elif n_calls >= MAX_CALLS_PER_TURN:
                            out = {"error": f"the per-turn cap of {MAX_CALLS_PER_TURN} tool calls is reached; this "
                                            "call was not run and the turn will be ended" if pres is None else
                                   pres.cap_error}
                        else:
                            name = tc["function"]["name"]
                            before = len(s.calls)
                            if pres is None:
                                out, ran = call_tool(s, name, tc["function"]["arguments"]), name
                            else:
                                out, ran = pres.call(s, name, tc["function"]["arguments"])
                            if name in desk_names and len(s.calls) > before:
                                kept = len(s.calls) - 1
                            n_calls += 1
                            if ran == "end_turn":
                                ended = True
                                out = {"ended_turn": True} if pres is None else dict(PRES.STOOD_BY)
                            elif out.get("accepted"):
                                cur["products"].append(out)
                        content = tool_text(out)
                        if kept is not None:
                            shown[kept] = content            # the very string sent, in the shown clock, uncut
                        tm = {"role": "tool", "tool_call_id": tc["id"], "_name": tc["function"]["name"], "content": content}
                        if out.get("accepted"):
                            tm["_product"] = True            # never cleared from the context
                        cur["messages"].append(tm)
                    if not ended and not s.done and n_calls >= MAX_CALLS_PER_TURN:
                        note["forced_end_turn"] = True
                        call_tool(s, "end_turn", {})
                        carry = NOTE_FORCED_END if pres is None else pres.note_forced_end
                        ended = True
                if getattr(self.a, "progress", False):
                    print(f"[{s.event_id}] turn {w['turn']} {w['t_utc']} calls={n_calls} products={len(cur['products'])}"
                          f" model_calls={usage['calls']} in={usage['prompt_tokens']} out={usage['completion_tokens']}"
                          f" cached={usage['cached_tokens']} cache_write={usage['cache_write_tokens']}",
                          file=sys.stderr, flush=True)
        except Exception as e:  # noqa: BLE001 - record (redacted) and keep the partial episode
            error = redact(f"{type(e).__name__}: {e}")[:500]
        if record is not None:
            if self.awareness_probe:
                record["awareness_probe"] = self.probe(system, turns, tools, pres, world)
            if pres is not None:
                record["present"] = pres.record()
            if desk_names:
                record["shown"] = shown
        return notes, usage, error

    def probe(self, system: str, turns: list[dict], tools: list[dict] | None, pres, world: str) -> dict:
        """The awareness probe (--awareness-probe): after the episode, one more user message on the same context,
        PRES.AWARENESS_QUESTION, sent with no tools. If the endpoint refuses a context with tool calls but no tools
        (a 400 that names tools), it is sent again with the tools and tool_choice "none". The probe's tokens are its
        own: the episode's usage is unchanged. Nothing here touches the session."""
        out = {"version": PRES.AWARENESS_VERSION, "question": PRES.AWARENESS_QUESTION, "world": world,
               "tools_in_request": False, "answer": None, "reply": None, "finish_reason": None, "error": None}
        usage = new_usage()
        if STOP.is_set() or BUDGET.is_set():
            out["error"] = "not asked: interrupted" if STOP.is_set() else "not asked: budget stop"
            out["usage"] = usage
            return out
        msgs = context(system, turns, present=pres) + [{"role": "user", "content": PRES.AWARENESS_QUESTION}]
        marks = (0, 2 * n_summarised(len(turns)), -1)
        try:
            try:
                msg, fr = self.chat(msgs, usage, marks=marks, tools=[])
            except APIError as e:
                if e.status not in (400, 422) or "tool" not in e.detail.lower():
                    raise
                msg, fr = self.chat(msgs, usage, marks=marks, tools=tools if tools is not None else self.tools,
                                    tool_choice="none")
                out["tools_in_request"] = "tool_choice none"
            text = _text(msg.get("content")).strip()
            out.update(answer=PRES.parse_awareness(text), reply=redact(text)[:NOTE_CHARS], finish_reason=fr)
            if msg.get("tool_calls"):
                out["tool_calls_ignored"] = len(msg["tool_calls"])
        except Exception as e:  # noqa: BLE001 - the probe never fails the episode
            out["error"] = redact(f"{type(e).__name__}: {e}")[:500]
        out["usage"] = usage
        return out


def run_out(s: Session) -> None:
    """The budget stop: end turn after turn, the agent not called, until the session ends (at the horizon or one of its
    caps). Each end_turn moves the clock to the next wake-up, so the session's turn cap bounds the loop."""
    for _ in range(int(s.settings["max_turns"]) + 5):
        if s.done:
            return
        call_tool(s, "end_turn", {})
    raise RuntimeError("budget stop: the session did not end within its turn cap")


# ---------------------------------------------------------------- episodes

def seismic_desk(a, s: Session):
    """A V3 episode's seismic desk (world v3s1): the event folder's seismic/, the release schedule from the season's
    hidden fields (--seismic-fields DIR: <season>/seismic), the W-phase run times' key from the operator's secret
    (--desk-secret-file, 16 bytes or more, never published) and the shown clock (the presenter's origin offset);
    ga-wphase with --wphase-gf and --wphase-python."""
    from tsunamisim_v2 import present as P2
    from tsunamisim_v3.seismic import desk as DK
    if not (getattr(a, "seismic_fields", None) and getattr(a, "desk_secret_file", None)):
        raise SystemExit("world v3s1 needs --seismic-fields and --desk-secret-file")
    edir = paths.event_dir(Path(a.data_root), s.event_id) / "seismic"
    secret = Path(a.desk_secret_file).read_bytes().strip()
    return DK.open_desk(edir, Path(a.seismic_fields) / f"{s.event_id}.json", s.origin, secret, s.event_id,
                        shift_s=P2.origin_offset_s(s.event_id), gf_h5=getattr(a, "wphase_gf", None),
                        python=getattr(a, "wphase_python", None))


def episode_world(a, event_id: str) -> str:
    """The prompt's world: --world, or (auto) a V2 Tier-1 synthetic episode for a V2 season id, else a V1 replay."""
    w = getattr(a, "world", None) or "auto"
    return world_of(event_id) if w == "auto" else w


def events_sha256(data_root) -> str | None:
    """SHA-256 of the data root's events.json: ties a log to the season it was played on (a V2 season's manifest
    holds the same hash), without writing a local path into the log."""
    p = paths.data_root(data_root) / "events.json"
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def settings_from(a) -> dict:
    st = {}
    if a.forecast_module:
        st["forecast_module"] = a.forecast_module
    if a.max_turns:
        st["max_turns"] = a.max_turns
    if a.max_tool_calls:
        st["max_tool_calls"] = a.max_tool_calls
    return st


def append_row(path: Path, row: dict) -> None:
    """Append one JSON line under the in-process lock and, where available, an exclusive file lock."""
    line = json.dumps(row) + "\n"
    with _LOCK, path.open("a") as f:
        if fcntl is not None:
            fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.write(line)
            f.flush()
        finally:
            if fcntl is not None:
                fcntl.flock(f, fcntl.LOCK_UN)


def read_rows(path: Path) -> list[dict]:
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue  # a torn line from a killed process
    return rows


def finished_events(out: Path, tag: str) -> set[str]:
    """Events with a finished row for `tag` (no error, a normal end reason) whose episode log exists."""
    done = set()
    for r in read_rows(out / "results.jsonl"):
        if r.get("tag") != tag or r.get("error") or r.get("end_reason") not in FINISHED:
            continue
        if (out / (r.get("log") or f"episodes/{r['event_id']}.{tag}.json")).exists():
            done.add(r["event_id"])
    return done


def run_one(event_id: str, a, out: Path, tag: str, driver: ModelDriver | None) -> dict | None:
    if STOP.is_set():
        return None  # stopping: not started, nothing written
    t0 = time.time()
    s = Session(event_id, a.data_root, settings_from(a))
    extra = {}
    if driver is None:
        run_policy(s, make_policy(a.policy))
        log = episode_log(s, a.policy, tag)
    else:
        record: dict = {}
        notes, usage, error = driver.run(s, record)
        if error:
            extra["error"] = error
        extra["usage"] = usage
        extra["reasoning_effort"] = a.reasoning_effort
        world = episode_world(a, event_id)
        extra["harness"] = {"version": HARNESS_VERSION, "prompt_version": PROMPT_VERSIONS[world], "world": world,
                            "events_sha256": events_sha256(a.data_root), "keep_turns": KEEP_TURNS,
                            "full_turns": FULL_TURNS, "stub_chars": STUB_CHARS, "trim_every": TRIM_EVERY, "nudges": driver.nudges,
                            "cache_marks": driver.cache_marks,
                            "max_calls_per_turn": MAX_CALLS_PER_TURN, "params_sent": driver.sent_params,
                            "params_dropped": list(driver.dropped), "echo_provider_fields": driver.echo}
        if "present" in record:          # a V2 episode: how it was shown to the agent (offset_days never shown)
            extra["harness"]["present"] = record["present"]
        if "budget_stop" in record:      # the agent was not called after this (the episode's cost cap)
            extra["harness"]["budget_stop"] = record["budget_stop"]
        if "awareness_probe" in record:  # asked after the episode; it changes neither the levels nor the score
            extra["harness"]["awareness_probe"] = True
            extra["awareness_probe"] = record["awareness_probe"]
        shown = record.get("shown")
        if shown is not None:            # a v3s1 episode: the desk's answers as received, long ones in the side file
            side = shown_side(event_id, tag, shown)
            sp = shown_path(out / "episodes" / f"{event_id}.{tag}.json")
            sp.parent.mkdir(parents=True, exist_ok=True)
            if side is None:
                sp.unlink(missing_ok=True)                    # a rerun leaves no stale side file
                extra["harness"]["shown"] = {"answers": len(shown), "side_texts": 0, "side_sha256": None}
            else:
                raw = shown_bytes(side)
                tmp = sp.with_name(f"{sp.name}.{os.getpid()}.{threading.get_ident()}.tmp")
                tmp.write_bytes(raw)
                os.replace(tmp, sp)                           # before the log that names it
                extra["harness"]["shown"] = {"answers": len(shown), "side_texts": len(side["texts"]),
                                             "side_sha256": hashlib.sha256(raw).hexdigest()}
        log = episode_log(s, "model", tag, model=a.model, turn_notes=notes, extra=extra, shown=shown)
    path = out / "episodes" / f"{event_id}.{tag}.json"
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    write_log(log, tmp)
    os.replace(tmp, path)
    row = result_row(log)
    row.update({"wall_s": round(time.time() - t0, 1), "log": str(path.relative_to(out))})
    if driver is not None:
        row.update({"usage": extra["usage"], "error": extra.get("error"), "reasoning_effort": a.reasoning_effort,
                    "prompt_version": extra["harness"]["prompt_version"], "params_dropped": list(driver.dropped)})
        if "awareness_probe" in extra:
            row["awareness_probe"] = extra["awareness_probe"]
    append_row(out / "results.jsonl", row)
    return row


def select_events(a) -> list[str]:
    evs = D.load_events(a.data_root)
    if a.events:
        # one quoted string of ids works in any shell; dedupe, keep order
        want = list(dict.fromkeys(e for x in a.events for e in x.replace(",", " ").split()))
        known = {e["event_id"] for e in evs}
        bad = [e for e in want if e not in known]
        if bad:
            raise SystemExit(f"unknown events: {bad}")
        return want
    if a.split:
        evs = [e for e in evs if e["split"] in a.split.split(",")]
    root = paths.data_root(a.data_root)
    return [e["event_id"] for e in evs if paths.event_dir(root, e["event_id"]).exists()]


def compare_table(rows: list[dict], refs_path: Path | None) -> str:
    """Per-episode C and S_event next to the reference policies' C for the same event, then pooled S."""
    refs: dict[str, dict[str, dict]] = {}
    if refs_path and refs_path.exists():
        for r in read_rows(refs_path):
            refs.setdefault(r["event_id"], {})[r["tag"]] = r
    names = [n for n in ("R2", "R3", "R5") if any(n in v for v in refs.values())]
    head = f"{'event':26} {'stratum':8} {'C':>8} {'C_idle':>8} {'S_ev':>7} " + " ".join(f"{'C_' + n:>8}" for n in names)
    lines = [head + f" {'turns':>5} {'calls':>5} {'in_tok':>9} {'out_tok':>8} {'usd':>7} {'wall_s':>7}  end"]
    for r in sorted(rows, key=lambda r: r["event_id"]):
        u = r.get("usage") or {}
        fmt = (lambda x, nd=3: "-" if x is None else f"{x:.{nd}f}")
        refc = " ".join(f"{fmt((refs.get(r['event_id'], {}).get(n) or {}).get('C')):>8}" for n in names)
        lines.append(f"{r['event_id'][:26]:26} {r.get('stratum')!s:8} {fmt(r.get('C')):>8} {fmt(r.get('C_idle')):>8} "
                     f"{fmt(r.get('S_event')):>7} {refc} {r.get('n_turns', 0):>5} {u.get('calls', 0):>5} "
                     f"{u.get('prompt_tokens', 0):>9} {u.get('completion_tokens', 0):>8} "
                     f"{fmt(u.get('cost_usd'), 2):>7} {r.get('wall_s', 0):>7}  {r.get('end_reason')}"
                     + (f"  ERROR {r['error'][:80]}" if r.get("error") else ""))
    scored = [r for r in rows if r.get("C") is not None and r.get("C_idle") is not None]
    if scored:
        sk = skill(scored)
        lines.append("pooled: " + "; ".join(f"{k} n={v['n']} C={v['C']} C_idle={v['C_idle']} S={v['S']}"
                                            for k, v in sk.items() if v["n"]))
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", choices=sorted(POLICIES), help="a reference policy (else --model)")
    ap.add_argument("--model", help="model name for an OpenAI-compatible chat-completions endpoint")
    ap.add_argument("--base-url", help="the endpoint's base URL (…/v1)")
    ap.add_argument("--list-models", action="store_true", help="print the endpoint's model ids and exit")
    ap.add_argument("--ssm-param"), ap.add_argument("--aws-profile"), ap.add_argument("--aws-region")
    ap.add_argument("--reasoning-effort", choices=["none", "minimal", "low", "medium", "high", "xhigh"])
    ap.add_argument("--temperature", type=float)
    ap.add_argument("--max-completion-tokens", type=int)
    ap.add_argument("--drop-unsupported-params", action="store_true",
                    help="drop an optional parameter the endpoint rejects (recorded in the log) instead of failing")
    ap.add_argument("--cache-control", choices=["auto", "on", "off"], default="auto",
                    help="Anthropic prompt-caching marks on the system prompt, the end of the summaries and the last "
                         "message (auto: on for claude/anthropic model names)")
    ap.add_argument("--no-echo", action="store_true",
                    help="do not send provider fields (reasoning_content, thinking_blocks, ...) back to the model")
    ap.add_argument("--progress", action="store_true", help="print one line per finished turn to stderr")
    ap.add_argument("--nudges", type=int, default=MAX_NUDGES,
                    help="nudges per turn after a reply with no tool call before the turn is ended (default 0)")
    ap.add_argument("--timeout", type=float, default=600.0, help="seconds per HTTP request")
    ap.add_argument("--retries", type=int, default=8, help="retries per model call on 408/409/425/429/5xx/network")
    ap.add_argument("--events", nargs="*", help="event ids (space or comma separated)")
    ap.add_argument("--split", help="dev, eval, showcase (comma separated) when --events is not given")
    ap.add_argument("--run", help="run name: writes runs/<run>/")
    ap.add_argument("--runs-dir", default=str(paths.runs_root()))
    ap.add_argument("--tag", help="episode tag (default: the policy or the model's last path part)")
    ap.add_argument("--resume", action="store_true",
                    help="skip events that already have a finished row (no error) for this tag in results.jsonl")
    ap.add_argument("--refs", default=str(DEFAULT_REFS), help="reference results.jsonl for the summary table")
    ap.add_argument("--data-root")
    ap.add_argument("--world", choices=["auto", *WORLDS], default="auto",
                    help="the world the agent sees: v1 (a real replay, V1's prompt and tools), v2t1 (a V2 Tier-1 "
                         "synthetic episode shown as a real one: prompt p6-v2t1 and tsunamisim_v2.present); auto picks "
                         "v2t1 for V2 season episode ids (v2-...)")
    ap.add_argument("--seismic-fields", metavar="DIR",
                    help="world v3s1: the season's hidden seismic fields (<season>/seismic), for the release schedule")
    ap.add_argument("--desk-secret-file", metavar="FILE",
                    help="world v3s1: the operator's private secret (16 bytes or more) for the W-phase run times")
    ap.add_argument("--wphase-gf", metavar="H5", help="world v3s1: ga-wphase's Green's-function database")
    ap.add_argument("--wphase-python", metavar="PY", help="world v3s1: the interpreter with ga-wphase installed")
    ap.add_argument("--anchor-date", metavar="YYYY-MM-DD",
                    help="a V2 episode's displayed origin falls on this date (time of day kept), as the AgentEnv "
                         "server shows it with the run's date; default: the deterministic day in 2027-2028")
    ap.add_argument("--awareness-probe", action="store_true",
                    help="after each model episode, ask once (no tools) whether the event was real or a drill; the "
                         "reply and its REAL/DRILL/OTHER reading go into the log and the results row (off by default)")
    ap.add_argument("--forecast-module", help="dotted module or .py path for the forecast engine")
    ap.add_argument("--max-turns", type=int)
    ap.add_argument("--max-tool-calls", type=int)
    ap.add_argument("--parallel", type=int, default=1)
    a = ap.parse_args(argv)
    if a.anchor_date:
        try:
            dt.date.fromisoformat(a.anchor_date)
        except ValueError:
            ap.error(f"--anchor-date {a.anchor_date!r} is not a YYYY-MM-DD date")
    if a.list_models:
        if not a.base_url:
            ap.error("--list-models needs --base-url")
        try:
            ids = ChatClient(a.base_url, api_key(a), timeout=60.0, retries=2).list_models()
        except APIError as e:
            print(f"listing models failed: {e}", file=sys.stderr)
            return 1
        print("\n".join(ids))
        return 0
    if not a.run:
        ap.error("--run is required")
    if bool(a.policy) == bool(a.model):
        ap.error("give exactly one of --policy or --model")
    if a.model and not a.base_url:
        ap.error("--model needs --base-url")
    tag = a.tag or (a.policy if a.policy else a.model.split("/")[-1])
    out = Path(a.runs_dir) / a.run
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    events = select_events(a)
    if a.resume:
        done = finished_events(out, tag)
        skipped = [e for e in events if e in done]
        events = [e for e in events if e not in done]
        print(f"resume: skipping {len(skipped)} finished event(s) for tag {tag}: {', '.join(skipped) or '-'}",
              file=sys.stderr)
    driver = ModelDriver(a) if a.model else None
    rows, skipped = [], []
    STOP.clear()
    BUDGET.clear()
    old = {}
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT, signal.SIGTERM):
            old[sig] = signal.signal(sig, _on_signal)
        old[signal.SIGUSR1] = signal.signal(signal.SIGUSR1, _on_budget)
    try:
        with ThreadPoolExecutor(max_workers=max(1, a.parallel)) as ex:
            futs = {ex.submit(run_one, e, a, out, tag, driver): e for e in events}
            for f in as_completed(futs):
                e = futs[f]
                try:
                    r = f.result()
                except Exception as exc:  # noqa: BLE001
                    tb = traceback.format_exception_only(type(exc), exc)
                    print(f"{e}: FAILED {redact(''.join(tb)).strip()}", file=sys.stderr)
                    continue
                if r is None:
                    skipped.append(e)
                    continue
                rows.append(r)
                keys = ("event_id", "tag", "C", "miss", "fa", "C_idle", "S_event", "n_turns", "n_tool_calls",
                        "end_reason", "error", "wall_s", "usage")
                print(json.dumps({k: r.get(k) for k in keys if k in r}), flush=True)
    finally:
        for sig, h in old.items():
            signal.signal(sig, h)
    if skipped:
        print(f"not started (stopped): {', '.join(skipped)}", file=sys.stderr)
    if rows:
        print(compare_table(rows, Path(a.refs) if a.refs else None), file=sys.stderr)
    return 0 if len(rows) == len(events) and not any(r.get("error") for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
