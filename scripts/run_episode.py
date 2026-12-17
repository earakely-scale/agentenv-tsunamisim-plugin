"""Run TsunamiSimEnv episodes in process: a reference policy (R0, R1, R2, R3, R5, clairvoyant) or any OpenAI-compatible
chat-completions model with tool calling drives tsunamisim_core.session.Session over a list of events.

Writes runs/<run>/episodes/<event_id>.<tag>.json (the episode log) and appends one line per episode to
runs/<run>/results.jsonl.

Model credentials are read in process and never printed or logged: the key from $TSUNAMI_API_KEY, else from AWS SSM
(--ssm-param with --aws-profile / --aws-region). A local server (--base-url http://localhost...) needs no key.

Context policy (deterministic): the system prompt plus the full messages of the last 6 turns; older turns are reduced to
their wake-up digest and the products issued in them. Caps: 80 turns and 400 tool calls per episode (the session
enforces both), and 40 tool calls per turn (then the turn is ended for the model).

Examples:
  python scripts/run_episode.py --policy R3 --split dev --run refs
  python scripts/run_episode.py --model openai/gpt-terra --base-url https://gateway/v1 --ssm-param /x/key \\
      --events 2021-03-04-kermadec --run terra-dev --reasoning-effort high
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tsunamisim_core import data as D
from tsunamisim_core import paths
from tsunamisim_core.logs import episode_log, result_row, write_log
from tsunamisim_core.prompt import system_prompt
from tsunamisim_core.references import POLICIES, make_policy, run_policy
from tsunamisim_core.session import Session
from tsunamisim_core.tools import call_tool, tool_specs

KEEP_TURNS = 6
MAX_CALLS_PER_TURN = 40
NOTE_CHARS = 2000
_LOCK = threading.Lock()


# ---------------------------------------------------------------- credentials (never printed)

def api_key(a) -> str:
    if os.environ.get("TSUNAMI_API_KEY"):
        return os.environ["TSUNAMI_API_KEY"]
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
    cmd = ["aws", "ssm", "get-parameter", "--name", a.ssm_param, "--with-decryption", "--query", "Parameter.Value",
           "--output", "text", "--region", region] + (["--profile", a.aws_profile] if a.aws_profile else [])
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip():
        raise SystemExit("could not read the API key from SSM (check the parameter, profile and region)")
    return r.stdout.strip()


# ---------------------------------------------------------------- the model driver

def context(system: str, turns: list[dict]) -> list[dict]:
    """System + full messages of the last KEEP_TURNS turns; older turns reduced to digest + products issued."""
    msgs = [{"role": "system", "content": system}]
    old = turns[:-KEEP_TURNS] if len(turns) > KEEP_TURNS else []
    for t in old:
        msgs.append({"role": "user", "content": t["digest"]})
        if t["products"]:
            acts = "; ".join(f"at {p['issued_utc']} set {json.dumps(p['levels_set'], sort_keys=True)}"
                             for p in t["products"])
            txt = f"[Earlier turn {t['turn']}, summarised] Products I issued: {acts}."
        else:
            txt = f"[Earlier turn {t['turn']}, summarised] I issued no product this turn."
        msgs.append({"role": "assistant", "content": txt})
    for t in turns[-KEEP_TURNS:]:
        msgs.extend(t["messages"])
    return msgs


class ModelDriver:
    def __init__(self, a):
        import openai

        self.openai = openai
        self.a = a
        self.client = openai.OpenAI(base_url=a.base_url, api_key=api_key(a), timeout=a.timeout, max_retries=2)
        self.tools = tool_specs()

    def chat(self, msgs: list[dict], usage: dict):
        kw = {"model": self.a.model, "messages": msgs, "tools": self.tools, "tool_choice": "auto"}
        if self.a.reasoning_effort:
            kw["reasoning_effort"] = self.a.reasoning_effort
        if self.a.temperature is not None:
            kw["temperature"] = self.a.temperature
        if self.a.max_completion_tokens:
            kw["max_completion_tokens"] = self.a.max_completion_tokens
        retryable = (self.openai.APIConnectionError, self.openai.APITimeoutError, self.openai.RateLimitError,
                     self.openai.InternalServerError)
        last = None
        for attempt in range(self.a.retries + 1):
            try:
                r = self.client.chat.completions.create(**kw)
                u = getattr(r, "usage", None)
                if u is not None:
                    usage["prompt_tokens"] += u.prompt_tokens or 0
                    usage["completion_tokens"] += u.completion_tokens or 0
                    det = getattr(u, "completion_tokens_details", None)
                    usage["reasoning_tokens"] += (getattr(det, "reasoning_tokens", 0) or 0) if det else 0
                usage["calls"] += 1
                if not r.choices:
                    raise RuntimeError("empty choices")
                return r.choices[0].message
            except retryable as e:
                last = e
            except RuntimeError as e:
                last = e
            time.sleep(min(60.0, 2.0 ** attempt))
        raise RuntimeError(f"model API failed after {self.a.retries + 1} attempts: {type(last).__name__}")

    def run(self, s: Session) -> tuple[dict, dict, str | None]:
        system = system_prompt(s.zones, s.settings)
        turns: list[dict] = []
        notes: dict[int, dict] = {}
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "calls": 0}
        error = None
        try:
            while not s.done:
                w = s.wakes[-1]
                cur = {"turn": w["turn"], "digest": w["digest"], "products": [],
                       "messages": [{"role": "user", "content": w["digest"]}]}
                turns.append(cur)
                note = notes.setdefault(w["turn"], {"text": []})
                n_calls = 0
                ended = False
                while not ended and not s.done:
                    msg = self.chat(context(system, turns), usage)
                    am = {"role": "assistant", "content": msg.content or ""}
                    tcs = msg.tool_calls or []
                    if tcs:
                        am["tool_calls"] = [{"id": tc.id, "type": "function", "function": {
                            "name": tc.function.name, "arguments": tc.function.arguments or "{}"}} for tc in tcs]
                    cur["messages"].append(am)
                    if msg.content:
                        note["text"].append(msg.content[:NOTE_CHARS])
                    if not tcs:
                        note["implicit_end_turn"] = True
                        call_tool(s, "end_turn", {})
                        ended = True
                        break
                    for tc in tcs:
                        if ended or s.done:
                            out = {"error": "the turn has ended; this call was not run"}
                        else:
                            name = tc.function.name
                            out = call_tool(s, name, tc.function.arguments or "{}")
                            n_calls += 1
                            if name == "end_turn":
                                ended = True
                                out = {"ended_turn": True}
                            elif out.get("accepted"):
                                cur["products"].append(out)
                        cur["messages"].append({"role": "tool", "tool_call_id": tc.id,
                                                "content": json.dumps(out, separators=(",", ":"))})
                    if not ended and not s.done and n_calls >= MAX_CALLS_PER_TURN:
                        note["forced_end_turn"] = True
                        call_tool(s, "end_turn", {})
                        ended = True
        except Exception as e:  # noqa: BLE001 - record and keep the partial episode
            error = f"{type(e).__name__}: {str(e)[:300]}"
        return notes, usage, error


# ---------------------------------------------------------------- episodes

def settings_from(a) -> dict:
    st = {}
    if a.forecast_module:
        st["forecast_module"] = a.forecast_module
    if a.max_turns:
        st["max_turns"] = a.max_turns
    if a.max_tool_calls:
        st["max_tool_calls"] = a.max_tool_calls
    return st


def run_one(event_id: str, a, out: Path, tag: str, driver: ModelDriver | None) -> dict:
    t0 = time.time()
    s = Session(event_id, a.data_root, settings_from(a))
    extra = {}
    if driver is None:
        run_policy(s, make_policy(a.policy))
        log = episode_log(s, a.policy, tag)
    else:
        notes, usage, error = driver.run(s)
        if error:
            extra["error"] = error
        extra["usage"] = usage
        extra["reasoning_effort"] = a.reasoning_effort
        log = episode_log(s, "model", tag, model=a.model, turn_notes=notes, extra=extra)
    path = write_log(log, out / "episodes" / f"{event_id}.{tag}.json")
    row = result_row(log)
    row.update({"wall_s": round(time.time() - t0, 1), "log": str(path.relative_to(out))})
    if driver is not None:
        row["usage"] = extra["usage"]
        row["error"] = extra.get("error")
    with _LOCK, (out / "results.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")
    return row


def select_events(a) -> list[str]:
    evs = D.load_events(a.data_root)
    if a.events:
        want = [e for x in a.events for e in x.split(",") if e]
        known = {e["event_id"] for e in evs}
        bad = [e for e in want if e not in known]
        if bad:
            raise SystemExit(f"unknown events: {bad}")
        return want
    if a.split:
        evs = [e for e in evs if e["split"] in a.split.split(",")]
    root = paths.data_root(a.data_root)
    return [e["event_id"] for e in evs if paths.event_dir(root, e["event_id"]).exists()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", choices=sorted(POLICIES), help="a reference policy (else --model)")
    ap.add_argument("--model", help="model name for an OpenAI-compatible chat-completions endpoint")
    ap.add_argument("--base-url", help="the endpoint's base URL (…/v1)")
    ap.add_argument("--ssm-param"), ap.add_argument("--aws-profile"), ap.add_argument("--aws-region")
    ap.add_argument("--reasoning-effort", choices=["minimal", "low", "medium", "high", "xhigh"])
    ap.add_argument("--temperature", type=float)
    ap.add_argument("--max-completion-tokens", type=int)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--retries", type=int, default=5)
    ap.add_argument("--events", nargs="*", help="event ids (space or comma separated)")
    ap.add_argument("--split", help="dev, eval, showcase (comma separated) when --events is not given")
    ap.add_argument("--run", required=True, help="run name: writes runs/<run>/")
    ap.add_argument("--runs-dir", default=str(paths.runs_root()))
    ap.add_argument("--tag", help="episode tag (default: the policy or the model's last path part)")
    ap.add_argument("--data-root")
    ap.add_argument("--forecast-module", help="dotted module or .py path for the forecast engine")
    ap.add_argument("--max-turns", type=int)
    ap.add_argument("--max-tool-calls", type=int)
    ap.add_argument("--parallel", type=int, default=1)
    a = ap.parse_args(argv)
    if bool(a.policy) == bool(a.model):
        ap.error("give exactly one of --policy or --model")
    if a.model and not a.base_url:
        ap.error("--model needs --base-url")
    tag = a.tag or (a.policy if a.policy else a.model.split("/")[-1])
    out = Path(a.runs_dir) / a.run
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    events = select_events(a)
    driver = ModelDriver(a) if a.model else None
    rows = []
    with ThreadPoolExecutor(max_workers=max(1, a.parallel)) as ex:
        futs = {ex.submit(run_one, e, a, out, tag, driver): e for e in events}
        for f in as_completed(futs):
            e = futs[f]
            try:
                r = f.result()
            except Exception:  # noqa: BLE001
                print(f"{e}: FAILED\n{traceback.format_exc(limit=3)}", file=sys.stderr)
                continue
            rows.append(r)
            print(json.dumps({k: r.get(k) for k in ("event_id", "tag", "C", "miss", "fa", "C_idle", "S_event",
                                                    "n_turns", "n_tool_calls", "end_reason", "error", "wall_s")}))
    return 0 if len(rows) == len(events) else 1


if __name__ == "__main__":
    sys.exit(main())
