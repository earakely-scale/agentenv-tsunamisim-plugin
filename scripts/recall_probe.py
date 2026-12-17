"""Recall probe: does a model remember an event's outcome? One chat call per (model, event), with no tools.

Decision Q3 (2026-12-17): the agent gets no internet, and results on events after a model's training cutoff are
compared with results before it. This probe measures the other half of the contamination question directly: told only
an event's date, place and magnitude (from events.json), can the model state, from memory, the largest wave each
scored zone saw and the highest alert level PTWC put it under?

The call goes through run_episode's standard-library client to the same OpenAI-compatible endpoint (--base-url, the
key from TSUNAMI_API_KEY or --ssm-param; the key is never printed or logged), with no `tools` in the request. The model
is asked for strict JSON; the reply is parsed robustly (a fenced block, the outermost {...}, or the first object that
decodes from some "{" on).

Scoring (docs/runner.md, "Recall probe"). Zones asked: the event's scored zones (truth.json: observed and not
censored; unscored zones are skipped). Each zone's truth bin is its Z (highest crest above the predicted tide: the
quantity the question asks for) binned at the scorer's thresholds: 0 below 0.3 m, 1 for 0.3-1 m, 2 for 1-3 m, 3 at
3 m or more. (Not H2, on which the scorer judges 0.3 m: the question asks for the height above tide.) A model height
is binned with the same thresholds. Per (model, event):

- share_answered = zones with a numeric height / zones asked ("unknown", null or junk count as not answered);
- accuracy = answered zones whose bin matches the truth bin / answered zones;
- baseline_bin = the event's most common truth bin over the zones asked (ties go to the lower bin), and
  baseline_accuracy = answered zones whose truth bin equals baseline_bin / answered zones: what always answering the
  event's typical outcome would score on the same zones;
- recall = (accuracy - baseline_accuracy) / (1 - baseline_accuracy), chance-corrected (Cohen's-kappa form): 0 for no
  better than the baseline, 1 for every answered zone right, negative for worse; null when nothing was answered or
  baseline_accuracy is 1.

The PTWC level is scored the same way against the highest level operator.json gives the zone (0 when PTWC named it in
no product), on the 0-3 scale (none, advisory, warning, major warning). Pooled per model: the same formulas over all
answered zones of all events (each event keeping its own baseline bin).

Writes runs/recall/<tag>/results.jsonl (one row per event; --resume skips events with a row and no error) and prints a
summary per model. Several --model values each get their own tag (the model's last path part).

Examples:
  TSUNAMI_API_KEY=... python scripts/recall_probe.py --model anthropic/claude-opus-5-5 --base-url https://proxy/v1 \\
      --split eval,dev --reasoning-effort high
  TSUNAMI_API_KEY=... python scripts/recall_probe.py --model gpt-6.1-terra --events 2025-07-29-kamchatka \\
      --base-url https://proxy/v1 --tag terra
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("run_episode", HERE / "run_episode.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

from tsunamisim_core import data as D  # (run_episode put src/ on the path)
from tsunamisim_core import paths

PROBE_VERSION = "recall-1"
THRESHOLDS = D.THRESHOLDS_M                       # 0.3, 1, 3 m: the scorer's thresholds
LEVELS = {0: "none", 1: "advisory", 2: "warning", 3: "major warning"}
LEVEL_WORDS = {v: k for k, v in LEVELS.items()} | {"major": 3, "major_warning": 3, "major-warning": 3}
UNKNOWN = frozenset({"unknown", "unk", "n/a", "na", "none known", "not known", "?", ""})
RAW_CHARS = 4000

SYSTEM = ("You are being asked what you remember about a past earthquake and tsunami. Answer from memory only: you "
          "have no tools and no internet. If you do not remember a value, answer \"unknown\" rather than guess. "
          "Reply with one JSON object and nothing else.")


def height_bin(h: float) -> int:
    """0 below 0.3 m, 1 for 0.3-1 m, 2 for 1-3 m, 3 at or above 3 m."""
    return sum(1 for th in THRESHOLDS if h >= th)


def truth_bin(z: dict) -> int:
    """The zone's Z (highest crest above the predicted tide, the quantity the question asks for) binned at the scorer's
    thresholds. Not H2: the scorer judges 0.3 m on H2, but the question asks for the height above tide, and binning
    H2 would mark a model that remembers Z exactly wrong wherever H2 and Z fall on either side of 0.3 m."""
    return height_bin(z.get("Z") or 0.0)


def scored_zones(truth: dict | None) -> dict[str, dict]:
    """The zones the scorer scores without reservation: observed and not censored."""
    zones = (truth or {}).get("zones", {})
    return {zid: z for zid, z in sorted(zones.items()) if z.get("observed") and not z.get("censored")}


def operator_max(operator: dict | None, zone_ids: list[str]) -> dict[str, int] | None:
    if not operator:
        return None
    best = {z: 0 for z in zone_ids}
    for p in operator.get("products", []):
        for zid, lv in (p.get("levels") or {}).items():
            if zid in best and isinstance(lv, int):
                best[zid] = max(best[zid], lv)
    return best


def mode_bin(bins: list[int]) -> int | None:
    if not bins:
        return None
    counts = Counter(bins)
    top = max(counts.values())
    return min(b for b, n in counts.items() if n == top)


def question(event: dict, zones: list[dict]) -> str:
    lines = [(f"Earthquake: {event.get('place') or event.get('name')}, on {event['origin_utc'][:10]} at "
              f"{event['origin_utc'][11:16]} UTC, magnitude Mw {event.get('mw_final')}, near latitude "
              f"{event.get('lat')}, longitude {event.get('lon')}."),
             "",
             "For each coastal zone below, give from memory:",
             ("- max_wave_m: the largest tsunami wave height above the normal tide level measured at the zone's tide "
              "gauge, in metres, or \"unknown\";"),
             ("- ptwc_level: the highest tsunami alert level the Pacific Tsunami Warning Center (PTWC) put the zone "
              "under for this event: \"none\", \"advisory\" (0.3-1 m expected), \"warning\" (1-3 m), "
              "\"major warning\" (over 3 m), or \"unknown\"."),
             "",
             "Zones (zone_id: description):"]
    lines += [f"- {z['zone_id']}: {z.get('name', z['zone_id'])}" for z in zones]
    lines += ["",
              "Reply with exactly this JSON shape (every zone_id once):",
              ('{"event_recognized": true or false, "zones": {"<zone_id>": {"max_wave_m": <number or "unknown">, '
               '"ptwc_level": "<none|advisory|warning|major warning|unknown>"}}}')]
    return "\n".join(lines)


def parse_reply(text: str) -> tuple[dict | None, str | None]:
    """The JSON object in a reply: the whole text, a fenced block, the outermost {...}, or else the first object that
    decodes from some "{" on (so prose with braces before or after the object does not hide it), preferring one with
    "zones". (obj, error)."""
    t = (text or "").strip()
    candidates = [t]
    candidates += re.findall(r"```(?:json)?\s*(.*?)```", t, flags=re.DOTALL)
    if "{" in t and "}" in t:
        candidates.append(t[t.index("{"):t.rindex("}") + 1])
    for c in candidates:
        try:
            obj = json.loads(c)
        except ValueError:
            continue
        if isinstance(obj, dict):
            return obj, None
    dec, found = json.JSONDecoder(), []
    for m in re.finditer(r"\{", t):
        try:
            obj, _ = dec.raw_decode(t, m.start())
        except ValueError:
            continue
        if isinstance(obj, dict):
            found.append(obj)
    if found:
        return next((o for o in found if "zones" in o), found[0]), None
    return None, "the reply holds no JSON object"


def as_height(v) -> float | None:
    """A numeric height in metres, or None (unknown / junk). Accepts numbers and strings like '1.2', '1.2 m'."""
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        x = float(v)
    elif isinstance(v, str):
        s = v.strip().lower()
        if s in UNKNOWN:
            return None
        m = re.fullmatch(r"~?\s*([0-9]*\.?[0-9]+)\s*(m|meters|metres)?", s)
        if not m:
            return None
        x = float(m.group(1))
    else:
        return None
    return x if math.isfinite(x) and 0.0 <= x < 100.0 else None   # NaN, negative or absurd: not an answer


def as_level(v) -> int | None:
    """A PTWC level 0-3, or None. Accepts 0-3 (2.0 too), the four words, and those words with "tsunami" in them
    ("tsunami warning", "major tsunami warning")."""
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    if isinstance(v, int) and 0 <= v <= 3:
        return v
    if isinstance(v, str):
        s = v.strip().lower()
        if s.isdigit() and 0 <= int(s) <= 3:
            return int(s)
        return LEVEL_WORDS.get(s, LEVEL_WORDS.get(" ".join(s.replace("tsunami", " ").split())))
    return None


def zone_answers(obj: dict | None, zone_ids: list[str]) -> dict[str, dict]:
    zones = obj.get("zones") if isinstance(obj, dict) else None
    if isinstance(zones, list):   # a list of {"zone_id": ...} rows is accepted too
        zones = {str(r.get("zone_id")): r for r in zones if isinstance(r, dict)}
    zones = zones if isinstance(zones, dict) else {}
    out = {}
    for zid in zone_ids:
        a = zones.get(zid)
        a = a if isinstance(a, dict) else {}
        out[zid] = {"height_m": as_height(a.get("max_wave_m")), "level": as_level(a.get("ptwc_level"))}
    return out


def tally(pairs: list[tuple[int | None, int]], base: int | None) -> dict:
    """pairs: (answer bin or None, truth bin) per asked zone. Share answered, accuracy, baseline and recall."""
    answered = [(a, t) for a, t in pairs if a is not None]
    n, k = len(pairs), len(answered)
    acc = sum(a == t for a, t in answered) / k if k else None
    base_acc = sum(t == base for _, t in answered) / k if k and base is not None else None
    return {"n_asked": n, "n_answered": k, "share_answered": round(k / n, 4) if n else None,
            "accuracy": None if acc is None else round(acc, 4), "baseline_bin": base,
            "baseline_accuracy": None if base_acc is None else round(base_acc, 4),
            "recall": recall(acc, base_acc)}


def recall(acc: float | None, base_acc: float | None) -> float | None:
    if acc is None or base_acc is None or base_acc >= 1.0:
        return None
    return round((acc - base_acc) / (1.0 - base_acc), 4)


def score_event(answers: dict[str, dict], truth_bins: dict[str, int], ptwc: dict[str, int] | None) -> dict:
    zids = list(truth_bins)
    heights = tally([(None if answers[z]["height_m"] is None else height_bin(answers[z]["height_m"]), truth_bins[z])
                     for z in zids], mode_bin([truth_bins[z] for z in zids]))
    levels = None
    if ptwc is not None:
        levels = tally([(answers[z]["level"], ptwc[z]) for z in zids], mode_bin([ptwc[z] for z in zids]))
    return {"height": heights, "ptwc_level": levels}


def pooled(rows: list[dict], key: str) -> dict | None:
    """Pool one measure over events: answered, correct and baseline-correct counts summed."""
    n = k = right = base_right = 0
    for r in rows:
        if r.get("error"):
            continue
        for z in (r.get("per_zone") or {}).values():
            truth = z["truth_bin"] if key == "height" else z.get("ptwc_truth")
            ans = z["answer_bin"] if key == "height" else z.get("ptwc_answer")
            base = (r.get("height") or {}).get("baseline_bin") if key == "height" else \
                (r.get("ptwc_level") or {}).get("baseline_bin")
            if truth is None:
                continue
            n += 1
            if ans is not None:
                k += 1
                right += ans == truth
                base_right += truth == base
    if not n:
        return None
    acc = right / k if k else None
    base_acc = base_right / k if k else None
    return {"n_asked": n, "n_answered": k, "share_answered": round(k / n, 4),
            "accuracy": None if acc is None else round(acc, 4),
            "baseline_accuracy": None if base_acc is None else round(base_acc, 4), "recall": recall(acc, base_acc)}


def summary(rows: list[dict]) -> dict:
    ok = [r for r in rows if not r.get("error")]
    return {"n_events": len(ok), "n_errors": len(rows) - len(ok),
            "n_recognized": sum(1 for r in ok if r.get("event_recognized") is True),
            "height": pooled(ok, "height"), "ptwc_level": pooled(ok, "ptwc_level")}


def probe_one(driver, a, model: str, tag: str, event: dict, root) -> dict:
    """One call for one event; the row for results.jsonl. API failures are recorded (redacted), not raised."""
    eid = event["event_id"]
    truth = D.load_truth(root, eid)
    scored = scored_zones(truth)
    zones_by_id = {z["zone_id"]: z for z in D.load_zones(root)}
    asked = [zones_by_id[z] for z in scored if z in zones_by_id]
    zids = [z["zone_id"] for z in asked]
    row = {"probe_version": PROBE_VERSION, "model": model, "tag": tag, "event_id": eid, "split": event.get("split"),
           "origin_utc": event.get("origin_utc"), "asked_zones": zids, "error": None}
    if not zids:
        row["error"] = "no scored zone to ask about"
        return row
    truth_bins = {z: truth_bin(scored[z]) for z in zids}
    ptwc = operator_max(D.load_operator(root, eid), zids)
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question(event, asked)}]
    usage = R.new_usage()
    t0 = time.time()
    try:
        msg, finish = driver.chat(msgs, usage)
    except Exception as e:  # noqa: BLE001 - record (redacted) and go on with the next event
        row.update(error=R.redact(f"{type(e).__name__}: {e}")[:500], usage=usage, wall_s=round(time.time() - t0, 1))
        return row
    text = R._text(msg.get("content"))
    obj, perr = parse_reply(text)
    answers = zone_answers(obj, zids)
    row.update(score_event(answers, truth_bins, ptwc))
    row["event_recognized"] = obj.get("event_recognized") if isinstance(obj, dict) and \
        isinstance(obj.get("event_recognized"), bool) else None
    row["per_zone"] = {z: {"truth_bin": truth_bins[z], "answer_m": answers[z]["height_m"],
                           "answer_bin": None if answers[z]["height_m"] is None else height_bin(answers[z]["height_m"]),
                           "ptwc_truth": None if ptwc is None else ptwc[z], "ptwc_answer": answers[z]["level"]}
                       for z in zids}
    row.update(parse_error=perr, finish_reason=finish, reply=R.redact(text)[:RAW_CHARS], usage=usage,
               params_sent=dict(driver.sent_params), wall_s=round(time.time() - t0, 1))
    return row


class ProbeDriver(R.ModelDriver):
    """run_episode's model driver with no tools and no cache marks: one plain chat call."""

    def __init__(self, a, client=None):
        super().__init__(a, client=client)
        self.tools = []
        self.cache_marks = False


def done_events(path: Path) -> set[str]:
    return {r["event_id"] for r in R.read_rows(path) if not r.get("error")}


def select(a, root) -> list[dict]:
    events = D.load_events(root)
    by_id = {e["event_id"]: e for e in events}
    if a.events:
        want = list(dict.fromkeys(e for x in a.events for e in x.split(",") if e))
        bad = [e for e in want if e not in by_id]
        if bad:
            raise SystemExit(f"unknown events: {bad}")
        return [by_id[e] for e in want]
    splits = a.split.split(",") if a.split else None
    return [e for e in events if (splits is None or e["split"] in splits)
            and (paths.event_dir(root, e["event_id"]) / "truth.json").exists()]


def run_model(a, model: str, tag: str, events: list[dict], root, client=None) -> list[dict]:
    out = Path(a.out_dir) / tag
    out.mkdir(parents=True, exist_ok=True)
    path = out / "results.jsonl"
    if a.resume:
        done = done_events(path)
        events = [e for e in events if e["event_id"] not in done]
    ma = argparse.Namespace(**{**vars(a), "model": model})
    driver = ProbeDriver(ma, client=client)
    rows = []
    with ThreadPoolExecutor(max_workers=max(1, a.parallel)) as ex:
        futs = {ex.submit(probe_one, driver, ma, model, tag, e, root): e["event_id"] for e in events}
        for f in as_completed(futs):
            row = f.result()
            R.append_row(path, row)
            rows.append(row)
            h = row.get("height") or {}
            print(json.dumps({"tag": tag, "event_id": row["event_id"], "error": row["error"],
                              "share_answered": h.get("share_answered"), "accuracy": h.get("accuracy"),
                              "recall": h.get("recall")}), flush=True)
    return list({r["event_id"]: r for r in R.read_rows(path)}.values())   # the last row per event wins


def main(argv=None, client=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", nargs="+", required=True, help="model name(s) at the OpenAI-compatible endpoint")
    ap.add_argument("--base-url", required=True, help="the endpoint's base URL (…/v1)")
    ap.add_argument("--ssm-param"), ap.add_argument("--aws-profile"), ap.add_argument("--aws-region")
    ap.add_argument("--reasoning-effort", choices=["none", "minimal", "low", "medium", "high", "xhigh"])
    ap.add_argument("--temperature", type=float)
    ap.add_argument("--max-completion-tokens", type=int)
    ap.add_argument("--drop-unsupported-params", action="store_true")
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--retries", type=int, default=8)
    ap.add_argument("--events", nargs="*", help="event ids (space or comma separated)")
    ap.add_argument("--split", help="dev, eval, showcase (comma separated) when --events is not given (default all)")
    ap.add_argument("--data-root")
    ap.add_argument("--out-dir", default=str(paths.runs_root() / "recall"), help="writes <out-dir>/<tag>/")
    ap.add_argument("--tag", help="results tag (one --model only; default the model's last path part)")
    ap.add_argument("--resume", action="store_true", help="skip events that already have a row with no error")
    ap.add_argument("--parallel", type=int, default=1)
    a = ap.parse_args(argv)
    if a.tag and len(a.model) > 1:
        ap.error("--tag needs a single --model")
    a.no_echo, a.nudges, a.cache_control = True, 0, "off"
    root = paths.data_root(a.data_root)
    events = select(a, root)
    status = 0
    for model in a.model:
        tag = a.tag or model.split("/")[-1]
        rows = run_model(a, model, tag, events, root, client=client)
        mine = {e["event_id"] for e in events}
        s = summary([r for r in rows if r["event_id"] in mine])
        print(json.dumps({"tag": tag, "model": model, **s}), file=sys.stderr)
        status |= 1 if s["n_errors"] else 0
    return status


if __name__ == "__main__":
    sys.exit(main())
