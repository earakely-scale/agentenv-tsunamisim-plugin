"""Episode logs (contract section 9): one JSON per episode that holds the task, the policy or model, every wake-up,
every tool call (arguments, virtual time, output), every product, the per-zone level timeline and the score.

The log is deterministic for a deterministic policy (no wall-clock fields) and compact enough for the viewer Space:
tool outputs longer than 4 KB are cut to a 4 KB preview with a marker.

**The text the agent received** (``shown``, run_episode's seismic desk answers): a call row may carry
``shown: {sha256, bytes, text?}``, the exact tool message the model was sent (``tool_text`` of the presented output,
in the shown clock), uncut. A text of at most SHOWN_INLINE_BYTES stays in the row; a longer one is in the episode's
side file ``<log name>.shown.json.gz`` (``shown_path``; schema SHOWN_SCHEMA, each distinct text once, by sha256),
written deterministically (gzip mtime 0). The row's output stays the internal one, cut as before."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

from . import __version__
from . import data as D
from .products import timeline
from .scoring import score_products
from .session import Session

SCHEMA = "tsunamisim-episode/1"
MAX_OUTPUT_BYTES = 4096
TRUNC_MARK = "[truncated: {n} bytes; first {k} shown]"
SHOWN_SCHEMA = "tsunamisim-shown/1"
SHOWN_INLINE_BYTES = MAX_OUTPUT_BYTES         # a longer text the agent received goes to the episode's side file


def tool_text(out) -> str:
    """A tool result as the runner sends it to the model: the tool message's content (scripts/run_episode.py)."""
    return json.dumps(out, separators=(",", ":"))


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def shown_ref(text: str) -> dict:
    """A call row's record of the exact text the agent received: sha256 and size (UTF-8 bytes), and the text itself
    when it is at most SHOWN_INLINE_BYTES (a longer one is in the side file)."""
    n = len(text.encode())
    return {"sha256": _sha256(text), "bytes": n, **({"text": text} if n <= SHOWN_INLINE_BYTES else {})}


def shown_side(event_id: str, tag: str, shown: dict[int, str]) -> dict | None:
    """The side file of an episode: the texts the agent received that are too long for the log, each distinct text
    once, by sha256. None when there is none."""
    long = {_sha256(x): x for x in shown.values() if len(x.encode()) > SHOWN_INLINE_BYTES}
    if not long:
        return None
    return {"schema": SHOWN_SCHEMA, "event_id": event_id, "tag": tag, "texts": dict(sorted(long.items()))}


def shown_path(log_path) -> Path:
    """The side file beside a log: ``<eid>.<tag>.json`` (a run's) or ``.json.gz`` (as published) -> ``.shown.json.gz``."""
    p = Path(log_path)
    for suf in (".json.gz", ".json"):
        if p.name.endswith(suf):
            return p.with_name(p.name[:-len(suf)] + ".shown.json.gz")
    raise ValueError(f"not an episode log name: {p.name}")


def shown_bytes(side: dict) -> bytes:
    """The side file's bytes: compact JSON, gzip level 9, mtime 0 (the same texts give the same bytes)."""
    raw = (json.dumps(side, separators=(",", ":"), ensure_ascii=False) + "\n").encode()
    return gzip.compress(raw, compresslevel=9, mtime=0)


def read_shown(path) -> dict[str, str] | None:
    """The texts of a side file by sha256, each checked against its key; None when there is no file."""
    p = Path(path)
    if not p.exists():
        return None
    side = json.loads(gzip.decompress(p.read_bytes()))
    if side.get("schema") != SHOWN_SCHEMA:
        raise ValueError(f"{p.name}: schema {side.get('schema')!r}, not {SHOWN_SCHEMA}")
    bad = [k for k, x in side["texts"].items() if _sha256(x) != k]
    if bad:
        raise ValueError(f"{p.name}: {len(bad)} text(s) differ from their sha256")
    return side["texts"]


def shown_text(row: dict, texts: dict[str, str] | None = None) -> str | None:
    """The text the agent received for a call row (its own, or the side file's by sha256), or None when the row does
    not keep it or what it names is missing or does not match its sha256 and size."""
    ref = row.get("shown")
    if not isinstance(ref, dict) or not isinstance(ref.get("sha256"), str):
        return None
    x = ref["text"] if "text" in ref else (texts or {}).get(ref["sha256"])
    if not isinstance(x, str) or _sha256(x) != ref["sha256"] or len(x.encode()) != ref.get("bytes"):
        return None
    return x


def truncate(obj, limit: int = MAX_OUTPUT_BYTES):
    """Return obj, or a marker dict with a preview if its compact JSON is longer than `limit` bytes."""
    txt = json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
    n = len(txt.encode())
    if n <= limit:
        return obj
    k = limit - 200
    preview = txt.encode()[:k].decode(errors="ignore")
    return {"_truncated": TRUNC_MARK.format(n=n, k=k), "preview": preview}


def score_session(s: Session) -> dict:
    truth = D.load_truth(s.root, s.event_id)
    return score_products(s.zones, truth, s.products, s.t_start, s.horizon)


def episode_log(s: Session, policy: str, tag: str, *, model: str | None = None, score: bool = True,
                turn_notes: dict | None = None, extra: dict | None = None, shown: dict[int, str] | None = None) -> dict:
    """Build the episode JSON from a finished (or stopped) session. ``shown``: the exact text the agent received for
    some calls, by index in ``s.calls`` (``shown_ref``; the long ones go to the side file, ``shown_side``)."""
    by_turn: dict[int, list] = {}
    for i, c in enumerate(s.calls):
        row = {"name": c["name"], "args": truncate(c["args"]), "t_utc": c["t_utc"], "cost_s": c["cost_s"],
               "output": truncate(c["output"])}
        if "internal_error" in c:                  # the exception behind an internal error (call_tool); not shown
            row["internal_error"] = c["internal_error"]
        if shown and i in shown:
            row["shown"] = shown_ref(shown[i])
        by_turn.setdefault(c["turn"], []).append(row)
    turns = []
    for w in s.wakes:
        row = {"turn": w["turn"], "t_utc": w["t_utc"], "reasons": w["reasons"], "released": w["released"],
               "digest": w["digest"], "calls": by_turn.get(w["turn"], [])}
        note = (turn_notes or {}).get(w["turn"])
        if note:
            row["agent"] = note
        turns.append(row)
    ev = s.event
    log = {
        "schema": SCHEMA, "env": "tsunamisim", "env_version": "v1", "core_version": __version__,
        "task_id": f"tsunamisim-v1/{s.event_id}",
        "event": {k: ev.get(k) for k in ("event_id", "name", "comcat_id", "origin_utc", "lat", "lon", "depth_km",
                                         "mw_final", "split", "place")},
        "policy": policy, "model": model, "tag": tag,
        "settings": {k: v for k, v in s.settings.items() if k != "forecast_module"},
        "t_start_utc": D.epoch_to_iso(s.t_start), "horizon_utc": D.epoch_to_iso(s.horizon),
        "horizon_source": s.horizon_source, "end_utc": D.epoch_to_iso(s.now), "end_reason": s.end_reason,
        "tool_cap_utc": D.epoch_to_iso(s.tool_cap_t) if s.tool_cap_t is not None else None,
        "done": s.done, "n_turns": s.turn, "n_tool_calls": len(s.calls),
        "zones": [{"zone_id": z["zone_id"], "name": z["name"], "region": z["region"], "lat": z["lat"],
                   "lon": z["lon"]} for z in s.zones],
        "turns": turns,
        "products": [{k: p[k] for k in ("seq", "issued_utc", "levels", "headline", "by")} for p in s.products],
        "levels_timeline": timeline(s.products, s.zone_ids, s.t_start, s.horizon),
    }
    if score:
        log["score"] = score_session(s)
    if extra:
        log.update(extra)
    return log


def products_from_log(log: dict) -> list[dict]:
    return [{**p, "t": D.iso_to_epoch(p["issued_utc"])} for p in log["products"]]


def rescore_log(log: dict, data_root=None) -> dict:
    """Score a saved episode log again with the current truth and scorer."""
    root = data_root
    eid = log["event"]["event_id"]
    zones = D.load_zones(root)
    truth = D.load_truth(root, eid)
    return score_products(zones, truth, products_from_log(log), D.iso_to_epoch(log["t_start_utc"]),
                          D.iso_to_epoch(log["horizon_utc"]))


def write_log(log: dict, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(log, separators=(",", ":"), ensure_ascii=False) + "\n")
    return p


PRIVATE_CALL_KEYS = ("internal_error",)     # kept in the run's own log for the maintainer, never published


def _has_private(log: dict) -> bool:
    return any(k in c for t in log.get("turns") or [] for c in t.get("calls") or [] for k in PRIVATE_CALL_KEYS)


def public_log(log: dict) -> dict:
    """The log as the hub's dataset and replays publish it: without PRIVATE_CALL_KEYS in any call row (the exception
    behind an internal error can name local paths). ``log`` itself is not changed."""
    if not _has_private(log):
        return log
    out = dict(log)
    out["turns"] = [{**t, "calls": [{k: v for k, v in c.items() if k not in PRIVATE_CALL_KEYS} for c in t["calls"]]}
                    if t.get("calls") else t for t in log["turns"]]
    return out


def public_log_bytes(raw: bytes) -> bytes:
    """A log file's bytes as published: unchanged when no call row holds a private key (so logs published before keep
    their bytes and sha256), else public_log of it written as write_log writes."""
    log = json.loads(raw)
    if not _has_private(log):
        return raw
    return (json.dumps(public_log(log), separators=(",", ":"), ensure_ascii=False) + "\n").encode()


def result_row(log: dict) -> dict:
    sc = log.get("score") or {}
    return {"task_id": log["task_id"], "event_id": log["event"]["event_id"], "split": log["event"]["split"],
            "policy": log["policy"], "model": log.get("model"), "tag": log["tag"], "end_reason": log["end_reason"],
            "tool_cap_utc": log.get("tool_cap_utc"), "n_turns": log["n_turns"], "n_tool_calls": log["n_tool_calls"], "n_products": len(log["products"]),
            "C": sc.get("C"), "miss": sc.get("miss"), "fa": sc.get("fa"), "fa_zone_hours": sc.get("fa_zone_hours"),
            "C_idle": sc.get("C_idle"), "S_event": sc.get("S_event"), "stratum": sc.get("stratum"),
            "has_truth": sc.get("has_truth")}
