"""Tier-1 episode as a V1 event directory (docs/v2/oracle.md, "Event directories"; docs/v2/PLAN.md, "How a synthetic
episode becomes something the existing Session can play").

A season data root has V1's layout, so ``tsunamisim_core.session.Session(episode_id, data_root=root)`` plays it with
all 12 tools:

    <root>/events.json                       one row per episode (V1 schema)
    <root>/zones.json, gauges_extra.json     V1's files, copied byte for byte
    <root>/events/<episode_id>/
        comcat_versions.json                 the magnitude-stream emulator's rows
        bulletins.json                       [] (decision 6: no bulletins in the M2 slice)
        gauges/<gauge>.json                  real-day record + Tier-1 signal, V1 gauge format
        dart/<station>.json                  real-day 15-min record + signal through the DART emulator, V1 format
        truth.json                           hidden: the verifier's file (the session reads it only for the horizon)

Everything else an episode has (scenario index, slip, site terms, seeds, the real day it came from, oracle tables,
hashes) lives outside the data root, in the season's ``oracle/`` and ``manifest`` files. travel_times.json is not
written: V1's tools never read it, and an ETA table from the true hypocentre would locate the source.

Agent-visible files carry only the keys in ``ALLOWED_KEYS``; ``audit`` checks a root against that list and against
strings that would name the scenario. Files are written with sorted-free, fixed-order JSON so a re-run is
byte-identical.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
from pathlib import Path

import numpy as np

from tsunamisim_core import paths

# events.json's name and place per source zone (the zone of the season's prior parameter file, "zone"). Not shown to the
# agent: no tool reads them (src/tsunamisim_v2/present.py).
ZONE_LABELS = {"kuril_kamchatka": "Kuril-Kamchatka", "japan_trench": "Japan Trench", "peru_chile": "Peru-Chile",
               "aleutians": "Alaska-Aleutian", "cascadia": "Cascadia", "tonga_kermadec": "Tonga-Kermadec"}


def event_name(zone: str = "kuril_kamchatka") -> str:
    return f"Synthetic {ZONE_LABELS[zone]} earthquake"


def event_place(zone: str = "kuril_kamchatka") -> str:
    return f"{ZONE_LABELS[zone]} subduction zone (synthetic Tier-1 event)"


EVENT_NAME = event_name()
EVENT_PLACE = event_place()
DART_SOURCE = "Synthetic Tier-1 signal added to a real NOAA NDBC DART day (TsunamiSim V2 DART emulator)"
DART_COLUMNS = ["t_utc", "height_m", "mode_min", "release_utc"]
DART_UNITS = "height_m: water-column height above the bottom pressure recorder (m)"
DART_RELEASE_MODEL = ("standard 15-min samples in 6-h batches (released at the batch end + latency_s); event-mode "
                      "samples at t + latency_s from the trigger; 1-min samples back-filled before the trigger at "
                      "trigger + latency_s")
HIDDEN = ("truth.json",)

# Keys an agent-visible file may hold, per file kind (nested keys included).
ALLOWED_KEYS = {
    "events": {"event_id", "name", "comcat_id", "origin_utc", "lat", "lon", "depth_km", "mw_final", "split", "place"},
    "comcat": {"release_utc", "source", "product", "code", "origin_utc", "lat", "lon", "depth_km", "mag", "mag_type",
               "strike", "dip", "rake", "review_status", "withheld", "release_suspect"},
    "gauge": {"gauge_id", "name", "lat", "lon", "source", "sensor", "t0_utc", "dt_s", "raw", "tide_agent",
              "tide_agent_method", "latency_s", "licence", "nc"},
    "dart": {"station", "name", "owner", "event_id", "origin_utc", "lat", "lon", "latency_s", "trigger_utc",
             "trigger_basis", "columns", "units", "release_model", "source", "licence", "nc", "samples"},
}
# Words that would point at the scenario or the season's hidden state if they appeared in an agent-visible file
# (matched case-blind on word boundaries).
FORBIDDEN_WORDS = ("scenario", "slip", "catalogue", "catalog", "oracle", "seed", "eps", "site_term", "unit_source",
                   "manifest", "posterior", "realday", "rd-[0-9]{8}", "truth", "v1")
_FORBIDDEN = [(w, re.compile(rf"\b{w}\b", re.IGNORECASE)) for w in FORBIDDEN_WORDS]


# ---------------------------------------------------------------------------------------------- JSON

def _plain(x):
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return [_plain(v) for v in x.tolist()]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return None if not math.isfinite(v) else v
    return x


def dumps(obj, indent: int | None = None) -> bytes:
    """Deterministic JSON bytes: insertion order kept, NaN/inf as null, compact unless ``indent``."""
    seps = (",", ":") if indent is None else (",", ": ")
    return (json.dumps(_plain(obj), ensure_ascii=False, indent=indent, separators=seps, allow_nan=False)
            + "\n").encode("utf-8")


def _write(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    return hashlib.sha256(data).hexdigest()


def _r3(a) -> list:
    return [None if not math.isfinite(float(v)) else round(float(v), 3) for v in np.asarray(a, np.float64)]


# ---------------------------------------------------------------------------------------------- documents

def gauge_doc(rec: dict, raw: np.ndarray) -> dict:
    """A V1 gauge file from a real-day record (``v2_fetch_realdays.gauge_record``) with ``raw`` the record plus
    signal (m, NaN where the real day had no sample)."""
    return {"gauge_id": rec["gauge_id"], "name": rec["name"], "lat": rec["lat"], "lon": rec["lon"],
            "source": rec["source"], "sensor": rec["sensor"], "t0_utc": rec["t0_utc"], "dt_s": rec["dt_s"],
            "raw": _r3(raw), "tide_agent": _r3(rec["tide_agent"]), "tide_agent_method": rec.get("tide_agent_method"),
            "latency_s": rec["latency_s"], "licence": rec.get("licence", ""), "nc": bool(rec.get("nc", False))}


def dart_doc(event_id: str, origin_utc: str, meta: dict, lat: float, lon: float, built: dict,
             latency_s: float) -> dict:
    """A V1 DART file from the emulator's output (``dartsim.emulate``: V1 ``build_samples`` plus its own fields, of
    which only samples and the trigger are kept)."""
    return {"station": meta["station"], "name": meta.get("name", meta["station"]), "owner": meta.get("owner", ""),
            "event_id": event_id, "origin_utc": origin_utc, "lat": round(float(lat), 4), "lon": round(float(lon), 4),
            "latency_s": float(latency_s), "trigger_utc": built.get("trigger_utc"),
            "trigger_basis": built.get("trigger_basis"), "columns": DART_COLUMNS, "units": DART_UNITS,
            "release_model": DART_RELEASE_MODEL, "source": DART_SOURCE, "licence": meta.get("licence", ""),
            "nc": bool(meta.get("nc", False)), "samples": built["samples"]}


def event_row(event_id: str, origin_utc: str, comcat_id: str, final: dict | None,
              zone: str = "kuril_kamchatka") -> dict:
    """events.json row. lat, lon, depth_km and mw_final come from the last solution the magnitude stream releases
    within 24 h (V1 likewise takes ComCat's final solution), never from the true source. name and place name the
    source zone (ZONE_LABELS)."""
    f = final or {}
    return {"event_id": event_id, "name": event_name(zone), "comcat_id": comcat_id, "origin_utc": origin_utc,
            "lat": f.get("lat"), "lon": f.get("lon"), "depth_km": f.get("depth_km"), "mw_final": f.get("mag"),
            "split": "eval", "place": event_place(zone)}


def final_solution(rows: list[dict]) -> dict | None:
    """The latest released origin row with a magnitude (V1's events.json convention), else the latest row."""
    good = [r for r in rows if r.get("product") == "origin" and r.get("mag") is not None and not r.get("withheld")]
    pick = (good or rows or [None])[-1]
    if pick is None:
        return None
    return {"lat": pick.get("lat"), "lon": pick.get("lon"), "depth_km": pick.get("depth_km"), "mag": pick.get("mag")}


# ---------------------------------------------------------------------------------------------- writing

def write_static(root: str | Path, v1_root: str | Path | None = None) -> dict[str, str]:
    """Copy V1's zones.json and gauges_extra.json into a season root (same zones, same gauges)."""
    src = paths.data_root(v1_root)
    out = {}
    for name in ("zones.json", "gauges_extra.json"):
        dst = Path(root) / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / name, dst)
        out[name] = hashlib.sha256(dst.read_bytes()).hexdigest()
    return out


def write_event(root: str | Path, event_id: str, comcat: list[dict], gauges: list[dict], darts: list[dict],
                truth: dict) -> dict[str, str]:
    """Write one episode's folder; returns {relative path: sha256} for every file written. An existing folder is
    replaced whole, so a re-run leaves no stale station file."""
    edir = paths.event_dir(Path(root), event_id)
    if edir.exists():
        shutil.rmtree(edir)
    files = {}
    rel = f"events/{event_id}"
    files[f"{rel}/comcat_versions.json"] = _write(edir / "comcat_versions.json", dumps(comcat, indent=1))
    files[f"{rel}/bulletins.json"] = _write(edir / "bulletins.json", dumps([]))
    for g in sorted(gauges, key=lambda g: g["gauge_id"]):
        name = paths.gauge_filename(g["gauge_id"])
        files[f"{rel}/gauges/{name}"] = _write(edir / "gauges" / name, dumps(g))
    for d in sorted(darts, key=lambda d: d["station"]):
        files[f"{rel}/dart/{d['station']}.json"] = _write(edir / "dart" / f"{d['station']}.json", dumps(d))
    files[f"{rel}/truth.json"] = _write(edir / "truth.json", dumps(truth, indent=1))
    return files


def write_events_index(root: str | Path, rows: list[dict]) -> str:
    """events.json, sorted by event id (a season's row order then says nothing about episode order)."""
    rows = sorted(rows, key=lambda r: r["event_id"])
    return _write(Path(root) / "events.json", dumps(rows, indent=1))


# ---------------------------------------------------------------------------------------------- audit

def agent_visible_files(root: str | Path) -> list[Path]:
    """Every file under the data root except the hidden verifier files."""
    return sorted(p for p in Path(root).rglob("*") if p.is_file() and p.name not in HIDDEN
                  and not p.name.endswith(".tmp"))


def _keys(obj, out: set):
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.add(k)
            _keys(v, out)
    elif isinstance(obj, list):
        for v in obj:
            if isinstance(v, (dict, list)):
                _keys(v, out)
    return out


def _kind(p: Path, root: Path) -> str | None:
    r = p.relative_to(root).parts
    if r == ("events.json",):
        return "events"
    if len(r) == 3 and r[0] == "events" and r[2] == "comcat_versions.json":
        return "comcat"
    if len(r) == 4 and r[0] == "events" and r[2] == "gauges":
        return "gauge"
    if len(r) == 4 and r[0] == "events" and r[2] == "dart":
        return "dart"
    return None


def audit(root: str | Path, needles: list[str] = ()) -> list[str]:
    """Problems in a season root's agent-visible files: unexpected files, keys outside ``ALLOWED_KEYS``, forbidden
    words, and any of ``needles`` (strings that would identify the scenario, e.g. the catalogue tag or a seed). The
    copied V1 files (zones.json, gauges_extra.json) and the empty bulletins are checked against V1 byte for byte by
    the caller. Returns [] when clean."""
    root = Path(root)
    probs = []
    for p in agent_visible_files(root):
        rel = p.relative_to(root).as_posix()
        if rel in ("zones.json", "gauges_extra.json"):
            continue
        if p.name == "bulletins.json":
            if p.read_bytes() != dumps([]):
                probs.append(f"{rel}: bulletins not empty")
            continue
        kind = _kind(p, root)
        if kind is None:
            probs.append(f"{rel}: unexpected agent-visible file")
            continue
        text = p.read_text()
        doc = json.loads(text)
        extra = _keys(doc, set()) - ALLOWED_KEYS[kind]
        if extra:
            probs.append(f"{rel}: keys {sorted(extra)} not allowed")
        for w, rx in _FORBIDDEN:
            if rx.search(text):
                probs.append(f"{rel}: contains {w!r}")
        for n in needles:
            if n and n in text:
                probs.append(f"{rel}: contains {n!r}")
    return probs
