"""Load and validate the shipped data (contract sections 1-3) and convert times.

Every time in JSON is an ISO-8601 UTC string ending in Z; code works in epoch seconds (float). Nothing here hides data
from the agent: visibility is the session's job (session.py). `truth.json` and `operator.json` are loaded only by
their own functions, which the session and tools never call."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from . import paths

LEVEL_NAMES = {0: "none", 1: "advisory", 2: "warning", 3: "major warning"}
THRESHOLDS_M = (0.3, 1.0, 3.0)


class DataError(ValueError):
    """A shipped data file is missing or does not match the contract."""


# ---------------------------------------------------------------- time helpers

def iso_to_epoch(s: str | float | None) -> float | None:
    """`2011-03-11T05:46:24Z` -> 1299822384.0. Numbers pass through; None stays None."""
    if s is None:
        return None
    if isinstance(s, (int, float)):
        return float(s)
    txt = s.strip()
    if txt.endswith("Z"):
        txt = txt[:-1] + "+00:00"
    dt = datetime.fromisoformat(txt)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.timestamp()


def epoch_to_iso(t: float | None) -> str | None:
    """1299822384.0 -> `2011-03-11T05:46:24Z` (rounded to the second)."""
    if t is None or (isinstance(t, float) and math.isnan(t)):
        return None
    return datetime.fromtimestamp(round(float(t)), tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def minutes_between(a: float, b: float) -> float:
    return round((b - a) / 60.0, 2)


def load_json(path: str | Path):
    p = Path(path)
    if not p.exists():
        raise DataError(f"missing data file: {p}")
    with p.open() as f:
        return json.load(f)


def _req(row: dict, keys: tuple[str, ...], what: str) -> None:
    missing = [k for k in keys if k not in row]
    if missing:
        raise DataError(f"{what}: missing {missing}")


def _arr(values) -> np.ndarray:
    return np.array([np.nan if v is None else float(v) for v in values], dtype=float)


# ---------------------------------------------------------------- events, zones, extra gauges

EVENT_KEYS = ("event_id", "name", "comcat_id", "origin_utc", "lat", "lon", "depth_km", "mw_final", "split", "place")
ZONE_KEYS = ("zone_id", "name", "region", "country", "lat", "lon", "gauges", "M_de", "A_de_per_hour")
# Per-zone cost coefficients (decision D2, written by scripts/derive_weights.py --write-zones): M_de [3] de per full
# miss of each threshold, A_de_per_hour [3] de per needless zone-hour at level >= k; E1, E2, E3 the exposures (people).
ZONE_COST_KEYS = ("M_de", "A_de_per_hour")
ZONE_EXPOSURE_KEYS = ("E1", "E2", "E3")


def load_events(root: str | Path | None = None) -> list[dict]:
    rows = load_json(paths.data_root(root) / "events.json")
    if not isinstance(rows, list):
        raise DataError("events.json must be a list")
    seen = set()
    for r in rows:
        _req(r, EVENT_KEYS, f"event {r.get('event_id')}")
        if r["split"] not in ("dev", "showcase", "eval"):
            raise DataError(f"event {r['event_id']}: bad split {r['split']}")
        if r["event_id"] in seen:
            raise DataError(f"duplicate event {r['event_id']}")
        seen.add(r["event_id"])
    return rows


def get_event(root: str | Path | None, event_id: str) -> dict:
    for r in load_events(root):
        if r["event_id"] == event_id:
            return r
    raise DataError(f"unknown event {event_id}")


def load_zones(root: str | Path | None = None) -> list[dict]:
    rows = load_json(paths.data_root(root) / "zones.json")
    if not isinstance(rows, list) or not rows:
        raise DataError("zones.json must be a non-empty list")
    seen = set()
    for z in rows:
        _req(z, ZONE_KEYS, f"zone {z.get('zone_id')}")
        if z["region"] not in ("hawaii", "intl"):
            raise DataError(f"zone {z['zone_id']}: bad region {z['region']}")
        if not isinstance(z["gauges"], list):
            raise DataError(f"zone {z['zone_id']}: gauges must be a list")
        if z["zone_id"] in seen:
            raise DataError(f"duplicate zone {z['zone_id']}")
        seen.add(z["zone_id"])
        for k in ZONE_COST_KEYS:
            v = z[k]
            if not (isinstance(v, list) and len(v) == 3 and all(
                    isinstance(x, (int, float)) and not isinstance(x, bool) and np.isfinite(x) and x >= 0 for x in v)):
                raise DataError(f"zone {z['zone_id']}: {k} must be a list of 3 finite numbers >= 0")
    return rows


def load_gauges_extra(root: str | Path | None = None) -> list[dict]:
    """NTWC-area gauges the agent may read but which are never scored. Optional file; [] when absent."""
    p = paths.data_root(root) / "gauges_extra.json"
    if not p.exists():
        return []
    rows = load_json(p)
    if isinstance(rows, dict):
        rows = rows.get("gauges", [])
    out = []
    for r in rows:
        out.append({"gauge_id": r} if isinstance(r, str) else dict(r))
    for r in out:
        if "gauge_id" not in r:
            raise DataError("gauges_extra.json: a row has no gauge_id")
    return out


# ---------------------------------------------------------------- per-event files

@dataclass
class Gauge:
    gauge_id: str
    name: str
    lat: float
    lon: float
    source: str
    sensor: str
    t0: float
    dt: float
    raw: np.ndarray
    tide: np.ndarray
    latency_s: float
    licence: str = ""
    nc: bool = False

    @property
    def t(self) -> np.ndarray:
        return self.t0 + self.dt * np.arange(len(self.raw), dtype=float)


@dataclass
class Dart:
    station: str
    lat: float
    lon: float
    t: np.ndarray
    height: np.ndarray
    mode: np.ndarray
    release: np.ndarray
    latency_s: float
    trigger: float | None
    tide: np.ndarray | None = None   # optional per-sample pre-event tide fit shipped in the file


@dataclass
class EventData:
    event: dict
    path: Path
    comcat: list[dict] = field(default_factory=list)
    bulletins: list[dict] = field(default_factory=list)
    gauges: dict[str, Gauge] = field(default_factory=dict)
    darts: dict[str, Dart] = field(default_factory=dict)
    travel_times: dict = field(default_factory=dict)   # {"zones"|"gauges"|"darts": {id: epoch}}

    @property
    def event_id(self) -> str:
        return self.event["event_id"]

    @property
    def origin(self) -> float:
        return iso_to_epoch(self.event["origin_utc"])


COMCAT_KEYS = ("release_utc", "source", "product", "lat", "lon", "depth_km", "mag", "mag_type")


def load_comcat(edir: Path) -> list[dict]:
    p = edir / "comcat_versions.json"
    if not p.exists():
        return []
    rows = load_json(p)
    for v in rows:
        _req(v, COMCAT_KEYS, f"{p.name} row")
        v["_release"] = iso_to_epoch(v["release_utc"])
    rows.sort(key=lambda v: v["_release"])   # stable: ties keep file order
    return rows


def load_bulletins(edir: Path) -> list[dict]:
    p = edir / "bulletins.json"
    if not p.exists():
        return []
    rows = load_json(p)
    if isinstance(rows, dict):
        rows = rows.get("bulletins", [])
    for b in rows:
        _req(b, ("issued_utc", "center", "text"), f"{p.name} row")
        b["_issued"] = iso_to_epoch(b["issued_utc"])
        b.setdefault("pil", "")
        b.setdefault("headline", "")
    rows.sort(key=lambda b: b["_issued"])
    return rows


def load_gauge_file(p: Path) -> Gauge:
    g = load_json(p)
    _req(g, ("gauge_id", "t0_utc", "dt_s", "raw", "tide_agent", "latency_s"), p.name)
    raw, tide = _arr(g["raw"]), _arr(g["tide_agent"])
    if raw.shape != tide.shape:
        raise DataError(f"{p.name}: raw and tide_agent lengths differ ({raw.size} vs {tide.size})")
    if float(g["dt_s"]) <= 0:
        raise DataError(f"{p.name}: dt_s must be positive")
    return Gauge(gauge_id=g["gauge_id"], name=g.get("name", g["gauge_id"]), lat=float(g.get("lat", np.nan)),
                 lon=float(g.get("lon", np.nan)), source=g.get("source", g["gauge_id"].split(":")[0]),
                 sensor=str(g.get("sensor", "")), t0=iso_to_epoch(g["t0_utc"]), dt=float(g["dt_s"]),
                 raw=raw, tide=tide, latency_s=float(g["latency_s"]), licence=g.get("licence", ""),
                 nc=bool(g.get("nc", False)))


def load_dart_file(p: Path) -> Dart:
    d = load_json(p)
    _req(d, ("station", "samples", "latency_s"), p.name)
    lat_s = float(d["latency_s"])
    t, h, mode, rel = [], [], [], []
    for s in d["samples"]:
        if len(s) < 3:
            raise DataError(f"{p.name}: a sample has fewer than 3 columns")
        ts = iso_to_epoch(s[0])
        t.append(ts)
        h.append(np.nan if s[1] is None else float(s[1]))
        mode.append(float(s[2]))
        rel.append(iso_to_epoch(s[3]) if len(s) > 3 and s[3] is not None else ts + lat_s)
    order = np.argsort(np.array(t, dtype=float), kind="stable")
    tide = d.get("tide_agent")
    tide_arr = _arr(tide)[order] if isinstance(tide, list) and len(tide) == len(t) else None
    return Dart(station=str(d["station"]), lat=float(d.get("lat", np.nan)), lon=float(d.get("lon", np.nan)),
                t=np.array(t, dtype=float)[order], height=np.array(h, dtype=float)[order],
                mode=np.array(mode, dtype=float)[order], release=np.array(rel, dtype=float)[order],
                latency_s=lat_s, trigger=iso_to_epoch(d.get("trigger_utc")), tide=tide_arr)


def load_travel_times(edir: Path) -> dict:
    p = edir / "travel_times.json"
    out = {"zones": {}, "gauges": {}, "darts": {}}
    if not p.exists():
        return out
    tt = load_json(p)
    for k in out:
        for i, v in (tt.get(k) or {}).items():
            out[k][i] = iso_to_epoch(v)
    return out


def load_event_data(root: str | Path | None, event_id: str) -> EventData:
    root = paths.data_root(root)
    ev = get_event(root, event_id)
    edir = paths.event_dir(root, event_id)
    if not edir.exists():
        raise DataError(f"no event folder {edir}")
    gauges = {}
    gdir = edir / "gauges"
    if gdir.exists():
        for p in sorted(gdir.glob("*.json")):
            g = load_gauge_file(p)
            gauges[g.gauge_id] = g
    darts = {}
    ddir = edir / "dart"
    if ddir.exists():
        for p in sorted(ddir.glob("*.json")):
            d = load_dart_file(p)
            darts[d.station] = d
    return EventData(event=ev, path=edir, comcat=load_comcat(edir), bulletins=load_bulletins(edir),
                     gauges=gauges, darts=darts, travel_times=load_travel_times(edir))


# ---------------------------------------------------------------- hidden files (verifier and references only)

def load_truth(root: str | Path | None, event_id: str) -> dict | None:
    p = paths.event_dir(paths.data_root(root), event_id) / "truth.json"
    if not p.exists():
        return None
    t = load_json(p)
    if "zones" not in t:
        raise DataError(f"{p}: no zones")
    for zid, z in t["zones"].items():
        _req(z, ("observed",), f"truth zone {zid}")
    return t


def load_operator(root: str | Path | None, event_id: str) -> dict | None:
    p = paths.event_dir(paths.data_root(root), event_id) / "operator.json"
    if not p.exists():
        return None
    op = load_json(p)
    for pr in op.get("products", []):
        _req(pr, ("issued_utc", "levels"), "operator product")
    return op


# ---------------------------------------------------------------- bulletin-derived solutions (pre-2014 events)

_MAG_RE = re.compile(r"MAGNITUDE\s*-\s*([0-9]+(?:\.[0-9])?)")
_LOC_RE = re.compile(r"LOCATION\s*-\s*([0-9]+(?:\.[0-9]+)?)\s+(NORTH|SOUTH)\s+([0-9]+(?:\.[0-9]+)?)\s+(EAST|WEST)")
_DEP_RE = re.compile(r"DEPTH\s*-\s*[0-9]+\s*MILES/\s*([0-9]+)\s*KM")
_DEP_MI_RE = re.compile(r"DEPTH\s*-\s*([0-9]+)\s*MILES(?!\s*/)")   # 2006-2007 bulletins give miles only
_UTC_RE = re.compile(r"([0-9]{4})\s+UTC\s+([A-Z]{3})\s+([0-9]{1,2})\s+([0-9]{4})")
_MONTHS = {m: i for i, m in enumerate(("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV",
                                       "DEC"), start=1)}


def parse_bulletin_parameters(text: str) -> dict | None:
    """The PRELIMINARY EARTHQUAKE PARAMETERS block of an NTWC bulletin, or None if it has none."""
    i = text.find("EARTHQUAKE PARAMETERS")
    if i < 0:
        return None
    block = text[i:i + 900]
    m, loc = _MAG_RE.search(block), _LOC_RE.search(block)
    if not (m and loc):
        return None
    lat = float(loc.group(1)) * (1 if loc.group(2) == "NORTH" else -1)
    lon = float(loc.group(3)) * (1 if loc.group(4) == "EAST" else -1)
    d = _DEP_RE.search(block)
    depth = float(d.group(1)) if d else None
    if depth is None:
        dm = _DEP_MI_RE.search(block)
        depth = float(round(int(dm.group(1)) * 1.609344)) if dm else None
    u = _UTC_RE.search(block)
    origin = None
    if u:
        hhmm, mon, day, year = u.groups()
        origin = f"{year}-{_MONTHS.get(mon, 1):02d}-{int(day):02d}T{hhmm[:2]}:{hhmm[2:]}:00Z"
    return {"mag": float(m.group(1)), "lat": lat, "lon": lon, "depth_km": depth, "origin_utc": origin}


def bulletin_solutions(bulletins: list[dict]) -> list[dict]:
    """Earthquake solutions read from the NTWC bulletins' parameter blocks, one per change, released at the bulletin's
    issue time. Used only for events whose ComCat history has no solution released in real time (2006-2012 events:
    ComCat re-released every version in 2014 or later). These are the parameters the warning centres actually
    broadcast at the time, so nothing is made up; the source is marked 'at-bulletin'."""
    out, last = [], None
    for b in sorted(bulletins, key=lambda b: b["_issued"]):
        if b.get("center") != "NTWC":
            continue
        p = parse_bulletin_parameters(b.get("text") or "")
        if p is None:
            continue
        key = (p["mag"], p["lat"], p["lon"], p["depth_km"])
        if key == last:
            continue
        last = key
        out.append({"release_utc": b["issued_utc"], "_release": b["_issued"], "source": "at-bulletin",
                    "product": "bulletin-parameters", "lat": p["lat"], "lon": p["lon"], "depth_km": p["depth_km"],
                    "mag": p["mag"], "mag_type": "M", "origin_utc": p["origin_utc"],
                    "bulletin": b.get("product_id")})
    return out
