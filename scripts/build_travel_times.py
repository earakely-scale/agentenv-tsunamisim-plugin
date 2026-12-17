#!/usr/bin/env python3
"""Write data/v1/events/<event_id>/travel_times.json from the forecast engine's travel-time field.

For each event the field is computed for the final epicentre and magnitude in events.json (lat, lon, mw_final,
origin_utc), exactly as ``tsunamisim_core.forecast.travel_time_field`` does at run time (rounded to 0.1, seeded
within L/2). Points:
  zones   every zone in zones.json (zone lat/lon),
  gauges  every gauge file in the event's gauges/ folder, every gauge listed by a zone (at the gauge file's
          coordinates when present, else the zone's), and every entry of gauges_extra.json,
  darts   every DART file in the event's dart/ folder.
Output (contract section 3): {"zones": {id: eta_utc}, "gauges": {id: eta_utc}, "darts": {station: eta_utc},
"meta": {...}}; unreachable points get null. Manifest rows go to data/v1/manifest.d/forecast.json.

Usage: .venv/bin/python scripts/build_travel_times.py [--data DIR] [--events id1,id2] [--no-manifest]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsunamisim_core import forecast as F
from tsunamisim_core.geo import load_bathy

SOURCE = "Derived: TsunamiSimEnv forecast engine travel-time field (Dijkstra on the 0.25 deg ETOPO 2022 grid)"
SOURCE_URL = "https://github.com/earakely-scale/agentenv-tsunamisim-plugin/blob/main/scripts/build_travel_times.py"
LICENCE = ("Apache-2.0 (derived; input bathymetry NOAA NCEI ETOPO 2022, public domain; event origins USGS ComCat, "
           "public domain)")


def _load(p: Path, default):
    return json.loads(p.read_text()) if p.exists() else default


def event_points(data: Path, event_id: str, zones: list[dict], extras: list[dict]) -> dict[str, list[dict]]:
    edir = data / "events" / event_id
    gauge_files = {}
    for gp in sorted((edir / "gauges").glob("*.json")) if (edir / "gauges").is_dir() else []:
        g = json.loads(gp.read_text())
        if g.get("lat") is not None and g.get("lon") is not None:
            gauge_files[str(g["gauge_id"])] = (float(g["lat"]), float(g["lon"]))
    gauges: dict[str, tuple[float, float]] = dict(gauge_files)
    for z in zones:
        for gid in z.get("gauges", []):
            gauges.setdefault(str(gid), (float(z["lat"]), float(z["lon"])))
    for e in extras:
        if e.get("lat") is not None and e.get("lon") is not None:
            gauges.setdefault(str(e["gauge_id"]), (float(e["lat"]), float(e["lon"])))
    darts = []
    for dp in sorted((edir / "dart").glob("*.json")) if (edir / "dart").is_dir() else []:
        d = json.loads(dp.read_text())
        if d.get("lat") is not None and d.get("lon") is not None:
            darts.append({"id": str(d["station"]), "lat": float(d["lat"]), "lon": float(d["lon"]), "kind": "dart"})
    return {
        "zones": [{"id": z["zone_id"], "lat": float(z["lat"]), "lon": float(z["lon"]), "kind": "zone"} for z in zones],
        "gauges": [{"id": k, "lat": v[0], "lon": v[1], "kind": "gauge"} for k, v in sorted(gauges.items())],
        "darts": sorted(darts, key=lambda d: d["id"]),
    }


def build_event(data: Path, ev: dict, zones: list[dict], extras: list[dict], params: dict) -> dict:
    src = {"origin_utc": ev["origin_utc"], "lat": float(ev["lat"]), "lon": float(ev["lon"]),
           "mag": float(ev["mw_final"])}
    pts = event_points(data, ev["event_id"], zones, extras)
    out = {k: F.travel_times(src, v, params) for k, v in pts.items()}
    grid = load_bathy()
    out["meta"] = {
        "engine": params.get("version"),
        "source": {"origin_utc": ev["origin_utc"], "lat": src["lat"], "lon": src["lon"], "mw": src["mag"],
                   "basis": "events.json final epicentre"},
        "field_key": list(F.field_key(src["lat"], src["lon"], src["mag"])),
        "field_tag": F.field_tag(grid, params),
        "bathy": grid.meta.get("source"),
    }
    return out


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def static_rows() -> list[dict]:
    """Manifest rows for the engine's own data files (bathymetry grid, parameters)."""
    out = []
    bathy = ROOT / "data" / "v1" / "bathy" / "global_0p25.npz"
    if bathy.exists():
        meta = load_bathy(str(bathy)).meta
        out.append({"path": str(bathy.relative_to(ROOT)), "sha256": sha256(bathy), "bytes": bathy.stat().st_size,
                    "source": meta.get("source"), "source_url": meta.get("source_url"),
                    "licence": meta.get("licence"), "nc": False})
    params = ROOT / "data" / "v1" / "forecast_params.json"
    if params.exists():
        out.append({"path": str(params.relative_to(ROOT)), "sha256": sha256(params), "bytes": params.stat().st_size,
                    "source": "TsunamiSimEnv forecast engine parameters (defaults in docs/forecast-v1.md; the "
                              "calibration block is fitted by tsunamisim_core.forecast.calibrate on dev events only)",
                    "source_url": "https://github.com/earakely-scale/agentenv-tsunamisim-plugin/blob/main/docs/"
                                  "forecast-v1.md",
                    "licence": "Apache-2.0", "nc": False})
    return out


def update_manifest(rows: list[dict]) -> None:
    mpath = ROOT / "data" / "v1" / "manifest.d" / "forecast.json"
    old = _load(mpath, [])
    paths = {r["path"] for r in rows}
    merged = [r for r in old if r["path"] not in paths] + rows
    merged.sort(key=lambda r: r["path"])
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(merged, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data" / "v1"))
    ap.add_argument("--events", default=None, help="comma-separated event ids (default: all)")
    ap.add_argument("--no-manifest", action="store_true")
    ap.add_argument("--allow-missing-zones", action="store_true")
    ap.add_argument("--manifest-only", action="store_true",
                    help="only refresh the manifest rows for the bathymetry and forecast_params.json")
    a = ap.parse_args()
    data = Path(a.data)
    if a.manifest_only:
        update_manifest(static_rows())
        return
    events = json.loads((data / "events.json").read_text())
    zones = _load(data / "zones.json", [])
    extras = _load(data / "gauges_extra.json", [])
    if not zones and not a.allow_missing_zones:
        sys.exit(f"no zones in {data / 'zones.json'}; build zones first (or pass --allow-missing-zones)")
    want = set(a.events.split(",")) if a.events else None
    params = F.load_params()
    rows = []
    for ev in events:
        if want and ev["event_id"] not in want:
            continue
        out = build_event(data, ev, zones, extras, params)
        p = data / "events" / ev["event_id"] / "travel_times.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
        n = {k: len(out[k]) for k in ("zones", "gauges", "darts")}
        nnull = sum(v is None for k in ("zones", "gauges", "darts") for v in out[k].values())
        print(f"{ev['event_id']}: {n} ({nnull} unreachable) -> {p}")
        try:
            rel = str(p.resolve().relative_to(ROOT))
        except ValueError:
            rel = str(p)
        rows.append({"path": rel, "sha256": sha256(p), "bytes": p.stat().st_size, "source": SOURCE,
                     "source_url": SOURCE_URL, "licence": LICENCE, "nc": False})
    if rows and not a.no_manifest and data.resolve() == (ROOT / "data" / "v1").resolve():
        update_manifest(rows + static_rows())


if __name__ == "__main__":
    main()
