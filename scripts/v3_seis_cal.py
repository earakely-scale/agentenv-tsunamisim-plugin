#!/usr/bin/env python3
"""Calibration of the seismic model-error term on real earthquakes (docs/v3/seismic_likelihood.md, "Model-error
calibration"): the protocol's event list, the downloads, our synthetics of each event, and the misfit statistics.

Stages (each idempotent; files under RAW, default raw/v3/seiscal/, git-ignored):

  events   ComCat (USGS, public domain): every event 2000-01-01 .. 2026-12-01 with M >= 7.5 and depth <= 70 km whose
           epicentre is within 100 km of a unit source of a V3 zone; its USGS products (finite-fault, moment
           tensor); every M >= 7 within 3 h before to 2 h after it (the window's end) -> RAW/events.json
  stations per event: FDSN station service (level=response) of the open networks (realnoise.NETWORKS without the
           held ones) at the event's time, LH channels -> RAW/<id>/stationxml/<NET>.xml
  fetch    per event: FDSN dataselect of every LH channel of those stations at 5-90 deg, [origin - 1 h, end]
           -> RAW/<id>/mseed/<NET>_<k>.mseed (one request at a time per data centre, Retry-After honoured)
  ffm      per event: the USGS finite-fault model (basic_inversion.param) and the W-phase moment tensor -> RAW/<id>/src/
  prep     per event: every station's Z/N/E at 1 sample/s, response removed to displacement (m), rotated to N/E by
           the channels' azimuths -> RAW/<id>/data.npz
  synth    per event: our synthetics (store v1.1, geocentric geometry, this module's point-source sum) of the finite
           fault and of the moment tensor at the same stations -> RAW/<id>/synth.npz
  misfit   per event, station, component, window and band: SNR, best shift, correlation, amplitude, shape residual
           -> RAW/misfit.jsonl

Requests carry a generic User-Agent. numpy, scipy; obspy for miniSEED and StationXML (prep, stations); the store.

usage: v3_seis_cal.py STAGE [--raw RAW] [--events ID,ID] ...
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

UA = "seis-calibration/0.1"
COMCAT = "https://earthquake.usgs.gov/fdsnws/event/1/query"
ZONES = ("kuril_kamchatka_r14", "japan_trench", "cascadia", "aleutians", "peru_chile")
T0, T1 = "2000-01-01", "2026-12-01"
MIN_MAG, MAX_DEPTH_KM, ZONE_KM = 7.5, 70.0, 100.0
NEIGHBOUR_MAG, BEFORE_S, AFTER_S = 7.0, 3 * 3600.0, 2 * 3600.0
PAUSE_S = 1.0                   # between requests to one service


def http(url: str, body: bytes | None = None, timeout: float = 300.0, tries: int = 6) -> tuple[int, bytes]:
    """(status, body). 5xx, 429 (Retry-After honoured) and dropped connections are retried with a growing pause."""
    req = urllib.request.Request(url, data=body, headers={"User-Agent": UA})
    st = -1
    for attempt in range(tries):
        wait = 20.0 * (attempt + 1)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                out = r.status, r.read()
            time.sleep(PAUSE_S)
            return out
        except urllib.error.HTTPError as e:
            st = e.code
            if e.code < 500 and e.code != 429:
                return e.code, b""
            ra = e.headers.get("Retry-After") if e.headers else None
            if ra and ra.strip().isdigit():
                wait = max(wait, min(float(ra), 900.0))
        except OSError:
            st = -1
        if attempt < tries - 1:
            time.sleep(wait)
    return st, b""


def get_json(url: str) -> dict:
    st, b = http(url)
    if st != 200:
        raise RuntimeError(f"{url}: HTTP {st}")
    return json.loads(b)


def zone_points() -> dict:
    from tsunamisim_v2 import faults, prior
    out = {}
    for z in ZONES:
        b = faults.load_basis(prior.load_params(z)["basis"])
        out[z] = (np.array([u.lat for u in b.sources]), np.array([u.lon for u in b.sources]))
    return out


def km_between(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(np.asarray(lon2) - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.minimum(1.0, np.sqrt(a)))


def stage_events(raw: Path):
    q = {"format": "geojson", "starttime": T0, "endtime": T1, "minmagnitude": MIN_MAG, "maxdepth": MAX_DEPTH_KM,
         "orderby": "time-asc"}
    big = get_json(COMCAT + "?" + urllib.parse.urlencode(q))["features"]
    q7 = {"format": "geojson", "starttime": "1999-12-31", "endtime": "2026-12-02", "minmagnitude": NEIGHBOUR_MAG,
          "orderby": "time-asc"}
    m7 = get_json(COMCAT + "?" + urllib.parse.urlencode(q7))["features"]
    zp = zone_points()
    events = []
    for f in big:
        lon, lat, dep = f["geometry"]["coordinates"]
        zone, dmin = None, np.inf
        for z, (la, lo) in zp.items():
            d = float(km_between(lat, lon, la, lo).min())
            if d < dmin:
                zone, dmin = z, d
        if dmin > ZONE_KM:
            continue
        t = f["properties"]["time"] / 1000.0
        nb = [{"id": g["id"], "mag": g["properties"]["mag"], "dt_s": round(g["properties"]["time"] / 1000.0 - t, 1)}
              for g in m7 if g["id"] != f["id"] and -BEFORE_S <= g["properties"]["time"] / 1000.0 - t <= AFTER_S]
        det = get_json(f["properties"]["detail"])
        prods = det["properties"].get("products", {})
        ff = prods.get("finite-fault", [])
        mt = [p for p in prods.get("moment-tensor", []) if p.get("source") == "us"]
        ev = {"id": f["id"], "time_utc": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t)) + f".{int(t * 1000) % 1000:03d}Z",
              "t": t, "lat": lat, "lon": lon, "depth_km": dep, "mag": f["properties"]["mag"],
              "mag_type": f["properties"]["magType"], "place": f["properties"]["place"], "zone": zone,
              "zone_km": round(dmin, 1), "neighbours_m7": nb,
              "finite_fault": [{"source": p.get("source"), "code": p.get("code"),
                                "files": sorted(k for k in p.get("contents", {}) if k.endswith((".param", ".fsp")))}
                               for p in ff],
              "moment_tensor_us": [{"code": p.get("code"), "type": p["properties"].get("derived-magnitude-type"),
                                    "mag": p["properties"].get("derived-magnitude")} for p in mt]}
        events.append(ev)
        print(ev["time_utc"], ev["id"], ev["mag"], ev["zone"], ev["zone_km"], "ff", len(ff), "mt", len(mt),
              "nb", [(n["mag"], n["dt_s"]) for n in nb], flush=True)
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "events.json").write_text(json.dumps({"query": q, "zone_km": ZONE_KM, "neighbour_mag": NEIGHBOUR_MAG,
                                                 "events": events}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--raw", default=str(ROOT / "raw/v3/seiscal"))
    a = ap.parse_args()
    raw = Path(a.raw)
    {"events": stage_events}[a.stage](raw)


if __name__ == "__main__":
    main()
