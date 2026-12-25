#!/usr/bin/env python3
"""The seismic desk's fixed station set (decision T3 B; docs/v3/seismic_tools.md, 5.7): one set of well-spread
stations that every episode uses, for the agent's tools and the oracle's likelihood alike.

The rule (deterministic; every number below is a constant of this script):

1. Station-days. A usable station (realnoise.usable: open network, not restricted) counts as up on a real day when
   its day summary (scripts/v3_fetch_seisnoise.py extract -> <D>.json) has both bands, each with at least
   MIN_SHARE of its samples over the day's span, and the W channel's epoch passes ga-wphase's response test
   (book wphase_misfit <= MAX_MISFIT %). A station's availability is its share of the real days it is up.
2. Candidates: availability >= MIN_AVAIL.
3. Cells: for each zone's three unit-source epicentres (V2's bases, 6 zones x 3), epicentral distance bands
   DIST_BANDS_DEG x azimuth sectors of AZ_SECTOR_DEG. W-phase reads 5-90 degrees; the P window 30-90.
4. Coverage, LHZ first: greedily add the candidate that brings the most cells closer to COVER_K stations (each cell
   counts up to COVER_K), first among stations whose W channel is LHZ on every up day, then among the rest for the
   cells LHZ stations cannot reach. Ties: higher availability, then the station id.
5. Spread: while fewer than N_TARGET, add the candidate farthest (great circle) from the set, ties as above.

Outputs the set, its per-epicentre coverage and, for every real day, how many of the set were up and how many cells
had at least one station up.

usage: v3_seis_stations.py BOOK_JSON EPICENTRES_JSON OUT_JSON DAY_JSON [DAY_JSON ...]
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tsunamisim_v3.seismic import realnoise as RN

MIN_SHARE = 0.9
MAX_MISFIT = 5.0
MIN_AVAIL = 0.8
DIST_BANDS_DEG = ((5.0, 30.0), (30.0, 60.0), (60.0, 90.0))
AZ_SECTOR_DEG = 30.0
COVER_K = 2
N_TARGET = 120


def dist_az(lat1, lon1, lat2, lon2) -> tuple[float, float]:
    """Great-circle distance (degrees) and azimuth (degrees from north) from point 1 to point 2 on a sphere."""
    p1, p2, dl = math.radians(lat1), math.radians(lat2), math.radians(lon2 - lon1)
    c = math.sin(p1) * math.sin(p2) + math.cos(p1) * math.cos(p2) * math.cos(dl)
    d = math.degrees(math.acos(max(-1.0, min(1.0, c))))
    az = math.degrees(math.atan2(math.sin(dl) * math.cos(p2),
                                 math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)))
    return d, az % 360.0


def cell_of(d: float, az: float) -> int | None:
    for i, (a, b) in enumerate(DIST_BANDS_DEG):
        if a <= d < b or (i == len(DIST_BANDS_DEG) - 1 and d == b):
            return i * round(360 / AZ_SECTOR_DEG) + int(az // AZ_SECTOR_DEG)
    return None


def epoch_at(book: list[dict], net: str, sta: str, loc: str, cha: str, t: float) -> dict | None:
    for e in book:
        if (e["net"], e["sta"], e["loc"], e["cha"]) == (net, sta, loc, cha) and e["start"] <= t and (
                e["end"] is None or e["end"] > t):
            return e
    return None


def station_days(book: list[dict], days: list[dict]) -> tuple[dict, dict, dict]:
    """{sid: [up per day]}, {sid: [W channel is LHZ per up day]}, {sid: (lat, lon)}."""
    idx: dict = {}
    for e in book:
        idx.setdefault((e["net"], e["sta"], e["loc"], e["cha"]), []).append(e)
    up, lhz, pos = {}, {}, {}
    for k, day in enumerate(days):
        t = (day["span"][0] + day["span"][1]) / 2.0
        for sid, bands in day["stations"].items():
            net, sta = sid.split(".")
            if not RN.usable({"net": net, "sta": sta}):
                continue
            up.setdefault(sid, [False] * len(days))
            lhz.setdefault(sid, [])
            w, p = bands.get("w"), bands.get("p")
            if not w or not p or w.get("share", 0) < MIN_SHARE or p.get("share", 0) < MIN_SHARE:
                continue
            eps = [e for e in idx.get((net, sta, w["loc"], w["cha"]), [])
                   if e["start"] <= t and (e["end"] is None or e["end"] > t)]
            if not eps or eps[0].get("wphase_misfit") is None or eps[0]["wphase_misfit"] > MAX_MISFIT:
                continue
            up[sid][k] = True
            lhz[sid].append(w["cha"] == "LHZ")
            pos[sid] = (eps[0]["lat"], eps[0]["lon"])
    return up, lhz, pos


def select(cands: list[str], avail: dict, lhz_all: dict, pos: dict, epis: list[tuple[str, float, float]]) -> dict:
    cells = {sid: {(j, c) for j, (_z, la, lo) in enumerate(epis)
                   if (c := cell_of(*dist_az(la, lo, *pos[sid]))) is not None} for sid in cands}
    count: dict = {}
    chosen, stage = [], {}

    def gain(sid):
        return sum(1 for c in cells[sid] if count.get(c, 0) < COVER_K)

    for tier in ("lhz", "other"):
        pool = [s for s in cands if (lhz_all[s] if tier == "lhz" else not lhz_all[s])]
        while True:
            best = max((s for s in pool if s not in stage), key=lambda s: (gain(s), avail[s], s), default=None)
            if best is None or gain(best) == 0:
                break
            chosen.append(best)
            stage[best] = f"coverage-{tier}"
            for c in cells[best]:
                count[c] = count.get(c, 0) + 1
    xyz = {s: np.array([math.cos(math.radians(pos[s][0])) * math.cos(math.radians(pos[s][1])),
                        math.cos(math.radians(pos[s][0])) * math.sin(math.radians(pos[s][1])),
                        math.sin(math.radians(pos[s][0]))]) for s in cands}
    while len(chosen) < N_TARGET:
        rest = [s for s in cands if s not in stage]
        if not rest:
            break
        far = {s: min(math.degrees(math.acos(max(-1.0, min(1.0, float(xyz[s] @ xyz[c]))))) for c in chosen)
               for s in rest}
        best = max(rest, key=lambda s: (round(far[s], 6), avail[s], s))
        chosen.append(best)
        stage[best] = "spread"
    return {"chosen": chosen, "stage": stage, "cells": cells}


def main():
    book_path, epi_path, out_path = (Path(p) for p in sys.argv[1:4])
    day_paths = [Path(p) for p in sys.argv[4:]]
    book = json.loads(book_path.read_text())["epochs"]
    days = sorted((json.loads(p.read_text()) for p in day_paths), key=lambda d: d["day"])
    epis = [(z, p["lat"], p["lon"]) for z, pts in sorted(json.loads(epi_path.read_text()).items()) for p in pts]
    up, lhz, pos = station_days(book, days)
    avail = {s: sum(v) / len(days) for s, v in up.items()}
    cands = sorted(s for s in up if avail[s] >= MIN_AVAIL and s in pos)
    lhz_all = {s: all(lhz[s]) for s in cands}
    sel = select(cands, avail, lhz_all, pos, epis)
    chosen = sel["chosen"]
    n_cells = len(DIST_BANDS_DEG) * round(360 / AZ_SECTOR_DEG)
    reach = {(j, c) for s in up if s in pos for j, (_z, la, lo) in enumerate(epis)
             if (c := cell_of(*dist_az(la, lo, *pos[s]))) is not None}
    per_epi = []
    for j, (z, la, lo) in enumerate(epis):
        cov = [sum(1 for s in chosen if (j, c) in sel["cells"][s]) for c in range(n_cells)]
        dists = sorted(dist_az(la, lo, *pos[s])[0] for s in chosen)
        per_epi.append({"zone": z, "lat": la, "lon": lo,
                        "cells_reachable_by_any_station": sum(1 for c in range(n_cells) if (j, c) in reach),
                        "cells_covered": sum(1 for x in cov if x >= 1),
                        "cells_covered_twice": sum(1 for x in cov if x >= 2),
                        "stations_5_90_deg": sum(1 for d in dists if 5.0 <= d <= 90.0),
                        "stations_30_90_deg": sum(1 for d in dists if 30.0 <= d <= 90.0)})
    per_day = []
    for k, day in enumerate(days):
        n_up = sum(1 for s in chosen if up[s][k])
        covered = sum(1 for j in range(len(epis)) for c in range(n_cells)
                      if any(up[s][k] and (j, c) in sel["cells"][s] for s in chosen))
        per_day.append({"day": day["day"], "stations_up": n_up, "cells_with_a_station_up": covered})
    ups = np.array([d["stations_up"] for d in per_day])
    out = {"description": "The seismic desk's fixed station set (decision T3 B), by the rule in "
                          "scripts/v3_seis_stations.py (docs/v3/seismic_tools.md, 5.7).",
           "rule": {"min_share": MIN_SHARE, "max_wphase_misfit_percent": MAX_MISFIT, "min_availability": MIN_AVAIL,
                    "distance_bands_deg": DIST_BANDS_DEG, "azimuth_sector_deg": AZ_SECTOR_DEG, "cover_k": COVER_K,
                    "n_target": N_TARGET},
           "inputs": {"book_sha256": hashlib.sha256(book_path.read_bytes()).hexdigest(), "real_days": len(days),
                      "first_day": days[0]["day"], "last_day": days[-1]["day"],
                      "stations_seen": len(up), "candidates": len(cands)},
           "stations": [{"id": s, "lat": pos[s][0], "lon": pos[s][1], "availability": round(avail[s], 4),
                         "w_lhz_every_up_day": lhz_all[s], "stage": sel["stage"][s]} for s in chosen],
           "per_epicentre": per_epi,
           "per_day_summary": {"stations_up_min": int(ups.min()), "stations_up_p05": float(np.quantile(ups, 0.05)),
                               "stations_up_median": float(np.median(ups)), "stations_up_max": int(ups.max())},
           "per_day": per_day}
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    stages = {}
    for s in chosen:
        stages[sel["stage"][s]] = stages.get(sel["stage"][s], 0) + 1
    nets = {}
    for s in chosen:
        nets[s.split(".")[0]] = nets.get(s.split(".")[0], 0) + 1
    print(json.dumps({"n": len(chosen), "stages": stages, "networks": nets, "candidates": len(cands),
                      "per_day": out["per_day_summary"],
                      "per_epicentre": [[e["zone"][:6], e["cells_reachable_by_any_station"], e["cells_covered"],
                                         e["cells_covered_twice"], e["stations_5_90_deg"], e["stations_30_90_deg"]]
                                        for e in per_epi]}))


if __name__ == "__main__":
    main()
