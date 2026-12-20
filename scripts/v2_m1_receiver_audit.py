#!/usr/bin/env python3
"""Audit (2026-12-20): which M1 stations were read at a wet cell cut off from the ocean, and what they entered.

M1's runs place every station with ``LinearSWE.locate``: the nearest wet cell (depth >= h_wall) within 12 cells.
The physics agent found (commit 4828977, ``greens.locate_ocean``) that some of those cells lie in water bodies the
grid cuts off from the ocean, which no tsunami reaches. Its rule: the nearest *ocean-connected* wet cell, the ocean
being the face-connected component (the solver's own connectivity) of the wet mask that contains the deepest
open-edge cell of the largest edge-touching component. This script applies that rule, reimplemented line for line,
to every station of every M1 run (``run.json`` under runs/v2/), and joins each moved station with the run's metrics.

Because the ocean cells are a subset of the wet cells and the distance and tie rules are the same, a station moves
exactly when the cell M1 used is not ocean-connected; the new cell is computed for the record.

Usage: scripts/v2_m1_receiver_audit.py [--roots runs/v2 ...] [--out data/v2/m1/receiver_audit.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from scipy import ndimage

from tsunamisim_v2.swe import LinearSWE, _gc_km, load_grid

SEARCH_CELLS = 12            # LinearSWE.locate's radius, and greens.EDGE_SEARCH_CELLS at 4828977


class WetModel:
    """The part of ``LinearSWE`` the placement reads (grid, h, wet, open_boundary), built by the same lines as
    ``LinearSWE.__init__`` (h = -z, wet = h >= h_wall, h zeroed on land) without the solver's work arrays;
    ``locate`` is ``LinearSWE.locate`` itself."""

    locate = LinearSWE.locate

    def __init__(self, grid, h_wall: float):
        self.grid, self.h_wall, self.open_boundary = grid, float(h_wall), True
        h = -np.asarray(grid.z, dtype=np.float64)
        self.wet = h >= self.h_wall
        self.h = np.where(self.wet, h, 0.0)


def resolve_grid(path: str, root: Path) -> Path:
    """A run's recorded grid path, else the same file under this checkout's raw/v2/grids."""
    for c in (Path(path), root / path, root / "raw" / "v2" / "grids" / Path(path).name):
        if c.exists():
            return c
    raise FileNotFoundError(path)


def ocean_of(model) -> dict:
    """greens.wet_components / ocean_seed / ocean_mask at 4828977."""
    lab, _ = ndimage.label(np.asarray(model.wet, dtype=bool))
    sizes = np.bincount(lab.ravel())
    edge = np.zeros(model.wet.shape, dtype=bool)
    edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
    cand = edge & model.wet
    labels = np.unique(lab[cand])
    big = labels[int(np.argmax(sizes[labels]))]
    j, i = np.unravel_index(int(np.argmax(np.where(cand & (lab == big), model.h, -1.0))), model.wet.shape)
    return {"lab": lab, "sizes": sizes, "ocean": lab == lab[j, i], "seed": (int(j), int(i))}


def locate_ocean(model, ocean: np.ndarray, lat: float, lon: float) -> tuple[int, int, float] | None:
    """greens.locate_ocean at 4828977: LinearSWE.locate restricted to ocean cells."""
    g = model.grid
    j0, i0 = g.index_of(lat, lon)
    if not (-SEARCH_CELLS <= j0 < g.ny + SEARCH_CELLS and -SEARCH_CELLS <= i0 < g.nx + SEARCH_CELLS):
        return None
    best = None
    for j in range(max(0, j0 - SEARCH_CELLS), min(g.ny, j0 + SEARCH_CELLS + 1)):
        for i in range(max(0, i0 - SEARCH_CELLS), min(g.nx, i0 + SEARCH_CELLS + 1)):
            if not ocean[j, i]:
                continue
            dkm = _gc_km(lat, lon, g.lat0 + j * g.d, g.lon0 + i * g.d)
            if best is None or dkm < best[0] - 1e-12 or (abs(dkm - best[0]) <= 1e-12 and (j, i) < best[1:]):
                best = (dkm, j, i)
    return None if best is None else (best[1], best[2], best[0])


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


GAUGE_FLOOR = 0.3   # sitefactor.FIT_MIN_H2 = GATE_MIN_H2 = metrics.GAUGE_MIN_H2: every M1 gauge statistic's filter


def metric_rows(run_dir: Path, sid: str) -> list[list]:
    """[zone or '', status, observed, modelled] for each of the run's metric entries for the station."""
    p = run_dir / "metrics.json"
    if not p.exists():
        return [["", "no metrics.json", None, None]]
    m = json.loads(p.read_text())
    if sid.startswith("dart:"):
        return [["", d.get("status"), d.get("obs_peak_m"), d.get("model_peak_m")]
                for d in m.get("darts", []) if f"dart:{d['station']}" == sid]
    return [[g.get("zone"), g.get("status"), g.get("obs_H2"), g.get("model_H2")]
            for g in m.get("gauges", []) if g.get("gauge") == sid]


def could_enter(sid: str, row: list) -> bool:
    """Whether a metric entry passes the station-independent part of the statistics' filters: a DART comparison
    with status ok (every DART statistic starts from those), or an ok gauge comparison with observed H2 >= 0.3 m
    (every gauge statistic: Aida K/kappa, the LOEO factor fits, sigma_site, the residual export). Observed H2 does
    not depend on the model cell, so a gauge entry below the floor is out of every gauge statistic at any cell."""
    if sid.startswith("dart:"):
        return row[1] == "ok"
    return row[1] == "ok" and (row[2] or 0.0) >= GAUGE_FLOOR


def _walk(x, gauges: set[str], darts: set[str], refs: list, hi: list) -> None:
    if isinstance(x, dict):
        g, st = x.get("gauge"), x.get("station")
        if isinstance(g, str) and g in gauges:
            refs.append(g)
            obs = x.get("obs", x.get("obs_H2", x.get("obs_H2_m")))
            if (obs or 0.0) >= GAUGE_FLOOR:
                hi.append([g, x.get("event"), obs])
        if isinstance(st, str) and st.removeprefix("dart:") in darts:
            refs.append(st)
            hi.append([st, x.get("event"), x.get("status")])
        for k, v in x.items():
            if isinstance(k, str) and k in gauges and isinstance(v, (int, float)):
                hi.append([k, "value keyed by the gauge (a fitted factor?)", v])
            _walk(v, gauges, darts, refs, hi)
    elif isinstance(x, list):
        for v in x:
            _walk(v, gauges, darts, refs, hi)


def scan_statistics(globs: list[str], gauges: set[str], darts: set[str]) -> list[dict]:
    """References to the moved stations in M1's statistic files (gate, M1a, M1b, prospective, point-source,
    residual export, site-factor tables): JSON objects whose 'gauge' or 'station' is one of them, and .npz keys."""
    out = []
    for f in sorted({q for g in globs for q in ROOT.glob(g) if not q.name.startswith("receiver_audit")}):
        refs, hi = [], []
        if f.suffix == ".npz":
            with np.load(f) as z:
                keys = list(z.keys())
            refs = [k for k in keys if any(f"__{d}__" in k for d in darts) or any(g in k for g in gauges)]
            out.append({"file": str(f.relative_to(ROOT)), "sha256": _sha(f), "n_keys": len(keys), "refs": len(refs)})
            continue
        _walk(json.loads(f.read_text()), gauges, darts, refs, hi)
        out.append({"file": str(f.relative_to(ROOT)), "sha256": _sha(f), "refs": len(refs),
                    "refs_that_could_enter": hi})
    return out


STAT_GLOBS = ["runs/v2/m1/*.json", "runs/v2/m1/residuals_m1a.npz", "runs/v2/m1p/*.json", "runs/v2/m1ps/*.json",
              "data/v2/m1/*.json", "data/v2/m1/*/results.json", "data/v2/prior/site_factors_*.json"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roots", nargs="+", default=["runs/v2"])
    ap.add_argument("--stats", nargs="*", default=STAT_GLOBS, help="statistic files to scan (globs under the repo)")
    ap.add_argument("--out", default=str(ROOT / "data" / "v2" / "m1" / "receiver_audit.json"))
    args = ap.parse_args()
    runs = sorted(p for r in args.roots for p in (ROOT / r).rglob("run.json"))
    models: dict[tuple, tuple] = {}
    grids, moved, rows, mismatch = {}, {}, [], []
    n_place = 0
    for rj in runs:
        run = json.loads(rj.read_text())
        gpath = resolve_grid(run["grid"]["path"], ROOT)
        key = (str(gpath), int(run["grid"]["coarsen"]), float(run["config"].get("h_wall", 10.0)))
        gk = f"{gpath.name}|c{key[1]}|hw{key[2]:g}"
        if key not in models:
            model = WetModel(load_grid(gpath, key[1]), key[2])
            oc = ocean_of(model)
            models[key] = (model, oc)
            grids[gk] = {"sha256": _sha(gpath), "ocean_seed": list(oc["seed"]), "n_wet": int(model.wet.sum()),
                         "n_ocean": int(oc["ocean"].sum()), "n_runs": 0, "runs_with_other_grid_sha": []}
        model, oc = models[key]
        g = model.grid
        rel = str(rj.parent.relative_to(ROOT))
        grids[gk]["n_runs"] += 1
        if run["grid"]["sha256"] != grids[gk]["sha256"]:
            grids[gk]["runs_with_other_grid_sha"].append(rel)
        for s in run["stations"]:
            n_place += 1
            old = model.locate(s["id"], s["lat"], s["lon"], search_cells=SEARCH_CELLS)
            if old is None or (old.j, old.i) != (s["j"], s["i"]):
                mismatch.append([rel, s["id"], [s["j"], s["i"]], None if old is None else [old.j, old.i]])
            if oc["ocean"][s["j"], s["i"]]:
                continue
            mk = (gk, s["id"], s["j"], s["i"])
            if mk not in moved:
                new = locate_ocean(model, oc["ocean"], s["lat"], s["lon"])
                moved[mk] = {"grid": gk, "station": s["id"], "from": [s["j"], s["i"]],
                             "from_depth_m": round(s["depth_m"], 1), "from_offset_km": round(s["offset_km"], 2),
                             "from_component_cells": int(oc["sizes"][oc["lab"][s["j"], s["i"]]]),
                             "to": None if new is None else [new[0], new[1]],
                             "to_depth_m": None if new is None else round(float(model.h[new[0], new[1]]), 1),
                             "to_offset_km": None if new is None else round(new[2], 2),
                             "cell_shift_km": None if new is None else round(_gc_km(
                                 g.lat0 + s["j"] * g.d, g.lon0 + s["i"] * g.d,
                                 g.lat0 + new[0] * g.d, g.lon0 + new[1] * g.d), 2),
                             "n_runs": 0, "run_families": []}
            mv = moved[mk]
            mv["n_runs"] += 1
            fam = str(rj.parent.parent.relative_to(ROOT))
            if fam not in mv["run_families"]:
                mv["run_families"].append(fam)
            for r in metric_rows(rj.parent, s["id"]) or [["", "not a scored station of this event", None, None]]:
                rows.append([rel, s["id"], *r])
    enter = [r for r in rows if could_enter(r[1], r[2:])]
    gset = {m["station"] for m in moved.values() if not m["station"].startswith("dart:")}
    dset = {m["station"].removeprefix("dart:") for m in moved.values() if m["station"].startswith("dart:")}
    obs_max = {sid: max([r[4] for r in rows if r[1] == sid and r[4] is not None], default=None)
               for sid in sorted(gset)}       # None: never a scored zone gauge in any of these runs
    stats = scan_statistics(args.stats, gset, dset)
    stat_hits = [h for f in stats for h in f.get("refs_that_could_enter", [])] + \
        [f["file"] for f in stats if f.get("n_keys") is not None and f["refs"]]
    out = {"schema": "tsunamisim-v2-m1-receiver-audit/1",
           "rule": "greens.ocean_mask / locate_ocean at commit 4828977 (nearest ocean-connected wet cell within 12 "
                   "cells), reimplemented; a station moves exactly when the cell its M1 run recorded is not "
                   "ocean-connected",
           "gauge_floor_m": GAUGE_FLOOR, "n_runs": len(runs), "n_station_placements": n_place,
           "m1_rule_mismatch": mismatch, "grids": grids,
           "moved_stations": sorted(moved.values(), key=lambda m: (m["grid"], m["station"])),
           "max_observed_H2_at_moved_gauges": obs_max,
           "pairs_columns": ["run", "station", "zone", "status", "observed", "modelled"], "pairs": rows,
           "pairs_that_could_enter_a_statistic": enter, "statistic_files": stats,
           "verdict": ("no moved station entered any M1 statistic" if not enter and not stat_hits
                       else "moved stations entered statistics: see pairs_that_could_enter_a_statistic")}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, sort_keys=True, separators=(",", ":")) + "\n")
    print(f"{len(runs)} runs, {n_place} placements, {len(mismatch)} M1-rule mismatches, {len(rows)} moved-station "
          f"metric rows, {len(enter)} could enter a statistic, {len(stat_hits)} statistic-file hits")
    for m in out["moved_stations"]:
        print(f"  {m['grid']:26s} {m['station']:15s} {m['from']} -> {m['to']} ({m['cell_shift_km']} km; pond "
              f"{m['from_component_cells']} cells) in {m['n_runs']} runs")
    print("  max observed H2:", obs_max)
    for f in stats:
        print(f"  {f['file']}: {f['refs']} refs, could enter: {f.get('refs_that_could_enter', '-')}")
    print(out["verdict"])


if __name__ == "__main__":
    main()
