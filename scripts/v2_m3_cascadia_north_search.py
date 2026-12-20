#!/usr/bin/env python3
"""The settings search for the Cascadia north basis (docs/v2/faults.md, "Cascadia north"), as declared there before
it was run.

The join is fixed at cascadia_r20's column-36 node (48.255 N): the north basis's first profile is the last profile
of Cascadia's basis cut at that node, traced on Slab2 'cas'. Grid: rows 16-20, reference contour 25/30/35/40 km,
smoothing 30/50/70 km (60 settings). The north end is where the smoothed reference contour ends, moved south in steps
of 0.01 degrees of latitude until the profile there reaches both 5 km and 60 km.

Rejected: a profile fails, a quad folds, or a unit is narrower than 10 km or wider than 17 km down dip. Then:
(1) settings passing the 2 km gate outright, smallest worst error first; (2) otherwise settings passing decision 18
exactly as written (scripts/v2_m3_slab_exception.py), smallest (d) first. Ties (equal at 0.01 km, or 0.01 percentage
points of (d)) go to the fewest grid steps from (18 rows, 30 km, 50 km), then to fewer units.

Output: data/v2/faults/cascadia_north_search.json.

Usage: .venv/bin/python -I scripts/v2_m3_cascadia_north_search.py
"""
from __future__ import annotations

import dataclasses
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import v2_m3_slab_exception as X

from tsunamisim_v2 import faults as F
from tsunamisim_v2 import greens

ROWS = (16, 17, 18, 19, 20)
REFS = (25.0, 30.0, 35.0, 40.0)
SMOOTHS = (30.0, 50.0, 70.0)
DEFAULT = (18, 30.0, 50.0)
STEPS = (1, 5.0, 20.0)                 # one grid step of rows, contour, smoothing
JOIN_COL = 36                          # cascadia_r20's node at 48.255 N
FIRST_LAT_END = 49.3                   # cascadia_r20's north end as first built
W_RANGE = (10.0, 17.0)
OUT = F.BASIS_DIR / "cascadia_north_search.json"


def cut_cascadia(s2: F.SlabGrid) -> F.BasisConfig:
    """Cascadia cut at the column-36 node of its basis as first built (lat_end 49.3)."""
    nlat, *_ = F.column_profiles(s2, dataclasses.replace(F.CASCADIA, lat_end=FIRST_LAT_END))
    return dataclasses.replace(F.CASCADIA, lat_end=float(nlat[JOIN_COL]))


def folds(b: F.Basis) -> int:
    sg = []
    for u in b.sources:
        tl, tr, br, bl = (np.array(c[:2]) for c in u.corners)
        k = np.cos(np.radians(tl[0]))

        def f(p, k=k):
            return np.array([p[1] * k, p[0]])
        d1, d2 = f(br) - f(tl), f(bl) - f(tr)
        sg.append(np.sign(d1[0] * d2[1] - d1[1] * d2[0]))
    sg = np.array(sg)
    return int((sg != np.sign(np.median(sg))).sum())


def north_end(mod: F.SlabGrid, cfg: F.BasisConfig) -> float:
    clat, clon = F.contour(mod, cfg.ref_depth_km, cfg.trench)
    slat, _, _ = F.smooth_curve(clat, clon, 1.0, cfg.smooth_km)
    end = float(slat[-1])
    for k in range(int((end - cfg.lat_start) / 0.01)):
        le = end - 0.01 * k
        c = dataclasses.replace(cfg, lat_end=le)
        nlat, nlon, up, *_ = F.column_profiles(mod, c)
        try:
            t = F._profile_trace(mod, float(nlat[-1]), float(nlon[-1]), float(up[-1]), c)
        except ValueError:
            continue
        if t[2][0] <= c.top_depth_km + 1e-6:
            return le
    raise ValueError("no profile on the curve reaches both 5 km and 60 km")


def one(mod, s2, cut, rows, ref, sm, grid, wet) -> dict:
    jp = F.end_profile(s2, cut)
    cfg = dataclasses.replace(F.CASCADIA_NORTH, ref_depth_km=ref, smooth_km=sm, lat_start=cut.lat_end,
                              join_profile=jp)
    r = {"rows": rows, "ref_km": ref, "smooth_km": sm}
    try:
        cfg = dataclasses.replace(cfg, lat_end=north_end(mod, cfg))
        b = F.build_basis(mod, cfg, n_rows=rows, join_slab=s2)
    except ValueError as e:
        return {**r, "rejected": f"no basis: {e}"}
    W = [u.width_km for u in b.sources]
    L = [u.length_km for u in b.sources]
    tops = [b.sources[b.index(0, c)] for c in range(b.n_cols)]
    chk = F.check_basis(b, mod)
    r.update({"lat_end": cfg.lat_end, "n_cols": b.n_cols, "units": b.n, "width_km": [min(W), max(W)],
              "length_km": [min(L), max(L)], "folds": folds(b),
              "top_row_lat": [tops[0].corners[0][0], tops[-1].corners[1][0]],
              "gate_pass": bool(chk["pass"]), "worst_km": chk["worst_km"]})
    if r["folds"]:
        r["rejected"] = f"{r['folds']} folded quads"
    elif min(W) < W_RANGE[0] or max(W) > W_RANGE[1]:
        r["rejected"] = f"rows {min(W):.1f}-{max(W):.1f} km wide, outside {W_RANGE[0]:g}-{W_RANGE[1]:g}"
    if r["gate_pass"]:
        return r
    try:
        d = X.decision18(b, mod, grid, wet, log=False)
    except ValueError as e:
        r["decision18"] = {"applies": False, "why": str(e)}
        return r
    r["decision18"] = {"applies": True, "pass": d["pass"], "rule1": d["rule1_rows_top_ge_30km"],
                       "n_failing": d["n_failing"], "failing_rows": d["failing_rows"],
                       "failing_cols": d["failing_cols"], "row_top_depth_km": d["row_top_depth_km"],
                       "sets": {p["patch_set"][0]: {"rel_l2_wet": p["rel_l2_wet"], "peak_ratio_wet": p["peak_ratio_wet"]}
                                for p in d["patch_sets"]}}
    return r


def steps(r: dict) -> float:
    return sum(abs(v - d) / s for v, d, s in zip((r["rows"], r["ref_km"], r["smooth_km"]), DEFAULT, STEPS,
                                                 strict=True))


def choose(results: list[dict]) -> dict:
    ok = [r for r in results if "rejected" not in r]
    gate = [r for r in ok if r["gate_pass"]]
    if gate:
        best = min(gate, key=lambda r: (round(r["worst_km"], 2), steps(r), r["units"]))
        return {"by": "gate", "setting": best}
    d18 = [r for r in ok if r.get("decision18", {}).get("pass")]
    if d18:
        best = min(d18, key=lambda r: (round(100 * r["decision18"]["sets"]["d"]["rel_l2_wet"], 2), steps(r),
                                       r["units"]))
        return {"by": "decision 18", "setting": best}
    cand = [r for r in ok if r.get("decision18", {}).get("applies")]
    best = min(cand, key=lambda r: (round(100 * r["decision18"]["sets"]["d"]["rel_l2_wet"], 2), steps(r),
                                    r["units"])) if cand else None
    return {"by": None, "setting": None, "best_d_not_passing": best}


def main() -> None:
    s2 = F.load_slab(F.CASCADIA)
    mod = F.load_slab(F.CASCADIA_NORTH)
    cut = cut_cascadia(s2)
    model = greens.make_model(greens.GreensConfig(zone=F.CASCADIA_NORTH.zone, basis="cascadia_north"))
    grid, wet = model.grid, np.asarray(model.wet, dtype=bool)
    results = []
    for rows, ref, sm in itertools.product(ROWS, REFS, SMOOTHS):
        r = one(mod, s2, cut, rows, ref, sm, grid, wet)
        results.append(r)
        print(json.dumps(r), flush=True)
    out = {"declared_in": "docs/v2/faults.md, Cascadia north (commit ef5e389, before the run)",
           "join": {"cascadia_col": JOIN_COL, "lat": cut.lat_end, "profile": list(F.end_profile(s2, cut))},
           "grid": {"rows": ROWS, "ref_km": REFS, "smooth_km": SMOOTHS}, "default": DEFAULT,
           "width_range_km": W_RANGE, "n_settings": len(results),
           "slab": F.verify_slab_pins(F.CASCADIA_NORTH), "join_slab": F.verify_slab_pins(F.CASCADIA),
           "results": results, "choice": choose(results)}
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out["choice"], indent=1))


if __name__ == "__main__":
    main()
