#!/usr/bin/env python3
"""The deep-row slab-depth exception test (docs/v2/PLAN.md, decision 18; docs/v2/faults.md, "M3 zones").

A basis that fails the fault-basis gate only on corner depth (a rectangle corner more than 2 km from Slab2) is
adopted with an exception if all three hold:

  (1) every failing quad lies in a row whose top depth (the shallowest depth of the row's top edge over all its
      columns) is at least 30 km;
  (2) with 1 m of thrust slip, the relative L2 difference ||built - pieces|| / ||pieces|| on the 4' grid's wet cells
      within 3 degrees of the patch set is at most 2 %, for each patch set of uniform slip containing all failing
      quads: (a) the whole basis, (b) every row of the failing columns, (c) the failing columns in the deepest
      ceil(n_rows / 3) rows, (d) the failing quads alone. "pieces" replaces each failing quad by its 4 x 4
      Slab2-following pieces (its mesh corners, which lie on the slab, subdivided bilinearly; each piece made a
      rectangle by the basis's own rule with depths from Slab2); every other unit stays as built;
  (3) for the same patch sets, the peak ratio max|built| / max|pieces| on those wet cells is within [0.98, 1.02].

The same test on one failing quad at a time, and on every passing quad in the same rows (the rectangle
approximation's own level), is reported for information only.

Output: data/v2/faults/<basis>_exception.json.

Usage: .venv/bin/python -I scripts/v2_m3_slab_exception.py --basis aleutians_kodiak_pws_r30
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsunamisim_v2 import faults as F
from tsunamisim_v2 import ffm, greens, hindcast

TOL_KM = 2.0          # the fault-basis gate
MIN_ROW_TOP_KM = 30.0  # rule (1)
MAX_REL_L2 = 0.02     # rule (2)
PEAK_RANGE = (0.98, 1.02)  # rule (3)
SUB = 4               # pieces per side of a failing quad
BOX_DEG = 3.0         # the Green's-function source box


def corner_error(u: F.UnitSource, slab: F.SlabGrid) -> float:
    rc = F.rectangle_corners(u)
    zs = slab.at(rc[:, 0], rc[:, 1])
    fin = np.isfinite(zs)
    return float(np.max(np.abs(rc[fin, 2] - zs[fin]))) if fin.any() else 0.0


def piece(tl, tr, br, bl, slab: F.SlabGrid, rake: float) -> ffm.Subfault:
    """The basis's rectangle rule (faults.build_basis, step 5) for one small quadrilateral of corners on the slab."""
    mid_top, mid_bot = F._gc_mid(tl, tr), F._gc_mid(bl, br)
    ztop, zbot = float(slab.at(*mid_top)), float(slab.at(*mid_bot))
    dip_az = float(F.bearing_deg(mid_top[0], mid_top[1], mid_bot[0], mid_bot[1]))
    hdist = float(F.gc_km(mid_top[0], mid_top[1], mid_bot[0], mid_bot[1]))
    clat, clon = F._horizontal_mean([tl, tr, br, bl])
    if abs(clon - tl[1]) > 180.0:
        clon += 360.0 if clon < tl[1] else -360.0
    return ffm.Subfault(lat=clat, lon=clon, depth_km=float(slab.at(clat, clon)), slip_m=1.0, rake=rake,
                        strike=(dip_az - 90.0) % 360.0, dip=math.degrees(math.atan2(zbot - ztop, hdist)),
                        length_km=0.5 * (F._dist3(tl, tr) + F._dist3(bl, br)),
                        width_km=0.5 * (F._dist3(tl, bl) + F._dist3(tr, br)), t_rup_s=0.0, rise_s=0.0, segment=1)


def slab2_pieces(u: F.UnitSource, slab: F.SlabGrid, n: int = SUB) -> list[ffm.Subfault]:
    c = np.array(u.corners)                      # tl, tr, br, bl (mesh), each (lat, lon, depth)

    def at(a, b):                                # a along the top edge (0 = tl), b down dip (0 = top)
        lat = (1 - a) * (1 - b) * c[0, 0] + a * (1 - b) * c[1, 0] + a * b * c[2, 0] + (1 - a) * b * c[3, 0]
        lon = (1 - a) * (1 - b) * c[0, 1] + a * (1 - b) * c[1, 1] + a * b * c[2, 1] + (1 - a) * b * c[3, 1]
        return (float(lat), float(lon), float(slab.at(lat, lon)))

    out = []
    for i in range(n):
        for j in range(n):
            a0, a1, b0, b1 = i / n, (i + 1) / n, j / n, (j + 1) / n
            out.append(piece(at(a0, b0), at(a1, b0), at(a1, b1), at(a0, b1), slab, u.rake))
    return out


def piece_corner_error(p: ffm.Subfault, slab: F.SlabGrid) -> float:
    u = F.UnitSource(index=0, row=0, col=0, lat=p.lat, lon=p.lon, depth_km=p.depth_km, strike=p.strike, dip=p.dip,
                     rake=p.rake, length_km=p.length_km, width_km=p.width_km, along_km=0.0, downdip_km=0.0,
                     corners=((0, 0, 0),) * 4)
    return corner_error(u, slab)


def compare(units: list[F.UnitSource], fail: set[int], slab: F.SlabGrid, grid, wet: np.ndarray) -> dict:
    """Built vs Slab2-following uplift of uniform 1 m slip on ``units`` (failing ones as pieces)."""
    built = F.subfaults(units)
    ref: list[ffm.Subfault] = []
    for u in units:
        ref += slab2_pieces(u, slab) if u.index in fail else F.subfaults([u])
    js, is_ = hindcast.source_box(built, grid, BOX_DEG)
    ub = hindcast.box_uplift(built, grid, js, is_, horizontal=False)
    ur = hindcast.box_uplift(ref, grid, js, is_, horizontal=False)
    w = wet[js, is_]
    return {"units": len(units), "failing_units": sum(u.index in fail for u in units),
            "rel_l2_wet": round(float(np.linalg.norm((ub - ur)[w]) / np.linalg.norm(ur[w])), 4),
            "peak_ratio_wet": round(float(np.max(np.abs(ub[w])) / np.max(np.abs(ur[w]))), 4),
            "peak_uplift_wet_m": round(float(np.max(np.abs(ur[w]))), 4),
            "wet_share_of_l2": round(float(np.linalg.norm(ur[w]) / np.linalg.norm(ur)), 4)}


def one_quad(u: F.UnitSource, slab: F.SlabGrid, grid, wet: np.ndarray) -> dict:
    r = compare([u], {u.index}, slab, grid, wet)
    del r["units"], r["failing_units"]
    return {"unit": u.index, "row": u.row, "col": u.col, "lat": u.lat, "lon": u.lon, "depth_km": u.depth_km,
            "corner_error_km": round(corner_error(u, slab), 3),
            "pieces_corner_error_km": round(max(piece_corner_error(p, slab) for p in slab2_pieces(u, slab)), 3),
            **r}


def summary(rows: list[dict]) -> dict:
    def q(k):
        a = np.array([r[k] for r in rows])
        return {"median": round(float(np.median(a)), 4), "p90": round(float(np.quantile(a, 0.9)), 4),
                "min": round(float(np.min(a)), 4), "max": round(float(np.max(a)), 4)}
    return {"n": len(rows), "rel_l2_wet": q("rel_l2_wet"), "peak_ratio_wet": q("peak_ratio_wet"),
            "corner_error_km": q("corner_error_km"), "pieces_corner_error_km": q("pieces_corner_error_km")}


def decision18(basis: F.Basis, slab: F.SlabGrid, grid, wet: np.ndarray, log: bool = True) -> dict:
    """Rules (1)-(3) on a basis that fails the gate on corner depth only (ValueError otherwise)."""
    fail_units = [u for u in basis.sources if corner_error(u, slab) > TOL_KM]
    fail = {u.index for u in fail_units}
    if not fail:
        raise ValueError("no quad fails the gate; no exception needed")
    other = F.check_basis(basis, slab)
    other_worst = max(other["abs_dz_centre_km"]["max"], other["abs_dlength_km"]["max"], other["abs_dwidth_km"]["max"])
    if other_worst > TOL_KM:
        raise ValueError(f"fails the gate on centre depth or size ({other_worst} km); the rule does not apply")

    row_top = {r: min(min(u.corners[0][2], u.corners[1][2]) for u in basis.sources if u.row == r)
               for r in range(basis.n_rows)}
    fail_rows = sorted({u.row for u in fail_units})
    fail_cols = sorted({u.col for u in fail_units})
    n_deep = math.ceil(basis.n_rows / 3)
    deep0 = basis.n_rows - n_deep
    rule1 = all(row_top[r] >= MIN_ROW_TOP_KM for r in fail_rows)

    sets = (("a: whole basis", list(basis.sources)),
            ("b: failing columns, all rows", [u for u in basis.sources if u.col in fail_cols]),
            (f"c: failing columns, rows {deep0}-{basis.n_rows - 1} (deepest third)",
             [u for u in basis.sources if u.col in fail_cols and u.row >= deep0]),
            ("d: failing quads alone", fail_units))
    patches = []
    for name, us in sets:
        r = compare(us, fail, slab, grid, wet)
        r["patch_set"] = name
        r["pass_l2"] = r["rel_l2_wet"] <= MAX_REL_L2
        r["pass_peak"] = PEAK_RANGE[0] <= r["peak_ratio_wet"] <= PEAK_RANGE[1]
        patches.append(r)
        if log:
            print(json.dumps(r), flush=True)
    rule2 = all(p["pass_l2"] for p in patches)
    rule3 = all(p["pass_peak"] for p in patches)
    return {"rule": "docs/v2/PLAN.md decision 18",
            "tol_km": TOL_KM, "min_row_top_km": MIN_ROW_TOP_KM, "max_rel_l2": MAX_REL_L2, "peak_range": PEAK_RANGE,
            "sub": SUB, "box_deg": BOX_DEG,
            "n_units": basis.n, "n_failing": len(fail_units), "failing_rows": fail_rows, "failing_cols": fail_cols,
            "failing_units": sorted(fail),
            "worst_corner_error_km": round(max(corner_error(u, slab) for u in fail_units), 3),
            "row_top_depth_km": {str(r): round(row_top[r], 2) for r in fail_rows},
            "rule1_rows_top_ge_30km": rule1, "rule2_rel_l2": rule2, "rule3_peak": rule3,
            "pass": bool(rule1 and rule2 and rule3), "patch_sets": patches}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--basis", required=True, help="basis name in data/v2/faults/")
    ap.add_argument("--no-per-quad", action="store_true", help="skip the per-quad numbers (information only)")
    a = ap.parse_args()
    basis = F.load_basis(a.basis)
    slab = F.load_slab(basis.config)
    cfg = greens.GreensConfig(zone=basis.config.zone, basis=a.basis)
    model = greens.make_model(cfg)
    grid, wet = model.grid, np.asarray(model.wet, dtype=bool)
    try:
        rule = decision18(basis, slab, grid, wet)
    except ValueError as e:
        raise SystemExit(f"{a.basis}: {e}") from None
    out = {"basis": a.basis, "basis_sha256": greens.sha256_file(F.basis_path(a.basis)),
           "grid_sha256": greens.sha256_file(cfg.grid_path), **rule}
    fail_units = [u for u in basis.sources if u.index in set(rule["failing_units"])]
    fail = {u.index for u in fail_units}
    del out["failing_units"]
    if not a.no_per_quad:
        rows_fail = [one_quad(u, slab, grid, wet) for u in fail_units]
        passing = [u for u in basis.sources if u.index not in fail and u.row in rule["failing_rows"]]
        rows_pass = [one_quad(u, slab, grid, wet) for u in passing]
        out["per_quad_information_only"] = {"failing": {"summary": summary(rows_fail), "units": rows_fail},
                                            "passing_same_rows": {"summary": summary(rows_pass), "units": rows_pass}}
    p = F.BASIS_DIR / f"{a.basis}_exception.json"
    p.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    brief = {k: out[k] for k in ("basis", "n_failing", "failing_rows", "failing_cols", "worst_corner_error_km",
                                 "row_top_depth_km", "rule1_rows_top_ge_30km", "rule2_rel_l2", "rule3_peak", "pass")}
    if "per_quad_information_only" in out:
        brief["per_quad_failing"] = out["per_quad_information_only"]["failing"]["summary"]
        brief["per_quad_passing_same_rows"] = out["per_quad_information_only"]["passing_same_rows"]["summary"]
    print(json.dumps(brief, indent=1))


if __name__ == "__main__":
    main()
