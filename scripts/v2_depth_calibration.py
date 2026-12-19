"""Calibrate the prior's up-dip slip weight (``slip.depth_weight``) on the USGS finite faults of decision 15.

The lead's decision of 2026-12-19: an up-dip weight is adopted, calibrated on the moment-depth distribution of the
67 shallow-thrust USGS finite faults (M >= 7, 2014 on) that the final-solution error layer uses
(data/v2/magstream/final_error.json, ``shallow_thrust``; files in final_error_sources.json), not on two events.

Measures, per fault, of the potency (slip x area; the prior's rigidity is constant, so its moment is potency
times a constant), with depth taken relative to the fault's top edge so that trench depths do not matter:

- the share within 10, 20 and 30 km (depth) of the top edge, each subfault's potency spread evenly over its depth
  extent;
- the potency-weighted depth below the top edge.

Each finite fault is first trimmed to its slipping rows (Somerville et al. 1999, BSSA 70, 59-80: an edge row whose
mean slip is below 0.3 of the fault's mean slip is removed, repeatedly, at the top and the bottom), because a USGS
grid is laid out larger than the rupture and its top edge is not the rupture's. The prior's ruptures (the 14-row
basis, the zone's params, each fault's own Mw) are trimmed the same way.

The depth-in-km measures mix slip concentration with geometry: a fault's depth extent is its width times the sine
of its dip, and the finite faults are wider and steeper than the prior's ruptures. So the fit uses the same measures
normalised by each fault's own depth extent (zeta = depth below the top edge / extent): the shares of potency in the
top third and top half, and the weighted zeta. The km measures are reported beside them.

The weight, before the moment rescale, in one of three forms (d a unit's centre depth):

- ``rupture_top``: 1 + A exp(-(d - d_top) / lambda), d_top the rupture's top edge, lambda in km;
- ``basis_top``: the same with d_top the basis's top edge;
- ``rupture_zeta``: 1 + A exp(-zeta / lambda), zeta = (d - d_top) / (d_bottom - d_top) over the rupture, lambda a
  fraction of the rupture's depth extent.

The weight is applied to the same prior draws for every (form, A, lambda), so the grid search compares like with
like. The misfit is the fault-weighted mean over Mw bands of the squared differences of the two normalised shares
and of the weighted zeta.

Result (2026-12-19, 60 draws per fault): the best boost is 0 in every form, on all 67 faults, on the 33 with dip
<= 30 degrees and against the untrimmed faults, so the r14 params (v2-prior-kk-0.2) carry no depth weight; the lead
confirmed this the same day (docs/v2/prior.md, "Depth of slip").

Usage: .venv/bin/python -I scripts/v2_depth_calibration.py --raw-root <dir holding raw/v2/final_error> [--draws 60]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tsunamisim_v2 import faults, ffm, prior

FE = ROOT / "data/v2/magstream/final_error.json"
SOURCES = ROOT / "data/v2/magstream/final_error_sources.json"
OUT = ROOT / "data/v2/prior/depth_weight_calibration.json"
BASIS = "kuril_kamchatka_r14"
DEPTHS = (10.0, 20.0, 30.0)
BANDS = {"mw_lt_7.5": (0.0, 7.5), "mw_7.5_to_8": (7.5, 8.0), "mw_ge_8": (8.0, 10.0)}
TRIM = 0.3
A_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0)
L_GRID = (3.0, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0)
REFS = ("rupture_top", "basis_top", "rupture_zeta")
LZ_GRID = (0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75)        # lambda for rupture_zeta, fractions of the depth extent
DEPTH_SCALE_KM = 20.0
RESOLUTION_BIAS = (
    "USGS finite faults resolve depth poorly, and the two main effects pull opposite ways. (1) Teleseismic body and "
    "surface waves constrain slip depth weakly and the inversions are smoothed (Laplacian), which spreads slip over "
    "the fault towards a uniform profile (zeta -> 0.5, top-third share -> 1/3): real near-trench concentration, such "
    "as Tohoku's, is under-resolved, so the finite faults may understate how top-heavy ruptures are. (2) USGS uses a "
    "layered rigidity that is low near the surface, so for a given moment the shallow rows carry more slip; potency "
    "(slip x area) then leans shallower than moment would, which pushes the finite faults the other way. Further, a "
    "USGS grid is laid out larger than the rupture; the 0.3 trimming removes its empty edge rows, and the untrimmed "
    "comparison gives the same answer (best boost 0). The net bias is of unknown sign; it is unlikely to be large "
    "enough to reverse a prior that is already more top-heavy than the finite faults, by 0.03 to 0.15 in each "
    "normalised measure and Mw band.")


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def trim_rows(row_ids: np.ndarray, slip: np.ndarray, area: np.ndarray) -> np.ndarray:
    """Boolean mask of the elements kept after Somerville trimming of edge rows (rows ordered by ``row_ids``)."""
    rows = np.unique(row_ids)
    mean = float(np.sum(slip * area) / np.sum(area))
    rmean = {r: float(np.sum((slip * area)[row_ids == r]) / np.sum(area[row_ids == r])) for r in rows}
    lo, hi = 0, len(rows) - 1
    while lo < hi and rmean[rows[lo]] < TRIM * mean:
        lo += 1
    while hi > lo and rmean[rows[hi]] < TRIM * mean:
        hi -= 1
    keep = set(rows[lo:hi + 1].tolist())
    return np.array([r in keep for r in row_ids])


def _share_above(lo: np.ndarray, hi: np.ndarray, w: np.ndarray, x: float) -> float:
    """Share of weight above depth x, each element's weight spread evenly over [lo, hi]."""
    return float(np.sum(w * np.clip((x - lo) / np.maximum(hi - lo, 1e-9), 0.0, 1.0)))


def measures(rel_c: np.ndarray, h: np.ndarray, pot: np.ndarray) -> dict:
    """``rel_c`` element centre depths below the top edge, ``h`` their depth extents, ``pot`` their potency.
    In km: shares within DEPTHS of the top edge and the weighted depth. Normalised by the fault's own depth extent
    (zeta = depth below the top edge / extent, so dip and width drop out): shares in the top third and top half, and
    the weighted zeta."""
    w = pot / pot.sum()
    lo, hi = rel_c - 0.5 * h, rel_c + 0.5 * h
    ext = float(hi.max())
    out = {f"share_{int(x)}km": _share_above(lo, hi, w, x) for x in DEPTHS}
    out["depth_km"] = float(np.sum(w * rel_c))
    out["share_top_third"] = _share_above(lo, hi, w, ext / 3.0)
    out["share_top_half"] = _share_above(lo, hi, w, ext / 2.0)
    out["zeta"] = float(np.sum(w * rel_c) / ext)
    out["extent_km"] = ext
    return out


def ffm_measures(sf: list) -> dict:
    """Trimmed measures of one finite fault (rows per segment by centre depth)."""
    z = np.array([s.depth_km for s in sf])
    h = np.array([s.width_km * math.sin(math.radians(s.dip)) for s in sf])
    slip = np.array([s.slip_m for s in sf])
    area = np.array([s.length_km * s.width_km for s in sf])
    seg = np.array([s.segment for s in sf])
    keep = np.zeros(len(sf), bool)
    for g in np.unique(seg):
        m = seg == g
        rid = np.round(z[m], 1)
        keep[np.flatnonzero(m)[trim_rows(rid, slip[m], area[m])]] = True
    out = {}
    for label, k in (("trimmed", keep), ("untrimmed", np.ones(len(sf), bool))):
        top = float(np.min(z[k] - 0.5 * h[k]))
        out[label] = {**measures(z[k] - top, h[k], slip[k] * area[k]), "top_km": round(top, 2),
                      "depth_extent_km": round(float(np.max(z[k] + 0.5 * h[k]) - top), 2)}
    pot = slip * area
    out["dip_deg"] = float(np.sum(pot * np.array([s.dip for s in sf])) / pot.sum())
    return out


def load_ffms(raw_root: Path) -> list[dict]:
    fe = json.loads(FE.read_text())
    ids = [e["comcat_id"] for e in fe["events"] if e.get("shallow_thrust")]
    files = {f["comcat_id"]: f for f in json.loads(SOURCES.read_text())["ffm"]["files"]}
    out = []
    for cid in ids:
        f = files[cid]
        p = raw_root / f["path"]
        if sha(p) != f["sha256"]:
            raise SystemExit(f"{p}: sha256 does not match final_error_sources.json")
        out.append({"comcat_id": cid, "mw": float(f["magnitude"]), "path": f["path"], "sha256": f["sha256"],
                    **ffm_measures(ffm.read_fsp(p))})
    return out


class PriorDraws:
    """Default-prior ruptures on the basis at given Mw values; weighted measures for any (A, lambda, reference)."""

    def __init__(self, mws: list[float], n: int, seed: int = 20261219):
        self.basis = faults.load_basis(BASIS)
        b = self.basis
        self.pr = prior.Prior(prior.load_params("kuril_kamchatka"), b)
        self.dep = np.array([u.depth_km for u in b.sources])
        self.top = np.array([min(c[2] for c in u.corners) for u in b.sources])
        self.bot = np.array([max(c[2] for c in u.corners) for u in b.sources])
        self.area = np.array([u.length_km * u.width_km for u in b.sources])
        self.row = np.array([u.row for u in b.sources])
        self.basis_top = float(self.top.min())
        self.draws = []        # (event index, units, slip)
        for e, mw in enumerate(mws):
            for i in range(n):
                sc = self.pr.sample(np.random.Generator(np.random.PCG64([seed, e, i])), mw=mw)
                self.draws.append((e, np.array(sc.units), np.array(sc.slip_m)))

    def measures(self, A: float, lam: float, ref: str) -> list[dict]:
        out = []
        for e, u, s in self.draws:
            d = self.dep[u]
            if A <= 0:
                sw = s
            elif ref == "rupture_zeta":
                t0, t1 = float(self.top[u].min()), float(self.bot[u].max())
                sw = s * (1.0 + A * np.exp(-((d - t0) / (t1 - t0)) / lam))
            else:
                d_ref = float(self.top[u].min()) if ref == "rupture_top" else self.basis_top
                sw = s * (1.0 + A * np.exp(-(d - d_ref) / lam))
            k = trim_rows(self.row[u], sw, self.area[u])
            top = float(self.top[u][k].min())
            m = measures(d[k] - top, (self.bot - self.top)[u][k], (sw * self.area[u])[k])
            m["event"] = e
            m["top_km"] = top
            m["top_below_basis_km"] = top - self.basis_top
            out.append(m)
        return out


def band_of(mw: float) -> str:
    return next(b for b, (lo, hi) in BANDS.items() if lo <= mw < hi)


KEYS = ("share_10km", "share_20km", "share_30km", "depth_km", "share_top_third", "share_top_half", "zeta",
        "extent_km")
FIT_KEYS = ("share_top_third", "share_top_half", "zeta")


def band_means(rows: list[dict], bands: list[str]) -> dict:
    out = {}
    for b in BANDS:
        sel = [r for r, bb in zip(rows, bands, strict=True) if bb == b]
        if sel:
            out[b] = {k: round(float(np.mean([r[k] for r in sel])), 4) for k in KEYS} | {"n": len(sel)}
    return out


def misfit(pm: dict, fm: dict) -> float:
    """Fault-weighted mean over bands of the squared normalised differences (the fit)."""
    tot = sum(f["n"] * sum((pm[b][k] - f[k]) ** 2 for k in FIT_KEYS) for b, f in fm.items())
    return tot / sum(f["n"] for f in fm.values())


def misfit_km(pm: dict, fm: dict) -> float:
    """The same for the km measures (reported, not fitted): three shares plus the weighted depth over 20 km."""
    tot = 0.0
    for b, f in fm.items():
        p = pm[b]
        t = sum((p[k] - f[k]) ** 2 for k in KEYS[:3]) + ((p["depth_km"] - f["depth_km"]) / DEPTH_SCALE_KM) ** 2
        tot += f["n"] * t
    return tot / sum(f["n"] for f in fm.values())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-root", required=True, help="directory holding raw/v2/final_error/ (read only)")
    ap.add_argument("--draws", type=int, default=60, help="prior draws per finite fault")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    ffms = load_ffms(Path(a.raw_root))
    fbands = [band_of(f["mw"]) for f in ffms]
    target = band_means([f["trimmed"] for f in ffms], fbands)
    target_untrimmed = band_means([f["untrimmed"] for f in ffms], fbands)
    interface = [i for i, f in enumerate(ffms) if f["dip_deg"] <= 30.0]
    target_interface = band_means([ffms[i]["trimmed"] for i in interface], [fbands[i] for i in interface])
    pd = PriorDraws([f["mw"] for f in ffms], a.draws)
    dbands = [fbands[e] for e, _, _ in pd.draws]
    grid = []
    for ref in REFS:
        for A in A_GRID:
            for lam in (LZ_GRID if ref == "rupture_zeta" else L_GRID):
                if A == 0.0 and (lam != L_GRID[0] or ref != REFS[0]):
                    continue
                pm = band_means(pd.measures(A, lam, ref), dbands)
                grid.append({"reference": ref, "boost": A, "scale": lam, "misfit": round(misfit(pm, target), 6),
                             "misfit_interface": round(misfit(pm, target_interface), 6),
                             "misfit_km": round(misfit_km(pm, target), 6), "bands": pm})
    default = next(g for g in grid if g["boost"] == 0.0)
    best = min(grid, key=lambda g: g["misfit"])
    best_by_ref = {r: min((g for g in grid if g["reference"] == r), key=lambda g: g["misfit"]) for r in REFS}
    best_interface = min(grid, key=lambda g: g["misfit_interface"])
    target_u_misfit = {"default": round(misfit(default["bands"], target_untrimmed), 6),
                       "best_vs_untrimmed": min((g for g in grid), key=lambda g: misfit(g["bands"],
                                                                                         target_untrimmed))}
    target_u_misfit["best_vs_untrimmed"] = {k: target_u_misfit["best_vs_untrimmed"][k]
                                            for k in ("reference", "boost", "scale")}
    # placement: where large interface-like ruptures sit (absolute depth of the trimmed top edge and of the potency)
    big = [i for i in interface if ffms[i]["mw"] >= 7.5]
    d0 = pd.measures(0.0, 1.0, "rupture_top")
    pl = {"faults": [{"comcat_id": ffms[i]["comcat_id"], "mw": ffms[i]["mw"],
                      "top_km": ffms[i]["trimmed"]["top_km"],
                      "potency_depth_km": round(ffms[i]["trimmed"]["top_km"] + ffms[i]["trimmed"]["depth_km"], 2)}
                     for i in big]}
    pt = np.array([r["top_below_basis_km"] for r in d0 if r["event"] in big])
    pdp = np.array([r["top_km"] + r["depth_km"] for r in d0 if r["event"] in big])
    ft = np.array([f["top_km"] for f in pl["faults"]])
    fdp = np.array([f["potency_depth_km"] for f in pl["faults"]])
    pl["summary"] = {
        "n_faults": len(big), "ffm_top_km_median": round(float(np.median(ft)), 2),
        "ffm_top_km_q25_q75": [round(float(q), 2) for q in np.quantile(ft, (0.25, 0.75))],
        "ffm_potency_depth_km_median": round(float(np.median(fdp)), 2),
        "prior_top_below_basis_top_km_median": round(float(np.median(pt)), 2),
        "prior_top_below_basis_top_km_q25_q75": [round(float(q), 2) for q in np.quantile(pt, (0.25, 0.75))],
        "prior_share_top_within_5km_of_basis_top": round(float(np.mean(pt <= 5.0)), 3),
        "prior_potency_depth_km_median": round(float(np.median(pdp)), 2),
        "basis_top_km": round(pd.basis_top, 2),
        "note": "absolute depths: the finite faults' zones have their own trench depths (the Kuril-Kamchatka basis "
                "top edge is given for comparison), so this is indicative only"}
    res = {"what": "calibration of the prior's up-dip slip weight on the shallow-thrust USGS finite faults",
           "inputs": {"final_error": str(FE.relative_to(ROOT)), "final_error_sha256": sha(FE),
                      "sources": str(SOURCES.relative_to(ROOT)), "sources_sha256": sha(SOURCES)},
           "basis": BASIS, "draws_per_fault": a.draws, "trim": f"Somerville et al. (1999) edge rows, {TRIM}",
           "measure": "potency (slip x area); depth below the trimmed fault's top edge",
           "misfit": "fault-weighted mean over Mw bands of the squared differences of the top-third share, the "
                     "top-half share and the weighted zeta (normalised by each fault's depth extent); misfit_km: "
                     f"the three km shares plus the weighted depth / {DEPTH_SCALE_KM:.0f} km, reported only",
           "n_faults": len(ffms), "n_interface_dip_le_30": len(interface),
           "result": (f"fitted boost {best['boost']:g} ({best['reference']}): "
                      + ("no up-dip weight; the default prior is already more top-heavy, relative to its own top "
                         "edge, than the finite faults" if best["boost"] == 0.0 else "an up-dip weight is supported")),
           "best_by_reference_note": "boost 0 is the default prior and is listed once, under rupture_top; the "
                                     "basis_top and rupture_zeta entries are the best boost > 0 of those forms",
           "resolution_bias": RESOLUTION_BIAS,
           "target": target, "target_untrimmed": target_untrimmed, "target_interface": target_interface,
           "prior_default": default, "best": best, "best_by_reference": best_by_ref,
           "misfit_against_untrimmed_target": target_u_misfit, "placement_interface_mw_ge_7.5": pl,
           "best_on_interface_subset": best_interface,
           "faults": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in f.items()} for f in ffms],
           "grid": [{k: g[k] for k in ("reference", "boost", "scale", "misfit", "misfit_interface", "misfit_km")}
                    for g in grid]}
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print("target (trimmed FFMs):", json.dumps(target))
    print("default prior:", json.dumps(default["bands"]), "misfit", default["misfit"])
    for r, g in best_by_ref.items():
        print(f"best {r}: A {g['boost']} lambda {g['scale']} misfit {g['misfit']}", json.dumps(g["bands"]))
    print("best on interface subset:", best_interface["reference"], best_interface["boost"],
          best_interface["scale"], best_interface["misfit_interface"])
    print("against the untrimmed target:", json.dumps(target_u_misfit))
    print("placement:", json.dumps(pl["summary"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
