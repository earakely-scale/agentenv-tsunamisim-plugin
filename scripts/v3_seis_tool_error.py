#!/usr/bin/env python3
"""The W-phase tool's own Mww error by depth and mechanism class (decision T9 A; docs/v3/seismic_tools.md, 4.1).

Reads the round trip's per-job results (scripts/v3_seis_roundtrip.py invert: one JSON line per job, with the true
depth, the mechanism, Mw, the release time and d_mww = tool Mww - true Mw) and fits the error with depth class
(<= 25 km, > 25 km) and mechanism class (thrust, strike-slip, normal) as covariates: a cell-means model, every cell
its own mean and spread. For each cell: the jobs, mean, standard deviation, a robust spread (1.4826 x the median
absolute deviation), quantiles and the largest error, and the same split by release time and by Mw as diagnostics.
How much of the spread the covariates explain is reported too (the pooled within-cell sd against the overall sd).

Mechanism class of a source with rake r (degrees, wrapped to (-180, 180]): thrust for 45 <= r <= 135, normal for
-135 <= r <= -45, strike-slip otherwise (the round trip's sources: thrust rake 90 dip 20, strike-slip rake 0 dip 90,
normal rake -90 dip 45).

usage: v3_seis_tool_error.py OUT_JSON RESULTS_JSONL [RESULTS_JSONL ...]
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

DEPTH_EDGE_KM = 25.0
DEPTH_CLASSES = ("le25", "gt25")
MECH_CLASSES = ("thrust", "strikeslip", "normal")
QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)


def depth_class(depth_km: float) -> str:
    return "le25" if depth_km <= DEPTH_EDGE_KM else "gt25"


def mech_class(rake_deg: float) -> str:
    r = (rake_deg + 180.0) % 360.0 - 180.0
    if r == -180.0:
        r = 180.0
    if 45.0 <= r <= 135.0:
        return "thrust"
    if -135.0 <= r <= -45.0:
        return "normal"
    return "strikeslip"


def stats(d: np.ndarray) -> dict:
    d = np.asarray(d, dtype=float)
    out = {"n": int(d.size)}
    if d.size == 0:
        return out
    med = float(np.median(d))
    out.update({"mean": float(d.mean()), "sd": float(d.std(ddof=1)) if d.size > 1 else None,
                "robust_sd": float(1.4826 * np.median(np.abs(d - med))),
                "quantiles": {f"p{round(q * 100):02d}": float(np.quantile(d, q)) for q in QUANTILES},
                "abs_p95": float(np.quantile(np.abs(d), 0.95)), "max_abs": float(np.abs(d).max())})
    return out


def fit(rows: list[dict]) -> dict:
    """Cell-means fit of d_mww over depth class x mechanism class, with diagnostics."""
    ok = [r for r in rows if r.get("ok")]
    cells, resid = {}, []
    for dc in DEPTH_CLASSES:
        for mc in MECH_CLASSES:
            g = [r for r in ok if depth_class(r["depth_km"]) == dc and r["mech"] == mc]
            d = np.array([r["d_mww"] for r in g])
            c = stats(d)
            if g:
                resid += list(d - d.mean())
                c["by_release_s"] = {str(int(t)): stats(np.array([r["d_mww"] for r in g if r["release_s"] == t]))
                                     for t in sorted({r["release_s"] for r in g})}
                c["by_mw"] = {f"{m:.1f}": stats(np.array([r["d_mww"] for r in g if round(r["mw"], 1) == m]))
                              for m in sorted({round(r["mw"], 1) for r in g})}
                c["depths_km"] = sorted({float(r["depth_km"]) for r in g})
            cells[f"{dc}/{mc}"] = c
    allv = np.array([r["d_mww"] for r in ok])
    n_cells = sum(1 for c in cells.values() if c["n"])
    pooled = float(np.sqrt(np.sum(np.square(resid)) / (len(resid) - n_cells))) if len(resid) > n_cells else None
    return {"n_jobs": len(rows), "n_ok": len(ok), "failed": [r["id"] for r in rows if not r.get("ok")],
            "all": stats(allv), "pooled_within_cell_sd": pooled,
            "margins": {"depth": {dc: stats(np.array([r["d_mww"] for r in ok if depth_class(r["depth_km"]) == dc]))
                                  for dc in DEPTH_CLASSES},
                        "mech": {mc: stats(np.array([r["d_mww"] for r in ok if r["mech"] == mc]))
                                 for mc in MECH_CLASSES}},
            "cells": cells}


def main():
    out, paths = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
    rows = []
    sources = []
    for p in paths:
        b = p.read_bytes()
        lines = [json.loads(x) for x in b.decode().splitlines() if x.strip()]
        rows += lines
        sources.append({"file": p.name, "jobs": len(lines), "sha256": hashlib.sha256(b).hexdigest()})
    res = {"description": "The W-phase tool's own Mww error (tool Mww - true Mw) from the synthetic round trip "
                          "(docs/v3/seismic_tools.md, 4.1), fitted with depth class and mechanism class as "
                          "covariates (decision T9 A): a cell-means model. Diagnostics split each cell by release "
                          "time and Mw.",
           "depth_classes": {"le25": f"depth <= {DEPTH_EDGE_KM:g} km", "gt25": f"depth > {DEPTH_EDGE_KM:g} km"},
           "mechanism_classes": {"thrust": "45 <= rake <= 135", "normal": "-135 <= rake <= -45",
                                 "strikeslip": "otherwise"},
           "sources": sources}
    res.update(fit(rows))
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({"n_ok": res["n_ok"], "all": {k: res["all"][k] for k in ("mean", "sd")},
                      "pooled_within_cell_sd": res["pooled_within_cell_sd"],
                      "cells": {k: [v["n"], round(v.get("mean", 0), 3), round(v.get("sd") or 0, 3)]
                                for k, v in res["cells"].items()}}))


if __name__ == "__main__":
    main()
