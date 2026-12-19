"""Which features of the synthetic truth could produce the real within-event DART spread? DRY RUN sensitivity.

This is not a gate and changes no prior: every variant is written under raw/ and used as truth only.

Parts:

1. ``ffm``: the zone's two USGS finite faults against prior draws of the same Mw, on the 8' basis. Each FSP
   subfault's moment goes to the nearest unit source in 3-D. Measures: moment share of the two shallowest rows,
   moment-weighted depth, the area holding half the moment, and peak unit slip.
2. ``check``: ``scripts/v2_final_error.py check`` with the truth drawn from variants of the zone's prior (slip
   roughness, an up-dip slip weight, kinematic rupture timing), the forecasts unchanged. Reported: the spreads of
   the released-solution forecast overall, at SNR >= 10, by Mw band, and Mw-matched to the real point-source target.
   The Mw match weights each band's within-event variance by the real events' DARTs - 1, from M1's
   ``scripts/v2_m1ps.py`` (results.json and wphase.json).

Usage: .venv/bin/python -I scripts/v2_prior_sensitivity.py [--n 1000] [--workers 6] [--m1ps-dir DIR]
       [--m1-summary residuals_m1a_summary.json]
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tsunamisim_v2 import faults, ffm, hindcast, prior

ZONE = "kuril_kamchatka"
STORE = ROOT / "raw/v2/greens/kuril_kamchatka_pacific_4m_c2_36h/greens.npz"
RAW = ROOT / "raw/v2/sensitivity"
OUT = ROOT / "data/v2/prior/sensitivity_8m.json"
M1PS = ROOT / "data/v2/m1/pointsource"
M1_SUMMARY = ROOT / "data/v2/m1/residuals_m1a_summary.json"
KINEMATIC = ROOT / "data/v2/prior/kuril_kamchatka_kinematic.json"
ROUGH = {"alpha": 1.25, "corr_frac_strike": 0.2, "corr_frac_dip": 0.2}
VERY_ROUGH = {"alpha": 2.0, "corr_frac_strike": 0.1, "corr_frac_dip": 0.1}
UPDIP3 = {"depth_weight": {"boost": 3.0, "scale_km": 10.0}}
UPDIP6 = {"depth_weight": {"boost": 6.0, "scale_km": 10.0}}
VARIANTS = {   # name: (slip overrides, kinematic on)
    "default": ({}, False),
    "kinematic": ({}, True),
    "rough": (ROUGH, False),
    "very_rough": (VERY_ROUGH, False),
    "updip3": (UPDIP3, False),
    "updip6": (UPDIP6, False),
    "updip3_kinematic": (UPDIP3, True),
    "rough_kinematic": (ROUGH, True),
    "updip3_rough_kinematic": ({**UPDIP3, **ROUGH}, True),
    "updip3_very_rough_kinematic": ({**UPDIP3, **VERY_ROUGH}, True),
}
FORECAST = "released_with_layer"
WORLDS = ("discrepancy_and_noise", "no_discrepancy")
BANDS = ("mw_lt_8", "mw_8_to_8.5", "mw_ge_8.5")
# M1's point-source forecasts on M1b's 11 megathrust events, all usable DARTs (docs/v2/hindcast.md, point-source
# section): slab-like plane (primary) and the USGS finite fault on the same DARTs
TARGET = {"point_source_slab_like": {"median_ratio": 0.75, "sigma_ln": 0.61, "between": 0.46, "within": 0.47,
                                     "snr_ge_10": {"median_ratio": 0.58, "sigma_ln": 0.59, "between": 0.79,
                                                   "within": 0.35}},
          "usgs_ffm": {"median_ratio": 0.84, "sigma_ln": 0.59, "between": 0.45, "within": 0.43}}
MU = 4e10


def _rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return Path(p).name


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------ part 1: FFM vs prior

def _slip_metrics(s: np.ndarray, area: np.ndarray, depth: np.ndarray, row: np.ndarray, n_rows: int) -> dict:
    m = s * area
    on = s > 0
    order = np.argsort(-s[on], kind="stable")
    cm = np.cumsum(m[on][order]) / m.sum()
    a50 = float(np.cumsum(area[on][order])[np.searchsorted(cm, 0.5)])
    rows = [float(m[row == r].sum() / m.sum()) for r in range(n_rows)]
    return {"row_share": rows, "top2_share": rows[0] + rows[1], "moment_depth_km": float((m * depth).sum() / m.sum()),
            "a50_km2": a50, "peak_slip_m": float(s.max())}


def ffm_part(n_draws: int) -> dict:
    b = faults.load_basis(ZONE)
    lat = np.array([u.lat for u in b.sources])
    lon = np.array([u.lon for u in b.sources])
    dep = np.array([u.depth_km for u in b.sources])
    row = np.array([u.row for u in b.sources])
    area = np.array([u.length_km * u.width_km for u in b.sources])
    p_up = copy.deepcopy(prior.load_params(ZONE))
    p_up["slip"].update(copy.deepcopy(UPDIP3))
    priors = {"prior": prior.Prior(prior.load_params(ZONE), b), "updip3": prior.Prior(p_up, b)}
    out = {}
    for ev in ("2006-11-15-kuril", "2025-07-29-kamchatka"):
        path = hindcast.fsp_path(ev)
        sf = ffm.read_fsp(path)
        s_u = np.zeros(len(b.sources))
        m0 = 0.0
        for x in sf:
            k = int(np.argmin(faults.gc_km(x.lat, x.lon, lat, lon) ** 2 + (dep - x.depth_km) ** 2))
            s_u[k] += x.slip_m * x.length_km * x.width_km / area[k]
            m0 += MU * x.slip_m * x.length_km * x.width_km * 1e6
        mw = round(prior.m0_to_mw(m0), 2)
        f = _slip_metrics(s_u, area, dep, row, b.n_rows)
        z = np.array([x.depth_km for x in sf])
        mm = np.array([x.slip_m * x.length_km * x.width_km for x in sf])
        f["fsp_share_above_20km"] = float(mm[z < 20.0].sum() / mm.sum())
        out[ev] = {"fsp": _rel(path), "fsp_sha256": sha(path), "mw_fsp": mw, "n_draws": n_draws,
                   "ffm_row_share": [round(x, 3) for x in f["row_share"]],
                   "ffm_share_above_20km_fsp": round(f["fsp_share_above_20km"], 3)}
        for label, pr in priors.items():
            draws = []
            for i in range(n_draws):
                sc = pr.sample(np.random.Generator(np.random.PCG64([20261219, i])), mw=mw)
                s = np.zeros(len(b.sources))
                s[sc.units] = sc.slip_m
                draws.append(_slip_metrics(s, area, dep, row, b.n_rows))
            p = {}
            for key, tail in (("top2_share", "ge"), ("moment_depth_km", "le"), ("a50_km2", "le"),
                              ("peak_slip_m", "ge")):
                v = np.array([d[key] for d in draws])
                p[key] = {"median": round(float(np.median(v)), 3), "q10": round(float(np.quantile(v, 0.1)), 3),
                          "q90": round(float(np.quantile(v, 0.9)), 3), "ffm": round(f[key], 3),
                          f"p_{tail}_ffm": round(float(np.mean(v >= f[key]) if tail == "ge" else
                                                       np.mean(v <= f[key])), 4)}
            p["row_share_mean"] = [round(float(np.mean([d["row_share"][r] for d in draws])), 3)
                                   for r in range(b.n_rows)]
            out[ev][f"{label}_vs_ffm"] = p
    return out


# ------------------------------------------------------------------ part 2: the check with variant truths

def write_variant(name: str, slip: dict, kin: bool) -> Path:
    d = copy.deepcopy(prior.load_params(ZONE))
    d["prior_version"] = f"{d['prior_version']}-sens-{name}"
    d["slip"].update(copy.deepcopy(slip))
    if kin:
        d["kinematic"] = json.loads(KINEMATIC.read_text())["kinematic"]
    d["notes"] = "sensitivity variant (truth only, DRY RUN); scripts/v2_prior_sensitivity.py; never a zone's prior"
    p = RAW / "params" / f"{ZONE}_sens_{name}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, indent=1) + "\n")
    return p


def run_check(name: str, params: Path | None, n: int, m1_summary: Path) -> Path:
    out = RAW / f"check_{name}.json"
    cmd = [sys.executable, "-I", str(ROOT / "scripts/v2_final_error.py"), "check", "--zone", ZONE,
           "--store", str(STORE), "--n", str(n), "--m1-summary", str(m1_summary), "--out", str(out)]
    if params is not None:
        cmd += ["--truth-params", str(params)]
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    subprocess.run(cmd, check=True, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return out


def _short(v: dict) -> dict:
    return {"median_ratio": v["median_ratio"], "sigma_ln": v["sigma_ln"], "between": v.get("sigma_between_event"),
            "within": v["sigma_within_event"], "n": v["n"], "n_events": v["n_events"]}


def real_weights(m1ps: Path) -> dict:
    """DARTs - 1 of each real event (all usable DARTs, slab-like line) summed per Mw band of its W-phase Mww."""
    res = json.loads((m1ps / "results.json").read_text())["per_event"]
    ww = json.loads((m1ps / "wphase.json").read_text())["events"]
    w = dict.fromkeys(BANDS, 0)
    events = {}
    for ev, r in res.items():
        n = int(r["point_source_slab_like"]["n"])
        mw = float(ww[ev]["mww"])
        band = "mw_lt_8" if mw < 8.0 else ("mw_8_to_8.5" if mw < 8.5 else "mw_ge_8.5")
        w[band] += max(n - 1, 0)
        events[ev] = {"mww": mw, "n_darts": n, "band": band}
    return {"dof_by_band": w, "events": events,
            "sources": {"results": sha(m1ps / "results.json"), "wphase": sha(m1ps / "wphase.json")}}


def matched_within(by_mw: dict, dof: dict) -> float:
    tot = sum(dof.values())
    return float(np.sqrt(sum(dof[b] * by_mw[b]["sigma_within_event"] ** 2 for b in BANDS) / tot))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--n-ffm-draws", type=int, default=400)
    ap.add_argument("--m1ps-dir", default=str(M1PS))
    ap.add_argument("--m1-summary", default=str(M1_SUMMARY))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    weights = real_weights(Path(a.m1ps_dir))
    params = {k: (None if k == "default" else write_variant(k, *v)) for k, v in VARIANTS.items()}
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        outs = dict(zip(VARIANTS, ex.map(lambda k: run_check(k, params[k], a.n, Path(a.m1_summary)), VARIANTS),
                        strict=True))
    checks = {}
    for k, p in outs.items():
        d = json.loads(p.read_text())
        row = {"slip": VARIANTS[k][0], "kinematic": VARIANTS[k][1],
               "params_sha256": None if params[k] is None else sha(params[k]), "check_sha256": sha(p)}
        for w in WORLDS:
            sp = d["spreads"][FORECAST][w]
            bm = d["spreads_by_mw"][FORECAST][w]
            row[w] = {"all": _short(sp["all"]), "snr_ge_10": _short(sp["snr_ge_10"]),
                      "by_mw": {b: _short(bm[b]) for b in BANDS},
                      "within_mw_matched": round(matched_within(bm, weights["dof_by_band"]), 4)}
        checks[k] = row
    first = json.loads(next(iter(outs.values())).read_text())
    res = {"status": "DRY RUN sensitivity, not a gate; no prior is changed",
           "store": _rel(STORE), "store_sha256": first["store_sha256"], "n": a.n, "forecast": FORECAST,
           "check": "scripts/v2_final_error.py check --truth-params <variant>", "discrepancy": first["discrepancy"],
           "noise": first["noise"], "target": TARGET, "real_mw_weights": weights,
           "ffm": ffm_part(a.n_ffm_draws), "checks": checks}
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    for k, r in checks.items():
        x = r["discrepancy_and_noise"]
        print(f"{k:30s} all w {x['all']['within']:.3f} b {x['all']['between']:.3f} med {x['all']['median_ratio']:.3f}"
              f" | Mw-matched w {x['within_mw_matched']:.3f} | Mw>=8.5 w {x['by_mw']['mw_ge_8.5']['within']:.3f}"
              f" | SNR>=10 w {x['snr_ge_10']['within']:.3f} med {x['snr_ge_10']['median_ratio']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
