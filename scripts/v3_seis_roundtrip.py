#!/usr/bin/env python3
"""The W-phase tool's synthetic round trip (docs/v3/seismic_tools.md, 5): records with known sources, made by Pyrocko's
engine on the fomosto W-phase store (QSSP2017, ak135-f with its ocean), go through the tool (ga-wphase on the Mineos
PREM-with-ocean database), and the tool's own error in Mww and the centroid is measured. The two sides differ in
method and Earth model, as the seismic desk's no-inverse-crime rule asks.

Stages:
  cases    the source list -> CASES_JSON: six zones x three unit-source epicentres (V2's bases) x thrust (the patch's
           strike, dip 20, rake 90), strike-slip (dip 90, rake 0) and normal (dip 45, rake -90) x depths x Mw, a
           triangular moment rate starting at the origin with the GCMT half-duration 1.05e-8 M0^(1/3) (dyne cm)
  invert   every OUT_SYN/<case>.npz (scripts/v3_seis_rt_pyrocko.py) -> STS-1-like velocity counts (second-order,
           360 s, damping 0.707, 2e9 counts per m/s, float64, 1500 s of zeros before the origin) -> one ga-wphase job
           per case and release time -> one JSON line per job (truth, estimate, errors) on stdout
  report   JSONL -> summary statistics (JSON)

usage:
  v3_seis_roundtrip.py cases EPICENTRES_JSON CASES_JSON
  v3_seis_roundtrip.py invert CASES_JSON SYN_DIR JOB_DIR GF_H5 PYTHON_WP [--release 1200,7200] [--par 8] [--workers 4]
  v3_seis_roundtrip.py report RESULTS_JSONL [RESULTS_JSONL ...]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

ORIGIN = 1748736000.0          # 2025-06-01T00:00:00Z; any fixed epoch
MECHS = {"thrust": (None, 20.0, 90.0), "strikeslip": (None, 90.0, 0.0), "normal": (None, 45.0, -90.0)}
PRE_S = 1500.0                 # zeros before the origin (ga-wphase's t_beforeP)


def m0_of(mw: float) -> float:
    return 10 ** (1.5 * mw + 9.1)


def half_duration(m0: float) -> float:
    return 1.05e-8 * (m0 * 1e7) ** (1.0 / 3.0)


def cmd_cases(args):
    epis = json.loads(Path(args.epicentres).read_text())
    depths = [int(x) for x in args.depths.split(",")]
    full_mw = [float(x) for x in args.mw.split(",")]
    sub_mw = [float(x) for x in args.mw_sub.split(",")] if args.mw_sub else []
    cases = []
    for zone, pts in sorted(epis.items()):
        for k, p in enumerate(pts):
            for mech, (_, dip, rake) in MECHS.items():
                for d in depths:
                    for mw in full_mw + (sub_mw if k == 1 else []):
                        m0 = m0_of(mw)
                        cases.append({"id": f"{zone}-{k}-{mech}-d{d:03d}-m{mw:.1f}", "zone": zone, "lat": p["lat"],
                                      "lon": p["lon"], "depth_km": float(d), "strike": p["strike"], "dip": dip,
                                      "rake": rake, "mw": mw, "m0": m0, "half_duration": half_duration(m0),
                                      "origin_time": ORIGIN})
    Path(args.out).write_text(json.dumps(cases, indent=0))
    print(len(cases), "cases")


# ---------------------------------------------------------------- invert

def sts1_like():
    from tsunamisim_v3.seismic.tools import wphase as WP

    w0 = 2 * math.pi / 360.0
    p = w0 * complex(-0.707, 0.707)
    f_norm = 0.02
    s = 2j * math.pi * f_norm
    a0 = 1.0 / abs(s * s / ((s - p) * (s - p.conjugate())))
    return WP.Response(poles=[p, p.conjugate()], zeros=[0j, 0j], normalization=a0, normalization_freq=f_norm,
                       sensitivity=2.0e9, sensitivity_freq=f_norm)


def to_counts(u: np.ndarray, dt: float, resp) -> np.ndarray:
    """Displacement (m) -> counts of the second-order velocity seismometer (bilinear transform, causal)."""
    from scipy.signal import bilinear, lfilter

    p = resp.poles[0]
    b = [resp.sensitivity * resp.normalization, 0.0, 0.0]
    a = [1.0, -2.0 * p.real, abs(p) ** 2]
    bz, az = bilinear(b, a, fs=1.0 / dt)
    v = np.gradient(u, dt)
    return lfilter(bz, az, v)


def kagan_deg(m1, m2) -> float:
    """Kagan angle between the principal axes of two moment tensors [rr, tt, pp, rt, rp, tp]."""
    def mat(m):
        rr, tt, pp, rt, rp, tp = m
        return np.array([[rr, rt, rp], [rt, tt, tp], [rp, tp, pp]])

    _, v1 = np.linalg.eigh(mat(m1))
    _, v2 = np.linalg.eigh(mat(m2))
    if np.linalg.det(v1) < 0:
        v1[:, 2] *= -1
    if np.linalg.det(v2) < 0:
        v2[:, 2] *= -1
    best = 180.0
    for s in ([1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]):
        r = v1 @ np.diag(s) @ v2.T
        c = np.clip((np.trace(r) - 1.0) / 2.0, -1.0, 1.0)
        best = min(best, math.degrees(math.acos(c)))
    return best


def tensor_corr(m1, m2) -> float:
    w = np.array([1, 1, 1, 2, 2, 2.0])
    a, b = np.asarray(m1, float), np.asarray(m2, float)
    return float((a * b * w).sum() / math.sqrt((a * a * w).sum() * (b * b * w).sum()))


def great_circle_km(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    c = math.sin(p1) * math.sin(p2) + math.cos(p1) * math.cos(p2) * math.cos(dl)
    return 6371.0 * math.acos(max(-1.0, min(1.0, c)))


def invert_one(case: dict, syn: Path, job_root: Path, gf: str, python: str, release: float, workers: int) -> dict:
    from tsunamisim_v3.seismic.tools import wphase as WP

    z = np.load(syn)
    dt = float(z["dt"])
    tmin = float(z["tmin"])
    n_pre = round(float((tmin - (ORIGIN - PRE_S)) / dt))
    resp = sts1_like()
    recs = []
    for i, sid in enumerate(z["ids"]):
        net, sta, _ = str(sid).split(".")
        u = np.concatenate([np.zeros(n_pre), z["data"][i]])
        recs.append(WP.Record(net, sta, "00", "LHZ", float(z["lat"][i]), float(z["lon"][i]), 0.0,
                              ORIGIN - PRE_S, dt, to_counts(u, dt, resp), resp))
    job_dir = job_root / f"{case['id']}-r{int(release)}"
    hypo = {"id": case["id"], "latitude": case["lat"], "longitude": case["lon"], "depth": case["depth_km"],
            "time": ORIGIN}
    job = WP.make_job(recs, hypo, ORIGIN + release, job_dir, gf, n_workers=workers)
    s = WP.run_job(job, python, timeout_s=3600)
    m_true = [float(x) for x in z["m6_use"]]
    mw_true = (math.log10(float(z["m0"])) - 9.1) / 1.5
    out = {"id": case["id"], "release_s": release, "zone": case["zone"], "mech": case["id"].split("-")[2],
           "depth_km": case["depth_km"], "mw": mw_true, "half_duration": case["half_duration"],
           "n_stations_in": len(recs), "ok": s.get("ok"), "error": s.get("error"),
           "n_warnings": len(s.get("warnings") or [])}
    if s.get("ok"):
        c = s["centroid"]
        mt = s["ol3"]["moment_tensor"]
        out.update({"mww": s["mww"], "d_mww": s["mww"] - mw_true, "preliminary_mw": s.get("preliminary_mw"),
                    "ol2_mw": (s.get("ol2") or {}).get("mw"),
                    "centroid": [c["latitude"], c["longitude"], c["depth"]],
                    "d_horiz_km": great_circle_km(case["lat"], case["lon"], c["latitude"], c["longitude"]),
                    "d_depth_km": c["depth"] - case["depth_km"], "time_delay": s["ol3"]["time_delay"],
                    "kagan_deg": kagan_deg(m_true, mt), "tensor_corr": tensor_corr(m_true, mt),
                    "n_channels": s["ol3"]["n_channels"], "misfit": s["ol3"]["misfit"]})
    return out


def cmd_invert(args):
    cases = {c["id"]: c for c in json.loads(Path(args.cases).read_text())}
    syn_dir, job_root = Path(args.syn), Path(args.jobs)
    releases = [float(x) for x in args.release.split(",")]
    todo = []
    for p in sorted(syn_dir.glob("*.npz")):
        cid = p.stem
        if cid in cases:
            for r in releases:
                todo.append((cases[cid], p, r))
    with cf.ThreadPoolExecutor(args.par) as ex:
        futs = [ex.submit(invert_one, c, p, job_root, args.gf, args.python, r, args.workers) for c, p, r in todo]
        for f in futs:
            print(json.dumps(f.result()), flush=True)


# ---------------------------------------------------------------- report

def q(a, p):
    return float(np.percentile(a, p)) if len(a) else None


def cmd_report(args):
    rows = []
    for path in args.results:
        rows += [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    out = {"n_jobs": len(rows), "n_ok": sum(1 for r in rows if r.get("ok"))}
    groups: dict = {}
    for r in rows:
        if not r.get("ok"):
            continue
        for key in ("all", f"release={int(r['release_s'])}", f"mech={r['mech']}", f"mw={r['mw']:.1f}",
                    f"depth={int(r['depth_km']) // 10 * 10}s", f"zone={r['zone']}"):
            groups.setdefault(key, []).append(r)
    summ = {}
    for k, g in sorted(groups.items()):
        d = np.array([r["d_mww"] for r in g])
        summ[k] = {"n": len(g), "d_mww_mean": float(d.mean()), "d_mww_sd": float(d.std(ddof=1)) if len(g) > 1 else None,
                   "d_mww_p05": q(d, 5), "d_mww_p50": q(d, 50), "d_mww_p95": q(d, 95),
                   "abs_d_mww_p95": q(np.abs(d), 95),
                   "horiz_km_p50": q([r["d_horiz_km"] for r in g], 50),
                   "horiz_km_p95": q([r["d_horiz_km"] for r in g], 95),
                   "depth_err_mean": float(np.mean([r["d_depth_km"] for r in g])),
                   "abs_depth_err_p50": q([abs(r["d_depth_km"]) for r in g], 50),
                   "abs_depth_err_p95": q([abs(r["d_depth_km"]) for r in g], 95),
                   "kagan_p50": q([r["kagan_deg"] for r in g], 50), "kagan_p95": q([r["kagan_deg"] for r in g], 95),
                   "time_delay_minus_hd_p50": q([r["time_delay"] - r["half_duration"] for r in g], 50)}
    out["groups"] = summ
    out["failures"] = [{"id": r["id"], "release_s": r["release_s"], "error": (r.get("error") or "")[:200]}
                       for r in rows if not r.get("ok")]
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("cases")
    a.add_argument("epicentres")
    a.add_argument("out")
    a.add_argument("--depths", default="30,31,40,41,50,51,60,61,70,71,80")
    a.add_argument("--mw", default="8.0")
    a.add_argument("--mw-sub", default="7.0,9.0")
    b = sub.add_parser("invert")
    b.add_argument("cases")
    b.add_argument("syn")
    b.add_argument("jobs")
    b.add_argument("gf")
    b.add_argument("python")
    b.add_argument("--release", default="1200,7200")
    b.add_argument("--par", type=int, default=8)
    b.add_argument("--workers", type=int, default=4)
    c = sub.add_parser("report")
    c.add_argument("results", nargs="+")
    args = ap.parse_args()
    {"cases": cmd_cases, "invert": cmd_invert, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
