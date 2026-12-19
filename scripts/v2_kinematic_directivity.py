"""How much does kinematic rupture timing (src/tsunamisim_v2/kinematic.py) move DART first-wave peaks?

DRY RUN-level diagnosis on a Green's function store, not a gate. Two parts:

1. The two Tier-1 events with a published finite-fault model: the slip vector the projection gate fitted to each
   model (``projection[event]["slip"]`` in the gate JSON), timed from the USGS hypocentre with the model's average
   rupture speed and rise time (headers of the USGS FSP files), against the same slip released at once. Per DART:
   ratio kinematic / instantaneous of the true first-wave peak (``v2_final_error.true_fw_peak``).
2. The prior scenarios the final-error check uses (seed CHECK_SEED, indices 0..n-1), timed by the proposed variant
   ``kuril_kamchatka_kinematic``: the within-event spread of ln(kinematic / instantaneous) peak, by Mw band. This
   is the extra DART-to-DART spread the timing alone can add to a synthetic world.

Usage: .venv/bin/python -I scripts/v2_kinematic_directivity.py [--store ...] [--gate ...] [--n 300] [--out ...]
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tsunamisim_v2 import faults, greens, kinematic, prior

_spec = importlib.util.spec_from_file_location("v2_final_error", ROOT / "scripts" / "v2_final_error.py")
fe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fe)

STORE = ROOT / "raw/v2/greens/kuril_kamchatka_pacific_4m_c2_36h/greens.npz"
GATE = ROOT / "data/v2/greens/kuril_kamchatka_pacific_4m_c2_36h_gate.json"
OUT = ROOT / "data/v2/prior/kinematic_directivity_8m.json"
VARIANT = "kuril_kamchatka_kinematic"
# USGS NEIC finite-fault products, FSP file headers (hypocentre; average rupture speed avVr; average rise time avTr)
FFM_TIMING = {
    "2025-07-29-kamchatka": {"lat": 52.505, "lon": 160.184, "depth_km": 17.0, "vr_km_s": 1.92, "rise_s": 27.14},
    "2006-11-15-kuril": {"lat": 46.51, "lon": 153.39, "depth_km": 15.25, "vr_km_s": 2.01, "rise_s": 7.54},
}
BANDS = (("all", 0.0, 10.0), ("Mw<8", 0.0, 8.0), ("8<=Mw<8.5", 8.0, 8.5), ("Mw>=8.5", 8.5, 10.0))


def _rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def dynamic_units(store, units) -> np.ndarray:
    G = np.asarray(store.G["dart"][list(units)], np.float64)
    return G - G[..., :1]


def moment_duration_s(onsets: np.ndarray, slip: np.ndarray, area: np.ndarray, q: float) -> float:
    """Onset time by which a share q of the scenario's moment (slip x area) has started."""
    order = np.argsort(onsets, kind="stable")
    w = np.cumsum((slip * area)[order])
    return float(onsets[order][np.searchsorted(w, q * w[-1])])


def event_part(store, basis, gate: dict, dt: float) -> dict:
    ids = store.ids["dart"]
    area = np.array([u.length_km * u.width_km for u in basis.sources])
    lat = np.array([u.lat for u in basis.sources])
    lon = np.array([u.lon for u in basis.sources])
    dep = np.array([u.depth_km for u in basis.sources])
    out = {}
    for ev, t in FFM_TIMING.items():
        s = np.asarray(gate["projection"][ev]["slip"], np.float64)
        units = [int(k) for k in np.flatnonzero(s)]
        d2 = np.asarray(faults.gc_km(t["lat"], t["lon"], lat, lon)) ** 2 + (dep - t["depth_km"]) ** 2
        sc = {"units": units, "slip_m": list(s[units]), "hypo_unit": int(np.argmin(d2)), "hypo_lat": t["lat"],
              "hypo_lon": t["lon"], "hypo_depth_km": t["depth_km"]}
        kin = kinematic.Kinematics(t["vr_km_s"], t["vr_km_s"], t["rise_s"])
        on = kinematic.unit_onsets_s(basis, sc, kin)
        G = dynamic_units(store, units)
        xi = np.tensordot(s[units], G, axes=(0, 0))
        xk = kinematic.shifted_superposition(G, s[units], on, kin.rise_s, dt)
        darts, seen = [], set()
        for j, rid in enumerate(ids):            # one row per DART: its first cell in the store
            name = rid.split(":")[1]
            pi = fe.true_fw_peak(xi[j])
            if name in seen or pi < 0.01:
                continue
            seen.add(name)
            darts.append({"dart": name, "lat": round(float(store_lat(rid)), 2), "lon": round(float(store_lon(rid)), 2),
                          "peak_inst_m": round(float(pi), 4),
                          "ratio_kin_over_inst": round(float(fe.true_fw_peak(xk[j]) / pi), 3)})
        lr = np.log([d["ratio_kin_over_inst"] for d in darts])
        out[ev] = {"timing": t, "hypo_unit": sc["hypo_unit"], "n_units": len(units),
                   "duration_s_max_onset": round(float(on.max()), 1),
                   "duration_s_90pct_moment": round(moment_duration_s(on, s[units], area[units], 0.9), 1),
                   "n_darts": len(darts), "median_ratio": round(float(np.exp(np.median(lr))), 3),
                   "sd_ln_ratio": round(float(lr.std(ddof=1)), 4), "darts": darts}
    return out


_RECV: dict = {}


def _recv(rid: str) -> dict:
    if not _RECV:
        for r in json.loads((ROOT / "data/v2/greens/receivers_pacific_4m_c2.json").read_text())["receivers"]:
            _RECV[r["id"]] = r
    return _RECV[rid]


def store_lat(rid: str) -> float:
    return _recv(rid)["lat"]


def store_lon(rid: str) -> float:
    return _recv(rid)["lon"]


def prior_part(store, basis, n: int, dt: float) -> dict:
    pr = prior.Prior(prior.load_params("kuril_kamchatka"), basis)
    var = prior.load_params(VARIANT)
    area = np.array([u.length_km * u.width_km for u in basis.sources])
    per = []
    for i in range(n):
        sc = pr.scenario(fe.CHECK_SEED, i)
        kin = kinematic.draw(var, fe.CHECK_SEED, i, sc.m0_nm)
        units = [int(k) for k in sc.units]
        slip = np.asarray(sc.slip_m, np.float64)
        G = dynamic_units(store, units)
        on = kinematic.unit_onsets_s(basis, sc, kin)
        xi = np.tensordot(slip, G, axes=(0, 0))
        xk = kinematic.shifted_superposition(G, slip, on, kin.rise_s, dt)
        pi = np.array([fe.true_fw_peak(x) for x in xi])
        use = np.flatnonzero(pi >= fe.PEAK_MIN_M)
        if use.size < 2:
            continue
        pk = np.array([fe.true_fw_peak(xk[j]) for j in use])
        per.append({"mw": float(sc.mw), "dur": moment_duration_s(on, slip, area[units], 0.9),
                    "lr": np.log(pk / pi[use])})
    out = {}
    for name, lo, hi in BANDS:
        sel = [p for p in per if lo <= p["mw"] < hi]
        if not sel:
            continue
        out[name] = {"n_events": len(sel),
                     "median_duration_s_90pct_moment": round(float(np.median([p["dur"] for p in sel])), 1),
                     "rms_within_event_sd_ln": round(float(np.sqrt(np.mean([p["lr"].var(ddof=1) for p in sel]))), 4),
                     "median_ratio": round(float(np.exp(np.median(np.concatenate([p["lr"] for p in sel])))), 4)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", default=str(STORE))
    ap.add_argument("--gate", default=str(GATE))
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    store = greens.GreensStore(a.store, kinds=("dart",))
    basis = faults.load_basis("kuril_kamchatka")
    if store.n_src != len(basis.sources):
        raise SystemExit("needs a complete store on the kuril_kamchatka basis")
    dt = float(store.t_s[1] - store.t_s[0])
    gate_path = Path(a.gate)
    vpath = prior.params_path(VARIANT)
    res = {"status": "DRY RUN diagnosis, not a gate",
           "store": _rel(Path(a.store)), "gate": _rel(gate_path),
           "gate_sha256": hashlib.sha256(gate_path.read_bytes()).hexdigest(),
           "variant": _rel(vpath), "variant_sha256": hashlib.sha256(vpath.read_bytes()).hexdigest(),
           "metric": "v2_final_error.true_fw_peak of the dynamic DART series",
           "events": event_part(store, basis, json.loads(gate_path.read_text()), dt),
           "prior": {"seed": fe.CHECK_SEED, "n": a.n, "bands": prior_part(store, basis, a.n, dt)}}
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=False) + "\n")
    for ev, r in res["events"].items():
        print(ev, {k: r[k] for k in r if k not in ("darts", "timing")})
    print(json.dumps(res["prior"]["bands"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
