#!/usr/bin/env python3
"""DART emulator (docs/v2/realworld.md, section 2): fit the noise library and the seismic-trigger model on V1's
real DART records, then run the trigger gate on V1's real events.

  noise  AR(2) per station on V1's real 1-min data before each trigger (back-fill and retrieved blocks), each 1-h
         piece detrended by a quadratic -> data/v2/dartsim/noise_ar2.json
  fit    the seismic-trigger model on every V1 DART-event -> data/v2/dartsim/seismic.json
  gate   for each V1 DART-event, the emulated trigger (seismic model fitted leaving the event out; the TDA on the
         M1 hindcast's 1-min series where one exists) against the real one -> data/v2/dartsim/gate.json

The gate background is V1's harmonic tide fit to the 3 days of 15-min data before the origin (evaluated on the
whole window, so no seam at the origin), plus the station's AR(2) noise.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsunamisim_core import dart as D
from tsunamisim_v2 import dartsim as S
from tsunamisim_v2 import realday as R

OUT = ROOT / "data" / "v2" / "dartsim"
V1 = ROOT / "data" / "v1"
# the M1 first-slice hindcasts (V2 solver, 4-arcmin Pacific grid); runs/ is git-ignored, so the gate reads them from
# the main checkout when the worktree has none
HINDCAST_DIRS = [ROOT / "runs" / "v2" / "hindcast" / "pacific_4m_sf0.985",
                 ROOT.parents[2] / "runs" / "v2" / "hindcast" / "pacific_4m_sf0.985"]
TOL_S = 60.0
RAYLEIGH_KM_S = 3.9


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")


def v1_records() -> list[dict]:
    """Every V1 DART-event with its real trigger and the class of that trigger (seismic: before the Rayleigh
    arrival plus 5 min; tsunami: within 20 min before to 60 min after V1's modelled arrival; other)."""
    darts = json.loads((V1 / "darts.json").read_text())["events"]
    events = {e["event_id"]: e for e in json.loads((V1 / "events.json").read_text())}
    out = []
    for eid in sorted(darts):
        e = darts[eid]
        o = D.epoch(e["origin_utc"])
        tt_path = V1 / "events" / eid / "travel_times.json"
        tt = json.loads(tt_path.read_text()).get("darts", {}) if tt_path.exists() else {}
        for x in sorted(e["darts"], key=lambda d: d["station"]):
            trig = (D.epoch(x["trigger_utc"]) - o) / 60.0 if x["triggered"] and x.get("trigger_utc") else None
            eta = (D.epoch(tt[x["station"]]) - o) / 60.0 if tt.get(x["station"]) else None
            cls = None
            if trig is not None:
                if trig < x["distance_km"] / RAYLEIGH_KM_S / 60.0 + 5.0:
                    cls = "seismic"
                elif eta is not None and eta - 20.0 < trig < eta + 60.0:
                    cls = "tsunami"
                else:
                    cls = "other"
            out.append({"event_id": eid, "station": x["station"], "mw": events[eid]["mw_final"],
                        "dist_km": x["distance_km"], "origin": o, "trig_min": trig, "cls": cls, "eta_min": eta,
                        "in_mode_at_origin": bool(x["event_mode_at_origin"]), "file": x["file"]})
    return out


def _arrays(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    rec = json.loads((ROOT / path).read_text())
    t = np.array([D.epoch(s[0]) for s in rec["samples"]])
    h = np.array([np.nan if s[1] is None else s[1] for s in rec["samples"]], float)
    m = np.array([s[2] for s in rec["samples"]], float)
    return t, h, m, rec


def cmd_noise(args) -> None:
    by_station: dict[str, list[np.ndarray]] = {}
    for r in v1_records():
        t, h, m, rec = _arrays(Path(r["file"]))
        stop = D.epoch(rec["trigger_utc"]) if rec.get("trigger_utc") else r["origin"]
        sel = (m == 1.0) & (t < min(stop, r["origin"] + 86400)) & np.isfinite(h)
        if sel.sum() < 30:
            continue
        ts, hs = t[sel], h[sel]
        hs = np.where(D.spike_mask(hs), np.nan, hs)
        # 1-h pieces on the minute grid, each detrended by a quadratic; NaN between pieces
        pieces = []
        for k in np.unique(np.floor(ts / 3600.0)):
            s = np.floor(ts / 3600.0) == k
            if s.sum() < 30:
                continue
            grid = np.arange(k * 3600.0, k * 3600.0 + 3600.0, 60.0)
            y = np.full(grid.size, np.nan)
            idx = np.round((ts[s] - grid[0]) / 60.0).astype(int)
            ok = (idx >= 0) & (idx < grid.size)
            y[idx[ok]] = hs[s][ok]
            f = np.isfinite(y)
            if f.sum() < 30:
                continue
            c = np.polyfit((grid[f] - grid[0]) / 3600.0, y[f], 2)
            pieces += [y - np.polyval(c, (grid - grid[0]) / 3600.0), np.array([np.nan] * 3)]
        if pieces:
            by_station.setdefault(r["station"], []).append(np.concatenate(pieces))
    lib = {}
    for st in sorted(by_station):
        x = np.concatenate(by_station[st])
        mdl = R.fit_ar(x, 2)
        for _ in range(3):      # robust: drop samples whose innovation exceeds 6 robust sd (steps, glitches), refit
            e = R.innovations(x, mdl)
            fin = np.isfinite(e)
            if fin.sum() < 30:
                break
            rs = 1.4826 * float(np.median(np.abs(e[fin] - np.median(e[fin]))))
            bad = fin & (np.abs(e) > 6 * max(rs, 1e-4))
            if not bad.any():
                break
            x = np.where(bad, np.nan, x)
            mdl = R.fit_ar(x, 2)
        if mdl["n"] >= 60:
            lib[st] = {k: mdl[k] for k in ("p", "phi", "sigma", "n")}
    phis = np.array([v["phi"] for v in lib.values()])
    pooled = {"p": 2, "phi": [float(np.median(phis[:, 0])), float(np.median(phis[:, 1]))],
              "sigma": float(np.median([v["sigma"] for v in lib.values()])), "n": int(sum(v["n"] for v in lib.values()))}
    write_json(OUT / "noise_ar2.json", {
        "version": S.VERSION, "source": "V1 real DART 1-min data before each record's trigger (data/v1/events/*/dart)",
        "method": "1-h pieces detrended by a quadratic, spikes removed (V1 spike_mask), AR(2) by realday.fit_ar, "
                  "refit up to 3 times without samples whose innovation exceeds 6 robust sd",
        "flag": "decision-4 fallback: AR(2) noise, no real 1-min window on an anchor day",
        "stations": lib, "pooled": pooled})
    print(f"noise: {len(lib)} stations; pooled phi {pooled['phi']}, sigma {pooled['sigma'] * 1000:.2f} mm")


def _seismic_records(recs: list[dict]) -> list[dict]:
    return [{"mw": r["mw"], "dist_km": r["dist_km"], "seismic": r["cls"] == "seismic", "t_min": r["trig_min"]}
            for r in recs if not r["in_mode_at_origin"]]


def cmd_fit(args) -> None:
    params = S.fit_seismic(_seismic_records(v1_records()))
    write_json(OUT / "seismic.json", params)
    print(json.dumps(params, indent=1))


def hindcast(event_id: str) -> tuple[np.ndarray, dict[str, np.ndarray]] | None:
    for d in HINDCAST_DIRS:
        p = d / event_id / "series.npz"
        if p.exists():
            run = json.loads((d / event_id / "run.json").read_text())
            z = np.load(p, allow_pickle=False)
            o = D.epoch(run["origin_utc"])
            ids = [s["id"] for s in run["stations"]]
            eta = z["eta"]
            return o + z["t_s"], {i.split(":", 1)[1]: eta[k] for k, i in enumerate(ids) if i.startswith("dart:")}
    return None


def tda_replay(path: Path, trig: float) -> float | None:
    """Run the TDA on the station's own real record around a real trigger: 15-s samples where they exist, else the
    1-min samples (linear), else the 15-min record (cubic), on the 15-s grid from 3 h 40 min before the trigger to
    30 min after. Returns the first exceedance from 60 min before the trigger on, minus the trigger (s), or None."""
    t, h, m, _rec = _arrays(path)
    ok = np.isfinite(h)
    t, h, m = t[ok], h[ok], m[ok]
    grid = np.arange(trig - S.HISTORY_S - 1800.0, trig + 1800.0 + 1.0, S.DT15_S)
    sel15 = m == 15.0
    y = S.background_level(list(zip(t[sel15].tolist(), h[sel15].tolist(), strict=True)))(grid)
    for mode, gap in ((1.0, 90.0), (0.25, 20.0)):
        s = m == mode
        if s.sum() < 2:
            continue
        ts, hs = t[s], h[s]
        hs = np.where(D.spike_mask(hs), np.nan, hs) if hs.size >= 3 else hs
        f = np.isfinite(hs)
        ts, hs = ts[f], hs[f]
        if ts.size < 2:
            continue
        k = np.searchsorted(ts, grid)
        inside = (k > 0) & (k < ts.size)
        kk = np.clip(k, 1, ts.size - 1)
        near = inside & (ts[kk] - ts[kk - 1] <= gap)
        y = np.where(near, np.interp(grid, ts, hs), y)
    res = S.tda(y)
    hit = grid[res["exceed"] & (grid >= trig - 3600.0)]
    return float(hit[0] - trig) if hit.size else None


def cmd_gate(args) -> None:
    recs = v1_records()
    noise = json.loads((OUT / "noise_ar2.json").read_text())
    events = sorted({r["event_id"] for r in recs})
    loeo = {e: S.fit_seismic(_seismic_records([r for r in recs if r["event_id"] != e])) for e in events}
    hc = {e: hindcast(e) for e in events}
    rows = []
    pit, brier = [], []
    for r in recs:
        if r["in_mode_at_origin"]:
            continue
        p = loeo[r["event_id"]]
        o = r["origin"]
        ps = S.seismic_probability(r["mw"], r["dist_km"], p)
        brier.append((ps - (r["cls"] == "seismic")) ** 2)
        if r["cls"] == "seismic":
            pit.append(S.seismic_time_cdf(r["trig_min"], r["dist_km"], p))
        h = hc[r["event_id"]]
        out = {"event_id": r["event_id"], "station": r["station"], "mw": r["mw"], "dist_km": r["dist_km"],
               "real_min": None if r["trig_min"] is None else round(r["trig_min"], 3), "class": r["cls"],
               "p_seismic": round(ps, 4), "hindcast": bool(h and r["station"] in h[1])}
        for mode in ("mode", "draw"):
            seed = int(hashlib.sha256(f"dartsim-gate|{r['event_id']}|{r['station']}".encode()).hexdigest()[:15], 16)
            if out["hindcast"]:
                t, hh, m, _rec = _arrays(Path(r["file"]))
                pre = (t >= o - 3 * 86400) & (t < o) & (m == 15.0) & np.isfinite(hh)
                tide, _method = D.tide_fit(t[pre], hh[pre], m[pre])
                grid = np.arange(math.ceil((o - 3 * 86400) / 900.0) * 900.0, o + 30 * 3600, 900.0)
                bg = list(zip(grid.tolist(), tide(grid).tolist(), strict=True))
                nm = noise["stations"].get(r["station"], noise["pooled"])
                em = S.emulate(o, r["dist_km"], r["mw"], bg, h[0], h[1][r["station"]], nm, p, seed, seismic=mode)
                tr = (D.epoch(em["trigger_utc"]) - o) / 60.0 if em["trigger_utc"] else None
                out[f"{mode}_cause"] = em["cause"]
                out[f"{mode}_tda_min"] = None if em["tda_first_exceedance_utc"] is None else \
                    round((D.epoch(em["tda_first_exceedance_utc"]) - o) / 60.0, 3)
            else:
                rng = np.random.Generator(np.random.PCG64(seed))
                if mode == "mode":
                    tr = S.seismic_time_median(r["dist_km"], p) if ps >= 0.5 else None
                else:
                    tr = S.seismic_draw(rng, r["mw"], r["dist_km"], p)
                if tr is not None:     # V1's trigger is the first 15-s burst sample, on the 15-s grid
                    tr = (math.ceil((o + tr * 60.0) / 15.0) * 15.0 - o) / 60.0
            out[f"{mode}_min"] = None if tr is None else round(tr, 3)
            real = r["trig_min"]
            out[f"{mode}_match"] = bool((tr is None and real is None) or
                                        (tr is not None and real is not None and abs(tr - real) * 60 <= TOL_S))
        rows.append(out)

    def share(sel, key):
        s = [x[key] for x in rows if sel(x)]
        return {"n": len(s), "match": round(float(np.mean(s)), 4) if s else None}

    rep = {"version": S.VERSION, "tolerance_s": TOL_S, "n_dart_events": len(rows),
           "excluded_in_event_mode_at_origin": sum(r["in_mode_at_origin"] for r in recs),
           "classes": dict(Counter(str(x["class"]) for x in rows)), "summary": {}}
    for mode in ("mode", "draw"):
        k = f"{mode}_match"
        rep["summary"][mode] = {
            "all": share(lambda x: True, k),
            "hindcast_events_only": share(lambda x: x["hindcast"], k),
            "real_seismic": share(lambda x: x["class"] == "seismic", k),
            "real_tsunami": share(lambda x: x["class"] == "tsunami", k),
            "real_tsunami_with_hindcast": share(lambda x: x["class"] == "tsunami" and x["hindcast"], k),
            "real_other": share(lambda x: x["class"] == "other", k),
            "real_not_triggered": share(lambda x: x["class"] is None, k)}
    seis = [x for x in rows if x["class"] == "seismic"]
    err = np.array([(x["mode_min"] - x["real_min"]) * 60 for x in seis if x["mode_min"] is not None])
    d, pv = _ks(np.array(pit))
    rep["seismic_model"] = {
        "leave_one_event_out": True,
        "brier_score": round(float(np.mean(brier)), 4),
        "brier_score_base_rate": round(float(np.mean([(np.mean([x["class"] == "seismic" for x in rows])
                                                         - (x["class"] == "seismic")) ** 2 for x in rows])), 4),
        "time_pit_ks": {"n": len(pit), "D": round(d, 4), "p": round(pv, 4)},
        "real_seismic_within_tol_given_trigger_at_median_time": round(float(np.mean(np.abs(err) <= TOL_S)), 4)
        if err.size else None,
        "median_abs_time_error_s": round(float(np.median(np.abs(err))), 1) if err.size else None}
    tsu = [x for x in rows if x["hindcast"] and x["class"] == "tsunami"]
    rep["tda_on_hindcasts"] = {
        "n_real_tsunami_triggers": len(tsu),
        "tda_first_exceedance_minus_real_s": [None if x["mode_tda_min"] is None else
                                              round((x["mode_tda_min"] - x["real_min"]) * 60, 1) for x in tsu]}
    replay = {}
    for cls in ("seismic", "tsunami", "other"):
        d_s = []
        for r in recs:
            if r["cls"] == cls and not r["in_mode_at_origin"]:
                v = tda_replay(Path(r["file"]), r["origin"] + r["trig_min"] * 60.0)
                d_s.append(None if v is None else round(v, 1))
        fin = np.array([v for v in d_s if v is not None]) - S.BURST_LEAD_S
        replay[cls] = {"n": len(d_s), "detected_within_60min_before_to_30min_after": int(fin.size),
                       "within_tol_of_detected": round(float(np.mean(np.abs(fin) <= TOL_S)) if fin.size else 0.0, 4),
                       "within_tol_of_all": round(float(np.sum(np.abs(fin) <= TOL_S)) / max(1, len(d_s)), 4),
                       "within_15s_of_all": round(float(np.sum(np.abs(fin) <= 15.0)) / max(1, len(d_s)), 4),
                       "median_s_after_lead": None if not fin.size else round(float(np.median(fin)), 1),
                       "raw_offsets_s": d_s}
    n_all = sum(v["n"] for v in replay.values())
    replay["all_real_triggers"] = {
        "n": n_all, "within_tol_of_all": round(sum(v["within_tol_of_all"] * v["n"] for v in replay.values()) / n_all, 4),
        "note": "detector fidelity: the emulator's TDA fed with the station's own real record; offsets are detection "
                "minus BURST_LEAD_S minus the real first burst sample"}
    rep["tda_replay_on_real_records"] = replay
    rep["gate"] = {"criterion": "emulated trigger within 60 s of the real one (or neither triggers) for >= 90% of "
                                "DART-events", "value_mode": rep["summary"]["mode"]["all"]["match"],
                   "value_draw": rep["summary"]["draw"]["all"]["match"]}
    rep["gate"]["pass"] = bool(rep["gate"]["value_mode"] >= 0.9)
    rep["rows"] = rows
    write_json(OUT / "gate.json", rep)
    print(json.dumps({k: v for k, v in rep.items() if k != "rows"}, indent=1))


def _ks(u: np.ndarray) -> tuple[float, float]:
    from tsunamisim_v2.magstream import _ks_uniform
    return _ks_uniform(u)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["noise", "fit", "gate", "all"])
    args = ap.parse_args()
    for c in (["noise", "fit", "gate"] if args.cmd == "all" else [args.cmd]):
        {"noise": cmd_noise, "fit": cmd_fit, "gate": cmd_gate}[c](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
