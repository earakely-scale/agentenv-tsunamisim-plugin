#!/usr/bin/env python3
"""Decision 12, follow-up: the AR(p)-BIC noise likelihood on decision 12's held-out windows (docs/v2/realworld.md,
"Decision 12, follow-up", pre-registered before any fit).

For every window of decision 12's noise gate (``v2_fetch_realdays._gate_dart`` / ``_gate_gauge``: the same
residuals, fit windows, held-out windows and inclusion rules):

- "ar2_d12": decision 12's own AR(2) evaluation (held-out innovations where the 2 previous samples are finite);
- "ar2": AR(2) (decision 12's fit) with the exact one-step predictive (``realday.ar_predict``);
- "arp": AR(p), p = 1..16 by BIC on the exact likelihood (``realday.fit_ar_bic``), exact predictive;
- "arp_floor" / "ar2_floor": the same with the oracle's innovation sd floor (1 mm).

Per window: the share of held-out samples inside the central 90% interval, the PIT histogram (20 bins), the order
chosen, and the approximate-predictive count. Output: data/v2/realdays/noise_gate_arp.json (summary) and
raw/v2/realdays_arp/blocks/*.json (every window).

  .venv/bin/python -I scripts/v2_noise_gate_arp.py run [--workers 2] [--first N]
  .venv/bin/python -I scripts/v2_noise_gate_arp.py summary
  .venv/bin/python -I scripts/v2_noise_gate_arp.py leadtime   (DART diagnostic, after run)
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import v2_fetch_realdays as FR

from tsunamisim_core import dart as D
from tsunamisim_v2 import realday as R

RAW = ROOT / "raw" / "v2" / "realdays_arp"
OUT = ROOT / "data" / "v2" / "realdays" / "noise_gate_arp.json"
Z90 = 1.6448536269514722
FLOOR_M = 1e-3
NBIN = 20
MODELS = ("ar2_d12", "ar2", "arp", "ar2_floor", "arp_floor")


def _ncdf(z: np.ndarray) -> np.ndarray:
    from scipy.special import ndtr
    return ndtr(z)


def _score(e: np.ndarray, sd: np.ndarray) -> dict:
    z = e / sd
    pit = _ncdf(z)
    return {"n": int(z.size), "inside": int(np.sum(np.abs(z) <= Z90)),
            "pit_hist": np.histogram(pit, bins=NBIN, range=(0.0, 1.0))[0].tolist()}


def _floored(m: dict) -> dict:
    return dict(m, sigma=max(float(m["sigma"]), FLOOR_M))


def _eval(series: np.ndarray, held: np.ndarray, m2: dict, mb: dict) -> dict:
    """Exact predictive scores over the held-out finite samples (held: bool mask over the series)."""
    out = {}
    for key, mdl in (("ar2", m2), ("arp", mb), ("ar2_floor", _floored(m2)), ("arp_floor", _floored(mb))):
        pr = R.ar_predict(series, mdl)
        sel = held[pr["k"]]
        out[key] = _score(pr["e"][sel], pr["sd"][sel])
        out[key]["approx"] = int(pr["approx"][sel].sum())
    return out


def dart_window(rows: list, origin: float) -> dict | None:
    """Decision 12's DART window (``_gate_dart``'s residual and inclusion rule), scored by every model."""
    std = [(t, h) for t, tt, h in rows if tt == 1 and origin - 3 * R.DAY_S <= t < origin + R.DAY_S]
    if not std:
        return None
    t = np.array([x[0] for x in std])
    h = np.array([x[1] for x in std])
    grid = origin - 3 * R.DAY_S + 900.0 * np.arange(4 * 96)
    hv = np.full(grid.size, np.nan)
    idx = np.round((t - grid[0]) / 900.0).astype(int)
    ok = (idx >= 0) & (idx < grid.size) & (np.abs(t - (grid[0] + 900.0 * idx)) < 1.0)
    hv[idx[ok]] = h[ok]
    pre = grid < origin
    if np.isfinite(hv[pre]).mean() < FR.GATE["dart15"]["min_coverage"] or \
            np.isfinite(hv[~pre]).mean() < FR.GATE["dart15"]["min_coverage"]:
        return {"skip": "coverage"}
    spk = D.spike_mask(np.where(np.isfinite(hv), hv, np.nanmedian(hv)))
    hv[spk] = np.nan
    fin = np.isfinite(hv) & pre
    predict, _method = D.tide_fit(grid[fin], hv[fin], np.full(fin.sum(), 15.0))
    r = hv - predict(grid)
    m2 = R.fit_ar(r[pre], 2)
    e = R.innovations(r, m2)[pre.sum():]
    f = e[np.isfinite(e)]
    res = {"ar2_d12": {"n": int(f.size), "inside": int(np.sum(np.abs(f) <= Z90 * m2["sigma"]))}}
    mb = R.fit_ar_bic(r[pre])
    res.update(_eval(r, ~pre, m2, mb))
    res["p"] = int(mb["p"])
    res["sigma_ar2"], res["sigma_arp"] = float(m2["sigma"]), float(mb["sigma"])
    return res


LEAD_BINS_H = (0.0, 1.0, 3.0, 6.0, 12.0, 24.0)


def dart_leadtime(rows: list, origin: float) -> dict | None:
    """Diagnostic (not gated): a DART window's coverage by hours after the origin, AR(2) and AR(p)-BIC (exact
    predictive), and the in-sample coverage on the fit window's last day. Same residual as ``dart_window``."""
    std = [(t, h) for t, tt, h in rows if tt == 1 and origin - 3 * R.DAY_S <= t < origin + R.DAY_S]
    if not std:
        return None
    t = np.array([x[0] for x in std])
    h = np.array([x[1] for x in std])
    grid = origin - 3 * R.DAY_S + 900.0 * np.arange(4 * 96)
    hv = np.full(grid.size, np.nan)
    idx = np.round((t - grid[0]) / 900.0).astype(int)
    ok = (idx >= 0) & (idx < grid.size) & (np.abs(t - (grid[0] + 900.0 * idx)) < 1.0)
    hv[idx[ok]] = h[ok]
    pre = grid < origin
    if np.isfinite(hv[pre]).mean() < FR.GATE["dart15"]["min_coverage"] or \
            np.isfinite(hv[~pre]).mean() < FR.GATE["dart15"]["min_coverage"]:
        return None
    spk = D.spike_mask(np.where(np.isfinite(hv), hv, np.nanmedian(hv)))
    hv[spk] = np.nan
    fin = np.isfinite(hv) & pre
    predict, _method = D.tide_fit(grid[fin], hv[fin], np.full(fin.sum(), 15.0))
    r = hv - predict(grid)
    out = {}
    for key, mdl in (("ar2", R.fit_ar(r[pre], 2)), ("arp", R.fit_ar_bic(r[pre]))):
        pr = R.ar_predict(r, mdl)
        lead = (grid[pr["k"]] - origin) / 3600.0
        inside = np.abs(pr["e"]) <= Z90 * pr["sd"]
        b = np.digitize(lead, LEAD_BINS_H) - 1
        out[key] = {"n": [int(np.sum(b == i)) for i in range(len(LEAD_BINS_H) - 1)],
                    "inside": [int(np.sum(inside & (b == i))) for i in range(len(LEAD_BINS_H) - 1)],
                    "insample_n": int(np.sum((lead >= -24.0) & (lead < 0.0))),
                    "insample_inside": int(np.sum(inside & (lead >= -24.0) & (lead < 0.0)))}
    return out


def leadtime_block(block: dict) -> dict:
    st = json.loads((FR.OUT / "stations.json").read_text())
    s = FR.block_start(block)
    t0, t1 = s + R.SPAN_DART[0] * R.DAY_S, s + R.SPAN_DART[1] * R.DAY_S
    out = []
    for d in st["darts"]:
        rows = FR.dart_rows(d["station"], t0 - 6 * 3600, t1 + 6 * 3600)
        span = [q for q in rows if t0 <= q[0] <= t1]
        for k in range(R.BLOCK_DAYS):
            w = dart_leadtime(span, s + k * R.DAY_S + 12 * 3600.0) if span else None
            if w is not None:
                out.append(w)
    return {"block_id": block["block_id"], "windows": out}


def cmd_leadtime(a) -> None:
    blocks = FR.load_pool()
    with cf.ProcessPoolExecutor(max_workers=max(1, a.workers)) as ex:
        res = list(ex.map(leadtime_block, blocks))
    wins = [w for r in res for w in r["windows"]]
    diag = {"lead_bins_h": list(LEAD_BINS_H), "n_windows": len(wins)}
    for key in ("ar2", "arp"):
        n = np.sum([w[key]["n"] for w in wins], axis=0)
        ins = np.sum([w[key]["inside"] for w in wins], axis=0)
        n0 = sum(w[key]["insample_n"] for w in wins)
        i0 = sum(w[key]["insample_inside"] for w in wins)
        diag[key] = {"coverage_by_lead": [round(float(x), 4) for x in ins / np.maximum(n, 1)],
                     "n_by_lead": n.tolist(), "insample_last_day_coverage": round(i0 / max(n0, 1), 4)}
    doc = json.loads(OUT.read_text()) if OUT.exists() else {}
    doc["diagnostic_dart_lead_time"] = diag
    OUT.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    print(json.dumps(diag, indent=1))


def gauge_window(block: dict, gid: str, origin: float) -> dict | None:
    """Decision 12's gauge station-day (``_gate_gauge``'s residual, fit window, four 6-h windows and inclusion
    rules), scored by every model over the windows that qualify."""
    rec = FR.gauge_record(block, gid, origin)
    if rec is None:
        return None
    g = rec["_grid"]
    r = np.asarray(rec["raw"], float) - np.asarray(rec["tide_agent"], float)
    if float(rec["dt_s"]) != 60.0:
        return {"skip": "dt"}
    fsel = (g >= origin - R.DAY_S) & (g < origin)
    fit = r[fsel]
    if np.isfinite(fit).mean() < FR.GATE["gauge"]["min_coverage"]:
        return {"skip": "fit window coverage"}
    m2 = R.fit_ar(fit, 2)
    sel_all = fsel | ((g >= origin) & (g < origin + R.DAY_S))
    series = r[sel_all]
    gs = g[sel_all]
    held = np.zeros(series.size, bool)
    d12_n = d12_in = 0
    n_win = 0
    for k in range(4):
        w = (gs >= origin + 6 * k * 3600) & (gs < origin + 6 * (k + 1) * 3600)
        x = series[w]
        if np.isfinite(x).mean() < FR.GATE["gauge"]["min_coverage"]:
            continue
        n_win += 1
        held |= w
        e = R.innovations(np.concatenate([fit[-2:], x]), m2)[2:]
        f = e[np.isfinite(e)]
        d12_n += f.size
        d12_in += int(np.sum(np.abs(f) <= Z90 * m2["sigma"]))
    if n_win == 0:
        return {"skip": "no held-out window"}
    res = {"windows": n_win, "ar2_d12": {"n": d12_n, "inside": d12_in}}
    mb = R.fit_ar_bic(fit)
    res.update(_eval(series, held, m2, mb))
    res["p"] = int(mb["p"])
    res["sigma_ar2"], res["sigma_arp"] = float(m2["sigma"]), float(mb["sigma"])
    return res


def run_block(block: dict, gauges: bool = True) -> dict:
    FR._install_caches()
    st = json.loads((FR.OUT / "stations.json").read_text())
    s = FR.block_start(block)
    out = {"block_id": block["block_id"], "gauges": {}, "darts": {}}
    t0, t1 = s + R.SPAN_DART[0] * R.DAY_S, s + R.SPAN_DART[1] * R.DAY_S
    for d in st["darts"]:
        rows = FR.dart_rows(d["station"], t0 - 6 * 3600, t1 + 6 * 3600)
        if not rows:
            continue
        span = [q for q in rows if t0 <= q[0] <= t1]
        out["darts"][d["station"]] = [dart_window(span, s + k * R.DAY_S + 12 * 3600.0) for k in range(R.BLOCK_DAYS)]
    if gauges:
        for gg in st["gauges"]:
            gid = gg["gauge_id"]
            out["gauges"][gid] = [gauge_window(block, gid, s + k * R.DAY_S + 12 * 3600.0)
                                  for k in range(R.BLOCK_DAYS)]
    return out


def cmd_run(a) -> None:
    blocks = FR.load_pool()
    if a.first:
        blocks = blocks[:a.first]
    (RAW / "blocks").mkdir(parents=True, exist_ok=True)
    todo = [b for b in blocks if not (RAW / "blocks" / f"{b['block_id']}.json").exists()]
    with cf.ProcessPoolExecutor(max_workers=max(1, a.workers)) as ex:
        for i, r in enumerate(ex.map(run_block, todo)):
            (RAW / "blocks" / f"{r['block_id']}.json").write_text(json.dumps(r) + "\n")
            print(f"[arp-gate] {r['block_id']} ({i + 1}/{len(todo)})", flush=True)
    cmd_summary(a)


def _agg(wins: list[tuple[str, dict]], key: str) -> dict:
    cov = [w[key]["inside"] / w[key]["n"] for _s, w in wins if w[key]["n"] > 0]
    n = sum(w[key]["n"] for _s, w in wins)
    inside = sum(w[key]["inside"] for _s, w in wins)
    out = {"coverage_mean_over_windows": round(float(np.mean(cov)), 4) if cov else None,
           "coverage_sample_pooled": round(inside / n, 4) if n else None, "n_windows": len(cov), "n_samples": n}
    if "pit_hist" in wins[0][1][key]:
        h = np.sum([w[key]["pit_hist"] for _s, w in wins], axis=0).astype(float)
        f = h / max(h.sum(), 1.0)
        out["pit_below_0.05"] = round(float(f[0]), 4)
        out["pit_above_0.95"] = round(float(f[-1]), 4)
        out["pit_deciles"] = [round(float(f[2 * i] + f[2 * i + 1]), 4) for i in range(10)]
        out["approx_predictives"] = int(sum(w[key].get("approx", 0) for _s, w in wins))
    by: dict[str, list[float]] = {}
    for s_, w in wins:
        if w[key]["n"]:
            by.setdefault(s_, []).append(w[key]["inside"] / w[key]["n"])
    per = {s_: float(np.mean(v)) for s_, v in by.items()}
    if per:
        vals = np.array(list(per.values()))
        out["per_station"] = {
            "n_stations": int(vals.size),
            "q10_q50_q90": [round(float(q), 4) for q in np.quantile(vals, [0.1, 0.5, 0.9])],
            "min": [round(float(vals.min()), 4), min(per, key=per.get)],
            "max": [round(float(vals.max()), 4), max(per, key=per.get)],
            "below_0.80": sorted(s_ for s_, v in per.items() if v < 0.80),
            "above_0.97": sorted(s_ for s_, v in per.items() if v > 0.97)}
    return out


def cmd_summary(_a) -> None:
    res = [json.loads(p.read_text()) for p in sorted((RAW / "blocks").glob("*.json"))]
    summ = {}
    for kind, key in (("dart15", "darts"), ("gauge", "gauges")):
        wins = [(sid, w) for r in res for sid, days in r[key].items() for w in days
                if w is not None and "skip" not in w]
        skipped = sum(1 for r in res for days in r[key].values() for w in days if w is not None and "skip" in w)
        if not wins:
            continue
        ps = np.array([w["p"] for _s, w in wins])
        u, c = np.unique(ps, return_counts=True)
        summ[kind] = {"station_days": len(wins) + skipped, "skipped": skipped, "scored": len(wins),
                      "models": {m: _agg(wins, m) for m in MODELS},
                      "orders": {"hist": {int(k): int(v) for k, v in zip(u, c, strict=True)},
                                 "at_p_max": int((ps == R.P_MAX_BIC).sum()), "median": float(np.median(ps))}}
    gate = {}
    if "dart15" in summ:
        d = summ["dart15"]["models"]["arp"]
        gate["dart_coverage_in_0.85_0.95"] = bool(0.85 <= d["coverage_mean_over_windows"] <= 0.95)
        gate["dart_pit_tails_in_0.025_0.075"] = bool(0.025 <= d["pit_below_0.05"] <= 0.075
                                                     and 0.025 <= d["pit_above_0.95"] <= 0.075)
        gate["pass"] = gate["dart_coverage_in_0.85_0.95"] and gate["dart_pit_tails_in_0.025_0.075"]
    if "gauge" in summ:
        g = summ["gauge"]["models"]
        ca, c2 = g["arp"]["coverage_mean_over_windows"], g["ar2"]["coverage_mean_over_windows"]
        gate["gauges_switch"] = bool(abs(ca - 0.90) < abs(c2 - 0.90) and 0.85 <= ca <= 0.95)
    out = {"definition": "docs/v2/realworld.md, 'Decision 12, follow-up' (pre-registered 2026-12-20, commit ed7d83b)",
           "p_max": R.P_MAX_BIC, "cond_span_max": R.COND_SPAN_MAX, "floor_m": FLOOR_M,
           "decision_12_published": {"dart15": 0.6287, "gauge": 0.8666}, "n_blocks": len(res),
           "result": summ, "gate": gate}
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    brief = {"gate": gate}
    for kind in summ:
        brief[kind] = {m: {k: v for k, v in summ[kind]["models"][m].items() if k != "per_station"} for m in MODELS}
        brief[kind]["orders"] = summ[kind]["orders"]
    print(json.dumps(brief, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--workers", type=int, default=2)
    r.add_argument("--first", type=int, default=0)
    sub.add_parser("summary")
    lt = sub.add_parser("leadtime")
    lt.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    {"run": cmd_run, "summary": cmd_summary, "leadtime": cmd_leadtime}[a.cmd](a)


if __name__ == "__main__":
    main()
