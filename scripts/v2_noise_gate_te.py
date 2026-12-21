#!/usr/bin/env python3
"""Decision 12, option C: the tide-error state likelihood (AR(p)-BIC noise plus a tide-error state after t_end) on
decision 12's windows (docs/v2/realworld.md, "Decision 12, option C", pre-registered before any fit).

  prepare [--workers 2]   every block: DART windows (training origins S - 0.5 .. S - 3.5 d, test origins = decision
                          12's) and gauge station-days (decision 12's; even pool index trains, odd tests), with the
                          in-sample AR(p)-BIC and AR(2) fits -> raw/v2/realdays_te/blocks/<block>.npz
  fit                     maximum likelihood of the five tide-error parameters per class and scaling form, on the
                          training windows only -> data/v2/realdays/noise_gate_te.json ("fit")
  test                    the gate on the test windows (used once) -> the same file ("test", "gate")

The model and the likelihood are ``realday.te_prior``, ``ar_lag_state`` and ``te_filter`` (an exact Kalman filter,
tested against dense Gaussian conditioning).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import v2_fetch_realdays as FR

from tsunamisim_core import dart as D
from tsunamisim_v2 import realday as R

RAW = ROOT / "raw" / "v2" / "realdays_te"
OUT = ROOT / "data" / "v2" / "realdays" / "noise_gate_te.json"
Z90 = 1.6448536269514722
P_PAD = R.P_MAX_BIC
TRAIN_DART_DAYS = (-0.5, -1.5, -2.5, -3.5)     # training origins, days from the block's first day S
GAUGE_TRAIN_N = 1000
GAUGE_TRAIN_SEED = 20261221
BANDS_H = ((0.0, 1.0), (1.0, 6.0), (6.0, 24.0))
PARAM_NAMES = ("sigma_l", "sqrt_q", "sigma_d", "kappa_D", "kappa_S")
START = {"absolute": (0.01, 0.001, 0.01, 0.05, 0.05), "relative": (1.0, 0.1, 1.0, 0.05, 0.05)}


def log(msg: str) -> None:
    print(f"[te-gate] {msg}", flush=True)


# ================================================================================================ prepare


def _fits(fit: np.ndarray) -> dict:
    mb = R.fit_ar_bic(fit)
    m2 = R.fit_ar(fit, 2)
    phi = np.zeros(P_PAD)
    phi[:mb["p"]] = mb["phi"]
    f = fit[np.isfinite(fit)]
    return {"p": int(mb["p"]), "phi": phi, "sigma": float(mb["sigma"]), "mean": float(mb["mean"]),
            "phi2": np.asarray(m2["phi"], float), "sigma2": float(m2["sigma"]), "mean2": float(m2["mean"]),
            "rrms": float(np.sqrt(np.mean((f - f.mean()) ** 2)))}


def dart_prep(rows: list, origin: float) -> dict | None:
    """Decision 12's DART window at ``origin`` (``v2_noise_gate_arp.dart_window``'s residual and inclusion rule)."""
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
    tide = predict(grid)
    r = hv - tide
    a_d, a_s = R.tide_band_amplitudes((grid[pre] - origin) / 3600.0, tide[pre])
    return {"r": r, "A_D": a_d, "A_S": a_s, **_fits(r[pre])}


def gauge_prep(block: dict, gid: str, origin: float) -> dict | None:
    """Decision 12's gauge station-day (``v2_noise_gate_arp.gauge_window``'s residual, fit window, four 6-h windows
    and inclusion rules): the 24 h fit plus the 24 h after the origin, and which post samples are scored."""
    rec = FR.gauge_record(block, gid, origin)
    if rec is None or float(rec["dt_s"]) != 60.0:
        return None
    g = rec["_grid"]
    raw = np.asarray(rec["raw"], float)
    tide = np.asarray(rec["tide_agent"], float)
    r = raw - tide
    fsel = (g >= origin - R.DAY_S) & (g < origin)
    psel = (g >= origin) & (g < origin + R.DAY_S)
    if fsel.sum() != 1440 or psel.sum() != 1440:
        return None
    fit = r[fsel]
    if np.isfinite(fit).mean() < FR.GATE["gauge"]["min_coverage"]:
        return None
    post = r[psel]
    gp = g[psel]
    held = np.zeros(1440, bool)
    for k in range(4):
        w = (gp >= origin + 6 * k * 3600) & (gp < origin + 6 * (k + 1) * 3600)
        if np.isfinite(post[w]).mean() >= FR.GATE["gauge"]["min_coverage"]:
            held |= w
    if not held.any():
        return None
    tf = tide[fsel]
    a_d, a_s = R.tide_band_amplitudes((g[fsel] - origin) / 3600.0, tf)
    return {"r": np.concatenate([fit, post]), "held": held, "A_D": a_d, "A_S": a_s, **_fits(fit)}


def _pack(items: list[tuple[dict, dict]]) -> dict:
    if not items:
        return {}
    keys = ("p", "sigma", "mean", "sigma2", "mean2", "rrms", "A_D", "A_S")
    out = {k: np.array([w[k] for w, _ in items]) for k in keys}
    out["r"] = np.stack([w["r"] for w, _ in items]).astype(np.float32)
    out["phi"] = np.stack([w["phi"] for w, _ in items])
    out["phi2"] = np.stack([np.pad(w["phi2"], (0, 2 - w["phi2"].size)) for w, _ in items])
    if "held" in items[0][0]:
        out["held"] = np.stack([w["held"] for w, _ in items])
    for k in ("station", "role", "origin"):
        out[k] = np.array([m[k] for _, m in items])
    return out


def prep_block(args) -> str:
    block, bi = args
    FR._install_caches()
    st = json.loads((FR.OUT / "stations.json").read_text())
    s = FR.block_start(block)
    darts = []
    for d in st["darts"]:
        rows = FR.dart_rows(d["station"], s - 7.25 * R.DAY_S, s + 6.25 * R.DAY_S)
        if not rows:
            continue
        for role, origins in (("train", [s + x * R.DAY_S for x in TRAIN_DART_DAYS]),
                              ("test", [s + k * R.DAY_S + 12 * 3600.0 for k in range(R.BLOCK_DAYS)])):
            for o in origins:
                w = dart_prep(rows, o)
                if w is not None:
                    darts.append((w, {"station": d["station"], "role": role, "origin": o}))
    gauges = []
    role = "train" if bi % 2 == 0 else "test"
    for gg in st["gauges"]:
        gid = gg["gauge_id"]
        for k in range(R.BLOCK_DAYS):
            o = s + k * R.DAY_S + 12 * 3600.0
            w = gauge_prep(block, gid, o)
            if w is not None:
                gauges.append((w, {"station": gid, "role": role, "origin": o}))
    arrs = {}
    for cls, items in (("dart", darts), ("gauge", gauges)):
        for k, v in _pack(items).items():
            arrs[f"{cls}__{k}"] = v
    (RAW / "blocks").mkdir(parents=True, exist_ok=True)
    np.savez(RAW / "blocks" / f"{block['block_id']}.npz", **arrs)
    return f"{block['block_id']}: {len(darts)} DART windows, {len(gauges)} gauge station-days"


def cmd_prepare(a) -> None:
    blocks = FR.load_pool()
    todo = [(b, i) for i, b in enumerate(blocks) if not (RAW / "blocks" / f"{b['block_id']}.npz").exists()]
    if a.first:
        todo = todo[:a.first]
    with cf.ProcessPoolExecutor(max_workers=max(1, a.workers)) as ex:
        for i, msg in enumerate(ex.map(prep_block, todo), 1):
            log(f"{msg} ({i}/{len(todo)})")


# ================================================================================================ data


def load(cls: str, role: str) -> dict:
    parts: dict[str, list] = {}
    for p in sorted((RAW / "blocks").glob("*.npz")):
        z = np.load(p)
        if f"{cls}__role" not in z.files:
            continue
        sel = z[f"{cls}__role"] == role
        if not sel.any():
            continue
        for k in z.files:
            if k.startswith(cls + "__"):
                parts.setdefault(k.split("__", 1)[1], []).append(z[k][sel])
        parts.setdefault("block", []).append(np.full(int(sel.sum()), p.stem))
    return {k: np.concatenate(v) for k, v in parts.items()}


class Windows:
    """A class's windows, grouped by AR order, with the AR lag state at t_end precomputed (it does not depend on
    the tide-error parameters)."""

    def __init__(self, d: dict, cls: str, ar2: bool = False):
        self.d = d
        self.cls = cls
        n_fit = 288 if cls == "dart" else 1440
        self.dt_h = 0.25 if cls == "dart" else 1.0 / 60.0
        r = d["r"].astype(np.float64)
        mean = d["mean2"] if ar2 else d["mean"]
        y = r - mean[:, None]
        p_all = np.full(len(r), 2) if ar2 else d["p"].astype(int)
        phi_all = d["phi2"] if ar2 else d["phi"]
        sig = d["sigma2"] if ar2 else d["sigma"]
        self.n_post = r.shape[1] - n_fit
        self.tau = self.dt_h * np.arange(self.n_post)
        self.groups = []
        for p in np.unique(p_all):
            ix = np.flatnonzero(p_all == p)
            ph = phi_all[ix, :p]
            m_ar, P_ar = R.ar_lag_state(y[ix, :n_fit], ph, sig[ix])
            self.groups.append({"ix": ix, "phi": ph, "sigma": sig[ix], "m_ar": m_ar, "P_ar": P_ar,
                                "Y": y[ix, n_fit:]})
        self.held = d["held"] if "held" in d else np.ones((len(r), self.n_post), bool)

    def run(self, params: dict | None) -> dict:
        n = len(self.d["r"])
        E = np.full((n, self.n_post), np.nan)
        V = np.full((n, self.n_post), np.nan)
        ll = np.zeros(n)
        for g in self.groups:
            ix = g["ix"]
            if params is None:
                p0, q = np.zeros((ix.size, R.TE_NX)), np.zeros(ix.size)
            else:
                p0, q = R.te_prior(params, self.d["A_D"][ix], self.d["A_S"][ix], self.d["rrms"][ix])
            o = R.te_filter(g["Y"], g["m_ar"], g["P_ar"], g["phi"], g["sigma"], self.tau, p0, q)
            E[ix], V[ix] = o["e"], o["v"]
        # the likelihood of the held-out samples (every post sample at DARTs; the qualifying 6-h windows at gauges)
        sc = np.isfinite(E) & self.held
        dens = np.where(sc, -0.5 * (np.log(2.0 * math.pi * np.where(sc, V, 1.0)) + np.where(sc, E * E / V, 0.0)), 0.0)
        ll = dens.sum(1)
        return {"e": E, "v": V, "loglik": ll}


# ================================================================================================ scores


def scores(W: Windows, out: dict) -> dict:
    from scipy.special import ndtr

    z = out["e"] / np.sqrt(out["v"])
    sc = np.isfinite(z) & W.held
    inside = (np.abs(z) <= Z90) & sc
    n_w = sc.sum(1)
    cov_w = inside.sum(1)[n_w > 0] / n_w[n_w > 0]
    pit = ndtr(z[sc])
    res = {"n_windows": int((n_w > 0).sum()), "n_samples": int(sc.sum()),
           "coverage_mean_over_windows": round(float(cov_w.mean()), 4),
           "coverage_sample_pooled": round(float(inside.sum() / sc.sum()), 4),
           "pit_below_0.05": round(float(np.mean(pit < 0.05)), 4),
           "pit_above_0.95": round(float(np.mean(pit > 0.95)), 4),
           "pit_deciles": [round(float(x), 4) for x in np.histogram(pit, bins=10, range=(0, 1))[0] / pit.size],
           "bands": {}}
    for lo, hi in BANDS_H:
        b = sc & ((W.tau >= lo) & (W.tau < hi))[None, :]
        res["bands"][f"{lo:g}-{hi:g}h"] = {"n": int(b.sum()),
                                           "coverage": round(float((inside & b).sum() / max(b.sum(), 1)), 4)}
    st = W.d["station"]
    per = {}
    keep = n_w > 0
    for s_, c in zip(st[keep], cov_w, strict=True):
        per.setdefault(str(s_), []).append(c)
    vals = {k: float(np.mean(v)) for k, v in per.items()}
    arr = np.array(list(vals.values()))
    res["per_station"] = {"n_stations": int(arr.size),
                          "q10_q50_q90": [round(float(x), 4) for x in np.quantile(arr, (0.1, 0.5, 0.9))],
                          "min": [round(float(arr.min()), 4), min(vals, key=vals.get)],
                          "max": [round(float(arr.max()), 4), max(vals, key=vals.get)],
                          "below_0.80": sorted(k for k, v in vals.items() if v < 0.80),
                          "above_0.97": sorted(k for k, v in vals.items() if v > 0.97)}
    return res


# ================================================================================================ fit


def _params(theta: np.ndarray, form: str) -> dict:
    return {"form": form, **{k: float(math.exp(t)) for k, t in zip(PARAM_NAMES, theta, strict=True)}}


def fit_class(W: Windows, form: str) -> dict:
    from scipy.optimize import minimize

    n_obs = int((np.isfinite(W.run(None)["e"]) & W.held).sum())
    x0 = np.log(np.array(START[form]))
    bounds = [(t + math.log(1e-4), t + math.log(1e2)) for t in x0]
    calls = [0]
    t0 = time.time()

    def f(theta):
        calls[0] += 1
        return -float(W.run(_params(theta, form))["loglik"].sum()) / n_obs

    res = minimize(f, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 200, "eps": 1e-4})
    par = _params(res.x, form)
    at_bound = [k for k, t, (lo, hi) in zip(PARAM_NAMES, res.x, bounds, strict=True)
                if t - lo < 1e-3 or hi - t < 1e-3]
    ll = -res.fun * n_obs
    log(f"{W.cls} {form}: loglik {ll:.1f} ({calls[0]} calls, {time.time() - t0:.0f} s) {par}")
    return {"params": par, "loglik": round(ll, 3), "n_obs": n_obs, "converged": bool(res.success),
            "message": str(res.message), "calls": calls[0], "at_bound": at_bound}


def cmd_fit(a) -> None:
    for cls in a.classes:
        d = load(cls, "train")
        if cls == "gauge" and len(d["r"]) > GAUGE_TRAIN_N:
            rng = np.random.Generator(np.random.PCG64(GAUGE_TRAIN_SEED))
            ix = np.sort(rng.choice(len(d["r"]), GAUGE_TRAIN_N, replace=False))
            d = {k: v[ix] for k, v in d.items()}
        W = Windows(d, cls)
        log(f"{cls}: {len(d['r'])} training windows, {len(W.groups)} AR orders")
        forms = {f: fit_class(W, f) for f in ("absolute", "relative")}
        best = max(forms, key=lambda f: forms[f]["loglik"])
        tr = scores(W, W.run(forms[best]["params"]))
        plain = scores(W, W.run(None))
        fit = {"n_windows": len(d["r"]), "n_blocks": len(set(d["block"].tolist())), "forms": forms,
               "chosen": best, "params": forms[best]["params"], "training_scores": tr,
               "training_scores_without_te": plain}
        (RAW / f"fit_{cls}.json").write_text(json.dumps(fit, indent=1, sort_keys=True) + "\n")
        log(f"{cls}: chose {best}; training coverage {tr['coverage_mean_over_windows']} (bands "
            f"{[v['coverage'] for v in tr['bands'].values()]}), without TE {plain['coverage_mean_over_windows']}")


# ================================================================================================ test


def cmd_test(_a) -> None:
    fit = {cls: json.loads((RAW / f"fit_{cls}.json").read_text()) for cls in ("dart", "gauge")
           if (RAW / f"fit_{cls}.json").exists()}
    if (RAW / "test_done").exists():
        raise SystemExit("the test windows have been used once already (raw/v2/realdays_te/test_done)")
    (RAW / "test_done").write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")
    doc = {"definition": "docs/v2/realworld.md, 'Decision 12, option C' (pre-registered 2026-12-20, commit 5159dd4)",
           "train": {"dart_origins_days_from_block_start": list(TRAIN_DART_DAYS),
                     "gauge_blocks": "even pool index", "gauge_subsample": [GAUGE_TRAIN_N, GAUGE_TRAIN_SEED]},
           "fit": fit}
    test = {}
    d = load("dart", "test")
    W = Windows(d, "dart")
    test["dart"] = {"te": scores(W, W.run(fit["dart"]["params"])), "arp": scores(W, W.run(None))}
    W2 = Windows(d, "dart", ar2=True)
    test["dart"]["ar2"] = scores(W2, W2.run(None))
    log(f"dart: {json.dumps({k: (v['coverage_mean_over_windows'], v['bands']) for k, v in test['dart'].items()})}")
    if "gauge" in fit:
        g = load("gauge", "test")
        Wg = Windows(g, "gauge")
        Wg2 = Windows(g, "gauge", ar2=True)
        test["gauge"] = {"te": scores(Wg, Wg.run(fit["gauge"]["params"])), "arp": scores(Wg, Wg.run(None)),
                         "ar2": scores(Wg2, Wg2.run(None))}
        log(f"gauge: {json.dumps({k: (v['coverage_mean_over_windows'], v['bands']) for k, v in test['gauge'].items()})}")
    te = test["dart"]["te"]
    gate = {"dart_coverage_in_0.85_0.95": bool(0.85 <= te["coverage_mean_over_windows"] <= 0.95),
            "dart_pit_tails_in_0.025_0.075": bool(0.025 <= te["pit_below_0.05"] <= 0.075
                                                  and 0.025 <= te["pit_above_0.95"] <= 0.075),
            "dart_bands_in_0.80_0.97": bool(all(0.80 <= b["coverage"] <= 0.97 for b in te["bands"].values()))}
    gate["dart_pass"] = all(gate.values())
    if "gauge" in test:
        gt, g2 = test["gauge"]["te"], test["gauge"]["ar2"]
        ok = abs(gt["coverage_mean_over_windows"] - 0.9) <= abs(g2["coverage_mean_over_windows"] - 0.9)
        for k in gt["bands"]:
            ok = ok and abs(gt["bands"][k]["coverage"] - 0.9) <= abs(g2["bands"][k]["coverage"] - 0.9)
        gate["gauges_no_worse_than_ar2"] = bool(ok)
        gate["gauges_switch"] = bool(ok and gate["dart_pass"])
    doc["test"] = test
    doc["gate"] = gate
    OUT.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    log(f"gate: {gate}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--first", type=int, default=0)
    f = sub.add_parser("fit")
    f.add_argument("--classes", nargs="+", default=["dart", "gauge"])
    sub.add_parser("test")
    a = ap.parse_args()
    {"prepare": cmd_prepare, "fit": cmd_fit, "test": cmd_test}[a.cmd](a)


if __name__ == "__main__":
    main()
