#!/usr/bin/env python3
"""The gauge noise fix (docs/v2/oracle.md, "The gauge noise fix"): the tide-error parameters of candidates (a) and (c),
and the held-out one-step log score that picks among qualifying candidates.

Windows are decision 12's gauge station-days (docs/v2/realworld.md, "Gate: noise-model whiteness"): every block of
the pool, an origin at 12:00 UTC of each anchor day, every gauge of stations.json with a 60-s record covering the
24 h before and after the origin; the 24 h fit window at least 90 % finite; the four 6-h windows after the origin
held out where each is at least 90 % finite. The records are read as the season generator reads them
(``RealDays.gauge``: V1's builder, despiked, raw and tide_agent to 1 mm), dithered as since round 2 unless
``--no-dither`` (m2r1, generated before the dither). Every model scores a window through the oracle's own path:
``oracle.gauge_stream`` (the AR fit on the fit window, the mixture's class and weights, a candidate's AR order rule
and tide error), ``oracle.disc_sequence`` (the innovations from the origin) and, with the tide error,
``discrepancy.te_reference`` with the mixture (the assumed-density step); without it, the mixture density of each
innovation.

  windows [--workers K] [--no-dither] --out DIR      -> DIR/<block index>.npz (every window of the block)
  te-fit --windows DIR --mix FILE --out FILE [--workers K]
        the five tide-error parameters (decision 12C's state and forms) by maximum likelihood under FILE's noise, on
        decision 12C's gauge training subsample (even pool blocks, GAUGE_TRAIN_N station-days, GAUGE_TRAIN_SEED):
        the sum of the held samples' one-step log densities. L-BFGS-B on the log-parameters from decision 12C's
        start, bounds 1e-4 .. 1e2 times it; the form with the higher training log-likelihood is kept. FILE plus
        "te" (and the fit's record under "te_fit") is written to --out.
  score --windows DIR --mix NAME=FILE [NAME=FILE ...] --out FILE [--workers K]
        the held-out one-step log score on decision 12's test windows (odd pool blocks): per model, the mean log
        density per sample of the held samples whose COMMON_LAGS previous samples are finite (the same samples for
        every model), with a block-cluster bootstrap se of each model's difference from the first; the primary set
        is the blocks whose index is 3 mod 4 (also held out from the mixture's fit), all odd blocks also reported.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from tsunamisim_v2 import discrepancy as Dz
from tsunamisim_v2 import oracle as O
from tsunamisim_v2 import realday as R

DAY_MIN = 1440
MIN_COVERAGE = 0.9                  # decision 12's inclusion rule (v2_fetch_realdays.GATE["gauge"])
GAUGE_TRAIN_N = 1000                # decision 12C's gauge training subsample
GAUGE_TRAIN_SEED = 20261221
PARAM_NAMES = ("sigma_l", "sqrt_q", "sigma_d", "kappa_D", "kappa_S")
START = {"absolute": (0.01, 0.001, 0.01, 0.05, 0.05), "relative": (1.0, 0.1, 1.0, 0.05, 0.05)}
COMMON_LAGS = R.P_MAX_BIC          # a scored sample's previous COMMON_LAGS samples are finite (every model scores it)
HOLD_MOD, HOLD_REM = 4, 3           # the mixture fit's held-out blocks (v2_fit_gauge_mix.py)
DITHER_TAG = "gauge-mix-2"          # (the dither's seed, as v2_fit_gauge_mix.py hashes it, with this script's tag)
LOG2PI = math.log(2.0 * math.pi)
_W: dict = {}


def log(msg: str) -> None:
    print(f"[noisefix] {msg}", flush=True)


def _r3(x):
    x = np.asarray(x, np.float64)
    return np.where(np.isfinite(x), np.round(x, 3), np.nan)


# ================================================================================================ windows


def _dither_seed(b: int, origin: float, gid: str) -> int:
    h = hashlib.sha256(f"{DITHER_TAG}|noisefix-windows|{b}|{int(origin)}|{gid}".encode()).digest()
    return int.from_bytes(h[:8], "little") >> 1


def _init_pool(stations: str, pool: str, dither: bool) -> None:
    import v2_generate_season as G

    _W.update(G=G, pool=G.RealDays(stations, pool), dither=bool(dither),
              gauges=[g["gauge_id"] for g in json.loads(Path(stations).read_text())["gauges"]])


def _block_windows(b: int) -> dict:
    G, pool = _W["G"], _W["pool"]
    block = pool.blocks[b]
    s = pool.block_start(block)
    rows = []
    for k in range(R.BLOCK_DAYS):
        origin = s + k * R.DAY_S + 12 * 3600.0
        for gid in _W["gauges"]:
            rec = pool.gauge(block, gid, origin)
            if rec is None or float(rec["dt_s"]) != 60.0:
                continue
            t = np.asarray(rec["_grid"], np.float64)
            if not G.on_lattice(t, origin):
                continue
            km = np.rint((t - origin) / 60.0).astype(np.int64)
            sel = (km >= -DAY_MIN) & (km < DAY_MIN)
            if sel.sum() != 2 * DAY_MIN:
                continue
            raw0 = np.asarray(rec["raw"], np.float64)
            if _W["dither"]:
                q = R.native_quantum(_r3(raw0[t < origin]))
                raw0 = raw0 + R.dither(q, raw0.size, _dither_seed(b, origin, gid))
            raw, tide = _r3(raw0)[sel], _r3(rec["tide_agent"])[sel]
            e = raw - tide
            if np.isfinite(e[:DAY_MIN]).mean() < MIN_COVERAGE:
                continue
            held = np.zeros(DAY_MIN, bool)
            for w in range(4):
                sl = slice(DAY_MIN + 360 * w, DAY_MIN + 360 * (w + 1))
                if np.isfinite(e[sl]).mean() >= MIN_COVERAGE:
                    held[360 * w:360 * (w + 1)] = True
            if not held.any():
                continue
            rows.append((gid, origin, raw, tide, held))
    return {"b": b, "block_id": block["block_id"], "rows": rows}


def cmd_windows(a) -> None:
    import multiprocessing as mp

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    _init_pool(a.stations, a.pool, a.dither)
    nb = len(_W["pool"].blocks)
    todo = [b for b in range(nb) if not (out / f"{b}.npz").exists()]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("fork")) as ex:
        for r in ex.map(_block_windows, todo):
            rows = r["rows"]
            np.savez_compressed(out / f"{r['b']}.npz", block_id=r["block_id"],
                                gid=np.array([x[0] for x in rows]), origin=np.array([x[1] for x in rows]),
                                raw=np.array([x[2] for x in rows]).reshape(len(rows), 2 * DAY_MIN),
                                tide=np.array([x[3] for x in rows]).reshape(len(rows), 2 * DAY_MIN),
                                held=np.array([x[4] for x in rows]).reshape(len(rows), DAY_MIN))
            log(f"block {r['b']}: {len(rows)} windows ({time.time() - t0:.0f} s)")
    (out / "meta.json").write_text(json.dumps({"dither": bool(a.dither), "blocks": nb, "min_coverage": MIN_COVERAGE,
                                               "script": "scripts/v2_noisefix_fit.py windows"}, indent=1) + "\n")


def load_windows(d: str | Path, blocks: list[int]) -> list[dict]:
    out = []
    for b in blocks:
        with np.load(Path(d) / f"{b}.npz") as z:
            gid, origin, raw, tide, held = (z[k] for k in ("gid", "origin", "raw", "tide", "held"))
        for i in range(gid.size):
            out.append({"b": b, "gid": str(gid[i]), "origin": float(origin[i]), "raw": raw[i].copy(),
                        "tide": tide[i].copy(), "held": held[i].copy()})
    return out


# ================================================================================================ the oracle's path


def window_seq(w: dict, gm: dict) -> dict | None:
    """One window through the oracle's noise path under the mixture file ``gm`` (``oracle.gauge_mix_params``):
    the innovation sequence from the origin, the minute each innovation's newest sample sits at, and the tide error's
    band amplitudes and rrms (for its prior under any parameters)."""
    origin = w["origin"]
    t = origin + 60.0 * np.arange(-DAY_MIN, DAY_MIN)
    g = SimpleNamespace(t=t, raw=w["raw"], tide=w["tide"], dt=60.0, latency_s=0.0, gauge_id=w["gid"])
    mx = O.gauge_mix_of(gm, w["gid"])
    st = O.gauge_stream(g, origin, origin + 60.0 * (DAY_MIN - 1), 0, None, 1.0, mx)
    if st is None:
        return None
    seq = O.disc_sequence([st], origin)
    if seq is None:
        return None
    out = {"lags_k": seq["lags_k"], "coef": seq["coef"], "u": seq["u"], "sigma": seq["sigma"],
           "mix_lam": seq.get("mix_lam"), "mix_logw": seq.get("mix_logw"), "p": int(st.model["p"])}
    e = w["raw"] - w["tide"]
    fit = e[:DAY_MIN]
    f = fit[np.isfinite(fit)]
    out["rrms"] = float(np.sqrt(np.mean((f - f.mean()) ** 2)))
    tk = np.isfinite(w["tide"][:DAY_MIN])
    out["A_D"], out["A_S"] = R.tide_band_amplitudes((t[:DAY_MIN][tk] - origin) / 3600.0, w["tide"][:DAY_MIN][tk])
    k = out["lags_k"][:, 0]
    fin = np.isfinite(e)
    ok = np.ones(k.size, bool)
    for j in range(COMMON_LAGS + 1):                            # samples k - COMMON_LAGS .. k finite
        kk = k - j + DAY_MIN
        ok &= (kk >= 0) & fin[np.clip(kk, 0, 2 * DAY_MIN - 1)]
    out["scored"] = ok & (k >= 0) & (k < DAY_MIN) & w["held"][np.clip(k, 0, DAY_MIN - 1)]
    return out


def seq_logdens(sq: dict, te_params: dict | None) -> np.ndarray:
    """[n]: each innovation's one-step predictive log density (with the tide error: ``te_reference``'s, with the
    mixture where the sequence has one)."""
    mix = (sq["mix_lam"], sq["mix_logw"]) if sq["mix_lam"] is not None else None
    if te_params is not None:
        p0, q = R.te_prior(te_params, sq["A_D"], sq["A_S"], sq["rrms"])
        ref = Dz.te_reference(sq["lags_k"], sq["coef"], sq["u"], sq["sigma"], 0, p0[0], float(q[0]), mix=mix)
        return ref["lref0"] - 0.5 * LOG2PI
    u, s = np.asarray(sq["u"], np.float64), np.asarray(sq["sigma"], np.float64)
    if mix is None:
        return -0.5 * (LOG2PI + 2.0 * np.log(s) + (u / s) ** 2)
    lam = np.asarray(mix[0], np.float64)
    a = mix[1] - np.log(lam)[None, :] - np.log(s)[:, None] - 0.5 * (u[:, None] / (s[:, None] * lam[None, :])) ** 2
    mxa = a.max(axis=1)
    return mxa + np.log(np.exp(a - mxa[:, None]).sum(axis=1)) - 0.5 * LOG2PI


# ================================================================================================ te-fit


def _init_fit(windows: str, blocks: list[int], pick: np.ndarray | None, mix: str) -> None:
    gm = O.gauge_mix_params(mix)
    gm.pop("te", None)
    ws = load_windows(windows, blocks)
    if pick is not None:
        ws = [ws[i] for i in pick]
    _W.update(ws=ws, gm=gm)


def _prep_chunk(ix: list[int]) -> list[dict]:
    out = []
    for i in ix:
        sq = window_seq(_W["ws"][i], _W["gm"])
        if sq is not None and sq["scored"].any():
            out.append(sq)
    return out


def _eval_chunk(args) -> tuple[float, int]:
    c, theta, form = args
    par = {"form": form, **{k: float(math.exp(v)) for k, v in zip(PARAM_NAMES, theta, strict=True)}}
    tot, n = 0.0, 0
    for sq in _W["chunks"][c]:
        ld = seq_logdens(sq, par)
        tot += float(ld[sq["scored"]].sum())
        n += int(sq["scored"].sum())
    return tot, n


def _set_chunks(chunks) -> None:
    _W["chunks"] = chunks


def cmd_te_fit(a) -> None:
    import multiprocessing as mp

    from scipy.optimize import minimize

    meta = json.loads((Path(a.windows) / "meta.json").read_text())
    train = [b for b in range(meta["blocks"]) if b % 2 == 0]
    ws_all = load_windows(a.windows, train)
    rng = np.random.Generator(np.random.PCG64(GAUGE_TRAIN_SEED))
    pick = np.sort(rng.choice(len(ws_all), GAUGE_TRAIN_N, replace=False)) if len(ws_all) > GAUGE_TRAIN_N else None
    del ws_all
    _init_fit(a.windows, train, pick, a.mix)
    n_w = len(_W["ws"])
    ctx = mp.get_context("fork")
    t0 = time.time()
    with ProcessPoolExecutor(a.workers, mp_context=ctx) as ex:
        parts = list(ex.map(_prep_chunk, [list(range(i, n_w, a.workers)) for i in range(a.workers)]))
    _set_chunks(parts)
    n_obs = sum(int(sq["scored"].sum()) for c in parts for sq in c)
    n_win = sum(len(c) for c in parts)
    orders = np.bincount([sq["p"] for c in parts for sq in c]).tolist()
    log(f"te-fit: {n_win} training windows ({n_w} picked), {n_obs} held samples, AR orders {orders} "
        f"({time.time() - t0:.0f} s)")
    base_ll = 0.0
    for c in parts:
        for sq in c:
            base_ll += float(seq_logdens(sq, None)[sq["scored"]].sum())
    forms = {}
    with ProcessPoolExecutor(a.workers, mp_context=ctx) as ex:
        for form in ("absolute", "relative"):
            x0 = np.log(np.array(START[form]))
            bounds = [(t + math.log(1e-4), t + math.log(1e2)) for t in x0]
            calls = [0]
            tf = time.time()

            def f(theta, form=form, calls=calls):
                calls[0] += 1
                r = list(ex.map(_eval_chunk, [(c, theta, form) for c in range(len(parts))]))
                return -sum(x[0] for x in r) / n_obs

            res = minimize(f, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 200, "eps": 1e-4})
            par = {"form": form, **{k: float(math.exp(v)) for k, v in zip(PARAM_NAMES, res.x, strict=True)}}
            at_bound = [k for k, t, (lo, hi) in zip(PARAM_NAMES, res.x, bounds, strict=True)
                        if t - lo < 1e-3 or hi - t < 1e-3]
            forms[form] = {"params": par, "loglik": round(-res.fun * n_obs, 3), "n_obs": n_obs,
                           "converged": bool(res.success), "message": str(res.message), "calls": calls[0],
                           "at_bound": at_bound, "seconds": round(time.time() - tf, 1)}
            log(f"te-fit {form}: {forms[form]}")
    best = max(forms, key=lambda k: forms[k]["loglik"])
    doc = json.loads(Path(a.mix).read_text())
    doc["te"] = forms[best]["params"]
    doc["te_fit"] = {"forms": forms, "chosen": best, "loglik_without_te": round(base_ll, 3),
                     "n_windows": n_win, "n_obs": n_obs, "ar_orders": orders,
                     "train": f"even pool blocks, {GAUGE_TRAIN_N} station-days (seed {GAUGE_TRAIN_SEED})",
                     "windows_dither": meta["dither"], "mix_file_sha256": hashlib.sha256(Path(a.mix).read_bytes()).hexdigest(),
                     "script": "scripts/v2_noisefix_fit.py te-fit"}
    doc["version"] = f"{doc['version']}+te"
    Path(a.out).write_text(json.dumps(doc, indent=1) + "\n")
    log(f"te-fit: chose {best}; without the tide error {base_ll:.1f}; wrote {a.out}")


# ================================================================================================ score


def _score_block(args) -> dict:
    b, models = args
    ws = load_windows(_W["windows"], [b])
    out = {"b": b, "n": 0, "ll": {m: 0.0 for m in models}, "windows": 0, "skipped": 0}
    for w in ws:
        lds, sc = {}, None
        for m in models:
            gm = _W["gms"][m]
            sq = window_seq(w, gm)
            if sq is None:
                break
            lds[m] = seq_logdens(sq, gm.get("te"))
            s = np.zeros(DAY_MIN, bool)
            kk = sq["lags_k"][:, 0][sq["scored"]]
            s[kk] = True
            sc = s if sc is None else (sc & s)
            lds[m] = (kk, lds[m][sq["scored"]])
        if len(lds) != len(models) or sc is None or not sc.any():
            out["skipped"] += 1
            continue
        out["windows"] += 1
        out["n"] += int(sc.sum())
        for m in models:
            kk, v = lds[m]
            out["ll"][m] += float(v[sc[kk]].sum())
    return out


def cmd_score(a) -> None:
    import multiprocessing as mp

    meta = json.loads((Path(a.windows) / "meta.json").read_text())
    models = {}
    for s in a.mix:
        k, v = s.split("=", 1)
        models[k] = v
    names = list(models)
    _W.update(windows=a.windows, gms={k: O.gauge_mix_params(v) for k, v in models.items()})
    test = [b for b in range(meta["blocks"]) if b % 2 == 1]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("fork")) as ex:
        res = list(ex.map(_score_block, [(b, names) for b in test]))
    log(f"score: {sum(r['windows'] for r in res)} windows ({time.time() - t0:.0f} s)")
    rng = np.random.default_rng(20261225)
    doc = {"models": {k: {"file": Path(v).name, "version": _W["gms"][k]["version"],
                          "sha256": _W["gms"][k]["sha256"]} for k, v in models.items()},
           "windows_dither": meta["dither"], "common_lags": COMMON_LAGS, "sets": {}}
    for nm, sel in (("primary_blocks_3_mod_4", lambda b: b % HOLD_MOD == HOLD_REM), ("all_odd_blocks", lambda b: True)):
        rs = [r for r in res if sel(r["b"]) and r["n"] > 0]
        n = np.array([r["n"] for r in rs], float)
        L = {m: np.array([r["ll"][m] for r in rs]) for m in names}
        row = {"blocks": len(rs), "windows": int(sum(r["windows"] for r in rs)), "samples": int(n.sum()),
               "mean_logscore": {m: float(L[m].sum() / n.sum()) for m in names}, "diff_vs_first": {}}
        B = 2000
        idx = rng.integers(0, len(rs), size=(B, len(rs)))
        for m in names[1:]:
            d = L[m] - L[names[0]]
            boot = d[idx].sum(axis=1) / n[idx].sum(axis=1)
            row["diff_vs_first"][m] = {"mean": float(d.sum() / n.sum()), "se_block_bootstrap": float(boot.std())}
        doc["sets"][nm] = row
        log(f"score {nm}: {json.dumps(row)}")
    Path(a.out).write_text(json.dumps(doc, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("windows")
    w.add_argument("--out", required=True)
    w.add_argument("--workers", type=int, default=16)
    w.add_argument("--stations", default=str(ROOT / "data" / "v2" / "realdays" / "stations.json"))
    w.add_argument("--pool", default=str(ROOT / "data" / "v2" / "realdays" / "pool.json"))
    w.add_argument("--dither", action=argparse.BooleanOptionalAction, default=True)
    f = sub.add_parser("te-fit")
    f.add_argument("--windows", required=True)
    f.add_argument("--mix", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--workers", type=int, default=16)
    s = sub.add_parser("score")
    s.add_argument("--windows", required=True)
    s.add_argument("--mix", nargs="+", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    {"windows": cmd_windows, "te-fit": cmd_te_fit, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
