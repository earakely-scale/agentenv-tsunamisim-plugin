#!/usr/bin/env python3
"""The gauge noise mixture of v2-oracle-0.8 (docs/v2/oracle.md, "v2-oracle-0.8"), fitted on the real-day pool.

The pool's days have no M >= 7 earthquake in their data span (``realday.select_blocks``), so their gauge records are
noise. For (block, origin) samples drawn here (FIT_SEED, PER_BLOCK origins in each block's 5 anchor days) every gauge
of stations.json is read as the season generator reads it (``RealDays.gauge``: V1's builder and the despiker;
values to 1 mm as ``eventdir.gauge_doc`` writes them) and its residual raw - tide_agent goes through the oracle's
own noise path: the AR(2) fitted on the 24 h before the origin, its one-step innovations over the 24 h after it
(``oracle.gauge_stream``, ``oracle.innovation_terms``). Blocks whose index is 3 mod 4 are held out.

1. In-sample weights (w_pre): the innovations of the fit window under the plain least-squares AR, each record's
   scaled by its robust sd (1.4826 MAD), pooled over the fit blocks: the scale mixture's weights on the fixed scales
   LAM by EM. The oracle's AR fit uses them to keep outliers out of phi and sigma (``realday.fit_ar_mix``: sigma is
   then the core sd).
2. Post-origin weights (w_post): every record refitted with w_pre (``oracle.fit_noise`` with the mixture), its
   class from the fit window (the fraction of in-sample innovations beyond oracle.MIX_CLASS_Z core sds, binned at
   CLASSES_F5: a record with outliers before the origin has many more after it), its post-origin innovations over
   the core sd; per class and lead band (BANDS_MIN) the pooled weights by EM, and per gauge, class and band by EM
   with a Dirichlet prior of ALPHA pseudo-innovations at the pooled ones (MAP), on the fit blocks.
Each record is first de-quantised as the generator does since round 2 (gauge-mix-2, the default; option B,
``realday.native_quantum`` and ``realday.dither``: U(-q/2, q/2) over the whole record, seeded here by the fit's
block, origin and gauge), then stored to 1 mm; ``--no-dither`` reads the records as they are (gauge-mix-1, which
v2-oracle-0.8 was first tested with on m2r1, a season generated before the dither). ``--compare`` scores the held-out records under another mixture file's
weights as well. ``--ar bic`` (the noise-fix candidates b and c, docs/v2/oracle.md, "The gauge noise fix"): every
record's AR order by BIC (``oracle.gauge_ar_order``) instead of 2, in both steps; the file then carries the rule
(``"ar"``), which the oracle reads.

3. Checks on the held-out blocks: the log score per innovation (mixture against N(0, 1)); tail fractions observed
   against the mixture's; the PIT deciles; each record's largest |z| against its distribution under the mixture
   (P(max |z| <= m) = prod_i F_i(m)), whose deciles should be flat; the lag-1..5 autocorrelation of the normal
   scores (the AR's whiteness, which the mixture does not change).

usage: .venv/bin/python -I scripts/v2_fit_gauge_mix.py [--per-block 8] [--workers 16] [--out PATH]
       [--stations data/v2/realdays/stations.json] [--pool data/v2/realdays/pool.json] [--no-dither] [--compare PATH]
       [--ar bic]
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

from tsunamisim_v2 import oracle as O
from tsunamisim_v2 import realday as R

VERSION = "gauge-mix-1"
VERSION_DITHER = "gauge-mix-2"                 # the records de-quantised as the generator does since round 2
FIT_SEED = 8808
PER_BLOCK = 8
HOLD_MOD, HOLD_REM = 4, 3
LAM = [1.0, 1.5, 2.25, 3.4, 5.0, 7.5, 11.0, 17.0, 25.0, 40.0, 60.0, 100.0, 200.0, 500.0, 2000.0]
BANDS_MIN = [0, 360, 720, 1080]
CLASSES_F5 = [0.0, 1e-9, 0.002, 0.01]          # lower edges of the record classes (in-sample fraction beyond 5 sd)
ALPHA = 20000.0
PRE_SAMPLE = 4_000_000
TAILS = (3, 5, 10, 30, 100, 1000)
_W: dict = {}


AR_BIC = {"order": "bic", "p_max": R.P_MAX_BIC}


def _init(stations: str, pool: str, dither: bool = False, ar: dict | None = None) -> None:
    import v2_generate_season as G

    _W.update(G=G, pool=G.RealDays(stations, pool), dither=bool(dither), ar=ar,
              gauges=[g["gauge_id"] for g in json.loads(Path(stations).read_text())["gauges"]])


def _dither_seed(b: int, minute: int, gid: str) -> int:
    h = hashlib.sha256(f"{VERSION_DITHER}|dither|{FIT_SEED}|{b}|{minute}|{gid}".encode()).digest()
    return int.from_bytes(h[:8], "little") >> 1


def _r3(x):
    x = np.asarray(x, np.float64)
    return np.where(np.isfinite(x), np.round(x, 3), np.nan)


def _records(b: int, minutes: list[int]):
    """(gauge, origin, t, e, dt, q) of every usable gauge record of block b at the origins ``minutes``: q the record's
    native quantum before the origin (``realday.native_quantum``); with dither the record de-quantised by it."""
    G, pool = _W["G"], _W["pool"]
    block = pool.blocks[b]
    for mi in minutes:
        origin = pool.block_start(block) + 60.0 * mi
        for gid in _W["gauges"]:
            rec = pool.gauge(block, gid, origin)
            if rec is None:
                continue
            t = np.asarray(rec["_grid"], np.float64)
            if not G.on_lattice(t, origin):
                continue
            raw0 = np.asarray(rec["raw"], np.float64)
            q = R.native_quantum(_r3(raw0[t < origin]))
            raw = _r3(raw0 + R.dither(q, raw0.size, _dither_seed(b, mi, gid))) if _W.get("dither") else _r3(raw0)
            yield gid, origin, t, raw - _r3(rec["tide_agent"]), float(rec["dt_s"]), q


def _stream(gid, origin, t, e, dt, mix):
    g = SimpleNamespace(t=t, raw=e, tide=np.zeros_like(e), dt=dt, latency_s=0.0, gauge_id=gid)
    return O.gauge_stream(g, origin, origin + 1440 * 60.0, 0, None, 1.0, mix)


def _job_pre(b: int, minutes: list[int]) -> np.ndarray:
    out = []
    for gid, origin, t, e, dt, _q in _records(b, minutes):
        fit = (t >= origin - O.GAUGE_FIT_S) & (t < origin)
        if np.isfinite(e[fit]).sum() < 5 * O.AR_ORDER + 5:
            continue
        m = O.fit_noise(e[fit], "gauge") if not _W.get("ar") else \
            R.fit_ar(e[fit], O.gauge_ar_order(e[fit], _W["ar"]))
        r = R.innovations(e[fit], m)
        r = r[np.isfinite(r)]
        if r.size < 50:
            continue
        s = 1.4826 * float(np.median(np.abs(r - np.median(r))))
        if s > 0.0:
            out.append((r / s).astype(np.float32))
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def _job_post(b: int, minutes: list[int], w_pre: list[float]) -> dict:
    mix = {"lam": LAM, "w_pre": w_pre, "bands_min": BANDS_MIN, "classes_f5": CLASSES_F5,
           "w_post": [[w_pre] * len(BANDS_MIN)] * len(CLASSES_F5)}
    if _W.get("ar"):
        mix["ar"] = _W["ar"]
    zs, leads, gi, rid, cl, qc = [], [], [], [], [], []
    n = 0
    for gid, origin, t, e, dt, q in _records(b, minutes):
        st = _stream(gid, origin, t, e, dt, mix)
        if st is None:
            continue
        it = O.innovation_terms(st, origin)
        if it["k"].size == 0:
            continue
        zs.append((it["u"] / float(st.model["sigma"])).astype(np.float32))
        leads.append(np.rint((st.t[it["k"]] - origin) / 60.0).astype(np.int16))
        gi.append(np.full(it["k"].size, _W["gauges"].index(gid), np.int16))
        rid.append(np.full(it["k"].size, n, np.int32))
        cl.append(np.full(it["k"].size, st.model["mix"]["class"], np.int8))
        qc.append(np.full(it["k"].size, 1 if q is not None and q >= 0.01 - 1e-12 else 0, np.int8))
        n += 1
    cat = (lambda xs, dt_: np.concatenate(xs) if xs else np.zeros(0, dt_))
    return {"b": b, "z": cat(zs, np.float32), "lead": cat(leads, np.int16), "g": cat(gi, np.int16),
            "rid": cat(rid, np.int32), "cls": cat(cl, np.int8), "qcm": cat(qc, np.int8), "n_rec": n}


def _comp_ll(z: np.ndarray) -> np.ndarray:
    lam = np.asarray(LAM)
    return -0.5 * (z[:, None] / lam[None, :]) ** 2 - np.log(lam)[None, :] - 0.5 * math.log(2.0 * math.pi)


# |z| binned for the EM (the mixture's likelihood depends on |z| only): 0, then log-spaced edges 1e-4 .. 1e7 (bin
# width ratio 1.013; the bin's value is its geometric centre)
EDGES = np.concatenate([[0.0], np.logspace(-4, 7, 2001)])
CENTRES = np.concatenate([[0.0], np.sqrt(EDGES[1:-1] * EDGES[2:])])


def em_weights(z: np.ndarray, prior: np.ndarray | None = None, alpha: float = 0.0, iters: int = 2000,
               w0: np.ndarray | None = None) -> np.ndarray:
    """MAP weights of the scale mixture on LAM for the values z (a Dirichlet prior of ``alpha`` pseudo-values at
    ``prior``), by EM on |z| binned (EDGES)."""
    K = len(LAM)
    w = np.full(K, 1.0 / K) if w0 is None else np.asarray(w0, np.float64).copy()
    if z.size == 0:
        return np.asarray(prior if prior is not None else w)
    h = np.histogram(np.minimum(np.abs(np.asarray(z, np.float64)), EDGES[-1] * 0.999), bins=EDGES)[0].astype(float)
    on = h > 0
    ll, h = _comp_ll(CENTRES[on]), h[on]
    for _ in range(iters):
        a = ll + np.log(np.maximum(w, 1e-300))[None, :]
        a -= a.max(axis=1, keepdims=True)
        p = np.exp(a)
        p /= p.sum(axis=1, keepdims=True)
        cnt = (h[:, None] * p).sum(axis=0)
        if prior is not None and alpha > 0.0:
            cnt = cnt + alpha * np.asarray(prior)
        w_new = cnt / cnt.sum()
        if np.max(np.abs(w_new - w)) < 1e-10:
            w = w_new
            break
        w = w_new
    return w


def mix_logpdf(z: np.ndarray, W: np.ndarray) -> np.ndarray:
    """log density of z [n] under per-value weights W [n, K]."""
    a = _comp_ll(z) + np.log(np.maximum(W, 1e-300))
    mx = a.max(axis=1)
    return mx + np.log(np.exp(a - mx[:, None]).sum(axis=1))


def mix_cdf(z: np.ndarray, W: np.ndarray) -> np.ndarray:
    from scipy.special import ndtr

    return (W * ndtr(z[:, None] / np.asarray(LAM)[None, :])).sum(axis=1)


def mix_abs_cdf(m: np.ndarray, W: np.ndarray) -> np.ndarray:
    """P(|z| <= m) under per-value weights W [n, K]."""
    from scipy.special import erf

    return (W * erf(m[:, None] / (np.asarray(LAM)[None, :] * math.sqrt(2.0)))).sum(axis=1)


def tail_pred(W: np.ndarray, t: float) -> float:
    from scipy.special import erfc

    return float((W * erfc(t / (np.asarray(LAM)[None, :] * math.sqrt(2.0)))).sum(axis=1).mean())


def checks(z, W, rid, lead) -> dict:
    """Held-out checks of values z under per-value weights W (see the module docstring)."""
    from scipy.special import ndtri

    a = np.abs(z)
    out = {"n": int(z.size),
           "logscore_mix": float(mix_logpdf(z, W).mean()),
           "logscore_gauss": float((-0.5 * z * z - 0.5 * math.log(2 * math.pi)).mean()),
           "tails_obs": {str(t): float(np.mean(a > t)) for t in TAILS},
           "tails_mix": {str(t): tail_pred(W, t) for t in TAILS},
           "tails_gauss": {str(t): float(math.erfc(t / math.sqrt(2.0))) for t in TAILS}}
    u = mix_cdf(z, W)
    out["pit_deciles"] = (np.histogram(u, bins=np.linspace(0, 1, 11))[0] / z.size).tolist()
    # each record's largest |z| against its distribution
    order = np.argsort(rid, kind="stable")
    ro, zo, Wo = rid[order], a[order], W[order]
    starts = np.flatnonzero(np.r_[True, ro[1:] != ro[:-1]])
    ends = np.r_[starts[1:], ro.size]
    pm = []
    for s0, s1 in zip(starts, ends, strict=True):
        mx = float(zo[s0:s1].max())
        lp = np.log(np.maximum(mix_abs_cdf(np.full(s1 - s0, mx), Wo[s0:s1]), 1e-300)).sum()
        pm.append(math.exp(lp))
    pm = np.asarray(pm)
    out["max_pit_deciles"] = (np.histogram(pm, bins=np.linspace(0, 1, 11))[0] / max(1, pm.size)).tolist()
    out["n_records"] = int(pm.size)
    ns = ndtri(np.clip(u, 1e-12, 1 - 1e-12))
    acf = []
    for k in range(1, 6):
        same = (rid[k:] == rid[:-k]) & (lead[k:] - lead[:-k] == k)
        x0, x1 = ns[k:][same], ns[:-k][same]
        acf.append(float(np.corrcoef(x0, x1)[0, 1]) if x0.size > 2 else None)
    out["acf_normal_scores"] = acf
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-block", type=int, default=PER_BLOCK)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--stations", default=str(ROOT / "data" / "v2" / "realdays" / "stations.json"))
    ap.add_argument("--pool", default=str(ROOT / "data" / "v2" / "realdays" / "pool.json"))
    ap.add_argument("--out", default=str(O.GAUGE_MIX_PATH))
    ap.add_argument("--dither", action=argparse.BooleanOptionalAction, default=True,
                    help="de-quantise each record as the generator does since round 2 (gauge-mix-2, the default); "
                         "--no-dither: the records as they are (gauge-mix-1)")
    ap.add_argument("--compare", default="", help="also score the held-out records under this mixture file's weights")
    ap.add_argument("--ar", default="2", choices=["2", "bic"],
                    help="the records' AR order: 2 (v2-oracle-0.8) or by BIC (the noise-fix candidates b and c)")
    a = ap.parse_args()
    import multiprocessing as mp

    t0 = time.time()
    _init(a.stations, a.pool, a.dither, AR_BIC if a.ar == "bic" else None)
    nb = len(_W["pool"].blocks)
    gauges = _W["gauges"]
    rng = np.random.default_rng(FIT_SEED)
    jobs = {b: sorted(int(x) for x in rng.choice(5 * 1440, size=a.per_block, replace=False)) for b in range(nb)}
    fit_blocks = [b for b in range(nb) if b % HOLD_MOD != HOLD_REM]
    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(a.workers, mp_context=ctx) as ex:
        pre = list(ex.map(_job_pre, fit_blocks, [jobs[b][:2] for b in fit_blocks]))
    zp = np.concatenate(pre).astype(np.float64)
    zp = zp[np.random.default_rng(FIT_SEED + 1).permutation(zp.size)[:PRE_SAMPLE]]
    w_pre = em_weights(zp)
    print(json.dumps({"stage": "w_pre", "n": int(zp.size), "w_pre": [round(float(x), 6) for x in w_pre]}),
          f"{time.time() - t0:.0f}s", flush=True)
    with ProcessPoolExecutor(a.workers, mp_context=ctx) as ex:
        post = list(ex.map(_job_post, range(nb), [jobs[b] for b in range(nb)], [w_pre.tolist()] * nb))
    off = 0
    Z, L, Gi, RID, B, CL, QC = [], [], [], [], [], [], []
    for r in post:
        CL.append(r["cls"].astype(np.int64))
        QC.append(r["qcm"].astype(np.int64))
        Z.append(r["z"].astype(np.float64))
        L.append(r["lead"].astype(np.int64))
        Gi.append(r["g"].astype(np.int64))
        RID.append(r["rid"].astype(np.int64) + off)
        B.append(np.full(r["z"].size, r["b"], np.int64))
        off += r["n_rec"]
    z, lead, gi, rid, blk, cls, qcm = (np.concatenate(x) for x in (Z, L, Gi, RID, B, CL, QC))
    band = np.clip(np.searchsorted(np.asarray(BANDS_MIN), lead, side="right") - 1, 0, len(BANDS_MIN) - 1)
    held = (blk % HOLD_MOD) == HOLD_REM
    n_post, n_held = int(z.size), int(held.sum())
    print(json.dumps({"stage": "post", "n": n_post, "records": off, "held": n_held}),
          f"{time.time() - t0:.0f}s", flush=True)
    nC, nB = len(CLASSES_F5), len(BANDS_MIN)
    pooled = np.array([[em_weights(z[~held & (band == bb) & (cls == c)]) for bb in range(nB)] for c in range(nC)])
    per_g = {}
    for k, gid in enumerate(gauges):
        sg = ~held & (gi == k)
        if not sg.any():
            continue
        ws = np.array([[em_weights(z[sg & (band == bb) & (cls == c)], pooled[c, bb], ALPHA, w0=pooled[c, bb])
                        for bb in range(nB)] for c in range(nC)])
        ns = [[int((sg & (band == bb) & (cls == c)).sum()) for bb in range(nB)] for c in range(nC)]
        per_g[gid] = {"w_post": ws.tolist(), "n_fit": ns}
    pooled_nocls = [em_weights(z[~held & (band == bb)]) for bb in range(nB)]      # (for comparison)
    print(json.dumps({"stage": "weights", "gauges": len(per_g),
                      "class_records": [int(np.unique(rid[~held & (cls == c)]).size) for c in range(nC)]}),
          f"{time.time() - t0:.0f}s", flush=True)
    # held-out checks: the gauge's own weights, the pooled ones, and (for comparison) the core Gaussian alone
    h = np.flatnonzero(held)
    z, lead, gi, rid, band, cls, qcm = z[h], lead[h], gi[h], rid[h], band[h], cls[h], qcm[h]
    Wg = np.zeros((z.size, len(LAM)))
    Wp = pooled[cls, band]
    for k, gid in enumerate(gauges):
        s = gi == k
        Wg[s] = np.asarray(per_g[gid]["w_post"])[cls[s], band[s]] if gid in per_g else Wp[s]
    W1 = np.asarray(pooled_nocls)[band]
    chk = {"no_class_pooled": checks(z, W1, rid, lead), "pooled_weights": checks(z, Wp, rid, lead),
           "gauge_weights": checks(z, Wg, rid, lead), "per_gauge": {}, "per_class": {}}
    for c in range(nC):
        s = np.flatnonzero(cls == c)
        if s.size:
            cc = checks(z[s], Wg[s], rid[s], lead[s])
            chk["per_class"][str(c)] = {key: cc[key] for key in ("n", "n_records", "logscore_mix", "tails_obs",
                                                                  "tails_mix", "max_pit_deciles")}
    keys = ("n", "n_records", "logscore_mix", "tails_obs", "tails_mix", "max_pit_deciles")
    chk["by_quantum"] = {}
    for nm, sel in (("1cm", qcm == 1), ("1mm_or_none", qcm == 0)):
        s = np.flatnonzero(sel)
        if s.size:
            cc = checks(z[s], Wg[s], rid[s], lead[s])
            chk["by_quantum"][nm] = {key: cc[key] for key in keys}
    if a.compare:                     # another file's weights on the same held-out innovations (classes as here)
        prev = json.loads(Path(a.compare).read_text())
        Pp = np.asarray(prev["pooled"]["w_post"])[cls, band]
        Wq = Pp.copy()
        for k, gid in enumerate(gauges):
            s = gi == k
            if gid in prev["gauges"]:
                Wq[s] = np.asarray(prev["gauges"][gid]["w_post"])[cls[s], band[s]]
        chk["compare"] = {"file": Path(a.compare).name, "version": prev.get("version"),
                          "gauge_weights": {key: v for key, v in checks(z, Wq, rid, lead).items()
                                            if key in keys + ("pit_deciles",)}, "by_quantum": {}}
        for nm, sel in (("1cm", qcm == 1), ("1mm_or_none", qcm == 0)):
            s = np.flatnonzero(sel)
            if s.size:
                cc = checks(z[s], Wq[s], rid[s], lead[s])
                chk["compare"]["by_quantum"][nm] = {key: cc[key] for key in keys}
    for k, gid in enumerate(gauges):
        s = np.flatnonzero(gi == k)
        if s.size:
            c = checks(z[s], Wg[s], rid[s], lead[s])
            chk["per_gauge"][gid] = {key: c[key] for key in ("n", "n_records", "logscore_mix", "logscore_gauss",
                                                              "tails_obs", "tails_mix", "max_pit_deciles")}
    doc = {"version": (VERSION_DITHER if a.dither else VERSION) + ("-arbic" if a.ar == "bic" else ""), "lam": LAM,
           "bands_min": BANDS_MIN, "classes_f5": CLASSES_F5,
           "class_z": O.MIX_CLASS_Z, "w_pre": [float(v) for v in w_pre],
           "pooled": {"w_post": pooled.tolist()}, "gauges": per_g,
           "fit": {"seed": FIT_SEED, "per_block": a.per_block, "blocks": nb, "held_out": f"block index % {HOLD_MOD} "
                   f"== {HOLD_REM}", "alpha": ALPHA, "n_pre": int(zp.size), "n_post": n_post, "n_held": n_held,
                   "records": off, "dither": bool(a.dither), "script": "scripts/v2_fit_gauge_mix.py"},
           "check": chk}
    if a.ar == "bic":
        doc["ar"] = AR_BIC
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({"stage": "maxpit", "no_class": chk["no_class_pooled"]["max_pit_deciles"],
                      "per_class": {c: v["max_pit_deciles"] for c, v in chk["per_class"].items()}}), flush=True)
    print(json.dumps({"stage": "done", "out": str(a.out), "pooled_check": {k: chk["gauge_weights"][k] for k in (
        "logscore_mix", "logscore_gauss", "tails_obs", "tails_mix", "pit_deciles", "max_pit_deciles",
        "acf_normal_scores")}, "by_quantum": chk["by_quantum"], "compare": chk.get("compare")}),
          f"{time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
