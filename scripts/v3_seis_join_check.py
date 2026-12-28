#!/usr/bin/env python3
"""The joined oracle (V2's integrated oracle with the V3 seismic desk's term) against a brute force, on the first N
rows of a season's zone-int catalogue (a nested catalogue: its first N rows are a catalogue of their own), or on a
set of rows written down before the run (``--rows-file``, a JSON list of catalogue rows; N their number): every row
keeps its position in the catalogue (``integrated.run_episode``'s ``row_set``), so its terms and draws are those it
has in the whole catalogue, and the prior over the set is uniform like the catalogue's.

For one episode of a season built with the seismic desk:

  A  the joined oracle as ``label`` runs it (``v2_generate_season.oracle_int`` with ``seismic_term``: staged, rows
     pruned 50 nats below the best at each stage's end), once per ``--screen-min`` value of
     integrated.SCREEN_MIN_ROWS (the default's, then 100, so the screening of a stage's rows is exercised too);
  B  the brute force: no row ever pruned or screened, and the seismic term of all N rows at every minute of the grid
     from one unstaged call of a fresh SeismicTerm, added at every stage as a fixed matrix;
  C  (``--dense k``) the seismic term itself at full scale for k rows (the best at minute 3 under B, then rows at
     random) at a few minutes against a dense Gaussian computation independent of lik.py's innovations: the noise
     from the switch given the real record before it as one dense mean and covariance per channel (the AR continued
     across the switch, stationary after a gap), every released sample's likelihood by Cholesky factors, tau and
     the event error's grid enumerated, the amplitude integral in closed form (``ModelError.amp_integral``, which
     the unit tests check against quadrature). World 6: samples at full scale are gaps and A's integral runs over
     the interval the clips allow (``clip_bounds_dense``, its own thresholds). ``--dense-rows`` names the rows
     ("truth" for the episode's own row; with ``--skip-tables`` only these rows' term is computed). A -inf must be
     -inf on both sides; the finite values are compared (``max_abs``, and ``rel_scale``: over the largest |value|).

Prints and writes (--out) the largest differences of every table and of the per-row weights, and how spread the
posterior is (rows above 1e-6 and the ESS at the first minutes), so a check on a posterior that is one row
throughout is visible as such. It also logs the rows (``rows``): the truth's row and whether it is among the N, the
row each run holds (the largest weight) at every grid minute as runs of minutes, the rows A drops at each stage's
end, the first minute the held rows differ, and the verdict under the pass limit fixed before the reruns
(docs/v3/seismic_likelihood.md, "The brute-force rerun: the pass limit"): (1) A never drops the truth's row and
max |W_A - W_B| <= ``W_TOL`` over all rows and minutes; (2) max |p_A - p_B| <= ``P_TOL``. A check whose truth is
not among the N is reported as not a test (``rows.valid`` False).

usage: v3_seis_join_check.py --season-dir DIR --index I (--n N | --rows-file ROWS.json) [--screen-min 2000,100]
       [--dense 4] [--dense-rows truth,5] --out OUT.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy import linalg

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import v2_generate_season as G

from tsunamisim_v2 import integrated as INT
from tsunamisim_v2 import oracle as O
from tsunamisim_v3.seismic import noise as N
from tsunamisim_v3.seismic import synth as Y
from tsunamisim_v3.seismic import world as SW

W_TOL = 1e-6        # the pass limit on the per-row posterior weights, A against B (fixed before the reruns)
P_TOL = 0.01        # the pass limit on the p table, A against B (5 x V2's largest same-seed pruning difference, 0.002)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def held_runs(W: np.ndarray, minutes: np.ndarray, rset: np.ndarray) -> list[dict]:
    """The row with the largest weight at every column, as runs of columns: [{from_min, to_min, row, w_min}] (W's
    rows are the row set's, ``row`` the catalogue row)."""
    pos = W.argmax(axis=0)
    wt = W[pos, np.arange(W.shape[1])]
    top = rset[pos]
    out: list[dict] = []
    for c in range(W.shape[1]):
        if out and out[-1]["row"] == int(top[c]):
            out[-1]["to_min"] = round(float(minutes[c]), 3)
            out[-1]["w_min"] = min(out[-1]["w_min"], round(float(wt[c]), 9))
        else:
            out.append({"from_min": round(float(minutes[c]), 3), "to_min": round(float(minutes[c]), 3),
                        "row": int(top[c]), "w_min": round(float(wt[c]), 9)})
    return out


def drops(stages: list, minutes: np.ndarray, truth: int) -> list[dict]:
    """The rows A leaves at each stage's end: the stage's rows less the next stage's."""
    out = []
    for k in range(len(stages) - 1):
        U, _w, _c0, cb = stages[k]
        gone = np.setdiff1d(U, stages[k + 1][0])
        out.append({"stage_end_min": round(float(minutes[cb - 1]), 3), "rows": len(U), "dropped": int(gone.size),
                    "kept_rows": [int(r) for r in stages[k + 1][0]] if len(stages[k + 1][0]) <= 5 else None,
                    "dropped_rows": [int(r) for r in gone] if gone.size <= 10 else None,
                    "truth_dropped": bool(truth in set(gone.tolist()))})
    return out


def rows_report(WA, WB, stA, minutes, truth: int, rset: np.ndarray, p_max_abs: float) -> dict:
    valid = bool(np.isin(truth, rset))
    ha, hb = held_runs(WA, minutes, rset), held_runs(WB, minutes, rset)
    ta, tb = WA.argmax(axis=0), WB.argmax(axis=0)
    diff = np.flatnonzero(ta != tb)
    dW = np.abs(WA - WB)
    over = np.flatnonzero(dW.max(axis=0) > W_TOL)
    dr = drops(stA, minutes, truth)
    truth_dropped = any(d["truth_dropped"] for d in dr)
    rows_ok = (not truth_dropped) and float(dW.max()) <= W_TOL
    p_ok = p_max_abs <= P_TOL
    rep = {"truth_row": int(truth), "valid": bool(valid), "held_A": ha, "held_B": hb,
           "first_min_held_differ": round(float(minutes[diff[0]]), 3) if diff.size else None,
           "minutes_held_differ": int(diff.size), "weights_max_abs": float(dW.max()),
           "first_min_weights_over_tol": round(float(minutes[over[0]]), 3) if over.size else None,
           "drops_A": dr, "truth_dropped_A": bool(truth_dropped)}
    if valid:
        tp = int(np.searchsorted(rset, truth))
        rep["truth_weight_B_min"] = float(WB[tp].min())
        rep["truth_weight_A_min"] = float(WA[tp].min())
    rep["verdict"] = {"W_TOL": W_TOL, "P_TOL": P_TOL, "rows_pass": bool(rows_ok), "p_pass": bool(p_ok),
                      "pass": bool(valid and rows_ok and p_ok),
                      "note": None if valid else "the truth is not among the rows: not a test of the pruning"}
    return rep


class Fixed:
    """A seismic term that returns a precomputed matrix [the row set's rows, grid minutes] (the brute force's)."""

    def __init__(self, M: np.ndarray, like, rset: np.ndarray):
        self.M, self.version, self.channels, self.stats = M, like.version, like.channels, {}
        self.rset = rset

    def loglik(self, rows, times, c0: int = 0):
        rows = np.asarray(rows, np.int64)
        pos = np.searchsorted(self.rset, rows)
        if not np.array_equal(self.rset[np.minimum(pos, self.rset.size - 1)], rows):
            raise RuntimeError("Fixed: a row outside the row set")
        return self.M[pos, c0:len(times)].copy()


def capture(store: list):
    """Patch ZoneEngine.stage to keep every stage's rows and weights."""
    orig = INT.ZoneEngine.stage

    def stage(self, U, Ws, c0, cb, snaps, snapf):
        store.append((np.array(U), np.array(Ws[0]), int(c0), int(cb)))
        return orig(self, U, Ws, c0, cb, snaps, snapf)

    INT.ZoneEngine.stage = stage
    return orig


def weights(stages: list, rset: np.ndarray, T: int) -> np.ndarray:
    """[the row set's rows, T]: each stage's weights (its rows U are catalogue rows of the set)."""
    W = np.zeros((rset.size, T))
    for U, w, c0, cb in stages:
        W[np.searchsorted(rset, U), c0:cb] = w
    return W


def run(ph, ed, cfg, index, n, fits, seis, prune, screen_min, row_set=None):
    st: list = []
    orig = capture(st)
    old = INT.SCREEN_MIN_ROWS
    INT.SCREEN_MIN_ROWS = screen_min
    try:
        t0 = time.time()
        res = G.oracle_int(ph, ed, [n], index, cfg, prune_nats=prune, gauge_fits=fits, seis=seis,
                           row_set=row_set)[n]
        return res, st, time.time() - t0
    finally:
        INT.ZoneEngine.stage = orig
        INT.SCREEN_MIN_ROWS = old


# ------------------------------------------------------------------ C: the dense Gaussian (independent of lik.py)

def stationary_cov(phi, sigma, m):
    """The AR's stationary covariance of m consecutive samples, independent of noise.py: the companion form's
    discrete Lyapunov equation gives gamma_0..gamma_{p-1} exactly (an MA(infinity) sum truncated at any length is
    not exact for a root near the unit circle), then gamma_h = sum_l phi_l gamma_{h-l}."""
    phi = np.asarray(phi, np.float64)
    p = phi.size
    g = np.zeros(max(m, p + 1))
    if p == 0:
        g[0] = sigma ** 2
    else:
        A = np.zeros((p, p))
        A[0] = phi
        A[1:, :-1] = np.eye(p - 1)
        Q = np.zeros((p, p))
        Q[0, 0] = sigma ** 2
        P = linalg.solve_discrete_lyapunov(A, Q)
        g[:p] = P[0, :p]
        for h in range(p, g.size):
            g[h] = phi @ g[h - p:h][::-1]
    g = g[:m]
    return g[np.abs(np.arange(m)[:, None] - np.arange(m)[None, :])]


def dense_conditional(model, y_pre, present):
    phi = np.asarray(model["phi"])
    p, sig, mu = phi.size, model["sigma"], model["mean"]
    n = present.size
    mean, cov = np.full(n, np.nan), np.zeros((n, n))
    full = np.r_[np.isfinite(y_pre), present]
    k0 = y_pre.size
    for a, b, cont in N.post_runs(full, k0, p):
        A, Bk = a - k0, b - k0
        m = Bk - A
        if cont:
            M = np.eye(m)
            for lag in range(1, p + 1):
                M -= phi[lag - 1] * np.eye(m, k=-lag)
            h = np.zeros(m)
            xp = y_pre - mu
            for i in range(min(p, m)):
                h[i] = sum(phi[lag - 1] * xp[k0 + i - lag] for lag in range(i + 1, p + 1))
            Mi = linalg.solve_triangular(M, np.eye(m), lower=True)
            mean[A:Bk] = Mi @ h
            cov[A:Bk, A:Bk] = sig ** 2 * Mi @ Mi.T
        else:
            mean[A:Bk] = 0.0
            cov[A:Bk, A:Bk] = stationary_cov(phi, sig, m)
    return mean + mu, cov


def cond_start(ch, lead_s: float = 120.0) -> int:
    """Where the dense reference starts conditioning: the switch (world-3), or, after it, the latest sample at least
    ``lead_s`` before the origin inside a run that started at least p samples earlier. There the AR is Markov of
    order p (a continuing run, or a fresh run past its start-up samples), so the samples after it given everything
    before are the samples after it given the record before it, which keeps the dense matrices small when the
    switch is up to an hour before the origin (the samples in between carry no signal)."""
    kn, k0 = ch.k_noise, ch.k0
    p = len(ch.model["phi"])
    fin = np.isfinite(ch.y)
    for k in range(k0 - round(lead_s / ch.dt), kn, -1):
        if fin[k - p - 1:k + 1].all() if k - p - 1 >= kn else False:
            return k
    return kn


def clip_bounds_dense(chs, cl, un, xs, shifts, kofs):
    """World 6, independent of lik.py's tables: per shift, A's interval (lo, hi] at the event amplitude 1 from the
    rule |mu + A x_k| > L (L = fs - fs/16, mu the model's mean): lo the largest (L - mu sign x)/|x| over the
    released clipped samples, hi the smallest over the released samples on scale; bad where a clipped sample's x is
    0 or of the other sign than its published value."""
    lo = np.zeros(len(shifts))
    hi = np.full(len(shifts), np.inf)
    bad = np.zeros(len(shifts), bool)
    for ch, ci, ui, k0 in zip(chs, cl, un, kofs, strict=True):
        if ch.fs is None:
            continue
        L, mu = ch.fs - ch.fs / 16.0, float(ch.model["mean"])
        x = xs[ch.store][ch.s, ch.c]
        sgn = np.sign(ch.y[ci + k0[1]])
        for k, q in enumerate(shifts):
            for idx, clipped in ((ci, True), (ui, False)):
                if not idx.size:
                    continue
                kk = idx - k0[0] - int(q)
                v = np.zeros(idx.size)
                okk = (kk >= 0) & (kk < x.size)
                v[okk] = x[kk[okk]]
                num = np.where(v > 0, L - mu, L + mu)
                with np.errstate(divide="ignore"):
                    t = num / np.abs(v)
                if clipped:
                    bad[k] |= bool(np.any(~(v * sgn > 0)))
                    lo[k] = max(lo[k], float(np.max(np.where(v * sgn > 0, t, 0.0))))
                else:
                    hi[k] = min(hi[k], float(np.min(t)))
    return lo, hi, bad


def dense_check(term, channels, Rs, cat, timing, rows, times_s, setup):
    """[len(rows), len(times_s)] by the dense Gaussian; the event error's grid and tau enumerated. World 6: a
    channel's samples at +-full scale after the switch are clipped: gaps in the dense Gaussian (runs split there),
    and with the samples on scale they bound A (``clip_bounds_dense``), integrated over that interval."""
    ev = setup.event
    a, la, te, lte = ev.grids()
    tmax = float(max(times_s))
    fac, cix, uix = {}, {}, {}
    t0 = time.time()
    for ch in channels:
        me = setup.merr[ch.store]
        if me.shape_on:
            raise SystemExit("dense check: the shape term is not covered")
        kn = cond_start(ch)                                # at or after the switch (world-3); the origin before
        rel = ch.release[kn:]
        ok = np.flatnonzero(rel <= tmax)
        if not ok.size:
            continue
        m = int(ok.max()) + 1
        y_post = ch.y[kn:kn + m]
        clipped = np.zeros(m, bool)
        if ch.fs is not None:
            clipped = np.isfinite(y_post) & (np.abs(y_post) == ch.fs)
            if np.any(np.isfinite(ch.y[ch.k_noise:kn]) & (np.abs(ch.y[ch.k_noise:kn]) == ch.fs)):
                raise SystemExit("dense check: a clipped sample before the conditioning start")
        present = np.isfinite(y_post) & ~clipped
        mean, cov = dense_conditional(ch.model, ch.y[:kn], present)
        for j, t in enumerate(times_s):
            idx = np.flatnonzero(present & (rel[:m] <= t))
            cix[id(ch), j] = np.flatnonzero(clipped & (rel[:m] <= t))
            uix[id(ch), j] = idx
            if idx.size:
                Lc = np.linalg.cholesky(cov[np.ix_(idx, idx)])
                fac[id(ch), j] = (idx, Lc, linalg.solve_triangular(Lc, y_post[idx] - mean[idx], lower=True))
    log(f"dense: {len(fac)} channel-minute factors in {time.time() - t0:.0f} s")
    groups: dict = {}
    for ch in channels:
        groups.setdefault((ch.sid, ch.store), []).append(ch)
    out = np.zeros((len(rows), len(times_s)))
    for i, r in enumerate(rows):
        a0, b0 = int(cat.indptr[r]), int(cat.indptr[r + 1])
        units, slip = np.asarray(cat.units[a0:b0]), np.asarray(cat.slip[a0:b0])
        on, rise = SW.row_timing_of(timing, cat, int(r))
        xs = {k: Y.row_synthetic(R, units, slip, on, rise, k_range=(0, max(R.hi, SW.synth_end(R, on, rise))))
              for k, R in Rs.items()}
        tot = np.zeros((len(times_s), a.size, te.size))
        for (_sid, band), chs in groups.items():
            me = setup.merr[band]
            taus, lp = me.taus()
            dtb = chs[0].dt
            qs = np.rint((np.asarray(taus, np.float64)[:, None] + np.asarray(te, np.float64)[None, :]) / dtb)
            qs = qs.astype(np.int64)                                   # [tau, tau_e] -> shift in samples
            shifts = np.unique(qs)
            sidx = {int(q): k for k, q in enumerate(shifts)}
            for j in range(len(times_s)):
                al = np.zeros(len(shifts))
                be = np.zeros(len(shifts))
                hit = False
                for ch in chs:
                    f = fac.get((id(ch), j))
                    if f is None:
                        continue
                    hit = True
                    idx, Lc, z = f
                    x = xs[band][ch.s, ch.c]
                    S = np.zeros((idx.size, len(shifts)))
                    for k, q in enumerate(shifts):
                        kk = idx - (ch.k0 - cond_start(ch)) - int(q)         # lattice sample from the origin
                        okk = (kk >= 0) & (kk < x.size)
                        S[okk, k] = x[kk[okk]]
                    D = linalg.solve_triangular(Lc, S, lower=True)
                    al += z @ D
                    be += (D * D).sum(axis=0)
                has_fs = any(ch.fs is not None for ch in chs)
                if not hit and not has_fs:
                    continue
                if has_fs:
                    e = np.zeros(0, np.int64)
                    lo0, hi0, bad0 = clip_bounds_dense(
                        chs, [cix.get((id(ch), j), e) for ch in chs], [uix.get((id(ch), j), e) for ch in chs], xs,
                        shifts, [(ch.k0 - cond_start(ch), cond_start(ch)) for ch in chs])
                for ia, xa in enumerate(a):
                    sc = math.exp(xa)
                    for it in range(te.size):
                        q = [sidx[int(x)] for x in qs[:, it]]
                        if has_fs:
                            v = lp + me.amp_integral(sc * al[q], sc * sc * be[q], lo0[q] / sc, hi0[q] / sc)
                            v[bad0[q]] = -np.inf
                        else:
                            v = lp + me.amp_integral(sc * al[q], sc * sc * be[q])
                        tot[j, ia, it] += float(np.logaddexp.reduce(v))
        w = la[:, None] + lte[None, :]
        out[i] = [float(np.logaddexp.reduce((tot[j] + w).ravel())) for j in range(len(times_s))]
        log(f"dense: row {r} done ({time.time() - t0:.0f} s)")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--season-dir", required=True)
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--rows-file", default="", help="a JSON list of catalogue rows (in place of the first N)")
    ap.add_argument("--screen-min", default=f"{INT.SCREEN_MIN_ROWS},100")
    ap.add_argument("--dense", type=int, default=0)
    ap.add_argument("--dense-min", default="2,3,4,6")
    ap.add_argument("--dense-rows", default="", help="rows for the dense check ('truth' allowed), e.g. truth,5")
    ap.add_argument("--skip-tables", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sd = Path(a.season_dir)
    cfg = G.season_config(sd)
    if not cfg.seismic:
        raise SystemExit(f"{sd} has no seismic desk")
    ph = G.Physics(cfg)
    eid = G.episode_id(cfg.season, cfg.seed, a.index)
    row = json.loads((sd / "manifest.d" / f"{eid}.json").read_text())
    ed = G.load_event(sd / "root", row["event_row"])
    origin = float(ed.origin)
    truth = int(row["scenario"]["row"])
    fits = O.stored_gauge_fits(sd / "noise" / f"{eid}.json") if cfg.gauge_noise in G.GN.LAWS else None
    setup = G.seismic_setup(cfg, ph)
    import hub_seismic as HS

    fields = json.loads((sd / SW.FIELDS_DIR / f"{eid}.json").read_text())
    if a.rows_file:
        raw = Path(a.rows_file).read_bytes()
        rset = np.asarray(json.loads(raw), np.int64)
        if np.unique(rset).size != rset.size:
            raise SystemExit("--rows-file: repeated rows")
        rset = np.sort(rset)
        row_set = rset
    else:
        rset, row_set = np.arange(a.n), None
    n = int(rset.size)
    t_in = bool(np.isin(truth, rset))
    rep = {"episode_id": eid, "n": n, "truth_row": truth, "truth_in_rows": t_in}
    if a.rows_file:
        import hashlib
        rep["row_set"] = {"file": Path(a.rows_file).name, "sha256": hashlib.sha256(raw).hexdigest(), "n": n}
    log(f"truth row {truth}; among the {'set of' if a.rows_file else 'first'} {n} rows: {t_in}")
    grid = O.episode_grid(origin, origin + INT.SEIS_T_START_S, origin + 86400.0)
    T = grid.size

    def fresh():
        ch, Rs = SW.read_channels(Path(ed.path), origin, fields, setup, HS.read_band)
        return SW.term(setup, ph.cat, ch, Rs), ch, Rs

    tB, chB, RsB = fresh()
    t0 = time.time()
    # after the last release no sample is added, so the term is constant from that minute on: computed to it, then
    # carried (a fact of the records, checked here, not an approximation)
    last = max(float(np.max(ch.release[np.isfinite(ch.y) & np.isfinite(ch.release)])) for ch in chB)
    c_last = min(int(np.searchsorted(grid - origin, last, side="left")), T - 1)
    drows = [truth if r == "truth" else int(r) for r in a.dense_rows.split(",") if r]
    if a.dense_rows and not a.skip_tables and not np.isin(drows, rset).all():
        raise SystemExit("--dense-rows outside the rows need --skip-tables")
    rowset = np.array(drows if (a.skip_tables and drows) else rset, np.int64)
    if a.skip_tables:                                   # the dense check alone: the term at the first minutes only
        M = tB.loglik(rowset, grid[:12] - origin, 0)
    else:
        M = np.empty((n, T))
        M[:, :c_last + 1] = tB.loglik(rset, grid[:c_last + 1] - origin, 0)
        M[:, c_last + 1:] = M[:, c_last:c_last + 1]
        rep["seis_last_release_min"] = round(last / 60.0, 2)
    rep["seis_one_call_s"] = round(time.time() - t0, 1)
    log(f"seismic term of {n} rows x {M.shape[1]} minutes in one call, {rep['seis_one_call_s']} s; "
        f"{len(chB)} channels")
    if not a.skip_tables:
        resB, stB, sB = run(ph, ed, cfg, a.index, n, fits, Fixed(M, tB, rset), math.inf, 10 ** 9, row_set)
        log(f"B (brute force): {sB:.0f} s")
        WB = weights(stB, rset, T)
        rep["A"] = {}
        for smin in [int(x) for x in a.screen_min.split(",")]:
            tA, _, _ = fresh()
            resA, stA, sA = run(ph, ed, cfg, a.index, n, fits, tA, INT.PRUNE_NATS, smin, row_set)
            log(f"A (joined, pruned{', screened' if smin < n else ''}): {sA:.0f} s")
            WA = weights(stA, rset, T)
            diff = {}
            for k in resA.tables:
                x, y = np.asarray(resA.tables[k], np.float64), np.asarray(resB.tables[k], np.float64)
                fin = np.isfinite(x) & np.isfinite(y)
                diff[k] = {"max_abs": float(np.abs(x - y)[fin].max()) if fin.any() else 0.0,
                           "identical": bool(np.array_equal(resA.tables[k], resB.tables[k], equal_nan=True)),
                           "nan_mismatch": int((np.isnan(x) != np.isnan(y)).sum())}
            rep["A"][str(smin)] = {
                "screened": smin < n, "tables": diff, "weights_max_abs": float(np.abs(WA - WB).max()),
                "weights_max_abs_first10min": float(np.abs(WA[:, :9] - WB[:, :9]).max()),
                "kept": [r["kept"][str(n)] for r in resA.meta["stages"]],
                "screened_rows": [r["screened"] for r in resA.meta["stages"]],
                "stage_minutes": [r["t_end_min"] for r in resA.meta["stages"]], "time_s": round(sA, 1)}
            rep["A"][str(smin)]["rows"] = rows_report(WA, WB, stA, (grid - origin) / 60.0, truth, rset,
                                                      diff["p"]["max_abs"])
            log("A " + json.dumps({k: rep["A"][str(smin)][k] for k in ("kept", "weights_max_abs", "time_s")}))
            Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")     # kept as each A ends
        rep["time_B_s"] = round(sB, 1)
        spread = {}
        for c in range(min(T, 12)):
            w = WB[:, c]
            spread[f"{(grid[c] - origin) / 60:.0f}"] = {"rows_above_1e-6": int((w > 1e-6).sum()),
                                                       "ess": float(1.0 / (w * w).sum()), "max_w": float(w.max())}
        rep["spread_B"] = spread
        log(json.dumps(spread))
        best3 = WB[:, 1].argsort()[::-1]
    else:
        best3 = M[:, 1].argsort()[::-1]
    if a.dense:
        mins = [int(x) for x in a.dense_min.split(",")]
        cols = [int(np.searchsorted(grid - origin, 60.0 * m)) for m in mins]
        rng = np.random.default_rng(0)
        if drows:
            pick = drows
        else:
            pick = list(dict.fromkeys([int(rowset[r]) for r in best3[:max(1, a.dense // 2)]]
                                      + [int(rowset[r]) for r in rng.permutation(rowset.size)]))[:a.dense]
        Dn = dense_check(tB, chB, RsB, ph.cat, setup.timing, pick, [60.0 * m for m in mins], setup)
        pos = {int(r): j for j, r in enumerate(rowset)}
        got = M[np.ix_([pos[r] for r in pick], cols)]
        fin = np.isfinite(got) & np.isfinite(Dn)
        same_inf = bool(np.array_equal(np.isneginf(got), np.isneginf(Dn)) and np.all(np.isfinite(got) | np.isneginf(got))
                        and np.all(np.isfinite(Dn) | np.isneginf(Dn)))
        d = np.abs(got - Dn)[fin]
        scale = float(np.abs(Dn[fin]).max()) if fin.any() else 0.0
        rep["dense"] = {"rows": pick, "truth_in_rows": truth in pick, "minutes": mins,
                        "max_abs": float(d.max()) if d.size else 0.0,
                        "rel_scale": float(d.max() / scale) if d.size and scale > 0 else 0.0,
                        "neg_inf_same": same_inf, "n_finite": int(fin.sum()), "n_neg_inf": int(np.isneginf(Dn).sum()),
                        "values_term": got.round(6).tolist(), "values_dense": Dn.round(6).tolist()}
        log(f"dense: max |term - dense| {rep['dense']['max_abs']:.3g} nats over the finite values; "
            f"-inf the same: {same_inf}")
    Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
