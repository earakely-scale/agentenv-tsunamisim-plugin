"""The false-signal test's simulated reference, drawn at the stream level from the oracle's own fitted model.

A zone gauge stream (oracle.Stream: e = raw - tide_agent on the file's grid, model = the oracle's fit on the 24 h
before the origin) gets its post-origin residual replaced by one draw of that model continued from the real state:
the AR recursion x_k = sum_j phi_j x_(k-j) + eps_k from the stream's own pre-origin samples, eps_k a draw of the
model's innovation law (the mixture's lead-band weights of the record's class, sd lam_c sigma), plus, where the model
has a tide error (st.te, candidates a and c), a draw of the tide error from its prior at t_end. The real record's gaps
are kept (NaN where the real e is NaN). No file round trip: the oracle's innovations of the drawn stream are the drawn
eps exactly (checked per stream), so the drawn records are exact draws of the null model the oracle scores.
"""
from dataclasses import replace

import numpy as np


def _te_draw(st, tau_h: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One draw of the tide error s(tau) at hours tau since t_end (0 before t_end), from st.te's prior."""
    from tsunamisim_v2 import realday as RD
    te = st.te
    p0 = np.asarray(te["p0"], np.float64)
    x0 = rng.standard_normal(p0.size) * np.sqrt(p0)
    on = tau_h >= 0.0
    s = np.zeros(tau_h.size)
    if not on.any():
        return s
    ta = tau_h[on]
    H = RD.te_basis(ta)                                   # [n, 6]
    dt = np.diff(np.r_[0.0, ta])
    lev = np.cumsum(rng.standard_normal(ta.size) * np.sqrt(float(te["q"]) * np.maximum(dt, 0.0)))
    s[on] = H @ x0 + lev
    return s


def simulate_stream(st, origin: float, rng: np.random.Generator) -> tuple[object, dict]:
    m = st.model
    phi = np.asarray(m["phi"], np.float64)
    p = phi.size
    sig = float(m["sigma"])
    mean = float(m["mean"])
    mix = m.get("mix")
    y = np.asarray(st.e, np.float64) - mean
    n = y.size
    post = st.t >= origin
    k0 = int(np.flatnonzero(post)[0]) if post.any() else n
    x = y.copy()
    # pre-origin lags: the real samples; a missing one takes the nearest finite pre-origin sample (or 0). The oracle
    # drops every innovation that reads a missing sample, so this choice never enters a scored innovation.
    pre = np.flatnonzero(~post)
    last = 0.0
    for k in pre:
        if np.isfinite(x[k]):
            last = x[k]
        else:
            x[k] = last
    npost = n - k0
    lead = (st.t[k0:] - origin) / 60.0
    if mix is not None:
        wp = np.asarray(mix["w_post"], np.float64)
        band = np.clip(np.searchsorted(np.asarray(mix["bands_min"], np.float64), lead, side="right") - 1, 0,
                       wp.shape[0] - 1)
        W = wp[band]
        cw = np.cumsum(W / W.sum(axis=1, keepdims=True), axis=1)
        c = (rng.random(npost)[:, None] > cw[:, :-1]).sum(axis=1)
        lam = np.asarray(mix["lam"], np.float64)[c]
    else:
        lam = np.ones(npost)
    eps = rng.standard_normal(npost) * sig * lam
    for j, k in enumerate(range(k0, n)):
        acc = eps[j]
        for q in range(p):
            if k - 1 - q >= 0:
                acc += phi[q] * x[k - 1 - q]
        x[k] = acc
    xs = x.copy()
    if st.te is not None:
        tau = (st.t - float(st.te["t_end"])) / 3600.0
        s = _te_draw(st, tau, rng)
        s[~post] = 0.0
        xs = xs + s
    e_new = np.asarray(st.e, np.float64).copy()
    e_new[k0:] = np.where(np.isfinite(st.e[k0:]), xs[k0:] + mean, np.nan)
    new = replace(st, e=e_new)
    info = {"n_post": int(np.isfinite(e_new[k0:]).sum()), "max_abs_x_m": float(np.max(np.abs(xs[k0:]))) if npost else 0.0}
    if st.te is None:
        from tsunamisim_v2 import oracle as O
        it = O.innovation_terms(new, origin)
        kk = it["k"]
        sel = kk >= k0
        if sel.any():
            dev = np.abs(it["u"][sel] - eps[kk[sel] - k0]) / sig
            info["max_abs_u_minus_eps_over_sigma"] = float(dev.max())
            info["n_innov_checked"] = int(sel.sum())
    return new, info


def simulate_streams(sts: list, origin: float, rng: np.random.Generator) -> tuple[list, dict]:
    out, infos = [], []
    for st in sts:
        if st.kind != "gauge":
            out.append(st)
            continue
        s2, info = simulate_stream(st, origin, rng)
        out.append(s2)
        infos.append(info)
    agg = {"streams": len(infos)}
    if infos:
        agg["max_abs_x_m"] = max(i["max_abs_x_m"] for i in infos)
        dv = [i.get("max_abs_u_minus_eps_over_sigma") for i in infos if i.get("max_abs_u_minus_eps_over_sigma") is not None]
        agg["max_abs_u_minus_eps_over_sigma"] = max(dv) if dv else None
        agg["n_post"] = sum(i["n_post"] for i in infos)
    return out, agg

