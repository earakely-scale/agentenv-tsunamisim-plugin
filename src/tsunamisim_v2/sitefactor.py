"""Tide-gauge site factors fitted leave-one-event-out (LOEO), and Aida's K and kappa on the held-out events
(docs/v2/PLAN.md, decision 2-3c; docs/v2/hindcast.md).

At 4' a gauge is read at the nearest wet cell, kilometres off and tens to hundreds of metres deep, behind a 10 m
reflecting wall. The missing coastal amplification is a property of the site, so each gauge gets a multiplicative
factor f_g, fitted on the OTHER events only and applied to the held-out event's modelled amplitude:

    log f_g(-e) = mean over events e' != e of log(O_g,e' / M_g,e')

over the gauge's fit pairs: comparisons with status ok, observed H2 >= ``FIT_MIN_H2`` (0.3 m, the gate's own floor,
so harbour background seiches do not enter the fit) and a positive modelled H2. Fallbacks, in order, when the gauge
has no fit pair in another event:

  1. region: the mean over the fit pairs of the other events at gauges of the same region (the V1 zone's country in
     ``data/v1/zones.json``), if there are at least ``MIN_REGION_PAIRS`` (3) such pairs;
  2. global: the mean over all fit pairs of the other events.

Nothing from the held-out event enters its own factor. Aida (1978): log K = mean log(O/M), log kappa = std log(O/M)
(population form), here over the held-out gauge-events with observed H2 >= 0.3 m and M the factor-corrected model.
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

FIT_MIN_H2 = 0.3
GATE_MIN_H2 = 0.3
MIN_REGION_PAIRS = 3


def _fit_ok(p: dict) -> bool:
    return (p.get("obs") or 0.0) >= FIT_MIN_H2 and (p.get("mod") or 0.0) > 0.0


def loeo_factors(pairs: list[dict], region_of: dict[str, str]) -> list[dict]:
    """Every pair {event, gauge, obs, mod, ...} with its LOEO factor added: ``factor``, ``factor_level`` (gauge,
    region or global), ``factor_n`` (fit pairs used) and ``mod_corr`` = factor x mod. Pairs are returned in order."""
    fit = [p for p in pairs if _fit_ok(p)]
    by_gauge: dict[str, list[tuple[str, float]]] = defaultdict(list)
    by_region: dict[str, list[tuple[str, float]]] = defaultdict(list)
    allp: list[tuple[str, float]] = []
    for p in fit:
        lr = math.log(p["obs"] / p["mod"])
        by_gauge[p["gauge"]].append((p["event"], lr))
        by_region[region_of.get(p["gauge"], "?")].append((p["event"], lr))
        allp.append((p["event"], lr))
    out = []
    for p in pairs:
        e = p["event"]
        g = [lr for ev, lr in by_gauge.get(p["gauge"], []) if ev != e]
        level = "gauge"
        if not g:
            g = [lr for ev, lr in by_region.get(region_of.get(p["gauge"], "?"), []) if ev != e]
            level = "region"
            if len(g) < MIN_REGION_PAIRS:
                g = [lr for ev, lr in allp if ev != e]
                level = "global"
        f = math.exp(float(np.mean(g))) if g else 1.0
        q = dict(p)
        q.update({"factor": f, "factor_level": level if g else "none", "factor_n": len(g),
                  "mod_corr": None if p.get("mod") is None else f * p["mod"]})
        out.append(q)
    return out


def aida(obs, mod) -> dict:
    """Aida (1978) K and kappa of observed over modelled amplitudes; pairs with a non-positive value are left out
    and counted in ``n_dropped``."""
    o = np.asarray(obs, dtype=float)
    m = np.asarray(mod, dtype=float)
    ok = np.isfinite(o) & np.isfinite(m) & (o > 0) & (m > 0)
    if not ok.any():
        return {"n": 0, "K": None, "kappa": None, "n_dropped": int(o.size)}
    lr = np.log(o[ok] / m[ok])
    mu = float(lr.mean())
    sd = float(math.sqrt(max(0.0, float(np.mean(lr * lr)) - mu * mu)))
    return {"n": int(ok.sum()), "K": math.exp(mu), "kappa": math.exp(sd), "n_dropped": int((~ok).sum())}


def gate_aida(pairs_with_factors: list[dict], corrected: bool = True) -> dict:
    """Aida over the gate pairs (observed H2 >= 0.3 m), corrected (LOEO factor) or raw."""
    g = [p for p in pairs_with_factors if (p.get("obs") or 0.0) >= GATE_MIN_H2]
    key = "mod_corr" if corrected else "mod"
    return aida([p["obs"] for p in g], [p.get(key) or 0.0 for p in g])


def site_term_spread(pairs: list[dict], min_h2: float = GATE_MIN_H2) -> dict:
    """Event-to-event spread of each gauge's log(O/M): the per-event site term of the Tier-1 truth (docs/v2/PLAN.md,
    decision of 2026-12-18 on gauge scatter, option A).

    Over pairs with observed H2 >= ``min_h2`` and a positive model, at gauges with n_g >= 2 such pairs:

        sigma^2 = sum_g sum_e (x_ge - mean_g x)^2 / sum_g (n_g - 1),   x = log(O/M),

    the pooled within-gauge variance (one-way ANOVA), unbiased for a per-event term that is independent across
    events with a common variance. The LOEO residual of a pair is n_g/(n_g - 1) * (x_ge - mean_g x), so the raw
    spread of the LOEO residuals overstates sigma; ``loeo_sigma`` (their population std, the log of the LOEO kappa
    at gauge level) is returned for comparison. The fixed gauge factor (mean_g x) is not part of sigma."""
    by_g: dict[str, list[float]] = defaultdict(list)
    for p in pairs:
        if (p.get("obs") or 0) >= min_h2 and (p.get("mod") or 0) > 0:
            by_g[p["gauge"]].append(math.log(p["obs"] / p["mod"]))
    ss, dof, loeo, n_pairs = 0.0, 0, [], 0
    for xs in by_g.values():
        n = len(xs)
        if n < 2:
            continue
        mu = sum(xs) / n
        ss += sum((x - mu) ** 2 for x in xs)
        dof += n - 1
        n_pairs += n
        loeo += [n / (n - 1) * (x - mu) for x in xs]
    if dof == 0:
        return {"sigma_log": None, "kappa_equiv": None, "loeo_sigma": None, "n_gauges": 0, "n_pairs": 0, "dof": 0}
    sigma = math.sqrt(ss / dof)
    lm = sum(loeo) / len(loeo)
    ls = math.sqrt(sum((v - lm) ** 2 for v in loeo) / len(loeo))
    return {"sigma_log": sigma, "kappa_equiv": math.exp(sigma), "loeo_sigma": ls,
            "n_gauges": sum(1 for xs in by_g.values() if len(xs) >= 2), "n_pairs": n_pairs, "dof": dof}


def site_term_spread_twoway(pairs: list[dict], min_h2: float = GATE_MIN_H2) -> dict:
    """The same pairs as :func:`site_term_spread`, fitted with a gauge effect AND an event effect,
    log(O/M) = a_g + b_e + eps, by least squares: ``sigma_eps`` = sqrt(RSS / (N - rank)).

    The event effect b_e is what all gauges of an event share, mostly the source's amplitude error; in Tier 1 the
    truth comes from the synthetic source itself, so that part is not a site property. ``event_sd`` is the
    population std of the (mean-zero) event effects."""
    use = [p for p in pairs if (p.get("obs") or 0) >= min_h2 and (p.get("mod") or 0) > 0]
    n_of: dict[str, int] = defaultdict(int)
    for p in use:
        n_of[p["gauge"]] += 1
    use = [p for p in use if n_of[p["gauge"]] >= 2]
    gs = sorted({p["gauge"] for p in use})
    es = sorted({p["event"] for p in use})
    if not use:
        return {"sigma_eps": None, "event_sd": None, "n_pairs": 0, "n_gauges": 0, "n_events": 0, "dof": 0}
    X = np.zeros((len(use), len(gs) + len(es)))
    y = np.array([math.log(p["obs"] / p["mod"]) for p in use])
    for i, p in enumerate(use):
        X[i, gs.index(p["gauge"])] = 1.0
        X[i, len(gs) + es.index(p["event"])] = 1.0
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    r = y - X @ coef
    dof = len(use) - int(np.linalg.matrix_rank(X))
    b = coef[len(gs):] - float(np.mean(coef[len(gs):]))
    return {"sigma_eps": math.sqrt(float(r @ r) / dof) if dof > 0 else None, "event_sd": float(np.std(b)),
            "n_pairs": len(use), "n_gauges": len(gs), "n_events": len(es), "dof": dof}
