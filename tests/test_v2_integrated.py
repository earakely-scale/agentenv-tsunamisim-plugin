"""The integrated oracle's parts (v2-oracle-0.4; docs/v2/oracle.md, "Amendment 1"): the eps quadrature, the filter's
resumption, the vectorised zone truth, the zone residual's prior and conditional draws against brute-force Monte
Carlo of the world's own ``discrepancy.draw`` / ``apply``, the draw sets' settling rule, and the generator's
despiker. Synthetic series only (no catalogue or store)."""

from __future__ import annotations

import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from tsunamisim_v2 import catalogue as C
from tsunamisim_v2 import discrepancy as Dz
from tsunamisim_v2 import integrated as INT
from tsunamisim_v2 import published
from tsunamisim_v2 import zoneint as ZI

P = Dz.load_params(ROOT / "data" / "v2" / "discrepancy" / "discrepancy.json")["gauge"]
SIG_EPS = 0.38


def wave(K: int, t0: int, amp: float, per: float, decay: float = 240.0) -> np.ndarray:
    t = np.arange(K, dtype=np.float64)
    return np.where(t >= t0, amp * np.sin(2 * np.pi * (t - t0) / per) * np.exp(-(t - t0) / decay)
                    * np.minimum((t - t0) / 6.0, 1.0), 0.0)


# ------------------------------------------------------------------ eps quadrature

def test_eps_integral_matches_a_fine_grid():
    """The interpolant of log L(eps) on Lobatto nodes, integrated against the prior on the fine grid (or the zoomed
    window), against a 20,001-point trapezoid on +-10 prior sd, for likelihoods of a scaled signal (broad and
    sharp)."""
    rng = np.random.default_rng(0)
    for s_obs, n_obs in ((0.3, 5), (0.05, 40), (0.02, 200)):
        y = 0.4 * math.exp(rng.normal(0, SIG_EPS)) + rng.normal(0, s_obs, n_obs)

        def logL(e, y=y, s_obs=s_obs):
            e = np.asarray(e, np.float64)[..., None]
            return (-0.5 * ((y - 0.4 * np.exp(e)) / s_obs) ** 2 + 0.5 * (y / s_obs) ** 2).sum(axis=-1)

        eg = np.linspace(-10 * SIG_EPS, 10 * SIG_EPS, 20001)
        lg = logL(eg) - 0.5 * (eg / SIG_EPS) ** 2 - math.log(math.sqrt(2 * math.pi) * SIG_EPS)
        mx = lg.max()
        ref = mx + math.log(np.trapezoid(np.exp(lg - mx), eg))
        # StationInt's rules: the prior interval, widened while the posterior is not negligible at an end, refined
        # until the interpolation error is below EPS_TOL; then (next stage) the posterior's +-7 sd once narrower
        post = None
        for narrow in (False, True):
            c, L, n = 0.0, INT.EPS_PRIOR_SPAN * SIG_EPS, 3
            if narrow:
                c, L = INT.eps_interval(post, SIG_EPS)
                n = INT.REGRID_LEVEL
            for _ in range(30):
                x = INT.cheb_level(n)[0]
                ei = INT.eps_integral(logL(c + L * x)[None, :, None], np.array([c]), np.array([L]), SIG_EPS)
                act, c, L, n = INT.eps_step(c, L, n, {k: v[0] for k, v in ei.items()}, SIG_EPS)
                if act != "refine" and act != "widen" and act != "narrow":
                    break
            assert act == "ok"
            post = {"mu": float(ei["mu"][0]), "sd": float(ei["sd"][0])}
            assert ei["ierr"][0] <= INT.EPS_TOL and ei["qerr"][0] <= INT.EPS_TOL
            assert abs(float(ei["logI"][0, 0]) - ref) < 2e-3


def _run_steps(logL, c, L, n, tol=INT.EPS_TOL, rounds=30):
    for _ in range(rounds):
        x = INT.cheb_level(n)[0]
        ei = INT.eps_integral(logL(c + L * x)[None, :, None], np.array([c]), np.array([L]), SIG_EPS)
        act, c, L, n = INT.eps_step(c, L, n, {k: v[0] for k, v in ei.items()}, SIG_EPS, tol)
        if act not in ("refine", "widen", "narrow"):
            return act, ei
    return act, ei


def test_eps_integral_is_row_by_row():
    """Any grouping of the rows (StationInt._integrate's INTEGRATE_CELLS) gives the same values, row by row (up to
    the BLAS's rounding, which on some machines depends on a product's shape: about 1e-14 here)."""
    rng = np.random.default_rng(5)
    for n, nc in ((5, 9), (17, 40)):
        R = 300
        x = INT.cheb_level(n)[0]
        c, L = rng.normal(0, 0.3, R), rng.uniform(0.5, 2.0, R)
        e = c[:, None] + L[:, None] * x[None, :]
        F = -0.5 * rng.uniform(0.5, 40, (R, 1, nc)) * (e[:, :, None] - rng.normal(0, 0.5, (R, 1, nc))) ** 2
        whole = INT.eps_integral(F, c, L, 0.4)
        parts = [INT.eps_integral(F[g], c[g], L[g], 0.4) for g in (slice(0, 41), slice(41, 200), slice(200, R))]
        for k, v in whole.items():
            if k != "zoomed":
                w = np.concatenate([q[k] for q in parts])
                assert np.array_equal(np.isfinite(v), np.isfinite(w)), k
                assert np.allclose(v, w, rtol=0.0, atol=1e-12, equal_nan=True), k


def test_eps_integral_ignores_pruning_far_from_the_peak():
    """The filter's shift pruning can lower log L(eps) by many nats far from the peak (a shift dropped early that the
    later data favour there). The local interpolant keeps that away from the peak: a sharp likelihood (posterior sd
    0.02) lowered by up to 10^5 nats more than 0.5 below its peak, on the prior interval, matches the undistorted
    integral; a global polynomial through the same nodes is off by nats."""
    mu0, s0 = 0.6, 0.02

    def clean(e):
        e = np.asarray(e, np.float64)
        return -0.5 * ((np.exp(e) - math.exp(mu0)) / (s0 * math.exp(mu0))) ** 2

    def pruned(e):
        e = np.asarray(e, np.float64)
        d = np.maximum(mu0 - 0.5 - e, 0.0)
        return clean(e) - 1e5 * d * (1.0 + np.sin(17.0 * e) ** 2)

    eg = np.linspace(mu0 - 0.3, mu0 + 0.3, 200001)
    lg = clean(eg) - 0.5 * (eg / SIG_EPS) ** 2 - math.log(math.sqrt(2 * math.pi) * SIG_EPS)
    mx = lg.max()
    ref = mx + math.log(np.trapezoid(np.exp(lg - mx), eg))
    act, ei = _run_steps(pruned, 0.0, INT.EPS_PRIOR_SPAN * SIG_EPS, 3)
    assert act == "ok"
    assert abs(float(ei["logI"][0, -1]) - ref) < 2e-3
    assert abs(float(ei["mu"][0]) - mu0) < 0.01 and abs(float(ei["sd"][0]) / s0 - 1.0) < 0.1
    # a global polynomial on the same 65 nodes
    x, E, _ = INT.cheb_level(65)
    L = INT.EPS_PRIOR_SPAN * SIG_EPS
    gx = L * np.linspace(-1.0, 1.0, 20001)
    phi = np.interp(gx, L * np.linspace(-1.0, 1.0, INT.FINE_G), E @ pruned(L * x)) - 0.5 * (gx / SIG_EPS) ** 2 - \
        math.log(math.sqrt(2 * math.pi) * SIG_EPS)
    assert abs(phi.max() + math.log(np.trapezoid(np.exp(phi - phi.max()), gx)) - ref) > 1.0


def _run_row(logL, c, L, n, tol=INT.EPS_TOL, rounds=16):
    """One row through StationInt's rules (v2-oracle-0.9): widen, refine, narrow for at most ``rounds`` rounds;
    a row that ends anywhere but "ok" is integrated by ``direct_quadrature`` on log L itself, from the union of its
    first and last intervals."""
    act = None
    lo0, hi0 = c - L, c + L
    for _ in range(rounds):
        x = INT.cheb_level(n)[0]
        ei = INT.eps_integral(logL(c + L * x)[None, :, None], np.array([c]), np.array([L]), SIG_EPS)
        act, c2, L2, n2 = INT.eps_step(c, L, n, {k: v[0] for k, v in ei.items()}, SIG_EPS, tol)
        if act not in ("refine", "widen", "narrow"):
            break
        c, L, n = c2, L2, n2
    if act == "ok":
        return act, float(ei["logI"][0, -1])
    lo, hi = min(lo0, c - L), max(hi0, c + L)
    d = INT.direct_quadrature(lambda e: logL(e)[:, None], 0.5 * (lo + hi), 0.5 * (hi - lo), SIG_EPS, tol)
    return act, float(d["logI"][-1])


@pytest.mark.parametrize("mu0, s0, jump, at", [(0.5, 0.05, 1e5, -0.5), (1.0, 0.01, 1e6, 0.2)])
def test_eps_integral_never_above_the_unpruned_integral(mu0, s0, jump, at):
    """Pruning only drops shifts, so the pruned log L(eps) is at most the unpruned one at every eps, and so is its
    integral. A likelihood peaked at eps mu0 (amplitude sd s0), lowered by ``jump`` nats below eps ``at`` (a step,
    as the filter's per-node pruning made it up to v2-oracle-0.8.2: 20 and 80 posterior sd from the peak). The
    degree-5 interpolant overshoots the step and never converges ("tail_over"); 0.8.2 kept that integral, 8.8e3 and
    9.2e4 nats above the unpruned one, its posterior a spike at the step (the scratch episodes' confident wrong
    rows: 455 to 9.4e4 nats; docs/v2/oracle.md, "The confident wrong row: the cause"). Under 0.9's rules the row
    is integrated directly: never above the unpruned integral over the widest interval, and equal to a dense
    integral of the stepped function itself."""

    def clean(e):
        e = np.asarray(e, np.float64)
        return -0.5 * ((np.exp(e) - math.exp(mu0)) / (s0 * math.exp(mu0))) ** 2

    def pruned(e):
        e = np.asarray(e, np.float64)
        return clean(e) - jump * (e < at)

    def dense(f, lo, hi):
        eg = np.linspace(lo, hi, 400001)
        lg = f(eg) - 0.5 * (eg / SIG_EPS) ** 2 - math.log(math.sqrt(2 * math.pi) * SIG_EPS)
        mx = lg.max()
        return mx + math.log(np.trapezoid(np.exp(lg - mx), eg))

    cap = INT.EPS_MAX_SPAN * SIG_EPS
    act, v = _run_row(pruned, 0.0, INT.EPS_PRIOR_SPAN * SIG_EPS, 3)
    assert act != "ok"                                   # the interpolant cannot converge on a step
    assert v <= dense(clean, -cap, cap) + INT.EPS_TOL
    assert abs(v - dense(pruned, -cap, cap)) < 0.01


def _run_row_rule(logL, c, L, n, tol, resolution=True):
    """``_run_row`` with or without v2-oracle-0.9.1's resolution rule (without it: 0.9's rule, the nested error
    estimate alone)."""
    act, lo0, hi0, ei = None, c - L, c + L, None
    for _ in range(16):
        x = INT.cheb_level(n)[0]
        ei = INT.eps_integral(logL(c + L * x)[None, :, None], np.array([c]), np.array([L]), SIG_EPS)
        e = {k: v[0] for k, v in ei.items()}
        if not resolution:
            e.pop("mu_c")
        act, c2, L2, n2 = INT.eps_step(c, L, n, e, SIG_EPS, tol)
        if act not in ("refine", "widen", "narrow"):
            break
        c, L, n = c2, L2, n2
    if act == "ok":
        return act, float(ei["logI"][0, -1])
    lo, hi = min(lo0, c - L), max(hi0, c + L)
    d = INT.direct_quadrature(lambda e: logL(e)[:, None], 0.5 * (lo + hi), 0.5 * (hi - lo), SIG_EPS, tol)
    return act, float(d["logI"][-1])


LOOSE_09 = 0.5     # 0.9 / 0.9.1's EPS_TOL_LOOSE, the tolerance of the failing row (0.9.2 has no loose tier)


def test_no_loose_tier():
    """(v2-oracle-0.9.2) Every wanted row is integrated to EPS_TOL: the first pass is no looser than the second."""
    assert INT.EPS_TOL_LOOSE == INT.EPS_TOL


def test_resolution_rule_on_shift_mixture_likelihoods():
    """(v2-oracle-0.9.1) log L(eps) of a gauge is a sum over the shifts, each sharp in eps once the wave is in: a
    mixture of 2-5 amplitude likelihoods (sd 3-30 % of the amplitude), started as the 0.9 pilot's failing row was
    (9 nodes on a 24-prior-sd interval) at the loose tolerance (0.5 nats). With the nested error estimate alone
    (0.9) some rows are accepted far outside the tolerance (up to 7 nats here; the pilot's row 4.6); with the
    resolution rule every row is within it, against a dense integral of the same function."""
    from scipy.special import logsumexp

    cap = INT.EPS_MAX_SPAN * SIG_EPS
    eg = np.linspace(-cap, cap, 200001)
    rng = np.random.default_rng(5)
    old, new = [], []
    for _ in range(100):
        k = int(rng.integers(2, 6))
        m, w, a = rng.uniform(0.3, 2.0, k), 10 ** rng.uniform(-1.5, -0.5, k), rng.uniform(-20.0, 0.0, k)

        def f(e, m=m, w=w, a=a):
            u = np.exp(np.asarray(e, np.float64))[:, None]
            return logsumexp(a[None] - 0.5 * ((u - np.exp(m)[None]) / (w * np.exp(m))[None]) ** 2, axis=1) + 700.0

        lg = f(eg) - 0.5 * (eg / SIG_EPS) ** 2 - math.log(math.sqrt(2 * math.pi) * SIG_EPS)
        ref = lg.max() + math.log(np.trapezoid(np.exp(lg - lg.max()), eg))
        old.append(_run_row_rule(f, 2.28, 4.56, 9, LOOSE_09, resolution=False)[1] - ref)
        new.append(_run_row_rule(f, 2.28, 4.56, 9, LOOSE_09)[1] - ref)
    assert np.max(np.abs(old)) > 2.0                    # 0.9's rule: accepted well outside the tolerance
    assert np.max(np.abs(new)) <= LOOSE_09


def test_resolution_refuses_nodes_far_apart_for_the_posterior():
    """The 0.9 pilot's failing row: 9 nodes on [-2.28, 6.84], a posterior of sd 0.21 at eps 1.17 (prior sd 0.38).
    The node interval there is 14 times RES_RATIO of the likelihood's sd: not resolved, so not accepted however
    small the nested estimate. A flat log L (the posterior is the prior) needs no nodes."""
    assert INT.resolution(9, 2.28, 4.56, np.array([1.17]), np.array([0.21]), SIG_EPS)[0] > 10.0
    assert INT.resolution(3, 0.0, 2.28, np.array([0.0]), np.array([SIG_EPS]), SIG_EPS)[0] == 0.0
    h = INT.node_spacing(9, 0.0, 1.0, np.array([-1.0, 0.0, 0.99]))
    x = INT.cheb_level(9)[0]
    assert np.allclose(h, [x[7] - x[8], x[3] - x[4], x[0] - x[1]])


def test_direct_quadrature_matches_a_dense_integral():
    """``direct_quadrature`` on smooth likelihoods (broad, sharp, and cut off at the widest interval) is within the
    tolerance of a dense trapezoid, and widens an interval whose end is not negligible."""
    cap = INT.EPS_MAX_SPAN * SIG_EPS
    cases = [(lambda e: -0.5 * ((e - 0.3) / 0.3) ** 2, 0.0, 2.28),
             (lambda e: -0.5 * ((e - 0.62) / 0.002) ** 2, 0.0, 2.28),
             (lambda e: -0.5 * ((e - 1.5) / 0.2) ** 2, 0.0, 0.5),            # the posterior beyond the interval
             (lambda e: 300.0 * e, 0.0, cap)]                                 # cut off at the cap
    for f, c, L in cases:
        d = INT.direct_quadrature(lambda e, f=f: np.stack([np.zeros_like(e), f(e)], axis=1), c, L, SIG_EPS)
        eg = np.linspace(-cap, cap, 2000001)
        lg = f(eg) - 0.5 * (eg / SIG_EPS) ** 2 - math.log(math.sqrt(2 * math.pi) * SIG_EPS)
        mx = lg.max()
        ref = mx + math.log(np.trapezoid(np.exp(lg - mx), eg))
        assert abs(float(d["logI"][1]) - ref) < INT.EPS_TOL
        assert abs(float(d["logI"][0])) < INT.EPS_TOL or c - L > -cap      # the flat minute: the prior's mass


def _peak_on_shoulder(e, m):
    """log L of the shape the 0.9.2 pilot's raises had: a sharp peak (sd 0.0015) on a broad heavy-tailed shoulder
    that stays within 40 nats of it over several prior sd, at minutes whose peaks drift (m [C])."""
    e = np.asarray(e, np.float64)[:, None]
    m = np.asarray(m, np.float64)[None, :]
    return np.logaddexp(-0.5 * ((e - m) / 0.0015) ** 2, -22.0 - 2.0 * np.abs(e - m))


def _dense_ref(f, lo, hi, n=2000001):
    eg = np.linspace(lo, hi, n)
    lg = f(eg) + (-0.5 * (eg / SIG_EPS) ** 2 - math.log(math.sqrt(2 * math.pi) * SIG_EPS))[:, None]
    mx = lg.max(axis=0)
    return mx + np.log(np.trapezoid(np.exp(lg - mx[None]), eg, axis=0))


def test_direct_local_goes_on_where_the_point_cap_was_reached():
    """(v2-oracle-0.9.3) A peak on a broad shoulder takes 0.9.2's halving of whole windows past DIRECT_MAX_POINTS;
    the local refinement goes on from the last points and lands within the tolerance of a dense integral, with far
    fewer points. Where the cap is not reached, nothing changes (no "local" in the result)."""
    m = np.array([0.40, 0.405, 0.41, 0.418, 0.425])
    f = lambda e: _peak_on_shoulder(e, m)
    c, L = 0.0, INT.EPS_MAX_SPAN * SIG_EPS                                      # the whole support
    ref = _dense_ref(f, c - L, c + L, n=4000001)
    d = INT.direct_quadrature(f, c, L, SIG_EPS)
    assert d.get("local", 0) >= 1
    assert d["pts"].size < INT.DIRECT_MAX_POINTS + 2000
    assert np.all(np.abs(d["logI"] - ref) < INT.EPS_TOL)
    assert np.all(d["err"] <= INT.EPS_TOL)
    # a smooth case below the cap: as before
    g = lambda e: -0.5 * ((np.asarray(e)[:, None] - 0.3) / 0.3) ** 2
    d2 = INT.direct_quadrature(g, 0.0, 2.28, SIG_EPS)
    assert "local" not in d2


def test_direct_local_with_a_small_cap_and_its_limits(monkeypatch):
    """(v2-oracle-0.9.3) With the cap made small, smooth likelihoods (broad, sharp, two peaks) go through the local
    refinement and match a dense integral; with no local rounds allowed it raises, as 0.9.2 did."""
    cap = INT.EPS_MAX_SPAN * SIG_EPS
    monkeypatch.setattr(INT, "DIRECT_MAX_POINTS", 135)
    cases = [(lambda e: -0.5 * ((np.asarray(e)[:, None] - 0.3) / 0.05) ** 2, 0.0, 2.28),
             (lambda e: -0.5 * ((np.asarray(e)[:, None] - 0.62) / 0.002) ** 2, 0.0, 2.28),
             (lambda e: np.logaddexp(-0.5 * ((np.asarray(e)[:, None] + 0.4) / 0.01) ** 2,
                                     -0.5 * ((np.asarray(e)[:, None] - 0.5) / 0.02) ** 2), 0.0, 2.28)]
    for f, c, L in cases:
        d = INT.direct_quadrature(f, c, L, SIG_EPS)
        assert d.get("local", 0) >= 1
        ref = _dense_ref(f, max(c - L - 2.0, -cap), min(c + L + 2.0, cap))
        assert np.all(np.abs(d["logI"] - ref) < INT.EPS_TOL)
    monkeypatch.setattr(INT, "DIRECT_LOCAL_ROUNDS", 0)
    with pytest.raises(RuntimeError, match="local rounds"):
        INT.direct_quadrature(cases[1][0], 0.0, 2.28, SIG_EPS)


def test_log_mass_of_the_truncated_prior():
    """(v2-oracle-0.9.3) The truncated prior's mass on [a, b] and outside [lo, hi]: against scipy's quad of the
    normalised density on the support, deep in the tails and across the middle; clipped to the support."""
    from scipy.integrate import quad
    from scipy.stats import norm

    K = INT.EPS_MAX_SPAN * SIG_EPS
    Z = 1.0 - 2.0 * norm.sf(INT.EPS_MAX_SPAN)
    for a, b in [(-K, K), (0.1, 0.4), (-0.4, -0.1), (-0.2, 0.3), (2.0, K), (-K, -2.5), (2.9, 3.0), (-5.0, 5.0)]:
        aa, bb = max(a, -K), min(b, K)
        pts = [x for x in (0.0, -1.0, 1.0) if aa < x < bb]
        ref = quad(lambda e: norm.pdf(e, 0.0, SIG_EPS) / Z, aa, bb, points=pts or None, epsabs=0.0, epsrel=1e-13,
                   limit=200)[0]
        assert abs(float(INT.log_mass(a, b, SIG_EPS)) - math.log(ref)) < 1e-9, (a, b)
    assert float(INT.log_mass(-K, K, SIG_EPS)) == pytest.approx(0.0, abs=1e-15)
    assert float(INT.log_mass(K, K + 1.0, SIG_EPS)) == -math.inf
    lo, hi = -0.3, 0.5
    out = float(INT.log_mass_outside(lo, hi, SIG_EPS))
    assert out == pytest.approx(math.log(1.0 - math.exp(float(INT.log_mass(lo, hi, SIG_EPS)))), abs=1e-12)


def test_intervals_stay_on_the_support():
    """(v2-oracle-0.9.3) An interval is cut to the prior's support (+-8 prior sd): the truncated prior has no mass
    beyond it, so no node or grid point goes there; a narrow one at the end keeps its minimum width inside."""
    K = INT.EPS_MAX_SPAN * SIG_EPS
    assert INT.on_support(0.0, 1.0, SIG_EPS) == (0.0, 1.0)
    c, L = INT.on_support(2.9, 0.5, SIG_EPS)
    assert c - L == pytest.approx(2.4) and c + L == pytest.approx(K)
    c, L = INT.on_support(-K, 1e-6, SIG_EPS)
    assert c - L >= -K - 1e-15 and L == pytest.approx(1e-4)
    c, L = INT.eps_interval({"mu": 3.0, "sd": 0.02}, SIG_EPS)
    assert c + L == pytest.approx(K) and c - L == pytest.approx(3.0 - 0.14)


def test_scan_points_and_flags():
    """(v2-oracle-0.9.3) The scan outside a domain: spacing h0, 2 h0, 4 h0, .. up to hmax from the edge, the last
    point the support's end; nothing when the edge is the end. Its flags: a segment or a local maximum (or a value
    still rising at the support's end) that could carry more than the threshold."""
    p = INT.scan_points(0.5, +1, 0.01, 3.04, 0.19)
    d = np.diff(np.r_[0.5, p])
    assert p[-1] == 3.04 and np.all(d > 0)
    assert np.allclose(d[:4], [0.01, 0.02, 0.04, 0.08]) and np.all(d[:-1] <= 0.19 + 1e-15)
    q = INT.scan_points(-0.5, -1, 0.01, -3.04, 0.19)
    assert q[-1] == -3.04 and np.all(np.diff(q) < 0)
    assert INT.scan_points(3.04, +1, 0.01, 3.04, 0.19).size == 0
    thr = np.array([-20.0])
    G = np.array([[-60.0], [-30.0], [-15.0], [-40.0], [-80.0]])
    pts = 0.5 + np.cumsum([0.01, 0.02, 0.04, 0.08, 0.16])
    fl = INT.scan_flags(0.5, np.array([-50.0]), pts, G, thr)
    assert fl and all(a < b for a, b in fl)
    assert min(a for a, _ in fl) <= pts[2] <= max(b for _, b in fl)          # the bump at the third point
    assert INT.scan_flags(0.5, np.array([-50.0]), pts, G - 100.0, thr) == []  # far below: nothing
    rising = np.array([[-90.0], [-80.0], [-70.0], [-60.0], [-25.0]])           # still rising at the end
    fl2 = INT.scan_flags(0.5, np.array([-100.0]), pts, rising, np.array([-28.0]))
    assert any(b == pts[-1] for _, b in fl2)


def _fake_station(logL):
    """A StationInt whose filter gives log L(eps) [m, C] from a function, for ``_outside`` alone."""
    si = object.__new__(INT.StationInt)
    si.sigma, si.key = SIG_EPS, "gauge:toy"
    si.ctx = {"n_use": 0, "last_idx": None, "snap_list": [], "best": {}}
    si._filter = lambda rows, eps, *a, **k: (logL(np.asarray(eps, np.float64)), None, None, None)
    return si


def _core_of(f, c, L):
    d = INT.direct_quadrature(f, c, L, SIG_EPS)
    g = d["F"] + (-0.5 * (d["pts"] / SIG_EPS) ** 2 + INT._lc(SIG_EPS))[:, None]
    return d, {"lo": float(d["pts"][0]), "hi": float(d["pts"][-1]), "logI": d["logI"], "sd_min": d["sd_min"],
               "pts": d["pts"], "g": g}


def _two_modes(e, w2, at2, sd2, at1=0.1, sd1=0.01):
    e = np.asarray(e, np.float64)[:, None]
    return np.logaddexp(-0.5 * ((e - at1) / sd1) ** 2 + np.zeros((1, 2)),
                        w2 + np.array([[0.0, -3.0]]) - 0.5 * ((e - at2) / sd2) ** 2)


@pytest.mark.parametrize("at2,sd2", [(0.9, 0.06), (0.24, 0.01), (-1.2, 0.1), (2.9, 0.08)])
def test_outside_scan_joins_a_mode_beyond_the_domain(at2, sd2):
    """(v2-oracle-0.9.3) A row whose domain covers only its main peak (+-7 sd) and a second mode outside it carrying
    about 1% of the posterior mass (far out and broad, or narrow and 7 sd beside the domain, as wide as the main peak,
    where the domain's ends do not see it): the scan finds it, the hull joins the domain and the joined integral is
    the dense integral over the whole support to the tolerance, at both minutes. The same mode 1e-7 as heavy is left
    out (nothing joined: the domain's integral stands, within 0.1 x the tolerance)."""
    K = INT.EPS_MAX_SPAN * SIG_EPS
    prior = 0.5 * (at2 / SIG_EPS) ** 2 - 0.5 * (0.1 / SIG_EPS) ** 2           # the second mode's mass in the posterior
    for w2, joins in ((math.log(0.01 * 0.01 / sd2) + prior, True), (math.log(1e-7 * 0.01 / sd2) + prior, False)):
        f = lambda e, w2=w2: _two_modes(e, w2, at2, sd2)
        d, core = _core_of(f, 0.1, 0.07)
        assert core["hi"] < at2 or core["lo"] > at2
        ref = _dense_ref(f, -K, K, n=4000001)
        info = {}
        out = _fake_station(f)._outside(0, INT.EPS_TOL, core, info)
        assert info["scan_rows"] >= 1
        if joins:
            assert out is not None and info["scan_joined"] >= 1
            assert np.all(np.abs(out["logI"] - ref) < INT.EPS_TOL)
            assert out["pts"][0] <= at2 <= out["pts"][-1]
        else:
            assert out is None
            assert np.all(np.abs(d["logI"] - ref) < 0.1 * INT.EPS_TOL)


def test_outside_scan_raises_when_joins_run_out(monkeypatch):
    """(v2-oracle-0.9.3) No silent fallback: with no joins allowed, a flagged region raises."""
    monkeypatch.setattr(INT, "SCAN_ROUNDS", 0)
    f = lambda e: _two_modes(e, math.log(0.01 * 0.01 / 0.06), 0.9, 0.06)
    _d, core = _core_of(f, 0.1, 0.07)
    with pytest.raises(RuntimeError, match="still flags"):
        _fake_station(f)._outside(0, INT.EPS_TOL, core, {})


def test_shared_shifts_give_the_unpruned_eps_integral():
    """(v2-oracle-0.9) A gauge with a metre-scale wave (two arrivals, 2 m and 3 m) in millimetre AR(2) noise, and
    rows whose shape does not match it. The filter's pruning with one shared set of shifts per row
    (``prune_group``) never gives more than the unpruned log L at any eps, and StationInt's rules on it (nodes
    filtered together, the interpolant or ``direct_quadrature``) give the unpruned eps integral at every minute."""
    from tsunamisim_v2 import oracle as O

    K = 120
    rng = np.random.default_rng(11)
    noise, u = np.zeros(K), rng.normal(0.0, 0.001, K)
    for i in range(K):
        noise[i] = u[i] + (0.5 * noise[i - 1] if i else 0.0) - (0.2 * noise[i - 2] if i > 1 else 0.0)
    data = wave(K, 20, 2.0, 20.0) + wave(K, 45, 3.0, 14.0)
    tt = 60.0 * np.arange(K)
    st = O.Stream(sid="gauge:toy", kind="gauge", rkind="gauge", row=0, t=tt, e=math.exp(0.2) * data + noise,
                  release=tt + 60.0, model={"p": 2, "phi": [0.5, -0.2], "sigma": 0.001, "mean": 0.0}, scale_col=None,
                  f_g=1.0, uplift=False, te=None)
    seq = O.disc_sequence([st], 0.0)
    avail = seq["avail"] / 60.0
    taus = Dz.tau_support(P, float(K))
    cols = [30.0, 40.0, 60.0]
    j_end = int(np.searchsorted(avail, cols[-1] + 1e-9))
    at = [int(np.searchsorted(avail, c + 1e-9)) - 1 for c in cols]

    def logL(x, eps, prune):
        eps = np.atleast_1d(np.asarray(eps, np.float64))
        T = np.repeat(Dz.arrival_index(x[None]), eps.size)
        kw = {"prune_nats": INT.KF_PRUNE, "prune_group": np.zeros(eps.size, np.int64)} if prune else {}
        inc = Dz.station_loglik(np.exp(eps)[:, None] * x[None, :], T, P, seq["lags_k"][:j_end], seq["coef"][:j_end],
                                seq["u"][:j_end], seq["sigma"][:j_end], taus, Dz.tau_logpmf(P, T, taus), **kw)
        return np.cumsum(inc, axis=1)[:, at]

    cap = INT.EPS_MAX_SPAN * SIG_EPS
    for x in (wave(K, 20, 0.5, 20.0) + wave(K, 50, 4.0, 18.0), wave(K, 15, 3.0, 25.0)):
        eg = np.linspace(-3.0, 6.0, 91)
        assert np.all(logL(x, eg, True) <= logL(x, eg, False) + 1e-6)
        c, L, n = 0.0, INT.EPS_PRIOR_SPAN * SIG_EPS, INT.NEW_LEVEL
        lo0, hi0 = c - L, c + L
        for _ in range(16):
            ei = INT.eps_integral(logL(x, c + L * INT.cheb_level(n)[0], True)[None], np.array([c]), np.array([L]),
                                  SIG_EPS)
            act, c2, L2, n2 = INT.eps_step(c, L, n, {k: v[0] for k, v in ei.items()}, SIG_EPS)
            if act not in ("refine", "widen", "narrow"):
                break
            c, L, n = c2, L2, n2
        if act == "ok":
            v = ei["logI"][0]
        else:
            lo, hi = min(lo0, c - L), max(hi0, c + L)
            v = INT.direct_quadrature(lambda e, x=x: logL(x, e, True), 0.5 * (lo + hi), 0.5 * (hi - lo),
                                      SIG_EPS)["logI"]
        ref = INT.direct_quadrature(lambda e, x=x: logL(x, e, False), 0.0, cap, SIG_EPS)["logI"]
        assert np.max(np.abs(v - ref)) < 0.01


def test_peak_bound_covers_a_peak_between_nodes():
    """(v2-oracle-0.9) log L close to a quadratic is interpolated exactly by few nodes however narrow its peak, so the
    integral can sit far above the bound read off the node values alone (the first 0.9 pilot raised on this, by up to
    7.5 nats). With log L filtered at the interpolant's peak too (``peak_bound``), the integral is within the
    interpolation error of the bound."""
    c, L, n = 0.5, 0.5, 9
    en = c + L * INT.cheb_level(n)[0]
    cols = [(0.5957, 0.01), (0.6, 0.003)]           # peaks between the central nodes (0.5, 0.691, ...)

    def logL(e):
        e = np.asarray(e, np.float64)
        return np.stack([1e4 - 0.5 * ((e - e0) / s) ** 2 for e0, s in cols], axis=-1)

    f = logL(en)                                                                # [n, C]
    ei = INT.eps_integral(f[None], np.array([c]), np.array([L]), SIG_EPS)
    v = ei["logI"][0]
    lc = -math.log(math.sqrt(2 * math.pi) * SIG_EPS)
    lout = float(np.logaddexp(INT.log_ndtr((c - L) / SIG_EPS), INT.log_ndtr(-(c + L) / SIG_EPS)))
    node_bound = np.logaddexp((f + (-0.5 * (en / SIG_EPS) ** 2 + lc)[:, None]).max(axis=0) + math.log(2 * L),
                              lout + np.maximum(f.max(axis=0), 0.0))
    assert np.all(v > node_bound + 30.0)
    b = INT.peak_bound(f, c, L, SIG_EPS, np.arange(len(cols)), logL)
    assert np.all(v <= b + INT.BOUND_TOL)
    for k, (e0, s) in enumerate(cols):                                          # and the integral is right
        ref = 1e4 + math.log(math.sqrt(2 * math.pi) * s) - 0.5 * (e0 / SIG_EPS) ** 2 + lc
        assert abs(v[k] - ref) < 0.01


@pytest.mark.parametrize("force_direct", [False, True])
def test_station_int_terms_are_the_unpruned_eps_integrals(force_direct, monkeypatch):
    """(v2-oracle-0.9) StationInt over two stages (coarse, refine, result; the filter resumed between them) on one
    gauge with a metre-scale wave in millimetre noise, for rows whose shapes match it or not (a catalogue of unit
    rows): every row's exact term is the unpruned eps integral at every minute (direct_quadrature on the unpruned
    log L), through the interpolant, and with every row sent to ``direct_quadrature`` (eps_step's "ok" read as
    "tail_over")."""
    from tsunamisim_v2 import oracle as O

    K = 150
    rng = np.random.default_rng(12)
    noise, u = np.zeros(K), rng.normal(0.0, 0.001, K)
    for i in range(K):
        noise[i] = u[i] + (0.5 * noise[i - 1] if i else 0.0) - (0.2 * noise[i - 2] if i > 1 else 0.0)
    shapes = np.stack([wave(K, 20, 2.0, 20.0) + wave(K, 45, 3.0, 14.0), wave(K, 20, 0.5, 20.0) + wave(K, 50, 4.0, 18.0),
                       wave(K, 15, 3.0, 25.0), wave(K, 22, 1.0, 20.0)])
    R = shapes.shape[0]
    tt = 60.0 * np.arange(K)
    st = O.Stream(sid="gauge:toy", kind="gauge", rkind="gauge", row=0, t=tt, e=math.exp(0.2) * shapes[0] + noise,
                  release=tt + 60.0, model={"p": 2, "phi": [0.5, -0.2], "sigma": 0.001, "mean": 0.0}, scale_col=None,
                  f_g=1.0, uplift=False, te=None)
    cat = types.SimpleNamespace(n=R, indptr=np.arange(R + 1), units=np.arange(R), slip_matrix=lambda: np.eye(R))
    store = types.SimpleNamespace(G={"gauge": shapes[:, None, :].astype(np.float32)})
    if force_direct:
        step = INT.eps_step

        def never_ok(*a, **k):
            o = step(*a, **k)
            return ("tail_over", *o[1:]) if o[0] == "ok" else o

        monkeypatch.setattr(INT, "eps_step", never_ok)
    si = INT.StationInt(cat, store, [st], 0.0, P, SIG_EPS, S=np.eye(R))
    seq, taus = si.seq, si.taus
    xs = shapes.astype(np.float32).astype(np.float64)
    rows = np.arange(R)
    c0 = 0
    for cn in (41, 91):
        times = tt[:cn]
        si.release(rows)
        live, _lc, _bd = si.coarse(rows, times, c0)
        assert live.size == R
        si.refine(live)
        out, info = si.result()
        if force_direct:
            assert info["direct"] == R
        if cn == 91:                    # (0.9.3) narrower domains in the second stage: the rest of the support scanned
            assert info.get("scan_rows", 0) >= 1
        m = np.searchsorted(times, seq["avail"], side="left")
        n_use = int(np.searchsorted(m, cn, side="left"))
        last = np.searchsorted(m[:n_use], np.arange(c0, cn), side="right") - 1
        for r in range(R):
            def logL(eps, r=r, n_use=n_use, last=last):
                eps = np.atleast_1d(np.asarray(eps, np.float64))
                T = np.repeat(Dz.arrival_index(xs[r][None]), eps.size)
                inc = Dz.station_loglik(np.exp(eps)[:, None] * xs[r][None, :], T, P, seq["lags_k"][:n_use],
                                        seq["coef"][:n_use], seq["u"][:n_use], seq["sigma"][:n_use], taus,
                                        Dz.tau_logpmf(P, T, taus))
                cs = np.c_[np.zeros(eps.size), np.cumsum(inc, axis=1)]
                return cs[:, last + 1]

            ref = INT.direct_quadrature(logL, 0.0, INT.EPS_MAX_SPAN * SIG_EPS, SIG_EPS)["logI"]
            assert np.max(np.abs(out[r, c0:] - ref)) < 0.01, (r, cn)
        c0 = cn


def test_eps_integral_posterior_cut_off_at_the_cap():
    """A row whose likelihood would put eps beyond the widest interval (+10 prior sd): the posterior piles up at the
    interval's end, falling off exponentially (slopes 10^2 to 10^6 nats per unit eps). The zoom brackets it and
    Simpson's rule integrates it to the tolerance, with an early minute (flat likelihood) in the same row."""
    c, L = 0.76, 3.04
    cap = c + L
    for slope in (1e2, 1e4, 1e6):
        x = INT.cheb_level(33)[0]
        e = c + L * x
        F = np.stack([np.zeros_like(e), slope * (e - cap) - 0.05 * slope * (e - cap) ** 2], axis=1)[None]
        ei = INT.eps_integral(F, np.array([c]), np.array([L]), SIG_EPS)
        eg = np.linspace(cap - 80.0 / slope, cap, 400001)
        lg = slope * (eg - cap) - 0.05 * slope * (eg - cap) ** 2 - 0.5 * (eg / SIG_EPS) ** 2 - \
            math.log(math.sqrt(2 * math.pi) * SIG_EPS)
        mx = lg.max()
        ref = mx + math.log(np.trapezoid(np.exp(lg - mx), eg))
        assert abs(float(ei["logI"][0, 1]) - ref) < INT.EPS_TOL
        assert float(ei["qerr_c"][0, 1]) < INT.EPS_TOL
        assert abs(float(ei["sd"][0]) * (slope - cap / SIG_EPS ** 2) - 1.0) < 0.05     # (the prior's slope there)


def test_eps_posterior_cdf_has_no_half_step_offset():
    """Inverting the posterior CDF on the fine grid reproduces the posterior mean to a small fraction of a step."""
    f = np.zeros(9)                              # flat likelihood: the posterior is the prior (truncated at +-6 sd)
    c, L = 0.3, 1.0
    eg, cdf = INT.eps_posterior_grid(f, c, L, SIG_EPS)
    u = (np.arange(20000) + 0.5) / 20000
    e = np.interp(u, cdf, eg)
    w = np.exp(-0.5 * (eg / SIG_EPS) ** 2)
    mean = np.trapezoid(w * eg, eg) / np.trapezoid(w, eg)
    step = eg[1] - eg[0]
    assert abs(e.mean() - mean) < 0.02 * step


# ------------------------------------------------------------------ the filter, resumed

def test_filter_resumed_and_subset_equal_one_pass():
    rng = np.random.default_rng(1)
    x = wave(900, 300, 0.3, 18.0, 600.0)
    R = 6
    X = np.exp(rng.normal(0, 0.3, R))[:, None] * x[None, :]
    X[3] = np.roll(x, 40)
    T = Dz.arrival_index(X)
    obs = Dz.apply(x, Dz.draw(rng, x, P)) + rng.normal(0, 0.01, x.size)
    k = np.arange(2, 880)
    lags = np.stack([k, k - 1, k - 2], axis=1)
    coef = np.array([1.0, -0.5, 0.1])
    u = obs[k] - 0.5 * obs[k - 1] + 0.1 * obs[k - 2]
    taus = Dz.tau_support(P, float(T.max()))
    lpt = Dz.tau_logpmf(P, T, taus)
    for prune in (np.inf, 50.0):
        full = Dz.station_loglik(X, T, P, lags, coef, u, 0.01, taus, lpt, prune_nats=prune)
        acc = np.zeros_like(full)
        resume = None
        for cut in (200, 350, 351, 700, lags.shape[0]):
            sv: dict = {}
            acc[:, :cut] += Dz.station_loglik(X, T, P, lags[:cut], coef, u[:cut], 0.01, taus, lpt, prune_nats=prune,
                                              resume=resume, save=sv)
            resume = sv
        assert np.abs(acc - full).max() < 1e-8
    sv = {}
    first = Dz.station_loglik(X, T, P, lags[:500], coef, u[:500], 0.01, taus, lpt, save=sv)
    keep = np.array([5, 1, 3])
    rest = Dz.station_loglik(X[keep], T[keep], P, lags, coef, u, 0.01, taus, lpt[keep],
                             resume=Dz.resume_subset(sv, keep))
    rest[:, :500] += first[keep]
    full = Dz.station_loglik(X, T, P, lags, coef, u, 0.01, taus, lpt)
    assert np.abs(rest - full[keep]).max() < 1e-8
    # two halves of the rows filtered apart, merged, then resumed, against one pass
    a, b = {}, {}
    ia = Dz.station_loglik(X[:3], T[:3], P, lags[:500], coef, u[:500], 0.01, taus, lpt[:3], save=a)
    ib = Dz.station_loglik(X[3:], T[3:], P, lags[:500], coef, u[:500], 0.01, taus, lpt[3:], save=b)
    m = Dz.merge_states([a, b], [3, R - 3])
    tail = Dz.station_loglik(X, T, P, lags, coef, u, 0.01, taus, lpt, resume=m)
    tail[:3, :500] += ia
    tail[3:, :500] += ib
    assert np.abs(tail - full).max() < 1e-8
    # the in-place merge that releases its inputs, and a chunk's state as views, give the same arrays exactly
    a2, b2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in a.items()}, \
        {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in b.items()}
    mc = Dz.merge_states([a2, b2], [3, R - 3], consume=True)
    assert a2["P"] is None and b2["m"] is None
    for k in ("rr", "ss", "lp", "Lp", "m", "P", "prev"):
        assert np.array_equal(mc[k], m[k]) and mc[k].dtype == m[k].dtype
    for lo, hi in ((0, 3), (2, 5), (3, R), (R - 1, R)):
        v, c = Dz.resume_slice(m, lo, hi), Dz.resume_subset(m, np.arange(lo, hi))
        for k in ("rr", "ss", "lp", "Lp", "m", "P", "prev"):
            assert np.array_equal(v[k], c[k])
        assert np.shares_memory(v["P"], m["P"]) or v["P"].size == 0


# ------------------------------------------------------------------ the zone truth, vectorised

def test_truth_batch_equals_truth_record():
    rng = np.random.default_rng(2)
    K = 1000
    S, E = [], []
    for amp, t0 in ((0.25, 60), (0.9, 80), (2.5, 50), (0.05, 120)):
        x = wave(K, t0, amp, 20.0)
        s, _ = ZI.prior_series(rng, x, P, 12, 1.1, SIG_EPS)
        S.append(s)
        E.append(np.full(12, 60.0 * t0))
    S = np.concatenate(S)
    E = np.concatenate(E)
    for b in np.flatnonzero(rng.random(S.shape[0]) < 0.25):        # spikes
        k = rng.integers(0, K, size=int(rng.integers(1, 30)))
        S[b, k] += rng.normal(0, 0.5, k.size)
    got = ZI.truth_batch(S, E)
    for b in range(S.shape[0]):
        r = C.truth_record(S[b], float(E[b]))
        assert r["H2"] == got["H2"][b] and r["Z"] == got["Z"][b] and r["T_z"] == got["T_z"][b]
        assert np.array_equal(np.asarray(r["T_end"]), got["T_end"][b], equal_nan=True)
        assert r["observed"] == got["observed"][b] and r["censored"] == got["censored"][b]
    # lite mode on the outcome windows (H2 only when it can reach 0.3 m)
    _, klo, khi, _ = ZI.window_bounds(E)
    k0 = np.maximum(klo - 5, 0)
    n = int((khi + 6 - k0).max()) + 1
    cols = np.minimum(k0[:, None] + np.arange(n)[None, :], K - 1)
    lt = ZI.truth_batch(np.take_along_axis(S, cols, axis=1), E, k0=k0, lite=True, K_full=K)
    for b in range(S.shape[0]):
        r = C.truth_record(S[b], float(E[b]))
        assert (r["H2"] < 0.3) if np.isnan(lt["H2"][b]) else (r["H2"] == lt["H2"][b])
        assert r["Z"] == lt["Z"][b]
        assert np.array_equal(np.asarray(r["T_end"]), lt["T_end"][b], equal_nan=True)


# ------------------------------------------------------------------ the zone predictive against brute force

def _outcomes(S: np.ndarray, ka: int, eta: float, T0: int) -> np.ndarray:
    if ka > 0:
        S = np.concatenate([np.zeros((S.shape[0], ka)), S], axis=1)
    r = ZI.truth_batch(S, np.full(S.shape[0], eta))
    return np.stack([r["H2"] >= 0.3, r["Z"] >= 1.0, r["Z"] >= 3.0,
                     np.isfinite(r["T_end"][:, 0]) & (r["T_end"][:, 0] <= 60.0 * (T0 + 90))], axis=1).astype(float)


def _engine(x, eta, fg, lags, u, sig_n, seed, mix=None):
    """A ZoneEngine reduced to one row and one zone whose gauge reports every minute with white noise sig_n (``mix``
    (lam, w): the v2-oracle-0.8 scale mixture)."""
    K = x.size
    grid = 60.0 * np.arange(K)
    eng = object.__new__(INT.ZoneEngine)
    eng.ZI, eng.p, eng.sigma, eng.fg, eng.K, eng.seed = ZI, P, SIG_EPS, np.array([fg]), K, seed
    eng.seq = {0: {"lags_k": lags, "coef": np.ones(lags.shape), "u": u, "sigma": np.full(lags.shape[0], sig_n),
                   "avail": grid[lags[:, 0]]}}
    if mix is not None:
        eng.seq[0]["mix_lam"] = np.asarray(mix[0], np.float64)
        eng.seq[0]["mix_logw"] = np.tile(np.log(np.asarray(mix[1], np.float64)), (lags.shape[0], 1))
    eng.m = {0: lags[:, 0].copy()}
    eng.grid = grid
    eng._x = {(0, 0): x}
    eng.zp = types.SimpleNamespace(etas=np.array([[eta]]), M=32)
    eng.cat = types.SimpleNamespace(index=np.array([0]))
    eng.stats = {"latent_factors": 0, "mix_reweights": 0, "gibbs_sweeps": 0}
    return eng


def _snapshot(x, fg, lags, u, sig_n, mix=None):
    """The gauge's snapshot as StationInt makes it: log L at 33 Lobatto nodes of the prior interval, and the shifts'
    best totals."""
    xn = INT.cheb_level(33)[0]
    c, L = 0.0, INT.EPS_PRIOR_SPAN * SIG_EPS
    X = fg * np.exp(c + L * xn)[:, None] * x[None, :]
    T = Dz.arrival_index(X)
    taus = Dz.tau_support(P, float(x.size))
    po: dict = {}
    mx = None if mix is None else (np.asarray(mix[0]), np.tile(np.log(np.asarray(mix[1])), (lags.shape[0], 1)))
    inc = Dz.station_loglik(X, T, P, lags, np.ones(1), u, sig_n, taus, Dz.tau_logpmf(P, T, taus),
                            prune_nats=INT.KF_PRUNE, pairs_out=po, mix=mx)
    tt = np.full(taus.size, -np.inf)
    np.maximum.at(tt, po["ss"], po["tot"])
    ok = np.isfinite(tt)
    return {"c": c, "L": L, "f": inc.sum(axis=1), "taus": taus[ok], "tau_tot": tt[ok]}


@pytest.mark.parametrize("case,totals", [(0, True), (1, True), (0, False), (1, False)])
def test_zone_predictive_against_brute_force(case, totals):
    """Amendment 1's pre-registered test, reduced in size (the 10^5-draw run is in docs/v2/oracle.md): P(H2 >= 0.3 m),
    P(Z >= 1 m), P(Z >= 3 m) and P(T_end within 90 min) of the zone outcome, from the world's own draw / apply (the
    brute force, importance-weighted by the gauge data), against the oracle's prior draws (no data) and its
    conditional draws (data to a few minutes after the arrival). ``totals`` False: the snapshot carries no shift
    totals (v2-oracle-0.7 off a mark), so every shift of the support is screened by its exact likelihood."""
    K, (T0, AMP, PER), fg = 1000, ((60, 0.45, 18.0), (80, 1.1, 25.0))[case], 1.2
    x = wave(K, T0, AMP, PER)
    eta = 60.0 * T0
    _, k1 = ZI.zone_window(eta)
    rng = np.random.default_rng(11 + case)
    N = 40_000
    Y = np.empty((N, K))
    for i in range(N):
        Y[i] = fg * math.exp(SIG_EPS * rng.standard_normal()) * Dz.apply(x, Dz.draw(rng, x, P))
    ow = _outcomes(Y[:, :k1 + 1], 0, eta, T0)
    # no data: the oracle's prior draws
    S, _ = ZI.prior_series(np.random.SeedSequence([5, case]), x, P, 20000, fg, SIG_EPS, k_range=(0, k1))
    op = _outcomes(S, 0, eta, T0)
    pw, pp = ow.mean(0), op.mean(0)
    se = np.sqrt(pw * (1 - pw) / N + pp * (1 - pp) / 20000)
    assert np.all(np.abs(pp - pw) <= 4.0 * se + 1e-4)
    # data: the first minutes of a held-out world draw with white noise
    sig_n = (0.15, 0.25)[case]
    obs = fg * math.exp(SIG_EPS * rng.standard_normal()) * Dz.apply(x, Dz.draw(rng, x, P)) + \
        sig_n * rng.standard_normal(K)
    t_obs = T0 + 4
    ks = np.arange(0, t_obs + 1)
    lags = ks[:, None]
    u = obs[ks]
    lw = -0.5 * (((u[None, :] - Y[:, ks]) / sig_n) ** 2).sum(axis=1)
    w = np.exp(lw - lw.max())
    w /= w.sum()
    assert 1.0 / float((w * w).sum()) > 2000                     # the brute force is still reliable
    pb = (w[:, None] * ow).sum(0)
    seb = np.sqrt(((w[:, None] ** 2) * (ow - pb[None, :]) ** 2).sum(0))
    snap = _snapshot(x, fg, lags, u, sig_n)
    if not totals:
        snap = {k: v for k, v in snap.items() if k in ("c", "L", "f")}
    reps = []
    for rep in range(24):
        eng = _engine(x, eta, fg, lags, u, sig_n, 100 * case + rep)
        Sc, ka, lab, lw = eng._cond_series(0, 0, int(t_obs), snap, 256)
        assert Sc.shape[0] == 256 and lab.size == 256 and lw is None
        reps.append(_outcomes(Sc[:, :k1 - ka + 1], ka, eta, T0).mean(0))
    reps = np.array(reps)
    pc = reps.mean(0)
    sec = reps.std(0, ddof=1) / math.sqrt(len(reps))
    assert np.all(np.abs(pc - pb) <= 4.0 * np.sqrt(seb ** 2 + sec ** 2) + 1e-3)


MIX = ([1.0, 4.0, 30.0], [0.9, 0.08, 0.02])


@pytest.mark.parametrize("case,totals,mode", [(0, True, "is"), (1, False, "is"), (0, True, "var"), (1, False, "var"),
                                              (0, True, "gibbs"), (1, False, "gibbs")])
def test_zone_predictive_with_the_noise_mixture_against_brute_force(case, totals, mode, monkeypatch):
    """v2-oracle-0.8: as the test above with the gauge noise a Gaussian scale mixture (MIX) and two outliers in the
    data (one before the signal, one in the wave): the brute force weights the world's draws by the mixture
    likelihood; the oracle's conditional draws come from the Gaussian conditional with the EM sds
    (``ZoneEngine._cond_series``), its snapshot from the assumed-density filter. "is": they carry importance
    weights against the mixture (MIX_IS, exact); "var" (0.8): equal weights, the variational approximation, held here
    to the same tolerance; "gibbs" (MIX_GIBBS): a Gibbs chain per eps stratum over the scale indicators, the shift and
    the latent (exact given eps in the limit)."""
    monkeypatch.setattr(INT, "MIX_IS", mode == "is")
    monkeypatch.setattr(INT, "MIX_GIBBS", mode == "gibbs")
    lam, wm = np.asarray(MIX[0]), np.asarray(MIX[1])
    K, (T0, AMP, PER), fg = 1000, ((60, 0.45, 18.0), (80, 1.1, 25.0))[case], 1.2
    x = wave(K, T0, AMP, PER)
    eta = 60.0 * T0
    _, k1 = ZI.zone_window(eta)
    rng = np.random.default_rng(31 + case)
    N = 40_000
    Y = np.empty((N, K))
    for i in range(N):
        Y[i] = fg * math.exp(SIG_EPS * rng.standard_normal()) * Dz.apply(x, Dz.draw(rng, x, P))
    ow = _outcomes(Y[:, :k1 + 1], 0, eta, T0)
    sig_n = (0.15, 0.25)[case]
    obs = fg * math.exp(SIG_EPS * rng.standard_normal()) * Dz.apply(x, Dz.draw(rng, x, P)) + \
        sig_n * rng.standard_normal(K)
    t_obs = T0 + 4
    obs[T0 - 10] += 12.0 * sig_n                              # an outlier before the signal
    obs[T0 + 2] -= 9.0 * sig_n                                # and one in the wave
    ks = np.arange(0, t_obs + 1)
    lags = ks[:, None]
    u = obs[ks]
    r = u[None, :] - Y[:, ks]
    lw = INT.mix_loglik(r, np.full(r.shape, sig_n), lam, np.log(wm)).sum(axis=1)
    w = np.exp(lw - lw.max())
    w /= w.sum()
    assert 1.0 / float((w * w).sum()) > 1500
    pb = (w[:, None] * ow).sum(0)
    seb = np.sqrt(((w[:, None] ** 2) * (ow - pb[None, :]) ** 2).sum(0))
    snap = _snapshot(x, fg, lags, u, sig_n, MIX)
    if not totals:
        snap = {k: v for k, v in snap.items() if k in ("c", "L", "f")}
    reps, ess = [], []
    for rep in range(24):
        eng = _engine(x, eta, fg, lags, u, sig_n, 300 * case + rep, MIX)
        Sc, ka, lab, lwc = eng._cond_series(0, 0, int(t_obs), snap, 256)
        assert Sc.shape[0] == 256 and lab.size == 256
        if mode != "is":
            assert lwc is None
            lwc = np.zeros(256)
        assert lwc.shape == (256,)
        wc = np.exp(lwc - lwc.max())
        wc /= wc.sum()
        ess.append(1.0 / float((wc * wc).sum()))
        reps.append((wc[:, None] * _outcomes(Sc[:, :k1 - ka + 1], ka, eta, T0)).sum(0))
    assert eng.stats["mix_reweights"] >= 1                     # the outliers were flagged
    assert (eng.stats["gibbs_sweeps"] > 0) == (mode == "gibbs")
    assert np.median(ess) > 64                                 # the proposal is not degenerate
    reps = np.array(reps)
    pc = reps.mean(0)
    sec = reps.std(0, ddof=1) / math.sqrt(len(reps))
    assert np.all(np.abs(pc - pb) <= 4.0 * np.sqrt(seb ** 2 + sec ** 2) + 2e-3)


# ------------------------------------------------------------------ draw sets settle only when nothing can move

def test_draw_sets_settle_only_after_the_window_for_conditional_draws():
    fl = np.full(8, 1, np.uint8)                 # every draw reaches the lowest threshold
    tz = np.full(8, 100, np.int64)
    te = np.tile(np.array([200, ZI.NO_TIME, ZI.NO_TIME]), (8, 1))
    S = np.zeros((8, 10))
    prior = INT.DrawSet("prior", -1, fl, tz, te, S, 0, 0, 500)
    cond = INT.DrawSet("cond", 50, fl, tz, te, S, 0, 3, 500, np.zeros(8, np.int64))
    assert not prior.settled(1000.0)             # a conditional draw may reach what no prior draw does
    assert not cond.settled(400.0)               # the window (to lattice minute 500) is still open
    assert cond.settled(501.0)
    none = INT.DrawSet("cond", 50, np.zeros(8, np.uint8), tz, te, S, 0, 3, 500, np.zeros(8, np.int64))
    assert not none.settled(499.0) and none.settled(501.0)
    mixed = fl.copy()
    mixed[0] = 3
    assert not INT.DrawSet("cond", 50, mixed, tz, te, S, 0, 3, 500).settled(600.0)


# ------------------------------------------------------------------ v2-oracle-0.7: refreshes at any minute

def test_oracle_version_labels():
    assert INT.oracle_version(True, True, True) == INT.VERSION == "v2-oracle-0.9.3"
    with pytest.raises(ValueError):
        INT.oracle_version(True, False, True)
    assert INT.oracle_version(True, True) == INT.VERSION_NO_MIX == "v2-oracle-0.9.3-no-mix"
    assert INT.oracle_version(True, False) == INT.VERSION_MARKS == "v2-oracle-0.9.3-marks"
    assert INT.oracle_version(False, False) == INT.VERSION_NO_TE == "v2-oracle-0.9.3-no-te"
    with pytest.raises(ValueError):
        INT.oracle_version(False, True)
    # the default run is 0.8.2 (0.8's model)
    assert INT.oracle_version(INT.DART_TE, INT.REFRESH_ANY, INT.GAUGE_MIX) == INT.VERSION
    assert INT.zone_draws() == INT.ZONE_DRAWS_0_8


@pytest.mark.parametrize("gibbs,is_,mode", [(True, False, "gibbs"), (False, True, "is"), (False, False, "variational")])
def test_oracle_version_names_other_zone_draws(gibbs, is_, mode, monkeypatch):
    """A run whose conditional draws are not the release's carries their mode in the label (and only with the
    mixture: the Gaussian variants have no such draws)."""
    monkeypatch.setattr(INT, "MIX_GIBBS", gibbs)
    monkeypatch.setattr(INT, "MIX_IS", is_)
    assert INT.zone_draws() == mode
    want = INT.VERSION if mode == INT.ZONE_DRAWS_0_8 else f"{INT.VERSION}-{INT.ZONE_DRAWS_TAG[mode]}"
    assert INT.oracle_version(True, True, True) == want
    assert INT.oracle_version(True, True) == INT.VERSION_NO_MIX


def _gauge_seq(rng, n_in: int, K: int, sig: float = 0.05):
    k = np.sort(rng.choice(np.arange(5, K), size=n_in, replace=False))
    lags = np.stack([k, k - 1], axis=1)
    return {"lags_k": lags, "coef": np.tile([1.0, -0.4], (n_in, 1)), "u": rng.normal(0, 0.2, n_in),
            "sigma": np.full(n_in, sig)}


def test_running_ess_equals_the_tables_weights():
    """DrawSet.ess_at (the 0.7 check at every minute, a running sum) is the ESS of weights_at (the tables' weights)
    at every minute, for a prior set (from innovation 0) and a conditional one (from its own), and leaves the
    tables' state alone."""
    rng = np.random.default_rng(7)
    K, M = 400, 64
    seq = _gauge_seq(rng, 300, K)
    fl = np.zeros(M, np.uint8)
    tz = np.zeros(M, np.int64)
    te = np.zeros((M, 3), np.int64)
    for kind, i0, ka in (("prior", 0, 0), ("cond", 120, 30)):
        S = rng.normal(0, 0.2, (M, K - ka - 50))                  # innovations past hi are left out of both
        ds = INT.DrawSet(kind, -1 if kind == "prior" else 100, fl, tz, te, S, ka, i0, 200)
        for li in (i0 - 1, i0, i0 + 3, i0 + 3, i0 + 40, 299):
            w = ds.weights_at(seq, np.array([max(li, i0 - 1)]))[:, 0]
            assert abs(ds.ess_at(seq, max(li, i0 - 1)) - 1.0 / float((w * w).sum())) < 1e-9 * M
        assert ds.i_done == i0 and np.all(ds.logw == 0.0)


def test_closed_segment_keeps_its_weights_and_drops_its_series():
    rng = np.random.default_rng(8)
    K, M = 300, 32
    seq = _gauge_seq(rng, 200, K)
    eng = object.__new__(INT.ZoneEngine)
    eng.seq = {0: seq}
    eng.m = {0: np.sort(rng.choice(np.arange(10, 280), size=200))}   # the column each innovation becomes visible
    S = rng.normal(0, 0.2, (M, K))
    ds = INT.DrawSet("prior", -1, np.zeros(M, np.uint8), np.zeros(M, np.int64), np.zeros((M, 3), np.int64), S, 0, 0,
                     200)
    li = np.searchsorted(eng.m[0], np.arange(40, 90), side="right") - 1
    want = ds.weights_at(seq, np.maximum(li, -1))
    seg = [40, 90, ds, None]
    eng._close(0, seg)
    assert np.array_equal(seg[3], want) and seg[3].shape == (M, 50)
    assert ds.S is None


# ------------------------------------------------------------------ the generator's despiker

def test_vectorised_despike_equals_published():
    import v2_generate_season as G

    rng = np.random.default_rng(4)
    for n in (1, 2, 5, 200, 1500):
        x = np.cumsum(rng.normal(0, 0.003, n)) + 0.2 * np.sin(np.arange(n) / 30.0)
        k = rng.random(n) < 0.04
        x[k] += rng.choice([-1.0, 1.0], int(k.sum())) * rng.uniform(0.05, 1.0, int(k.sum()))
        x[rng.random(n) < 0.03] = np.nan
        a = G.despike(x)
        b = published.despike(x)
        assert np.array_equal(a, b, equal_nan=True)


# ------------------------------------------------------------------ the source posterior's record

def test_source_top_records_the_heaviest_row_at_the_gate_minutes():
    """(v2-oracle-0.9.3 record) source_top: at each record minute on the stage's columns, the heaviest row of the
    source posterior and its weight (ties to the first row in U's order); minutes off the stage are absent."""
    grid_min = np.arange(3.0, 1441.0)                       # the episode grid from 3 min, one column a minute
    U = np.array([7, 2, 40, 11])
    c0 = int(np.flatnonzero(grid_min == 10)[0])              # the stage covers minutes 10 .. 59
    W = np.full((U.size, 50), 0.25)                          # a tie at every minute
    W[:, 20 - 10] = [0.1, 0.6, 0.2, 0.1]
    W[:, 45 - 10] = [0.0, 0.0, 0.01, 0.99]
    got = INT.source_top(U, W, grid_min, c0)
    assert sorted(got) == [10, 15, 20, 30, 45]               # the gate minutes in 10 .. 59 (5 and 60 are off it)
    assert got[20] == (2, 0.6) and got[45] == (11, 0.99)
    assert got[10] == got[15] == got[30] == (7, 0.25)        # ties: the first row
    assert INT.SOURCE_TOP_MIN[-1] == 1439 and set(INT.SOURCE_TOP_MIN[:-1]) == set(INT.O.SBC_CHECK_MIN)
    last = INT.source_top(U, np.eye(4)[:, [1]], grid_min, int(np.flatnonzero(grid_min == 1439)[0]))
    assert last == {1439: (2, 1.0)}
    assert INT.source_top(U[:0], W[:0], grid_min, c0) == {}
