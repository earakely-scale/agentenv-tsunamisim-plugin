"""The Tier-1 oracle with the zone residual integrated (v2-oracle-0.8: 0.7 with the gauge innovations a Gaussian scale
mixture; 0.7: 0.6 with the conditional zone draws refreshed at any minute; 0.6: 0.5 plus the DART tide error;
docs/v2/oracle.md, "Amendment 1", "v2-oracle-0.6", "Realised against expected cost under amendment 1" and
"v2-oracle-0.8").

The source is a catalogue row (exact enumeration over the first N rows, staged with the 50-nat pruning of
``oracle.run_episode_nested``). The zone-level randomness is not carried by the row: every gauge's site term eps ~
N(0, sigma_eps^2) truncated to +-8 sigma_eps (v2-season-12 and v2-oracle-0.9.3; ``prior.SITE_TRUNC_SD``) and every
station's discrepancy are drawn per episode by the generator, and this oracle integrates them.

Likelihood of a row:

- ComCat with the final-solution layer, and the DARTs through the discrepancy Kalman filter, as ``oracle.py``.
- Every gauge (the 46 zone gauges included) through the same filter with its eps integrated:
  log int N(eps; 0, sigma_eps^2) L(data | row, eps) d eps, the filter giving log L at fixed eps on nested
  Chebyshev-Lobatto levels (3, 5, 9, ..., 129 nodes) of an interval per row (``eps_interval``, around the previous
  stage's posterior). log L is interpolated locally (degree 5 through the nearest nodes). The interpolant times the
  prior is integrated on a uniform fine grid, or, at a minute whose posterior that grid does not resolve, on a zoomed
  window around it. ``eps_step`` widens, refines or narrows a row's interval until, at every minute of the stage, the
  interpolation error (this level against the previous, nested one) and the grid's own error are below EPS_TOL nats
  and the posterior is negligible at the ends (within +-EPS_MAX_SPAN prior sd). The pre-registered Gauss-Hermite rule
  (8 nodes, checked against 32) failed its own check: once a gauge has seen its wave the posterior of eps is far
  narrower than the prior, and GH-8 on the prior was off by up to 22 nats; the global Chebyshev interpolant of
  v2-oracle-0.4 failed on the first catconv episodes (docs/v2/oracle.md, "Amendment 1: implementation notes").
- (v2-oracle-0.9; docs/v2/oracle.md, "The confident wrong row: the cause", "The eps integral made exact") The
  filter's 50-nat pruning of shifts is shared by all of a row's eps nodes: a shift is dropped for all of them at
  once, only when it is 50 nats behind at every one, and a row's nodes are always filtered together, from the origin
  (a new level or interval refilters the whole row). log L(eps) is then a sum of exp-smooth terms over one set of
  shifts: smooth in eps, and at most the unpruned log L. Up to 0.8.2 each (row, node) pruned its own shifts, which
  put jumps of up to 1.5e6 nats in log L(eps) when a gauge saw a metre-scale wave in millimetre noise; the
  interpolant overshot them into a spike above the row's peak, the refinement ended "tail_over", and the spike's
  integral was kept as exact (the scratch episodes' confident wrong rows). Now a row whose interpolant does not
  converge ("tail_over", "quad_over", or still changing after 16 rounds) is integrated without any interpolant
  (``direct_quadrature``: log L filtered at the quadrature points themselves), and an exact interpolated term above
  its node bound raises.
- (v2-oracle-0.9.1; docs/v2/oracle.md, "v2-oracle-0.9.1: the interpolant accepted only where it resolves the
  posterior") The nested error estimate can be far too small where the nodes are far apart for the posterior (the
  0.9 pilot: 9 nodes on a 24-sd interval, the estimate 0.475 nats, the integral 4.6 nats off). An interpolant is
  now accepted only where, at every minute of the stage, the node interval holding the posterior mean is at most
  RES_RATIO of the likelihood's own sd there (``resolved``); otherwise the row is refined, narrowed or integrated
  directly ("res_over"). This holds in both passes (EPS_TOL_LOOSE and EPS_TOL). An interpolated term above its
  node bound (after ``peak_bound``) is integrated directly ("bound_over", counted per station and episode); a
  direct integral above the bound of its own points raises.
- (v2-oracle-0.9.2; docs/v2/oracle.md, "v2-oracle-0.9.2: no loose tier") The loose tier is dropped: every wanted
  row is integrated to EPS_TOL (EPS_TOL_LOOSE = EPS_TOL). A row left at the loose tolerance rested on an estimated
  error, not a proven bound; at EPS_TOL it rests on the same rule as every other term. The two passes stay as they
  were (the second re-checks the rows within TIER_NATS + TIER_MARGIN of a best, already at EPS_TOL).
- (v2-oracle-0.9.3; docs/v2/oracle.md, "v2-oracle-0.9.3") The eps integral is over the prior's support, +-8 prior
  sd, with the truncated prior's normaliser (``_lc``, ``log_mass``); the world draws from the same law. A row's
  domain (its interpolant's interval or its direct points) is integrated as before; the rest of the support is
  scanned (``scan_points``: spacing geometric outward from each end of the domain, from the row's smallest
  posterior sd over the stage up to SCAN_MAX_STEP prior sd, each point filtered from the origin with its own
  shifts). A region that could carry more than SCAN_FRAC x EPS_TOL of the row's integral (``scan_flags``: a
  segment's larger end value times its width, a local maximum or a value still rising at the support's end) joins
  the domain: the hull is integrated by local refinement (``_direct_local``) and the rest scanned again; a row still
  flagged after SCAN_ROUNDS joins raises. Where 0.9.2's ``direct_quadrature`` raised for its point cap, local
  refinement goes on from its last points. The scan is a tested rule, not a bound: a mode narrower than the scan's
  spacing far from the domain can fall between its points; a proven bound of the outside (``discrepancy`` vbound /
  whiten, Gaussian innovations) is checked offline on a sample of runs.

Zone outcomes (``ZoneEngine``): for row r and zone z the oracle needs the predictive of the zone's outcome given r
and the zone gauge's visible data. It is Monte Carlo over the zone residual (eps_z, the shift, the block
coefficients and the additive residual), the draws' outcomes computed by ``zoneint.truth_batch``:

- before the row's signal can reach the gauge: the catalogue's packed prior draws (M0 = 32; ``zoneint.ZonePrior``),
  topped up to M1 = 256 with fresh prior draws for rows holding at least 1% of the posterior;
- after that, for the rows that together hold the top 1 - 1e-4 of the posterior (the DYN_MAX_ROWS heaviest per
  zone; the rest by a sample of TAIL_DRAWS rows drawn in proportion to weight, an unbiased estimate whose variance is
  in p_se): the prior draws importance-weighted by the gauge's data, and at every REFRESH_MIN-
  minute mark conditional draws for the rows holding REFRESH_MASS of the zone's weight (at most REFRESH_MAX_ROWS,
  sharing COND_BUDGET draws by weight): eps stratified over its posterior at the mark (the row's interpolant), the
  shift from its exact posterior given eps, the Gaussian latent from its exact conditional
  (``zoneint.GaugeLatent``); between marks the draws are importance-weighted by the gauge's new data given each draw
  (exact importance sampling on the extended space). A set is redrawn only while its ESS is below ESS_REFRESH of its
  draws and it is not settled (``DrawSet.settled``). In 0.6 that is checked at the marks only; once a zone gauge
  records the wave, one minute of its data can collapse a set's weights to one draw, and the tables between the marks
  are then 0 or 1 (the Bayes action's realised cost was 3.3 times its expected cost on m2r1). v2-oracle-0.7
  (``refresh_any``) checks the same rows at every minute and redraws any set (prior or conditional) whose ESS there
  has fallen below ESS_REFRESH of its draws, from its conditional given the data visible at that minute.

Gauge noise (``gauge_mix``, v2-oracle-0.8). Up to 0.7 a gauge's innovations are Gaussian with the AR(2) fit's sd. The
real days after the origin have heavy tails (steps, blocks, a wider core) that the zone engine took for the wave. In
0.8 each innovation is a Gaussian scale mixture sum_c w_c N(0, (lam_c sigma)^2): sigma is the core sd of a robust
(EM) AR fit to the 24 h before the origin, and the weights after the origin depend on the gauge, the record's class
(its fraction of in-sample innovations beyond 5 core sd) and the lead band (``oracle.gauge_mix_params``, fitted by
``scripts/v2_fit_gauge_mix.py``). The station filter collapses the mixture to a Gaussian after each innovation
(assumed-density filtering, ``discrepancy.station_loglik``); a draw set's likelihood uses the mixture density of the
draw's residual. A conditional refresh draws the latent from a Gaussian proposal whose innovation sd is inflated where
the data's residual is outlying (EM responsibilities at the mode, a variational posterior), with equal weights. The
exact alternative, importance weights against the mixture (MIX_IS), collapses over a day of innovations. MIX_GIBBS
draws them instead from a Gibbs chain over the scale indicators, the shift (a Metropolis-Hastings step) and the latent,
exact given eps in the limit of the chain.

numpy/scipy only.
"""

from __future__ import annotations

import math
import time

import numpy as np
from scipy.special import log_ndtr

from . import discrepancy as Dz
from . import oracle as O
from . import prior as PR

# v2-oracle-0.8 (set at the merge of the generator's round 2): 0.7 with the gauge noise mixture, on the likelihood of
# the red team's round 2 (docs/v2/oracle.md, "The seismic transient", "Native quantum at gauges": a DART's seismic
# transient enters exactly, gauges on a native lattice are dithered by the generator). Each variant below is the one
# above it less one change; none of them is 0.5, 0.6 or 0.7, which predate round 2.
# v2-oracle-0.8.1 (docs/v2/oracle.md, "Option A"): 0.8's model; the station filter's 50-nat pruning anchored to the
# station's own innovation index (discrepancy.station_loglik), and the gauge noise models read from the episode's
# hidden data where the generator stored them (gauge_fits). The variants carry the same two changes.
# v2-oracle-0.8.2 (docs/v2/oracle.md, "The Gaussian law"): a stored model may carry the Gaussian law (no mixture
# after the origin) and the start state its draw began from ("lags", read at the p samples before the origin in
# place of the file's values, oracle.gauge_stream). A model without them is read as by 0.8.1.
# v2-oracle-0.9 (docs/v2/oracle.md, "The eps integral made exact"): 0.8.2's model; a gauge row's eps nodes share one
# set of shifts (discrepancy.station_loglik's prune_group: all of a row's nodes filtered in one call, a new level
# or interval from the origin), a row whose interpolant does not converge integrated directly (direct_quadrature),
# an exact term above its node bound an error, and the widest interval +-30 prior sd. The variants carry the same.
# v2-oracle-0.9.1 (docs/v2/oracle.md, "v2-oracle-0.9.1"): 0.9 with the resolution rule (RES_RATIO, both passes) and
# a term above its node bound integrated directly ("bound_over"). The variants carry the same.
# v2-oracle-0.9.2 (docs/v2/oracle.md, "v2-oracle-0.9.2"): no loose tier (EPS_TOL_LOOSE = EPS_TOL).
# v2-oracle-0.9.3 (docs/v2/oracle.md, "v2-oracle-0.9.3"): the eps prior truncated to +-8 sd as in the world
# (v2-season-12), the support outside a row's domain scanned and joined where it could matter (_outside), and where
# 0.9.2's direct_quadrature raised for its point cap, local refinement (_direct_local) from its last points. A term
# changes from 0.9.2's where a region joined, where a raise is gone, by the truncated normaliser (1e-15 nats), and,
# within EPS_TOL, through a new row's first interval (the support, +-8 sd; 0.9.2: +-6 sd), which moves its nodes.
# Its results also record meta ``source_top`` (``source_top``: the heaviest row at the gate's minutes), a record only
# that no table reads (added 2026-12-28 for the relabel's count of minutes settled on a wrong row; label unchanged).
VERSION = "v2-oracle-0.9.3"
VERSION_NO_MIX = "v2-oracle-0.9.3-no-mix"   # run_episode with gauge_mix=False (0.7's model with round 2)
VERSION_MARKS = "v2-oracle-0.9.3-marks"     # and refresh_any=False (0.6 with round 2; round 2's v2-oracle-rt1)
VERSION_NO_TE = "v2-oracle-0.9.3-no-te"     # and dart_te=False (0.5 with round 2; round 2's v2-oracle-rt1-no-te)
EPS_TOL = 0.005               # nats: the Chebyshev tail allowed in log L(eps) at any minute of a stage
EPS_LEVELS = (3, 5, 9, 17, 33, 65, 129)
NEW_LEVEL = 3                 # a row new to a gauge starts with 3 nodes on the prior interval
REGRID_LEVEL = 9              # a narrowed interval starts with 9 nodes
EPS_MAX_SPAN = PR.SITE_TRUNC_SD   # the support: eps's prior is N(0, sigma^2) truncated to +-8 prior sd, in the world
                              # and here (v2-oracle-0.9.3, prior.SITE_TRUNC_SD; docs/v2/oracle.md, "The site term's
                              # truncated prior"); 0.9 to 0.9.2: the widest interval +-30 sd, up to 0.8.2 +-10 sd
EPS_PRIOR_SPAN = PR.SITE_TRUNC_SD   # a new row's first interval: the whole support (0.9.3; up to 0.9.2 +-6 sd)
EPS_POST_SPAN = 7.0           # later intervals: +-7 posterior sd around the posterior mean
EPS_EDGE_NATS = 15.0          # the log integrand at either end of the interval must be this far below its peak
FINE_G = 129                  # fine grid of the eps integral (uniform, trapezoid: for a posterior sd above 1.2 grid
                              # steps, 0.04 on the prior interval, its relative error is below exp(-2 pi^2 / 1.44))
LOCAL_K = 6                   # the interpolant of log L(eps): local, through the 6 nearest nodes (degree 5)
ZOOM_G = 129                  # a minute whose posterior the fine grid does not resolve (fewer than ZOOM_MIN_U grid
ZOOM_MIN_U = 16               # points within ZOOM_DROP nats of the peak, the grid's own error above ZOOM_TRIGGER
ZOOM_TRIGGER = 0.1            # EPS_TOL, or the integrand within EPS_EDGE_NATS of the peak at an end of the interval,
ZOOM_DROP = 40.0              # i.e. cut off at the cap) is integrated by Simpson's rule on ZOOM_G points of a window
                              # shrunk around the peak until
ZOOM_MIN_PTS = 64             # ZOOM_MIN_PTS of them are within ZOOM_DROP nats of it (at most ZOOM_PASSES times)
ZOOM_PASSES = 8
ZOOM_CHUNK = 8192             # (row, minute) pairs per zoom call (memory)
INTEGRATE_CELLS = 4_000_000   # fine-grid cells (rows x points x minutes) per eps_integral call (memory: its arrays
                              # are this size; 2e7 until v2-catconv-2 held about 1 GB at once). Any size gives the
                              # same values row by row, up to the BLAS's rounding (it can depend on a product's shape)
KF_PRUNE = 50.0               # shift pairs this far below their pseudo-row's best are dropped (discrepancy.py); at a
                              # gauge (v2-oracle-0.9) a shift is dropped for all of a row's eps nodes at once, once it
                              # is this far behind at every one of them
DIRECT_G = 129                # a row whose interpolant does not converge (v2-oracle-0.9, direct_quadrature): log L
DIRECT_WIN = 64               # filtered at DIRECT_G uniform points of its interval, then a dyadic grid of at least
DIRECT_ROUNDS = 12            # DIRECT_WIN - 1 steps across each minute's window that holds fewer than ZOOM_MIN_U
DIRECT_MAX_POINTS = 4096      # points (else its intervals halved); every round refilters all of the row's points in
                              # one call; done when two successive point sets agree to the tolerance at every minute
                              # (trapezoid rule)
DIRECT_LOCAL_ROUNDS = 16      # (v2-oracle-0.9.3) where 0.9.2 raised for DIRECT_MAX_POINTS: local refinement
DIRECT_LOCAL_MAX_POINTS = 65536   # (_direct_local) for at most this many more rounds and points, else it raises
SCAN_GROWTH = 2.0             # (v2-oracle-0.9.3) the scan outside a wanted row's domain (scan_points): spacing from
SCAN_MAX_STEP = 0.5           # the domain's edge outward, starting at the row's smallest posterior sd over the stage
SCAN_MIN_STEP = 1e-6          # and growing by SCAN_GROWTH up to SCAN_MAX_STEP prior sd (at least SCAN_MIN_STEP sd)
SCAN_FRAC = 0.1               # a scanned region that could carry more than SCAN_FRAC x the tolerance of the row's
SCAN_ROUNDS = 4               # integral joins its domain (local refinement); still more after SCAN_ROUNDS: raise
BOUND_TOL = 0.01              # nats: an interpolated term above its bound (peak_bound: the node values and log L
                              # filtered at the interpolant's peaks) by more than this plus its tolerance is integrated
                              # directly (v2-oracle-0.9.1; an error in 0.9), and a direct one above its own bound raises
RES_RATIO = 0.5               # (v2-oracle-0.9.1) an interpolant is accepted only where its nodes resolve the posterior:
                              # at every minute, the node interval holding the posterior mean is at most RES_RATIO of
                              # the likelihood's own sd there, (1 / sd_post^2 - 1 / sigma^2)^(-1/2) (the prior is exact,
                              # not interpolated: a flat log L needs no nodes); two nodes per sd
REGRID_FACTOR = 2.0           # a row's interval is narrowed at a stage's start once it is this many times wider than
                              # EPS_POST_SPAN posterior sd (and it uses 17 or more nodes)
REFRESH_MIN = 15              # conditional zone draws are refreshed at these marks (minutes on the episode grid)
REFRESH_ANY = True            # v2-oracle-0.7: and at any other minute at which a set's ESS has fallen below
                              # ESS_REFRESH of its draws (docs/v2/oracle.md, "Realised against expected cost under
                              # amendment 1"); False: 0.6, the marks only
GAUGE_MIX = True              # v2-oracle-0.8: the gauge innovations a Gaussian scale mixture (oracle.gauge_mix_params;
                              # docs/v2/oracle.md, "v2-oracle-0.8"); False: Gaussian (0.8-no-mix)
MIX_FLAG = 1e-3               # a conditional refresh's proposal inflates an innovation's sd where the expected
                              # precision factor of its residual is below 1 - MIX_FLAG
MIX_EM_ITERS = 2              # EM passes of the proposal's responsibilities (at the shift and scale of the mode)
MIX_IS = False                # True: a conditional refresh's draws carry importance weights against the mixture (exact,
                              # but over a day of innovations the weights collapse to one draw: the first 0.8 run on
                              # m2r1 had sets born with ESS 1 of 256 in every episode, and the optimiser's curse came
                              # back); False (0.8): equal weights, the draws from the Gaussian conditional with the EM
                              # sds (docs/v2/oracle.md, "v2-oracle-0.8")
MIX_GIBBS = False             # True: a conditional refresh's draws come from a Gibbs chain per eps stratum over the
                              # mixture's scale indicators, the shift (a Metropolis-Hastings step) and the latent (exact
                              # given eps in the limit; the reference for the variational draws, docs/v2/oracle.md,
                              # "v2-oracle-0.8")
MIX_GIBBS_BURN = 3            # its burn-in sweeps per stratum (each later sweep gives one draw)
ZONE_DRAWS_0_8 = "variational"  # the conditional draws v2-oracle-0.8 is released with (zone_draws()); a run with
                              # MIX_GIBBS / MIX_IS set otherwise gets the label VERSION + "-" + ZONE_DRAWS_TAG[mode]
ZONE_DRAWS_TAG = {"variational": "var", "gibbs": "gibbs", "is": "is"}


# ============================================================================ eps quadrature

def _lc(sigma: float) -> float:
    """log of the truncated prior's normaliser: its density on the support is N(eps; 0, sigma^2) / (1 - 2 Phi(-8)),
    so log N(eps) + _lc - (-eps^2 / (2 sigma^2)) (v2-oracle-0.9.3; the mass term is -1.2e-15, carried for the
    record)."""
    return -math.log(math.sqrt(2.0 * math.pi) * sigma) - PR.SITE_LOG_MASS


def log_mass(a, b, sigma: float) -> np.ndarray:
    """log of the truncated prior's mass on [a, b] (clipped to the support +-EPS_MAX_SPAN sigma; -inf if empty),
    from the tails nearest the interval (no cancellation)."""
    K = EPS_MAX_SPAN
    za = np.maximum(np.asarray(a, np.float64) / sigma, -K)
    zb = np.minimum(np.asarray(b, np.float64) / sigma, K)
    za, zb = np.broadcast_arrays(za, zb)
    out = np.full(za.shape, -np.inf)
    ok = zb > za
    with np.errstate(divide="ignore", invalid="ignore"):
        up = ok & (za >= 0.0)                       # both in the upper half: upper tails
        lo_ = ok & (zb <= 0.0)                      # both in the lower half: lower tails
        mid = ok & ~up & ~lo_
        la, lb_ = log_ndtr(-za), log_ndtr(-zb)
        out = np.where(up, la + np.log1p(-np.exp(np.minimum(lb_ - la, 0.0))), out)
        la2, lb2 = log_ndtr(zb), log_ndtr(za)
        out = np.where(lo_, la2 + np.log1p(-np.exp(np.minimum(lb2 - la2, 0.0))), out)
        out = np.where(mid, np.log1p(-(np.exp(log_ndtr(za)) + np.exp(log_ndtr(-zb)))), out)
    return out - PR.SITE_LOG_MASS


def log_mass_outside(lo, hi, sigma: float) -> np.ndarray:
    """log of the truncated prior's mass outside [lo, hi] (within the support)."""
    K = EPS_MAX_SPAN * sigma
    return np.logaddexp(log_mass(-K, lo, sigma), log_mass(hi, K, sigma))


_CC: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
_LOC: dict[int, np.ndarray] = {}


def cheb_level(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chebyshev-Lobatto nodes x_j = cos(pi j / (n - 1)) (from +1 to -1), the map E [FINE_G, n] from node values to
    the global Chebyshev interpolant on the fine grid (uniform on [-1, 1]), and the rows [2, n] giving the last two
    Chebyshev coefficients (the tail estimate of the levels with at most LOCAL_K nodes)."""
    if n not in _CC:
        j = np.arange(n)
        x = np.cos(np.pi * j / (n - 1))
        C = (2.0 / (n - 1)) * np.cos(np.pi * np.outer(j, j) / (n - 1))
        C[:, 0] *= 0.5
        C[:, -1] *= 0.5
        xg = np.linspace(-1.0, 1.0, FINE_G)
        Tg = np.cos(np.outer(np.arccos(np.clip(xg, -1.0, 1.0)), j))
        Tg[:, 0] *= 0.5
        Tg[:, -1] *= 0.5
        _CC[n] = (x, Tg @ C, C[-2:].copy())
    return _CC[n]


def level_index(n: int, n_next: int) -> np.ndarray:
    """Positions of level n's nodes among level n_next's (nested: n_next - 1 = 2 (n - 1))."""
    return np.arange(0, n_next, (n_next - 1) // (n - 1))


def local_weights(n: int, xq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The local interpolant of level n at the points xq [...] (in [-1, 1]): the Lagrange polynomial through the
    min(n, LOCAL_K) nodes nearest each point (a centred stencil, shifted inward at the ends). Returns the stencil's
    node positions (level n's order, +1 to -1) and weights, each [..., K]."""
    x = cheb_level(n)[0]
    xs = x[::-1]                                         # ascending
    K = min(n, LOCAL_K)
    xq = np.asarray(xq, np.float64)
    s = np.clip(np.searchsorted(xs, xq) - K // 2, 0, n - K)
    ia = s[..., None] + np.arange(K)                    # ascending positions
    X = xs[ia]
    W = np.ones(X.shape)
    for m in range(K):
        for k in range(K):
            if k != m:
                W[..., m] *= (xq - X[..., k]) / (X[..., m] - X[..., k])
    return n - 1 - ia, W


def local_level(n: int) -> np.ndarray:
    """The map [FINE_G, n] from level n's node values to its local interpolant on the fine grid."""
    if n not in _LOC:
        idx, W = local_weights(n, np.linspace(-1.0, 1.0, FINE_G))
        E = np.zeros((FINE_G, n))
        np.add.at(E, (np.repeat(np.arange(FINE_G), idx.shape[1]), idx.ravel()), W.ravel())
        _LOC[n] = E
    return _LOC[n]


def _prev_level(n: int) -> int | None:
    i = EPS_LEVELS.index(n) if n in EPS_LEVELS else -1
    return EPS_LEVELS[i - 1] if i > 0 else None


def _grid_stats(phi: np.ndarray, eg: np.ndarray) -> dict:
    """From the log integrand phi [G, ...] (trapezoid weights included) on the points eg [G, ...]: logI, the grid's
    own error (the trapezoid on every other point against the full one), the posterior mean and sd, and the
    posterior weights [G, ...]."""
    mx = phi.max(axis=0)
    ex = np.exp(phi - mx[None])
    s = ex.sum(axis=0)
    logI = mx + np.log(s)
    half = ex[::2].sum(axis=0) * 2.0 - ex[0] - ex[-1]
    qerr = np.abs(mx + np.log(np.maximum(half, 1e-300)) - logI)
    wq = ex / s[None]
    mu = (wq * eg).sum(axis=0)
    sd = np.sqrt(np.maximum((wq * (eg - mu[None]) ** 2).sum(axis=0), 0.0))
    return {"logI": logI, "qerr": qerr, "mu": mu, "sd": sd, "w": wq}


def _simpson(n: int) -> np.ndarray:
    w = np.ones(n)
    w[1:-1:2] = 4.0
    w[2:-1:2] = 2.0
    return w / 3.0


def _zoom(F: np.ndarray, rr: np.ndarray, cc: np.ndarray, c: np.ndarray, L: np.ndarray, sigma: float,
          nprev: int | None, lo_w: np.ndarray, hi_w: np.ndarray, grid: bool = False) -> dict:
    """``eps_integral``'s zoom for the (row, minute) pairs (rr, cc) of F [R, n, C], from the windows [lo_w, hi_w]
    (inside each pair's interval [c - L, c + L]): ZOOM_G points on the window; while the points whose log integrand
    is within ZOOM_DROP nats of the window's peak are fewer than ZOOM_MIN_PTS, the window shrinks to them and one
    point either side (at most ZOOM_PASSES times). Then Simpson's rule on the window; its error estimate ("qerr") is
    the Richardson one, |log S(h) - log S(2h)| / 15 (inf where the window never resolved the peak). Returns logI,
    qerr, mu, sd and (nprev given) ierr per pair, and with ``grid`` (one pair) the last window's points and log
    integrand."""
    n = F.shape[1]
    P = rr.size
    t = np.linspace(0.0, 1.0, ZOOM_G)
    s1, s2 = _simpson(ZOOM_G), _simpson((ZOOM_G + 1) // 2)
    lc = _lc(sigma)
    lo_w, hi_w = lo_w.astype(np.float64).copy(), hi_w.astype(np.float64).copy()
    out = {k: np.zeros(P) for k in ("logI", "qerr", "mu", "sd", "ierr")}
    todo = np.arange(P)
    for _pass in range(ZOOM_PASSES):
        if todo.size == 0:
            break
        lw, hw = lo_w[todo], hi_w[todo]
        ez = lw[None, :] + (hw - lw)[None, :] * t[:, None]                      # [Q, Pa]
        xz = np.clip((ez - c[todo][None, :]) / L[todo][None, :], -1.0, 1.0)
        idx, W = local_weights(n, xz)
        g = (W * F[rr[todo][None, :, None], idx, cc[todo][None, :, None]]).sum(axis=-1) - 0.5 * (ez / sigma) ** 2 + lc
        del idx, W
        mx = g.max(axis=0)
        within = g >= mx[None, :] - ZOOM_DROP
        i_lo = within.argmax(axis=0)
        i_hi = ZOOM_G - 1 - within[::-1].argmax(axis=0)
        resolved = (i_hi - i_lo + 1) >= ZOOM_MIN_PTS
        tiny = (hw - lw) <= 1e-12 * (1.0 + np.abs(c[todo]))
        ok = resolved | tiny | (_pass == ZOOM_PASSES - 1)
        a = np.flatnonzero(ok)
        if a.size:
            j = todo[a]
            ga = g[:, a]
            h = (hw - lw)[a] / (ZOOM_G - 1)
            m = ga.max(axis=0)
            ex = np.exp(ga - m[None, :])
            S1 = (s1[:, None] * ex).sum(axis=0) * h
            S2 = (s2[:, None] * ex[::2]).sum(axis=0) * 2.0 * h
            out["logI"][j] = m + np.log(np.maximum(S1, 1e-300))
            qe = np.abs(np.log(np.maximum(S1, 1e-300)) - np.log(np.maximum(S2, 1e-300))) / 15.0
            out["qerr"][j] = np.where(resolved[a], qe, np.inf)
            wq = s1[:, None] * ex
            wq /= wq.sum(axis=0, keepdims=True)
            mu = (wq * ez[:, a]).sum(axis=0)
            out["mu"][j] = mu
            out["sd"][j] = np.sqrt(np.maximum((wq * (ez[:, a] - mu[None, :]) ** 2).sum(axis=0), 0.0))
            if nprev is not None:
                ip = level_index(nprev, n)
                idp, Wp = local_weights(nprev, xz[:, a])
                gp = (Wp * F[rr[j][None, :, None], ip[idp], cc[j][None, :, None]]).sum(axis=-1) - \
                    0.5 * (ez[:, a] / sigma) ** 2 + lc
                mp = gp.max(axis=0)
                Sp = (s1[:, None] * np.exp(gp - mp[None, :])).sum(axis=0) * h
                lip = mp + np.log(np.maximum(Sp, 1e-300))
                out["ierr"][j] = np.maximum(np.abs(out["logI"][j] - lip), (wq * np.abs(ga - gp)).sum(axis=0))
            if grid:
                out["grid"], out["g"] = ez[:, a[0]].copy(), ga[:, 0].copy()
        b = np.flatnonzero(~ok)
        if b.size:
            jb = todo[b]
            lo_w[jb] = ez[np.maximum(i_lo[b] - 1, 0), b]
            hi_w[jb] = ez[np.minimum(i_hi[b] + 1, ZOOM_G - 1), b]
        todo = todo[b]
    return out


def _zoom_windows(g: np.ndarray, eg: np.ndarray, qerr: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, ...]:
    """The pairs the uniform grid does not resolve, from its log integrand g [G, R, C] (no quadrature weights) on the
    points eg [R, G] and its own error qerr [R, C]: fewer than ZOOM_MIN_U points within ZOOM_DROP nats of the peak,
    the error above ZOOM_TRIGGER EPS_TOL, or the integrand within EPS_EDGE_NATS of the peak at an end of the interval
    (a posterior cut off there: ``eps_step`` widens any other such interval, so this is the cap). Returns (rr, cc,
    lo_w, hi_w): the pairs and their first windows (the points within ZOOM_DROP and one either side)."""
    mx = g.max(axis=0)
    within = g >= mx[None] - ZOOM_DROP
    cnt = within.sum(axis=0)
    hot = (g[0] >= mx - EPS_EDGE_NATS) | (g[-1] >= mx - EPS_EDGE_NATS)
    zq = (cnt < ZOOM_MIN_U) | (qerr > ZOOM_TRIGGER * EPS_TOL) | hot
    rr, cc = np.nonzero(zq)
    if rr.size == 0:
        e = np.zeros(0)
        return rr, cc, e, e
    wv = within[:, rr, cc]                                                      # [G, P]
    G = g.shape[0]
    i_lo = np.maximum(wv.argmax(axis=0) - 1, 0)
    i_hi = np.minimum(G - 1 - wv[::-1].argmax(axis=0) + 1, G - 1)
    return rr, cc, eg[rr, i_lo], eg[rr, i_hi]


def eps_integral(F: np.ndarray, c: np.ndarray, L: np.ndarray, sigma: float) -> dict:
    """For pseudo-rows with node values F [R, n, C] (log L at the nodes of level n on [c - L, c + L], at C minutes):
    log int N(eps; 0, sigma^2) exp(interp) d eps [R, C] and the checks of ``eps_step``.

    The interpolant is local (``local_weights``): log L(eps) is smooth near its peak, but the filter's pruning of
    shifts (KF_PRUNE) can lower it by many nats far from the peak (a shift dropped early that the later data favour
    at that eps), which a global polynomial would carry to the peak. Its error ("ierr", per row the largest over the
    minutes) is the difference between this level and the previous one (nested; levels of at most LOCAL_K nodes
    are global polynomials and use the Chebyshev tail): the change of logI, or the posterior mean of the change of
    log L if larger. The integral is the trapezoid on the uniform fine grid, or, at a minute whose posterior that
    grid does not resolve (``_zoom_windows``), Simpson's rule on a window shrunk around the peak (``_zoom``). Also
    returned: the grid error ("qerr", max over minutes, after the zoom), the log integrand at the interval's ends relative to its peak (max over minutes; "edge_lo",
    "edge_hi", "edge"), the posterior mean and sd at the last minute, and the posterior's span over the minutes
    ("lo", "hi": min / max of mean -+ EPS_POST_SPAN sd)."""
    R, n, Cn = F.shape
    Ct = cheb_level(n)[2]
    E = local_level(n)
    xg = np.linspace(-1.0, 1.0, FINE_G)
    eg = c[:, None] + L[:, None] * xg[None, :]                                  # [R, G]
    lp = -0.5 * (eg / sigma) ** 2 + _lc(sigma)
    h = 2.0 * L / (FINE_G - 1)
    lw = np.log(h)[:, None] + np.where((np.arange(FINE_G) == 0) | (np.arange(FINE_G) == FINE_G - 1),
                                       math.log(0.5), 0.0)[None, :]
    Ft = np.ascontiguousarray(F.transpose(1, 0, 2)).reshape(n, R * Cn)
    base = (lp + lw).T[:, :, None]                                              # [G, R, 1]
    egT = np.broadcast_to(eg.T[:, :, None], (FINE_G, R, Cn))
    phi = (E @ Ft).reshape(FINE_G, R, Cn) + base
    st = _grid_stats(phi, egT)
    logI, qerr, mu_c, sd_c = st["logI"], st["qerr"], st["mu"], st["sd"]
    mx = phi.max(axis=0)
    edge_lo = (phi[0] - mx).max(axis=1)
    edge_hi = (phi[-1] - mx).max(axis=1)
    # the interpolation error: against the previous level (nested), or the Chebyshev tail for small levels
    nprev = _prev_level(n)
    if n <= LOCAL_K or nprev is None:
        ierr_c = np.broadcast_to(np.abs(Ct @ Ft).sum(axis=0).reshape(R, Cn), (R, Cn)).copy()
        Fp = None
    else:
        Fp = np.ascontiguousarray(F[:, level_index(nprev, n), :].transpose(1, 0, 2)).reshape(nprev, R * Cn)
        phip = (local_level(nprev) @ Fp).reshape(FINE_G, R, Cn) + base
        lip = _grid_stats(phip, egT)["logI"]
        ierr_c = np.maximum(np.abs(logI - lip), (st["w"] * np.abs(phi - phip)).sum(axis=0))
        del phip
    g_u = phi - lw.T[:, :, None]                                                # the log integrand, no weights
    del phi, st
    # the zoom: minutes whose posterior the uniform grid does not resolve
    rr, cc, lo_w, hi_w = _zoom_windows(g_u, eg, qerr, h)
    zoomed = int(rr.size)
    del g_u
    for a in range(0, rr.size, ZOOM_CHUNK):
        r_, c_ = rr[a:a + ZOOM_CHUNK], cc[a:a + ZOOM_CHUNK]
        z = _zoom(F, r_, c_, c[r_], L[r_], sigma, nprev if Fp is not None else None, lo_w[a:a + ZOOM_CHUNK],
                  hi_w[a:a + ZOOM_CHUNK])
        logI[r_, c_] = z["logI"]
        qerr[r_, c_] = z["qerr"]
        mu_c[r_, c_] = z["mu"]
        sd_c[r_, c_] = z["sd"]
        if Fp is not None:
            ierr_c[r_, c_] = z["ierr"]
    lo = (mu_c - EPS_POST_SPAN * sd_c).min(axis=1)
    hi = (mu_c + EPS_POST_SPAN * sd_c).max(axis=1)
    return {"logI": logI, "ierr": ierr_c.max(axis=1), "ierr_c": ierr_c, "edge": np.maximum(edge_lo, edge_hi),
            "edge_lo": edge_lo, "edge_hi": edge_hi, "mu": mu_c[:, -1], "sd": sd_c[:, -1], "qerr": qerr.max(axis=1),
            "qerr_c": qerr, "lo": lo, "hi": hi, "zoomed": np.full(R, zoomed), "mu_c": mu_c, "sd_c": sd_c}


PER_MINUTE = ("logI", "ierr_c", "qerr_c", "mu_c", "sd_c")      # eps_integral's per-minute entries


def node_spacing(n: int, c: float, L: float, e: np.ndarray) -> np.ndarray:
    """The length of the interval between the two nodes of level n (Chebyshev-Lobatto on [c - L, c + L]) that hold
    each point of e (clipped to the interval)."""
    x = np.clip((np.asarray(e, np.float64) - c) / L, -1.0, 1.0)
    th = np.arccos(x) * (n - 1) / math.pi
    j = np.clip(np.floor(th), 0, n - 2)
    return L * (np.cos(math.pi * j / (n - 1)) - np.cos(math.pi * (j + 1) / (n - 1)))


def resolution(n: int, c: float, L: float, mu_c: np.ndarray, sd_c: np.ndarray, sigma: float) -> np.ndarray:
    """(v2-oracle-0.9.1) Per minute, the node interval holding the posterior mean over RES_RATIO times the
    likelihood's own sd there, (1 / sd^2 - 1 / sigma^2)^(-1/2) from the posterior sd (0 where the posterior is as
    wide as the prior: log L is flat there, and the prior is not interpolated). Above 1: the nodes do not resolve
    the posterior, and the nested error estimate is not trusted."""
    sd = np.maximum(np.asarray(sd_c, np.float64), 1e-300)
    prec = 1.0 / sd ** 2 - 1.0 / sigma ** 2
    sd_l = np.where(prec > 1e-9 / sigma ** 2, 1.0 / np.sqrt(np.maximum(prec, 1e-300)), np.inf)
    return node_spacing(n, c, L, mu_c) / (RES_RATIO * sd_l)


def eps_posterior_grid(f: np.ndarray, c: float, L: float, sigma: float, eg: np.ndarray | None = None,
                       lg: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """A grid over the posterior of eps from one pseudo-row's node values f [n] (the local interpolant), and the
    posterior CDF on it (0 at the first point, 1 at the last; the density is integrated by the trapezoid rule between
    grid points, so that inverting the CDF by linear interpolation has no offset of half a grid step): the uniform
    fine grid on [c - L, c + L], or the zoomed window when that grid does not resolve the posterior
    (``eps_integral``'s rule). With ``eg``, ``lg`` (v2-oracle-0.9: a row integrated by ``direct_quadrature``): log L
    filtered at the points eg, used as they are (no interpolant)."""
    if eg is not None:
        eg = np.asarray(eg, np.float64)
        g = np.asarray(lg, np.float64) - 0.5 * (eg / sigma) ** 2
        d = np.exp(g - g.max())
        cdf = np.concatenate([[0.0], np.cumsum(0.5 * (d[1:] + d[:-1]) * np.diff(eg))])
        return eg, cdf / cdf[-1]
    eg, g = _interp_grid(f, c, L, sigma)
    d = np.exp(g - g.max())
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (d[1:] + d[:-1]))])
    return eg, cdf / cdf[-1]


def _interp_grid(f: np.ndarray, c: float, L: float, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """The interpolant's log integrand (log L - eps^2 / (2 sigma^2), no normaliser) on the uniform fine grid of
    [c - L, c + L], or on the zoomed window when that grid does not resolve it (``eps_integral``'s rule)."""
    n = f.size
    eg = c + L * np.linspace(-1.0, 1.0, FINE_G)
    g = local_level(n) @ f - 0.5 * (eg / sigma) ** 2
    h = 2.0 * L / (FINE_G - 1)
    st = _grid_stats(g + np.where((np.arange(FINE_G) == 0) | (np.arange(FINE_G) == FINE_G - 1), math.log(0.5), 0.0),
                     eg)
    rr, cc, lo_w, hi_w = _zoom_windows(g[:, None, None], eg[None, :], np.array([[float(st["qerr"])]]),
                                       np.array([h]))
    if rr.size:
        z = _zoom(f[None, :, None], rr, cc, np.array([c]), np.array([L]), sigma, None, lo_w, hi_w, grid=True)
        eg, g = z["grid"], z["g"]
    return eg, g


def peak_bound(f: np.ndarray, c: float, L: float, sigma: float, cols: np.ndarray, evaluate) -> np.ndarray:
    """(v2-oracle-0.9) The node bound [C] of an interpolated eps integral (``StationInt._integrate``), with log L also
    filtered at the interpolant's peak of each minute in ``cols``: ``evaluate(points [k])`` gives log L [k, C] there.
    The node values alone bound the integral only when the integrand does not peak between nodes: log L near its peak
    is close to a quadratic, which the interpolant represents with few nodes however narrow the posterior, so the
    peak can sit far above every node. The integral (a positive-weight rule on the interval) is at most the
    interval's width times the interpolant's largest grid value, which is the filtered value at that point up to the
    interpolation error: so the integral is above this bound only by the interpolation error there. f [n, C]: the
    node values (Chebyshev-Lobatto order)."""
    n = f.shape[0]
    pk = []
    for q in np.asarray(cols, np.int64):
        eg, g = _interp_grid(f[:, q], c, L, sigma)
        pk.append(float(eg[int(np.argmax(g))]))
    pk = np.unique(np.array(pk))
    Fx = np.asarray(evaluate(pk), np.float64)
    lc = _lc(sigma)
    en = c + L * cheb_level(n)[0]
    inside = np.maximum((f + (-0.5 * (en / sigma) ** 2 + lc)[:, None]).max(axis=0),
                        (Fx + (-0.5 * (pk / sigma) ** 2 + lc)[:, None]).max(axis=0)) + math.log(2.0 * L)
    lout = float(log_mass_outside(c - L, c + L, sigma))
    return np.logaddexp(inside, lout + np.maximum(np.maximum(f.max(axis=0), Fx.max(axis=0)), 0.0))


def on_support(c: float, L: float, sigma: float, min_half: float = 1e-4) -> tuple[float, float]:
    """(v2-oracle-0.9.3) (centre, half-width) of [c - L, c + L] cut to the prior's support +-EPS_MAX_SPAN sigma (the
    truncated prior has no mass beyond it), at least ``min_half`` wide inside it."""
    cap = EPS_MAX_SPAN * sigma
    lo, hi = max(c - L, -cap), min(c + L, cap)
    if hi - lo < 2.0 * min_half:
        m = min(max(0.5 * (lo + hi), -cap + min_half), cap - min_half)
        lo, hi = m - min_half, m + min_half
    return 0.5 * (lo + hi), 0.5 * (hi - lo)


def eps_interval(state: dict | None, sigma: float) -> tuple[float, float]:
    """(centre, half-width) of the next stage's interval from the previous stage's posterior (mean, sd), on the
    support."""
    if state is None:
        return 0.0, EPS_PRIOR_SPAN * sigma
    half = min(EPS_POST_SPAN * state["sd"], EPS_PRIOR_SPAN * sigma)
    return on_support(float(state["mu"]), max(half, 1e-3), sigma)


def eps_step(c: float, L: float, n: int, e: dict, sigma: float, tol=EPS_TOL) -> tuple[str, float, float, int]:
    """The next interval and level of a row from its integral ``e`` (``eps_integral``, one row) on [c - L, c + L]
    with n nodes: (action, c, L, n). ``tol``: nats, a scalar or one per minute of the stage (the errors per minute
    are checked against it). In order:

    - "widen": the posterior is not negligible (EPS_EDGE_NATS) at an end that is inside +-EPS_MAX_SPAN prior sd; that
      side moves out by twice the half-width (new nodes; the level kept);
    - "refine": the interpolation error is above ``tol``, or (v2-oracle-0.9.1) the nodes do not resolve the
      posterior at some minute (``resolution`` above 1): the next level (two levels up when the error is above 1000
      tol; for the resolution, as many levels as halve the node interval below RES_RATIO sd); at the last level,
      "narrow" to the posterior's span over the stage's minutes (mean +- EPS_POST_SPAN sd, at least four fine-grid
      steps either side) at REGRID_LEVEL when that is narrower than 0.75 of the interval, else "tail_over" (the
      error) or "res_over" (the resolution only);
    - "quad_over": the grid error (after the zoom) is above ``tol``;
    - "ok"."""
    cap = EPS_MAX_SPAN * sigma
    lo, hi = c - L, c + L
    lo_bad = e["edge_lo"] > -EPS_EDGE_NATS and lo > -cap + 1e-12
    hi_bad = e["edge_hi"] > -EPS_EDGE_NATS and hi < cap - 1e-12
    if lo_bad or hi_bad:
        if lo_bad:
            lo = max(lo - 2.0 * L, -cap)
        if hi_bad:
            hi = min(hi + 2.0 * L, cap)
        return "widen", 0.5 * (lo + hi), 0.5 * (hi - lo), n
    tol = np.asarray(tol, np.float64)
    ratio = float(np.max(np.asarray(e.get("ierr_c", e["ierr"])) / tol))
    res = float(np.max(resolution(n, c, L, e["mu_c"], e["sd_c"], sigma))) if "mu_c" in e else 0.0
    if ratio > 1.0 or res > 1.0:
        if n < EPS_LEVELS[-1]:
            jump = 2 if ratio > 1e3 and n < EPS_LEVELS[-2] else 1
            if res > 1.0:                       # each level halves the node intervals
                jump = max(jump, math.ceil(math.log2(res)))
            return "refine", c, L, EPS_LEVELS[min(EPS_LEVELS.index(n) + jump, len(EPS_LEVELS) - 1)]
        h = 2.0 * L / (FINE_G - 1)
        L_new = max(0.5 * (e["hi"] - e["lo"]), 4.0 * h, 1e-4)
        if L_new < 0.75 * L:
            return "narrow", *on_support(0.5 * (e["lo"] + e["hi"]), L_new, sigma), REGRID_LEVEL
        return ("tail_over" if ratio > 1.0 else "res_over"), c, L, n
    if np.any(np.asarray(e.get("qerr_c", e["qerr"])) > tol):
        return "quad_over", c, L, n
    return "ok", c, L, n


def _trap_log(x: np.ndarray, g: np.ndarray) -> np.ndarray:
    """log of the trapezoid rule for exp(g) on the ascending points x [m]; g [m, C] -> [C]."""
    mx = g.max(axis=0)
    w = np.exp(g - mx[None])
    s = (0.5 * (w[1:] + w[:-1]) * np.diff(x)[:, None]).sum(axis=0)
    return mx + np.log(np.maximum(s, 1e-300))


def _dyadic_points(a: float, b: float, n: int) -> np.ndarray:
    """Points of the dyadic grid of step 2^floor(log2((b - a) / (n - 1))) in [a, b] (at least n - 1 intervals): windows
    that overlap give the same points, so a union of them does not grow with their number."""
    h = 2.0 ** math.floor(math.log2(max(b - a, 1e-300) / (n - 1)))
    return np.arange(math.ceil(a / h), math.floor(b / h) + 1) * h


def direct_quadrature(evaluate, c: float, L: float, sigma: float, tol=EPS_TOL) -> dict:
    """(v2-oracle-0.9) log int N(eps; 0, sigma^2) L(eps) d eps at every minute of a stage for one row whose
    interpolant did not converge, without any interpolant: ``evaluate(points [m])`` gives log L [m, C] filtered at
    the points themselves, all in one call (one set of shifts). Points: DIRECT_G uniform on [c - L, c + L] (within
    +-EPS_MAX_SPAN prior sd); an end inside that cap where some minute's integrand is within EPS_EDGE_NATS of its
    peak moves out by the larger of the interval's width and EPS_PRIOR_SPAN prior sd (DIRECT_G more points). Then,
    each round, for every minute not yet within ``tol`` (nats, scalar or per minute), its window (the points within
    ZOOM_DROP nats of its peak and one either side) gets the points of a dyadic grid with at least DIRECT_WIN - 1
    steps across it if it holds fewer than ZOOM_MIN_U points, else the midpoints of its intervals. The value is the
    trapezoid rule on all points; its error, the change from the previous round's points (refiltered with the
    rest). Raises if DIRECT_ROUNDS rounds or DIRECT_MAX_POINTS points are not enough. Returns logI [C], the error
    [C], the posterior mean and sd at the last minute, the posterior's span over the minutes (lo, hi), the points
    and log L there [m, C], the rounds, the widenings and the points filtered in all (evals)."""
    cap = EPS_MAX_SPAN * sigma
    lo, hi = max(c - L, -cap), min(c + L, cap)
    tol = np.asarray(tol, np.float64)
    lc = _lc(sigma)
    pts = np.linspace(lo, hi, DIRECT_G)
    prev = None
    rnd = widened = evals = 0
    while True:
        F = np.asarray(evaluate(pts), np.float64)
        evals += pts.size
        g = F + (-0.5 * (pts / sigma) ** 2 + lc)[:, None]
        mx = g.max(axis=0)
        lo_hot = bool((g[0] > mx - EPS_EDGE_NATS).any()) and pts[0] > -cap + 1e-12
        hi_hot = bool((g[-1] > mx - EPS_EDGE_NATS).any()) and pts[-1] < cap - 1e-12
        if lo_hot or hi_hot:
            w = max(pts[-1] - pts[0], EPS_PRIOR_SPAN * sigma)
            add = [pts]
            if lo_hot:
                add.append(np.linspace(max(pts[0] - w, -cap), pts[0], DIRECT_G))
            if hi_hot:
                add.append(np.linspace(pts[-1], min(pts[-1] + w, cap), DIRECT_G))
            pts, prev = np.unique(np.concatenate(add)), None
            widened += 1
            continue
        logI = _trap_log(pts, g)
        if prev is not None:
            keep = np.isin(pts, prev)
            err = np.abs(logI - _trap_log(pts[keep], g[keep]))
        else:
            err = np.full(logI.shape, np.inf)
        bad = np.flatnonzero(err > tol)
        if bad.size == 0:
            break
        rnd += 1
        if rnd > DIRECT_ROUNDS:
            raise RuntimeError(f"direct eps quadrature: not within {float(np.max(tol))} nats after {DIRECT_ROUNDS} "
                               f"rounds (largest error {float(err.max()):.3g})")
        m = pts.size
        within = g >= mx[None] - ZOOM_DROP
        il = np.maximum(within.argmax(axis=0) - 1, 0)
        ih = np.minimum(m - 1 - within[::-1].argmax(axis=0) + 1, m - 1)
        new = [pts]
        for a, b in sorted(set(zip(il[bad].tolist(), ih[bad].tolist(), strict=True))):
            if b - a + 1 < ZOOM_MIN_U:
                new.append(_dyadic_points(float(pts[a]), float(pts[b]), DIRECT_WIN))
            else:
                new.append(0.5 * (pts[a:b] + pts[a + 1:b + 1]))
        cand = np.unique(np.concatenate(new))
        if cand.size > DIRECT_MAX_POINTS:
            # (v2-oracle-0.9.3) 0.9.2 raised here. The proposed points are dropped, and the last filtered set goes
            # on by local refinement (_direct_local): everything up to here is as in 0.9.2.
            return _direct_local(evaluate, pts, F, g, err, tol, sigma, rnd, widened, evals)
        prev = pts
        pts = cand
    return _direct_result(pts, F, g, logI, err, rnd, widened, evals)


def _direct_result(pts, F, g, logI, err, rnd, widened, evals, local=0) -> dict:
    """``direct_quadrature``'s result from its last points: the posterior mean and sd at the last minute, and its
    span over the minutes."""
    mx = g.max(axis=0)
    dx = np.diff(pts)
    wt = 0.5 * (np.r_[dx, 0.0] + np.r_[0.0, dx])
    wq = np.exp(g - mx[None]) * wt[:, None]
    wq /= wq.sum(axis=0, keepdims=True)
    mu = (wq * pts[:, None]).sum(axis=0)
    sd = np.sqrt(np.maximum((wq * (pts[:, None] - mu[None]) ** 2).sum(axis=0), 0.0))
    out = {"logI": logI, "err": err, "mu": float(mu[-1]), "sd": float(sd[-1]), "sd_min": float(sd.min()),
           "lo": float((mu - EPS_POST_SPAN * sd).min()), "hi": float((mu + EPS_POST_SPAN * sd).max()),
           "pts": pts, "F": F, "rounds": rnd, "widened": widened, "evals": evals}
    if local:
        out["local"] = local
    return out


def _local_errors(pts: np.ndarray, g: np.ndarray) -> np.ndarray:
    """(v2-oracle-0.9.3) The trapezoid rule's error per interval and minute, relative to the minute's integral (so in
    nats of log I to first order): h^3 |f''| / 12, f = exp(g) scaled to its peak, f'' the larger of the second divided
    differences at the interval's two ends (the one end's for the first and last intervals). [m - 1, C]."""
    mx = g.max(axis=0)
    f = np.exp(g - mx[None])
    h = np.diff(pts)
    s = np.diff(f, axis=0) / h[:, None]
    d2 = np.abs(2.0 * np.diff(s, axis=0) / (h[1:] + h[:-1])[:, None])         # at the interior points [m - 2, C]
    f2 = np.zeros_like(s)
    f2[:-1] = d2
    f2[1:] = np.maximum(f2[1:], d2)
    integral = (0.5 * (f[1:] + f[:-1]) * h[:, None]).sum(axis=0)
    return h[:, None] ** 3 * f2 / 12.0 / np.maximum(integral, 1e-300)[None]


def _direct_local(evaluate, pts, F, g, err, tol, sigma, rnd, widened, evals) -> dict:
    """(v2-oracle-0.9.3) ``direct_quadrature`` where 0.9.2 raised for its point cap: its halving of whole windows (up
    to ZOOM_DROP nats below the peak) spends its points on the broad shoulders of a sharp peak. From the last
    filtered points, each round splits only the intervals that carry the error: per minute, the intervals with the
    largest estimated error (``_local_errors``) until the rest sum to at most a quarter of the tolerance. All points
    are refiltered in one call, as before. Done when both the change from the previous points (0.9.2's rule) and the
    estimated error left are within the tolerance at every minute. Raises after DIRECT_LOCAL_ROUNDS more rounds or
    above DIRECT_LOCAL_MAX_POINTS points. An end that turns hot is widened as before."""
    cap = EPS_MAX_SPAN * sigma
    tol = np.asarray(tol, np.float64)
    tolc = np.broadcast_to(tol, (g.shape[1],))
    lc = _lc(sigma)
    local = 0
    logI = _trap_log(pts, g)
    while True:
        est = _local_errors(pts, g)
        left = est.sum(axis=0)
        if err is not None and np.all(err <= tolc) and np.all(left <= tolc):
            break
        local += 1
        if local > DIRECT_LOCAL_ROUNDS:
            raise RuntimeError(f"direct eps quadrature: not within {float(np.max(tol))} nats after "
                               f"{DIRECT_LOCAL_ROUNDS} local rounds (change {float(np.max(err)):.3g}, "
                               f"estimated {float(np.max(left)):.3g})")
        # the target per minute: a quarter of the tolerance, scaled down where the measured change exceeds the
        # estimate (the estimate is then too low by about that factor)
        tgt = 0.25 * tolc if err is None else 0.25 * tolc * np.minimum(1.0, left / np.maximum(err, 1e-300))
        split = np.zeros(pts.size - 1, bool)
        for j in np.flatnonzero((left > tgt) | (err > tolc if err is not None else True)):
            o = np.argsort(-est[:, j], kind="stable")
            rest = left[j] - np.cumsum(est[o, j])
            k = int(np.searchsorted(-rest, -tgt[j], side="left"))
            split[o[:k + 1]] = True
        prev = pts
        pts = np.unique(np.concatenate([pts, 0.5 * (pts[:-1] + pts[1:])[split]]))
        if pts.size > DIRECT_LOCAL_MAX_POINTS:
            raise RuntimeError(f"direct eps quadrature: more than {DIRECT_LOCAL_MAX_POINTS} points (local round "
                               f"{local})")
        F = np.asarray(evaluate(pts), np.float64)
        evals += pts.size
        g = F + (-0.5 * (pts / sigma) ** 2 + lc)[:, None]
        mx = g.max(axis=0)
        lo_hot = bool((g[0] > mx - EPS_EDGE_NATS).any()) and pts[0] > -cap + 1e-12
        hi_hot = bool((g[-1] > mx - EPS_EDGE_NATS).any()) and pts[-1] < cap - 1e-12
        if lo_hot or hi_hot:
            w = max(pts[-1] - pts[0], EPS_PRIOR_SPAN * sigma)
            add = [pts]
            if lo_hot:
                add.append(np.linspace(max(pts[0] - w, -cap), pts[0], DIRECT_G))
            if hi_hot:
                add.append(np.linspace(pts[-1], min(pts[-1] + w, cap), DIRECT_G))
            pts = np.unique(np.concatenate(add))
            F = np.asarray(evaluate(pts), np.float64)
            evals += pts.size
            g = F + (-0.5 * (pts / sigma) ** 2 + lc)[:, None]
            widened += 1
            logI, err = _trap_log(pts, g), None
            continue
        logI = _trap_log(pts, g)
        keep = np.isin(pts, prev)
        err = np.abs(logI - _trap_log(pts[keep], g[keep]))
    return _direct_result(pts, F, g, logI, err, rnd + local, widened, evals, local=local)


def scan_points(edge: float, outward: int, h0: float, end: float, hmax: float) -> np.ndarray:
    """(v2-oracle-0.9.3) The scan of one side outside a row's domain: points from the domain's edge outward
    (``outward`` +1 or -1) to the support's end ``end``, spaced h0, h0 g, h0 g^2, .. (g = SCAN_GROWTH) up to hmax,
    the last one the end itself. Empty when the edge is at the end."""
    dist = (end - edge) * outward
    if dist <= 1e-12 * max(1.0, abs(end)):
        return np.zeros(0)
    offs, o, h = [], 0.0, h0
    while True:
        o += h
        if o >= dist * (1.0 - 1e-12):
            break
        offs.append(o)
        h = min(h * SCAN_GROWTH, hmax)
    offs.append(dist)
    return edge + outward * np.asarray(offs)


def scan_flags(edge: float, g_edge: np.ndarray, pts: np.ndarray, G: np.ndarray, thr: np.ndarray) -> list:
    """(v2-oracle-0.9.3) The regions of one side's scan (points ``pts`` outward from ``edge``, log integrand G [k, C]
    there and g_edge [C] at the edge) that could carry more than exp(thr) [C] at some minute: a segment between
    neighbouring points whose larger end value times its width is above it, and a local maximum (a point not below
    its inner neighbour and not below its outer one, or the last point still rising: the support's end) whose value
    times the width of its two segments is above it. Returns [(a, b)] (a < b)."""
    if pts.size == 0:
        return []
    P = np.r_[edge, pts]
    GG = np.vstack([np.asarray(g_edge, np.float64)[None], G])                    # [k + 1, C], outward
    w = np.abs(np.diff(P))
    out = []
    E = np.maximum(GG[1:], GG[:-1]) + np.log(w)[:, None]
    for j in np.flatnonzero((E > thr[None]).any(axis=1)):
        out.append((float(min(P[j], P[j + 1])), float(max(P[j], P[j + 1]))))
    k = P.size - 1
    for j in range(1, k + 1):
        up = GG[j] >= GG[j - 1]
        if j < k:
            up &= GG[j] >= GG[j + 1]
        jb = min(j + 1, k)
        est = GG[j] + math.log(max(abs(P[jb] - P[j - 1]), 1e-300))
        if np.any(up & (est > thr)):
            out.append((float(min(P[j - 1], P[jb])), float(max(P[j - 1], P[jb]))))
    return out


def direct_bound(d: dict, sigma: float) -> np.ndarray:
    """(v2-oracle-0.9.1) The bound [C] of a ``direct_quadrature`` result from its own points: their span times the
    largest filtered integrand, plus the prior mass outside the span times the larger of 1 and the largest filtered
    L. The trapezoid rule on those points is never above it (positive weights summing to the span)."""
    pts, F = d["pts"], np.asarray(d["F"], np.float64)
    lc = _lc(sigma)
    inside = (F + (-0.5 * (pts / sigma) ** 2 + lc)[:, None]).max(axis=0) + math.log(max(pts[-1] - pts[0], 1e-300))
    lout = float(log_mass_outside(pts[0], pts[-1], sigma))
    return np.logaddexp(inside, lout + np.maximum(F.max(axis=0), 0.0))


# ============================================================================ the gauges' integrated terms

def _cum_at_cols(inc: np.ndarray, last_idx: np.ndarray, i0: int = 0, base: np.ndarray | None = None) -> np.ndarray:
    """Cumulative log-likelihood at the innovation positions last_idx [C] (-1: none yet) from increments [R, n]
    whose first i0 columns are already summed in ``base`` [R] (a resumed filter)."""
    R = inc.shape[0]
    out = np.zeros((R, last_idx.size))
    if base is not None:
        out += base[:, None]
    if inc.shape[1] > i0:
        cs = np.cumsum(inc[:, i0:], axis=1)
        ok = last_idx >= i0
        out[:, ok] += cs[:, last_idx[ok] - i0]
    return out


DART_TE = True                # v2-oracle-0.6: the tide error at DARTs (oracle.dart_streams; discrepancy.te_reference)
PAIR_CHUNK = 50_000           # (pseudo-row, shift) pairs per filter call (memory)
RESUME_MAX_PAIRS = 400_000    # a station's filter state is kept between stages only up to this many pairs; above it,
                              # the next stage filters the station's rows from the origin again (same result)


class StationInt:
    """One station's log-likelihood terms over the stages of an episode, the discrepancy integrated by the Kalman
    filter (``discrepancy.station_loglik``), resumed from stage to stage for the rows still in, and, for a gauge
    (``sigma_eps`` given), its site term eps integrated per row (module docstring). Rows are catalogue positions.

    The filter runs on pseudo-rows (row, eps node); a row's nodes are Chebyshev-Lobatto nodes of its level on its
    interval [c - L, c + L]. At a gauge all of a row's nodes share one set of shifts (v2-oracle-0.9), so a new level
    or interval refilters all of the row's nodes from the origin, in one call, and they are merged into the station's
    state together.

    A stage has two phases. ``coarse`` filters every row the station's data can see at its current nodes (5 on the
    prior interval for a new row) and returns the interpolant's integral and a bound (the largest node value, or the
    prior mass outside the interval; an upper bound only where log L between and beyond the nodes is below its
    largest node value) per row. ``refine`` then takes the rows the episode needs exactly (see ``run_episode``'s
    screening) to EPS_TOL (``direct_quadrature`` for a row whose interpolant does not converge), and ``result`` gives
    every row's term: exact for the refined rows, the smaller of the coarse value and the bound for the others."""

    def __init__(self, cat: O.Catalogue, store, sts: list[O.Stream], origin: float, p: Dz.ClassParams,
                 sigma_eps: float | None, S=None):
        self.cat, self.p, self.sigma = cat, p, sigma_eps
        self.S = cat.slip_matrix() if S is None else S            # (shared between stations)
        self.st0 = sts[0]
        self.key = O.station_key(sts[0])
        self.seq = O.disc_sequence(sts, origin)
        # the tide error alone through the station's innovations (v2-oracle-0.6, DARTs; a noise-fix candidate's
        # gauges, with their mixture), and the pair budgets scaled
        # by the state's size (the filter's memory goes as pairs x states^2): the blocks and residual minutes, plus
        # the static five and the level minutes
        self.te, self.pair_scale = None, 1.0
        if self.seq is not None and "te" in self.seq:
            t = self.seq["te"]
            mx = (self.seq["mix_lam"], self.seq["mix_logw"]) if "mix_lam" in self.seq else None
            self.te = Dz.te_reference(self.seq["lags_k"], self.seq["coef"], self.seq["u"], self.seq["sigma"],
                                      int(t["k_end"]), t["p0"], float(t["q"]), mix=mx)
            nl = int(self.seq["lags_k"].shape[1])
            ns0 = 2 * Dz.window_size(self.seq["lags_k"]) + (nl * p.xi_dim if p.residual_on() else 0)
            self.pair_scale = (ns0 / (ns0 + Dz.TE_STATIC + nl)) ** 2
        U = store.G[self.st0.rkind][:, self.st0.row, :]          # a view of the store (float32)
        if self.st0.uplift:
            U = U - U[:, :1]
        self.U = U
        self.K = U.shape[1]
        self.row_first = O.row_first(cat, O.unit_first(U))
        self.scale = float(self.st0.f_g)
        self.taus = Dz.tau_support(p, float(self.K))
        self.rows: dict[int, dict] = {}          # row -> {c, L, n, mu, sd}
        self.state: dict | None = None           # the filter state of all pseudo-rows (None: refilter next stage)
        self.ps = {k: np.zeros(0, t) for k, t in (("row", np.int64), ("eps", np.float64), ("node", np.int64),
                                                  ("lev", np.int64), ("cum", np.float64))}
        self.F = np.zeros((0, 0))                # node values at this stage's minutes, per pseudo-row
        self.i_done = 0
        self.last_best: dict[int, np.ndarray] = {}
        self.calls = 0
        self.ctx: dict = {}
        self.off = False                         # left for good (run_episode, once every oracle holds one row)

    # -------------------------------------------------------------- bookkeeping
    def release(self, rows: np.ndarray | None) -> None:
        """Between stages (memory): keep only what the next stage uses. ``rows``: its catalogue rows, which the
        next ``coarse`` would subset to first (so this changes nothing but when the rest is freed); None: the
        station has left for good. The stage's node values and context go either way (``coarse`` makes new ones)."""
        self.ctx = {}
        self.F = np.zeros((self.ps["row"].size, 0))
        if rows is None:
            self.state, self.rows, self.last_best = None, {}, {}
            self.ps = {k: v[:0] for k, v in self.ps.items()}
            self.F = np.zeros((0, 0))
            return
        rows = np.asarray(rows, np.int64)
        rowset = set(rows.tolist())
        for r in [r for r in self.rows if r not in rowset]:
            del self.rows[r]
        if self.ps["row"].size:
            self._subset(np.flatnonzero(np.isin(self.ps["row"], rows)))

    def _subset(self, keep: np.ndarray) -> None:
        if keep.size == self.ps["row"].size:
            return
        if self.state is not None:
            self.state = Dz.resume_subset(self.state, keep)
        for k in self.ps:
            self.ps[k] = self.ps[k][keep]
        if self.F.shape[0]:
            self.F = self.F[keep]

    def _filter(self, ps_rows, ps_eps, n_use, last_idx, snap_list, best, resume=None, i0=0, base=None, shared=True):
        """Filter pseudo-rows over the innovations [i0, n_use) (from ``resume``, else from the origin, i0 = 0),
        ``PAIR_CHUNK`` pairs at a time. Returns (F [n_ps, C] cumulative at the stage's columns, total [n_ps], the
        merged state or None, started [n_ps] bool)."""
        n_ps = ps_rows.size
        per = max(1, int(PAIR_CHUNK * self.pair_scale) // self.taus.size)
        keep_state = n_ps * self.taus.size <= RESUME_MAX_PAIRS * self.pair_scale
        sq = self.seq
        F = np.zeros((n_ps, last_idx.size))
        tot = np.zeros(n_ps)
        started = np.zeros(n_ps, bool)
        states, sizes = [], []
        snaps_l = [i for i in snap_list if i >= i0]
        # chunks end where the pseudo-rows' row changes (a row's nodes are filtered in one call)
        cuts = np.r_[np.flatnonzero(np.r_[True, ps_rows[1:] != ps_rows[:-1]]), n_ps]
        bounds, a = [], 0
        while a < n_ps:
            j = int(np.searchsorted(cuts, a + per, side="right")) - 1
            b = int(cuts[j]) if cuts[j] > a else int(cuts[np.searchsorted(cuts, a, side="right")])
            bounds.append((a, b))
            a = b
        for a, b in bounds:
            ur, inv = np.unique(ps_rows[a:b], return_inverse=True)
            Xu = np.asarray(self.S[ur] @ self.U, dtype=np.float64)
            Tu = Dz.arrival_index(Xu)
            X = Xu[inv] * self.scale
            if self.sigma is not None:
                X *= np.exp(ps_eps[a:b])[:, None]
            T = Tu[inv]
            del Xu
            lpt = Dz.tau_logpmf(self.p, T, self.taus)
            sv: dict = {}
            snaps = {i: None for i in snaps_l} if snaps_l else None
            rs = None
            if resume is not None:          # (views of the station's state where its pairs are in row order)
                rs = Dz.resume_slice(resume, a, b)
                if rs is None:
                    rs = Dz.resume_subset(resume, np.arange(a, b))
            mix = (sq["mix_lam"], sq["mix_logw"][:n_use]) if "mix_lam" in sq else None
            inc = Dz.station_loglik(X, T, self.p, sq["lags_k"][:n_use], sq["coef"][:n_use], sq["u"][:n_use],
                                    sq["sigma"][:n_use], self.taus, lpt, prune_nats=KF_PRUNE, snap_at=snaps,
                                    resume=rs, save=sv, te=self.te, mix=mix,
                                    prune_group=inv if (self.sigma is not None and shared) else None)
            self.calls += 1
            if not sv.get("started"):
                continue
            started[a:b] = True
            self._absorb(snaps, ps_rows[a:b], best)
            bb = None if base is None else base[a:b]
            F[a:b] = _cum_at_cols(inc, last_idx, i0, bb)
            tot[a:b] = (0.0 if bb is None else bb) + inc[:, i0:].sum(axis=1)
            if keep_state:
                states.append(sv)
                sizes.append(b - a)
        state = None
        if keep_state and states:              # (unstarted chunks are left out by the caller)
            state = states[0] if len(states) == 1 else Dz.merge_states(states, sizes, consume=True)
        return F, tot, state, started

    def _absorb(self, snaps, ps_rows, best):
        if not snaps:
            return
        for i, sn in snaps.items():
            if sn is None or sn["rr"].size == 0:
                continue
            d = best.setdefault(i, {})
            rws = ps_rows[sn["rr"]]
            order = np.argsort(rws, kind="stable")
            rws, ss, tt = rws[order], sn["ss"][order], sn["tot"][order]
            starts = np.flatnonzero(np.r_[True, rws[1:] != rws[:-1]])
            ends = np.r_[starts[1:], rws.size]
            for a, b in zip(starts, ends, strict=True):
                arr = d.setdefault(int(rws[a]), np.full(self.taus.size, -np.inf))
                np.maximum.at(arr, ss[a:b], tt[a:b])

    def _add(self, specs) -> list[int]:
        """Filter new pseudo-rows (from the origin) for specs [(row, level whose nodes it has or None)] and merge
        them in. Returns the rows whose new nodes never saw a signal (none of them is kept)."""
        cx = self.ctx
        add = {k: [] for k in ("row", "eps", "node", "lev")}
        for r, prev_lev in specs:
            st = self.rows[r]
            if self.sigma is None:
                need, eps, n = np.zeros(1, np.int64), np.zeros(1), 1
            else:
                n = int(st["n"])
                x = cheb_level(n)[0]
                need = np.arange(n) if prev_lev is None else np.setdiff1d(np.arange(n), level_index(prev_lev, n))
                eps = st["c"] + st["L"] * x[need]
            add["row"].append(np.full(need.size, r, np.int64))
            add["eps"].append(eps)
            add["node"].append(need)
            add["lev"].append(np.full(need.size, n, np.int64))
        add = {k: np.concatenate(v) for k, v in add.items()}
        F, tot, sv, started = self._filter(add["row"], add["eps"], cx["n_use"], cx["last_idx"], cx["snap_list"],
                                           cx["best"])
        cx["info"]["new_pseudo_rows"] += int(add["row"].size)
        quiet = sorted({int(r) for r in add["row"][~started]})
        if quiet:                               # a row is quiet only if none of its new nodes started
            ok = ~np.isin(add["row"], quiet)
            if np.any(ok & ~started):
                raise RuntimeError(f"{self.key}: nodes of one row started in one chunk and not in another")
            add = {k: v[ok] for k, v in add.items()}
            F, tot = F[ok], tot[ok]
        if add["row"].size == 0:
            return quiet
        n_old = self.ps["row"].size
        if n_old == 0:
            self.state = sv
        elif self.state is not None and sv is not None and \
                (n_old + add["row"].size) * self.taus.size <= RESUME_MAX_PAIRS * self.pair_scale:
            self.state = Dz.merge_states([self.state, sv], [n_old, add["row"].size], consume=True)
        else:
            self.state = None
        for k in ("row", "eps", "node", "lev"):
            self.ps[k] = np.r_[self.ps[k], add[k]]
        self.ps["cum"] = np.r_[self.ps["cum"], tot]
        self.F = np.vstack([self.F, F]) if self.F.size else F
        return quiet

    def _nodes_all(self, only=None) -> dict[int, np.ndarray]:
        """Each row's node values [n, C'] at its current level (the rows ``only`` when given)."""
        out = {}
        if self.ps["row"].size == 0:
            return out
        sel = np.arange(self.ps["row"].size) if only is None else \
            np.flatnonzero(np.isin(self.ps["row"], np.fromiter(only, np.int64)))
        order = sel[np.argsort(self.ps["row"][sel], kind="stable")]
        pr = self.ps["row"][order]
        if pr.size == 0:
            return out
        starts = np.flatnonzero(np.r_[True, pr[1:] != pr[:-1]])
        ends = np.r_[starts[1:], pr.size]
        for a, b in zip(starts, ends, strict=True):
            r = int(pr[a])
            q = order[a:b]
            n = int(self.rows[r]["n"])
            lv = self.ps["lev"][q]
            idx = np.where(lv > 1, self.ps["node"][q] * ((n - 1) // np.maximum(lv - 1, 1)), 0)
            Fr = np.full((n, self.F.shape[1]), np.nan)
            Fr[idx] = self.F[q]
            out[r] = Fr
        return out

    def _integrate(self, rs: list[int], nodes: dict) -> dict[int, dict]:
        """eps_integral per row of ``rs`` (grouped by level, in memory-sized groups): {row: {logI, tail, edge, mu,
        sd, bound}}; bound [C], an upper bound on logI for the screening: inside the interval, its width times the
        largest node value of the integrand N(eps) L(eps); outside, the prior mass there times the larger of 1 and
        the largest node value of L (log L is 0 for a zero series, its limit as eps -> -inf)."""
        out = {}
        by_n: dict[int, list[int]] = {}
        for r in rs:
            by_n.setdefault(nodes[r].shape[0], []).append(r)
        C = self.F.shape[1]
        for n, rr in by_n.items():
            step = max(1, int(INTEGRATE_CELLS // (FINE_G * max(C, 1))))
            for g0 in range(0, len(rr), step):
                g = rr[g0:g0 + step]
                Fg = np.stack([nodes[r] for r in g])
                cc = np.array([self.rows[r]["c"] for r in g])
                LL = np.array([self.rows[r]["L"] for r in g])
                ei = eps_integral(Fg, cc, LL, self.sigma)
                lout = log_mass_outside(cc - LL, cc + LL, self.sigma)
                nmax = Fg.max(axis=1)                                             # [g, C]
                xn = cheb_level(n)[0]
                en = cc[:, None] + LL[:, None] * xn[None, :]                      # [g, n]
                lpn = -0.5 * (en / self.sigma) ** 2 + _lc(self.sigma)
                inside = (Fg + lpn[:, :, None]).max(axis=1) + np.log(2.0 * LL)[:, None]
                bound = np.logaddexp(inside, lout[:, None] + np.maximum(nmax, 0.0))
                for k, r in enumerate(g):
                    out[r] = {k2: (ei[k2][k] if k2 in PER_MINUTE else float(ei[k2][k]))
                              for k2 in ("logI", "ierr", "ierr_c", "edge", "edge_lo", "edge_hi", "mu", "sd", "qerr",
                                         "qerr_c", "lo", "hi", "zoomed", "mu_c", "sd_c")}
                    out[r]["bound"] = bound[k]
        return out

    # -------------------------------------------------------------- one stage
    def coarse(self, rows: np.ndarray, times: np.ndarray, c0: int, snap_cols=()) -> tuple[np.ndarray, np.ndarray,
                                                                                         np.ndarray]:
        """Phase 1 of a stage over the minutes ``times`` (columns c0.. are this stage's) for the catalogue rows
        ``rows`` still in: (live rows, coarse term [n_live, C], upper bound [n_live, C]); C = len(times) - c0.
        A row the station's data cannot see yet is not live (its term is exactly 0)."""
        if self.off:
            raise RuntimeError(f"{self.key}: a station left for good was asked for its terms")
        rows = np.asarray(rows, np.int64)
        times = np.asarray(times, np.float64)
        Cn = times.size
        C = max(Cn - c0, 0)
        info = {"station": self.key, "n_innov": 0, "n_active": 0, "pseudo_rows": 0, "new_pseudo_rows": 0,
                "refined_rows": 0, "refined": 0, "widened": 0, "tail_over": 0, "levels": {}, "regrid": 0,
                "state_kept": None}
        cx = self.ctx = {"rows": rows, "c0": c0, "Cn": Cn, "info": info, "live": np.zeros(0, np.int64),
                         "coarse": {}, "exact": {}, "snaps": {}, "best": {}}
        empty = (np.zeros(0, np.int64), np.zeros((0, C)), np.zeros((0, C)))
        sq = self.seq
        if sq is None or c0 >= Cn:
            return empty
        rowset = set(rows.tolist())
        for r in [r for r in self.rows if r not in rowset]:
            del self.rows[r]
        if self.ps["row"].size:
            self._subset(np.flatnonzero(np.isin(self.ps["row"], rows)))
        m = np.searchsorted(times, sq["avail"], side="left")
        n_use = int(np.searchsorted(m, Cn, side="left"))
        info["n_innov"] = n_use
        if n_use == 0:
            return empty
        cols = np.arange(c0, Cn)
        last_idx = np.searchsorted(m[:n_use], cols, side="right") - 1
        reach = int(sq["lags_k"][:n_use].max()) - (round(self.p.mu_tau) - self.p.tau_cap) + \
            max(1, Dz.ENV_HALF) + Dz.base_half(self.p) + 1
        act = rows[self.row_first[rows] <= reach]
        info["n_active"] = int(act.size)
        snap_idx = {int(c): int(last_idx[int(c) - c0]) for c in snap_cols
                    if c0 <= int(c) < Cn and last_idx[int(c) - c0] >= 0}
        cx.update(n_use=n_use, cols=cols, last_idx=last_idx, snap_idx=snap_idx,
                  snap_list=sorted(set(snap_idx.values())))
        best = cx["best"]
        # 0. a row whose posterior has become much narrower than its interval gets a new, narrow interval (fewer
        # nodes from now on; its new nodes are filtered from the origin with the new rows below)
        regrid = []
        if self.sigma is not None:
            for r in act:
                st = self.rows.get(int(r))
                if st is None or "sd" not in st:
                    continue
                want = max(EPS_POST_SPAN * st["sd"], 1e-3)
                if st["L"] > REGRID_FACTOR * want and st["n"] >= 2 * REGRID_LEVEL - 1:
                    c_, L_ = on_support(float(st["mu"]), want, self.sigma)   # (0.9.3) cut to the support
                    st.update(c=c_, L=L_, n=REGRID_LEVEL)
                    regrid.append(int(r))
            if regrid:
                self._subset(np.flatnonzero(~np.isin(self.ps["row"], regrid)))
                info["regrid"] = len(regrid)
        # 1. the pseudo-rows already filtered: resumed over the new innovations (or refiltered from the origin)
        self.F = np.zeros((self.ps["row"].size, cols.size))
        if self.ps["row"].size:
            resume = self.state if (self.state is not None and self.state.get("started")) else None
            if resume is not None and int(resume["nw"]) != Dz.window_size(sq["lags_k"][:n_use]):
                # the new innovations span more blocks than the saved state holds (a wider sampling step at this
                # station): the blocks it dropped are gone, so refilter from the origin (exact). (v2-catconv-2:
                # "cannot resume" in episodes 120, 394 and 468.)
                resume = None
                info["refilter_nw"] = 1
            i0 = self.i_done if resume is not None else 0
            F, tot, sv, started = self._filter(self.ps["row"], self.ps["eps"], n_use, last_idx, cx["snap_list"],
                                               best, resume, i0, self.ps["cum"] if resume is not None else None)
            if not started.all():
                # "Started" is decided per chunk (any of its rows sees the signal). A pseudo-row can have started
                # with a chunk-mate whose signal came earlier, and now sit in a chunk none of whose rows the data
                # can see yet. Its terms are then exactly 0 so far: drop its row here, and it comes back in step 2
                # as a new row, filtered from the origin (as if never filtered; the state of the started chunks,
                # merged in order, matches the pseudo-rows kept). (v2-catconv-2: this raised in 8 of 594 episodes.)
                lost = np.unique(self.ps["row"][~started])
                if np.any(np.isin(self.ps["row"][started], lost)):
                    raise RuntimeError(f"{self.key}: nodes of one row started in one chunk and not in another")
                keep = np.flatnonzero(started)
                for k in self.ps:
                    self.ps[k] = self.ps[k][keep]
                F, tot = F[keep], tot[keep]
                for r in lost.tolist():
                    self.rows.pop(int(r), None)
                info["dropped_unseen"] = int(lost.size)
            self.F, self.ps["cum"], self.state = F, tot, sv
            if resume is not None:
                for i in snap_idx.values():
                    if i < i0:                          # a mark before any new innovation: the last state's
                        best.setdefault(i, {}).update(self.last_best)
            info["pseudo_rows"] += int(self.ps["row"].size)
        self.i_done = n_use
        # 2. rows new to this station
        new = [int(r) for r in act if int(r) not in self.rows]
        for r in new:
            self.rows[r] = {"c": 0.0, "L": 0.0 if self.sigma is None else EPS_PRIOR_SPAN * self.sigma,
                            "n": 1 if self.sigma is None else NEW_LEVEL}
        quiet: set[int] = set()
        if new or regrid:
            for r in self._add([(r, None) for r in new + regrid]):
                quiet.add(r)
                del self.rows[r]
        live = np.array([int(r) for r in act if int(r) not in quiet], np.int64)
        cx["live"] = live
        if self.sigma is not None:      # each row's interval at the start of the stage (for direct_quadrature)
            cx["iv0"] = {int(r): (self.rows[int(r)]["c"], self.rows[int(r)]["L"]) for r in live}
        info["state_kept"] = self.state is not None
        pos = {int(r): i for i, r in enumerate(self.ps["row"])} if self.sigma is None else None
        if self.sigma is None:
            Fl = self.F[[pos[int(r)] for r in live]] if live.size else np.zeros((0, C))
            for k, r in enumerate(live):
                cx["exact"][int(r)] = Fl[k]
            return live, Fl, Fl
        nodes = self._nodes_all()
        ig = self._integrate([int(r) for r in live], nodes)
        cx["coarse"] = ig
        lc = np.stack([ig[int(r)]["logI"] for r in live]) if live.size else np.zeros((0, C))
        bd = np.stack([ig[int(r)]["bound"] for r in live]) if live.size else np.zeros((0, C))
        for r in live:
            self.rows[int(r)].update(mu=ig[int(r)]["mu"], sd=ig[int(r)]["sd"])
        return live, lc, bd

    def refine(self, want, tol=EPS_TOL, redo: bool = False) -> None:
        """Phase 2: the live rows among ``want`` (not yet exact, or all of them with ``redo``) refined / widened /
        narrowed until they pass (``eps_step``; ``tol``: nats, a scalar or {row: one per minute of the stage}), and
        integrated."""
        cx = self.ctx
        if self.sigma is None or cx.get("live") is None or cx["live"].size == 0:
            return
        liveset = set(cx["live"].tolist())
        todo = sorted({int(r) for r in want if int(r) in liveset and (redo or int(r) not in cx["exact"])})
        if not todo:
            return
        info = cx["info"]
        info["refined_rows"] += sum(1 for r in todo if r not in cx["exact"])
        tol_of = tol.get if isinstance(tol, dict) else (lambda _r: tol)
        over = cx.setdefault("over", {})
        direct = cx.setdefault("direct", {})
        for r in todo:
            over.pop(r, None)
        cur = todo
        for _round in range(16):
            nodes = self._nodes_all(cur)
            more = self._check(cur, nodes, info, tol_of)
            if not more:
                break
            gone = self._add(more)
            if gone:
                raise RuntimeError(f"{self.key}: refined nodes of rows {gone[:5]} saw no signal")
            cur = sorted({r for r, _ in more})
        else:
            for r in cur:                       # still changing after the last round: not converged either
                over.setdefault(r, "rounds_over")
        nodes = self._nodes_all(todo)
        ig = self._integrate(todo, nodes)
        lev = cx.setdefault("level_of", {})
        for r in todo:
            if r not in over:
                v, b = ig[r]["logI"], ig[r]["bound"]
                slack = BOUND_TOL + np.broadcast_to(np.asarray(tol_of(r), np.float64), v.shape) + 1e-12 * np.abs(b)
                bad = np.flatnonzero(v > b + slack)
                if bad.size:
                    # the integrand peaks between nodes: log L filtered at the interpolant's peaks too (peak_bound)
                    b = peak_bound(nodes[r], self.rows[r]["c"], self.rows[r]["L"], self.sigma, bad,
                                   lambda e, r=r: self._points(r, e))
                    info["bound_refiltered"] = info.get("bound_refiltered", 0) + 1
                    if np.any(v[bad] > b[bad] + slack[bad]):
                        # (v2-oracle-0.9.1) above a bound of filtered values: the interpolant is wrong there
                        over[r] = "bound_over"
                        info["bound_over_events"] = info.get("bound_over_events", 0) + 1
                        q = int(bad[np.argmax(v[bad] - b[bad])])
                        info["bound_over_max"] = max(info.get("bound_over_max", 0.0), float(v[q] - b[q]))
            d = None
            if r in over:
                # (v2-oracle-0.9) no interpolant kept that did not converge: log L filtered at the points themselves
                d = self._direct(r, tol_of(r))
                self._check_direct(d, tol_of(r), over[r])
                info["direct"] = info.get("direct", 0) + 1
                info["direct_points"] = max(info.get("direct_points", 0), int(d["pts"].size))
                info["direct_evals"] = info.get("direct_evals", 0) + int(d["evals"])
                if d.get("local"):      # (v2-oracle-0.9.3) where 0.9.2 raised: local refinement
                    info["direct_local"] = info.get("direct_local", 0) + 1
                core = {"lo": float(d["pts"][0]), "hi": float(d["pts"][-1]), "logI": d["logI"], "sd_min": d["sd_min"],
                        "pts": d["pts"], "g": d["F"] + (-0.5 * (d["pts"] / self.sigma) ** 2 + _lc(self.sigma))[:, None]}
            else:
                st = self.rows[r]
                en = st["c"] + st["L"] * cheb_level(int(st["n"]))[0]                 # +1 .. -1: descending
                core = {"lo": float(en[-1]), "hi": float(en[0]), "logI": ig[r]["logI"],
                        "sd_min": float(np.min(ig[r]["sd_c"])), "pts": en[::-1],
                        "g": (nodes[r] + (-0.5 * (en / self.sigma) ** 2 + _lc(self.sigma))[:, None])[::-1]}
            # (v2-oracle-0.9.3) the rest of the support: scanned, and joined to the domain where it could matter
            dj = self._outside(r, tol_of(r), core, info)
            if dj is not None:
                d = dj
            if d is not None:
                direct[r] = d
                cx["exact"][r] = d["logI"]
                self.rows[r].update(mu=d["mu"], sd=d["sd"])
            else:
                direct.pop(r, None)
                cx["exact"][r] = ig[r]["logI"]
                self.rows[r].update(mu=ig[r]["mu"], sd=ig[r]["sd"])
            lev[r] = int(self.rows[r]["n"])
        c0 = cx["c0"]
        for col, i in cx["snap_idx"].items():
            tb = cx["best"].get(i, {})
            dcol = cx["snaps"].setdefault(col, {})
            for r in todo:
                arr = tb.get(r)
                if arr is None:
                    continue
                ok = np.isfinite(arr)
                st = self.rows[r]
                dcol[r] = {"c": st["c"], "L": st["L"], "f": nodes[r][:, col - c0].copy(), "taus": self.taus[ok],
                           "tau_tot": arr[ok]}
                if r in direct:
                    dcol[r].update(eg=direct[r]["pts"], lg=direct[r]["F"][:, col - c0].copy())

    def snap_at(self, r: int, col: int) -> dict | None:
        """(v2-oracle-0.7) Row r's snapshot at column ``col`` of the stage just done, as ``refine`` makes one at a mark
        but without the shifts' totals: its interval and its log L at the interval's nodes there. None for a row not
        made exact this stage (as at a mark)."""
        cx = self.ctx
        if self.sigma is None or cx is None or int(r) not in cx.get("exact", {}):
            return None
        c0 = cx["c0"]
        if not c0 <= col < cx["Cn"]:
            return None
        cache = cx.setdefault("node_cache", {})
        nd = cache.get(int(r))
        if nd is None:
            nd = cache[int(r)] = self._nodes_all([int(r)])[int(r)]
        st = self.rows[int(r)]
        out = {"c": st["c"], "L": st["L"], "f": nd[:, col - c0].copy()}
        d = cx.get("direct", {}).get(int(r))
        if d is not None:
            out.update(eg=d["pts"], lg=d["F"][:, col - c0].copy())
        return out

    def terms(self) -> np.ndarray:
        """The stage's terms so far [len(rows), Cn] (columns c0.., earlier 0): exact for the refined rows (all rows
        of a DART), the smaller of the coarse value and the bound for the rest."""
        cx = self.ctx
        rows, c0, Cn = cx["rows"], cx["c0"], cx["Cn"]
        out = np.zeros((rows.size, Cn))
        live = cx.get("live", np.zeros(0, np.int64))
        if live.size:
            pos = np.searchsorted(rows, live)
            for k, r in enumerate(live):
                r = int(r)
                v = cx["exact"].get(r)
                if v is None:
                    cg = cx["coarse"][r]
                    v = np.minimum(cg["logI"], cg["bound"])
                out[pos[k], c0:] = v
        return out

    def result(self) -> tuple[np.ndarray, dict]:
        """The stage's terms (``terms``) and its info (with the zone gauge snapshots of the refined rows at the
        marks, info["snaps"][col][row])."""
        cx = self.ctx
        out = self.terms()
        info = cx["info"]
        live = cx.get("live", np.zeros(0, np.int64))
        over = list(cx.get("over", {}).values())
        info["tail_over"] = over.count("tail_over")
        info["quad_over"] = over.count("quad_over")
        info["rounds_over"] = over.count("rounds_over")
        info["res_over"] = over.count("res_over")
        info["bound_over"] = over.count("bound_over")
        info["snaps"] = cx["snaps"]
        info["screened"] = int(live.size - len(cx["exact"]))
        info["levels"] = {}
        for n in cx.get("level_of", {}).values():
            info["levels"][n] = info["levels"].get(n, 0) + 1
        # the shifts' best totals at the last innovation, for a mark next stage before any new innovation
        self.last_best = {}
        if self.state is not None and self.state.get("started"):
            tmp: dict = {}
            self._absorb({0: {"rr": self.state["rr"], "ss": self.state["ss"],
                              "tot": self.state["Lp"] + self.state["lp"]}}, self.ps["row"], tmp)
            self.last_best = tmp.get(0, {})
        return out, info

    def _points(self, r: int, eps: np.ndarray) -> np.ndarray:
        """log L [k, C] of row r at the points eps over this stage's minutes, filtered from the origin in one call
        with the row's current nodes (one set of shifts; the nodes' values are not kept)."""
        cx = self.ctx
        st = self.rows[r]
        en = st["c"] + st["L"] * cheb_level(int(st["n"]))[0]
        e = np.r_[en, np.asarray(eps, np.float64)]
        F = self._filter(np.full(e.size, r, np.int64), e, cx["n_use"], cx["last_idx"], [], {})[0]
        return F[en.size:]

    def _direct(self, r: int, tol) -> dict:
        """``direct_quadrature`` for row r over this stage's minutes: its points filtered from the origin, all in one
        call (no state kept; the row's nodes stay as they are for the next stage). It starts on the union of the
        row's interval at the start of the stage and its last one: an interpolant that did not converge may have
        narrowed the interval onto a feature of its own (v2-oracle-0.8.2's spikes)."""
        cx = self.ctx
        st = self.rows[r]
        c0, L0 = cx.get("iv0", {}).get(r, (st["c"], st["L"]))
        lo, hi = min(c0 - L0, st["c"] - st["L"]), max(c0 + L0, st["c"] + st["L"])

        def evaluate(eps):      # (the points' shift totals at the marks join the row's, for the zone draws)
            F, _tot, _sv, _started = self._filter(np.full(eps.size, r, np.int64), np.asarray(eps, np.float64),
                                                  cx["n_use"], cx["last_idx"], cx["snap_list"], cx["best"])
            return F

        return direct_quadrature(evaluate, 0.5 * (lo + hi), 0.5 * (hi - lo), self.sigma, tol)

    def _check_direct(self, d: dict, tol, why: str) -> None:
        """A direct (or joined) integral above the bound of its own points raises (v2-oracle-0.9.1)."""
        bd = direct_bound(d, self.sigma)
        tq = np.broadcast_to(np.asarray(tol, np.float64), d["logI"].shape)
        if np.any(d["logI"] > bd + BOUND_TOL + tq + 1e-12 * np.abs(bd)):
            q = int(np.argmax(d["logI"] - bd))
            raise RuntimeError(f"{self.key}: a direct eps integral is above the bound of its own points by "
                               f"{float(d['logI'][q] - bd[q]):.3g} nats (column {q} of the stage; {why})")

    def _evaluator(self, r: int):
        """log L [m, C] of row r at points [m] over this stage's minutes, filtered from the origin in one call (one set
        of shifts; their totals at the marks join the row's, for the zone draws), as ``_direct`` filters them."""
        cx = self.ctx

        def evaluate(eps):
            return self._filter(np.full(np.size(eps), r, np.int64), np.asarray(eps, np.float64), cx["n_use"],
                                cx["last_idx"], cx["snap_list"], cx["best"])[0]

        return evaluate

    def _outside(self, r: int, tol, core: dict, info: dict) -> dict | None:
        """(v2-oracle-0.9.3; docs/v2/oracle.md, "v2-oracle-0.9.3") The support outside row r's domain (``core``: its
        ends lo, hi, its integral logI [C], its smallest posterior sd over the stage, its filtered points and the log
        integrand g there, ascending): scanned on each side (``scan_points``, each point filtered from the origin
        with its own shifts), and every region that could carry more than SCAN_FRAC x the tolerance (``scan_flags``,
        shared out over the scanned segments) joins the domain: the hull is integrated by local refinement
        (``_direct_local``) on the domain's points, the scan's points inside it and a dyadic grid across every flagged
        region, all filtered in one call; then the rest is scanned again. None when nothing joined (the domain's
        integral stands), else the joined integral (as ``direct_quadrature``'s). Raises when the scan still flags a
        region after SCAN_ROUNDS joins."""
        sig = self.sigma
        Kc = EPS_MAX_SPAN * sig
        lc = _lc(sig)
        C = core["logI"].shape[0]
        tolv = np.broadcast_to(np.asarray(tol, np.float64), (C,))
        cache = self.ctx.setdefault("scan", {})
        key = (core["lo"], core["hi"], core["pts"].size, core["logI"].tobytes())
        hit = cache.get(r)
        if hit is not None and hit[0] == key and np.all(tolv >= hit[1]):
            return hit[2]
        lo, hi, logI, sd_min, pts_in, g_in = core["lo"], core["hi"], core["logI"], core["sd_min"], core["pts"], core["g"]
        joined = None
        for rnd in range(SCAN_ROUNDS + 1):
            h0 = max(sd_min, SCAN_MIN_STEP * sig)
            pl = scan_points(lo, -1, h0, -Kc, SCAN_MAX_STEP * sig)
            ph = scan_points(hi, +1, h0, Kc, SCAN_MAX_STEP * sig)
            m = pl.size + ph.size
            if m == 0:
                break
            ps = np.r_[pl, ph]
            G = self._filter(np.full(m, r, np.int64), ps, self.ctx["n_use"], self.ctx["last_idx"], [], {},
                             shared=False)[0] + (-0.5 * (ps / sig) ** 2 + lc)[:, None]
            info["scan_rows"] = info.get("scan_rows", 0) + 1
            info["scan_points"] = info.get("scan_points", 0) + int(m)
            thr = logI + np.log(SCAN_FRAC * tolv) - math.log(m)
            flags = scan_flags(lo, g_in[0], pl, G[:pl.size], thr) + scan_flags(hi, g_in[-1], ph, G[pl.size:], thr)
            if not flags:
                break
            if rnd == SCAN_ROUNDS:
                raise RuntimeError(f"{self.key}: the scan outside a row's eps domain still flags {len(flags)} regions "
                                   f"after {SCAN_ROUNDS} joins")
            nlo = min(lo, min(a for a, _ in flags))
            nhi = max(hi, max(b for _, b in flags))
            parts = [pts_in, ps[(ps >= nlo) & (ps <= nhi)]] + [_dyadic_points(a, b, DIRECT_WIN) for a, b in flags]
            pts0 = np.unique(np.clip(np.concatenate(parts), nlo, nhi))
            evaluate = self._evaluator(r)
            F = np.asarray(evaluate(pts0), np.float64)
            g0 = F + (-0.5 * (pts0 / sig) ** 2 + lc)[:, None]
            joined = _direct_local(evaluate, pts0, F, g0, None, tol, sig, 0, 0, int(pts0.size))
            self._check_direct(joined, tol, "scan_join")
            info["scan_joined"] = info.get("scan_joined", 0) + 1
            info["scan_join_points"] = max(info.get("scan_join_points", 0), int(joined["pts"].size))
            lo, hi, logI, sd_min = float(joined["pts"][0]), float(joined["pts"][-1]), joined["logI"], joined["sd_min"]
            pts_in = joined["pts"]
            g_in = joined["F"] + (-0.5 * (pts_in / sig) ** 2 + lc)[:, None]
        cache[r] = (key, tolv.copy(), joined)
        return joined

    def _check(self, rs: list[int], nodes: dict, info, tol_of) -> list[tuple[int, int | None]]:
        """Rows among ``rs`` that need more nodes: [(row, None)]. Their nodes start over: a new level, as a new
        interval, is filtered from the origin for all of the row's nodes in one call (v2-oracle-0.9: one set of
        shifts for all of them; up to 0.8.2 a refined level added only its new nodes, filtered in another call).
        A row that cannot go on ("tail_over", "quad_over", "res_over") is noted for ``direct_quadrature``."""
        more = []
        grp = [r for r in rs if r in nodes]
        if not grp:
            return more
        ig = self._integrate(grp, nodes)
        over = self.ctx.setdefault("over", {})
        for r in grp:
            st = self.rows[r]
            n = nodes[r].shape[0]
            act, c, L, n2 = eps_step(st["c"], st["L"], n, ig[r], self.sigma, tol_of(r))
            if act in ("tail_over", "quad_over", "res_over"):
                over[r] = act
            elif act != "ok":
                k = {"refine": "refined", "widen": "widened", "narrow": "narrowed"}[act]
                info[k] = info.get(k, 0) + 1
                st.update(c=c, L=L, n=n2)
                more.append((r, None))
        if more:                    # one subset for all of them (the same as one per row)
            self._subset(np.flatnonzero(~np.isin(self.ps["row"], [r for r, _ in more])))
        return more


# ============================================================================ zone outcomes

M_HIGH = 256                  # topped-up prior draws for a row holding >= W_HIGH of the posterior (and the most
W_HIGH = 0.01                 # conditional draws one set gets)
TOP_MASS = 1.0 - 1e-4         # rows holding this much of the posterior use the zone gauges' data (importance
                              # weights or conditional draws); the rest keep their packed prior draws
REFRESH_MASS = 0.999          # at a mark, the rows holding this much of a zone's dynamic weight (at most
REFRESH_MAX_ROWS = 16         # REFRESH_MAX_ROWS) share COND_BUDGET conditional draws in proportion to weight
COND_BUDGET = 256
COND_MIN = 16
ESS_REFRESH = 0.5             # a conditional set is redrawn at a mark once its ESS falls below this share of its draws
                              # (0.7: any set, at any minute; a prior set is always redrawn at a mark)
DYN_MAX_ROWS = 256            # at most this many rows per zone and stage get their own importance-weighted set (by
                              # weight); the visible weight left over (stats "uncovered_max", the largest share of
                              # one oracle's posterior) is corrected by the sampled tail below
TAIL_DRAWS = 256              # the tail: rows drawn (with replacement, in proportion to their visible weight) from the
                              # rows beyond the cap; their importance-weighted sets give an unbiased (Hansen-Hurwitz)
                              # estimate of the tail's correction to the packed draws, its variance added to p_se
TAU_KEEP_NATS = 30.0          # shifts this far below the row's best at the mark are left out of the draw
TAU_SCREEN_NATS = 50.0        # off a mark (0.7; no shift totals there): shifts whose exact log-likelihood at the
                              # posterior median of eps is this far below the best are left out of the draw
TRUTH_BATCH = 4096            # draws per zone-truth call (memory; truth_batch is row by row; 8192 until v2-catconv-2)
POST_PAD_MIN = 120            # draws' series run this far past the outcome window; later gauge data are left out of
                              # the weights (their correlation with the window's latent is below e^-4.5)


def draw_tables(fl: np.ndarray, tz: np.ndarray, te: np.ndarray, w: np.ndarray, t_min: np.ndarray,
                grid_min: np.ndarray, horizon_min: float) -> dict:
    """Weighted sums over draws of the table indicators, per threshold: {key: [3, C]} for a1, a2, a3, apost, ok, p,
    sc (scored), with w [n, C] the draws' weights at the minutes t_min [C] (on the episode grid ``grid_min``)."""
    from . import zoneint as ZI

    C = t_min.size
    out = {k: np.zeros((3, C)) for k in ("a1", "a2", "a3", "apost", "ok", "p", "sc")}
    if fl.size == 0:
        return out
    obs = (fl & ZI.F_OBSERVED) != 0
    cens = (fl & ZI.F_CENSORED) != 0
    for k in range(3):
        reached = ((fl >> k) & 1) != 0
        scored = obs & (~cens | reached)
        out["sc"][k] = (w * scored[:, None]).sum(axis=0)
        sr = scored & reached
        if not sr.any():
            continue
        ws = w[sr]
        tzk = tz[sr].astype(np.float64)
        tek = te[sr, k].astype(np.float64)
        tek = np.where(tek == ZI.NO_TIME, horizon_min, tek)
        out["p"][k] = ws.sum(axis=0)
        lead = tzk[:, None] - t_min[None, :]
        for key, (lo, hi) in zip(("a1", "a2", "a3"), O.LEAD_BINS_MIN, strict=True):
            out[key][k] = (ws * ((lead >= lo) & (lead <= hi))).sum(axis=0)
        npost = np.maximum(np.searchsorted(grid_min, tek, side="right") - np.searchsorted(grid_min, tzk, side="left"),
                           1)
        post = (t_min[None, :] >= tzk[:, None]) & (t_min[None, :] <= tek[:, None])
        out["apost"][k] = (ws * post / npost[:, None]).sum(axis=0)
        out["ok"][k] = (ws * (t_min[None, :] <= tek[:, None])).sum(axis=0)
    return out


_SUMMARY: dict = {}


def zone_summary(zp, horizon_min: float, chunk: int = 2000) -> dict:
    """The packed prior draws' per (row, zone) summary (``ZoneEngine.summary``) for the whole catalogue, float32,
    computed once per process (and cached in the prior's directory)."""
    from . import zoneint as ZI

    key = (str(zp.path), float(horizon_min))
    if key in _SUMMARY:
        return _SUMMARY[key]
    path = zp.path / f"summary_h{round(horizon_min)}.npz"
    if path.exists():
        with np.load(path) as f:
            out = {k: f[k] for k in ("sc", "p", "tzmin", "temax")}
        _SUMMARY[key] = out
        return out
    N, Z, _ = zp.flags.shape
    out = {"sc": np.zeros((N, Z, 3), np.float32), "p": np.zeros((N, Z, 3), np.float32),
           "tzmin": np.full((N, Z), np.inf, np.float32), "temax": np.full((N, Z), -np.inf, np.float32)}
    for a in range(0, N, chunk):
        b = min(N, a + chunk)
        fl = np.asarray(zp.flags[a:b])
        tz = np.asarray(zp.tz[a:b])
        te = np.asarray(zp.te[a:b])
        obs = (fl & ZI.F_OBSERVED) != 0
        cens = (fl & ZI.F_CENSORED) != 0
        any_r = (fl & 7) != 0
        temax = np.full((b - a, Z), -np.inf, np.float32)
        for k in range(3):
            reached = ((fl >> k) & 1) != 0
            scored = obs & (~cens | reached)
            out["sc"][a:b, :, k] = scored.mean(axis=2)
            out["p"][a:b, :, k] = (scored & reached).mean(axis=2)
            tek = np.where(te[..., k] == ZI.NO_TIME, horizon_min, te[..., k]).astype(np.float32)
            temax = np.maximum(temax, np.where(reached, tek, -np.inf).max(axis=2))
        out["tzmin"][a:b] = np.where(any_r, tz.astype(np.float32), np.inf).min(axis=2)
        out["temax"][a:b] = temax
    tmp = path.with_name(path.name + ".tmp.npz")
    try:
        np.savez(tmp, **out)
        tmp.replace(path)
    except OSError:
        pass
    _SUMMARY[key] = out
    return out


def _ess(logw: np.ndarray) -> float:
    w = np.exp(logw - logw.max())
    w /= w.sum()
    return 1.0 / float((w * w).sum())


def mix_resp(r: np.ndarray, sigma: np.ndarray, lam: np.ndarray, logw: np.ndarray) -> np.ndarray:
    """[..., K] the component responsibilities of r under ``mix_loglik``'s mixture."""
    lam = np.asarray(lam, np.float64)
    a = logw - np.log(lam) - 0.5 * (r[..., None] / (sigma[..., None] * lam)) ** 2
    a = a - a.max(axis=-1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(axis=-1, keepdims=True)


def mix_loglik(r: np.ndarray, sigma: np.ndarray, lam: np.ndarray, logw: np.ndarray) -> np.ndarray:
    """log sum_c w_c N(r; 0, (lam_c sigma)^2) + log sigma + log sqrt(2 pi) (v2-oracle-0.8; r and sigma broadcast,
    logw [..., K] broadcast against r[..., None])."""
    lam = np.asarray(lam, np.float64)
    a = logw - np.log(lam) - 0.5 * (r[..., None] / (sigma[..., None] * lam)) ** 2
    mx = a.max(axis=-1)
    return mx + np.log(np.exp(a - mx[..., None]).sum(axis=-1))


class DrawSet:
    """Draws of one (row, zone)'s zone residual: outcomes (fl, tz, te), scaled series S on lattice minutes [ka, hi]
    (for importance weights; innovations reading a minute past hi are left out of the weights, see POST_PAD_MIN) and
    log weights after the first i_done innovations. kind "prior" (the catalogue's packed draws, regenerated, plus
    the top-up) or "cond" (conditional at column ``col``)."""

    __slots__ = ("M", "S", "col", "ess0", "fl", "hi", "i_done", "k1", "ka", "kind", "logw", "run_ess", "run_i",
                 "run_lw", "strat", "te", "tz")

    def __init__(self, kind, col, fl, tz, te, S, ka, i_done, k1, strat=None, logw=None):
        self.kind, self.col, self.k1, self.strat = kind, col, int(k1), strat
        self.fl, self.tz, self.te = fl, tz, te
        self.S, self.ka = S, ka
        self.hi = ka + S.shape[1] - 1
        self.M = S.shape[0]
        # (v2-oracle-0.8 with MIX_IS: a conditional set starts with importance weights; ess0, its ESS then, is what
        # a refresh compares against: M with equal weights)
        self.logw = np.zeros(self.M) if logw is None else np.asarray(logw, np.float64)
        self.ess0 = float(self.M) if logw is None else _ess(self.logw)
        self.i_done = i_done
        self.run_lw, self.run_i, self.run_ess = None, i_done, None

    def loglik(self, seq: dict, i0: int, i1: int) -> np.ndarray:
        """[M, i1 - i0]: each draw's log-likelihood (up to a draw-free constant) of innovations i0..i1-1 (0 for an
        innovation reading a minute past hi)."""
        lags = seq["lags_k"][i0:i1]
        V = np.zeros((self.M, lags.shape[0]))
        use = lags.max(axis=1) <= self.hi
        if not use.any():
            return V
        coef = seq["coef"][i0:i1]
        u = seq["u"][i0:i1]
        sig = seq["sigma"][i0:i1]
        for lag in range(lags.shape[1]):
            j = lags[:, lag] - self.ka
            ok = use & (j >= 0)
            V[:, ok] += coef[ok, lag][None, :] * self.S[:, j[ok]]
        if "mix_lam" in seq:                     # (v2-oracle-0.8: the scale mixture, up to a draw-free constant)
            out = mix_loglik(u[None, :] - V, sig[None, :], seq["mix_lam"], seq["mix_logw"][i0:i1][None])
        else:
            out = -0.5 * ((u[None, :] - V) ** 2) / (sig * sig)[None, :]
        out[:, ~use] = 0.0
        return out

    def weight(self, seq: dict, upto: int) -> None:
        """Absorb innovations [i_done, upto) into the log weights."""
        if upto > self.i_done:
            self.logw = self.logw + self.loglik(seq, self.i_done, upto).sum(axis=1)
            self.i_done = upto

    def weights_at(self, seq: dict, last_idx: np.ndarray) -> np.ndarray:
        """Normalised weights [M, C] at minutes whose last visible innovation is last_idx [C]."""
        last_idx = np.asarray(last_idx, np.int64)
        lw = np.repeat(self.logw[:, None], last_idx.size, axis=1)
        hi = int(last_idx.max()) + 1 if last_idx.size else 0
        if hi > self.i_done:
            cs = np.cumsum(self.loglik(seq, self.i_done, hi), axis=1)
            j = last_idx - self.i_done
            ok = j >= 0
            lw[:, ok] += cs[:, j[ok]]
        lw -= lw.max(axis=0, keepdims=True)
        w = np.exp(lw)
        return w / w.sum(axis=0, keepdims=True)

    def ess_at(self, seq: dict, li: int) -> float:
        """The ESS of the weights at a minute whose last visible innovation is li (as ``weights_at``), from a running
        sum of the log-likelihoods (v2-oracle-0.7 checks it at every minute; ``logw`` and ``i_done``, from which the
        tables' weights are computed, are left as they are)."""
        if self.run_lw is None:
            self.run_lw, self.run_i = self.logw.copy(), self.i_done
        hi = int(li) + 1
        if hi > self.run_i:
            self.run_lw = self.run_lw + self.loglik(seq, self.run_i, hi).sum(axis=1)
            self.run_i = hi
            self.run_ess = None
        if self.run_ess is None:
            w = np.exp(self.run_lw - self.run_lw.max())
            w /= w.sum()
            self.run_ess = 1.0 / float((w * w).sum())
        return self.run_ess

    def settled(self, t_now: float) -> bool:
        """True when no later data can move this set's table entries from minute t_now on: a conditional set, the
        zone's window (lattice minute k1) already over, and every draw giving the same table indicators (the same
        flags, and every reached threshold's T_z and T_end past). A prior set is never settled (a conditional draw
        may reach what no prior draw does), nor is a set while the window is open (a later wave may reach a
        threshold or move T_end)."""
        from . import zoneint as ZI

        if self.kind != "cond" or t_now <= self.k1:
            return False
        if np.any(self.fl != self.fl[0]):
            return False
        if (int(self.fl[0]) & 7) == 0:
            return True
        reached = [k for k in range(3) if (int(self.fl[0]) >> k) & 1]
        te = self.te[:, reached]
        return bool(np.all(self.tz < t_now) and np.all((te != ZI.NO_TIME) & (te < t_now)))


class ZoneEngine:
    """The zone outcome predictive of one episode (module docstring): per zone, per row, the catalogue's prior draws,
    importance-weighted by the zone gauge's visible data, or draws conditioned on those data, and the tables."""

    def __init__(self, cat: O.Catalogue, store, zones: list[dict], zprior, zone_streams: dict, p: Dz.ClassParams,
                 fg: np.ndarray, sigma_eps: float, cat_seed: int, origin: float, grid: np.ndarray, horizon: float,
                 seed: int, refresh_any: bool = REFRESH_ANY):
        from . import zoneint as ZI

        self.ZI = ZI
        self.refresh_any = bool(refresh_any)
        self.cat, self.store, self.zones, self.zp = cat, store, zones, zprior
        self.p, self.fg, self.sigma, self.cat_seed = p, np.asarray(fg, np.float64), sigma_eps, int(cat_seed)
        self.origin, self.grid, self.horizon = origin, grid, horizon
        self.grid_min = np.rint((grid - origin) / 60.0)
        self.horizon_min = (horizon - origin) / 60.0
        self.seed = int(seed)
        self.Z = len(zones)
        self.K = store.t_s.size
        self.streams = zone_streams                 # zone -> Stream (its truth gauge) or absent
        self.seq, self.m = {}, {}
        for z, st in zone_streams.items():
            sq = O.disc_sequence([st], origin)
            if sq is None:
                continue
            self.seq[z] = sq
            self.m[z] = np.searchsorted(grid, sq["avail"], side="left")
        self._x: dict[tuple[int, int], np.ndarray] = {}    # (row, zone) -> series [K] (unscaled)
        self.sets: dict[tuple[int, int], DrawSet] = {}
        self.topup: dict[tuple[int, int], tuple] = {}   # (row, zone) -> static top-up outcomes (fl, tz, te)
        self.stats = {"cond_sets": 0, "prior_sets": 0, "topups": 0, "draws": 0, "truth_calls": 0,
                      "latent_factors": 0, "refresh_skipped_settled": 0, "refresh_skipped_ess": 0, "refresh_any": 0,
                      "refresh_no_snapshot": 0, "mix_reweights": 0, "gibbs_sweeps": 0, "gibbs_mh_accept": 0,
                      "ess0_min": None, "sets_s": 0.0, "truth_s": 0.0, "tables_s": 0.0,
                      "ess_min_cond": None, "p_se_max": 0.0, "tail_rows": 0, "tail_se_max": 0.0}
        ZI.check_params(p)
        self.look = (max(1, Dz.ENV_HALF) if p.residual_on() else 1) + Dz.base_half(p)
        self.tau_min = int(Dz.tau_support(p, float(self.K)).min())
        # the first column each row's signal can be visible at each zone gauge (vectorised over the catalogue)
        self.vis_col: dict[int, np.ndarray] = {}
        C = grid.size
        for z, sq in self.seq.items():
            zz = zones[z]
            Uz = store.G[zz["kind"]][:, zz["row"], :].astype(np.float64)
            rf = O.row_first(cat, O.unit_first(Uz))
            i = np.searchsorted(sq["lags_k"][:, 0] + self.look, np.minimum(rf, 10 ** 9) + self.tau_min, side="left")
            ok = i < sq["lags_k"].shape[0]
            vc = np.full(cat.n, C, np.int64)
            vc[ok] = np.minimum(self.m[z][i[ok]], C)
            self.vis_col[z] = vc

    # ---------------------------------------------------------------- per row data
    def xz(self, r: int, z: int) -> np.ndarray:
        """Row r's unperturbed series at zone z's gauge (or point) [K] (a small cache)."""
        key = (r, z)
        v = self._x.get(key)
        if v is None:
            u, s = self.cat.scenario_slip(r)
            zz = self.zones[z]
            v = self.store.series_sparse(u, s, zz["kind"], [zz["row"]])[0].astype(np.float64)
            if len(self._x) > 4096:
                self._x.clear()
            self._x[key] = v
        return v

    def summary(self, rows: np.ndarray) -> dict:
        """For rows [R]: per zone and threshold the packed draws' fractions scored and scored-and-reached [R, Z, 3],
        the earliest T_z and latest T_end over reaching draws [R, Z] (minutes; +inf / -inf when none reach)."""
        sm = zone_summary(self.zp, self.horizon_min)
        rows = np.asarray(rows, np.int64)
        return {k: v[rows].astype(np.float64) for k, v in sm.items()}

    def release(self, rows: np.ndarray) -> None:
        """Between stages (memory): the draw sets of rows not among the next stage's ``rows`` (no stage uses them
        again: the kept rows only shrink; ``stage`` dropped them one stage later)."""
        keep = set(np.asarray(rows, np.int64).tolist())
        for key in [k for k in self.sets if k[0] not in keep]:
            del self.sets[key]

    def _window(self, r: int, z: int) -> tuple[int, int, int, float]:
        x = self.xz(r, z)
        eta = float(self.zp.etas[r, z])
        k0, k1 = self.ZI.zone_window(eta)
        return self.ZI.prior_start(x, self.p, k0), k1, k0, eta

    def open_zones(self, U: np.ndarray, t_now: float) -> set[int]:
        """Zones whose gauge's data can still move a table entry of some row of U from minute t_now on (a row
        whose signal reaches the gauge in the episode and whose draws are not settled)."""
        out = set()
        for z in self.seq:
            for r in np.asarray(U, np.int64):
                ds = self.sets.get((int(r), z))
                if ds is None and self.vis_col[z][int(r)] >= self.grid.size:
                    continue
                if ds is None or not ds.settled(t_now):
                    out.add(z)
                    break
        return out

    def _data_hi(self, z: int, col: int) -> int:
        """The newest lattice minute the zone gauge's innovations visible at column ``col`` read (-1 if none)."""
        upto = int(np.searchsorted(self.m[z], col, side="right"))
        return int(self.seq[z]["lags_k"][:upto].max()) if upto else -1

    # ---------------------------------------------------------------- draws
    def _prior_series(self, r: int, z: int, M: int, hi: int) -> np.ndarray:
        ZI = self.ZI
        x = self.xz(r, z)
        ka = self._window(r, z)[0]
        hi = max(hi, ka)
        rid = int(self.cat.index[r])
        S, _ = ZI.prior_series(ZI.prior_rng(self.cat_seed, rid, z), x, self.p, self.zp.M, float(self.fg[z]),
                               self.sigma, k_range=(ka, hi))
        if M > self.zp.M:
            St, _ = ZI.prior_series(ZI.prior_rng(self.cat_seed, rid, z, extra=1), x, self.p, M - self.zp.M,
                                    float(self.fg[z]), self.sigma, k_range=(ka, hi))
            S = np.vstack([S, St])
        return S

    def _need_topups(self, pairs: list[tuple[int, int]]) -> None:
        """Static top-up outcomes (prior draws M0..M_HIGH, V1's truth over the whole window) for (row, zone) pairs,
        batched."""
        ZI = self.ZI
        todo = [(r, z) for r, z in pairs if (r, z) not in self.topup]
        if not todo:
            return
        n_add = M_HIGH - self.zp.M

        def items():
            for r, z in todo:
                ka, k1, _, eta = self._window(r, z)
                rid = int(self.cat.index[r])
                S, _ = ZI.prior_series(ZI.prior_rng(self.cat_seed, rid, z, extra=1), self.xz(r, z), self.p, n_add,
                                       float(self.fg[z]), self.sigma, k_range=(ka, k1))
                yield S, eta, ka

        res = self._truth(items())
        for (r, z), out in zip(todo, res, strict=True):
            self.topup[(r, z)] = out
        self.stats["topups"] += len(todo)

    def _truth(self, items, batch: int = TRUTH_BATCH) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Packed V1 truth (fl, tz, te) of each item (S [m, n] series from lattice minute ka, its ETA), batched over
        items (at most ``batch`` draws per call)."""
        ZI = self.ZI
        t0 = time.perf_counter()
        out: list = []
        buf: list = []

        def flush():
            if not buf:
                return
            n = max(S.shape[1] for S, _, _ in buf)
            m = sum(S.shape[0] for S, _, _ in buf)
            X = np.zeros((m, n))
            eta = np.empty(m)
            k0 = np.empty(m, np.int64)
            a = 0
            for S, e, ka in buf:
                X[a:a + S.shape[0], :S.shape[1]] = S
                eta[a:a + S.shape[0]] = e
                k0[a:a + S.shape[0]] = ka
                a += S.shape[0]
            f, t, te = ZI.pack(ZI.truth_batch(X, eta, k0=k0, lite=True, K_full=self.K))
            self.stats["truth_calls"] += 1
            a = 0
            for S, _, _ in buf:
                out.append((f[a:a + S.shape[0]], t[a:a + S.shape[0]], te[a:a + S.shape[0]]))
                a += S.shape[0]
            buf.clear()

        cnt = 0
        for S, e, ka in items:
            buf.append((S, e, ka))
            cnt += S.shape[0]
            if cnt >= batch:
                flush()
                cnt = 0
        flush()
        self.stats["truth_s"] += time.perf_counter() - t0
        return out

    def _prior_set(self, r: int, z: int, M: int, hi: int) -> DrawSet:
        """The catalogue's packed draws of (r, z) regenerated (plus the top-up when M > M0), series to minute hi."""
        ka, k1, _, _ = self._window(r, z)
        S = self._prior_series(r, z, M, hi)
        fl = np.asarray(self.zp.flags[r, z])
        tz = np.asarray(self.zp.tz[r, z])
        te = np.asarray(self.zp.te[r, z])
        if M > self.zp.M:
            flt, tzt, tet = self.topup[(r, z)]
            fl, tz, te = np.r_[fl, flt], np.r_[tz, tzt], np.vstack([te, tet])
        self.stats["prior_sets"] += 1
        return DrawSet("prior", -1, fl, tz, te, S, ka, 0, k1)

    def _tail_sample(self, U: np.ndarray, drop: np.ndarray, wvis: np.ndarray, z: int, c0: int,
                     hi_d: int) -> list[tuple[int, DrawSet, int, float]]:
        """TAIL_DRAWS rows drawn with replacement from the positions ``drop`` (of U), with probability in proportion
        to their visible weight (wvis [len(drop), C], summed over the stage's columns), each with its prior set
        (importance-weighted later, like a covered row's): [(row pos, set, multiplicity, probability)]. Seeded by
        the episode, the zone and the stage."""
        a = wvis.sum(axis=1)
        tot = float(a.sum())
        if not tot > 0.0:
            return []
        pi = a / tot
        rng = np.random.default_rng([self.seed, 0x7A11, int(z), int(c0)])
        j = rng.choice(drop.size, size=TAIL_DRAWS, p=pi)
        uq, mult = np.unique(j, return_counts=True)
        out = []
        for jj, mm in zip(uq, mult, strict=True):
            q = int(drop[jj])
            r = int(U[q])
            _, k1, _, _ = self._window(r, z)
            need_hi = min(hi_d, k1 + POST_PAD_MIN)
            ds = self.sets.get((r, z))
            if ds is None or (ds.kind == "prior" and ds.hi < need_hi):
                ds = self._prior_set(r, z, self.zp.M if ds is None else ds.M, need_hi)
                self.sets[(r, z)] = ds
            out.append((q, ds, int(mm), float(pi[jj])))
        self.stats["tail_rows"] += len(out)
        return out

    def _mix_sigma(self, gls: dict, taus: np.ndarray, lpt: np.ndarray, a: float, sig: np.ndarray, lam: np.ndarray,
                   lwm: np.ndarray) -> np.ndarray:
        """v2-oracle-0.8: the proposal's innovation sds for a conditional refresh under the scale-mixture noise. EM
        at the mode (the best shift at signal scale a, the posterior median's): the residuals at the latent's
        posterior mean, each one's expected precision factor q = E[1 / lam^2] under the mixture, sd sigma / sqrt(q)
        where q < 1 - MIX_FLAG (the core sd elsewhere), the latents reweighted, MIX_EM_ITERS passes. The gls are
        left reweighted to the returned sds."""
        cur = sig.copy()
        for _ in range(MIX_EM_ITERS):
            facs = {t: gls[t].factor(a) for t in gls}
            self.stats["latent_factors"] += len(facs)
            ll = np.array([facs[int(t)]["loglik"] for t in taus]) + lpt
            tb = int(taus[int(np.argmax(ll))])
            res = gls[tb].residuals(facs[tb], a)
            q = mix_resp(res, sig, lam, lwm) @ (1.0 / lam ** 2)
            new = np.where(q < 1.0 - MIX_FLAG, sig / np.sqrt(np.maximum(q, 1e-300)), sig)
            if np.array_equal(new, cur):
                break
            cur = new
            for gl in gls.values():
                gl.reweight(cur)
            self.stats["mix_reweights"] += 1
        return cur

    def _gibbs_draws(self, gls: dict, taus: np.ndarray, lpt: np.ndarray, a: float, m: int,
                     rng: np.random.Generator, sig: np.ndarray, lam: np.ndarray, lwm: np.ndarray,
                     q: np.ndarray | None = None) -> np.ndarray:
        """v2-oracle-0.8 with MIX_GIBBS: m draws of the latent's series [m, n_out] at signal scale a from a Gibbs
        chain on (indicators c, shift, latent): given c each innovation is Gaussian with sd lam_c sigma. Each sweep:
        the shift by an independence Metropolis-Hastings step on its posterior given c (the latent integrated,
        ``GaugeLatent.factor``), proposed from q over ``taus`` (the caller's shift posterior at this scale under the
        chain's start; all shifts' factors are then not needed); the latent from its Gaussian conditional given the
        shift and c; each c_i from its posterior given the draw's residual. Exact in the limit of the chain (each step
        leaves the posterior invariant). The chain starts from the gls' current sds (the EM's, or the previous
        stratum's state) and gives one draw per sweep after MIX_GIBBS_BURN sweeps; a latent is reweighted only when
        its shift is visited (stats "gibbs_mh_accept" counts accepted moves)."""
        lw_lam = np.log(lam)
        if q is None:
            q = np.full(taus.size, 1.0 / taus.size)
        lq = np.log(np.maximum(q, 1e-300))
        cur_s = None                              # the chain's sds (None: the gls' own, as handed over)
        stamp = {int(t): 0 for t in taus}
        ver = 0
        facs: dict = {}

        def fac(j):
            t = int(taus[j])
            if stamp[t] != ver:
                gls[t].reweight(cur_s)
                stamp[t] = ver
                facs.pop(t, None)
            if t not in facs:
                facs[t] = gls[t].factor(a)
                self.stats["latent_factors"] += 1
            return facs[t]

        j = int(rng.choice(taus.size, p=q))
        out = []
        for sweep in range(MIX_GIBBS_BURN + m):
            if taus.size > 1:
                k = int(rng.choice(taus.size, p=q))
                if k != j:
                    lr = (fac(k)["loglik"] + lpt[k] - lq[k]) - (fac(j)["loglik"] + lpt[j] - lq[j])
                    if math.log(max(rng.random(), 1e-300)) < lr:
                        j = k
                        self.stats["gibbs_mh_accept"] = self.stats.get("gibbs_mh_accept", 0) + 1
            xs, res = gls[int(taus[j])].draw(rng, fac(j), 1, a=a)
            lc = lwm - lw_lam[None, :] - 0.5 * (res[0][:, None] / (sig[:, None] * lam[None, :])) ** 2
            pc = np.exp(lc - lc.max(axis=1, keepdims=True))
            pc /= pc.sum(axis=1, keepdims=True)
            c = (rng.random(pc.shape[0])[:, None] > np.cumsum(pc, axis=1)[:, :-1]).sum(axis=1)
            cur_s = sig * lam[c]
            ver += 1
            self.stats["gibbs_sweeps"] += 1
            if sweep >= MIX_GIBBS_BURN:
                out.append(xs[0])
        for t, v in stamp.items():                # (the next stratum starts from this chain's state)
            if v != ver:
                gls[t].reweight(cur_s)
        return np.array(out).reshape(m, -1)

    def _cond_series(self, r: int, z: int, col: int, snap: dict,
                     M: int) -> tuple[np.ndarray, int, np.ndarray, np.ndarray | None] | None:
        """Series [M, n] (from lattice minute ka) drawn from (r, z)'s exact conditional given the zone gauge's data
        visible at ``col``, and each draw's eps stratum: eps stratified over its posterior at the mark (the row's
        interpolant; K_st equal-mass strata, one eps per stratum, uniform within it and independent between strata,
        so the estimate is unbiased and the strata independent), the shift from its posterior given eps, the
        Gaussian latent from its conditional (``zoneint.GaugeLatent``). The shifts: those within TAU_KEEP_NATS of the
        best total of the snapshot's filter (a mark); a snapshot without totals (v2-oracle-0.7, off a mark) puts
        every shift of the row's support in, screened by its exact log-likelihood at the posterior median of eps
        (TAU_SCREEN_NATS). Under the scale-mixture noise (v2-oracle-0.8) the shift and the latent come from the
        Gaussian conditional with the EM sds (``_mix_sigma``: each innovation's sd inflated by its expected precision
        factor at the mode, as a variational posterior does), eps as above from the station filter's posterior. The
        last item: None (equal weights), or with MIX_IS the draws' log importance weights against the mixture:
        prior(eps) / proposal(eps) (the stratified interpolant's density) times the proposal's normaliser over the
        shifts given eps times, per innovation, mixture density over proposal density of the draw's residual."""
        ZI = self.ZI
        sq = self.seq[z]
        upto = int(np.searchsorted(self.m[z], col, side="right"))
        if upto == 0:
            return None
        x = self.xz(r, z)
        ka, k1, _, _ = self._window(r, z)
        kd = self._data_hi(z, min(col + REFRESH_MIN, self.grid.size - 1))
        hi = min(self.K - 1, max(k1, kd) + POST_PAD_MIN)
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([self.seed, int(self.cat.index[r]), z,
                                                                          int(col)])))
        K_st = max(1, min(8, M // 8))
        eg, cdf = eps_posterior_grid(snap["f"], snap["c"], snap["L"], self.sigma, snap.get("eg"), snap.get("lg"))
        uu = (np.arange(K_st) + rng.random(K_st)) / K_st
        eps_k = np.interp(uu, cdf, eg)
        T = int(Dz.arrival_index(x))

        def latent(t):
            return ZI.GaugeLatent(x, self.p, int(t), sq["lags_k"][:upto], sq["coef"][:upto], sq["u"][:upto],
                                  sq["sigma"][:upto], (ka, hi))

        a_med = float(self.fg[z]) * math.exp(float(np.interp(0.5, cdf, eg)))
        mix = "mix_lam" in sq
        if mix:
            lam, lwm, sig = sq["mix_lam"], sq["mix_logw"][:upto], sq["sigma"][:upto]

        tt = snap.get("tau_tot")
        if tt is not None:
            taus = snap["taus"][tt >= tt.max() - TAU_KEEP_NATS]
            lpt = Dz.tau_logpmf(self.p, np.array([T]), taus)[0]
            gls = {int(t): latent(t) for t in taus}
            if mix:
                sig_p = self._mix_sigma(gls, taus, lpt, a_med, sig, lam, lwm)
        else:
            ts = Dz.tau_support(self.p, float(self.K))
            lp = Dz.tau_logpmf(self.p, np.array([T]), ts)[0]
            ts, lp = ts[np.isfinite(lp)], lp[np.isfinite(lp)]
            gall = {int(t): latent(t) for t in ts}
            if mix:                          # (the shifts screened under the proposal's sds, not the core's)
                sig_p = self._mix_sigma(gall, ts, lp, a_med, sig, lam, lwm)
            ll = np.array([gall[int(t)].factor(a_med)["loglik"] for t in ts]) + lp
            self.stats["latent_factors"] += int(ts.size)
            keep = ll >= ll.max() - TAU_SCREEN_NATS
            taus, lpt = ts[keep], lp[keep]
            gls = {int(t): gall[int(t)] for t in taus}
        wts = mix and MIX_IS and not MIX_GIBBS
        if wts:
            dens = np.diff(cdf) / np.maximum(np.diff(eg), 1e-300)        # the proposal's density of eps per interval
        per = [M // K_st + (1 if k < M % K_st else 0) for k in range(K_st)]
        S_parts, lab, lw_parts = [], [], []
        for kst, (e, m_k) in enumerate(zip(eps_k, per, strict=True)):
            a = float(self.fg[z]) * math.exp(float(e))
            facs = {t: gls[t].factor(a) for t in gls}
            self.stats["latent_factors"] += len(facs)
            ll = np.array([facs[int(t)]["loglik"] for t in taus]) + lpt
            pt = np.exp(ll - ll.max())
            pt /= pt.sum()
            if mix and MIX_GIBBS:
                if m_k:
                    S_parts.append(a * self._gibbs_draws(gls, taus, lpt, a, m_k, rng, sig, lam, lwm, pt))
                    lab.append(np.full(m_k, kst, np.int64))
                continue
            cnt = rng.multinomial(m_k, pt)
            if wts:
                j = int(np.clip(np.searchsorted(eg, e, side="right") - 1, 0, dens.size - 1))
                le = -0.5 * (float(e) / self.sigma) ** 2 - math.log(max(float(dens[j]), 1e-300)) \
                    + float(ll.max() + math.log(np.exp(ll - ll.max()).sum()))
            for t, c in zip(taus, cnt, strict=True):
                if c:
                    if wts:
                        xs, res = gls[int(t)].draw(rng, facs[int(t)], int(c), a=a)
                        gp = -0.5 * (res / sig_p[None, :]) ** 2 - np.log(sig_p / sig)[None, :]
                        lw_parts.append(le + (mix_loglik(res, sig[None, :], lam, lwm[None]) - gp).sum(axis=1))
                    else:
                        xs = gls[int(t)].draw(rng, facs[int(t)], int(c))
                    S_parts.append(a * xs)
                    lab.append(np.full(int(c), kst, np.int64))
        return np.vstack(S_parts), ka, np.concatenate(lab), (np.concatenate(lw_parts) if wts else None)

    # ---------------------------------------------------------------- one stage
    def stage(self, U: np.ndarray, Ws: list[np.ndarray], c0: int, cb: int, snaps: dict,
              snapf: dict | None = None) -> tuple[list[dict], dict]:
        """Tables per catalogue size for the columns [c0, cb): Ws[i] [len(U), cb - c0] are the posterior weights of
        oracle i over the rows U (0 for rows outside it); snaps[z][col][row] the zone gauges' snapshots at the
        marks; snapf[z](row, col) (v2-oracle-0.7, ``refresh_any``) the snapshot at any column of the stage (no shift
        totals; None for a row the gauge has not made exact). Returns ([{key: [Z, 3, C]}] per oracle, info)."""
        t_wall = time.perf_counter()
        U = np.asarray(U, np.int64)
        C = cb - c0
        t_min = self.grid_min[c0:cb]
        nO = len(Ws)
        Wmax = np.max(np.stack(Ws), axis=0) if nO > 1 else Ws[0]
        top = np.zeros((U.size, C), bool)
        for W in Ws:
            order = np.argsort(-W, axis=0, kind="stable")
            cum = np.cumsum(np.take_along_axis(W, order, axis=0), axis=0)
            k = (cum < TOP_MASS).sum(axis=0) + 1
            rank = np.empty_like(order)
            np.put_along_axis(rank, order, np.arange(U.size)[:, None].repeat(C, axis=1), axis=0)
            top |= rank < k[None, :]
        top_row = top.any(axis=1)
        hi_row = (Wmax >= W_HIGH).any(axis=1)
        marks = [c for c in range(c0, cb) if int(self.grid_min[c]) % REFRESH_MIN == 0]
        t0 = time.perf_counter()
        # 0. static top-ups of the high rows (every zone)
        hq = np.flatnonzero(hi_row)
        self._need_topups([(int(U[q]), z) for q in hq for z in range(self.Z)])
        # 1. the dynamic sets: rows in the top set whose signal can be visible at a zone gauge
        segs: dict[tuple[int, int], list[list]] = {}          # (row pos, zone) -> [[ca, cb, set], ...]
        uncovered = np.zeros((self.Z, C))
        tails: dict[int, list] = {}                           # zone -> [(row pos, set, multiplicity, probability)]
        for z in self.seq:
            vcU = self.vis_col[z][U]
            hi_d = min(self.K - 1, self._data_hi(z, cb - 1))
            cand = np.flatnonzero(top_row & (vcU < cb))
            if cand.size > DYN_MAX_ROWS:
                # the cap: the DYN_MAX_ROWS rows of largest weight get their own sets; the rest (the tail) is sampled
                wq = Wmax[cand].max(axis=1)
                keep = cand[np.argsort(-wq, kind="stable")[:DYN_MAX_ROWS]]
                drop = np.setdiff1d(cand, keep)
                vis = (np.arange(c0, cb)[None, :] >= vcU[drop][:, None])
                for W in Ws:
                    uncovered[z] = np.maximum(uncovered[z], (W[drop] * vis).sum(axis=0))
                tails[z] = self._tail_sample(U, drop, Wmax[drop] * vis, z, c0, hi_d)
                cand = np.sort(keep)
            for q in cand:
                r = int(U[q])
                key = (r, z)
                ds = self.sets.get(key)
                M = M_HIGH if hi_row[q] else self.zp.M
                _, k1, _, _ = self._window(r, z)
                need_hi = min(hi_d, k1 + POST_PAD_MIN)
                if ds is None or (ds.kind == "prior" and (ds.M < M or ds.hi < need_hi)):
                    ds = self._prior_set(r, z, M, need_hi)
                    self.sets[key] = ds
                segs[(int(q), z)] = [[max(c0, int(vcU[q])), cb, ds, None]]
        # 2. refreshes at the marks: per zone, the rows holding REFRESH_MASS of its dynamic weight (at most
        # REFRESH_MAX_ROWS) share COND_BUDGET conditional draws by weight; a set is refreshed when its ESS at the
        # mark is below ESS_REFRESH of its draws and its draws do not all agree (DrawSet.settled). With refresh_any
        # (v2-oracle-0.7) the same rows are checked at every other minute too, and a set (prior or conditional) whose
        # ESS there is below ESS_REFRESH of its draws is redrawn from its conditional given the data visible then
        # (the gauge's snapshot from ``snapf``); a segment closed by a refresh keeps its weights, not its series
        markset = set(marks)
        cols = range(c0, cb) if (self.refresh_any and snapf) else marks
        zq: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for (q, zz), lst in segs.items():
            zq.setdefault(zz, ([], []))
            zq[zz][0].append(q)
            zq[zz][1].append(lst[0][0])
        zq = {z: (np.array(v[0], np.int64), np.array(v[1], np.int64)) for z, v in zq.items()}
        for c in cols:
            at_mark = c in markset
            new = []
            for z in self.seq:
                if z not in zq:
                    continue
                qa, sa = zq[z]
                qs = qa[sa <= c]
                if not qs.size:
                    continue
                w = Wmax[qs, c - c0]
                if w.sum() <= 0:
                    continue
                li = int(np.searchsorted(self.m[z], c, side="right")) - 1
                if not at_mark and li < 0:
                    continue
                order = np.argsort(-w, kind="stable")
                cum = np.cumsum(w[order]) / w.sum()
                nsel = min(int(np.searchsorted(cum, REFRESH_MASS) + 1), REFRESH_MAX_ROWS, qs.size)
                sel = order[:nsel]
                wsel = w[sel] / w[sel].sum()
                for k, j in enumerate(sel):
                    q = int(qs[j])
                    r = int(U[q])
                    lst = segs[(q, z)]
                    ds = lst[-1][2]
                    if at_mark:
                        if ds.settled(float(self.grid_min[c])):
                            self.stats["refresh_skipped_settled"] += 1
                            continue
                        wt = ds.weights_at(self.seq[z], np.array([max(li, ds.i_done - 1)]))[:, 0]
                        ess = 1.0 / float((wt * wt).sum())
                        if ds.kind == "cond" and ess >= ESS_REFRESH * ds.ess0:
                            self.stats["refresh_skipped_ess"] += 1
                            continue
                        snap = snaps.get(z, {}).get(c, {}).get(r)
                    else:
                        if ds.ess_at(self.seq[z], max(li, ds.i_done - 1)) >= ESS_REFRESH * ds.ess0:
                            continue
                        if ds.settled(float(self.grid_min[c])):
                            continue
                        snap = snapf[z](r, c) if z in snapf else None
                    if snap is None:
                        self.stats["refresh_no_snapshot"] += 1
                        continue
                    M = int(np.clip(COND_MIN * round(COND_BUDGET * wsel[k] / COND_MIN), COND_MIN, M_HIGH))
                    cs = self._cond_series(r, z, c, snap, M)
                    if cs is None:
                        continue
                    new.append((q, z, r, c, cs))
                    if not at_mark:
                        self.stats["refresh_any"] += 1
            if not new:
                continue
            items = []
            for q, z, r, c_, (S, ka, _lab, _lw) in new:
                _, k1, _, eta = self._window(r, z)
                items.append((S[:, :k1 - ka + 1], eta, ka))
            res = self._truth(items)
            for (q, z, r, c_, (S, ka, lab, lw0)), (fl, tz, te) in zip(new, res, strict=True):
                n = S.shape[0]
                upto = int(np.searchsorted(self.m[z], c_, side="right"))
                ds = DrawSet("cond", c_, fl, tz, te, S, ka, upto, self._window(r, z)[1], lab, logw=lw0)
                if lw0 is not None:
                    e0 = self.stats["ess0_min"]
                    self.stats["ess0_min"] = ds.ess0 / n if e0 is None else min(e0, ds.ess0 / n)
                lst = segs[(q, z)]
                if lst[-1][0] == c_:
                    lst[-1][2] = ds
                else:
                    lst[-1][1] = c_
                    if self.refresh_any:
                        self._close(z, lst[-1])
                    lst.append([c_, cb, ds, None])
                self.sets[(r, z)] = ds
                self.stats["cond_sets"] += 1
                self.stats["draws"] += n
        self.stats["sets_s"] += time.perf_counter() - t0
        # 3. tables
        t0 = time.perf_counter()
        summ = self.summary(U)
        out = [{k: np.zeros((self.Z, 3, C)) for k in (*O.TABLE_KEYS, "p_se")} for _ in range(nO)]
        acc = [{k: np.zeros((self.Z, 3, C)) for k in ("a1", "a2", "a3", "apost", "ok", "p", "sc", "var")}
               for _ in range(nO)]
        M0 = self.zp.M
        ess_min = []
        for z in range(self.Z):
            sc_z, p_z = summ["sc"][:, z, :], summ["p"][:, z, :]          # [R, 3]
            tzmin, temax = summ["tzmin"][:, z], summ["temax"][:, z]
            # the packed draws in constant regimes: before any lead bin can open, after every T_end
            pre = t_min[None, :] < (tzmin[:, None] - 60.0)
            post = (t_min[None, :] > temax[:, None]) & ~pre
            box = ~(pre | post)
            boxrows = np.flatnonzero(box.any(axis=1))
            for i, W in enumerate(Ws):
                a = acc[i]
                Wpre = W * pre
                Wpost = W * post
                a["p"][z] += (Wpre + Wpost).T.dot(p_z).T
                a["ok"][z] += Wpre.T.dot(p_z).T
                a["sc"][z] += (Wpre + Wpost).T.dot(sc_z).T
                a["var"][z] += ((W * W) * (pre | post)).T.dot(p_z * (1.0 - p_z) / M0).T
            if boxrows.size:
                for b0 in range(0, boxrows.size, 4096):
                    br = boxrows[b0:b0 + 4096]
                    fl = np.asarray(self.zp.flags[U[br], z]).reshape(-1)
                    tz = np.asarray(self.zp.tz[U[br], z]).reshape(-1)
                    te = np.asarray(self.zp.te[U[br], z]).reshape(-1, 3)
                    rep = np.repeat(np.arange(br.size), M0)
                    for i, W in enumerate(Ws):
                        wd = (W[br] * box[br])[rep] / M0
                        dt_ = draw_tables(fl, tz, te, wd, t_min, self.grid_min, self.horizon_min)
                        for k in ("a1", "a2", "a3", "apost", "ok", "p", "sc"):
                            acc[i][k][z] += dt_[k]
                        acc[i]["var"][z] += ((W[br] ** 2) * box[br]).T.dot(p_z[br] * (1.0 - p_z[br]) / M0).T
            # corrections: rows whose draws at some column are not the packed ones alone
            corr_rows = set(hq.tolist()) | {q for (q, zz) in segs if zz == z}
            for q in sorted(corr_rows):
                r = int(U[q])
                dyn = np.zeros(C, bool)
                for ca, cb_, _ds, _w in segs.get((q, z), []):
                    dyn[ca - c0:cb_ - c0] = True
                m256 = (np.full(C, bool(hi_row[q]))) & ~dyn
                alt = dyn | m256
                if not alt.any():
                    continue
                fl0 = np.asarray(self.zp.flags[r, z])
                tz0 = np.asarray(self.zp.tz[r, z])
                te0 = np.asarray(self.zp.te[r, z])
                pr = p_z[q]
                for i, W in enumerate(Ws):
                    wr = W[q] * alt
                    if not wr.any():
                        continue
                    sub = draw_tables(fl0, tz0, te0, np.repeat((wr / M0)[None, :], fl0.size, axis=0), t_min,
                                      self.grid_min, self.horizon_min)
                    for k in sub:
                        acc[i][k][z] -= sub[k]
                    acc[i]["var"][z] -= np.outer(pr * (1.0 - pr) / M0, wr * wr)
                if m256.any():
                    flt, tzt, tet = self.topup[(r, z)]
                    fla, tza, tea = np.r_[fl0, flt], np.r_[tz0, tzt], np.vstack([te0, tet])
                    nM = fla.size
                    pa = self._p_of(fla)
                    for i, W in enumerate(Ws):
                        wr = W[q] * m256
                        if not wr.any():
                            continue
                        add = draw_tables(fla, tza, tea, np.repeat((wr / nM)[None, :], nM, axis=0), t_min,
                                          self.grid_min, self.horizon_min)
                        for k in add:
                            acc[i][k][z] += add[k]
                        acc[i]["var"][z] += np.outer(pa * (1.0 - pa) / nM, wr * wr)
                for ca, cb_, ds, wst in segs.get((q, z), []):
                    sl = slice(ca - c0, cb_ - c0)
                    if wst is None:
                        li = np.searchsorted(self.m[z], np.arange(ca, cb_), side="right") - 1
                        wt = ds.weights_at(self.seq[z], np.maximum(li, ds.i_done - 1))     # [M, C_seg]
                    else:
                        wt = wst
                    ess = 1.0 / np.maximum((wt * wt).sum(axis=0), 1e-300)
                    if Wmax[q, sl].max() >= W_HIGH:
                        ess_min.append(float(ess.min()))
                    tsel = t_min[sl]
                    srs = [self._sr(ds.fl, k3) for k3 in range(3)]
                    for i, W in enumerate(Ws):
                        wr = W[q, sl]
                        if not wr.any():
                            continue
                        add = draw_tables(ds.fl, ds.tz, ds.te, wt * wr[None, :], tsel, self.grid_min,
                                          self.horizon_min)
                        for k in add:
                            acc[i][k][z][:, sl] += add[k]
                        # the self-normalised importance-sampling variance of the draws' p, per threshold, plus
                        # (a conditional set) the spread of its eps strata's means over the number of strata: the
                        # draws of a stratum share one eps (conservative: as if the strata were not stratified)
                        for k3 in range(3):
                            ph = (wt * srs[k3][:, None]).sum(axis=0)
                            v = ((wt ** 2) * (srs[k3][:, None] - ph[None, :]) ** 2).sum(axis=0)
                            if ds.strat is not None and int(ds.strat.max()) > 0:
                                ng = int(ds.strat.max()) + 1
                                ws = np.zeros((ng, wt.shape[1]))
                                np.add.at(ws, ds.strat, wt)
                                ms = np.zeros_like(ws)
                                np.add.at(ms, ds.strat, wt * srs[k3][:, None])
                                ms = ms / np.maximum(ws, 1e-300)
                                v = v + ms.var(axis=0, ddof=1) / ng
                            acc[i]["var"][z][k3, sl] += wr * wr * v
            # the tail beyond the cap: the sampled rows' importance-weighted sets minus their packed draws, each
            # scaled by multiplicity / (TAIL_DRAWS probability) (Hansen-Hurwitz: unbiased for the sum over the
            # tail); the estimator's variance (from the sample) is added to the variance of p
            tl = tails.get(z)
            if tl:
                n_t = float(TAIL_DRAWS)
                s1 = [np.zeros((3, C)) for _ in range(nO)]
                s2 = [np.zeros((3, C)) for _ in range(nO)]
                for q, ds, mq, piq in tl:
                    r = int(U[q])
                    ca = max(c0, int(self.vis_col[z][r]))
                    if ca >= cb:
                        continue
                    sl = slice(ca - c0, C)
                    fl0 = np.asarray(self.zp.flags[r, z])
                    tz0 = np.asarray(self.zp.tz[r, z])
                    te0 = np.asarray(self.zp.te[r, z])
                    li = np.searchsorted(self.m[z], np.arange(ca, cb), side="right") - 1
                    wt = ds.weights_at(self.seq[z], np.maximum(li, ds.i_done - 1))
                    tsel = t_min[sl]
                    for i, W in enumerate(Ws):
                        wr = W[q, sl]
                        if not wr.any():
                            continue
                        add = draw_tables(ds.fl, ds.tz, ds.te, wt * wr[None, :], tsel, self.grid_min,
                                          self.horizon_min)
                        sub = draw_tables(fl0, tz0, te0, np.repeat((wr / M0)[None, :], fl0.size, axis=0), tsel,
                                          self.grid_min, self.horizon_min)
                        s = mq / (n_t * piq)
                        for k in add:
                            acc[i][k][z][:, sl] += s * (add[k] - sub[k])
                        y = (add["p"] - sub["p"]) / piq
                        s1[i][:, sl] += mq * y
                        s2[i][:, sl] += mq * y * y
                for i in range(nO):
                    mean = s1[i] / n_t
                    var = np.maximum(s2[i] / n_t - mean * mean, 0.0) / (n_t - 1.0)
                    acc[i]["var"][z] += var
                    self.stats["tail_se_max"] = max(self.stats["tail_se_max"], float(np.sqrt(var).max()))
        for i in range(nO):
            a, o = acc[i], out[i]
            for k in ("a1", "a2", "a3", "apost", "p"):
                o[k] = np.clip(a[k], 0.0, 1.0)
            o["b"] = np.clip(a["sc"] - a["ok"], 0.0, 1.0)
            o["p_se"] = np.sqrt(np.maximum(a["var"], 0.0))
            o["ess"] = 1.0 / np.maximum((Ws[i] ** 2).sum(axis=0), 1e-300)
            self.stats["p_se_max"] = max(self.stats["p_se_max"], float(o["p_se"].max()))
        if ess_min:
            cur = self.stats["ess_min_cond"]
            self.stats["ess_min_cond"] = min(ess_min) if cur is None else min(cur, min(ess_min))
        self.stats["tables_s"] += time.perf_counter() - t0
        # sets of rows no longer in U are dropped
        keep = set(U.tolist())
        for key in [k for k in self.sets if k[0] not in keep]:
            del self.sets[key]
        self.stats["uncovered_max"] = max(self.stats.get("uncovered_max", 0.0), float(uncovered.max()))
        info = {"marks": len(marks), "dyn_pairs": len(segs), "segments": sum(len(v) for v in segs.values()), "top_rows": int(top_row.sum()),
                "high_rows": int(hi_row.sum()), "tail_rows": int(sum(len(v) for v in tails.values())),
                "uncovered_max": round(float(uncovered.max()), 6),
                "uncovered_last": round(float(uncovered[:, -1].max()), 6),
                "s": round(time.perf_counter() - t_wall, 3)}
        return out, info

    def _close(self, z: int, seg: list) -> None:
        """A segment [ca, cb, set, None] closed by a refresh (v2-oracle-0.7): its weights over its columns are kept
        (the tables' ``weights_at``, computed now), and the set's series dropped (memory: no later minute uses it)."""
        ca, cb_, ds, _ = seg
        li = np.searchsorted(self.m[z], np.arange(ca, cb_), side="right") - 1
        seg[3] = ds.weights_at(self.seq[z], np.maximum(li, ds.i_done - 1))
        ds.S, ds.run_lw = None, None

    def _sr(self, fl: np.ndarray, k: int) -> np.ndarray:
        ZI = self.ZI
        reached = ((fl >> k) & 1) != 0
        obs = (fl & ZI.F_OBSERVED) != 0
        cens = (fl & ZI.F_CENSORED) != 0
        return (obs & (~cens | reached) & reached).astype(np.float64)

    def _p_of(self, fl: np.ndarray) -> np.ndarray:
        return np.array([self._sr(fl, k).mean() for k in range(3)])


# ============================================================================ one episode

STAGES_MIN = O.STAGES_MIN    # stage ends (min after the origin; run 2's), then the horizon
PRUNE_NATS = 50.0
# With the seismic desk (V3, ``seis``): the tables start at minute 2 and the stages end early too, where the seismic
# records settle the source (the likelihood bench's stage ends, then V2's)
SEIS_T_START_S = 120.0
SEIS_STAGES_MIN = (2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30, 45, 60, 90, 120, 240, 480, 960)
SCREEN_MIN_ROWS = 2000        # the screening of a stage's rows (run_episode) applies above this many rows
SCREEN_MARGIN = 30.0          # nats beyond prune_nats
TOP_EXACT = 32                # rows per oracle made exact first (the best of them sets the screening's reference)
TIER_NATS = 25.0              # (to 0.9.1) at a minute where a row's value (to EPS_TOL_LOOSE) was TIER_NATS +
TIER_MARGIN = 10.0            # TIER_MARGIN below every oracle's best, its terms needed only EPS_TOL_LOOSE (0.5 nats)
EPS_TOL_LOOSE = EPS_TOL       # (v2-oracle-0.9.2) no loose tier: every wanted row to EPS_TOL in the first pass


def _dbg(msg: str) -> None:
    import os
    if os.environ.get("V2_INT_DEBUG"):
        import resource
        print(f"[int] {msg} (maxrss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.1f} GB)", flush=True)


SOURCE_TOP_MIN = (*O.SBC_CHECK_MIN, 1439)   # minutes of the source posterior's record (the gate's minutes and G3's)


def source_top(U: np.ndarray, W: np.ndarray, grid_min: np.ndarray, c0: int,
               minutes=SOURCE_TOP_MIN) -> dict[int, tuple[int, float]]:
    """A record only, read by no table: minute -> (row, weight) of the heaviest row of a stage's source posterior W
    [len(U), C] (columns c0 .. c0 + C - 1 of the episode grid ``grid_min``, rows U) at each of ``minutes`` that lies
    on those columns; ties go to the first row in U's order. run_episode keeps it per oracle as meta
    ``source_top``, so the gate can count the minutes settled on a row that is not the episode's true row."""
    out = {}
    cols = grid_min[c0:c0 + W.shape[1]]
    for m in minutes:
        c = np.flatnonzero(cols == m)
        if c.size and U.size:
            k = int(np.argmax(W[:, c[0]]))
            out[int(m)] = (int(U[k]), float(W[k, c[0]]))
    return out


def zone_draws() -> str:
    """The mixture's conditional zone draws as the module is set: "gibbs" (MIX_GIBBS), "is" (MIX_IS) or
    "variational" (recorded in each result's meta, and in the label when it is not ZONE_DRAWS_0_8)."""
    return "gibbs" if MIX_GIBBS else ("is" if MIX_IS else "variational")


def oracle_version(dart_te: bool, refresh_any: bool, gauge_mix: bool = False) -> str:
    """The oracle's label: v2-oracle-0.8 (the DART tide error, refreshes at any minute, the gauge noise mixture with
    the conditional draws ZONE_DRAWS_0_8), and its variants each less one more change: 0.8-no-mix (no mixture),
    0.8-marks (refreshes at the marks only), 0.8-no-te (no tide error). With the mixture and other conditional draws
    than the release's (MIX_GIBBS, MIX_IS), the label gets their mode: v2-oracle-0.8-gibbs, -var or -is.
    There is no oracle with the refreshes and without the tide error, or with the mixture and without the refreshes."""
    if refresh_any and not dart_te:
        raise ValueError("refresh_any is the tide-error oracle plus refreshes at any minute: it needs dart_te")
    if gauge_mix and not refresh_any:
        raise ValueError("gauge_mix (v2-oracle-0.8) is the any-minute oracle plus the gauge noise mixture: it needs "
                         "refresh_any")
    if gauge_mix:
        zd = zone_draws()
        return VERSION if zd == ZONE_DRAWS_0_8 else f"{VERSION}-{ZONE_DRAWS_TAG[zd]}"
    return VERSION_NO_MIX if refresh_any else (VERSION_MARKS if dart_te else VERSION_NO_TE)


def zone_streams_of(zones: list[dict], streams: list[O.Stream]) -> dict[int, O.Stream]:
    """zone -> the stream of its truth gauge (zones whose gauge has no data this episode are absent)."""
    by = {st.sid.split(":", 1)[1]: st for st in streams if st.kind == "gauge"}
    return {i: by[z["gauge"]] for i, z in enumerate(zones) if z.get("gauge") and z["gauge"] in by}


def run_episode(cat: O.Catalogue, store, ed, rows: list[dict], ms_params: dict, rmap: dict, site_table: dict | None,
                dart_noise: dict, t_start: float, horizon: float, disc: dict, zprior, zones: list[dict],
                sizes=None, prune_nats: float = PRUNE_NATS, stages_min=STAGES_MIN, layer: dict | None = None,
                seed: int = 0, log=None, dart_te: bool | None = None,
                refresh_any: bool | None = None,
                gauge_mix: bool | None = None,
                gauge_fits: dict | None = None, seis=None,
                row_set=None) -> tuple[dict[int, O.OracleResult], list[dict]]:
    """The integrated oracles of one episode over the first N rows of a zone-int catalogue (``cat.meta["zone_int"]``)
    for every N in ``sizes``, from one staged pass (``oracle.run_episode_nested``'s pruning: a row leaves an oracle
    at a stage's end once its log posterior is ``prune_nats`` below that oracle's best). ``seed``: the episode's
    seed of the conditional zone draws. ``dart_te``: the DART tide error (v2-oracle-0.6; False: 0.5; None: DART_TE).
    ``refresh_any``: conditional zone draws refreshed at any minute a set's ESS has fallen below ESS_REFRESH
    (v2-oracle-0.7, with the tide error); False: at the marks only (0.6, or 0.5 without the tide error); None:
    REFRESH_ANY. ``gauge_mix``: the gauge innovations a Gaussian scale mixture (v2-oracle-0.8, with the refreshes;
    ``oracle.gauge_mix_params``); None: GAUGE_MIX. ``gauge_fits``: the gauge noise models stored with the episode
    (``oracle.stored_gauge_fits``; v2-oracle-0.8.1): used in place of the refits, which are recorded beside them as a
    diagnostic (meta ``gauge_fits``). ``seis``: the seismic desk's term (V3; ``tsunamisim_v3.seismic.lik.SeismicTerm``
    over the catalogue's rows, ``world.term``): its log likelihood of everything released by each minute joins the
    magnitude stream's at every stage, so the pruning and the exact refinement both include it; once every oracle
    holds one row it moves no weight and is not computed. The caller starts the grid and the stages early with it
    (``SEIS_T_START_S``, ``SEIS_STAGES_MIN``). None: V2's oracle, unchanged. ``row_set`` (the brute-force checks
    only, never a label): the oracle over these catalogue rows (positions, any order, no repeats) in place of the
    first N, with one size N = their number; every row keeps its position in ``cat``, so its terms and draws are
    those it has in the whole catalogue. None: the first N rows. Returns ({N: OracleResult}, a log per stage)."""
    from . import prior

    t_wall = time.perf_counter()
    zi = cat.meta.get("zone_int")
    if not zi:
        raise ValueError("run_episode needs a zone-int catalogue (v2_generate_season.py catalogue --zone-int)")
    sigma = float(zi["sigma_eps"])
    origin = float(ed.origin)
    grid = O.episode_grid(origin, t_start, horizon)
    T = grid.size
    t_rel = grid - origin
    sizes = sorted({int(n) for n in (sizes or [cat.n])})
    if sizes[0] < 1 or sizes[-1] > cat.n:
        raise ValueError(f"sizes {sizes} outside 1..{cat.n}")
    if row_set is not None:
        row_set = np.asarray(row_set, np.int64)
        if np.unique(row_set).size != row_set.size or len(sizes) != 1 or sizes[0] != row_set.size \
                or row_set.min() < 0 or row_set.max() >= cat.n:
            raise ValueError("row_set: distinct catalogue rows, and sizes their number")
        row_set = np.sort(row_set)
    te_on = DART_TE if dart_te is None else bool(dart_te)
    any_on = REFRESH_ANY if refresh_any is None else bool(refresh_any)
    mix_on = GAUGE_MIX if gauge_mix is None else bool(gauge_mix)
    version = oracle_version(te_on, any_on, mix_on)
    if seis is not None:
        version = f"{version}+{seis.version}"
    dart_te = O.te_params() if te_on else None
    gmix = O.gauge_mix_params() if mix_on else None
    streams = O.streams_from_event(ed, origin, t_start, horizon, rmap, site_table, {}, dart_noise, dart_te, gmix,
                                   gauge_fits)
    fit_dev = O.gauge_fit_deviation(ed, origin, rmap, gmix, gauge_fits)
    groups: dict[str, list[O.Stream]] = {}
    for st in streams:
        groups.setdefault(O.station_key(st), []).append(st)
    Smat = cat.slip_matrix()
    stations = {key: StationInt(cat, store, sts, origin, disc["dart" if sts[0].rkind == "dart" else "gauge"],
                                sigma if sts[0].rkind == "gauge" else None, S=Smat)
                for key, sts in sorted(groups.items())}
    zst = zone_streams_of(zones, streams)
    zkey = {O.station_key(st): z for z, st in zst.items()}
    fg = np.array([prior.site_factor(site_table, z["gauge"]) if z.get("gauge") else 1.0 for z in zones])
    eng = ZoneEngine(cat, store, zones, zprior, zst, disc["gauge"], fg, sigma, int(zprior.meta["cat_seed"]), origin,
                     grid, horizon, seed, refresh_any=any_on)
    vis = O.visible_rows(rows)
    bounds = sorted({int(np.searchsorted(grid, origin + 60.0 * mn, side="right")) for mn in stages_min} | {T})
    bounds = [b for b in bounds if b > 0]
    marks = np.flatnonzero(np.rint(t_rel / 60.0).astype(np.int64) % REFRESH_MIN == 0)
    Z = len(cat.zone_ids)
    alive = {n: np.arange(n) for n in sizes} if row_set is None else {sizes[0]: row_set}
    acc = {n: {k: np.zeros((Z, 3, T)) for k in (*O.TABLE_KEYS, "p_se")} for n in sizes}
    ess = {n: np.zeros(T) for n in sizes}
    src_top = {n: {} for n in sizes}     # (not ``top``: the stage loop's rows made exact first use that name)
    stage_log = []
    c0 = 0
    for cb in bounds:
        t0 = time.perf_counter()
        U = alive[sizes[0]]
        for n in sizes[1:]:
            U = np.union1d(U, alive[n])
        times = grid[:cb]
        sub = cat if U.size == cat.n else cat.subset(U)
        L_cc = O.comcat_loglik(vis, sub, ms_params, origin, times, layer=layer)[:, c0:cb].copy()
        t_cc = time.perf_counter() - t0
        t_sz = None
        if seis is not None and U.size > 1:
            ts_ = time.perf_counter()
            L_cc += seis.loglik(U, times - origin, c0)
            t_sz = time.perf_counter() - ts_
        L = L_cc.copy()
        snaps: dict[int, dict] = {}
        snapf: dict = {}
        sinfo = []
        t1 = time.perf_counter()
        # once every oracle holds one row, the stations' terms move no weight: only the zone gauges whose zones can
        # still move a table entry are filtered (for their snapshots); the others are left (for good: the kept
        # sets only shrink and a settled zone stays settled)
        skip: set[str] = set()
        if all(alive[n].size <= 1 for n in sizes):
            openz = eng.open_zones(U, float(eng.grid_min[c0]))
            skip = {key for key in stations if zkey.get(key) not in openz}
            for key in skip:
                stations[key].off = True
        # phase 1: every station at its rows' current eps nodes
        B = L.copy()
        tsec = {}
        for key, si in stations.items():
            if key in skip:
                continue
            z = zkey.get(key)
            sc = [int(c) for c in marks if c0 <= c < cb] if z is not None else ()
            ts = time.perf_counter()
            live, lc, bd = si.coarse(U, times, c0, snap_cols=sc)
            if live.size:
                pos = np.searchsorted(U, live)
                L[pos] += lc
                B[pos] += bd
            tsec[key] = time.perf_counter() - ts
        # phase 2: the rows that can matter, exactly. Screening (many rows only): the TOP_EXACT best rows per
        # oracle by the coarse values are made exact first; a row whose upper bound stays more than prune_nats +
        # SCREEN_MARGIN below the best exact row at every minute of the stage is not refined (weight below
        # exp(-prune_nats - SCREEN_MARGIN) of the best's; it leaves at the stage's end)
        screened = 0
        _dbg(f"coarse done {time.perf_counter() - t1:.1f} s")
        if U.size > SCREEN_MIN_ROWS:
            top = set()
            for n in sizes:
                pos = np.searchsorted(U, alive[n])
                rel = (L[pos] - L[pos].max(axis=0, keepdims=True)).max(axis=1)
                top.update(U[pos[np.argsort(-rel, kind="stable")[:TOP_EXACT]]].tolist())
            top = np.array(sorted(top), np.int64)
            for key, si in stations.items():
                ts = time.perf_counter()
                si.refine(top)
                tsec[key] += time.perf_counter() - ts
            Le = L_cc[np.searchsorted(U, top)].copy()
            for key, si in stations.items():
                cxs = si.ctx
                for k, r in enumerate(top):
                    v = cxs.get("exact", {}).get(int(r))
                    if v is not None:
                        Le[k] += v
            need = np.zeros(U.size, bool)
            for n in sizes:
                pos = np.searchsorted(U, alive[n])
                inn = np.isin(top, alive[n])
                best = Le[inn].max(axis=0)
                need[pos] |= (B[pos] >= best[None, :] - prune_nats - SCREEN_MARGIN).any(axis=1)
            want = U[need]
            screened = int(U.size - want.size)
            _dbg(f"top {top.size} refined, want {want.size} of {U.size}, {time.perf_counter() - t1:.1f} s")
        else:
            want = U
        del B
        # the tolerance per row and minute, in two passes: every wanted row to EPS_TOL_LOOSE; then, from those
        # values, the minutes at which a row is within TIER_NATS + TIER_MARGIN of an oracle's best get EPS_TOL
        # (v2-oracle-0.9.2: EPS_TOL_LOOSE = EPS_TOL, so the first pass already takes every wanted row to EPS_TOL and
        # the second re-checks; it also takes a screened row that came within reach to EPS_TOL, as before)
        # (with N <= 160k the other rows' weights sum to below 160k e^-25 = 2e-6 of the best row's there)
        for key, si in stations.items():
            if key in skip:
                continue
            ts = time.perf_counter()
            si.refine(want, EPS_TOL_LOOSE)
            tsec[key] += time.perf_counter() - ts
        Lx = L_cc.copy()
        for key, si in stations.items():
            if key not in skip:
                Lx += si.terms()[:, c0:]
        tight = np.zeros(Lx.shape, bool)
        for n in sizes:
            pos = np.searchsorted(U, alive[n])
            tight[pos] |= Lx[pos] >= Lx[pos].max(axis=0)[None, :] - TIER_NATS - TIER_MARGIN
        del Lx
        tq = np.flatnonzero(tight.any(axis=1))
        tol2 = {int(U[q]): np.where(tight[q], EPS_TOL, EPS_TOL_LOOSE) for q in tq}
        n_tight = int(tq.size)
        L = L_cc
        for key, si in stations.items():
            if key in skip:
                continue
            ts = time.perf_counter()
            si.refine(U[tq], tol2, redo=True)
            o, inf = si.result()
            L += o[:, c0:]
            z = zkey.get(key)
            if z is not None:
                snaps[z] = inf.pop("snaps")
                if any_on:
                    snapf[z] = si.snap_at
            else:
                inf.pop("snaps", None)
            tsec[key] += time.perf_counter() - ts
            inf["s"] = round(tsec[key], 3)
            sinfo.append(inf)
            if tsec[key] > 2.0:
                _dbg(f"{key}: {inf['s']} s, active {inf['n_active']}, refined rows {inf['refined_rows']}, "
                     f"levels {inf['levels']}, widened {inf['widened']}, tail_over {inf['tail_over']}")
        t_st = time.perf_counter() - t1
        Ws = []
        for n in sizes:
            pos = np.searchsorted(U, alive[n])
            W = np.zeros((U.size, cb - c0))
            W[pos] = O.posterior(L[pos])
            Ws.append(W)
            src_top[n].update(source_top(U, W, eng.grid_min, c0))
        _dbg(f"stations done {time.perf_counter() - t1:.1f} s")
        tbs, zinfo = eng.stage(U, Ws, c0, cb, snaps, snapf)
        for i, n in enumerate(sizes):
            for k in acc[n]:
                acc[n][k][:, :, c0:cb] = tbs[i][k]
            ess[n][c0:cb] = tbs[i]["ess"]
            if cb < T:
                pos = np.searchsorted(U, alive[n])
                last = L[pos, -1]
                alive[n] = alive[n][last >= last.max() - prune_nats]
        if cb < T:                  # free now what the next stage would drop at its start (memory)
            U_next = alive[sizes[0]]
            for n in sizes[1:]:
                U_next = np.union1d(U_next, alive[n])
            for si in stations.values():
                si.release(None if si.off else U_next)
            eng.release(U_next)
        rec = {"t_end_min": round(float(t_rel[cb - 1]) / 60.0, 3), "rows": int(U.size),
               "kept": {str(n): int(alive[n].size) for n in sizes}, "comcat_s": round(t_cc, 3),
               "stations_s": round(t_st, 3), "screened": screened, "tight_rows": n_tight,
               "stations_left": len(skip), "zones": zinfo,
               "s": round(time.perf_counter() - t0, 3),
               "stations": [{k: v for k, v in q.items() if k in ("station", "n_active", "pseudo_rows",
                                                                  "new_pseudo_rows", "refined_rows", "refined",
                                                                  "widened", "narrowed", "tail_over", "quad_over",
                                                                  "rounds_over", "direct", "direct_points",
                                                                  "direct_evals", "direct_local",
                                                                  "scan_rows", "scan_points", "scan_joined",
                                                                  "scan_join_points",
                                                                  "bound_refiltered", "levels",
                                                                  "screened", "res_over", "bound_over",
                                                                  "bound_over_events", "bound_over_max",
                                                                  "state_kept", "s")}
                            for q in sinfo if q.get("n_active")]}
        if seis is not None:
            rec["seismic"] = None if t_sz is None else {"s": round(t_sz, 3), **{
                k: seis.stats.get(k) for k in ("stations_with_signal", "filter", "synth", "bc", "logz")}}
        stage_log.append(rec)
        if log is not None:
            log(f"stage to {rec['t_end_min']:.0f} min: rows {rec['rows']}, kept {rec['kept']}, comcat "
                f"{t_cc:.1f} s, stations {t_st:.1f} s, zones {zinfo['s']:.1f} s")
        c0 = cb
        del L
    tail_over = sum(q.get("tail_over", 0) for r in stage_log for q in r["stations"])
    quad_over = sum(q.get("quad_over", 0) for r in stage_log for q in r["stations"])
    rounds_over = sum(q.get("rounds_over", 0) for r in stage_log for q in r["stations"])
    n_direct = sum(q.get("direct", 0) for r in stage_log for q in r["stations"])
    n_local = sum(q.get("direct_local", 0) for r in stage_log for q in r["stations"])
    scan = {k: sum(q.get(k, 0) for r in stage_log for q in r["stations"])
            for k in ("scan_rows", "scan_points", "scan_joined")}
    scan["scan_join_points"] = max([q.get("scan_join_points", 0) for r in stage_log for q in r["stations"]] or [0])
    res_over = sum(q.get("res_over", 0) for r in stage_log for q in r["stations"])
    bound_over = sum(q.get("bound_over_events", 0) for r in stage_log for q in r["stations"])
    bound_over_max = max([q.get("bound_over_max", 0.0) for r in stage_log for q in r["stations"]] or [0.0])
    out = {}
    for n in sizes:
        tb = {k: acc[n][k].astype(np.float32) for k in (*O.TABLE_KEYS, "p_se")}
        tb["ess"] = ess[n]
        meta = {"oracle_version": version, "catalogue": cat.tag, "catalogue_n": n, "catalogue_digest": cat.digest(),
                "n_streams": len(streams), "streams": [s.to_json() for s in streams],
                "n_comcat_rows": len(rows),
                "final_error_layer": ({k: float(layer[k]) for k in O.MS.FINAL_KEYS} if O.MS.layer_on(layer)
                                      else None),
                "discrepancy": disc["version"], "dart_tide_error": dart_te, "zone_int": zi,
                "refresh_any": any_on, "gauge_mix": gmix["version"] if gmix else None,
                "gauge_mix_sha256": gmix["sha256"] if gmix else None, "zone_draws": zone_draws() if gmix else None,
                "gauge_fits": fit_dev,
                "tables": "integrated zone residual",
                "prune_nats": prune_nats, "seed": int(seed), "stages": stage_log,
                "eps_quadrature": {"tol_nats": EPS_TOL, "tol_loose_nats": EPS_TOL_LOOSE, "levels": list(EPS_LEVELS), "local_k": LOCAL_K,
                                   "tail_over": tail_over, "quad_over": quad_over, "rounds_over": rounds_over,
                                   "direct": n_direct, "max_span_sd": EPS_MAX_SPAN, "shared_shifts": True,
                                   "res_ratio": RES_RATIO, "res_over": res_over, "bound_over": bound_over,
                                   "bound_over_max_nats": bound_over_max, "direct_local": n_local, **scan},
                "zone_engine": {k: (v if k != "ess_min" else (float(np.min(v)) if v else None))
                                for k, v in eng.stats.items()},
                "source_top": {"minutes": sorted(src_top[n]), "row": [src_top[n][m][0] for m in sorted(src_top[n])],
                               "w": [src_top[n][m][1] for m in sorted(src_top[n])]},
                "seconds": round(time.perf_counter() - t_wall, 2)}
        if row_set is not None:
            meta["catalogue_rows"] = f"a set of {n} of {cat.n} (a brute-force check, not a label)"
        elif n < cat.n:
            meta["catalogue_rows"] = f"first {n} of {cat.n}"
        if seis is not None:
            meta["seismic"] = {"version": seis.version, "channels": len(seis.channels),
                               "stations": len({ch.sid for ch in seis.channels}), "t_start_s": float(t_start - origin)}
        out[n] = O.OracleResult(tables=tb, t_grid=grid, origin=origin, horizon=horizon, zone_ids=list(cat.zone_ids),
                                meta=meta)
    return out, stage_log
