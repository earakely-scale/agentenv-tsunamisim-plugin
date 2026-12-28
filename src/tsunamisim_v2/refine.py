"""Continuous refinement of the Tier-1 oracle (decision 8; decision 15, continued, step 3).

With continuous truth the true source is a fresh prior draw that no catalogue row equals, so the oracle samples the
posterior itself. This module does it by staged importance sampling, with exact weights:

- The unknowns of a particle are the footprint f (n_col, n_row, col0, row0), the log-slip u over f's unit sources
  (which fixes Mw: the prior's moment rescale makes (Mw, g mod 1) and u one-to-one), the hypocentre (unit and
  position), and the 62 site terms eps. ``log_prior`` is the prior's exact density in these coordinates: the
  tapered Gutenberg-Richter law in ln M0, the size and placement pmfs, and the log-normal k^-2 slip field's
  Gaussian g projected off the constant direction (a closed-form line integral), with the Jacobian sqrt(n).
- The likelihood is the oracle's own, exact: ComCat with the final-solution layer, and every station with its
  discrepancy integrated by the Kalman filter (``discrepancy.station_loglik``).
- A gauge that is also a zone's truth gauge carries the zone's outcome in its discrepancy. At a stage's start its
  discrepancy is drawn from the exact conditional given that gauge's data so far (``discrepancy.ffbs_draws``) and
  kept in the particle; later data in the stage enter through their likelihood given that draw. That is exact
  importance sampling on the extended space (the weight carries the filter's marginal to the stage start).
- Proposals: a ComCat-informed prior (Mw from the prior times ComCat's magnitude likelihood on a grid, the
  footprint placed over ComCat's location, the hypocentre unit favoured near ComCat's epicentre) and, once
  stations carry signal, a Laplace mixture over footprints: per footprint a Gauss-Newton fit of (u, eps of the
  data gauges) to a Gaussian surrogate of the station likelihood (each 15-min block's discrepancy marginalised with
  its plug-in covariance), a Gaussian around it, footprints weighted by their Laplace evidence. The
  ComCat-informed prior stays in the mixture (defensive weight). Densities of both are exact, so the weights are.
- Stages end where the SE certificate (``regret.se_certificate``) first fails on the stage's particles; the next
  stage refits its proposal at that minute. Tables of every minute come from the stage that holds it.

Diagnostics in ``meta["stages"]``. Dry runs are labelled as such by their callers.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.special import log_ndtr, logsumexp
from scipy.stats import norm

from . import catalogue as C
from . import discrepancy as Dz
from . import oracle as O
from . import prior as PR
from . import regret as RG

VERSION = "v2-refine-0.1"
N_PARTICLES = 4000
N_MAX = 16000
DEFENSIVE = 0.25            # share of the ComCat-informed prior in the mixture once Laplace components exist
MW_STEP = 0.01              # magnitude grid of the ComCat-informed proposal
MW_PRIOR_SHARE = 0.10       # share of the plain prior magnitude law in it
COL_COVER_SHARE = 0.85      # share of footprints placed over ComCat's location column
HYPO_SD_KM = 40.0           # hypocentre-unit preference around ComCat's epicentre
NU_T = math.inf             # Laplace components are Gaussian: a multivariate t's shared radial factor
                            # wastes most samples in the 50-200 dimensions of (u, eps)
MAX_FOOTPRINTS = 24
GN_ITERS = 12
LOOKAHEAD_MIN = (30, 120, 480, 1e9)
CHUNK = 512
DROP_W = 1e-8               # particles whose weight stays below this in a stage get no outcomes (weight set to 0)
STATION_INFO_NATS = 1.0     # Laplace components only once the stations separate the particles by this much (sd)
LOG_DMW_DLAMBDA = math.log((2.0 / 3.0) / math.log(10.0))


# ============================================================================ footprints and the prior density

@dataclass(frozen=True)
class Footprint:
    n_col: int
    n_row: int
    col0: int
    row0: int


class FP:
    """Per-footprint constants of the prior density."""

    def __init__(self, pr: PR.Prior, f: Footprint):
        b = pr.basis
        self.f = f
        self.units = np.array([b.index(r, c) for c in range(f.col0, f.col0 + f.n_col)
                               for r in range(f.row0, f.row0 + f.n_row)], np.int64)
        idx = self.units
        n = idx.size
        self.n = n
        sp_ = pr.p["slip"]
        x, z = pr.along[idx], pr.downdip[idx]
        Lr, Wr = f.n_col * pr.unit_length_km, f.n_row * pr.unit_width_km
        r = np.sqrt(((x[:, None] - x[None, :]) / (sp_["corr_frac_strike"] * Lr)) ** 2
                    + ((z[:, None] - z[None, :]) / (sp_["corr_frac_dip"] * Wr)) ** 2)
        alpha = float(sp_["alpha"])
        Cg = np.log(alpha * alpha * PR.von_karman_h1(r) + 1.0)
        self.mu_g = -0.5 * math.log(alpha * alpha + 1.0)
        d = pr.depth[idx]
        dmax = float(pr.bottom[idx].max())
        self.log_t = np.log(1.0 - np.exp(-float(sp_["taper_k"]) * (dmax - d) / dmax))
        self.area = pr.area_m2[idx]
        self.mu = float(sp_["rigidity_pa"])
        L = PR._cholesky(Cg)                 # the sampler's own factor (with its jitter): its law is N(mu_g, L L^T)
        self.L = L
        Li = np.linalg.solve(L, np.eye(n))
        Ci = Li.T @ Li
        e = np.ones(n) / math.sqrt(n)
        a = float(e @ Ci @ e)
        self.Q = Ci - np.outer(Ci @ e, Ci @ e) / a                  # precision of g off the constant direction
        ld = 2.0 * float(np.sum(np.log(np.diag(L))))
        self.const = -0.5 * (n - 1) * math.log(2 * math.pi) - 0.5 * ld - 0.5 * math.log(a) - 0.5 * math.log(n)
        self.log_pos = -math.log(pr.basis.n_cols - f.n_col + 1) - math.log(pr.basis.n_rows - f.n_row + 1)

    def lam(self, u: np.ndarray) -> np.ndarray:
        """ln M0 of log-slips u [..., n]."""
        return np.log(self.mu) + logsumexp(u + np.log(self.area), axis=-1)

    def log_perp(self, u: np.ndarray) -> np.ndarray:
        """log of the density of g off the constant direction at the shape of u, times the Jacobian 1/sqrt(n)."""
        r = u - self.log_t - self.mu_g
        return self.const - 0.5 * np.einsum("...i,ij,...j->...", r, self.Q, r)


def log_size_pmf(pr: PR.Prior, mw: np.ndarray, n_col: int, n_row: int) -> np.ndarray:
    """log P(n_col, n_row | Mw) of the prior's rounding of the Allen & Hayes draws."""
    mw = np.asarray(mw, np.float64)
    rs = pr.p["rupture_size"]
    a, b_, sl = rs["length"]
    mL = a + b_ * mw
    w = rs["width"]
    mW = np.where(mw <= w["hinge_mw"], w["below"][0] + w["below"][1] * mw, w["above"][0] + w["above"][1] * mw)
    out = np.zeros_like(mw)
    for n, nmax, med, s, unit in ((n_col, pr.basis.n_cols, mL, sl, pr.unit_length_km),
                                  (n_row, pr.basis.n_rows, mW, float(w["sigma"]), pr.unit_width_km)):
        lo = -np.inf if n <= 1 else (math.log10((n - 0.5) * unit) - med) / s
        hi = np.inf if n >= nmax else (math.log10((n + 0.5) * unit) - med) / s
        out += _log_diff_ndtr(hi, lo)
    return out


def _log_diff_ndtr(hi, lo):
    hi = np.broadcast_to(np.asarray(hi, np.float64), np.broadcast(hi, lo).shape)
    lo = np.broadcast_to(np.asarray(lo, np.float64), hi.shape)
    # log(Phi(hi) - Phi(lo)), stably on either tail
    flip = lo > 0
    h = np.where(flip, -lo, hi)
    l_ = np.where(flip, -hi, lo)
    a, b = log_ndtr(h), log_ndtr(l_)
    with np.errstate(divide="ignore", invalid="ignore"):
        return a + np.log1p(-np.exp(np.minimum(b - a, 0.0)))


def log_mw_pdf(pr: PR.Prior, mw) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return np.log(pr.mw_pdf(mw))


def log_prior_fu(pr: PR.Prior, fp: FP, u: np.ndarray) -> np.ndarray:
    """log p(f, u) [...] for log-slips u [..., n] on footprint fp."""
    lam = fp.lam(u)
    mw = (2.0 / 3.0) * (lam / math.log(10.0) - 9.1)
    return (log_mw_pdf(pr, mw) + LOG_DMW_DLAMBDA + log_size_pmf(pr, mw, fp.f.n_col, fp.f.n_row) + fp.log_pos
            + fp.log_perp(u))


# ============================================================================ particles

@dataclass
class Particles:
    f: list                       # [N] Footprint
    u: list                       # [N] log-slip arrays
    hypo_unit: np.ndarray         # [N] basis unit index of the hypocentre
    hypo: np.ndarray              # [N, 3]
    eps: np.ndarray               # [N, G]
    log_p: np.ndarray             # [N] log prior density (f, u, hypocentre, eps)
    log_q: np.ndarray             # [N] log proposal density, same coordinates

    @property
    def n(self) -> int:
        return len(self.f)


def mw_of(fp: FP, u: np.ndarray) -> float:
    return float(PR.m0_to_mw(math.exp(float(fp.lam(u)))))


class Refiner:
    """One episode's refinement: the physics (``v2_generate_season.Physics``-like object), its event and streams."""

    def __init__(self, ph, ed, rows: list[dict], t_start: float, horizon: float, seed: int = 0,
                 n_particles: int = N_PARTICLES, log=print, workers: int = 1):
        if getattr(ph.prior, "zone_mode", False):
            # the footprints here are a regular n_cols x n_rows grid with one unit length and width (the
            # single-basis prior): Japan Trench, Peru-Chile and Tonga-Kermadec. A zone of two bases (Aleutians,
            # Cascadia) draws its footprints by the zone rule (prior.Prior._sample_zone: columns of their own
            # lengths, rows clipped per column), whose placement and size pmfs log_prior does not have yet.
            raise NotImplementedError("the continuous refinement has no prior density for a zone of two bases "
                                      f"({type(ph.basis).__name__}); catalogue-truth seasons do not use it")
        self.ph = ph
        self.pr = ph.prior
        self.basis = ph.basis
        self.store = ph.store
        self.origin = float(ed.origin)
        self.grid = O.episode_grid(self.origin, t_start, horizon)
        self.horizon = horizon
        self.rows = O.visible_rows(rows)
        self.streams = O.streams_from_event(ed, self.origin, t_start, horizon, ph.rmap, ph.site_table, ph.gauge_cols,
                                            ph.dart_noise)
        self.disc = ph.disc
        self.rng = np.random.Generator(np.random.PCG64([int(seed), 77]))
        self.N = int(n_particles)
        self.workers = int(workers)
        self.log = log
        self.G = len(ph.cat.gauge_ids)
        self.sigma_site = PR.site_sigma(ph.params)
        self.unit_rows = ph.unit_rows
        self._fp: dict[Footprint, FP] = {}
        self._eta: dict[tuple, np.ndarray] = {}
        self.zones = ph.zones
        self.fg_zone = np.array([PR.site_factor(ph.site_table, z["gauge"]) if z["gauge"] else 1.0 for z in ph.zones])
        groups: dict[str, list] = {}
        for st in self.streams:
            groups.setdefault(O.station_key(st), []).append(st)
        self.stations = []
        zone_gauges = {z["gauge"]: i for i, z in enumerate(ph.zones) if z["gauge"]}
        for key in sorted(groups):
            sts = groups[key]
            seq = O.disc_sequence(sts, self.origin)
            if seq is None:
                continue
            st0 = sts[0]
            gid = st0.sid.split(":", 1)[1]
            U = self.store.G[st0.rkind][:, st0.row, :].astype(np.float64)
            if st0.uplift:
                U = U - U[:, :1]
            self.stations.append({"key": key, "st": st0, "seq": seq, "U": U,
                                  "cls": "dart" if st0.rkind == "dart" else "gauge",
                                  "zone": zone_gauges.get(gid) if st0.rkind == "gauge" else None,
                                  "col": st0.scale_col})
        self.data_cols = sorted({s["col"] for s in self.stations if s["col"] is not None})
        on = (lambda us: True) if self.unit_rows is None else (lambda us: all(int(x) in self.unit_rows for x in us))
        self.on_store = on
        self._pos_ok: dict[tuple[int, int], list[tuple[int, int]]] = {}
        self._accept = None

    # ------------------------------------------------------------------ helpers
    def fp(self, f: Footprint) -> FP:
        if f not in self._fp:
            self._fp[f] = FP(self.pr, f)
        return self._fp[f]

    def positions(self, n_col: int, n_row: int) -> list[tuple[int, int]]:
        """Footprint positions of a size that lie on the store (all of them for a full store)."""
        k = (n_col, n_row)
        if k not in self._pos_ok:
            b = self.basis
            out = []
            for c0 in range(b.n_cols - n_col + 1):
                for r0 in range(b.n_rows - n_row + 1):
                    us = [b.index(r, c) for c in range(c0, c0 + n_col) for r in range(r0, r0 + n_row)]
                    if self.on_store(us):
                        out.append((c0, r0))
            self._pos_ok[k] = out
        return self._pos_ok[k]

    def srow(self, units: np.ndarray) -> np.ndarray:
        return units if self.unit_rows is None else np.array([self.unit_rows[int(x)] for x in units], np.int64)

    def slip_matrix(self, P: Particles) -> sp.csr_matrix:
        ind, dat, ptr = [], [], [0]
        for f, u in zip(P.f, P.u, strict=True):
            fp = self.fp(f)
            ind.append(self.srow(fp.units))
            dat.append(np.exp(u))
            ptr.append(ptr[-1] + fp.n)
        return sp.csr_matrix((np.concatenate(dat), np.concatenate(ind), np.array(ptr)),
                             shape=(P.n, self.store.n_src))

    def etas(self, lat: float, lon: float, mw: float) -> np.ndarray:
        key = C.field_key(lat, lon, mw)
        if key not in self._eta:
            self._eta[key] = C.zone_etas(lat, lon, mw, self.zones)
        return self._eta[key]

    # ------------------------------------------------------------------ ComCat information at a time
    def comcat_info(self, t: float) -> dict:
        """Mw grid posterior (prior x ComCat magnitude likelihood, location at ComCat's latest solution) and that
        solution's location, from the rows released by t (none: the prior)."""
        rel = [r for r in self.rows if O.iso_to_epoch(r["release_utc"]) <= t]
        grid = np.arange(7.5 + 0.5 * MW_STEP, 9.3, MW_STEP)
        lp = log_mw_pdf(self.pr, grid)
        loc = None
        for r in sorted(rel, key=lambda r: O.iso_to_epoch(r["release_utc"])):
            if r.get("lat") is not None and r.get("lon") is not None:
                loc = (float(r["lat"]), float(r["lon"]), float(r.get("depth_km") or 20.0))
        if rel and loc is not None:
            n = grid.size
            geom_c = np.tile(np.array(loc), (n, 1))
            mech = np.tile(np.array([float(np.median([u.strike for u in self.basis.sources])), 15.0, 90.0]), (n, 1))
            cat = O.Catalogue(tag="mwgrid", index=np.arange(n), mw=grid, hypo=geom_c, centroid=geom_c, mech=mech,
                              indptr=np.zeros(n + 1, np.int64), units=np.zeros(0, np.int64), slip=np.zeros(0),
                              n_src=self.store.n_src, zone_ids=[], observed=np.zeros((n, 0), bool),
                              Y=np.zeros((n, 0, 3)), T_z=np.zeros((n, 0)), T_end=np.zeros((n, 0, 3)), gauge_ids=[],
                              eps=np.zeros((n, 0)))
            cc = O.comcat_loglik(rel, cat, self.ph.ms, self.origin, np.array([t]), layer=self.ph.layer)[:, 0]
            lp = lp + cc
        post = np.exp(lp - lp.max())
        post /= post.sum()
        loc_ll = self._hypo_loglik(rel, float(grid[int(np.argmax(post))]), loc, t) if rel and loc is not None else None
        return {"grid": grid, "post": post, "loc": loc if rel else None, "t": t, "loc_ll": loc_ll}

    def _hypo_loglik(self, rel: list[dict], mw: float, loc: tuple, t: float) -> np.ndarray:
        """ComCat's log-likelihood at t as a function of the hypocentre alone, at each basis unit's centre [n_units]
        (Mw, centroid and mechanism held at fixed values, so only the origin rows' location terms vary)."""
        n = len(self.basis.sources)
        hy = np.array([self.pr._point_in_unit(k, 0.5, 0.5) for k in range(n)])
        geom_c = np.tile(np.array(loc), (n, 1))
        mech = np.tile(np.array([float(np.median([u.strike for u in self.basis.sources])), 15.0, 90.0]), (n, 1))
        cat = O.Catalogue(tag="hypogrid", index=np.arange(n), mw=np.full(n, mw), hypo=hy, centroid=geom_c, mech=mech,
                          indptr=np.zeros(n + 1, np.int64), units=np.zeros(0, np.int64), slip=np.zeros(0),
                          n_src=self.store.n_src, zone_ids=[], observed=np.zeros((n, 0), bool),
                          Y=np.zeros((n, 0, 3)), T_z=np.zeros((n, 0)), T_end=np.zeros((n, 0, 3)), gauge_ids=[],
                          eps=np.zeros((n, 0)))
        ll = O.comcat_loglik(rel, cat, self.ph.ms, self.origin, np.array([t]), layer=self.ph.layer)[:, 0]
        return ll - float(np.max(ll))

    # ------------------------------------------------------------------ proposal B: the ComCat-informed prior
    def _q_mw(self, info: dict, mw: np.ndarray) -> np.ndarray:
        g = info["grid"]
        i = np.clip(np.floor((mw - (g[0] - 0.5 * MW_STEP)) / MW_STEP).astype(int), 0, g.size - 1)
        inside = (mw >= 7.5) & (mw <= 9.3)
        dens = np.where(inside, info["post"][i] / MW_STEP, 0.0)
        return (1.0 - MW_PRIOR_SHARE) * dens + MW_PRIOR_SHARE * self.pr.mw_pdf(mw)

    def _cover_col(self, info: dict) -> int | None:
        return None if info["loc"] is None else self.pr.column_of(info["loc"][0], info["loc"][1])

    def _log_q_pos(self, info: dict, f: Footprint) -> float:
        pos = self.positions(f.n_col, f.n_row)
        if (f.col0, f.row0) not in pos:
            return -math.inf
        c = self._cover_col(info)
        n_all = len(pos)
        if c is None:
            return -math.log(n_all)
        cov = [p for p in pos if p[0] <= c < p[0] + f.n_col]
        q = (1.0 - COL_COVER_SHARE) / n_all
        if cov:
            q += COL_COVER_SHARE * (1.0 / len(cov) if f.col0 <= c < f.col0 + f.n_col else 0.0)
        else:
            q += COL_COVER_SHARE / n_all
        return math.log(q)

    def acceptance(self, info: dict) -> float:
        """P(a size draw has a position on the store) under proposal B's magnitude law (1 on a full store)."""
        if self.unit_rows is None:
            return 1.0
        g = info["grid"]
        qm = self._q_mw(info, g) * MW_STEP
        tot = 0.0
        for nc in range(1, self.basis.n_cols + 1):
            for nr in range(1, self.basis.n_rows + 1):
                pm = np.exp(log_size_pmf(self.pr, g, nc, nr))
                if pm.max() < 1e-12 or not self.positions(nc, nr):
                    continue
                tot += float(np.sum(qm * pm))
        return tot

    def log_qB(self, info: dict, f: Footprint, u: np.ndarray, acc: float) -> float:
        fp = self.fp(f)
        lam = float(fp.lam(u))
        mw = (2.0 / 3.0) * (lam / math.log(10.0) - 9.1)
        lq = math.log(max(float(self._q_mw(info, np.array([mw]))[0]), 1e-300)) + LOG_DMW_DLAMBDA
        lq += float(log_size_pmf(self.pr, np.array([mw]), f.n_col, f.n_row)[0]) + self._log_q_pos(info, f)
        return lq + float(fp.log_perp(u)) - math.log(acc)

    def sample_B(self, info: dict, rng) -> tuple[Footprint, np.ndarray]:
        b = self.basis
        rs = self.pr.p["rupture_size"]
        g = info["grid"]
        c = self._cover_col(info)
        while True:
            if rng.random() < MW_PRIOR_SHARE:
                mw = self.pr.mw_from_u(float(rng.random()))
            else:
                i = int(np.searchsorted(np.cumsum(info["post"]), rng.random(), side="right"))
                mw = float(g[min(i, g.size - 1)] + (rng.random() - 0.5) * MW_STEP)
            z1, z2 = rng.standard_normal(2)
            L = self.pr.median_length_km(mw) * 10.0 ** (rs["length"][2] * z1)
            W = self.pr.median_width_km(mw) * 10.0 ** (rs["width"]["sigma"] * z2)
            nc = int(min(b.n_cols, max(1, round(L / self.pr.unit_length_km))))
            nr = int(min(b.n_rows, max(1, round(W / self.pr.unit_width_km))))
            pos = self.positions(nc, nr)
            if not pos:
                continue
            cov = [p for p in pos if c is not None and p[0] <= c < p[0] + nc]
            if c is not None and rng.random() < COL_COVER_SHARE:
                pick = cov[int(rng.integers(len(cov)))] if cov else pos[int(rng.integers(len(pos)))]
            else:
                pick = pos[int(rng.integers(len(pos)))]
            f = Footprint(nc, nr, pick[0], pick[1])
            fp = self.fp(f)
            gv = fp.mu_g + fp.L @ rng.standard_normal(fp.n)
            s = np.exp(gv + fp.log_t)
            s *= PR.mw_to_m0(mw) / (fp.mu * float(np.sum(fp.area * s)))
            return f, np.log(s)

    # ------------------------------------------------------------------ hypocentre and site terms
    def _hypo_q(self, info: dict, fp: FP, s: np.ndarray) -> np.ndarray:
        """Hypocentre unit proposal: the prior's slip x area times ComCat's location likelihood at the unit centres
        (or a 40 km Gaussian around its latest location), with a 1e-6 floor of the prior."""
        w = s * fp.area
        if info.get("loc_ll") is not None:
            ll = np.asarray(info["loc_ll"])[fp.units]
            w = w * np.exp(ll - ll.max()) + 1e-6 * w
        elif info["loc"] is not None:
            from . import faults
            lat = np.array([self.basis.sources[k].lat for k in fp.units])
            lon = np.array([self.basis.sources[k].lon for k in fp.units])
            d = np.asarray(faults.gc_km(info["loc"][0], info["loc"][1], lat, lon))
            w = w * np.exp(-0.5 * (d / HYPO_SD_KM) ** 2) + 1e-6 * w
        return w / w.sum()

    def finish(self, info: dict, f: Footprint, u: np.ndarray, rng) -> tuple[int, tuple, float, float]:
        """Hypocentre draw: (unit, (lat, lon, depth), log p(unit | s), log q(unit | s))."""
        fp = self.fp(f)
        s = np.exp(u)
        q = self._hypo_q(info, fp, s)
        k = int(min(fp.n - 1, np.searchsorted(np.cumsum(q), rng.random(), side="right")))
        p = s * fp.area / float(np.sum(s * fp.area))
        loc = self.pr._point_in_unit(int(fp.units[k]), float(rng.random()), float(rng.random()))
        return int(fp.units[k]), loc, math.log(p[k]), math.log(q[k])

    # ------------------------------------------------------------------ drawing a particle set
    def draw(self, info: dict, comps: list[dict], N: int, rng) -> Particles:
        acc = self.acceptance(info)
        wB = 1.0 if not comps else DEFENSIVE
        pis = np.array([c["pi"] for c in comps]) if comps else np.zeros(0)
        fs, us, hu, hy, eps, lp, lq = [], [], [], [], [], [], []
        dcols = np.array(self.data_cols, np.int64)
        for _ in range(N):
            e = self.sigma_site * PR.truncated_standard_normal(rng, self.G)     # the truncated prior (v2-oracle-0.9.3)
            if not comps or rng.random() < wB:
                f, u = self.sample_B(info, rng)
            else:
                c = comps[int(np.searchsorted(np.cumsum(pis), rng.random() * pis.sum(), side="right")).__index__()
                           if pis.size > 1 else 0]
                rad = 1.0 if math.isinf(NU_T) else math.sqrt(rng.chisquare(NU_T) / NU_T)
                x = c["m"] + c["Lc"] @ rng.standard_normal(c["m"].size) / rad
                f, u = c["f"], x[:c["n"]]
                e[dcols] = x[c["n"]:]
            fp = self.fp(f)
            k, loc, lpk, lqk = self.finish(info, f, u, rng)
            lpe = float(np.sum(PR.site_logpdf(e, self.sigma_site)))      # -inf beyond +-8 sd: a zero weight
            lpf = float(log_prior_fu(self.pr, fp, u))
            # mixture density at (f, u, eps of the data gauges)
            lpe_d = float(np.sum(PR.site_logpdf(e[dcols], self.sigma_site))) if dcols.size else 0.0
            terms = [math.log(wB) + self.log_qB(info, f, u, acc) + lpe_d]
            for c in comps:
                if c["f"] == f:
                    x = np.concatenate([u, e[dcols]])
                    terms.append(math.log((1.0 - wB) * c["pi"] / pis.sum()) + _log_mvt(x, c))
            lqf = float(logsumexp(terms))
            fs.append(f)
            us.append(u)
            hu.append(k)
            hy.append(loc)
            eps.append(e)
            lp.append(lpf + lpk + lpe)
            lq.append(lqf + lqk + (lpe - lpe_d))
        return Particles(f=fs, u=us, hypo_unit=np.array(hu), hypo=np.array(hy), eps=np.array(eps),
                         log_p=np.array(lp), log_q=np.array(lq))

    # ------------------------------------------------------------------ the particles as a catalogue
    def catalogue(self, P: Particles) -> O.Catalogue:
        n = P.n
        mw = np.empty(n)
        cen = np.empty((n, 3))
        mech = np.empty((n, 3))
        units, slips, ptr = [], [], [0]
        for i, (f, u) in enumerate(zip(P.f, P.u, strict=True)):
            fp = self.fp(f)
            s = np.exp(u)
            mw[i] = mw_of(fp, u)
            g = O.source_geometry(self.basis, fp.units, s)
            cen[i] = g["centroid"]
            mech[i] = (g["strike"], g["dip"], g["rake"])
            units.append(self.srow(fp.units))
            slips.append(s)
            ptr.append(ptr[-1] + fp.n)
        cat = self.ph.cat
        nz = len(cat.zone_ids)
        return O.Catalogue(tag="particles", index=np.arange(n), mw=mw, hypo=P.hypo, centroid=cen, mech=mech,
                           indptr=np.array(ptr), units=np.concatenate(units), slip=np.concatenate(slips),
                           n_src=self.store.n_src, zone_ids=list(cat.zone_ids),
                           observed=np.zeros((n, nz), bool), Y=np.zeros((n, nz, 3)), T_z=np.zeros((n, nz)),
                           T_end=np.full((n, nz, 3), np.nan), gauge_ids=list(cat.gauge_ids), eps=P.eps)

    # ------------------------------------------------------------------ exact log-likelihood
    def loglik(self, cat: O.Catalogue, t_lo: float, t_hi: float, rng) -> tuple[np.ndarray, dict, np.ndarray]:
        """Cumulative log-likelihood [N, T] on the grid up to t_hi (columns past t_hi hold the value at t_hi), the
        zone-gauge discrepancy draws (station zone index -> list of draws), conditional on data up to t_lo, and the
        ComCat part of the log-likelihood [N, T] (included in the first)."""
        chunks = [(a, min(cat.n, a + CHUNK)) for a in range(0, cat.n, CHUNK)]
        seeds = rng.integers(0, 2 ** 63 - 1, size=len(chunks))
        jobs = [(a, b, t_lo, t_hi, int(sd)) for (a, b), sd in zip(chunks, seeds, strict=True)]
        res = self._map("_loglik_chunk", cat, None, None, jobs)
        D = np.concatenate([r[0] for r in res], axis=0)
        draws: dict[int, list] = {}
        for r in res:
            for z, dd in r[1].items():
                draws.setdefault(z, []).extend(dd)
        np.cumsum(D, axis=1, out=D)
        cc = O.comcat_loglik(self.rows, cat, self.ph.ms, self.origin, self.grid, layer=self.ph.layer)
        D += cc
        return D, draws, cc

    def _loglik_chunk(self, cat: O.Catalogue, a: int, b: int, t_lo: float, t_hi: float, seed: int):
        grid = self.grid
        rng = np.random.Generator(np.random.PCG64(seed))
        D = np.zeros((b - a, grid.size))
        S = cat.slip_matrix()[a:b]
        draws: dict[int, list] = {}
        for stn in self.stations:
            seq, st0 = stn["seq"], stn["st"]
            p = self.disc[stn["cls"]]
            av = seq["avail"]
            n_hi = int(np.searchsorted(av, t_hi, side="right"))
            zone = stn["zone"]
            n_lo = int(np.searchsorted(av, t_lo, side="right")) if zone is not None else n_hi
            cols = np.searchsorted(grid, av, side="left")
            X = np.asarray(S @ stn["U"])
            Tarr = Dz.arrival_index(X)
            if st0.scale_col is not None:
                X *= (st0.f_g * np.exp(cat.eps[a:b, st0.scale_col]))[:, None]
            elif st0.f_g != 1.0:
                X *= st0.f_g
            if n_lo > 0:
                inc = Dz.station_loglik(X, Tarr, p, seq["lags_k"][:n_lo], seq["coef"][:n_lo], seq["u"][:n_lo],
                                        seq["sigma"][:n_lo])
                _add_cols(D, inc, cols[:n_lo])
            if zone is None:
                continue
            dd = Dz.ffbs_draws(X, Tarr, p, seq["lags_k"][:n_lo], seq["coef"][:n_lo], seq["u"][:n_lo],
                               seq["sigma"][:n_lo], rng)
            draws[zone] = dd
            if n_hi > n_lo:
                Xp = np.stack([Dz.apply(X[r], dd[r]) for r in range(b - a)])
                lk = seq["lags_k"][n_lo:n_hi]
                pred = np.zeros((b - a, lk.shape[0]))
                for l_ in range(lk.shape[1]):
                    pred += seq["coef"][n_lo:n_hi, l_][None, :] * Dz.extended(Xp, lk[:, l_])
                uu = seq["u"][n_lo:n_hi][None, :]
                s2 = (np.broadcast_to(np.asarray(seq["sigma"], np.float64), av.shape)[n_lo:n_hi] ** 2)[None, :]
                _add_cols(D, (uu * uu - (uu - pred) ** 2) / (2.0 * s2), cols[n_lo:n_hi])
        return D, draws

    def _map(self, name: str, cat, P, draws, jobs: list) -> list:
        """Run self.<name>(cat, [P, draws,] *job) over jobs, in a fork pool of self.workers processes."""
        extra = () if P is None else (P, draws)
        if self.workers <= 1 or len(jobs) <= 1:
            return [getattr(self, name)(cat, *extra, *j) for j in jobs]
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        from concurrent.futures.process import BrokenProcessPool
        _POOL_CTX.update(ref=self, name=name, cat=cat, extra=extra)
        # a worker that dies (on macOS, a forked child touching Accelerate/GCD can) breaks the executor instead of
        # hanging the run, as multiprocessing.Pool does; then retry once and fall back to this process
        for attempt in range(2):
            try:
                with ProcessPoolExecutor(min(self.workers, len(jobs)), mp_context=mp.get_context("fork")) as ex:
                    return list(ex.map(_pool_call, jobs, chunksize=max(1, len(jobs) // (4 * self.workers))))
            except BrokenProcessPool:
                self.log(f"{name}: a worker died (attempt {attempt + 1}); retrying")
        self.log(f"{name}: running in this process")
        return [getattr(self, name)(cat, *extra, *j) for j in jobs]

    # ------------------------------------------------------------------ zone outcomes
    def outcomes(self, cat: O.Catalogue, P: Particles, draws: dict, rng, need: np.ndarray) -> None:
        """Fill the catalogue's outcome arrays for the particles in ``need`` (indices): each zone's series with its
        discrepancy (the station's conditional draw for a zone gauge with data, else a prior draw), the site factor
        and eps, V1's truth on it."""
        need = np.asarray(need, np.int64)
        if need.size == 0:
            return
        # the travel-time fields of new (lat, lon, Mw) keys, in parallel, then shared with the outcome workers
        keys = {}
        for i_p in need:
            kk = C.field_key(P.hypo[i_p, 0], P.hypo[i_p, 1], cat.mw[i_p])
            if kk not in self._eta and kk not in keys:
                keys[kk] = (float(P.hypo[i_p, 0]), float(P.hypo[i_p, 1]), float(cat.mw[i_p]))
        if keys:
            jobs = [(v,) for v in keys.values()]
            etas = self._map("_eta_job", None, None, None, jobs)
            for kk, e in zip(keys, etas, strict=True):
                self._eta[kk] = e
        parts = np.array_split(need, max(1, math.ceil(need.size / (CHUNK // 4))))
        seeds = rng.integers(0, 2 ** 63 - 1, size=len(parts))
        res = self._map("_outcome_chunk", cat, P, draws, [(q, int(sd)) for q, sd in zip(parts, seeds, strict=True)])
        for q, (Y, Tz, Te, ob, ce) in zip(parts, res, strict=True):
            cat.Y[q], cat.T_z[q], cat.T_end[q], cat.observed[q], cat.censored[q] = Y, Tz, Te, ob, ce

    def _eta_job(self, _cat, v: tuple) -> np.ndarray:
        return C.zone_etas(v[0], v[1], v[2], self.zones)

    def _outcome_chunk(self, cat: O.Catalogue, P: Particles, draws: dict, idx: np.ndarray, seed: int):
        rng = np.random.Generator(np.random.PCG64(seed))
        store = self.store
        dt = float(store.t_s[1] - store.t_s[0])
        S = cat.slip_matrix()[idx].toarray()
        nz = len(self.zones)
        X = np.zeros((idx.size, nz, store.t_s.size))
        for kind in ("gauge", "zone"):
            zi = [i for i, z in enumerate(self.zones) if z["kind"] == kind]
            if zi:
                X[:, zi, :] = np.einsum("nu,urt->nrt", S, store.G[kind][:, [self.zones[i]["row"] for i in zi], :],
                                        optimize=True)
        Y = np.zeros((idx.size, nz, 3))
        Tz = np.zeros((idx.size, nz))
        Te = np.full((idx.size, nz, 3), np.nan)
        ob = np.zeros((idx.size, nz), bool)
        ce = np.zeros((idx.size, nz), bool)
        pg = self.disc["gauge"]
        on = Dz.params_on(self.disc)
        for r, i_p in enumerate(idx):
            et = self.etas(P.hypo[i_p, 0], P.hypo[i_p, 1], cat.mw[i_p])
            for i in range(nz):
                x = X[r, i]
                if on:
                    d = draws[i][i_p] if i in draws else (Dz.draw(rng, x, pg) if pg.on() else None)
                    x = Dz.apply(x, d)
                rec = C.truth_record(x * self.fg_zone[i] * math.exp(float(P.eps[i_p, i])), float(et[i]), dt)
                Y[r, i] = (rec["H2"], rec["Z"], rec["Z"])
                Tz[r, i] = rec["T_z"]
                Te[r, i] = rec["T_end"]
                ob[r, i], ce[r, i] = rec["observed"], rec["censored"]
        return Y, Tz, Te, ob, ce

    @staticmethod
    def station_information(W: np.ndarray, d_st: np.ndarray) -> float:
        """How far the stations already separate the particles: the larger of the weighted and the plain sd (nats)
        of their log-likelihood d_st [N] over the particles with weight W > 0. The plain sd matters when the weights
        have collapsed, where the weighted one is near 0 however sharp the stations are. Below STATION_INFO_NATS the
        ComCat-informed prior is the better proposal and no Laplace components are fitted."""
        live = W > 0
        if live.sum() < 2:
            return 0.0
        w, d = W[live] / W[live].sum(), d_st[live]
        m = float(np.sum(w * d))
        return max(math.sqrt(max(float(np.sum(w * (d - m) ** 2)), 0.0)), float(np.std(d)))

    def cc_footprint(self, f: Footprint, u: np.ndarray, t: float) -> float:
        """log of ComCat's likelihood at t for footprint f with log-slips u, the hypocentre summed over the
        footprint's units with the prior's weights (slip x area; each unit at its centre)."""
        fp = self.fp(f)
        s = np.exp(u)
        lpk = np.log(s * fp.area / float(np.sum(s * fp.area)))
        n = fp.n
        hy = np.array([self.pr._point_in_unit(int(k), 0.5, 0.5) for k in fp.units])
        P = Particles(f=[f] * n, u=[u] * n, hypo_unit=np.asarray(fp.units), hypo=hy, eps=np.zeros((n, self.G)),
                      log_p=np.zeros(n), log_q=np.zeros(n))
        cc = O.comcat_loglik(self.rows, self.catalogue(P), self.ph.ms, self.origin, np.array([t]),
                             layer=self.ph.layer)[:, 0]
        return float(logsumexp(lpk + cc))

    # ------------------------------------------------------------------ Laplace components
    def surrogate_data(self, t: float, units: np.ndarray) -> list[dict]:
        """Per station, the innovations released by t with the filtered unit series of ``units`` (store rows)."""
        out = []
        for stn in self.stations:
            seq = stn["seq"]
            n = int(np.searchsorted(seq["avail"], t, side="right"))
            if n == 0:
                continue
            U = stn["U"][units]
            lk = seq["lags_k"][:n]
            coef = seq["coef"][:n]
            A = np.zeros((units.size, n))
            Ad = np.zeros((units.size, n))
            for l_ in range(lk.shape[1]):
                A += coef[None, :, l_] * Dz.extended(U, lk[:, l_])
                Ad += coef[None, :, l_] * 0.5 * (Dz.extended(U, lk[:, l_] + 1) - Dz.extended(U, lk[:, l_] - 1))
            out.append({"stn": stn, "A": A, "Ad": Ad, "u": seq["u"][:n],
                        "s2": np.broadcast_to(np.asarray(seq["sigma"], np.float64), seq["avail"].shape)[:n] ** 2,
                        "blk": np.floor_divide(lk[:, 0], Dz.BLOCK_MIN), "U": U})
        return out

    def laplace(self, f: Footprint, sdat: list[dict], uidx: dict, x0: np.ndarray, info: dict) -> dict | None:
        """Gauss-Newton fit of (u, eps of the data gauges) on footprint f to the surrogate posterior; the
        component (mean, Cholesky of the covariance, log evidence)."""
        fp = self.fp(f)
        n = fp.n
        dcols = self.data_cols
        nd = len(dcols)
        rows_ = np.array([uidx[int(r)] for r in self.srow(fp.units)])
        mwg, mwlp = info["grid"], np.log(np.maximum(info["post"], 1e-300)) - log_mw_pdf(self.pr, info["grid"])

        def cc_mw(mw):                          # ComCat's magnitude term (interpolated on the grid)
            return float(np.interp(mw, mwg, mwlp))

        def objective(x, want_grad):
            u, e = x[:n], x[n:]
            s = np.exp(u)
            val = float(log_prior_fu(self.pr, fp, u)) + float(np.sum(norm.logpdf(e, scale=self.sigma_site)))
            lam = float(fp.lam(u))
            mw = (2.0 / 3.0) * (lam / math.log(10.0) - 9.1)
            val += cc_mw(mw)
            if not want_grad:
                for d in sdat:
                    val += _surrogate(d, rows_, s, e, dcols, self.disc, None)[0]
                return val, None, None
            Pn = n + nd
            Hm = np.zeros((Pn, Pn))
            gr = np.zeros(Pn)
            for d in sdat:
                v, g_, H_ = _surrogate(d, rows_, s, e, dcols, self.disc, (n, nd))
                val += v
                gr += g_
                Hm += H_
            # prior: the Gaussian part off the constant direction, the magnitude terms along it
            r = u - fp.log_t - fp.mu_g
            gr[:n] -= fp.Q @ r
            Hm[:n, :n] += fp.Q
            w = np.exp(u + np.log(fp.area) - logsumexp(u + np.log(fp.area)))
            h = 1e-3

            def phi(lm):
                m_ = (2.0 / 3.0) * (lm / math.log(10.0) - 9.1)
                return float(log_mw_pdf(self.pr, m_) + log_size_pmf(self.pr, m_, f.n_col, f.n_row)) + cc_mw(m_)

            p0, pp, pm = phi(lam), phi(lam + h), phi(lam - h)
            d1 = (pp - pm) / (2 * h) if np.isfinite(pp + pm) else 0.0
            d2 = (pp - 2 * p0 + pm) / (h * h) if np.isfinite(pp + pm + p0) else -1.0
            gr[:n] += d1 * w
            Hm[:n, :n] += max(-d2, 1.0) * np.outer(w, w)
            if d1 < 0:
                Hm[:n, :n] += -d1 * (np.diag(w) - np.outer(w, w))
            gr[n:] -= e / self.sigma_site ** 2
            Hm[n:, n:] += np.eye(nd) / self.sigma_site ** 2
            return val, gr, Hm

        x = x0.copy()
        val, gr, Hm = objective(x, True)
        if not np.isfinite(val):
            return None
        for _ in range(GN_ITERS):
            try:
                step = np.linalg.solve(Hm + 1e-9 * np.eye(Hm.shape[0]), gr)
            except np.linalg.LinAlgError:
                break
            t = 1.0
            improved = False
            while t > 1e-3:
                xn = x + t * step
                vn, _, _ = objective(xn, False)
                if np.isfinite(vn) and vn >= val - 1e-9:
                    improved = True
                    break
                t *= 0.5
            if not improved:
                break
            x = xn
            vold = val
            val, gr, Hm = objective(x, True)
            if abs(val - vold) < 1e-3:
                break
        try:
            Lh = np.linalg.cholesky(Hm + 1e-9 * np.eye(Hm.shape[0]))
        except np.linalg.LinAlgError:
            return None
        Lc = np.linalg.inv(Lh).T                      # covariance Hm^-1 = Lc Lc^T
        logdet_cov = -2.0 * float(np.sum(np.log(np.diag(Lh))))
        return {"f": f, "n": n, "m": x, "Lc": Lc, "logdet": logdet_cov, "val": val,
                "evid": val + 0.5 * logdet_cov + 0.5 * x.size * math.log(2 * math.pi)}

    def components(self, P: Particles, W: np.ndarray, t: float, info: dict, old: list[dict]) -> list[dict]:
        """Laplace components at time t from the particles P with normalised weights W [N]."""
        mass: dict[Footprint, float] = {}
        for f, w in zip(P.f, W, strict=True):
            mass[f] = mass.get(f, 0.0) + float(w)
        top = sorted(mass, key=lambda f: -mass[f])
        keep, cum = [], 0.0
        for f in top:
            keep.append(f)
            cum += mass[f]
            if cum >= 0.999 or len(keep) >= MAX_FOOTPRINTS:
                break
        extra = []
        for f in keep[:3]:
            for dc, dr, ddc, ddr in ((1, 0, 0, 0), (-1, 0, 0, 0), (0, 1, 0, 0), (0, -1, 0, 0),
                                     (0, 0, 1, 0), (0, 0, -1, 0), (0, 0, 0, 1), (0, 0, 0, -1)):
                g = Footprint(f.n_col + ddc, f.n_row + ddr, f.col0 + dc, f.row0 + dr)
                if (g.n_col >= 1 and g.n_row >= 1 and g not in keep and g not in extra
                        and (g.col0, g.row0) in self.positions(g.n_col, g.n_row)):
                    extra.append(g)
        cand = keep + extra[:MAX_FOOTPRINTS]
        allu = np.unique(np.concatenate([self.srow(self.fp(f).units) for f in cand]))
        uidx = {int(r): k for k, r in enumerate(allu)}
        sdat = self.surrogate_data(t, allu)
        prev = {c["f"]: c for c in old}
        dcols = np.array(self.data_cols, np.int64)
        comps = []
        for f in cand:
            idx = [i for i, g in enumerate(P.f) if g == f]
            if f in prev:
                x0 = prev[f]["m"].copy()
            elif idx:
                w = W[idx] / max(W[idx].sum(), 1e-300)
                x0 = np.concatenate([np.einsum("i,ij->j", w, np.array([P.u[i] for i in idx])),
                                     np.einsum("i,ij->j", w, P.eps[idx][:, dcols]) if dcols.size else np.zeros(0)])
            else:
                fp = self.fp(f)
                mw0 = float(info["grid"][int(np.argmax(info["post"]))])
                s = np.exp(fp.log_t + fp.mu_g)
                s *= PR.mw_to_m0(mw0) / (fp.mu * float(np.sum(fp.area * s)))
                x0 = np.concatenate([np.log(s), np.zeros(dcols.size)])
            c = self.laplace(f, sdat, uidx, x0, info)
            if c is not None:
                comps.append(c)
        if not comps:
            return []
        # footprint weights: Laplace evidence with ComCat's magnitude term swapped for its full likelihood (location,
        # mechanism, magnitude) at the fitted slips, the hypocentre summed out
        mwg, mwlp = info["grid"], np.log(np.maximum(info["post"], 1e-300)) - log_mw_pdf(self.pr, info["grid"])
        for c in comps:
            u = c["m"][:c["n"]]
            c["evid_cc"] = (c["evid"] - float(np.interp(mw_of(self.fp(c["f"]), u), mwg, mwlp))
                            + self.cc_footprint(c["f"], u, t))
        ev = np.array([c["evid_cc"] for c in comps])
        ev = np.where(np.isfinite(ev), ev, -np.inf)
        pi = np.exp(ev - ev.max())
        pi /= pi.sum()
        for c, p in zip(comps, pi, strict=True):
            c["pi"] = float(p)
        return [c for c in comps if c["pi"] > 1e-4]

    # ------------------------------------------------------------------ the staged run
    def run(self, max_stages: int = 400) -> O.OracleResult:
        grid, origin = self.grid, self.origin
        T = grid.size
        tb = {k: np.zeros((len(self.zones), 3, T)) for k in (*O.TABLE_KEYS, "p_se")}
        tb["ess"] = np.zeros(T)
        stages = []
        comps: list[dict] = []
        k = 0
        prevP, nextW, next_info = None, None, 0.0
        N = self.N
        while k < T and len(stages) < max_stages:
            t0 = time.time()
            tk = float(grid[k])
            info = self.comcat_info(tk)
            if prevP is not None and next_info >= STATION_INFO_NATS:
                comps = self.components(prevP, nextW, tk, info, comps)
            else:
                comps = []
            t_fit = time.time() - t0
            P = self.draw(info, comps, N, self.rng)
            cat = self.catalogue(P)
            end = None
            done = np.zeros(P.n, bool)
            dropped = 0.0
            for la in LOOKAHEAD_MIN:
                t_hi = min(float(grid[-1]), tk + 60.0 * la)
                D, draws, cc = self.loglik(cat, tk, t_hi, self.rng)
                j_hi = int(np.searchsorted(grid, t_hi, side="right"))
                lw = D[:, k:j_hi] + (P.log_p - P.log_q)[:, None]
                W = O.posterior(lw, inplace=True)
                # outcomes only for particles that matter in this window (weight >= DROP_W at some minute); the
                # rest are dropped (weight 0) and their largest mass is reported. Zone-gauge draws are conditional
                # on data to tk, the same in every call.
                need = (W.max(axis=1) >= DROP_W) & ~done
                self.outcomes(cat, P, draws, self.rng, np.flatnonzero(need))
                done |= need
                if not done.all():
                    dropped = max(dropped, float(W[~done].sum(axis=0).max()))
                    W[~done] = 0.0
                    W /= W.sum(axis=0, keepdims=True)
                sub = O.tables(cat, W, grid[k:j_hi] - origin, self.horizon - origin)
                cert = RG.se_certificate(sub)
                bad = np.flatnonzero(cert["se_by_minute_max"] > RG.SE_TOL)
                if bad.size:
                    end = k + max(int(bad[0]), 1)
                    break
                if j_hi >= T:
                    end = T
                    break
            if end is None:
                end = j_hi
            m = end - k
            for key, arr in tb.items():
                if key == "ess":
                    arr[k:end] = sub["ess"][:m]
                else:
                    arr[..., k:end] = sub[key][..., :m]
            ok0 = bool(cert["se_by_minute_max"][0] <= RG.SE_TOL)
            stages.append({"start_min": round((tk - origin) / 60.0, 2), "end_min": round((grid[end - 1] - origin)
                           / 60.0, 2), "n": N, "n_components": len(comps), "ess_start": float(sub["ess"][0]),
                           "ess_end": float(sub["ess"][m - 1]), "first_minute_ok": ok0, "fit_s": round(t_fit, 1),
                           "n_outcomes": int(done.sum()), "dropped_mass": dropped,
                           "s": round(time.time() - t0, 1)})
            self.log(f"stage {len(stages)}: minutes {stages[-1]['start_min']:.0f}-{stages[-1]['end_min']:.0f} "
                     f"N={N} comps={len(comps)} ess {stages[-1]['ess_start']:.0f}->{stages[-1]['ess_end']:.0f} "
                     f"{'ok' if ok0 else 'FAIL'} ({stages[-1]['s']:.0f} s)")
            if not ok0 and N < N_MAX:
                N = min(N_MAX, 2 * N)
            elif ok0 and N > self.N and stages[-1]["ess_start"] > 4000:
                N = max(self.N, N // 2)
            # the exact weights of these particles at the next stage's first minute (when the window reaches it):
            # footprints for the next components, and the stations' information there
            prevP = P
            if m < W.shape[1]:
                nextW = W[:, m]
                next_info = self.station_information(nextW, D[:, end] - cc[:, end])
            else:
                nextW, next_info = W[:, m - 1], 0.0
            stages[-1]["station_info_next"] = round(next_info, 2)
            k = end
        res_tb = {kk: tb[kk].astype(np.float32) for kk in (*O.TABLE_KEYS, "p_se")}
        res_tb["ess"] = tb["ess"]
        meta = {"refine_version": VERSION, "oracle_version": O.ORACLE_VERSION, "stages": stages,
                "n_streams": len(self.streams), "discrepancy": self.disc.get("version"),
                "final_error_layer": ({kk: float(self.ph.layer[kk]) for kk in O.MS.FINAL_KEYS}
                                      if O.MS.layer_on(self.ph.layer) else None),
                "tables": "refined", "complete": k >= T}
        return O.OracleResult(tables=res_tb, t_grid=grid[:max(k, 1)] if k < T else grid, origin=origin,
                              horizon=self.horizon, zone_ids=[z["zone_id"] for z in self.zones], meta=meta)


# ============================================================================ numerics

_POOL_CTX: dict = {}


def _pool_call(job):
    c = _POOL_CTX
    return getattr(c["ref"], c["name"])(c["cat"], *c["extra"], *job)


def _add_cols(D: np.ndarray, inc: np.ndarray, cols: np.ndarray) -> None:
    """D[:, c] += sum of inc's columns that fall in column c (cols non-decreasing; past the grid: dropped)."""
    if inc.shape[1] == 0:
        return
    T = D.shape[1]
    keep = cols < T
    inc, cols = inc[:, keep], cols[keep]
    if cols.size == 0:
        return
    starts = np.flatnonzero(np.r_[True, cols[1:] != cols[:-1]])
    D[:, cols[starts]] += np.add.reduceat(inc, starts, axis=1)


def _log_mvt(x: np.ndarray, c: dict) -> float:
    d = x.size
    z = np.linalg.solve(c["Lc"], x - c["m"])
    q = float(z @ z)
    if math.isinf(NU_T):
        return -0.5 * d * math.log(2 * math.pi) - 0.5 * c["logdet"] - 0.5 * q
    return (math.lgamma(0.5 * (NU_T + d)) - math.lgamma(0.5 * NU_T) - 0.5 * d * math.log(NU_T * math.pi)
            - 0.5 * c["logdet"] - 0.5 * (NU_T + d) * math.log1p(q / NU_T))


def _surrogate(d: dict, rows_: np.ndarray, s: np.ndarray, e: np.ndarray, dcols: list[int], disc: dict, shape):
    """One station's Gaussian surrogate log-likelihood at slips s (and its gradient and Gauss-Newton Hessian in
    (u, eps_data) when ``shape`` = (n, nd)): innovations with each 15-min block's amplitude and timing coefficients
    marginalised (their sd at the plug-in arrival, no shift), blocks independent."""
    stn = d["stn"]
    st0 = stn["st"]
    p = disc[stn["cls"]] if Dz.params_on(disc) else Dz.OFF
    A = d["A"][rows_]
    Ad = d["Ad"][rows_]
    sc_ = st0.f_g
    gi = None
    if st0.scale_col is not None:
        gi = dcols.index(st0.scale_col) if st0.scale_col in dcols else None
        sc_ *= math.exp(float(e[gi])) if gi is not None else 1.0
    a = sc_ * (s @ A)
    bd = sc_ * (s @ Ad)
    mean = p.mu_a * a
    r = d["u"] - mean
    s2 = d["s2"]
    X = s @ d["U"][rows_]
    Tarr = int(Dz.arrival_index(X[None])[0])
    blk = d["blk"]
    sig_c, sig_e = Dz.block_sigmas(p, np.array(float(Tarr)), np.array(float(round(p.mu_tau))), blk)
    h1, h2 = sig_c * a, sig_e * bd
    starts = np.flatnonzero(np.r_[True, blk[1:] != blk[:-1]])

    def bsum(v):
        return np.add.reduceat(v, starts, axis=0)

    m11, m12, m22 = 1 + bsum(h1 * h1 / s2), bsum(h1 * h2 / s2), 1 + bsum(h2 * h2 / s2)
    det = m11 * m22 - m12 * m12
    z1, z2 = bsum(h1 * r / s2), bsum(h2 * r / s2)
    quad = float(np.sum(r * r / s2)) - float(np.sum((m22 * z1 * z1 - 2 * m12 * z1 * z2 + m11 * z2 * z2) / det))
    val = -0.5 * quad - 0.5 * float(np.sum(np.log(det))) + 0.5 * float(np.sum(d["u"] ** 2 / s2))
    if shape is None:
        return val, None, None
    n, nd = shape
    Jm = (p.mu_a * sc_) * (A * s[:, None]).T                      # d mean / d u  [n_i, n]
    if gi is not None:
        Jm = np.concatenate([Jm, np.zeros((Jm.shape[0], nd))], axis=1)
        Jm[:, n + gi] = mean
    else:
        Jm = np.concatenate([Jm, np.zeros((Jm.shape[0], nd))], axis=1)
    Jw = Jm / s2[:, None]
    # Sigma^-1 = D^-1 - D^-1 H M^-1 H^T D^-1 per block
    K1, K2 = bsum(Jw * h1[:, None]), bsum(Jw * h2[:, None])        # [nb, P]
    i11, i12, i22 = m22 / det, -m12 / det, m11 / det
    Hm = Jm.T @ Jw - (K1.T @ (i11[:, None] * K1) + K1.T @ (i12[:, None] * K2) + K2.T @ (i12[:, None] * K1)
                      + K2.T @ (i22[:, None] * K2))
    gr = Jw.T @ r - (K1.T @ (i11 * z1 + i12 * z2) + K2.T @ (i12 * z1 + i22 * z2))
    return val, gr, Hm
