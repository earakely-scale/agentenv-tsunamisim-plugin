"""The published Tier-1 prior of a zone: magnitude, rupture size and position, hypocentre, stochastic slip on the unit
sources of the zone's fault basis, and the Tier-1 gauge site term (docs/v2/prior.md).

Every parameter lives in one versioned file, ``data/v2/prior/<zone>.json`` (``prior_version``), read by
:func:`load_params`. A later source-error model (M1b) changes the prior by a new version of that file, never by code
constants. A scenario is a pure function of (params, basis, seed, index): :meth:`Prior.scenario` draws it from its own
PCG64 stream seeded with [seed, index], so any scenario can be redrawn alone.

Draw (:meth:`Prior.sample`):
  1. Mw from the tapered Gutenberg-Richter law (Kagan 2002) in seismic moment, survival
     G(M) = (M_t / M)^beta exp((M_t - M) / M_c), conditioned on M_t <= M <= M_max (Mw 7.5 to 9.3); one uniform, inverse
     CDF by bisection on log10 M. beta and the corner moment are in the params file (sources there).
     Mw = (2/3)(log10 M0 - 9.1).
  2. Rupture length and width from Allen & Hayes (2017, interface, Table 2): log10 L = a_L + b_L Mw + sigma_L z1,
     log10 W = (bilinear, saturating) + sigma_W z2, z1 and z2 independent standard normals.
  3. On the basis: n_col = round(L / median unit length), n_row = round(W / median unit width), each clipped to
     [1, basis size]. The rupture's first column is uniform over every position that keeps the rupture inside the
     basis (or, with ``cover_col``, over the positions whose columns include that column) and its first row uniform
     over the rows that fit.
  4. Slip (LeVeque et al. 2016, with a k^-2 spectrum): a Gaussian field g over the rupture's unit sources with mean
     mu_g = log(mean) - 0.5 log(alpha^2 + 1) and covariance C_g = log(alpha^2 C + 1), C the von Karman correlation of
     Hurst exponent H = 1 (2-D amplitude spectrum falling as k^-2 beyond the corner wavenumbers; Mai & Beroza 2002)
     with correlation lengths a_s = f_s L_r, a_d = f_d W_r (the rupture's own along-strike and down-dip extents);
     slip = exp(g), so its marginals are log-normal with coefficient of variation alpha. Distances are measured on
     the fault (unit sources' along-strike and down-dip positions). Then LeVeque's down-dip taper
     tau(d) = 1 - exp(-k_taper (d_max - d) / d_max), d the unit source's centre depth and d_max the rupture's bottom
     depth, and a rescale so that sum mu A_j s_j = M0 (rigidity mu from the params). Slips are rounded to 1e-6 m.
     A sensitivity variant may add ``slip.depth_weight`` {boost, scale_km}: slip times
     1 + boost exp(-(d - d_top) / scale_km), d_top the basis's shallowest unit centre, before the rescale. No zone's
     params file has it.
  5. Hypocentre: a unit source drawn with probability proportional to its moment (slip x area; hypocentres favour
     high-slip regions, Mai, Spudich & Boatwright 2005), at a uniform position within its quadrilateral (bilinear in
     the mesh corners).

Tier-1 site term (decision 11): truth multiplies the noise-free gauge signal by f_g exp(eps), f_g the gauge's fixed
site factor (``site_factor``, from the grid's table ``load_site_table``) and eps ~ N(0, sigma_site^2) truncated to
+-SITE_TRUNC_SD sigma_site per gauge and episode (``draw_site_eps``; a draw beyond is redrawn). The truncation
(v2-oracle-0.9.3, docs/v2/oracle.md, "The site term's truncated prior") is fixed, not fitted: a normal draw passes 8 sd
about once in 1e15, so it changes nothing that could ever be observed (no site-term draw of the five final seasons,
the five scratch seasons or their catalogues passed it, so those are byte-identical under it), and it gives the oracle
a bounded support to integrate exactly.
The truth processor itself is not here (it belongs to the episode generator); :func:`site_scale` gives the
multiplier.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import faults

REPO_ROOT = Path(__file__).resolve().parents[2]
PRIOR_DIR = REPO_ROOT / "data" / "v2" / "prior"
MW_C = 9.1


def mw_to_m0(mw: float) -> float:
    return 10.0 ** (1.5 * mw + MW_C)


def m0_to_mw(m0: float) -> float:
    return (2.0 / 3.0) * (math.log10(m0) - MW_C)


def params_path(zone: str = "kuril_kamchatka") -> Path:
    return PRIOR_DIR / f"{zone}.json"


def load_params(zone_or_path: str | Path = "kuril_kamchatka") -> dict:
    p = Path(zone_or_path)
    if not p.suffix:
        p = params_path(str(zone_or_path))
    return json.loads(p.read_text())


# ------------------------------------------------------------------ special functions (numpy only)

def bessel_k1(x: np.ndarray) -> np.ndarray:
    """Modified Bessel function K1(x), x > 0: Abramowitz & Stegun 9.8.7 (with 9.8.3 for I1) for x <= 2 and 9.8.8
    for x > 2 (|relative error| < 2e-7)."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    lo = x <= 2.0
    xl = x[lo]
    t = xl / 3.75
    t2 = t * t
    i1 = xl * (0.5 + t2 * (0.87890594 + t2 * (0.51498869 + t2 * (0.15084934 + t2 * (0.02658733 + t2 * (
        0.00301532 + t2 * 0.00032411))))))
    y = (xl / 2.0) ** 2
    poly = 1.0 + y * (0.15443144 + y * (-0.67278579 + y * (-0.18156897 + y * (-0.01919402 + y * (
        -0.00110404 + y * (-0.00004686))))))
    out[lo] = (xl * np.log(xl / 2.0) * i1 + poly) / xl
    xh = x[~lo]
    z = 2.0 / xh
    poly = 1.25331414 + z * (0.23498619 + z * (-0.03655620 + z * (0.01504268 + z * (-0.00780353 + z * (
        0.00325614 + z * (-0.00068245))))))
    out[~lo] = poly * np.exp(-xh) / np.sqrt(xh)
    return out


def von_karman_h1(r: np.ndarray) -> np.ndarray:
    """von Karman (Matern nu = 1) correlation r K1(r), 1 at r = 0."""
    r = np.asarray(r, dtype=float)
    out = np.ones_like(r)
    pos = r > 1e-12
    out[pos] = r[pos] * bessel_k1(r[pos])
    return out


def _cholesky(C: np.ndarray) -> np.ndarray:
    jit = 1e-10
    scale = float(np.mean(np.diag(C))) if C.size else 1.0
    for _ in range(8):
        try:
            return np.linalg.cholesky(C + jit * scale * np.eye(len(C)))
        except np.linalg.LinAlgError:
            jit *= 10.0
    raise np.linalg.LinAlgError("covariance not positive definite even with jitter")


# ------------------------------------------------------------------ scenario

@dataclass
class Scenario:
    seed: int
    index: int
    mw: float
    m0_nm: float
    length_km: float              # Allen & Hayes draw (continuous)
    width_km: float
    n_col: int
    n_row: int
    col0: int
    row0: int
    hypo_lat: float
    hypo_lon: float
    hypo_depth_km: float
    hypo_unit: int
    units: list[int] = field(default_factory=list)     # unit-source indices with slip
    slip_m: list[float] = field(default_factory=list)

    def slip_vector(self, n_src: int) -> np.ndarray:
        s = np.zeros(n_src)
        s[self.units] = self.slip_m
        return s

    def to_json(self) -> dict:
        return asdict(self)


class Prior:
    def __init__(self, params: dict, basis: faults.Basis | faults.ZoneBasis):
        self.p = params
        self.basis = basis
        self.zone_mode = isinstance(basis, faults.ZoneBasis)
        lens = np.array([u.length_km for u in basis.sources])
        wids = np.array([u.width_km for u in basis.sources])
        self.unit_length_km = float(np.median(lens))
        self.unit_width_km = float(np.median(wids))
        self.area_m2 = lens * wids * 1e6
        self.along = np.array([u.along_km for u in basis.sources])
        self.downdip = np.array([u.downdip_km for u in basis.sources])
        self.depth = np.array([u.depth_km for u in basis.sources])
        self.bottom = np.array([max(u.corners[2][2], u.corners[3][2]) for u in basis.sources])
        if self.zone_mode:
            self.col_length = np.asarray(basis.col_length_km, dtype=float)
            self.col_rows = np.array([basis.rows_of(c) for c in range(basis.n_cols)])
            self.col_cum = np.concatenate([[0.0], np.cumsum(self.col_length)])
            self._starts_cache: dict = {}
        mag = params["magnitude"]
        self.beta = float(mag["beta"])
        self.m_t = mw_to_m0(float(mag["mw_min"]))
        self.m_max = mw_to_m0(float(mag["mw_max"]))
        self.m_c = float(mag["corner_moment_nm"])

    @property
    def version(self) -> str:
        return self.p["prior_version"]

    # -- magnitude
    def survival(self, m0):
        m0 = np.asarray(m0, dtype=float)
        return (self.m_t / m0) ** self.beta * np.exp((self.m_t - m0) / self.m_c)

    def mw_cdf(self, mw) -> np.ndarray:
        """CDF of Mw under the truncated tapered GR law."""
        m0 = 10.0 ** (1.5 * np.asarray(mw, dtype=float) + MW_C)
        s_max = float(self.survival(self.m_max))
        return np.clip((1.0 - self.survival(m0)) / (1.0 - s_max), 0.0, 1.0)

    def mw_pdf(self, mw) -> np.ndarray:
        mw = np.asarray(mw, dtype=float)
        m0 = 10.0 ** (1.5 * mw + MW_C)
        dens_m0 = self.survival(m0) * (self.beta / m0 + 1.0 / self.m_c)
        s_max = float(self.survival(self.m_max))
        inside = (m0 >= self.m_t) & (m0 <= self.m_max)
        return np.where(inside, dens_m0 * m0 * 1.5 * math.log(10.0) / (1.0 - s_max), 0.0)

    def mw_from_u(self, u: float) -> float:
        target = u * (1.0 - float(self.survival(self.m_max)))
        lo, hi = math.log10(self.m_t), math.log10(self.m_max)
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            if 1.0 - float(self.survival(10.0 ** mid)) < target:
                lo = mid
            else:
                hi = mid
        return m0_to_mw(10.0 ** (0.5 * (lo + hi)))

    # -- rupture size
    def median_length_km(self, mw: float) -> float:
        a, b, _ = self.p["rupture_size"]["length"]
        return 10.0 ** (a + b * mw)

    def median_width_km(self, mw: float) -> float:
        w = self.p["rupture_size"]["width"]
        if mw <= w["hinge_mw"]:
            return 10.0 ** (w["below"][0] + w["below"][1] * mw)
        return 10.0 ** (w["above"][0] + w["above"][1] * mw)

    # -- draw
    def scenario(self, seed: int, index: int, **kw) -> Scenario:
        rng = np.random.Generator(np.random.PCG64([int(seed), int(index)]))
        return self.sample(rng, seed=seed, index=index, **kw)

    def sample(self, rng: np.random.Generator, *, seed: int = -1, index: int = -1, mw: float | None = None,
               cover_col: int | None = None) -> Scenario:
        b = self.basis
        rs = self.p["rupture_size"]
        u_mw = float(rng.random())
        if mw is None:
            mw = self.mw_from_u(u_mw)
        z1, z2 = (float(v) for v in rng.standard_normal(2))
        L = self.median_length_km(mw) * 10.0 ** (rs["length"][2] * z1)
        W = self.median_width_km(mw) * 10.0 ** (rs["width"]["sigma"] * z2)
        if self.zone_mode:
            return self._sample_zone(rng, seed, index, mw, L, W, cover_col)
        n_col = int(min(b.n_cols, max(1, round(L / self.unit_length_km))))
        n_row = int(min(b.n_rows, max(1, round(W / self.unit_width_km))))
        if cover_col is None:
            col0 = int(rng.integers(0, b.n_cols - n_col + 1))
        else:
            lo = max(0, cover_col - n_col + 1)
            hi = min(cover_col, b.n_cols - n_col)
            col0 = int(rng.integers(lo, hi + 1))
        row0 = int(rng.integers(0, b.n_rows - n_row + 1))
        units = [b.index(r, c) for c in range(col0, col0 + n_col) for r in range(row0, row0 + n_row)]
        slip = self._slip(rng, units, mw)
        k = self._hypocentre_unit(rng, units, slip)
        uu, vv = (float(v) for v in rng.random(2))
        hl, hn, hz = self._point_in_unit(units[k], uu, vv)
        return Scenario(seed=int(seed), index=int(index), mw=round(float(mw), 6), m0_nm=mw_to_m0(mw),
                        length_km=round(L, 4), width_km=round(W, 4), n_col=n_col, n_row=n_row, col0=col0, row0=row0,
                        hypo_lat=round(hl, 6), hypo_lon=round(hn, 6), hypo_depth_km=round(hz, 4),
                        hypo_unit=int(units[k]), units=[int(u) for u in units], slip_m=[float(s) for s in slip])

    def _slip(self, rng: np.random.Generator, units: list[int], mw: float,
              extent: tuple[float, float] | None = None) -> np.ndarray:
        sp = self.p["slip"]
        idx = np.asarray(units)
        x = self.along[idx]
        z = self.downdip[idx]
        if extent is None:
            n_col = len(set(np.round(x, 3)))
            n_row = len(units) // n_col
            Lr = n_col * self.unit_length_km
            Wr = n_row * self.unit_width_km
        else:                     # a zone of several bases: the rupture's own column lengths and nominal width
            Lr, Wr = extent
        a_s = sp["corr_frac_strike"] * Lr
        a_d = sp["corr_frac_dip"] * Wr
        r = np.sqrt(((x[:, None] - x[None, :]) / a_s) ** 2 + ((z[:, None] - z[None, :]) / a_d) ** 2)
        if sp["hurst"] != 1.0:
            raise ValueError("only the H = 1 (k^-2) von Karman correlation is implemented")
        C = von_karman_h1(r)
        alpha = float(sp["alpha"])
        Cg = np.log(alpha * alpha * C + 1.0)
        mu_g = -0.5 * math.log(alpha * alpha + 1.0)          # log of a unit mean
        g = mu_g + _cholesky(Cg) @ rng.standard_normal(len(units))
        s = np.exp(g)
        d = self.depth[idx]
        dmax = float(self.bottom[idx].max())
        s = s * (1.0 - np.exp(-float(sp["taper_k"]) * (dmax - d) / dmax))
        dw = sp.get("depth_weight")
        if dw:   # sensitivity variants only (none in a zone's params): slip weighted towards the basis's top
            s = s * (1.0 + float(dw["boost"]) * np.exp(-(d - float(self.depth.min())) / float(dw["scale_km"])))
        m0 = mw_to_m0(mw)
        s *= m0 / (float(sp["rigidity_pa"]) * float(np.sum(self.area_m2[idx] * s)))
        return np.round(s, 6)

    # -- zones of several bases (faults.ZoneBasis): the M3 Aleutians and Cascadia
    def zone_starts(self, L: float) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        """(valid, all) rupture placements (first column, column count) for an along-strike length L on a zone of
        several bases. From each first column, the column count is the one whose summed column lengths (the units' own
        lengths) come closest to L (ties: the fewer columns). A placement is valid if the zone does not cut it short:
        the length from its first column to the zone's end is at least L less half the last column's length. On a
        basis of equal columns this is round(L / length) columns at any of the n_cols - n_col + 1 positions, the rule
        of a single basis."""
        key = round(float(L), 9)
        hit = self._starts_cache.get(key)
        if hit is not None:
            return hit
        K = len(self.col_length)
        cum = self.col_cum
        valid, every = [], []
        for c0 in range(K):
            span = cum[c0 + 1:] - cum[c0]
            n = int(np.argmin(np.abs(span - L))) + 1
            every.append((c0, n))
            if cum[K] - cum[c0] >= L - 0.5 * self.col_length[-1]:
                valid.append((c0, n))
        if not valid:                                   # longer than the zone: the whole zone
            valid = [(0, K)]
        if len(self._starts_cache) < 4096:
            self._starts_cache[key] = (valid, every)
        return valid, every

    def _sample_zone(self, rng: np.random.Generator, seed: int, index: int, mw: float, L: float, W: float,
                     cover_col: int | None) -> Scenario:
        """The draw on a zone of several bases (docs/v2/prior.md, "M3: zones of two bases"). Magnitude, L and W, slip,
        taper, moment and hypocentre as on one basis; the RNG draws come in the same order. Along strike: a placement
        from :meth:`zone_starts`, uniform over the valid ones (with ``cover_col``, over the valid ones that contain it,
        else over every one that does). Down dip: n_row = round(W / median unit width of the zone), clipped to 1 and to
        R, the most rows of any of the rupture's columns; the first row uniform over 0..R - n_row; in a column of R_c
        rows the rupture takes min(n_row, R_c) rows from min(row0, R_c - that), so it stays inside the column. Inside
        one part this is the rule of a single basis. The slip's correlation lengths use the rupture's summed column
        lengths and n_row x the median unit width."""
        valid, every = self.zone_starts(L)
        opts = valid
        if cover_col is not None:
            opts = [s for s in valid if s[0] <= cover_col < s[0] + s[1]] or \
                [s for s in every if s[0] <= cover_col < s[0] + s[1]]
        col0, n_col = opts[int(rng.integers(0, len(opts)))]
        R = int(self.col_rows[col0:col0 + n_col].max())
        n_row = int(min(R, max(1, round(W / self.unit_width_km))))
        row0 = int(rng.integers(0, R - n_row + 1))
        units = []
        for c in range(col0, col0 + n_col):
            rc = int(self.col_rows[c])
            nc = min(n_row, rc)
            r0 = min(row0, rc - nc)
            units += self.basis.columns[c][r0:r0 + nc]
        Lr = float(self.col_cum[col0 + n_col] - self.col_cum[col0])
        slip = self._slip(rng, units, mw, extent=(Lr, n_row * self.unit_width_km))
        k = self._hypocentre_unit(rng, units, slip)
        uu, vv = (float(v) for v in rng.random(2))
        hl, hn, hz = self._point_in_unit(units[k], uu, vv)
        return Scenario(seed=int(seed), index=int(index), mw=round(float(mw), 6), m0_nm=mw_to_m0(mw),
                        length_km=round(L, 4), width_km=round(W, 4), n_col=n_col, n_row=n_row, col0=col0, row0=row0,
                        hypo_lat=round(hl, 6), hypo_lon=round(hn, 6), hypo_depth_km=round(hz, 4),
                        hypo_unit=int(units[k]), units=[int(u) for u in units], slip_m=[float(s) for s in slip])

    def _hypocentre_unit(self, rng: np.random.Generator, units: list[int], slip: np.ndarray) -> int:
        w = slip * self.area_m2[np.asarray(units)]
        c = np.cumsum(w)
        u = float(rng.random()) * float(c[-1])
        return int(min(len(units) - 1, np.searchsorted(c, u, side="right")))

    def _point_in_unit(self, k: int, u: float, v: float) -> tuple[float, float, float]:
        tl, tr, br, bl = (np.array(c) for c in self.basis.sources[k].corners)
        top = tl + u * (tr - tl)
        bot = bl + u * (br - bl)
        p = top + v * (bot - top)
        return float(p[0]), float(p[1]), float(p[2])

    def column_of(self, lat: float, lon: float) -> int:
        """The basis column whose unit sources lie nearest (great circle) to (lat, lon)."""
        lats = np.array([u.lat for u in self.basis.sources])
        lons = np.array([u.lon for u in self.basis.sources])
        d = faults.gc_km(lat, lon, lats, lons)
        return int(self.basis.sources[int(np.argmin(d))].col)


# ------------------------------------------------------------------ Tier-1 site term (decision 11)

DEFAULT_SITE_GRID = "pacific_4m"


def site_table_path(params: dict, grid: str = DEFAULT_SITE_GRID) -> Path:
    """The site-factor table of a grid (``site_term.factors`` with {grid} filled in): f_g corrects the model reading
    at the gauge's wet cell of that grid, so every grid has its own table."""
    return REPO_ROOT / params["site_term"]["factors"].format(grid=grid)


def load_site_table(params: dict, grid: str = DEFAULT_SITE_GRID) -> dict | None:
    p = site_table_path(params, grid)
    return json.loads(p.read_text()) if p.exists() else None


def site_factor(table: dict | None, gauge_id: str) -> float:
    """f_g of a gauge: its own factor, else its region's, else the global one, else 1 (no table)."""
    if not table:
        return 1.0
    f = table["factors"].get(gauge_id)
    if f is not None:
        return float(f["f_g"])
    fb = table.get("fallback", {})
    reg = (fb.get("region_of") or {}).get(gauge_id)
    if reg is not None and reg in (fb.get("region") or {}):
        return float(fb["region"][reg])
    return float(fb.get("global", 1.0))


def site_sigma(params: dict) -> float:
    return float(params["site_term"]["sigma_ln"])


SITE_TRUNC_SD = 8.0          # the site term's support: +-8 sigma_site (module docstring)
# log of the truncated normal's mass, log(1 - 2 Phi(-8)) = -1.2e-15: the oracle's prior density is the normal's
# density minus this (it rounds to the normal's in float64, and is carried for the record)
SITE_LOG_MASS = math.log1p(-math.erfc(SITE_TRUNC_SD / math.sqrt(2.0)))


def truncated_standard_normal(rng: np.random.Generator, n, redraw: np.random.Generator | None = None) -> np.ndarray:
    """n standard normals truncated to +-SITE_TRUNC_SD: drawn from ``rng`` as ``rng.standard_normal(n)``; any value
    beyond is redrawn, from ``redraw`` if given (so that ``rng``'s later draws do not move), else from ``rng`` after
    the n. With no value beyond (all draws so far), the result and the stream are those of the plain draw."""
    z = rng.standard_normal(n)
    g = rng if redraw is None else redraw
    bad = np.abs(z) > SITE_TRUNC_SD
    while np.any(bad):
        z[bad] = g.standard_normal(int(np.count_nonzero(bad)))
        bad = np.abs(z) > SITE_TRUNC_SD
    return z


def draw_site_eps(rng: np.random.Generator, n: int, params: dict) -> np.ndarray:
    """Per-gauge, per-episode site terms eps ~ N(0, sigma_site^2) truncated to +-SITE_TRUNC_SD sigma_site (natural
    log), independent (``truncated_standard_normal``)."""
    return site_sigma(params) * truncated_standard_normal(rng, n)


def site_logpdf(eps, sigma: float) -> np.ndarray:
    """log density of the site term's truncated prior at eps (-inf beyond +-SITE_TRUNC_SD sigma)."""
    e = np.asarray(eps, np.float64)
    lp = -0.5 * (e / sigma) ** 2 - math.log(sigma * math.sqrt(2.0 * math.pi)) - SITE_LOG_MASS
    return np.where(np.abs(e) <= SITE_TRUNC_SD * sigma, lp, -np.inf)


def site_scale(table: dict | None, gauge_id: str, eps: float) -> float:
    """The Tier-1 truth multiplier f_g exp(eps) of a gauge (decision 11): truth = noise-free signal x this."""
    return site_factor(table, gauge_id) * math.exp(float(eps))


def fit_site_factors(pairs: list[dict], region_of: dict[str, str], min_h2: float = 0.3,
                     min_region_pairs: int = 3) -> dict:
    """All-event site factors (the Tier-1 f_g): log f_g = mean over a gauge's pairs (observed H2 >= min_h2, positive
    model) of log(O/M); region and global factors (same pairs pooled) for gauges without pairs, the region only with
    at least ``min_region_pairs`` pairs. The same rule as ``sitefactor.loeo_factors`` without leaving an event out."""
    by_g: dict[str, list[float]] = {}
    by_r: dict[str, list[float]] = {}
    allv: list[float] = []
    for p in pairs:
        if (p.get("obs") or 0.0) >= min_h2 and (p.get("mod") or 0.0) > 0.0:
            x = math.log(p["obs"] / p["mod"])
            by_g.setdefault(p["gauge"], []).append(x)
            by_r.setdefault(region_of.get(p["gauge"], "?"), []).append(x)
            allv.append(x)
    return {"factors": {g: {"f_g": math.exp(float(np.mean(v))), "n": len(v)} for g, v in sorted(by_g.items())},
            "fallback": {"region": {r: math.exp(float(np.mean(v))) for r, v in sorted(by_r.items())
                                    if len(v) >= min_region_pairs},
                         "global": math.exp(float(np.mean(allv))) if allv else 1.0,
                         "region_of": dict(sorted(region_of.items()))},
            "min_h2": min_h2, "n_pairs": len(allv)}
