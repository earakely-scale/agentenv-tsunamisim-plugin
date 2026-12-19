"""Linear long-wave (shallow-water) tsunami propagation on a sphere. Pure numpy, float64, deterministic.

Equations (no dispersion, no advection, no bottom friction, no inundation), with volume fluxes P (east) and Q (north)
in m^2/s, surface elevation eta, still-water depth h, Earth radius R, latitude phi, longitude lambda:

    d eta/dt + 1/(R cos phi) [ dP/dlambda + d(Q cos phi)/dphi ] = 0
    dP/dt + g h/(R cos phi) d eta/dlambda - f Q = 0
    dQ/dt + g h/R d eta/dphi + f P = 0,           f = 2 Omega sin phi

Discretisation (the scheme of the linear spherical COMCOT/TUNAMI-N1 codes): Arakawa C grid (eta at cell centres, P on
east/west faces, Q on north/south faces), explicit leapfrog in time (eta at whole steps, fluxes at half steps). The
prognostic north flux is stored as Q~ = Q cos(phi_face), so continuity is in exact flux form and the volume
sum(eta * cell area) changes only through open boundaries (round-off otherwise). Coriolis uses the 4-point average of
the other flux, P first with the old Q, then Q with the new P (stable for f dt << 1).

Cells whose still-water depth is below ``h_wall`` are land: their faces carry no flux (a vertical reflecting wall
at the coast). Domain edges are open: the outgoing characteristic of the linear equations, P = +/- sqrt(g h) eta (the
radiation condition of COMCOT), absorbs normal incidence exactly and reflects (1 - cos a)/(1 + cos a) of a wave at
angle a from the normal. A face depth is the mean of its two cell depths.

``speed_factor`` scales every wave speed by replacing g with g * speed_factor^2. The default, 0.985 (V2 solver
default since 2026-12-18, docs/v2/PLAN.md decision 2-3), reproduces V1's travel-time correction for elastic loading,
compressibility and self-gravitation (Watada, Kusumoto & Satake 2014), which long-wave theory on a rigid Earth misses
(far-field arrivals 1-2 % early); 1.0 is pure long-wave theory.

The time step is the largest step that divides 60 s and satisfies the 2-D CFL condition
dt <= courant / (c sqrt(1/dx^2 + 1/dy^2)) over every wet cell (c = sqrt(g h)).

Threads: with ``threads > 1`` each phase of a step (P, Q, eta) runs in row strips on a thread pool. numpy releases the
GIL in its element-wise loops; every element is computed by the same operations in the same order whatever the
strip split, so the result is bit-identical to ``threads=1``. ``block_rows`` > 0 walks each strip in blocks of that
many rows, phase by phase, so a block's arrays stay in the core's cache between the element-wise passes (the solver is
memory-bandwidth bound); the arithmetic per element is unchanged, so the result is bit-identical too.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

G = 9.81
EARTH_RADIUS_M = 6371000.0
OMEGA = 7.2921159e-5
DEFAULT_SPEED_FACTOR = 0.985


@dataclass
class Grid:
    """Elevation on a regular lon/lat grid: z[j, i] at (lat0 + j d, lon0 + i d), row 0 southernmost; z > 0 land."""
    z: np.ndarray
    lon0: float
    lat0: float
    d: float

    @property
    def ny(self) -> int:
        return self.z.shape[0]

    @property
    def nx(self) -> int:
        return self.z.shape[1]

    def lons(self) -> np.ndarray:
        return self.lon0 + self.d * np.arange(self.nx)

    def lats(self) -> np.ndarray:
        return self.lat0 + self.d * np.arange(self.ny)

    def coarsen(self, k: int) -> Grid:
        """Block mean over k x k cells (trailing rows/columns that do not fill a block are dropped)."""
        if k == 1:
            return self
        ny, nx = self.ny // k, self.nx // k
        z = self.z[: ny * k, : nx * k].reshape(ny, k, nx, k).mean(axis=(1, 3))
        off = 0.5 * (k - 1) * self.d
        return Grid(z=z, lon0=self.lon0 + off, lat0=self.lat0 + off, d=self.d * k)

    def index_of(self, lat: float, lon: float) -> tuple[int, int]:
        lonw = self.lon0 + ((lon - self.lon0) % 360.0)
        return round((lat - self.lat0) / self.d), round((lonw - self.lon0) / self.d)


def load_grid(path, coarsen: int = 1) -> Grid:
    import zipfile

    with zipfile.ZipFile(path) as zf:
        arr = {n[:-4]: np.lib.format.read_array(zf.open(n), allow_pickle=False) for n in zf.namelist()}
    g = Grid(z=np.asarray(arr["z"], dtype=np.float64), lon0=float(arr["lon0"]), lat0=float(arr["lat0"]),
             d=float(arr["d"]))
    return g.coarsen(coarsen)


@dataclass
class Station:
    id: str
    lat: float
    lon: float
    j: int
    i: int
    depth_m: float
    offset_km: float


class LinearSWE:
    def __init__(self, grid: Grid, *, h_wall: float = 10.0, coriolis: bool = True, courant: float = 0.8,
                 dt: float | None = None, open_boundary: bool = True, threads: int = 1,
                 speed_factor: float = DEFAULT_SPEED_FACTOR, block_rows: int = 0):
        self.grid = grid
        self.h_wall = float(h_wall)
        self.coriolis = bool(coriolis)
        self.open_boundary = bool(open_boundary)
        self.speed_factor = float(speed_factor)
        g_eff = G * self.speed_factor ** 2      # c = speed_factor * sqrt(g h)
        ny, nx = grid.ny, grid.nx
        h = -np.asarray(grid.z, dtype=np.float64)
        wet = h >= self.h_wall
        h = np.where(wet, h, 0.0)
        self.h, self.wet = h, wet
        dlam = math.radians(grid.d)
        dphi = math.radians(grid.d)
        lat_c = np.radians(grid.lats())                                   # cell centres (ny,)
        lat_f = np.radians(grid.lat0 + grid.d * (np.arange(ny + 1) - 0.5))  # south faces of rows 0..ny (ny+1,)
        cos_c, cos_f = np.cos(lat_c), np.cos(lat_f)
        if np.any(cos_f <= 0):
            raise ValueError("grid reaches a pole")
        R = EARTH_RADIUS_M
        dx = R * cos_c * dlam                                              # (ny,)
        dy = R * dphi
        c = np.sqrt(g_eff * h)
        with np.errstate(divide="ignore"):
            inv = c * np.sqrt(1.0 / dx[:, None] ** 2 + 1.0 / dy ** 2)
        inv_max = float(np.max(np.where(wet, inv, 0.0)))
        if inv_max <= 0:
            raise ValueError("no wet cell")
        dt_max = courant / inv_max
        if dt is None:
            dt = 60.0 / math.ceil(60.0 / dt_max)
        elif dt > dt_max * (1.0 / courant):
            raise ValueError(f"dt {dt} s violates CFL (limit {dt_max / courant:.2f} s)")
        self.dt = float(dt)
        self.dt_cfl = dt_max / courant
        # face depths (mean of the two cells, zero if either is land)
        wP = wet[:, 1:] & wet[:, :-1]
        hP = np.where(wP, 0.5 * (h[:, 1:] + h[:, :-1]), 0.0)              # interior east-west faces (ny, nx-1)
        wQ = wet[1:, :] & wet[:-1, :]
        hQ = np.where(wQ, 0.5 * (h[1:, :] + h[:-1, :]), 0.0)              # interior north-south faces (ny-1, nx)
        dtv = self.dt
        self.gP = dtv * g_eff * hP / (R * cos_c[:, None] * dlam)
        # Q~ = Q cos(phi_f): dQ~/dt = -g h cos(phi_f)/(R dphi) d eta - f cos(phi_f) P
        self.gQ = dtv * g_eff * hQ * cos_f[1:-1, None] / (R * dphi)
        f_c = 2.0 * OMEGA * np.sin(lat_c)
        f_f = 2.0 * OMEGA * np.sin(lat_f)
        # P Coriolis: + f Q, with Q ~= mean(Q~)/cos(phi_c)
        self.fP = (0.25 * dtv * f_c / cos_c)[:, None] * wP
        # Q~ Coriolis: - f cos(phi_f) mean(P)
        self.fQ = (0.25 * dtv * f_f[1:-1] * cos_f[1:-1])[:, None] * wQ
        self.cx = (dtv / (R * cos_c * dlam))[:, None]
        self.cy = (dtv / (R * cos_c * dphi))[:, None]
        # radiation coefficients on the four edges (zero for land cells)
        self.cW = np.sqrt(g_eff * h[:, 0])
        self.cE = np.sqrt(g_eff * h[:, -1])
        self.cS = np.sqrt(g_eff * h[0, :]) * cos_f[0]
        self.cN = np.sqrt(g_eff * h[-1, :]) * cos_f[-1]
        # the cell area the discrete continuity equation conserves: R^2 cos(phi_c) dlambda dphi
        self.area = (R * R * cos_c * dlam * dphi)[:, None] * np.ones((1, nx))
        self.eta = np.zeros((ny, nx))
        self.P = np.zeros((ny, nx + 1))
        self.Q = np.zeros((ny + 1, nx))
        self.t = 0.0
        self.nstep = 0
        self.threads = max(1, int(threads))
        self.block_rows = max(0, int(block_rows))
        self._pool = ThreadPoolExecutor(self.threads) if self.threads > 1 else None
        self._strips = self._make_strips(ny, self.threads)
        self._bufP = np.empty((ny, nx - 1))
        self._bufQ = np.empty((ny - 1, nx))
        self._bufE = np.empty((ny, nx))

    # ------------------------------------------------------------------ setup

    @staticmethod
    def _make_strips(n: int, k: int) -> list[tuple[int, int]]:
        k = max(1, min(k * 2, n))
        edges = [round(n * s / k) for s in range(k + 1)]
        return [(edges[s], edges[s + 1]) for s in range(k) if edges[s + 1] > edges[s]]

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None

    def set_initial(self, eta0: np.ndarray) -> None:
        eta0 = np.asarray(eta0, dtype=np.float64)
        if eta0.shape != self.eta.shape:
            raise ValueError("eta0 shape mismatch")
        self.eta[...] = np.where(self.wet, eta0, 0.0)
        self.P[...] = 0.0
        self.Q[...] = 0.0
        self.t = 0.0
        self.nstep = 0

    def volume(self) -> float:
        return float(np.sum(self.eta * self.area))

    def locate(self, sid: str, lat: float, lon: float, search_cells: int = 12) -> Station | None:
        """The nearest wet cell to (lat, lon) within ``search_cells`` cells, or None (outside the grid or no water)."""
        g = self.grid
        j0, i0 = g.index_of(lat, lon)
        if not (-search_cells <= j0 < g.ny + search_cells and -search_cells <= i0 < g.nx + search_cells):
            return None
        best = None
        for j in range(max(0, j0 - search_cells), min(g.ny, j0 + search_cells + 1)):
            for i in range(max(0, i0 - search_cells), min(g.nx, i0 + search_cells + 1)):
                if not self.wet[j, i]:
                    continue
                dkm = _gc_km(lat, lon, g.lat0 + j * g.d, g.lon0 + i * g.d)
                if best is None or dkm < best[0] - 1e-12 or (abs(dkm - best[0]) <= 1e-12 and (j, i) < best[1:]):
                    best = (dkm, j, i)
        if best is None:
            return None
        dkm, j, i = best
        return Station(id=sid, lat=lat, lon=lon, j=j, i=i, depth_m=float(self.h[j, i]), offset_km=float(dkm))

    # ------------------------------------------------------------------ time stepping

    def _p_phase(self, r0: int, r1: int) -> None:
        e, P, Q, t = self.eta, self.P, self.Q, self._bufP
        tt = t[r0:r1]
        np.subtract(e[r0:r1, 1:], e[r0:r1, :-1], out=tt)
        tt *= self.gP[r0:r1]
        P[r0:r1, 1:-1] -= tt
        if self.coriolis:
            np.add(Q[r0:r1, :-1], Q[r0:r1, 1:], out=tt)
            tt += Q[r0 + 1:r1 + 1, :-1]
            tt += Q[r0 + 1:r1 + 1, 1:]
            tt *= self.fP[r0:r1]
            P[r0:r1, 1:-1] += tt
        if self.open_boundary:
            np.multiply(e[r0:r1, 0], self.cW[r0:r1], out=P[r0:r1, 0])
            np.negative(P[r0:r1, 0], out=P[r0:r1, 0])
            np.multiply(e[r0:r1, -1], self.cE[r0:r1], out=P[r0:r1, -1])

    def _q_phase(self, r0: int, r1: int) -> None:
        # interior Q~ faces 1..ny-1 -> buffer rows 0..ny-2; this strip owns faces r0+1..r1 (clipped to ny-1)
        e, P, Q, u = self.eta, self.P, self.Q, self._bufQ
        a, b = r0, min(r1, self.grid.ny - 1)
        if b > a:
            uu = u[a:b]
            np.subtract(e[a + 1:b + 1, :], e[a:b, :], out=uu)
            uu *= self.gQ[a:b]
            Q[a + 1:b + 1, :] -= uu
            if self.coriolis:
                np.add(P[a:b, :-1], P[a:b, 1:], out=uu)
                uu += P[a + 1:b + 1, :-1]
                uu += P[a + 1:b + 1, 1:]
                uu *= self.fQ[a:b]
                Q[a + 1:b + 1, :] -= uu

    def _e_phase(self, r0: int, r1: int) -> None:
        e, P, Q, v = self.eta, self.P, self.Q, self._bufE
        vv = v[r0:r1]
        np.subtract(P[r0:r1, 1:], P[r0:r1, :-1], out=vv)
        vv *= self.cx[r0:r1]
        e[r0:r1] -= vv
        np.subtract(Q[r0 + 1:r1 + 1, :], Q[r0:r1, :], out=vv)
        vv *= self.cy[r0:r1]
        e[r0:r1] -= vv

    def _edges_q(self) -> None:
        if self.open_boundary:
            np.multiply(self.eta[0, :], self.cS, out=self.Q[0, :])
            np.negative(self.Q[0, :], out=self.Q[0, :])
            np.multiply(self.eta[-1, :], self.cN, out=self.Q[-1, :])

    def _strip(self, fn, r0: int, r1: int) -> None:
        b = self.block_rows
        if b <= 0:
            fn(r0, r1)
            return
        for a in range(r0, r1, b):
            fn(a, min(a + b, r1))

    def _run_phase(self, fn) -> None:
        if self._pool is None:
            self._strip(fn, 0, self.grid.ny)
        else:
            list(self._pool.map(lambda s: self._strip(fn, *s), self._strips))

    def step(self) -> None:
        self._run_phase(self._p_phase)
        self._run_phase(self._q_phase)
        self._edges_q()
        self._run_phase(self._e_phase)
        self.nstep += 1
        self.t = self.nstep * self.dt

    def run(self, t_end_s: float, stations: list[Station], out_dt_s: float = 60.0, track_max: bool = True,
            progress=None, forcing=None):
        """Advance from the current state to ``t_end_s`` and sample eta at the stations every ``out_dt_s``.

        Returns (times (n_out,), series (n_sta, n_out), max_abs_eta (ny, nx) or None); the first sample is the
        current state. ``out_dt_s`` must be a multiple of dt. ``forcing`` (optional) moves the sea surface during the
        run, e.g. a kinematic rupture: after each step from t0 to t1 while t0 < ``forcing.t_end_s``,
        ``forcing.increment(t0, t1)`` returns (row slice, column slice, delta eta) added on the wet cells."""
        k_out = round(out_dt_s / self.dt)
        if abs(k_out * self.dt - out_dt_s) > 1e-9:
            raise ValueError("out_dt_s must be a multiple of dt")
        n_out = round((t_end_s - self.t) / out_dt_s) + 1
        jj = np.array([s.j for s in stations], dtype=np.intp)
        ii = np.array([s.i for s in stations], dtype=np.intp)
        series = np.empty((len(stations), n_out))
        times = self.t + out_dt_s * np.arange(n_out)
        emax = np.abs(self.eta) if track_max else None
        series[:, 0] = self.eta[jj, ii]
        for k in range(1, n_out):
            for _ in range(k_out):
                t0 = self.t
                self.step()
                if forcing is not None and t0 < forcing.t_end_s:
                    js, is_, d = forcing.increment(t0, self.t)
                    self.eta[js, is_] += np.where(self.wet[js, is_], d, 0.0)
            series[:, k] = self.eta[jj, ii]
            if track_max:
                np.maximum(emax, np.abs(self.eta), out=emax)
            if progress is not None:
                progress(k, n_out)
        return times, series, emax


def _gc_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M / 1000.0 * math.asin(min(1.0, math.sqrt(a)))
