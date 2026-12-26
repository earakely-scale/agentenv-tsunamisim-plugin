"""The seismic Green's-function stores: node lookup, the elastic10 weights and the rotation to Z, N, E
(docs/v3/seismic.md, "The W-phase store, v1"; docs/v3/seismic_likelihood.md, "The synthesis").

A store is a depth x distance table of Pyrocko ``elastic10`` traces for a step moment at t = 0, in metres per N*m.
The W-phase store v1 (``index.json`` of ``wstore_v1``) keeps one float32 file per source depth,
``gf_dDDDkm.npy`` of shape [n_dist, 10, n_t]: distances ``dist0 + i * ddist`` degrees (5-90 every 0.1), n_t samples
every ``dt`` seconds from the origin (7,200 at 1 s), depths 4-80 km every 1 km. A store whose traces start at a
node-dependent sample (the vertical P-window store at 5 samples/s, P - 60 s to P + 600 s) gives ``i0`` per node:
node (iz, ix)'s trace holds samples ``i0[iz, ix] ...`` of the store's lattice ``t0 + k * dt``.

Synthesis for a moment tensor m6 = (mnn, mee, mdd, mne, mnd, med) [N*m] (NED, Pyrocko's order) at a receiver at
azimuth a (source to receiver, degrees clockwise from north at the source) and back azimuth b (receiver to source)
is index.json's formula (Pyrocko ``DiscretizedMTSource.make_weights``, elastic10):

    f0 = mnn cos^2 a + mee sin^2 a + mne sin 2a      f3 = (mee - mnn) sin 2a / 2 + mne cos 2a
    f1 = mnd cos a + med sin a                       f4 = med cos a - mnd sin a
    f2 = mdd                                         f5 = mnn sin^2 a + mee cos^2 a - mne sin 2a
    u_r = f0 G0 + f1 G1 + f2 G2 + f5 G8;  u_t = f3 G3 + f4 G4;  u_down = f0 G5 + f1 G6 + f2 G7 + f5 G9
    g = b + 180:  u_n = cos g u_r - sin g u_t;  u_e = sin g u_r + cos g u_t;  u_z (up) = -u_down

``tests/test_v3_seismic.py`` checks the weights against this formula; ``scripts/v3_seis_engine_check.py`` checks
the synthesis against Pyrocko's LocalEngine on a box that has the fomosto store.

**Node lookup** (``nodes``): "nearest" takes the nearest depth node and the nearest distance node (a tie goes to the
larger index); "bilinear" weights the two bracketing nodes on each axis linearly. The generator and the oracle use
the same lookup, so the choice does not touch the oracle's exactness; "nearest" is the default (at the W store's
0.1 degree and 1 km spacing it moves a patch by at most 5.6 km and 0.5 km, small against a 25 km patch, and it does
not smear phases the way a linear blend of two traces 0.6-3 s apart does at 1 s periods).

**The P window** (``PWindow``): QSSP's traces carry numerical noise before the P wave (docs/v3/seismic.md, the
shallow-store defect; wfix notes: offsets and a near-Nyquist oscillation from t = 0). Before use, every node trace
has its mean over [tP - pre - base, tP - pre) removed and is multiplied by a window that is 0 before tP - pre and
rises as a raised cosine to 1 at tP - pre + taper; tP is the node's first P arrival in the store's own model. Nothing
physical arrives before P at 5-90 degrees, so this removes only the numerical part; it also makes every trace exactly
0 before its window, which the synthesis and the likelihood use to skip work. The generator and the oracle apply the
same window (``WINDOW_VERSION``). The lead is 2 s with a 2 s taper (decision C9 B, both bands; C2 C's 10 s and 5 s
before it): store v1.1 carries a ramp before its model's first P (0.56-0.74 of the P minute's rms over
[tP - 10, tP - 2) at 5-10 degrees) that real records lack, and a shorter lead keeps less of it; the window still
starts more than 60 s after the origin at the nearest distance, room for the timing errors (``lik.W_BAND_ERROR``,
``lik.EVENT_ERROR_C5``).

**The W band's low-pass** (decision C6 C, ``GFStore.lowpass_hz``): every node trace is low-passed with zero phase (a
4-pole Butterworth run forward and back, ``ZERO_PHASE_PAD`` zeros before the trace's first sample, nothing after it)
before the P window, so the window also cuts the filter's precursor: the synthetic stays exactly 0 before
tP - pre. No delay (the causal form of phase 3 delayed the W band by about 42 s). The generator and the oracle read
the same filtered traces, so the oracle stays exact; ``LOWPASS_VERSION`` names the filter.

**The vertical P-window store v1** (``GFStore.from_pstore``, docs/v3/pstore.md): ``pz_d{depth_m:05d}m.npy`` per
depth, float32 [551, 4, 3300]: distances 5-30 degrees every 0.1 and 30.2-90 every 0.2 (an explicit, irregular
axis), the four vertical elastic10 traces (G5, G6, G7, G9, positive down), 3,300 samples at 0.2 s from each node's
own start ``t0_s`` (its first P in the store's model minus 60 s, on the 0.2 s lattice); 79 depths, 4-80 km every
1 km plus 9.99 and 17.99 km (an irregular axis, read within a layer only: 4-9.99, 10-17.99, 18-80 km). The reader
puts the four traces in their elastic10 slots (the other six are zero), so the synthesis is the W store's and only
Z is non-zero.

numpy only (scipy for the low-pass)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

N_G = 10                                  # elastic10 components
# The layer interfaces (km below the sea surface) of the W store's Earth model, ak135-f-average with its 3 km ocean
# (the stores' config earthmodel_1d): QSSP puts a source at an interface depth in the layer below it, so a point just
# above an interface must not take that node (``GFStore.nodes``; docs/v3/seismic_likelihood.md, "Store v1.1").
AK135F_AVERAGE_INTERFACES_KM = (3.0, 3.3, 10.0, 18.0, 80.0)
# The P store's Earth model, ak135-f-average without its ocean (pstore.md): layers 0-10, 10-18, 18-80 km and below.
AK135F_NO_OCEAN_INTERFACES_KM = (10.0, 18.0, 80.0)
PSTORE_SLOTS = (5, 6, 7, 9)               # the P store's four vertical traces in the elastic10 scheme
WINDOW_VERSION = "seis-pwindow-4"          # 4: an optional end taper (the P store's, 2b A); 3: lead 2 s, taper 2 s
                                           # (C9 B; 2: 10 s, 5 s, C2 C; 1: 60 s, 20 s)
LOWPASS_VERSION = "seis-lp-zp-1"           # zero-phase 4-pole Butterworth of the node traces before the window (C6 C)
ZERO_PHASE_PAD = 600                       # zeros before a node trace when it is low-passed
EARTH_RADIUS_KM = 6371.0
KM_PER_DEG = math.pi * EARTH_RADIUS_KM / 180.0


# ============================================================================ elastic10


def mt_weights(m6: np.ndarray, az_deg) -> np.ndarray:
    """f0..f5 [6, ...] of index.json's synthesis for moment tensors m6 [..., 6] (NED: mnn, mee, mdd, mne, mnd,
    med) at azimuths az_deg (broadcast)."""
    m6 = np.asarray(m6, np.float64)
    a = np.radians(np.asarray(az_deg, np.float64))
    mnn, mee, mdd, mne, mnd, med = (m6[..., i] for i in range(6))
    ca, sa, c2, s2 = np.cos(a), np.sin(a), np.cos(2 * a), np.sin(2 * a)
    return np.stack([mnn * ca * ca + mee * sa * sa + mne * s2,
                     mnd * ca + med * sa,
                     mdd * np.ones_like(ca),
                     0.5 * (mee - mnn) * s2 + mne * c2,
                     med * ca - mnd * sa,
                     mnn * sa * sa + mee * ca * ca - mne * s2])


def g10_to_rtd(f: np.ndarray) -> np.ndarray:
    """The [3, 10] matrix taking G0..G9 to (radial, transverse, down) for weights f = f0..f5 [6]."""
    W = np.zeros((3, N_G))
    W[0, [0, 1, 2, 8]] = f[0], f[1], f[2], f[5]
    W[1, [3, 4]] = f[3], f[4]
    W[2, [5, 6, 7, 9]] = f[0], f[1], f[2], f[5]
    return W


def rtd_to_zne(baz_deg: float) -> np.ndarray:
    """The [3, 3] matrix taking (radial, transverse, down) to (up, north, east) at back azimuth baz_deg."""
    g = math.radians(float(baz_deg) + 180.0)
    return np.array([[0.0, 0.0, -1.0],
                     [math.cos(g), -math.sin(g), 0.0],
                     [math.sin(g), math.cos(g), 0.0]])


def g10_to_zne(m6: np.ndarray, az_deg: float, baz_deg: float) -> np.ndarray:
    """The [3, 10] matrix taking a node's G0..G9 to (Z up, N, E) displacement for moment tensor m6 [6]."""
    return rtd_to_zne(baz_deg) @ g10_to_rtd(mt_weights(np.asarray(m6, np.float64), float(az_deg)))


def fault_m6(strike: float, dip: float, rake: float, m0: float = 1.0) -> np.ndarray:
    """Moment tensor (mnn, mee, mdd, mne, mnd, med) of a double couple (Aki & Richards 1980, box 4.4; x north,
    y east, z down), scalar moment m0 [N*m]."""
    f, d, r = (math.radians(x) for x in (strike, dip, rake))
    sd, cd, s2d, c2d = math.sin(d), math.cos(d), math.sin(2 * d), math.cos(2 * d)
    sr, cr = math.sin(r), math.cos(r)
    sf, cf, s2f, c2f = math.sin(f), math.cos(f), math.sin(2 * f), math.cos(2 * f)
    mnn = -(sd * cr * s2f + s2d * sr * sf * sf)
    mee = sd * cr * s2f - s2d * sr * cf * cf
    mdd = s2d * sr
    mne = sd * cr * c2f + 0.5 * s2d * sr * s2f
    mnd = -(cd * cr * cf + c2d * sr * sf)
    med = -(cd * cr * sf - c2d * sr * cf)
    return float(m0) * np.array([mnn, mee, mdd, mne, mnd, med])


# ============================================================================ geometry


WGS84_F = 1.0 / 298.257223563


def geocentric_lat(lat):
    """Geocentric latitude (degrees) of a geographic (WGS84) latitude: tan psi = (1 - f)^2 tan phi."""
    p = np.radians(np.asarray(lat, np.float64))
    return np.degrees(np.arctan2((1.0 - WGS84_F) ** 2 * np.sin(p), np.cos(p)))


def geometry(lat1, lon1, lat2, lon2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Great-circle distance (degrees), azimuth 1 -> 2 at point 1 and back azimuth 2 -> 1 at point 2 (degrees
    clockwise from north) on a sphere, with geographic (WGS84) latitudes turned into geocentric ones first
    (decision L6 B: the usual way to place points on a spherical Earth model; broadcast). The generator's
    definition: the stores are spherical (QSSP's Earth of radius 6371 km)."""
    p1, p2 = np.radians(geocentric_lat(lat1)), np.radians(geocentric_lat(lat2))
    dl = np.radians(np.asarray(lon2, np.float64) - np.asarray(lon1, np.float64))
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    dist = np.degrees(2 * np.arcsin(np.minimum(1.0, np.sqrt(a))))
    az = np.degrees(np.arctan2(np.sin(dl) * np.cos(p2), np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)))
    baz = np.degrees(np.arctan2(-np.sin(dl) * np.cos(p1), np.cos(p2) * np.sin(p1) - np.sin(p2) * np.cos(p1) * np.cos(dl)))
    return dist, az % 360.0, baz % 360.0


# ============================================================================ the store


@dataclass
class PWindow:
    """The pre-P window (module docstring): tp_s [n_depth, n_dist] the store model's first P arrival at each node
    (s after the origin)."""
    tp_s: np.ndarray
    pre_s: float = 2.0
    taper_s: float = 2.0
    base_s: float = 20.0
    end_taper_s: float = 0.0                  # a raised cosine to zero over the trace's last end_taper_s (0: none)
    version: str = WINDOW_VERSION

    def apply(self, iz: int, ix: int, g: np.ndarray, i0: int, dt: float, t0: float = 0.0) -> tuple[int, np.ndarray]:
        """Window node (iz, ix)'s trace g [10, n] (first sample i0 on the lattice t0 + k dt). Returns (first
        non-zero sample, the trace from there on) as float64. With ``end_taper_s`` the trace falls to zero at its
        last stored sample (a store cut at a fixed time after its P, as the P store is, would otherwise end in a
        step)."""
        ts = float(self.tp_s[iz, ix]) - self.pre_s
        t = t0 + dt * (i0 + np.arange(g.shape[-1]))
        g = np.asarray(g, np.float64)
        b = (t >= ts - self.base_s) & (t < ts)
        base = g[:, b].mean(axis=1, keepdims=True) if b.any() else g[:, :1]
        x = np.clip((t - ts) / self.taper_s, 0.0, 1.0) if self.taper_s > 0 else (t >= ts).astype(np.float64)
        w = 0.5 - 0.5 * np.cos(np.pi * x)
        if self.end_taper_s > 0:
            xe = np.clip((t[-1] - t) / self.end_taper_s, 0.0, 1.0)
            w = w * (0.5 - 0.5 * np.cos(np.pi * xe))
        on = np.flatnonzero(w > 0.0)
        if on.size == 0:
            return i0 + g.shape[-1], np.zeros((g.shape[0], 0))
        k = int(on[0])
        return i0 + k, ((g - base) * w)[:, k:]

    def to_json(self) -> dict:
        return {"version": self.version, "pre_s": self.pre_s, "taper_s": self.taper_s, "base_s": self.base_s,
                "end_taper_s": self.end_taper_s, "tp_sha": _sha(np.ascontiguousarray(self.tp_s, np.float64))}


def _sha(a: np.ndarray) -> str:
    import hashlib
    return hashlib.sha256(a.tobytes()).hexdigest()


@dataclass
class GFStore:
    """A depth x distance table of elastic10 traces. ``tables(iz)`` gives depth iz's array [n_dist, 10, n] (a
    memory map for a store on disk); ``i0`` [n_depth, n_dist] the first lattice sample of each node's trace (None:
    0 everywhere, every trace n_t long)."""
    name: str
    depths_km: np.ndarray
    dist0_deg: float
    ddist_deg: float
    n_dist: int
    dt: float
    n_t: int                                   # lattice length: samples 0 .. n_t - 1 at t0 + k dt
    tables: object                             # callable iz -> [n_dist, 10, n] array
    t0: float = 0.0
    i0: np.ndarray | None = None
    window: PWindow | None = None
    meta: dict = field(default_factory=dict)
    interfaces_km: tuple = ()                  # the model's layer interfaces: nodes are not taken across them
    dist_deg: np.ndarray | None = None         # an explicit distance axis (irregular; None: dist0 + i * ddist)
    lowpass_hz: float = 0.0                    # > 0: node traces low-passed with zero phase before the window (C6 C)
    slots: tuple | None = None                 # the file's traces' elastic10 slots (None: all ten, in order)

    # ---------------------------------------------------------------- constructors

    @classmethod
    def from_dir(cls, root: str | Path, name: str | None = None, window: PWindow | None = None,
                 lowpass_hz: float = 0.0) -> GFStore:
        """The W-phase store v1 layout: ``root/index.json`` and ``root/gf_dDDDkm.npy`` (memory-mapped);
        ``lowpass_hz`` > 0: the node traces low-passed with zero phase before the window (C6 C)."""
        root = Path(root)
        idx = json.loads((root / "index.json").read_text())
        g, lay = idx["grid"], idx["layout"]
        depths = np.asarray(g["source_depths_km"], np.float64)
        dists = np.asarray(g["distances_deg"], np.float64)
        cache: dict[int, np.ndarray] = {}

        def tables(iz: int) -> np.ndarray:
            a = cache.get(iz)
            if a is None:
                a = cache[iz] = np.load(root / f"gf_d{round(float(depths[iz])):03d}km.npy", mmap_mode="r")
            return a

        shape = lay["shape"]
        model = str(idx.get("model", {}).get("name", ""))
        ifs = tuple(idx.get("model", {}).get("interfaces_km", AK135F_AVERAGE_INTERFACES_KM
                                             if model.startswith("ak135-f-average") else ()))
        return cls(name=name or idx.get("version", root.name), depths_km=depths, dist0_deg=float(dists[0]),
                   ddist_deg=round(float(dists[1] - dists[0]), 9), n_dist=int(shape[0]),
                   dt=float(lay["time"]["deltat_s"]), n_t=int(lay["time"]["nsamples"]), tables=tables,
                   t0=float(lay["time"].get("t0_s", 0.0)), window=window, interfaces_km=ifs,
                   lowpass_hz=float(lowpass_hz),
                   meta={"root": str(root), "version": idx.get("version"),
                         "files": {f["file"]: f["sha256"] for f in idx.get("files", [])}})

    @classmethod
    def from_pstore(cls, root: str | Path, name: str | None = None, window: PWindow | None = None,
                    lead_s: float | None = None) -> GFStore:
        """The vertical P-window store v1 layout (module docstring): ``root/index.json`` and
        ``root/pz_d{depth_m:05d}m.npy`` (memory-mapped). ``window``: a P window; or ``lead_s`` to build one with
        tP = the node's start + ``lead_s``. The store model's first P per node (``p_begin_s``) is in
        ``meta["tp_s"]``."""
        root = Path(root)
        idx = json.loads((root / "index.json").read_text())
        depths, dists, dt, n, t0s, tp = pstore_axes(idx)
        files = {round(float(z) * 1000): root / f"pz_d{round(float(z) * 1000):05d}m.npy" for z in depths}
        cache: dict[int, np.ndarray] = {}

        def tables(iz: int) -> np.ndarray:
            a = cache.get(iz)
            if a is None:
                a = cache[iz] = np.load(files[round(float(depths[iz]) * 1000)], mmap_mode="r")
            return a

        i0 = np.rint(t0s / dt).astype(np.int64)
        if np.max(np.abs(i0 * dt - t0s)) > 1e-6:
            raise ValueError("the P store's node start times are not on its lattice")
        if window is None and lead_s is not None:
            window = PWindow(tp_s=t0s + float(lead_s))
        ifs = tuple(idx.get("model", {}).get("interfaces_km", AK135F_NO_OCEAN_INTERFACES_KM))
        return cls(name=name or str(idx.get("version", root.name)), depths_km=depths, dist0_deg=float(dists[0]),
                   ddist_deg=float(dists[1] - dists[0]), n_dist=int(dists.size), dt=dt,
                   n_t=int(i0.max()) + n, tables=tables, t0=0.0, i0=i0, window=window, interfaces_km=ifs,
                   dist_deg=dists, slots=PSTORE_SLOTS,
                   meta={"root": str(root), "version": idx.get("version"), "tp_s": tp,
                         "files": {f.get("file"): f.get("sha256") for f in idx.get("files", [])}})

    @classmethod
    def from_arrays(cls, name: str, depths_km, dist0_deg: float, ddist_deg: float, dt: float,
                    arrays: list[np.ndarray], t0: float = 0.0, i0: np.ndarray | None = None,
                    window: PWindow | None = None, n_t: int | None = None, interfaces_km=(),
                    dist_deg=None, lowpass_hz: float = 0.0, slots: tuple | None = None) -> GFStore:
        """An in-memory store (tests, small cases): arrays[iz] is depth iz's [n_dist, 10, n] (or [n_dist, len(slots),
        n] with ``slots``); ``dist_deg`` an explicit distance axis in place of dist0 + i * ddist."""
        arrs = [np.asarray(a) for a in arrays]
        dd = None if dist_deg is None else np.asarray(dist_deg, np.float64)
        return cls(name=name, depths_km=np.asarray(depths_km, np.float64), dist0_deg=float(dist0_deg),
                   ddist_deg=float(ddist_deg), n_dist=int(arrs[0].shape[0]), dt=float(dt),
                   n_t=int(n_t if n_t is not None else arrs[0].shape[-1]), tables=lambda iz: arrs[iz], t0=float(t0),
                   i0=i0, window=window, interfaces_km=tuple(interfaces_km), dist_deg=dd, lowpass_hz=float(lowpass_hz),
                   slots=None if slots is None else tuple(slots))

    # ---------------------------------------------------------------- nodes

    @property
    def n_depth(self) -> int:
        return int(self.depths_km.size)

    def in_range(self, depth_km, dist_deg) -> np.ndarray:
        d = np.asarray(dist_deg, np.float64)
        z = np.asarray(depth_km, np.float64)
        top = self.dist0_deg + self.ddist_deg * (self.n_dist - 1) if self.dist_deg is None else float(self.dist_deg[-1])
        eps = 1e-9
        return ((d >= self.dist0_deg - eps) & (d <= top + eps) & (z >= self.depths_km[0] - eps)
                & (z <= self.depths_km[-1] + eps))

    @staticmethod
    def _axis_grid(x: float, grid: np.ndarray, method: str) -> list[tuple[int, float]]:
        """``_axis`` on an explicit increasing axis: the bracketing nodes i, i + 1 with fraction f; "nearest" takes
        i + 1 from f >= 0.5 (a tie to the larger index, as ``_axis``)."""
        n = grid.size
        x = float(x)
        if x < grid[0] - 1e-9 or x > grid[-1] + 1e-9:
            raise ValueError(f"{x} outside the store's axis [{grid[0]}, {grid[-1]}]")
        if n == 1:
            return [(0, 1.0)]
        x = min(max(x, float(grid[0])), float(grid[-1]))
        i = min(n - 2, int(np.searchsorted(grid, x, side="right")) - 1)
        f = (x - float(grid[i])) / float(grid[i + 1] - grid[i])
        if method == "nearest":
            return [(i + 1 if f >= 0.5 - 1e-12 else i, 1.0)]
        if method == "bilinear":
            return [(k, w) for k, w in ((i, 1.0 - f), (i + 1, f)) if w > 0.0]
        raise ValueError(f"unknown node method {method!r}")

    @staticmethod
    def _axis(x: float, x0: float, dx: float, n: int, method: str) -> list[tuple[int, float]]:
        u = (float(x) - x0) / dx
        if u < -1e-9 or u > n - 1 + 1e-9:
            raise ValueError(f"{x} outside the store's axis [{x0}, {x0 + dx * (n - 1)}]")
        u = min(max(u, 0.0), n - 1.0)
        if method == "nearest":
            return [(min(n - 1, math.floor(u + 0.5)), 1.0)]
        if method == "bilinear":
            i = min(n - 2, math.floor(u)) if n > 1 else 0
            f = u - i
            out = [(i, 1.0 - f), (i + 1, f)] if n > 1 else [(0, 1.0)]
            return [(k, w) for k, w in out if w > 0.0]
        raise ValueError(f"unknown node method {method!r}")

    def depth_axis(self) -> tuple[float, float]:
        d = np.diff(self.depths_km)
        if d.size and np.max(np.abs(d - d[0])) > 1e-9:
            raise ValueError("the store's depths are not regular")
        return float(self.depths_km[0]), float(d[0]) if d.size else 1.0

    def _depth_nodes(self, depth_km: float, method: str) -> list[tuple[int, float]]:
        """Depth nodes and weights, never across a layer interface: a node at depth zn > z whose interval (z, zn]
        holds an interface is in another layer than the point (QSSP puts a source at an interface in the layer
        below), so the nearest node falls back to the one above, and an interpolation keeps only the point's side.
        An irregular depth axis (the P store's 9.99 and 17.99 km) is read as an explicit grid."""
        d = np.diff(self.depths_km)
        if d.size and np.max(np.abs(d - d[0])) > 1e-9:
            zs = self._axis_grid(depth_km, self.depths_km, method)
        else:
            z0, dz = self.depth_axis()
            zs = self._axis(depth_km, z0, dz, self.n_depth, method)
        if not self.interfaces_km:
            return zs
        z = float(depth_km)

        def across(iz: int) -> bool:
            zn = float(self.depths_km[iz])
            return any(z < zi <= zn or zn < zi <= z for zi in self.interfaces_km)

        if method == "nearest":
            iz = zs[0][0]
            if across(iz) and iz > 0 and not across(iz - 1):
                return [(iz - 1, 1.0)]
            return zs
        keep = [(iz, w) for iz, w in zs if not across(iz)]
        if not keep:
            return zs
        tot = sum(w for _, w in keep)
        return [(iz, w / tot) for iz, w in keep]

    def nodes(self, depth_km: float, dist_deg: float, method: str = "nearest") -> list[tuple[int, int, float]]:
        """[(iz, ix, weight)] of a point (weights sum to 1); depth nodes never across a layer interface."""
        zs = self._depth_nodes(depth_km, method)
        if self.dist_deg is None:
            xs = self._axis(dist_deg, self.dist0_deg, self.ddist_deg, self.n_dist, method)
        else:
            xs = self._axis_grid(dist_deg, self.dist_deg, method)
        return [(iz, ix, wz * wx) for iz, wz in zs for ix, wx in xs]

    def raw_trace(self, iz: int, ix: int) -> np.ndarray:
        """Node (iz, ix)'s stored traces in their elastic10 slots, [10, n] float64, low-passed if ``lowpass_hz``."""
        g = np.asarray(self.tables(iz)[ix], np.float64)
        if self.slots is not None:
            full = np.zeros((N_G, g.shape[-1]))
            full[list(self.slots)] = g
            g = full
        if self.lowpass_hz > 0.0:
            g = zero_phase_lowpass(g, self.dt, self.lowpass_hz)
        return g

    def node_trace(self, iz: int, ix: int) -> tuple[int, np.ndarray]:
        """Node (iz, ix)'s windowed trace: (first lattice sample, [10, n] float64)."""
        g = self.raw_trace(iz, ix)
        i0 = 0 if self.i0 is None else int(self.i0[iz, ix])
        if self.window is not None:
            return self.window.apply(iz, ix, g, i0, self.dt, self.t0)
        return i0, g

    def g10(self, depth_km: float, dist_deg: float, method: str = "nearest") -> tuple[int, np.ndarray]:
        """The elastic10 traces at a point: (first lattice sample, [10, n] float64), the nodes' traces weighted
        (``nodes``), each on its own samples, zero outside them."""
        parts = [(w, *self.node_trace(iz, ix)) for iz, ix, w in self.nodes(depth_km, dist_deg, method)]
        lo = min(p[1] for p in parts)
        hi = max(p[1] + p[2].shape[-1] for p in parts)
        out = np.zeros((N_G, max(0, hi - lo)))
        for w, a, g in parts:
            out[:, a - lo:a - lo + g.shape[-1]] += w * g
        return lo, out

    def describe(self) -> dict:
        out = {"name": self.name, "depths_km": [float(self.depths_km[0]), float(self.depths_km[-1]), self.n_depth],
               "dist_deg": [self.dist0_deg, self.ddist_deg, self.n_dist], "dt": self.dt, "n_t": self.n_t,
               "t0": self.t0, "window": None if self.window is None else self.window.to_json(),
               "interfaces_km": list(self.interfaces_km), "meta": self.meta}
        if self.dist_deg is not None:
            out["dist_deg_sha"] = _sha(np.ascontiguousarray(self.dist_deg, np.float64))
        if self.lowpass_hz > 0.0:
            out["lowpass"] = {"version": LOWPASS_VERSION, "f_hz": self.lowpass_hz, "pad": ZERO_PHASE_PAD}
        if self.slots is not None:
            out["slots"] = list(self.slots)
        return out


def zero_phase_lowpass(g: np.ndarray, dt: float, f_hz: float) -> np.ndarray:
    """Decision C6 C: a 4-pole Butterworth low-pass at f_hz run forward and back along the last axis (zero phase, no
    delay), with ``ZERO_PHASE_PAD`` zeros before the first sample (the trace is zero before it) and none after."""
    from scipy.signal import butter, sosfiltfilt
    g = np.asarray(g, np.float64)
    x = np.concatenate([np.zeros(g.shape[:-1] + (ZERO_PHASE_PAD,)), g], axis=-1)
    return sosfiltfilt(butter(4, f_hz, fs=1.0 / dt, output="sos"), x, axis=-1, padtype=None)[..., ZERO_PHASE_PAD:]


def pstore_axes(idx: dict) -> tuple[np.ndarray, np.ndarray, float, int, np.ndarray, np.ndarray | None]:
    """(depths km [nz], distances deg [nx], dt s, samples per trace, node start times s [nz, nx], the store model's
    first P s [nz, nx] or None) from the P store's ``index.json`` (docs/v3/pstore.md, "Reading it": per file
    ``t0_s`` and ``p_begin_s``), with its distance segments joined."""
    g, lay = idx["grid"], idx["layout"]
    depths = np.asarray(g["source_depths_km"], np.float64)
    if "distances_deg" in g:
        dists = np.asarray(g["distances_deg"], np.float64)
    else:
        dists = np.concatenate([np.asarray(s["distances_deg"], np.float64) for s in g["segments"]])
    t = lay["time"]
    dt = float(t["deltat_s"])
    n = int(t["nsamples"])
    by_depth = {round(float(f["depth_km"]) * 1000): f for f in idx["files"]}
    files = [by_depth[round(float(z) * 1000)] for z in depths]
    t0s = np.asarray([f["t0_s"] for f in files], np.float64)
    tp = np.asarray([f["p_begin_s"] for f in files], np.float64) if all("p_begin_s" in f for f in files) else None
    if t0s.shape != (depths.size, dists.size) or (tp is not None and tp.shape != t0s.shape):
        raise ValueError(f"the P store's t0_s is {t0s.shape}, not {(depths.size, dists.size)}")
    order = np.argsort(depths)
    if np.any(order != np.arange(depths.size)) or np.any(np.diff(dists) <= 0):
        raise ValueError("the P store's axes must increase")
    return depths, dists, dt, n, t0s, tp
