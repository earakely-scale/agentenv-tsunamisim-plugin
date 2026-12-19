"""Kajiura (1963) filter: the sea surface over a sudden seafloor displacement.

A static displacement u_b of the sea floor under water of depth h lifts the sea surface by the low-passed field
eta_hat(k) = u_b_hat(k) / cosh(|k| h): wavelengths shorter than a few water depths are smoothed away. Depth varies
over a source, so the field is filtered at a ladder of depths and each cell takes the value interpolated (linearly
in log depth) between the two levels that bracket its own depth. Land and very shallow cells keep the unfiltered
field (cosh(0) = 1).

The grid is regular in lon/lat; the filter uses metric spacings at the box's mean latitude, which is accurate to the
cos(latitude) change across a source box (a few per cent in dx for a 10 deg box at mid latitudes).
"""
from __future__ import annotations

import math

import numpy as np

EARTH_RADIUS_M = 6371000.0
DEFAULT_LEVELS_M = (25.0, 50.0, 100.0, 200.0, 400.0, 800.0, 1600.0, 2400.0, 3200.0, 4000.0, 4800.0, 5600.0,
                    6400.0, 7200.0, 8000.0, 9000.0, 10000.0, 11000.0)


def filter_uniform(field: np.ndarray, h_m: float, dy_m: float, dx_m: float, pad: int | None = None) -> np.ndarray:
    """``field`` filtered by 1/cosh(|k| h) for one depth h, with zero padding against wrap-around."""
    ny, nx = field.shape
    if h_m <= 0.0:
        return field.copy()
    p = max(16, math.ceil(3.0 * h_m / min(dx_m, dy_m))) if pad is None else pad
    Ny, Nx = ny + 2 * p, nx + 2 * p
    buf = np.zeros((Ny, Nx))
    buf[p:p + ny, p:p + nx] = field
    ky = 2.0 * np.pi * np.fft.fftfreq(Ny, d=dy_m)
    kx = 2.0 * np.pi * np.fft.rfftfreq(Nx, d=dx_m)
    k = np.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)
    out = np.fft.irfft2(np.fft.rfft2(buf) / np.cosh(np.minimum(k * h_m, 700.0)), s=(Ny, Nx))
    return out[p:p + ny, p:p + nx]


def kajiura_filter(field: np.ndarray, depth_m: np.ndarray, dy_m: float, dx_m: float,
                   levels_m: tuple[float, ...] = DEFAULT_LEVELS_M) -> np.ndarray:
    """Sea-surface displacement over the seafloor displacement ``field`` (same shape as ``depth_m``, depth > 0 in
    water, <= 0 on land)."""
    field = np.asarray(field, dtype=float)
    h = np.asarray(depth_m, dtype=float)
    if not np.any(field):
        return field.copy()
    hmax = float(h.max())
    lev = [0.0] + [lv for lv in levels_m if lv < hmax] + [lv for lv in levels_m if lv >= hmax][:1]
    filt = [field] + [filter_uniform(field, lv, dy_m, dx_m) for lv in lev[1:]]
    out = field.copy()
    hc = np.clip(h, 0.0, lev[-1])
    for a in range(len(lev) - 1):
        lo, hi = lev[a], lev[a + 1]
        m = (hc > lo) & (hc <= hi) if a else (hc <= hi)
        if not np.any(m):
            continue
        if lo <= 0.0:
            w = hc[m] / hi                   # linear between the unfiltered field at 0 and the first level
        else:
            w = np.log(hc[m] / lo) / math.log(hi / lo)
        out[m] = (1.0 - w) * filt[a][m] + w * filt[a + 1][m]
    return out


def grid_spacing_m(d_deg: float, lat_deg: float) -> tuple[float, float]:
    """(dy, dx) in metres of a d_deg lon/lat grid at latitude lat_deg."""
    dy = EARTH_RADIUS_M * math.radians(d_deg)
    return dy, dy * max(0.05, math.cos(math.radians(lat_deg)))
