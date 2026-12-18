"""Okada (1985) static surface displacement of a rectangular dislocation in an elastic half-space. Pure numpy.

Reference: Y. Okada (1985), Surface deformation due to shear and tensile faults in a half-space, Bull. Seismol. Soc.
Am. 75(4), 1135-1154, equations (25)-(30) with Chinnery's notation (24). Validated against the paper's Table 2
check list, case 2 (tests/test_v2_okada.py).

Okada's frame: x along strike, y perpendicular to strike (to the left looking along strike, so the fault dips toward
-y), z up. The fault's reference point (the corner where xi' = 0 and eta' = 0) is on its lower (deeper) edge at depth
d; it extends 0 <= xi' <= L along strike and 0 <= eta' <= W up-dip. U1 is strike slip (left-lateral positive), U2
dip slip (reverse/thrust positive: hanging wall up-dip), U3 tensile opening.

:func:`okada85` works in that frame. :func:`subfault_displacement` places a subfault given by its centre (lat, lon,
depth), strike, dip, rake, slip, length and width on a lat/lon grid (local tangent-plane coordinates about the
subfault centre) and returns east, north and up displacement.
"""

from __future__ import annotations

import math

import numpy as np

EARTH_RADIUS_M = 6371000.0
_EPS = 1e-12


def _chinnery_terms(xi, eta, q, sd, cd, mu_ratio):
    """Okada (1985) eqs (25)-(30) at one corner, all three slip modes. Returns 9 arrays:
    (ux_ss, uy_ss, uz_ss, ux_ds, uy_ds, uz_ds, ux_ts, uy_ts, uz_ts), before the -1/(2 pi) / +1/(2 pi) factors."""
    ytil = eta * cd + q * sd
    dtil = eta * sd - q * cd
    R = np.sqrt(xi * xi + eta * eta + q * q)
    X = np.sqrt(xi * xi + q * q)

    # Singularity handling as in Okada (1985) p. 1144 / Okada (1992): R + eta -> 0 when xi = q = 0 and eta < 0.
    Reta = R + eta
    bad = Reta < _EPS * np.maximum(R, 1.0)
    ln_Reta = np.where(bad, -np.log(np.maximum(R - eta, _EPS)), np.log(np.where(bad, 1.0, Reta)))
    inv_Reta = np.where(bad, 0.0, 1.0 / np.where(bad, 1.0, Reta))
    Rxi = R + xi
    inv_Rxi = 1.0 / np.where(Rxi < _EPS * np.maximum(R, 1.0), np.inf, Rxi)

    # atan(xi eta / (q R)); 0 when q == 0 (Okada 1992 convention for the surface trace)
    qR = q * R
    theta = np.where(np.abs(q) < _EPS, 0.0, np.arctan(xi * eta / np.where(np.abs(q) < _EPS, 1.0, qR)))

    if abs(cd) > 1e-6:
        Rd = R + dtil
        # I5: 0 when xi == 0
        num = eta * (X + q * cd) + X * (R + X) * sd
        den = xi * (R + X) * cd
        I5 = np.where(np.abs(xi) < _EPS, 0.0,
                      mu_ratio * 2.0 / cd * np.arctan(num / np.where(np.abs(xi) < _EPS, 1.0, den)))
        I4 = mu_ratio / cd * (np.log(Rd) - sd * ln_Reta)
        I3 = mu_ratio * (ytil / (cd * Rd) - ln_Reta) + sd / cd * I4
        I2 = mu_ratio * (-ln_Reta) - I3
        I1 = mu_ratio * (-xi / (cd * Rd)) - sd / cd * I5
    else:  # vertical fault
        Rd = R + dtil
        I1 = -mu_ratio / 2.0 * xi * q / (Rd * Rd)
        I3 = mu_ratio / 2.0 * (eta / Rd + ytil * q / (Rd * Rd) - ln_Reta)
        I2 = mu_ratio * (-ln_Reta) - I3
        I4 = -mu_ratio * q / Rd
        I5 = -mu_ratio * xi * sd / Rd

    qRRe = q * inv_Reta / R           # q / (R (R + eta))
    qRRx = q * inv_Rxi / R            # q / (R (R + xi))
    # strike slip (multiply by -U1 / 2 pi)
    ux_ss = xi * qRRe + theta + I1 * sd
    uy_ss = ytil * qRRe + q * cd * inv_Reta + I2 * sd
    uz_ss = dtil * qRRe + q * sd * inv_Reta + I4 * sd
    # dip slip (multiply by -U2 / 2 pi)
    ux_ds = q / R - I3 * sd * cd
    uy_ds = ytil * qRRx + cd * theta - I1 * sd * cd
    uz_ds = dtil * qRRx + sd * theta - I5 * sd * cd
    # tensile (multiply by +U3 / 2 pi)
    ux_ts = q * q * inv_Reta / R - I3 * sd * sd
    uy_ts = -dtil * qRRx - sd * (xi * qRRe - theta) - I1 * sd * sd
    uz_ts = ytil * qRRx + cd * (xi * qRRe - theta) - I5 * sd * sd
    return ux_ss, uy_ss, uz_ss, ux_ds, uy_ds, uz_ds, ux_ts, uy_ts, uz_ts


def okada85(x, y, d: float, dip_deg: float, L: float, W: float, U1: float = 0.0, U2: float = 0.0, U3: float = 0.0,
            mu_over_lambda_plus_mu: float = 0.5):
    """Surface displacement (ux, uy, uz) in Okada's frame (see module docstring) at points (x, y).

    ``d`` is the depth of the fault's lower edge (> 0), ``L`` and ``W`` its length and width, all in the same unit as
    x and y; U1, U2, U3 are strike, dip and tensile slip (any unit; the output has the same unit).
    ``mu_over_lambda_plus_mu`` is mu / (lambda + mu): 0.5 for a Poisson solid (lambda = mu, nu = 0.25)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    dip = math.radians(dip_deg)
    sd, cd = math.sin(dip), math.cos(dip)
    if abs(cd) < 1e-15:
        cd = 0.0
    p = y * cd + d * sd
    q = y * sd - d * cd
    out = [np.zeros_like(x) for _ in range(9)]
    for sgn, xi, eta in ((1.0, x, p), (-1.0, x, p - W), (-1.0, x - L, p), (1.0, x - L, p - W)):
        terms = _chinnery_terms(xi, eta, q, sd, cd, mu_over_lambda_plus_mu)
        for k in range(9):
            out[k] += sgn * terms[k]
    c = 1.0 / (2.0 * math.pi)
    ux = -U1 * c * out[0] - U2 * c * out[3] + U3 * c * out[6]
    uy = -U1 * c * out[1] - U2 * c * out[4] + U3 * c * out[7]
    uz = -U1 * c * out[2] - U2 * c * out[5] + U3 * c * out[8]
    return ux, uy, uz


def local_en(lat, lon, lat0: float, lon0: float, radius_m: float = EARTH_RADIUS_M):
    """East and north offsets (m) of (lat, lon) from (lat0, lon0) on a local tangent plane (equirectangular about
    the mid-latitude). Longitudes are wrapped to the nearest branch."""
    lat = np.asarray(lat, dtype=np.float64)
    dlon = (np.asarray(lon, dtype=np.float64) - lon0 + 180.0) % 360.0 - 180.0
    phim = np.radians(0.5 * (lat + lat0))
    e = radius_m * np.cos(phim) * np.radians(dlon)
    n = radius_m * np.radians(lat - lat0)
    return e, n


def subfault_displacement(lat, lon, *, lat_c: float, lon_c: float, depth_c_m: float, strike_deg: float,
                          dip_deg: float, rake_deg: float, slip_m: float, length_m: float, width_m: float,
                          mu_over_lambda_plus_mu: float = 0.5):
    """East, north, up surface displacement (m) at (lat, lon) of a rectangular subfault given by its centre.

    The centre is the midpoint of the rectangle (lat_c, lon_c at depth depth_c_m). Strike is clockwise from north,
    the fault dips to the right of the strike direction (Aki & Richards), rake follows Aki & Richards (90 = thrust).
    If the top edge would lie above the surface, a ValueError is raised: bad geometry is never silently changed."""
    dip = math.radians(dip_deg)
    sd, cd = math.sin(dip), math.cos(dip)
    top = depth_c_m - 0.5 * width_m * sd
    if top < -1e-6:
        raise ValueError(f"subfault top edge above the surface ({top:.1f} m)")
    e, n = local_en(lat, lon, lat_c, lon_c)
    st = math.radians(strike_deg)
    ss, cs = math.sin(st), math.cos(st)
    xs = e * ss + n * cs           # along strike from the centre
    ys = -e * cs + n * ss          # left of strike from the centre
    # Okada reference: lower edge, start of the strike interval
    x = xs + 0.5 * length_m
    y = ys + 0.5 * width_m * cd
    d = depth_c_m + 0.5 * width_m * sd
    rk = math.radians(rake_deg)
    U1, U2 = slip_m * math.cos(rk), slip_m * math.sin(rk)
    ux, uy, uz = okada85(x, y, d, dip_deg, length_m, width_m, U1, U2, 0.0, mu_over_lambda_plus_mu)
    ue = ux * ss - uy * cs
    un = ux * cs + uy * ss
    return ue, un, uz
