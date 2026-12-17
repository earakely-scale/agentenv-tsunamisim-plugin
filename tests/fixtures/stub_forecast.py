"""SYNTHETIC stub of tsunamisim_core.forecast for offline tests: same signature, made-up physics.

forecast(source, points, dart_obs=None, params=None) -> {id: {eta_utc, median_m, sigma_ln, p03, p1, p3}}"""

from __future__ import annotations

import math
from datetime import UTC, datetime

SPEED_M_S = 200.0
SIGMA = 0.8


def _epoch(s: str) -> float:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def _iso(t: float) -> str:
    return datetime.fromtimestamp(round(t), tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(min(1.0, a)))


def _p(th, med, sig):
    z = (math.log(th) - math.log(max(med, 1e-6))) / sig
    return 0.5 * math.erfc(z / math.sqrt(2))


def forecast(source, points, dart_obs=None, params=None):
    o = _epoch(source["origin_utc"])
    scale = 1.0
    if dart_obs:
        peaks = [max(abs(x) for x in d["residual_m"] if x is not None) for d in dart_obs.values()]
        if peaks:
            scale = max(peaks) / 0.05
    out = {}
    for p in points:
        km = _km(source["lat"], source["lon"], p["lat"], p["lon"])
        med = scale * 10 ** (source["mag"] - 8.0) * 2.0 / (1.0 + km / 1500.0)
        out[p["id"]] = {"eta_utc": _iso(o + km * 1000.0 / SPEED_M_S), "median_m": med, "sigma_ln": SIGMA,
                        "p03": _p(0.3, med, SIGMA), "p1": _p(1.0, med, SIGMA), "p3": _p(3.0, med, SIGMA)}
    return out
