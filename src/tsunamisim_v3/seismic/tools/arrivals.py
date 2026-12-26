"""Predicted arrivals: TauP on iasp91 through ObsPy (LGPL-3, used as a library) (docs/v3/seismic_tools.md, 1).

Distances are great-circle arcs on a sphere from geographic coordinates (``obspy.geodetics.locations2degrees``, as
ga-wphase computes them); no ellipticity or station-elevation corrections. The model is built once per process.
Same inputs give the same times.
"""

from __future__ import annotations

import functools

from . import require_obspy

ARRIVALS_VERSION = "v3arr-2"
MODEL = "iasp91"
# p and s: the upgoing first arrivals, which iasp91 names so near a deep source (5 degrees from 60 km: p, no P)
DEFAULT_PHASES = ("P", "p", "pP", "sP", "PcP", "PP", "S", "s", "ScS", "SS")


@functools.lru_cache(maxsize=2)
def _model(name: str = MODEL):
    require_obspy()
    from obspy.taup import TauPyModel

    return TauPyModel(model=name)


def distance_azimuth(src_lat: float, src_lon: float, sta_lat: float, sta_lon: float) -> tuple[float, float, float]:
    """(distance in degrees on the sphere, azimuth source -> station, back azimuth), degrees."""
    require_obspy()
    from obspy.geodetics import gps2dist_azimuth, locations2degrees

    d = float(locations2degrees(src_lat, src_lon, sta_lat, sta_lon))
    _, az, baz = gps2dist_azimuth(src_lat, src_lon, sta_lat, sta_lon)
    return d, float(az), float(baz)


def travel_times(distance_deg: float, depth_km: float, phases=DEFAULT_PHASES) -> dict[str, float]:
    """First arrival time (s after origin) of each requested phase that exists at this distance and depth."""
    arr = _model().get_travel_times(source_depth_in_km=max(0.0, float(depth_km)),
                                    distance_in_degree=float(distance_deg), phase_list=list(phases))
    out: dict[str, float] = {}
    for a in arr:
        if a.name not in out or a.time < out[a.name]:
            out[a.name] = float(a.time)
    return {p: out[p] for p in phases if p in out}


def predicted_arrivals(src_lat: float, src_lon: float, depth_km: float, stations: dict[str, tuple[float, float]],
                       phases=DEFAULT_PHASES) -> dict[str, dict]:
    """Per station id: distance, azimuth, back azimuth and the phases' first arrival times (s after origin).

    stations: {id: (lat, lon)}. Output is ordered by station id."""
    out = {}
    for sid in sorted(stations):
        lat, lon = stations[sid]
        d, az, baz = distance_azimuth(src_lat, src_lon, lat, lon)
        out[sid] = {"distance_deg": d, "azimuth": az, "back_azimuth": baz,
                    "times": travel_times(d, depth_km, phases), "model": MODEL, "version": ARRIVALS_VERSION}
    return out
