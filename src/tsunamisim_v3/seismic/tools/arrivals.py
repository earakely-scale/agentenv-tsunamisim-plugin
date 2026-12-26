"""Predicted arrivals from a hypocentre the caller gives: TauP on iasp91 through ObsPy (LGPL-3, used as a library).

The hypocentre is always the caller's own (latitude, longitude, depth); there is no default and no other source for
it, and a call without all three, or with a value that is not a finite number in range, is refused.

Distances are great-circle arcs on a sphere from geographic coordinates (``obspy.geodetics.locations2degrees``, as
ga-wphase computes them); no ellipticity or station-elevation corrections. The model is built once per process.
Same inputs give the same times.
"""

from __future__ import annotations

import functools
import math

from . import require_obspy

ARRIVALS_VERSION = "v3arr-3"     # v3arr-2: no check of the hypocentre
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


class HypocentreError(ValueError):
    """The call lacks a usable hypocentre of the caller's own."""


def check_hypocentre(lat, lon, depth_km) -> tuple[float, float, float]:
    """(lat, lon, depth_km) as floats, or HypocentreError: each must be given, a finite number, latitude in
    [-90, 90], longitude in [-180, 360], depth in [0, 800] km."""
    vals = {"lat": lat, "lon": lon, "depth_km": depth_km}
    missing = [k for k, v in vals.items() if v is None]
    if missing:
        raise HypocentreError(f"predicted_arrivals needs your hypocentre: {', '.join(missing)} missing")
    out = []
    for k, v in vals.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise HypocentreError(f"predicted_arrivals: {k} must be a finite number")
        out.append(float(v))
    la, lo, de = out
    if not -90.0 <= la <= 90.0:
        raise HypocentreError("predicted_arrivals: lat must be within [-90, 90]")
    if not -180.0 <= lo <= 360.0:
        raise HypocentreError("predicted_arrivals: lon must be within [-180, 360]")
    if not 0.0 <= de <= 800.0:
        raise HypocentreError("predicted_arrivals: depth_km must be within [0, 800]")
    return la, lo, de


def predicted_arrivals(src_lat: float, src_lon: float, depth_km: float, stations: dict[str, tuple[float, float]],
                       phases=DEFAULT_PHASES) -> dict[str, dict]:
    """Per station id: distance, azimuth, back azimuth and the phases' first arrival times (s after origin), from
    the caller's hypocentre (all three required; HypocentreError otherwise).

    stations: {id: (lat, lon)}. Output is ordered by station id."""
    src_lat, src_lon, depth_km = check_hypocentre(src_lat, src_lon, depth_km)
    out = {}
    for sid in sorted(stations):
        lat, lon = stations[sid]
        d, az, baz = distance_azimuth(src_lat, src_lon, lat, lon)
        out[sid] = {"distance_deg": d, "azimuth": az, "back_azimuth": baz,
                    "times": travel_times(d, depth_km, phases), "model": MODEL, "version": ARRIVALS_VERSION}
    return out


def call(args: dict, station_coords: dict[str, tuple[float, float]]) -> dict[str, dict]:
    """The tool as called with the caller's arguments ``{"lat", "lon", "depth_km", "stations": [ids]}``:
    station_coords is the desk's station list ({id: (lat, lon)}). Refuses (HypocentreError, ValueError) without the
    caller's own lat, lon and depth_km, or with a station not on the list; nothing is filled in."""
    if not isinstance(args, dict):
        raise HypocentreError("predicted_arrivals needs your hypocentre: lat, lon, depth_km missing")
    la, lo, de = check_hypocentre(args.get("lat"), args.get("lon"), args.get("depth_km"))
    ids = args.get("stations")
    if not isinstance(ids, list) or not ids or not all(isinstance(x, str) for x in ids):
        raise ValueError("predicted_arrivals: stations must be a non-empty list of station ids")
    unknown = sorted({x for x in ids if x not in station_coords})
    if unknown:
        raise ValueError(f"predicted_arrivals: not on the station list: {', '.join(unknown)}")
    return predicted_arrivals(la, lo, de, {x: station_coords[x] for x in ids})
