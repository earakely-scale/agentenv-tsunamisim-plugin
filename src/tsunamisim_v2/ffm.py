"""USGS finite-fault models (ComCat "finite-fault" product): parse the subfaults and compute seafloor deformation.

The subfault table comes from the product's ``complete_inversion.fsp`` (SRCMOD FSP layout), whose header says
"Coordinates are given for center of each subfault". Per segment it gives strike and dip, and the subfault size Dx
(along strike) x Dz (down dip) comes from the segment header or, when absent there, the global ``Invs : Dx = .. Dz =
..`` line. Every data row is ``LAT LON X==EW Y==NS Z SLIP RAKE TRUP RISE SF_MOMENT`` (Z km, SLIP m).

The same parser reads SRCMOD's own FSP files (published models, e.g. tsunami-waveform inversions; M1a), which differ
in two ways: they say "Coordinates are given for top-center of each subfault", so each row is moved half a subfault
width down dip (depth + W/2 sin(dip), and W/2 cos(dip) horizontally towards strike + 90 deg); and their rows may
have no RAKE column, in which case the header's ``Mech : ... RAKE =`` applies to every subfault.

``deformation(subfaults, lat, lon)`` sums Okada (1985) over the subfaults (Poisson solid) and returns east, north
and vertical displacement. ``read_disp`` reads USGS's own ``surface_deformation.disp`` (lon, lat, elevation, east,
north, up in m), which is used to check the geometry convention (scripts/v2_hindcast.py ``check-ffm``).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .okada import subfault_displacement


@dataclass(frozen=True)
class Subfault:
    lat: float
    lon: float
    depth_km: float      # centre depth
    slip_m: float
    rake: float
    strike: float
    dip: float
    length_km: float     # along strike
    width_km: float      # down dip
    t_rup_s: float
    rise_s: float
    segment: int


_NUM = r"([-+0-9.eE]+)"


def _f(pattern: str, text: str) -> float | None:
    m = re.search(pattern, text)
    return float(m.group(1)) if m else None


def _top_to_centre(lat: float, lon: float, z_top_km: float, strike: float, dip: float,
                   width_km: float) -> tuple[float, float, float]:
    """Centre of a subfault given its top-centre point: half the width down dip."""
    half = 0.5 * width_km
    h = half * math.cos(math.radians(dip))                 # horizontal offset, km, towards strike + 90 deg
    az = math.radians(strike + 90.0)
    deg_km = 180.0 / (math.pi * 6371.0)
    lat_c = lat + h * math.cos(az) * deg_km
    lon_c = lon + h * math.sin(az) * deg_km / math.cos(math.radians(lat))
    return lat_c, lon_c, z_top_km + half * math.sin(math.radians(dip))


def parse_fsp(text: str, centre_rows_dz_km: float | None = None) -> list[Subfault]:
    """Subfaults of an FSP file. Raises ValueError on anything it cannot place.

    ``centre_rows_dz_km``: in a top-centre file, segments of this down-dip subfault size whose rows are in fact
    centres (a known slip in one SRCMOD conversion, declared per source in the published-sources manifest)."""
    top = "top-center of each subfault" in text
    if not top and "center of each subfault" not in text:
        raise ValueError("FSP does not state centre or top-centre coordinates")
    lines = text.splitlines()
    head = "\n".join(ln for ln in lines if ln.startswith("%"))
    gdx = _f(r"Invs\s*:\s*Dx\s*=\s*" + _NUM, head)
    gdz = _f(r"Invs\s*:\s*Dx\s*=\s*[-+0-9.eE]+\s*km\s*Dz\s*=\s*" + _NUM, head)
    gstrike = _f(r"Mech\s*:\s*STRK\s*=\s*" + _NUM, head)
    gdip = _f(r"Mech\s*:\s*STRK\s*=\s*[-+0-9.eE]+\s*DIP\s*=\s*" + _NUM, head)
    grake = _f(r"Mech\s*:.*?RAKE\s*=\s*" + _NUM, head)
    # split into segments: a "SEGMENT #" header starts one; single-segment files have none
    segs: list[dict] = []
    cur = {"strike": gstrike, "dip": gdip, "dx": gdx, "dz": gdz, "rows": [], "len": None, "wid": None}
    seg_mode = any("SEGMENT #" in ln for ln in lines)
    cols = None
    for ln in lines:
        if ln.startswith("%"):
            if "SEGMENT #" in ln:
                if seg_mode and (cur["rows"] or segs):
                    segs.append(cur)
                cur = {"strike": _f(r"STRIKE\s*=\s*" + _NUM, ln), "dip": _f(r"DIP\s*=\s*" + _NUM, ln),
                       "dx": gdx, "dz": gdz, "rows": [], "len": None, "wid": None}
            elif seg_mode and re.search(r"%\s*LEN\s*=", ln):
                cur["len"] = _f(r"LEN\s*=\s*" + _NUM, ln)
                cur["wid"] = _f(r"WID\s*=\s*" + _NUM, ln)
            elif seg_mode and re.search(r"%\s*Dx\s*=", ln):
                cur["dx"] = _f(r"Dx\s*=\s*" + _NUM, ln)
                cur["dz"] = _f(r"Dz\s*=\s*" + _NUM, ln)
            elif re.search(r"\bLAT\s+LON\b", ln) and "SLIP" in ln:
                cols = ln.lstrip("%").split()
            continue
        parts = ln.split()
        if not parts:
            continue
        if cols is None:
            raise ValueError("data row before the column header")
        vals = [float(v) for v in parts]
        cur["rows"].append(dict(zip(cols, vals, strict=False)))
    segs.append(cur)
    out: list[Subfault] = []
    for k, s in enumerate(segs, start=1):
        if s["strike"] is None or s["dip"] is None or s["dx"] is None or s["dz"] is None:
            raise ValueError(f"segment {k}: missing strike/dip/Dx/Dz")
        if s["len"] and s["wid"]:   # consistency: rows = (LEN/Dx) * (WID/Dz)
            n_exp = round(s["len"] / s["dx"]) * round(s["wid"] / s["dz"])
            if n_exp != len(s["rows"]):
                raise ValueError(f"segment {k}: {len(s['rows'])} rows, expected {n_exp} from LEN/WID/Dx/Dz")
        for r in s["rows"]:
            rake = r.get("RAKE", grake)
            if rake is None:
                raise ValueError(f"segment {k}: no RAKE column and no header rake")
            lat, lon, z = r["LAT"], r["LON"], r["Z"]
            if top and not (centre_rows_dz_km is not None and abs(s["dz"] - centre_rows_dz_km) < 1e-9):
                lat, lon, z = _top_to_centre(lat, lon, z, s["strike"], s["dip"], s["dz"])
            out.append(Subfault(lat=lat, lon=lon, depth_km=z, slip_m=r["SLIP"], rake=rake,
                                strike=s["strike"], dip=s["dip"], length_km=s["dx"], width_km=s["dz"],
                                t_rup_s=r.get("TRUP", 0.0), rise_s=r.get("RISE", 0.0), segment=k))
    if not out:
        raise ValueError("no subfaults")
    return out


def read_fsp(path: str | Path, centre_rows_dz_km: float | None = None) -> list[Subfault]:
    return parse_fsp(Path(path).read_text(), centre_rows_dz_km)


def read_disp(path: str | Path) -> np.ndarray:
    """USGS surface_deformation.disp -> array (n, 6): lon, lat, elevation, east, north, up (m)."""
    rows = []
    for ln in Path(path).read_text().splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        try:
            rows.append([float(v) for v in s.split()[:6]])
        except ValueError:      # header lines of the older layout ("x y z UX UY UZ", "(deg) (deg) ...")
            continue
    return np.array(rows, dtype=np.float64)


def moment_nm(subfaults: list[Subfault], mu_pa: float = 4.0e10) -> float:
    return float(sum(mu_pa * sf.slip_m * sf.length_km * sf.width_km * 1e6 for sf in subfaults))


def deformation(subfaults: list[Subfault], lat, lon, *, mu_over_lambda_plus_mu: float = 0.5,
                clip_top: bool = True):
    """Sum of Okada displacements (east, north, up; m) of all subfaults at (lat, lon) (arrays, same shape).

    ``clip_top``: a subfault whose top edge would lie above the surface (rounding in the published centre depth of
    a fault that reaches the trench) is evaluated with its centre lowered just enough to put the top at 0 m; the
    number of such subfaults is small and each shift is reported by :func:`geometry_report`."""
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    ue = np.zeros(lat.shape)
    un = np.zeros(lat.shape)
    uz = np.zeros(lat.shape)
    for sf in subfaults:
        if sf.slip_m == 0.0:
            continue
        depth_m = sf.depth_km * 1e3
        half = 0.5 * sf.width_km * 1e3 * math.sin(math.radians(sf.dip))
        if depth_m - half < 0.0:
            if not clip_top:
                raise ValueError(f"subfault at ({sf.lat}, {sf.lon}) reaches above the surface")
            depth_m = half
        e, n, z = subfault_displacement(lat, lon, lat_c=sf.lat, lon_c=sf.lon, depth_c_m=depth_m, strike_deg=sf.strike,
                                        dip_deg=sf.dip, rake_deg=sf.rake, slip_m=sf.slip_m,
                                        length_m=sf.length_km * 1e3, width_m=sf.width_km * 1e3,
                                        mu_over_lambda_plus_mu=mu_over_lambda_plus_mu)
        ue += e
        un += n
        uz += z
    return ue, un, uz


def geometry_report(subfaults: list[Subfault]) -> dict:
    clipped = [sf for sf in subfaults
               if sf.depth_km * 1e3 - 0.5 * sf.width_km * 1e3 * math.sin(math.radians(sf.dip)) < 0.0]
    lats = [sf.lat for sf in subfaults]
    lons = [((sf.lon + 180.0) % 360.0) - 180.0 for sf in subfaults]
    return {"n_subfaults": len(subfaults), "n_segments": len({sf.segment for sf in subfaults}),
            "n_top_clipped": len(clipped), "max_slip_m": max(sf.slip_m for sf in subfaults),
            "lat_range": [min(lats), max(lats)], "lon_range": [min(lons), max(lons)],
            "moment_nm_mu40": moment_nm(subfaults)}
