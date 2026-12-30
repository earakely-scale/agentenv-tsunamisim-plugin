"""The W-phase tool: Geoscience Australia's ga-wphase run as a separate program.

ga-wphase (GPL-2.0-or-later: its README's licence notice and LICENSE text govern; the "MIT" in its pyproject.toml
is a metadata label without an MIT text or notice) is never imported here. This module writes the released records (miniSEED) and their station
metadata (StationXML) to a job directory with ObsPy, then starts ``wphase_runner.py`` with the interpreter of a
separate ga-wphase installation (``python -I``), which calls ga-wphase's ``runwphase`` offline (no FDSN client: the
waveforms and inventory are files) on a Green's-function database built with Mineos on PREM with its ocean layer.
The runner writes ga-wphase's own JSON result, which ``summarise`` reads.

A fixed function of the released data: records are cut at ``t_release`` (no sample after it is written), stations are
the caller's choice, and every parameter is in ``job.json``. Outages (NaN) split a record into separate miniSEED
traces; ga-wphase merges them (gaps filled by interpolation, its own rule). Floating-point records are written as
FLOAT64 miniSEED, integer records as Steim-2.

Clipped channels are left out before the job is written: a record with a sample at 0.98 of its full scale or more
(``Record.full_scale``, ``clip.py``) between its start and the end of its W-phase window (the iasp91 P time plus
``wp_tw_factor`` s per degree, ga-wphase's window; its deconvolution and filters are causal, so later samples cannot
reach the window) is not written, and the job and the result list it under ``not_used``.

The input is the desk's W band (1 sample/s, counts with each channel's response), the long-period channel: use it
below 10 mHz only. ga-wphase picks its own passband from its preliminary magnitude: 1-5 mHz (200-1,000 s) at Mw 8
and above, up to 4-10 mHz (100-250 s) at Mw 6.5, whose upper corner reaches 10 mHz.

Pinned: ga-wphase commit 82d01638 (version 0.3.14), ObsPy 1.5.2, numpy 1.26.4 in the runner's environment.

v3wp-2 adds the clip check; with no clipped record it writes the same waveforms and inventory as v3wp-1.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import require_obspy
from .clip import clipped_reason, n_clipped, not_used

WPHASE_TOOL_VERSION = "v3wp-2"
GA_WPHASE_COMMIT = "82d01638e197336fbfab8b4182ffbd015a419c85"
RUNNER = Path(__file__).with_name("wphase_runner.py")
RUNNER_PATH = "/usr/bin:/bin:/usr/sbin:/sbin"      # the runner's PATH, whatever the caller's (run_job)
TIMEOUT_ERROR = "wphase: the inversion did not finish in time"     # run_job past its timeout

# ga-wphase's own defaults, kept (runwphase / settings_schema.py at the pinned commit)
DEFAULTS = {
    "processing_level": 3,
    "wp_tw_factor": 15.0,      # W window: P to P + 15 s per degree
    "dist_range": [5.0, 90.0],
    "use_only_z_components": True,
}


@dataclass
class Response:
    """A seismometer response in StationXML terms: velocity input (M/S) to counts."""
    poles: list[complex]
    zeros: list[complex]
    normalization: float            # A0 at normalization_freq
    normalization_freq: float
    sensitivity: float              # counts per m/s at sensitivity_freq
    sensitivity_freq: float
    transfer: str = "LAPLACE (RADIANS/SECOND)"


@dataclass
class Record:
    """One released channel: samples at t0 + k dt (epoch seconds, UTC), NaN marks an outage. full_scale: the
    digitizer's full scale in the record's units (full_scale_counts for counts); None: no clip check."""
    net: str
    sta: str
    loc: str
    cha: str
    lat: float
    lon: float
    elevation: float
    t0: float
    dt: float
    data: np.ndarray
    response: Response
    dip: float = -90.0
    azimuth: float = 0.0
    extra: dict = field(default_factory=dict)
    full_scale: float | None = None

    @property
    def id(self) -> str:
        return f"{self.net}.{self.sta}.{self.loc}.{self.cha}"


def cut_released(rec: Record, t_release: float) -> np.ndarray:
    """The samples at or before t_release."""
    n = int(np.floor((t_release - rec.t0) / rec.dt + 1e-9)) + 1
    return np.asarray(rec.data)[: max(0, min(n, len(rec.data)))]


def _runs(x: np.ndarray) -> list[tuple[int, int]]:
    ok = np.isfinite(x) if x.dtype.kind == "f" else np.ones(x.size, bool)
    d = np.diff(np.concatenate([[0], ok.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist(), strict=True))


def write_inputs(records: list[Record], t_release: float, job_dir: Path) -> dict:
    """miniSEED and StationXML of the released records -> job_dir; returns the counts written."""
    require_obspy()
    from obspy import Stream, Trace, UTCDateTime
    from obspy.core.inventory import Channel, Inventory, Network, PolesZerosResponseStage, Site, Station
    from obspy.core.inventory.response import InstrumentSensitivity
    from obspy.core.inventory.response import Response as OResponse

    job_dir.mkdir(parents=True, exist_ok=True)
    st = Stream()
    nets: dict[str, dict[str, list]] = {}
    n_samples = 0
    for rec in sorted(records, key=lambda r: r.id):
        x = cut_released(rec, t_release)
        for a, b in _runs(x):
            seg = x[a:b]
            if seg.dtype.kind == "f":
                seg = seg.astype(np.float64)
            else:
                seg = seg.astype(np.int32)
            tr = Trace(data=np.ascontiguousarray(seg))
            tr.stats.network, tr.stats.station, tr.stats.location, tr.stats.channel = rec.net, rec.sta, rec.loc, rec.cha
            tr.stats.starttime = UTCDateTime(rec.t0 + a * rec.dt)
            tr.stats.delta = rec.dt
            st.append(tr)
            n_samples += b - a
        r = rec.response
        pz = PolesZerosResponseStage(
            stage_sequence_number=1, stage_gain=r.sensitivity, stage_gain_frequency=r.sensitivity_freq,
            input_units="M/S", output_units="COUNTS", pz_transfer_function_type=r.transfer,
            normalization_frequency=r.normalization_freq, zeros=list(r.zeros), poles=list(r.poles),
            normalization_factor=r.normalization)
        resp = OResponse(instrument_sensitivity=InstrumentSensitivity(
            value=r.sensitivity, frequency=r.sensitivity_freq, input_units="M/S", output_units="COUNTS"),
            response_stages=[pz])
        ch = Channel(code=rec.cha, location_code=rec.loc, latitude=rec.lat, longitude=rec.lon,
                     elevation=rec.elevation, depth=0.0, azimuth=rec.azimuth, dip=rec.dip,
                     sample_rate=1.0 / rec.dt, response=resp)
        nets.setdefault(rec.net, {}).setdefault(rec.sta, []).append((rec, ch))
    inv = Inventory(networks=[], source="seismic desk W-phase tool")
    for net in sorted(nets):
        stations = []
        for sta in sorted(nets[net]):
            rec0 = nets[net][sta][0][0]
            stations.append(Station(code=sta, latitude=rec0.lat, longitude=rec0.lon, elevation=rec0.elevation,
                                    site=Site(name=sta), channels=[c for _, c in nets[net][sta]]))
        inv.networks.append(Network(code=net, stations=stations))
    for tr in st:
        enc = "FLOAT64" if tr.data.dtype == np.float64 else "STEIM2"
        tr.stats.mseed = {"encoding": enc}
    st.write(str(job_dir / "waveforms.mseed"), format="MSEED", reclen=4096)
    inv.write(str(job_dir / "inventory.xml"), format="STATIONXML")
    return {"n_records": len(records), "n_traces": len(st), "n_samples": n_samples}


def w_window_end(rec: Record, hypocentre: dict, wp_tw_factor: float) -> float | None:
    """The end of a record's W-phase window as ga-wphase sets it: origin + first P (iasp91) + wp_tw_factor s per
    degree of epicentral distance. None where iasp91 has no P at that distance."""
    from .arrivals import distance_azimuth, travel_times

    dist, _, _ = distance_azimuth(float(hypocentre["latitude"]), float(hypocentre["longitude"]), rec.lat, rec.lon)
    tp = travel_times(dist, float(hypocentre["depth"]), ("P", "p", "Pn"))
    if not tp:
        return None
    return float(hypocentre["time"]) + min(tp.values()) + wp_tw_factor * dist


def split_ready(records: list[Record], hypocentre: dict, t_release: float,
                wp_tw_factor: float = DEFAULTS["wp_tw_factor"]) -> tuple[list[Record], list[Record], list[float]]:
    """(ready, waiting, ends): a record is ready when its samples released by ``t_release`` reach the end of its
    W-phase window (``w_window_end``: origin + first P + wp_tw_factor s per degree, from the caller's hypocentre and
    origin time only). ga-wphase cuts each window at that end, so a record that stops short of it would enter the fit
    truncated, and early fits read low. ``ends``: the window ends of every record that has one (iasp91 has a P),
    sorted."""
    ready, waiting, ends = [], [], []
    for rec in records:
        end = w_window_end(rec, hypocentre, wp_tw_factor)
        x = cut_released(rec, t_release)
        last = rec.t0 + (len(x) - 1) * rec.dt if len(x) else -np.inf
        if end is not None:
            ends.append(end)
        (ready if end is not None and last >= end else waiting).append(rec)
    return ready, waiting, sorted(ends)


def screen_clipped(records: list[Record], hypocentre: dict, t_release: float,
                   wp_tw_factor: float = DEFAULTS["wp_tw_factor"]) -> tuple[list[Record], list[str]]:
    """(the records to invert, the lines for those left out): a record with a clipped sample between its start and
    the end of its W-phase window (or its last released sample, if earlier) is left out."""
    keep, out = [], []
    for rec in sorted(records, key=lambda r: r.id):
        if rec.full_scale is None:
            keep.append(rec)
            continue
        x = cut_released(rec, t_release)
        t_end = w_window_end(rec, hypocentre, wp_tw_factor)
        if t_end is not None:
            x = x[: max(0, int(np.floor((t_end - rec.t0) / rec.dt + 1e-9)) + 1)]
        nc = n_clipped(x, rec.full_scale)
        if nc:
            out.append(not_used(rec.id, clipped_reason(nc)))
        else:
            keep.append(rec)
    return keep, out


def make_job(records: list[Record], hypocentre: dict, t_release: float, job_dir, gf_h5: str, *,
             n_workers: int = 8, **overrides) -> Path:
    """Write a job: the released records, their metadata and job.json. hypocentre: {latitude, longitude, depth (km),
    time (epoch s)}, the caller's own location. Clipped records are left out (``screen_clipped``) and listed in
    job.json's ``not_used``. Returns job.json's path."""
    job_dir = Path(job_dir)
    params = dict(DEFAULTS)
    for k, v in overrides.items():
        if k not in DEFAULTS:
            raise KeyError(f"unknown ga-wphase parameter {k}")
        params[k] = v
    used, left_out = screen_clipped(records, hypocentre, t_release, float(params["wp_tw_factor"]))
    if used:
        counts = write_inputs(used, t_release, job_dir)
    else:
        job_dir.mkdir(parents=True, exist_ok=True)
        counts = {"n_records": 0, "n_traces": 0, "n_samples": 0}
    job = {"tool": WPHASE_TOOL_VERSION, "ga_wphase_commit": GA_WPHASE_COMMIT,
           "event": {"id": hypocentre.get("id", "event"), "latitude": float(hypocentre["latitude"]),
                     "longitude": float(hypocentre["longitude"]), "depth": float(hypocentre["depth"]),
                     "time": float(hypocentre["time"])},
           "t_release": float(t_release), "waveforms": "waveforms.mseed", "inventory": "inventory.xml",
           "greens_functions": str(gf_h5), "n_workers": int(n_workers), "params": params, "inputs": counts,
           "not_used": left_out}
    p = job_dir / "job.json"
    p.write_text(json.dumps(job, indent=1, sort_keys=True) + "\n")
    return p


def _scrub(obj, paths: dict[str, str]):
    """Every string in obj with the job's local paths replaced by placeholders, so that an error or warning shows
    nothing of where the job ran."""
    if isinstance(obj, str):
        for k, v in paths.items():
            obj = obj.replace(k, v)
        return obj
    if isinstance(obj, list):
        return [_scrub(x, paths) for x in obj]
    if isinstance(obj, dict):
        return {k: _scrub(v, paths) for k, v in obj.items()}
    return obj


def run_job(job_json, python: str, timeout_s: float = 900.0) -> dict:
    """Run ga-wphase on a job in a separate process (``python -I wphase_runner.py job.json``); returns summarise().
    The job's directory and Green's-function path appear as ``<job>`` and ``<greens-functions>`` in what it
    returns (errors, warnings, the runner's stderr)."""
    job_json = Path(job_json).resolve()
    job = json.loads(job_json.read_text())
    gf = job.get("greens_functions", "")
    paths = {k: v for k, v in ((str(gf), "<greens-functions>"), (str(job_json.parent), "<job>")) if k}
    left_out = list(job.get("not_used") or [])
    if (job.get("inputs") or {}).get("n_records", 1) == 0:
        return {"ok": False, "error": "no channels left to invert", "warnings": [], "not_used": left_out}
    # A fixed system PATH and no stdin: obspy's import runs `git rev-parse` (its version lookup), and a git wrapper
    # earlier on the caller's PATH that waits (on stdin, a lock, a prompt) held the runner until the timeout.
    env = {"PATH": RUNNER_PATH, "HOME": str(job_json.parent),
           "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "MPLBACKEND": "Agg"}
    try:
        cp = subprocess.run([python, "-I", str(RUNNER), str(job_json)], cwd=job_json.parent, env=env,
                            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        # the exception's text names the interpreter, the runner and the job's paths: none of it is returned
        return {"ok": False, "error": TIMEOUT_ERROR, "not_used": left_out}
    (job_json.parent / "runner.log").write_text(cp.stdout + "\n--- stderr ---\n" + cp.stderr)
    res = job_json.parent / "result.json"
    if cp.returncode != 0 or not res.exists():
        return _scrub({"ok": False, "error": f"runner exit {cp.returncode}", "stderr_tail": cp.stderr[-2000:],
                       "not_used": left_out}, paths)
    return _scrub({**summarise(json.loads(res.read_text())), "not_used": left_out}, paths)


# How long one run takes, as quantiles (0, 5, ..., 100 %) of ga-wphase's own run time, from the runner's first imports
# to its result, measured on 192 runs of this runner (4 ga-wphase workers each, 8 runs at a time on 64 cores; 85
# stations given, 15-81 channels used; data to 1,200 s or 7,200 s after the origin). Writing the job's files is not
# included.
RUN_TIME_QUANTILES_S = (5.42, 7.61, 8.29, 8.88, 9.22, 9.74, 10.13, 10.6, 10.9, 11.11, 11.47, 11.77, 12.21, 12.58,
                        12.86, 13.19, 13.52, 13.84, 14.15, 14.54, 16.36)
RUN_TIME_VERSION = "v3wp-time-1"


def processing_time_s(session_key: bytes | str, call_index: int) -> float:
    """Seconds of desk time that the ``call_index``-th W-phase run of a session takes: a draw from
    RUN_TIME_QUANTILES_S (linear between quantiles, 0.1 s steps) by HMAC-SHA256 of the call index under
    ``session_key``.

    A fixed function of the key and the index only: the same session and call give the same time on every replay,
    and nothing about the data, the stations or the source enters it. The key must be private to the session (at
    least 16 bytes, never published): with a key that could be guessed from published data, the times of a session
    could be matched against candidate keys."""
    import hashlib
    import hmac

    key = session_key.encode() if isinstance(session_key, str) else bytes(session_key)
    if len(key) < 16:
        raise ValueError("session_key must be at least 16 bytes")
    if isinstance(call_index, bool) or not isinstance(call_index, int) or call_index < 0:
        raise ValueError("call_index must be a non-negative integer")
    msg = f"{RUN_TIME_VERSION}|wphase|{call_index}".encode()
    u = int.from_bytes(hmac.new(key, msg, hashlib.sha256).digest()[:8], "big") / 2.0 ** 64
    q = RUN_TIME_QUANTILES_S
    x = u * (len(q) - 1)
    i = min(int(x), len(q) - 2)
    return round(q[i] + (q[i + 1] - q[i]) * (x - i), 1)


def mw_from_tensor(m: list[float]) -> float:
    """Mw from a moment tensor [Mrr, Mtt, Mpp, Mrt, Mrp, Mtp] (N m): M0 = sqrt(sum M_ij^2 / 2)."""
    rr, tt, pp, rt, rp, tp = m
    m0 = np.sqrt(0.5 * (rr * rr + tt * tt + pp * pp + 2 * (rt * rt + rp * rp + tp * tp)))
    return float((np.log10(m0) - 9.1) / 1.5)


def summarise(result: dict) -> dict:
    """The summary of ga-wphase's JSON result returned to the caller."""
    out: dict = {"ok": result.get("Error") is None and result.get("MomentTensor") is not None,
                 "error": result.get("Error"), "warnings": list(result.get("Warnings") or [])}
    ol1 = result.get("OL1")
    if ol1:
        out["preliminary_mw"] = ol1.get("magnitude")
        out["preliminary_nstations"] = ol1.get("nstations")
    for lev in ("OL2", "OL3"):
        o = result.get(lev)
        if o:
            out[lev.lower()] = {"moment_tensor": [o[k] for k in ("Mrr", "Mtt", "Mpp", "Mrt", "Mrp", "Mtp")],
                                "m0": o.get("m0"), "mw": o.get("magnitude"), "misfit": o.get("misfit"),
                                "depth": o.get("depth"), "time_delay": o.get("time_delay"),
                                "n_channels": len(o.get("used_traces") or []),
                                "used_traces": list(o.get("used_traces") or [])}
            if lev == "OL3":
                out["ol3"]["centroid"] = list(o.get("centroid"))
    mt = result.get("MomentTensor")
    if mt:
        out["mww"] = mt.get("drmag")
        out["magnitude_type"] = mt.get("drmagt")
        out["centroid"] = {"latitude": mt.get("drlat"), "longitude": mt.get("drlon"), "depth": mt.get("drdepth")}
        out["nodal_planes"] = [[mt.get("str1"), mt.get("dip1"), mt.get("rake1")],
                               [mt.get("str2"), mt.get("dip2"), mt.get("rake2")]]
        out["double_couple"] = mt.get("dc")
    q = result.get("QualityParams")
    if q:
        out["quality"] = dict(q)
    return out
