"""The seismic desk as a session serves it: an episode's published records (``seismic/`` in its event folder,
format ``tsunamisim-seismic/3``, or the earlier builds' formats 2 and 1), each sample released at the time its
station's stream delivers it, and the four analysis tools run on what is released at the desk's current time.

What the session needs besides the event folder is the release schedule (``world.release_of``: per station and band
the packet span, the delay and the packet phase; it is measured from the origin, so it is never published) and a
private key for the W-phase run times. Nothing else of the episode's private draws is read.

Rules (each has a test in tests/test_v3_seis_desk.py):

- **Release.** A sample is served, picked, integrated or inverted only once ``world.stream_release`` says its packet
  has arrived; until then the trace ends before it. The released part only grows with time, so a result computed at
  one time is reproduced at any later time from the same samples.
- **The caller's hypocentre.** ``predicted_arrivals`` (``tools.arrivals.call``), ``mwp`` (the distance and the S
  window) and ``wphase`` (the inversion's starting location and time) use only the latitude, longitude, depth and,
  for ``wphase``, the origin time the caller gives. A call without them is refused; nothing is filled in.
- **W-phase time.** A ``wphase`` run takes ``tools.wphase.processing_time_s(key, n)`` seconds of desk time for the
  session's n-th run, under the session's private key; every other tool takes the fixed time in ``COSTS_S``. A
  ``wphase`` call answered "too early" (below) runs no inversion: it takes ``WPHASE_EARLY_S`` and is not counted.
- **W-phase windows** (v3-desk-6). ``wphase`` inverts only the stations whose whole W-phase window has been
  released: P (iasp91) to P + 15 s per degree, from the hypocentre and origin time the caller gives
  (``tools.wphase.split_ready``), as the published method waits for its windows. With fewer than
  ``WPHASE_MIN_READY`` such stations it runs nothing and says it is too early, how many stations are ready and
  when, at that hypocentre, enough windows close (``enough_windows_utc``, before data delays). Every reply gives
  ``stations_given`` and ``stations_ready``.
- **Station list.** Every station of the desk's fixed set is listed in the file's order whatever the source; a band
  with no record is listed as having no data.
- **Dark channels** (v3-desk-5). The channels the episode does not model (``dark``: the hidden fields' channels with
  ``modelled`` false, the stations nearest the source and those beyond the stores' reach) are served exactly as a
  band with no record: left out of the station's entry, its ``latency_s`` the remaining bands' (none if no band
  remains), no trace. So every tool skips or refuses them in the words it uses for a real outage, and nothing
  tells the two apart. The publish step strips the same traces from the files (scripts/hub_seismic.py
  ``strip_channels``), so the published folder and the desk agree. The desk opens either folder with the same
  hidden fields and serves the same: a dark band the folder's station no longer lists counts as already stripped,
  and a dark channel whose data the folder still holds is hidden. A dark channel of a station the folder does not
  list, or with a band that is not one of ``BANDS``, is refused.
- **Full scale** (v3-desk-4). In format 3 every band names its digitizer's full scale (``full_scale_counts``); a
  folder without it is refused. The station list and the seismograms show it, and ``mwp`` and ``wphase`` receive
  each channel's full scale, so they leave out clipped channels (``tools.clip``: |counts| at 0.98 of full scale or
  more) and list them under ``not_used``. Formats 1 and 2 have no full scale and no clip check.

- **The shown clock** (``shift_s``; v3-desk-2). Every time the desk shows or reads is on the shown clock: the
  files' (internal) times plus the episode's origin offset (``tsunamisim_v2.present.origin_offset_s``, whole seconds,
  the alarm's offset after the internal origin), so samples, releases, picks and W-phase times agree with the
  alarm's origin as the presenter shows it. The shift is whole seconds, so the samples stay on whole seconds (0.2 s
  in the P band) of the shown clock. Each trace is then cropped to whole 10 minutes of the shown clock (its first
  whole 10 minutes at or after its first sample, its last at or before its end), so neither end sits on the files'
  10-minute grid, which would show the offset. With ``shift_s`` 0 and records on whole 10 minutes (the generator's)
  nothing is cropped. ``call`` takes the session's internal time; it reports it as ``now_utc`` for the presenter
  to put on its displayed clock, and passes the shown time to the tools. The tool methods themselves take the shown
  time.

The presenter moves dates by whole days as it does for every other tool; whole days keep the 10-minute grid.
"""

from __future__ import annotations

import json
import math
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from tsunamisim_core import data as D

from . import realnoise as RN
from .tools import TOOL_DESCRIPTIONS
from .tools import arrivals as AR
from .tools import mwp as MWP
from .tools import picker as PK
from .tools import wphase as WP

DESK_VERSION = "v3-desk-6"                   # 6: wphase inverts finished W windows only; 5: unmodelled channels
#                                              served as no data (dark); 4: the full scale
#                                              passed to mwp and wphase (clip checks); 3: full scale shown; 2: the shown
#                                              clock (shift_s), the crop
WPHASE_KEY_TAG = "v3-desk-4"                 # the W-phase run times' key tag: kept at 4 so that v3-desk-5's run times
#                                              are v3-desk-4's on every episode
FORMAT = "tsunamisim-seismic/3"              # scripts/hub_seismic.py: 3 full_scale_counts; 2 per-trace fixed
FORMATS = (FORMAT, "tsunamisim-seismic/2", "tsunamisim-seismic/1")  # predictors; 1 pilot builds
ORDERS = (1, 2, 3, 4)
BANDS = {"w": 1.0, "p": 0.2}                 # sampling interval (s) per band
GAP = np.int32(-2_147_483_648)
COSTS_S = {"list_seismic_stations": 0, "get_seismogram": 30, "predicted_arrivals": 10, "pick_p": 10, "mwp": 30}
WPHASE = "wphase"                            # its cost is the run's own (``processing_time_s``)
TOOLS = ("list_seismic_stations", "get_seismogram", "predicted_arrivals", "pick_p", "mwp", WPHASE)
MAX_POINTS = 600                             # get_seismogram: samples shown as they are up to this many, else bins
MAX_MINUTES = 60
DEFAULT_MINUTES = 10
SHOW_ALIGN_S = 600.0                         # shown traces start and end on whole 10 minutes of the shown clock
WPHASE_TIMEOUT_S = 1800.0
WPHASE_MIN_READY = 10                        # finished windows needed for a run: ga-wphase's MINIMUM_FITTING_CHANNELS
#                                              (10 well-fitting channels; the desk inverts verticals only)
WPHASE_EARLY_S = 10                          # desk time of a reply that it is too early (no inversion is run)
TOO_EARLY = ("Too early for a W-phase solution: {r} of {g} stations have their whole W-phase window (P to P + 15 s "
             "per degree of distance, from your hypocentre and origin time); the inversion needs at least {n}.")


def stream_release(span_s: float, delay_s: float, phase_s: float, t: np.ndarray) -> np.ndarray:
    """``world.stream_release`` (one law for the generator, the likelihood and the desk): when each sample at t (s
    from the origin) is released, s from the origin."""
    from . import world
    return world.stream_release(RN.StreamLatency(span_s, delay_s, phase_s), t)


def decode(z: np.ndarray, ptr=None, order=None) -> np.ndarray:
    """The format's int32 samples from their stored byte planes (``scripts/hub_seismic.py``'s ``encode``): per
    trace (``ptr``) ``order`` running sums of the zigzagged residuals; without ``order`` (format 1) one running sum
    over every trace."""
    z = np.asarray(z, dtype=np.uint8)
    if z.size % 4:
        raise ValueError("encoded samples: the length is not a multiple of 4")
    zz = z.reshape(4, -1).T.copy().view("<u4").reshape(-1)
    d = (zz >> np.uint32(1)) ^ (np.uint32(0) - (zz & np.uint32(1)))
    if order is None:
        return np.cumsum(d, dtype=np.uint32).view(np.int32)
    ptr = np.array([0, d.size], np.int64) if ptr is None else np.asarray(ptr, np.int64)
    order = np.asarray(order)
    if len(order) != len(ptr) - 1 or ptr[0] != 0 or ptr[-1] != d.size or np.any(np.diff(ptr) < 0):
        raise ValueError("the trace pointers or orders do not fit the samples")
    if not np.isin(order, ORDERS).all():
        raise ValueError(f"a predictor order outside {ORDERS}")
    out = np.empty_like(d)
    for k in range(len(order)):
        r = d[ptr[k]:ptr[k + 1]]
        for _ in range(int(order[k])):
            r = np.cumsum(r, dtype=np.uint32)
        out[ptr[k]:ptr[k + 1]] = r
    return out.view(np.int32)


def read_band(d: Path, band: str) -> dict[str, tuple[float, np.ndarray]]:
    """{channel id: (epoch of the first sample, float counts, NaN in gaps)}."""
    with np.load(Path(d) / f"{band}.npz", allow_pickle=False) as f:
        ids, t0, ptr = [str(i) for i in f["ids"]], f["t0"], np.asarray(f["ptr"], np.int64)
        x = decode(f["z"], ptr, f["order"] if "order" in f.files else None)
    if len(ptr) != len(ids) + 1 or ptr[-1] != x.size:
        raise ValueError(f"{band}.npz: the trace pointers do not fit the samples")
    out = {}
    for k, i in enumerate(ids):
        seg = x[ptr[k]:ptr[k + 1]]
        v = seg.astype(np.float64)
        v[seg == GAP] = np.nan
        out[i] = (float(t0[k]), v)
    return out


@dataclass
class Trace:
    sid: str
    band: str
    cid: str                 # network.station.channel
    t0: float                # epoch of the first sample
    dt: float
    x: np.ndarray            # counts, NaN = gap
    rel: np.ndarray          # epoch each sample is released
    entry: dict              # the station's published band entry (channel, units, sensitivity, response, ...)

    def n_released(self, now: float) -> int:
        return int(np.searchsorted(self.rel, now + 1e-9, side="right"))

    def times(self, n: int | None = None) -> np.ndarray:
        return self.t0 + self.dt * np.arange(self.x.size if n is None else n)


def iso_ms(t: float) -> str:
    """UTC ISO time to the millisecond (P-band samples are 0.2 s apart)."""
    ms = round(float(t) * 1000.0)
    return datetime.fromtimestamp(ms // 1000, tz=UTC).strftime("%Y-%m-%dT%H:%M:%S") + f".{ms % 1000:03d}Z"


def _epoch(v, name: str) -> float:
    if not isinstance(v, str):
        raise ValueError(f"{name} must be a UTC time (YYYY-MM-DDTHH:MM:SSZ)")  # noqa: TRY004 (the session reports ValueError)
    try:
        return float(D.iso_to_epoch(v))
    except (ValueError, TypeError) as e:
        raise ValueError(f"{name} must be a UTC time (YYYY-MM-DDTHH:MM:SSZ)") from e


def _num(v, name: str, lo: float, hi: float, default=None) -> float:
    if v is None and default is not None:
        return float(default)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise ValueError(f"{name} must be a number between {lo:g} and {hi:g}")
    if not lo <= float(v) <= hi:
        raise ValueError(f"{name} must be a number between {lo:g} and {hi:g}")
    return float(v)


def _r(x, n: int = 3):
    return None if x is None or not math.isfinite(float(x)) else round(float(x), n)


def _hypocentre(args: dict, name: str) -> tuple[float, float, float]:
    """The caller's (lat, lon, depth_km), checked as ``tools.arrivals.check_hypocentre`` checks them; the refusal
    names the tool called."""
    try:
        return AR.check_hypocentre(args.get("lat"), args.get("lon"), args.get("depth_km"))
    except AR.HypocentreError as e:
        raise AR.HypocentreError(str(e).replace("predicted_arrivals", name)) from None


def wp_response(entry: dict) -> WP.Response:
    """ga-wphase's response of a published band entry: its poles and zeros (velocity input), A0 at the sensitivity
    frequency from the poles and zeros, and the overall sensitivity."""
    r = entry.get("response")
    if not r:
        raise ValueError("no response")
    sc = 2.0 * math.pi if str(r.get("transfer", "")).upper().startswith("LAPLACE (HERTZ)") else 1.0
    poles = [complex(a, b) for a, b in r["poles"]]
    zeros = [complex(a, b) for a, b in r["zeros"]]
    f = float(r["sensitivity_freq"])
    s = 2j * math.pi * f / sc
    h = np.prod([s - z for z in zeros]) / np.prod([s - p for p in poles]) if poles else np.prod([s - z for z in zeros])
    a0 = 1.0 / abs(h) if abs(h) > 0 else 1.0
    return WP.Response(poles=poles, zeros=zeros, normalization=float(a0), normalization_freq=f,
                       sensitivity=float(entry["sensitivity"]), sensitivity_freq=f,
                       transfer=str(r.get("transfer", "LAPLACE (RADIANS/SECOND)")))


def served_station(entry: dict, dark: set, release: dict) -> dict:
    """A station's entry as the desk serves it: ``entry`` (stations.json's) with the ``dark`` bands left out and, if
    any is, ``latency_s`` recomputed as the generator writes it for the bands left (``world.write_files``: the
    smallest stream delay, to 0.1 s), absent when none is left. With nothing dark, ``entry`` itself."""
    if not dark:
        return entry
    out = {k: v for k, v in entry.items() if k != "latency_s"}
    out["bands"] = {b: e for b, e in entry["bands"].items() if b not in dark}
    if out["bands"]:
        out["latency_s"] = round(min(release[entry["id"]][b][1] for b in out["bands"]), 1)
    return out


def dark_channels(fields: dict) -> set[tuple[str, str]]:
    """The (station, band) channels of an episode's hidden fields that the episode does not model: no row of any
    scenario carries signal there (the stations nearest the source and those beyond the stores' reach)."""
    if "channels" not in fields:
        raise ValueError("the fields list no channels, so the unmodelled ones cannot be left out")
    return {(c["id"], c["band"]) for c in fields["channels"] if not c["modelled"]}


def crop_to_grid(t0: float, dt: float, n: int, align: float = SHOW_ALIGN_S) -> tuple[int, int, float]:
    """[i0, i1) and the new first time: the samples t0 + i dt (n of them, the record ending at t0 + n dt) from the
    first whole ``align`` at or after t0 to the last at or before the end; (0, 0, t0) if none."""
    eps = 1e-6
    a = math.ceil(t0 / align - eps) * align
    b = math.floor((t0 + n * dt) / align + eps) * align
    i0, i1 = round((a - t0) / dt), round((b - t0) / dt)
    if i1 <= i0:
        return 0, 0, t0
    return i0, min(i1, n), t0 + i0 * dt


class SeismicDesk:
    """One episode's seismic desk. ``origin``: the internal origin (epoch), which the release schedule is measured
    from; ``release``: {station: {band: [span_s, delay_s, phase_s]}}; ``session_key``: the private key of the W-phase
    run times (16 bytes or more); ``shift_s``: the shown clock's offset (whole seconds, 0-599; the presenter's
    origin offset); ``dark``: the (station, band) channels served as no data (each a listed station's, with a band of
    ``BANDS``; the band may be missing from the station's entry already, as in the published folder).
    ``wphase_run``: (records, hypocentre, t_release) -> ga-wphase's summary; None runs
    ``tools.wphase`` (job files under ``work_dir``, the Green's functions ``gf_h5``, ``python`` the runner's
    interpreter). ``wphase_min_ready``: the finished W windows a run needs (default ``WPHASE_MIN_READY``)."""

    def __init__(self, seismic_dir, origin: float, release: dict, session_key: bytes | str, *, shift_s: int = 0,
                 dark=(), wphase_run=None, gf_h5: str | None = None, python: str | None = None,
                 work_dir: str | None = None, wphase_min_ready: int | None = None):
        d = Path(seismic_dir)
        meta = json.loads((d / "stations.json").read_text())
        if meta.get("format") not in FORMATS:
            raise ValueError(f"stations.json: format {meta.get('format')!r}, not one of {FORMATS}")
        key = session_key.encode() if isinstance(session_key, str) else bytes(session_key)
        if len(key) < 16:
            raise ValueError("session_key must be at least 16 bytes")
        self._key = key
        if isinstance(shift_s, bool) or not isinstance(shift_s, int) or not 0 <= shift_s < SHOW_ALIGN_S:
            raise ValueError("shift_s must be whole seconds in [0, 600)")
        self.shift_s = int(shift_s)
        self.origin = float(origin)
        self.format = meta["format"]
        listed = {s["id"]: s for s in meta["stations"]}
        dark = set(dark)
        for sid, band in sorted(dark, key=repr):
            if not isinstance(sid, str) or not isinstance(band, str) or band not in BANDS:
                raise ValueError(f"dark channel {sid!r} {band!r}: not a station id and a band")
            if sid not in listed:
                raise ValueError(f"dark channel {sid} {band}: not a listed station")
            # a listed station without the band: already stripped (the published folder), served the same way
        self.stations = [served_station(s, {b for (i, b) in dark if i == s["id"]}, release) for s in meta["stations"]]
        if self.format == FORMAT:
            for s in self.stations:
                for band, e in s["bands"].items():
                    fs = e.get("full_scale_counts")
                    if isinstance(fs, bool) or not isinstance(fs, int) or fs <= 0:
                        raise ValueError(f"stations.json: {s['id']} {band}: format 3 needs an integer "
                                         "full_scale_counts")
        self.coords = {s["id"]: (float(s["lat"]), float(s["lon"])) for s in self.stations}
        self.traces: dict[tuple[str, str], Trace] = {}
        for band, dt in BANDS.items():
            for cid, (t0, x) in read_band(d, band).items():
                sid = cid.rsplit(".", 1)[0]
                st = listed.get(sid)
                if st is None or band not in st["bands"]:
                    raise ValueError(f"{band}.npz: {cid} is not a listed station's {band} channel")
                if (sid, band) in dark:
                    continue
                span, delay, phase = release[sid][band]
                t = (t0 - self.origin) + dt * np.arange(x.size)
                rel = self.origin + stream_release(span, delay, phase, t)
                if np.any(np.diff(rel) < 0):
                    raise ValueError(f"{cid}: samples must be released in time order")
                i0, i1, t0s = crop_to_grid(float(t0) + self.shift_s, dt, x.size)       # on the shown clock
                if i1 <= i0:
                    continue
                self.traces[(sid, band)] = Trace(sid, band, cid, t0s, dt, x[i0:i1], rel[i0:i1] + self.shift_s,
                                                 st["bands"][band])
        self.n_wphase = 0
        self._wphase_ran = False
        if wphase_min_ready is None:
            wphase_min_ready = WPHASE_MIN_READY
        if isinstance(wphase_min_ready, bool) or not isinstance(wphase_min_ready, int) or wphase_min_ready < 1:
            raise ValueError("wphase_min_ready must be a whole number of stations, 1 or more")
        self._min_ready = int(wphase_min_ready)
        self._wphase_run = wphase_run
        self._gf, self._python, self._work = gf_h5, python, work_dir

    # ------------------------------------------------------------ helpers

    def _station(self, sid) -> dict:
        if not isinstance(sid, str) or sid not in self.coords:
            raise ValueError(f"station {sid!r} is not on the station list (list_seismic_stations)")
        return next(s for s in self.stations if s["id"] == sid)

    def _trace(self, sid, band: str) -> Trace:
        self._station(sid)
        tr = self.traces.get((sid, band))
        if tr is None:
            raise ValueError(f"no {band.upper()}-band data from {sid}")
        return tr

    def released(self, tr: Trace, now: float) -> tuple[np.ndarray, int]:
        n = tr.n_released(now)
        return tr.x[:n], n

    def full_scale(self, tr: Trace) -> float | None:
        """The channel's full scale in counts (format 3, always there: checked when the folder is read); None for
        the earlier formats, which have none."""
        if self.format != FORMAT:
            return None
        return float(tr.entry["full_scale_counts"])

    # ------------------------------------------------------------ the tools

    def call(self, name: str, now: float, args: dict) -> tuple[dict, float]:
        """Run one tool at the session's internal time ``now`` (epoch; the tool sees now + shift_s): (its output,
        the desk time it takes in s). ValueError for a refused call (nothing is charged for it by the session)."""
        if name not in TOOLS:
            raise ValueError(f"no request named {name!r}")
        if not isinstance(args, dict):
            raise ValueError("arguments must be a JSON object")  # noqa: TRY004 (the session reports ValueError)
        shown = float(now) + self.shift_s
        if name == WPHASE:
            self._wphase_ran = False
            out = self.wphase(shown, args)
            if self._wphase_ran:
                cost = WP.processing_time_s(self._key, self.n_wphase)
                self.n_wphase += 1
            else:
                cost = float(WPHASE_EARLY_S)
        else:
            out, cost = getattr(self, name)(shown, args), float(COSTS_S[name])
        if "now_utc" in out:
            out["now_utc"] = iso_ms(now)                 # the session's time: the presenter shows it on its clock
        return out, cost

    def list_seismic_stations(self, now: float, args: dict) -> dict:
        rows = []
        for s in self.stations:
            bands = {}
            for band, dt in BANDS.items():
                e = s["bands"].get(band)
                tr = self.traces.get((s["id"], band))
                if e is None or tr is None:
                    bands[band] = {"data": False}
                    continue
                _x, n = self.released(tr, now)
                bands[band] = {"data": True, "channel": e["channel"], "units": "counts", "input_units": e["units"],
                               "sensitivity": e["sensitivity"], "sample_interval_s": dt,
                               "last_sample_utc": iso_ms(tr.times(n)[-1]) if n else None}
                if "lowpass_hz" in e:
                    bands[band]["use_below_hz"] = e["lowpass_hz"]
                if "full_scale_counts" in e:
                    bands[band]["full_scale_counts"] = e["full_scale_counts"]
            rows.append({"station": s["id"], "lat": s["lat"], "lon": s["lon"], "latency_s": s.get("latency_s"),
                         "bands": bands})
        return {"now_utc": iso_ms(now), "stations": rows}

    def get_seismogram(self, now: float, args: dict) -> dict:
        band = args.get("band", "p")
        if band not in BANDS:
            raise ValueError("band must be 'w' or 'p'")
        tr = self._trace(args.get("station"), band)
        minutes = _num(args.get("minutes"), "minutes", 1, MAX_MINUTES, DEFAULT_MINUTES)
        x, n = self.released(tr, now)
        t = tr.times(n)
        keep = t > now - 60.0 * minutes
        x, t = x[keep], t[keep]
        out = {"now_utc": iso_ms(now), "station": tr.sid, "channel": tr.entry["channel"], "band": band,
               "units": "counts", "sensitivity": tr.entry["sensitivity"], "sample_interval_s": tr.dt}
        if "full_scale_counts" in tr.entry:
            out["full_scale_counts"] = tr.entry["full_scale_counts"]
        if x.size == 0:
            return {**out, "samples": [], "note": "no samples received in this window"}
        out["start_utc"] = iso_ms(t[0])
        out["last_sample_utc"] = iso_ms(t[-1])
        if x.size <= MAX_POINTS:
            out["samples"] = [None if not np.isfinite(v) else int(v) for v in x]
            return out
        k = math.ceil(x.size / MAX_POINTS)
        m = (x.size // k) * k
        b = x[x.size - m:].reshape(-1, k)
        fin = np.isfinite(b)
        lo = np.where(fin, b, np.inf).min(axis=1)
        hi = np.where(fin, b, -np.inf).max(axis=1)
        out["start_utc"] = iso_ms(t[x.size - m])
        out["step_s"] = k * tr.dt
        out["min"] = [int(v) if np.isfinite(v) else None for v in lo]
        out["max"] = [int(v) if np.isfinite(v) else None for v in hi]
        return out

    def predicted_arrivals(self, now: float, args: dict) -> dict:
        try:
            res = AR.call(args, self.coords)
        except ImportError as e:
            raise ValueError("predicted_arrivals is unavailable") from e
        return {"model": AR.MODEL, "arrivals": {sid: {"distance_deg": _r(v["distance_deg"]),
                                                      "azimuth": _r(v["azimuth"], 1),
                                                      "back_azimuth": _r(v["back_azimuth"], 1),
                                                      "times_s": {k: _r(x, 2) for k, x in v["times"].items()}}
                                                for sid, v in res.items()}}

    def pick_p(self, now: float, args: dict) -> dict:
        tr = self._trace(args.get("station"), "p")
        a = _epoch(args.get("search_from_utc"), "search_from_utc")
        b = _epoch(args.get("search_to_utc"), "search_to_utc")
        if not b > a or b - a > 3600.0:
            raise ValueError("the search window must end after it starts and span at most 60 minutes")
        thr = _num(args.get("threshold"), "threshold", 2, 50, PK.THRESHOLD)
        x, n = self.released(tr, now)
        pk = PK.pick_p(x, tr.t0, tr.dt, (a, b), threshold=thr) if n else None
        out = {"now_utc": iso_ms(now), "station": tr.sid, "channel": tr.entry["channel"], "threshold": thr}
        if pk is None:
            return {**out, "pick": None, "note": "no onset reached the threshold in the window"}
        return {**out, "pick": {"onset_utc": iso_ms(pk.time), "trigger_utc": iso_ms(pk.trigger_time),
                                "peak_ratio": _r(pk.peak_ratio, 2), "snr": _r(pk.snr, 2)}}

    def mwp(self, now: float, args: dict) -> dict:
        la, lo, de = _hypocentre(args, "mwp")
        picks = args.get("picks")
        if not isinstance(picks, dict) or not picks:
            raise ValueError("picks must map station ids to P onset times (UTC)")
        rows, ok, names = [], [], []
        for sid in sorted(picks):
            tr = self._trace(sid, "p")
            tp = _epoch(picks[sid], f"picks[{sid}]")
            try:
                dist, _az, _baz = AR.distance_azimuth(la, lo, *self.coords[sid])
                tt = AR.travel_times(dist, de, ("P", "p", "S", "s"))
            except ImportError as e:
                raise ValueError("mwp is unavailable") from e
            p_tt = tt.get("P", tt.get("p"))
            s_tt = tt.get("S", tt.get("s"))
            ts = tp + (s_tt - p_tt) if (p_tt is not None and s_tt is not None) else None
            x, _n = self.released(tr, now)
            sens = float(tr.entry["sensitivity"])
            if str(tr.entry.get("units", "m/s")).lower() != "m/s":
                st = MWP.StationMwp(False, "the channel does not record velocity", None, None, None, None, None)
            else:
                fs = self.full_scale(tr)
                st = MWP.station_mwp(x / sens, tr.t0, tr.dt, tp, ts, dist,
                                     full_scale=None if fs is None else fs / sens)
            ok.append(st)
            names.append(f"{sid} {tr.entry['channel']}")
            rows.append({"station": sid, "distance_deg": _r(dist), "ok": st.ok, "reason": st.reason or None,
                         "mwp": _r(st.mwp, 2), "snr": _r(st.snr, 2),
                         "window_utc": [iso_ms(st.window[0]), iso_ms(st.window[1])] if st.window else None})
        net = MWP.network_mwp(ok, channels=names)
        return {"now_utc": iso_ms(now), "stations": rows,
                "network": {"n": net["n"], "mwp": _r(net["mwp"], 2), "mwp_mean": _r(net["mwp_mean"], 2),
                            "sd": _r(net["sd"], 2)},
                "not_used": net["not_used"]}

    def wphase(self, now: float, args: dict) -> dict:
        la, lo, de = _hypocentre(args, "wphase")
        t_origin = _epoch(args.get("origin_utc"), "origin_utc")
        ids = args.get("stations")
        if ids is None:
            ids = [s["id"] for s in self.stations]
        if not isinstance(ids, list) or not ids or not all(isinstance(x, str) for x in ids):
            raise ValueError("stations must be a non-empty list of station ids")
        recs = []
        for sid in ids:
            st = self._station(sid)
            tr = self.traces.get((sid, "w"))
            if tr is None:
                continue
            x, n = self.released(tr, now)
            if n == 0 or "response" not in tr.entry:
                continue
            net, sta = sid.split(".", 1)
            recs.append(WP.Record(net=net, sta=sta, loc=tr.entry.get("location", ""), cha=tr.entry["channel"],
                                  lat=float(st["lat"]), lon=float(st["lon"]),
                                  elevation=float(st.get("elevation_m") or 0.0), t0=tr.t0, dt=tr.dt, data=x,
                                  response=wp_response(tr.entry),
                                  dip=-90.0 if float(tr.entry["response"].get("polarity", 1.0)) > 0 else 90.0,
                                  full_scale=self.full_scale(tr)))
        if not recs:
            raise ValueError("no W-band data received from these stations")
        hyp = {"latitude": la, "longitude": lo, "depth": de, "time": t_origin}
        ready, _waiting, ends = WP.split_ready(recs, hyp, now)      # the caller's hypocentre and time only
        base = {"now_utc": iso_ms(now), "stations_given": len(recs), "stations_ready": len(ready)}
        if len(ready) < self._min_ready:
            out = {**base, "ok": False, "error": TOO_EARLY.format(r=len(ready), g=len(recs), n=self._min_ready)}
            if len(ends) >= self._min_ready:
                out["enough_windows_utc"] = iso_ms(ends[self._min_ready - 1])
            else:
                out["error"] += (f" Only {len(ends)} of these stations are within reach of P from that hypocentre.")
            return out
        self._wphase_ran = True
        res = self._wphase_run(ready, hyp, now) if self._wphase_run else self._run_wphase(ready, hyp, now)
        return {**base, **res}

    def _run_wphase(self, recs, hyp: dict, now: float) -> dict:
        if not (self._gf and self._python):
            raise ValueError("wphase is unavailable")
        with tempfile.TemporaryDirectory(dir=self._work) as tmp:
            job = WP.make_job(recs, {"id": "event", **hyp}, now, Path(tmp), self._gf)
            return WP.run_job(job, self._python, timeout_s=WPHASE_TIMEOUT_S)


def session_key(secret: bytes, episode_id: str) -> bytes:
    """The private key of an episode's W-phase run times: HMAC-SHA256 of the episode id under the operator's secret
    (16 bytes or more, never published, never derived from anything published)."""
    import hashlib
    import hmac

    secret = bytes(secret)
    if len(secret) < 16:
        raise ValueError("the desk's secret must be at least 16 bytes")
    return hmac.new(secret, f"{WPHASE_KEY_TAG}|wphase|{episode_id}".encode(), hashlib.sha256).digest()


def open_desk(seismic_dir, fields_path, origin: float, secret: bytes, episode_id: str, *, shift_s: int,
              **wphase) -> SeismicDesk:
    """An episode's desk from its event folder's ``seismic/``, its hidden fields (``<season>/seismic/<id>.json``,
    of which only the release schedule and which channels are modelled are read; the others are served as no
    data), the operator's secret and the shown clock's offset (``shift_s``:
    the presenter's ``origin_offset_s`` for the episode). ``wphase``: SeismicDesk's W-phase options (gf_h5, python,
    work_dir or wphase_run)."""
    fields = json.loads(Path(fields_path).read_text())
    if fields.get("episode_id") != episode_id:
        raise ValueError(f"{fields_path}: another episode's fields")
    return SeismicDesk(seismic_dir, origin, fields["release"], session_key(secret, episode_id), shift_s=shift_s,
                       dark=dark_channels(fields), **wphase)


def tool_specs(costs: dict | None = None) -> list[dict]:
    """The desk's tools in OpenAI format: the published texts (``tools.TOOL_DESCRIPTIONS``) for the four analysis
    tools, after the time a request takes; ``wphase``'s time is its run's own."""
    from tsunamisim_core.prompt import takes

    c = {**COSTS_S, **(costs or {})}

    def t(name: str) -> str:
        return f"Takes {takes(c[name])}. "

    hyp = {"lat": {"type": "number", "description": "Your hypocentre's latitude (degrees)."},
           "lon": {"type": "number", "description": "Your hypocentre's longitude (degrees)."},
           "depth_km": {"type": "number", "description": "Your hypocentre's depth (km)."}}
    station = {"type": "string", "description": "A station id from list_seismic_stations (network.station)."}
    ids = {"type": "array", "items": {"type": "string"}, "description": "Station ids from list_seismic_stations."}

    def fn(name, desc, props, required):
        return {"type": "function", "function": {"name": name, "description": desc,
                                                 "parameters": {"type": "object", "properties": props,
                                                                "required": required}}}

    return [
        fn("list_seismic_stations",
           f"{t('list_seismic_stations')}Every broadband station of the desk: id, coordinates, typical data delay, and "
           "per band (w: long-period vertical at 1 sample/s; p: vertical at 5 samples/s) its channel, sensitivity "
           "(counts per input unit) and the time of the last sample received, or no data.",
           {}, []),
        fn("get_seismogram",
           f"{t('get_seismogram')}The samples (counts) received from one station's band over the last `minutes` (1 to "
           f"60, default {DEFAULT_MINUTES}). Up to {MAX_POINTS} samples are shown as they are; a longer window is "
           "shown as the minimum and maximum of each step. Use the long-period channel below 10 mHz only.",
           {"station": station, "band": {"type": "string", "enum": ["w", "p"], "description": "w or p (default p)."},
            "minutes": {"type": "number", "description": "Window length in minutes (1 to 60)."}},
           ["station"]),
        fn("predicted_arrivals", t("predicted_arrivals") + TOOL_DESCRIPTIONS["predicted_arrivals"],
           {**hyp, "stations": ids}, ["lat", "lon", "depth_km", "stations"]),
        fn("pick_p", t("pick_p") + TOOL_DESCRIPTIONS["pick_p"],
           {"station": station,
            "search_from_utc": {"type": "string", "description": "Start of the search window (UTC)."},
            "search_to_utc": {"type": "string", "description": "End of the search window (UTC), at most 60 min on."},
            "threshold": {"type": "number", "description": "STA/LTA trigger level (default 6)."}},
           ["station", "search_from_utc", "search_to_utc"]),
        fn("mwp", t("mwp") + TOOL_DESCRIPTIONS["mwp"],
           {"picks": {"type": "object", "additionalProperties": {"type": "string"},
                      "description": "P onset time (UTC) per station id."}, **hyp},
           ["picks", "lat", "lon", "depth_km"]),
        fn(WPHASE, TOOL_DESCRIPTIONS[WPHASE],
           {**hyp, "origin_utc": {"type": "string", "description": "Your origin time (UTC)."},
            "stations": {**ids, "description": "Station ids (default: every station with W-band data)."}},
           ["lat", "lon", "depth_km", "origin_utc"]),
    ]
