"""The seismic desk inside a season's episodes: V3 M8 joined to V2's generator and oracle (docs/v3/
seismic_likelihood.md, "Integration").

The season generator (scripts/v2_generate_season.py, a season with ``seismic`` inputs) calls ``draw_episode`` once
per episode, after the gauges and DARTs and on its own random streams, and writes:

- the agent's records, ``root/events/<id>/seismic/``, in the published format (``scripts/hub_seismic.py``,
  ``tsunamisim-seismic/2``), the only seismic files in the event folder: every station of the fixed set
  (``data/v3/seismic/stations_v1.json``) whatever the zone, each band's channel the real day has, int32 counts;
  the real record before a hidden switch 10-60 minutes before the origin (2a B, ``config.SWITCH_S``), the AR
  model's continuation from the switch on, and the row's synthetic at the stations the stores model for the zone
  (5-90 degrees from every unit source; elsewhere the record is noise only). Both bands are continuous over the
  whole record (2b A), which starts at the last whole 10 minutes at or before switch - FIT_S (so the noise model's
  fit window is shown) and ends at the last whole 10 minutes at or before origin + the records' length, the same
  rule for every band, station and zone (``shown_window``);
- the hidden fields, ``<season>/seismic/<id>.json``: the real day and the origin's second in it, the switch, the
  event error, the release schedule (span, delay, packet phase per station and band: ``stream_release``), each
  channel's noise model, A, tau and shape, the channels left out, and the truth row's rupture onsets.

A channel is left out of both the records and the hidden fields' channels when its record before the switch is too
short for a model (``dropped``) or when it is quiet (``quiet``, option B: ``noise.quiet_reason`` with
``config.QUIET_SD_COUNTS``: a flat record in the fit window, or an innovation sd below 3 counts). The quiet rule reads
only the record before the switch and its model. A quiet channel's draws are still made, so the other channels'
records are the ones they would be without the rule; ``read_channels`` applies the same rule to the records it reads
and refuses a quiet one.

The oracle reads the records as written, the release schedule, the switch and the stored noise models
(``read_channels``) and builds ``SeismicTerm`` over the catalogue's rows with the catalogue's rupture timing
(``catalogue_timing``), the day's instrument-filtered responses and ``config``'s laws: the same numbers as the
generator, so the joined oracle stays exact.

The synthesis per channel follows the likelihood bench's real-days episode (scripts/v3_seis_lik_bench.py
``episode_real``, the configuration G6-G8 ran) with the switch and the continuous P band added (world-3), so its
draws are no longer the bench's."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import multiprocessing as mp
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import config
from . import instrument as I
from . import lik as LK
from . import noise as N
from . import realnoise as RN
from . import store as S
from . import synth as Y

WORLD_VERSION = "v3seis-world-7"       # 7: rupture speeds x 1.13, the same draws (data/v3/seismic/kinematic_v3w7.json;
                                       # the generator refuses a timing file drawn from other kinematics); 6: real full scales, clipped records, loud channels left out, noise drawn one
                                       # normal per sample (option B, b2); 5: quiet channels left out (option B,
                                       # noise.quiet_reason); 4: the P responses
                                       # past the store's end padded, not shifted (pz3); 3: the hidden switch, the P
                                       # band continuous (2a B, 2b A)
FORMAT = "tsunamisim-seismic/3"            # scripts/hub_seismic.py (3: full_scale_counts per band; 2: per-trace
                                           # fixed predictors)
BAND_OF = {"lh": "w", "pw": "p"}           # store key -> band in the files
KEY_OF = {v: k for k, v in BAND_OF.items()}
BAND_DT = {"w": 1.0, "p": 0.2}
MU = 4e10
HORIZON_S = 7200
SHOW_ALIGN_S = 600.0                       # the records start and end on a whole 10 minutes of the data clock
NPRE_S = N.FIT_S + config.SWITCH_S[1] + SHOW_ALIGN_S     # the generator's record before the origin
U_MIN_S = int(NPRE_S) - 3600               # the origin's earliest second in a real day (its arrays start 1 h before)
ZONE_DEG = (5.05, 89.95)
GAP = np.iinfo(np.int32).min
INT_MAX = np.iinfo(np.int32).max
FIELDS_DIR = "seismic"                     # <season>/seismic/<id>.json


# ============================================================================ stations


def load_station_set(path) -> list[Y.Station]:
    """The fixed station set (data/v3/seismic/stations_v1.json), sorted by id."""
    st = json.loads(Path(path).read_text())["stations"]
    return [Y.Station(x["id"], float(x["lat"]), float(x["lon"])) for x in sorted(st, key=lambda x: x["id"])]


def zone_stations(basis, stations: list[Y.Station], lo: float = ZONE_DEG[0], hi: float = ZONE_DEG[1]) -> list[int]:
    """Indices of the stations within [lo, hi] degrees of every unit source of the zone: the stations the stores
    model for it."""
    plat = np.array([u.lat for u in basis.sources])
    plon = np.array([u.lon for u in basis.sources])
    keep = []
    for i, st in enumerate(stations):
        d = S.geometry(plat, plon, st.lat, st.lon)[0]
        if d.min() >= lo and d.max() <= hi:
            keep.append(i)
    return keep


# ============================================================================ real days


class RealDays:
    """The real days cut to the station set (scripts/v3_seis_realdays.py): per day and band a memory-mapped int32
    array [station, sample] from t0 = D - 1 h, the day's channel per station and band with its response key."""

    def __init__(self, root):
        self.root = Path(root)
        self.index_sha256 = hashlib.sha256((self.root / "index.json").read_bytes()).hexdigest()
        ix = json.loads((self.root / "index.json").read_text())
        self.ids, self.days, self.t0, self.fs = ix["stations"], ix["days"], ix["t0"], ix["fs"]
        self.chan = ix["channels"]
        self.row = {sid: k for k, sid in enumerate(self.ids)}
        self.resp = json.loads((self.root / "responses.json").read_text())
        self._mm: dict = {}

    def array(self, day: str, band: str) -> np.ndarray:
        if (day, band) not in self._mm:
            self._mm[(day, band)] = np.load(self.root / f"{day}_{band}.npy", mmap_mode="r")
        return self._mm[(day, band)]

    def channel(self, day: str, sid: str, band: str) -> list | None:
        """[loc, cha, response key] of the station's channel in the band that day, or None."""
        return self.chan[day].get(sid, {}).get(band)

    def rid(self, day: str, sid: str, band: str) -> str | None:
        c = self.channel(day, sid, band)
        return c[2] if c else None


# ============================================================================ responses (cached, built once)

_G: dict = {}


def _build_one(args):
    key, s, path = args
    gf, basis, stations, hi, comps = _G[key]
    if not os.path.exists(path):
        R1 = Y.build_responses(gf, basis, [stations[s]], MU, hi=hi, comps=comps)
        a = R1.data[0]
        if R1.hi < hi:              # the store ends before hi (the P band's 2b A): zeros from its end, so that the file
            a = np.concatenate([a, np.zeros((*a.shape[:-1], hi - R1.hi), a.dtype)], axis=-1)    # ends at hi
        np.save(path + ".tmp.npy", a)
        os.replace(path + ".tmp.npy", path)
    return path


def responses_cached(key: str, gf: S.GFStore, basis, stations: list[Y.Station], hi: int, comps: tuple, cache,
                     workers: int = 1, build: bool = False) -> Y.Responses:
    """The unit responses of every unit source at ``stations`` on ``gf``'s lattice up to ``hi``, one memory-mapped
    file per station (cache/{key}_{sid}.npy, the bench's layout). Missing files are built only with ``build``: a
    generator or oracle worker never builds (``seisprep`` does, once)."""
    paths = [str(Path(cache) / f"{key}_{st.sid}.npy") for st in stations]
    missing = [i for i, p in enumerate(paths) if not os.path.exists(p)]
    if missing:
        if not build:
            raise SystemExit(f"seismic responses missing in {cache} ({len(missing)} of {key}): run the generator's "
                             "seisprep first")
        _G[key] = (gf, basis, stations, hi, comps)
        with mp.get_context("fork").Pool(max(1, workers)) as pool:
            pool.map(_build_one, [(key, s, paths[s]) for s in missing], chunksize=1)
    data = [np.load(p, mmap_mode="r") for p in paths]
    lo = np.array([hi - d.shape[-1] for d in data], np.int64)     # every file ends at hi (``_build_one``)
    if np.any(lo < 0):
        raise SystemExit(f"{key}: a cached response is longer than the lattice up to hi = {hi}")
    return Y.Responses(store=key, dt=gf.dt, t0=gf.t0, comps=tuple(comps), stations=list(stations),
                       patches=np.arange(basis.n), lo=lo, hi=hi, first=np.zeros((basis.n, len(stations)), np.int64),
                       data=data, meta={"key": key})


def end_taper(n_taper: int, n_zero: int) -> np.ndarray:
    """The responses' end (2b A): a raised cosine from 1 to 0 over n_taper samples, then n_zero zeros."""
    x = (np.arange(n_taper) + 1.0) / n_taper
    return np.r_[0.5 + 0.5 * np.cos(np.pi * x), np.zeros(n_zero)]


def _instr_one(args):
    src, dst, resp, fs, taper = args
    if not os.path.exists(dst):
        sos = I.digital_sos(I.Response.from_json(resp), fs)
        out = I.apply(sos, np.load(src, mmap_mode="r"), axis=-1)
        if taper is not None:                  # the last samples to exactly zero (lik._zero_tail relies on it)
            w = end_taper(*taper)
            if out.shape[-1] < w.size:
                raise SystemExit(f"{dst}: responses shorter than their end taper")
            out[..., out.shape[-1] - w.size:] *= w
        out = out.astype(np.float32)
        np.save(dst + ".tmp.npy", out)
        os.replace(dst + ".tmp.npy", dst)
    return dst


def instrument_cached(key: str, R: Y.Responses, rd: RealDays, cache, workers: int = 1,
                      build: bool = False, taper: tuple[int, int] | None = None) -> dict:
    """Every (station, response) the stations of R use over the real days: R's unit responses filtered by the
    channel's response (``instrument``), cached as {R.store}_{sid}_{rid}.npy, with ``taper`` (n_taper, n_zero) the
    filtered responses' last samples tapered to exactly zero (``end_taper``). Returns {(s, rid): array}."""
    band = BAND_OF[key]
    need = sorted({(s, r) for d in rd.days for s, st in enumerate(R.stations) if (r := rd.rid(d, st.sid, band))})
    jobs = []
    for s, r in need:
        if abs(rd.resp[r]["fs"] * R.dt - 1.0) > 1e-9:
            raise SystemExit(f"{r}: response rate {rd.resp[r]['fs']} is not the band's 1/{R.dt}")
        jobs.append((str(Path(cache) / f"{R.store}_{R.stations[s].sid}.npy"),
                     str(Path(cache) / f"{R.store}_{R.stations[s].sid}_{r}.npy"), rd.resp[r], 1.0 / R.dt, taper))
    missing = [j for j in jobs if not os.path.exists(j[1])]
    if missing:
        if not build:
            raise SystemExit(f"instrument responses missing in {cache} ({len(missing)} of {key}): run seisprep")
        with mp.get_context("fork").Pool(max(1, workers)) as pool:
            pool.map(_instr_one, missing, chunksize=1)
    return {sr: np.load(j[1], mmap_mode="r") for sr, j in zip(need, jobs, strict=True)}


def day_responses(Rs: dict, F: dict, rd: RealDays, day: str) -> tuple[dict, dict]:
    """The episode's responses: per band, the modelled stations with a channel that day, each with its response's
    filtered unit responses. Returns ({key: Responses}, {key: [index into the modelled stations]})."""
    out, sidx = {}, {}
    for key, R in Rs.items():
        sel = [(s, rd.rid(day, st.sid, BAND_OF[key])) for s, st in enumerate(R.stations)]
        sel = [(s, r) for s, r in sel if r is not None]
        ii = [s for s, _ in sel]
        out[key] = dataclasses.replace(R, stations=[R.stations[s] for s in ii], lo=np.asarray(R.lo)[ii],
                                       first=np.asarray(R.first)[:, ii], data=[F[key][sr] for sr in sel],
                                       meta={**R.meta, "day": day})
        sidx[key] = ii
    return out, sidx


# ============================================================================ the setup


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


INPUT_KEYS = ("wstore", "ptimes", "pstore", "stations", "latency", "realdays", "cache", "timing", "fullscale")
HASHED = ("ptimes", "stations", "latency", "timing", "fullscale")   # small files: hashed into the season's inputs


@dataclass
class Setup:
    """Everything the generator and the oracle share about the seismic desk, loaded once per process."""
    zone: str
    stations: list                  # the fixed set (every zone's), sorted by id
    modelled: list                  # indices into stations: the zone's (5-90 degrees from every unit source)
    Rs: dict                        # key -> Responses at the modelled stations (raw unit responses)
    F: dict                         # key -> {(modelled index, response key): filtered responses}
    rd: RealDays
    latency: dict                   # networks -> band -> {"pairs": ...}
    merr: dict
    event: LK.EventError
    timing: Y.RowTiming | None
    inputs: dict
    meta: dict = field(default_factory=dict)
    fullscale: dict = field(default_factory=dict)  # day -> station -> band -> [full scale counts, assumed, loc, cha]

    def fs_of(self, day: str, sid: str, band: str) -> tuple[float, bool]:
        """(full scale in counts, assumed) of the station's channel in the band that day (``read_fullscale``)."""
        try:
            e = self.fullscale[day][sid][band]
        except KeyError:
            raise SystemExit(f"seismic: no full scale for {sid} {band} on {day} (the fullscale input)") from None
        ch = self.rd.channel(day, sid, band)
        if ch is None or [e[2], e[3]] != [ch[0], ch[1]]:
            raise SystemExit(f"seismic: the full scale of {sid} {band} on {day} is another channel's")
        return float(e[0]), bool(e[1])

    def describe(self) -> dict:
        return {"version": WORLD_VERSION, "config": config.describe(), "stations": len(self.stations),
                "fullscale_assumed": sum(bool(b[1]) for d in self.fullscale.values() for st in d.values()
                                         for b in st.values()),
                "modelled": len(self.modelled), "realdays_index_sha256": self.rd.index_sha256,
                "instrument": I.INSTRUMENT_VERSION, "noise": N.NOISE_VERSION, "synth": Y.SYNTH_VERSION}


def keys_of(zone: str) -> dict:
    """The response caches' keys (the bench's for the W band: low-passed at 10 mHz, Z only; the P store's Z with
    its end taper on 0 .. config.P_RESP_S, 2b A)."""
    # pz3: the responses padded with zeros to P_RESP_S past the P store's end (pz2 files ended at the store's end and
    # were read as ending at P_RESP_S: every P response 620.8 s late)
    return {"lh": f"{zone}_lh_zp{round(config.W_LOWPASS_HZ * 1e4)}_Z", "pw": f"{zone}_pz3"}


def p_taper(dt: float) -> tuple[int, int]:
    """(n_taper, n_zero) of the P band's responses' end (``end_taper``)."""
    return round(config.RESP_TAPER_S / dt), round(config.RESP_ZERO_S / dt)


def load_setup(inp: dict, zone: str, basis, workers: int = 1, build: bool = False, timing: bool = True) -> Setup:
    """The seismic desk for one zone from a season's ``seismic`` inputs (``INPUT_KEYS``)."""
    missing = [k for k in INPUT_KEYS if k not in inp and not (k == "timing" and not timing)]
    if missing:
        raise SystemExit(f"seismic inputs missing: {missing}")
    pt = json.loads(Path(inp["ptimes"]).read_text())
    gf = config.w_store(inp["wstore"], np.asarray(pt["tp_s"]))
    gp = config.p_store(inp["pstore"])
    stations = load_station_set(inp["stations"])
    mod = zone_stations(basis, stations)
    zst = [stations[i] for i in mod]
    Path(inp["cache"]).mkdir(parents=True, exist_ok=True)
    keys = keys_of(zone)
    Rs = {"lh": responses_cached(keys["lh"], gf, basis, zst, HORIZON_S, ("Z",), inp["cache"], workers, build)}
    n_p = round(config.P_RESP_S / gp.dt)
    if n_p <= gp.n_t + sum(p_taper(gp.dt)):
        raise SystemExit("config.P_RESP_S must leave room after the P store's end for the responses' end taper")
    Rs["pw"] = responses_cached(keys["pw"], gp, basis, zst, n_p, ("Z",), inp["cache"], workers, build)
    rd = RealDays(inp["realdays"])
    F = {key: instrument_cached(key, R, rd, inp["cache"], workers, build,
                                taper=p_taper(R.dt) if key == "pw" else None) for key, R in Rs.items()}
    lat = json.loads(Path(inp["latency"]).read_text())["networks"]
    tm = read_timing(inp["timing"]) if timing and inp.get("timing") else None
    return Setup(zone=zone, stations=stations, modelled=mod, Rs=Rs, F=F, rd=rd, latency=lat,
                 merr=config.model_error(), event=config.EVENT_ERROR, timing=tm, inputs=dict(inp),
                 fullscale=read_fullscale(inp["fullscale"]))


FULLSCALE_FORMAT = "v3seis-fullscale-1"


def read_fullscale(path) -> dict:
    """The full scales of the real days' channels (scripts/v3_seis_fullscale.py, from the tools stream's full-scale
    table: the digitizer's range in counts, 2^23, 2^25 or a Centaur's 8,000,000; ``assumed`` where the digitizer is
    not identified or the channel has no row, and then 2^23): {day: {station: {band: [counts, assumed, loc, cha,
    status]}}}."""
    d = json.loads(Path(path).read_text())
    if d.get("format") != FULLSCALE_FORMAT:
        raise SystemExit(f"{path}: not a {FULLSCALE_FORMAT} file")
    for day in d["days"].values():
        for st in day.values():
            for e in st.values():
                if not (float(e[0]) == round(float(e[0])) and 0 < float(e[0]) < INT_MAX):
                    raise SystemExit(f"{path}: a full scale that is not a whole count inside int32: {e[0]}")
    return d["days"]


# ============================================================================ the catalogue's rupture timing

TIMING_VERSION = "v3seis-timing-1"


def catalogue_timing(cat, params: dict, basis, kin_params: dict, cat_seed: int, n_check: int | None = None) -> dict:
    """The rupture timing of every row of a V2 catalogue (``oracle.Catalogue``): each row's prior scenario redrawn
    from the catalogue's seed and index (``prior.Prior.scenario``; its units and slip must equal the row's), its
    kinematics drawn as the kinematic prior draws them (``kinematic.draw``, stream PCG64([seed, index, 2]), from
    ``kin_params``' kinematic block) and its unit onsets (``kinematic.unit_onsets_s``) on the onset lattice, in the
    row's CSR order. Returns the arrays of the timing file (``write_timing``)."""
    from tsunamisim_v2 import kinematic, prior

    pr = prior.Prior(params, basis)
    ip = np.asarray(cat.indptr, np.int64)
    on = np.zeros(int(ip[-1]))
    rise = np.zeros(cat.n)
    v_r = np.zeros(cat.n)
    v_sh = np.zeros(cat.n)
    for i in range(cat.n if n_check is None else min(cat.n, n_check)):
        sc = pr.scenario(int(cat_seed), int(cat.index[i]))
        u, s = cat.scenario_slip(i)
        su = np.asarray(sc.units, np.int64)
        ss = np.asarray(sc.slip_m, np.float64)
        oa, ob = np.argsort(su, kind="stable"), np.argsort(u, kind="stable")
        if not (np.array_equal(su[oa], np.asarray(u)[ob]) and np.allclose(ss[oa], np.asarray(s)[ob], rtol=0,
                                                                           atol=1e-9)):
            raise SystemExit(f"catalogue row {i}: the prior's redraw differs from the row (another prior or seed)")
        kin = kinematic.draw(kin_params, int(cat_seed), int(cat.index[i]), sc.m0_nm)
        if kin is None:
            raise SystemExit("the kinematic parameters do not enable kinematics")
        o = kinematic.unit_onsets_s(basis, sc, kin)                 # in the scenario's unit order
        pos = {int(x): k for k, x in enumerate(sc.units)}
        on[ip[i]:ip[i + 1]] = np.floor(o[[pos[int(x)] for x in u]] / Y.ONSET_DT_S + 0.5) * Y.ONSET_DT_S
        rise[i], v_r[i], v_sh[i] = kin.rise_s, kin.v_r_km_s, kin.v_shallow_km_s
    return {"onset_s": on, "rise_s": rise, "v_r_km_s": v_r, "v_shallow_km_s": v_sh}


def write_timing(path, arrays: dict, meta: dict) -> str:
    """The timing file: the arrays and a JSON meta (catalogue digest, kinematic block's sha256, versions)."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **arrays, meta=np.frombuffer(json.dumps({"version": TIMING_VERSION, **meta}).encode(), np.uint8))
    os.replace(tmp, path)
    return sha256_file(path)


def read_timing(path) -> Y.RowTiming:
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(z["meta"].tobytes().decode())
        return Y.RowTiming(onset_s=np.asarray(z["onset_s"], np.float64), rise_s=np.asarray(z["rise_s"], np.float64),
                           meta=meta)


def row_timing_of(timing: Y.RowTiming, cat, row: int) -> tuple[np.ndarray, float]:
    """(onsets per unit in the row's CSR order, rise time) of catalogue row ``row``."""
    a, b = int(cat.indptr[row]), int(cat.indptr[row + 1])
    return np.asarray(timing.onset_s[a:b], np.float64), float(timing.rise_s[row])


# ============================================================================ the generator


def stream_release(lat: RN.StreamLatency, t: np.ndarray) -> np.ndarray:
    """When each sample (time t, s from the origin) is released: the end of its packet plus the delay (the packet
    phase taken from the origin)."""
    return lat.delay_s + lat.phase_s + (np.floor((t - lat.phase_s) / lat.span_s) + 1.0) * lat.span_s


@dataclass
class Drawn:
    """One channel as the generator drew it."""
    sid: str
    key: str                        # store key (lh, pw)
    s: int                          # index in the day's Responses (modelled), or -1
    first: int                      # sample index of y[0] (from the origin, negative)
    y: np.ndarray                   # float64, NaN = no sample
    lat: RN.StreamLatency
    model: dict
    A: float = 1.0
    tau_s: float = 0.0
    shape: list = field(default_factory=list)
    k_switch: int = 0               # index in y of the switch (the first sample the noise model draws)
    fs: float = 0.0                 # full scale (counts) and whether it is assumed; clipped samples after the switch
    fs_assumed: bool = False
    n_clip: int = 0

    @property
    def dt(self) -> float:
        return BAND_DT[BAND_OF[self.key]]


def event_max_shift(setup: Setup) -> int:
    return max(setup.event.max_shift_s() if setup.event is not None and setup.event.on else 0,
               LK.EVENT_ERROR_C5.max_shift_s())


def npost_of(R: Y.Responses, me: LK.ModelError, emax: int) -> int:
    """The record's samples after the origin: the responses' end less the largest timing errors."""
    tmax = me.tau_max_s if me.sigma_tau_s > 0 else 0
    return R.hi - round((tmax + emax) / R.dt) - 1


def end_s(setup: Setup) -> int:
    """The records' length after the origin (s), the same for both bands, every station and zone: the W band's
    (its responses run to HORIZON_S; the P band's synthetic is zero after its responses, 2b A)."""
    R = setup.Rs["lh"]
    return int(npost_of(R, setup.merr["lh"], event_max_shift(setup)) * R.dt)


def synth_end(R: Y.Responses, onsets, rise: float) -> int:
    """The lattice sample from which a row's synthetic on R is exactly zero: its units' responses (zero from R.hi)
    delayed by their onsets, through the rise kernel."""
    return int(R.hi + int(np.max(Y.onset_lags(np.asarray(onsets, np.float64), R.dt), initial=0))
               + Y.kernels_of(np.array([float(rise)]), R.dt).shape[1])


def quiet_of(model: dict, pre: np.ndarray, rel_pre: np.ndarray, k_sw: int, dt: float) -> str | None:
    """Option B for one channel (``noise.quiet_reason`` with ``config.QUIET_SD_COUNTS``): the record before the
    switch and the model fitted on it, nothing else."""
    return N.quiet_reason(model, pre, rel_pre, k_sw, dt, config.QUIET_SD_COUNTS)


def loud_of(model: dict, pre: np.ndarray, rel_pre: np.ndarray, k_sw: int, dt: float, fs: float) -> str | None:
    """World 6's rule against noise near full scale (``noise.loud_reason`` with the clip margin and
    ``config.LOUD_SD``): the record before the switch, the model fitted on it and the published full scale only."""
    return N.loud_reason(model, pre, rel_pre, k_sw, dt, fs, LK.clip_margin(fs), config.LOUD_SD)


def draw_channels(setup: Setup, Rs_ep: dict, sidx: dict, units, slip, onsets, rise: float, day: str, u: int,
                  sw: int, rng: np.random.Generator, ev: tuple[float, int]) -> tuple[list[Drawn], list[str]]:
    """The modelled stations' channels of one episode (the bench's ``episode_real`` with the switch and the
    continuous P band): per band and station with a channel that day, the real record (the origin u s after the
    day's start), the stream latency, A, tau and shape, the AR model fitted on the real hour before the switch
    (``sw`` s before the origin) as released by the origin, its continuation from the switch over the real record's
    own gaps, plus exp(a) A x[k - tau - tau_e] from the origin. A channel whose released samples before the switch
    are too few for a model is left out; a quiet one (``quiet_of``) is drawn and then left out. Returns (channels,
    ids left out, quiet channels [{id, reason, sd}], loud channels [{id, reason, sd}]). World 6: the channel's real
    full scale (``Setup.fs_of``), the clip rule (``lik.record_clipped``), and a quiet or loud channel's noise draws
    made but nothing recorded (one standard normal per sample, as a kept channel's), so the other channels' records
    are those they would be without the rules."""
    ea, et = ev
    T_end = end_s(setup)
    # the W band's records end inside its responses; the P band's run past them, where its synthetic is computed to
    # the sample from which it is exactly zero (``synth_end``) and is zero after (``record(zero_after=True)``)
    xs = {k: Y.row_synthetic(R, units, slip, onsets, rise,
                             k_range=(0, synth_end(R, onsets, rise)) if k == "pw" else None)
          for k, R in Rs_ep.items()}
    out, dropped, quiet, loud = [], [], [], []
    for key, R in Rs_ep.items():
        band, me, dt = BAND_OF[key], setup.merr[key], R.dt
        arr = setup.rd.array(day, band)
        k_o = round((3600 + u) / dt)
        npre = round(NPRE_S / dt)
        npost = round(T_end / dt)
        k_sw = npre - round(sw / dt)
        t = np.arange(-npre, npost) * dt
        for j, st in enumerate(R.stations):
            raw = np.asarray(arr[setup.rd.row[st.sid], k_o - npre:k_o + npost])
            y_all = np.where(raw == GAP, np.nan, raw.astype(np.float64))
            lat = RN.draw_stream_latency(setup.latency[st.sid.split(".")[0]][band]["pairs"], rng.random(),
                                         rng.random())
            rel = stream_release(lat, t)
            A, tau = me.draw(rng)
            shape = me.draw_shape(rng)
            pre = y_all[:k_sw]
            try:
                model = N.fit_at_origin(pre, rel[:k_sw], k_sw, dt, method=config.NOISE_FIT)
            except ValueError:
                dropped.append(f"{st.sid}.{band}")
                continue
            present = np.isfinite(y_all[k_sw:])
            if shape:
                raise SystemExit("world 6: the shape term and clipped records are not built together")
            fs, fs_ass = setup.fs_of(day, st.sid, band)
            why_q = quiet_of(model, pre, rel[:k_sw], k_sw, dt)
            why_l = None if why_q is not None else loud_of(model, pre, rel[:k_sw], k_sw, dt, fs)
            if why_q is not None or why_l is not None:
                rng.standard_normal(present.size)          # the draws a kept channel's noise makes (keyed)
                (quiet if why_q is not None else loud).append(
                    {"id": f"{st.sid}.{band}", "reason": why_q or why_l, "sd": float(model["sigma"])})
                continue
            y, C = LK.record_clipped(xs[key][j, 0], A, ea, round((tau + et) / dt), model, pre, present, rng,
                                     LK.Clip(fs, float(model["mean"])), k_shift=npre - k_sw, zero_after=key == "pw")
            out.append(Drawn(sid=st.sid, key=key, s=j, first=-npre, y=y, lat=lat, model=model, A=float(A),
                             tau_s=float(tau), shape=[], k_switch=k_sw, fs=fs, fs_assumed=fs_ass,
                             n_clip=int(C.sum())))
    return out, dropped, quiet, loud


def draw_far(setup: Setup, day: str, u: int, sw: int, rng: np.random.Generator,
             ends: dict) -> tuple[list[Drawn], list[str], list[dict]]:
    """The stations the stores do not model for the zone: the same kind of record (the same switch), noise only, on
    their own stream, quiet and loud ones drawn and left out as in ``draw_channels``. ``ends``: per band the record's
    samples after the origin (the modelled stations')."""
    out, dropped, quiet, loud = [], [], [], []
    mod = set(setup.modelled)
    for key in ("lh", "pw"):
        band = BAND_OF[key]
        dt = BAND_DT[band]
        arr = setup.rd.array(day, band)
        k_o = round((3600 + u) / dt)
        npre = round(NPRE_S / dt)
        npost = ends[key]
        k_sw = npre - round(sw / dt)
        t = np.arange(-npre, npost) * dt
        for i, st in enumerate(setup.stations):
            if i in mod or setup.rd.channel(day, st.sid, band) is None:
                continue
            raw = np.asarray(arr[setup.rd.row[st.sid], k_o - npre:k_o + npost])
            y_all = np.where(raw == GAP, np.nan, raw.astype(np.float64))
            lat = RN.draw_stream_latency(setup.latency[st.sid.split(".")[0]][band]["pairs"], rng.random(),
                                         rng.random())
            rel = stream_release(lat, t)
            pre = y_all[:k_sw]
            try:
                model = N.fit_at_origin(pre, rel[:k_sw], k_sw, dt, method=config.NOISE_FIT)
            except ValueError:
                dropped.append(f"{st.sid}.{band}")
                continue
            present = np.isfinite(y_all[k_sw:])
            fs, fs_ass = setup.fs_of(day, st.sid, band)
            why_q = quiet_of(model, pre, rel[:k_sw], k_sw, dt)
            why_l = None if why_q is not None else loud_of(model, pre, rel[:k_sw], k_sw, dt, fs)
            if why_q is not None or why_l is not None:
                rng.standard_normal(present.size)
                (quiet if why_q is not None else loud).append(
                    {"id": f"{st.sid}.{band}", "reason": why_q or why_l, "sd": float(model["sigma"])})
                continue
            y, _ = LK.record_clipped(np.zeros(1), 1.0, 0.0, 0, model, pre, present, rng, LK.Clip(fs, float(model["mean"])),
                                     zero_after=True)
            out.append(Drawn(sid=st.sid, key=key, s=-1, first=-npre, y=y, lat=lat, model=model, k_switch=k_sw, fs=fs,
                             fs_assumed=fs_ass))
    return out, dropped, quiet, loud


def draw_episode(setup: Setup, units, slip, onsets, rise: float, day: str, rng: np.random.Generator,
                 erng: np.random.Generator, frng: np.random.Generator) -> dict:
    """One episode's seismic records: the origin's second in the real day (u) and the switch (sw s before the
    origin, uniform over the whole seconds of ``config.SWITCH_S``), both from ``rng``; the event error (from
    ``erng``), the modelled stations (``draw_channels``) and the others (``draw_far``, from ``frng``)."""
    if day not in setup.rd.days:
        raise SystemExit(f"seismic: no real noise for the day {day}")
    u = int(rng.integers(U_MIN_S, 86400))
    sw = int(rng.integers(config.SWITCH_S[0], config.SWITCH_S[1] + 1))
    ev = setup.event.draw(erng) if setup.event is not None and setup.event.on else (0.0, 0)
    Rs_ep, sidx = day_responses(setup.Rs, setup.F, setup.rd, day)
    chans, dropped, quiet, loud = draw_channels(setup, Rs_ep, sidx, units, slip, onsets, rise, day, u, sw, rng, ev)
    ends = {k: round(end_s(setup) / BAND_DT[BAND_OF[k]]) for k in ("lh", "pw")}
    far, dropped_far, quiet_far, loud_far = draw_far(setup, day, u, sw, frng, ends)
    return {"day": day, "u": u, "switch_s": sw, "event": ev, "channels": chans + far,
            "dropped": dropped + dropped_far, "quiet": quiet + quiet_far, "loud": loud + loud_far}


# ============================================================================ files


def to_counts(y: np.ndarray) -> np.ndarray:
    """int32 counts as the published format stores them (``GAP`` where there is no sample). Raises if a sample is
    outside int32 (the record would be clipped, which the oracle does not model)."""
    y = np.asarray(y, np.float64)
    fin = np.isfinite(y)
    r = np.rint(y[fin])
    if r.size and (r.max() > INT_MAX or r.min() <= GAP):
        raise ValueError(f"a record exceeds int32 counts ({r.min():.3g} .. {r.max():.3g})")
    out = np.full(y.size, GAP, np.int32)
    out[fin] = r.astype(np.int32)
    return out


def _band_entry(cha: str, resp: dict, band: str, fs: float) -> dict:
    """The published band entry of a channel: its code, units (the response's input), overall sensitivity, full scale
    in counts (format 3: the digitizer's range; a sample at +-full scale is clipped) and the real channel's response as
    its StationXML states it (poles, zeros, transfer, the sensitivity's frequency and the polarity), which the desk's
    W-phase inversion needs."""
    e = {"channel": cha, "units": str(resp.get("input_units", "m/s")).lower(),
         "sensitivity": float(resp["sensitivity"]), "full_scale_counts": round(fs),
         "response": {"poles": [[float(a), float(b)] for a, b in resp["poles"]],
                      "zeros": [[float(a), float(b)] for a, b in resp["zeros"]],
                      "transfer": str(resp["transfer"]), "sensitivity_freq": float(resp["sensitivity_freq"]),
                      "polarity": float(resp.get("polarity", 1.0))}}
    if band == "w":
        e["lowpass_hz"] = config.W_LOWPASS_HZ
    return e


def shown_window(origin: float, first: int, n: int, dt: float, sw: int) -> tuple[int, int]:
    """[i0, i1): the samples of a drawn record (y[0] at ``first`` dt from the origin, ``n`` samples) written to the
    files. The record starts at the last whole SHOW_ALIGN_S of the data clock at or before switch - FIT_S (the
    switch ``sw`` s before the origin, hidden; so the noise model's whole fit window is shown and the start says
    nothing about the origin to within the switch's 50 minutes) and ends at the last whole SHOW_ALIGN_S within the
    drawn record (the same length after the origin for every band, station and zone: the end says only that the
    origin is within SHOW_ALIGN_S of end - that length, which the alarm's origin time already says more sharply).
    The generator draws NPRE_S >= FIT_S + the largest switch + SHOW_ALIGN_S before the origin, so the start is
    always inside the drawn record."""
    start = np.floor((float(origin) - float(sw) - N.FIT_S) / SHOW_ALIGN_S) * SHOW_ALIGN_S
    end = np.floor((float(origin) + (first + n) * dt) / SHOW_ALIGN_S) * SHOW_ALIGN_S
    i0 = round((start - float(origin)) / dt) - first
    i1 = round((end - float(origin)) / dt) - first
    if i0 < 0 or i1 <= i0 or i1 > n:
        raise ValueError(f"shown_window: [{i0}, {i1}) outside the drawn record of {n} samples")
    return i0, i1


def release_of(ep: dict) -> dict:
    """{station: {band: [span_s, delay_s, phase_s]}}: when the episode's samples are released (``stream_release``;
    the packet phase is measured from the origin). Session-only: it goes in the hidden fields, never in the
    published event folder, so neither the drawn phases nor the origin they are measured from are published."""
    out: dict = {}
    for c in ep["channels"]:
        out.setdefault(c.sid, {})[BAND_OF[c.key]] = [c.lat.span_s, c.lat.delay_s, c.lat.phase_s]
    return out


def write_files(edir: Path, origin: float, ep: dict, setup: Setup, write_event) -> dict[str, str]:
    """The episode's agent records (``write_event``: scripts/hub_seismic.py's, the published format), the only
    seismic files in the event folder. Every station of the set is listed, in the same order for every zone; a
    station's band appears where the episode has a record for it. Returns {path relative to the data root:
    sha256}."""
    edir = Path(edir)
    day = ep["day"]
    by = {(c.sid, BAND_OF[c.key]): c for c in ep["channels"]}
    stations, traces = [], {"w": [], "p": []}
    release = release_of(ep)
    for st in setup.stations:
        bands = {}
        for band in ("w", "p"):
            c = by.get((st.sid, band))
            if c is None:
                continue
            _loc, cha, rid = setup.rd.channel(day, st.sid, band)
            bands[band] = _band_entry(cha, setup.rd.resp[rid], band, c.fs)
            i0, i1 = shown_window(origin, c.first, c.y.size, c.dt, ep["switch_s"])
            traces[band].append((f"{st.sid}.{cha}", float(origin) + (c.first + i0) * c.dt, to_counts(c.y[i0:i1])))
        entry = {"id": st.sid, "lat": st.lat, "lon": st.lon, "bands": bands}
        if st.sid in release:
            entry["latency_s"] = round(min(v[1] for v in release[st.sid].values()), 1)
        stations.append(entry)
    meta = {"noise_day": None, "stations": stations,
            "networks": sorted({s.sid.split(".")[0] for s in setup.stations})}
    sdir = edir / "seismic"
    write_event(sdir, meta, traces)
    root = edir.parent.parent
    return {p.relative_to(root).as_posix(): sha256_file(p) for p in sorted(sdir.iterdir())}


def hidden_fields(ep: dict, eid: str, units, onsets, rise: float, timing_sha256: str | None) -> dict:
    """The episode's hidden seismic fields (``<season>/seismic/<id>.json``): what the oracle and the session read (the
    noise models; the release schedule, ``release_of``) and the world's draws, which the agent never sees."""
    return {"episode_id": eid, "version": WORLD_VERSION, "config": config.CONFIG_VERSION, "day": ep["day"],
            "origin_s_in_day": ep["u"], "switch_s": ep["switch_s"],
            "event": {"log_a": ep["event"][0], "tau_s": ep["event"][1]},
            "release": release_of(ep),
            "channels": [{"id": c.sid, "band": BAND_OF[c.key], "modelled": c.s >= 0, "model": c.model, "A": c.A,
                          "tau_s": c.tau_s, "shape": c.shape, "fs": c.fs, "fs_assumed": c.fs_assumed,
                          "n_clip": c.n_clip} for c in ep["channels"]],
            "dropped": ep["dropped"], "quiet": ep.get("quiet", []), "loud": ep.get("loud", []),
            "rupture": {"units": [int(x) for x in units], "onset_s": [float(x) for x in onsets],
                        "rise_s": float(rise), "timing_sha256": timing_sha256}}


def read_channels(edir: Path, origin: float, fields: dict, setup: Setup, read_band) -> tuple[list[LK.Channel], dict]:
    """The oracle's channels from the records as written (``read_band``: scripts/hub_seismic.py's), the release
    schedule, the switch and the stored noise models (all in the hidden ``fields``): the modelled stations only (the
    others carry no signal in any row). Returns (channels, the day's responses {key: Responses})."""
    day = fields["day"]
    sw = int(fields["switch_s"])
    Rs_ep, _ = day_responses(setup.Rs, setup.F, setup.rd, day)
    pos = {key: {st.sid: j for j, st in enumerate(R.stations)} for key, R in Rs_ep.items()}
    models = {(c["id"], c["band"]): c["model"] for c in fields["channels"] if c["modelled"]}
    release = fields["release"]
    meta = json.loads((Path(edir) / "seismic" / "stations.json").read_text())
    fsp = {(s["id"], b): e.get("full_scale_counts") for s in meta["stations"] for b, e in s["bands"].items()}
    out = []
    for band in ("w", "p"):
        key = KEY_OF[band]
        R = Rs_ep[key]
        tr = read_band(Path(edir) / "seismic", band)
        for cid in sorted(tr):
            t0, x = tr[cid]
            sid = cid.rsplit(".", 1)[0]
            if (sid, band) not in models:
                continue
            q = (t0 - origin) / R.dt
            first = round(q)
            if abs(q - first) > 1e-6:
                raise ValueError(f"{cid}: first sample off the band's lattice")
            span, delay, phase = release[sid][band]
            rel = stream_release(RN.StreamLatency(span, delay, phase), np.arange(first, first + x.size) * R.dt)
            k_sw = round(-sw / R.dt) - first
            if k_sw <= 0:
                raise ValueError(f"{cid}: the record starts after the switch")
            y = np.asarray(x, np.float64)
            why = quiet_of(models[(sid, band)], y[:k_sw], rel[:k_sw], k_sw, R.dt)
            if why is not None:
                raise ValueError(f"{cid}: the records hold a channel the quiet rule leaves out ({why})")
            fs = fsp.get((sid, band))
            if fs is not None:
                why = loud_of(models[(sid, band)], y[:k_sw], rel[:k_sw], k_sw, R.dt, float(fs))
                if why is not None:
                    raise ValueError(f"{cid}: the records hold a channel the loud rule leaves out ({why})")
            out.append(LK.Channel(sid=sid, comp="Z", store=key, s=pos[key][sid], c=0, t0=first * R.dt, dt=R.dt,
                                  y=y, release=rel, model=models[(sid, band)],
                                  k_switch=k_sw, fs=None if fs is None else float(fs)))
    return out, Rs_ep


class _Rows:
    """CSR rows as SeismicTerm reads them."""

    def __init__(self, indptr, units, slip):
        self.indptr, self.units, self.slip = indptr, units, slip


def term(setup: Setup, cat, channels: list[LK.Channel], Rs_ep: dict) -> LK.SeismicTerm:
    """The episode's SeismicTerm over the catalogue's rows (positions in ``cat``) with the catalogue's timing."""
    if setup.timing is None:
        raise SystemExit("seismic: the catalogue's timing file is not loaded")
    if setup.timing.rise_s.size != cat.n or setup.timing.onset_s.size != int(cat.indptr[-1]):
        raise SystemExit("seismic: the timing file does not fit the catalogue")
    rows = _Rows(np.asarray(cat.indptr, np.int64), np.asarray(cat.units, np.int64), np.asarray(cat.slip, np.float64))
    t = LK.SeismicTerm(rows, setup.timing, Rs_ep, channels, setup.merr, event=setup.event)
    t.version = f"{WORLD_VERSION}+{config.CONFIG_VERSION}"
    return t
