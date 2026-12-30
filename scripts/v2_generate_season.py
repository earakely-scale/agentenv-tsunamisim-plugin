#!/usr/bin/env python3
"""Tier-1 season generator (docs/v2/oracle.md; docs/v2/PLAN.md, "Episode recipe"): every episode is one deterministic
function of (season seed, episode index).

Stages:

  catalogue  the oracle's catalogue (oracle.Catalogue) from the physics catalogue (scenarios.npz, etas.npz and
             outcomes.npz under raw/v2/catalogue/<tag>/) and the packed Green's functions -> one npz. With
             --dry-run-units DIR it packs the unit runs present in DIR into a sub-store, keeps only the scenarios
             those units cover (at most --max-n) and computes their outcomes itself (catalogue.outcomes): a DRY RUN.
  generate   episodes [--start, --stop) of a season: event folders under <season>/root/events/, oracle tables under
             <season>/oracle/, one hidden manifest row per episode under <season>/manifest.d/. With the discrepancy
             model on (the default) the oracle needs a zone-int catalogue (catalogue --zone-int, meta "zone_int");
             generate refuses any other catalogue before the first episode (``check_oracle_inputs``), and one built
             on another store.
  seed       draw a rebuilt season's private seed once, into its seed file (or adopt a pilot's)
  rebuild    generate a new season with a released season's inputs, the seed in its seed file and (by default)
             gauge_noise "gauss": the gauge records from the origin on are draws of the oracle's own noise model,
             Gaussian with the fit's core sd, plus the wave (v2-season-11; docs/v2/oracle.md, "Option A" and "The
             Gaussian law"; "model", v2-season-9's law, draws the fit's scale mixture)
  eqlist     the earthquakes of a rebuilt season's first episodes, without the seed; eqcheck a built season against it
  nowave     no-wave twins of generated episodes (the gauge false-signal test's records).
  tier2      Tier-2 builds: episodes rebuilt with given waves of the true source (GeoClaw's), every draw the same.
  dart-rebuild  only the DART files of built episodes, with this code's emulator (every draw the same);
             --compare checks them byte for byte against the built ones (the control); dart-check sorts
             every change into the kinds dartsim-4's release fix allows (docs/v2/tier2.md, "DART files").
  merge      <season>/root/events.json, zones.json, gauges_extra.json and <season>/manifest.json from the rows.

A season directory (default runs/v2/seasons/<season>/, git-ignored):

  root/          the data root an agent plays (V1 layout; tsunamisim_v2.eventdir)
  oracle/        <episode_id>.npz: the oracle's tables (tsunamisim_v2.oracle.write_result)
  manifest.d/    <episode_id>.json: scenario, real day, seeds, hashes of every file (never agent-visible)
  noise/         <episode_id>.json (gauge_noise "model" or "gauss"): each gauge's noise model, which the oracle reads
                 (hidden)
  timing/        per-episode wall times (not part of the manifest, so re-runs stay byte-identical)
  season.json    the season's inputs and their hashes

The real-day pool is read through scripts/v2_fetch_realdays.py (raw/v2/realdays/, git-ignored); the generator never
downloads (a missing raw file is an error).

Usage:
  .venv/bin/python -I scripts/v2_generate_season.py catalogue --catalogue-dir DIR --store greens.npz --out cat.npz
  .venv/bin/python -I scripts/v2_generate_season.py generate --season S --seed N --n 2000 --catalogue cat.npz
        --store greens.npz [--start a --stop b] [--workers k] [--mode catalogue|continuous] [--dry-run]
  .venv/bin/python -I scripts/v2_generate_season.py rebuild --from runs/v2/seasons/OLD --season NEW
        [--gauge-noise model] [--start a --stop b] [--workers k]    (a fresh private seed; docs/v2/oracle.md "Option A")
  .venv/bin/python -I scripts/v2_generate_season.py nowave --season S --dest DIR --indices FILE|a-b [--all-gauges]
  .venv/bin/python -I scripts/v2_generate_season.py tier2 --season S --dest DIR --indices FILE|a-b --subst PATTERN
      [--compare]
  .venv/bin/python -I scripts/v2_generate_season.py dart-rebuild --season S --dest DIR --indices FILE|a-b
      [--built DIR [--subst PATTERN]] [--compare]
  .venv/bin/python -I scripts/v2_generate_season.py dart-check --season S --dest DIR --indices FILE|a-b
      [--built DIR] --json OUT
  .venv/bin/python -I scripts/v2_generate_season.py merge --season S
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import copy
import functools
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
import secrets
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from tsunamisim_core import dart as D1
from tsunamisim_core import data as D
from tsunamisim_core import paths
from tsunamisim_v2 import catalogue as C
from tsunamisim_v2 import dartsim, faults, greens, hindcast, kinematic, prior
from tsunamisim_v2 import discrepancy as Dz
from tsunamisim_v2 import eventdir as E
from tsunamisim_v2 import gaugenoise as GN
from tsunamisim_v2 import integrated as INT
from tsunamisim_v2 import magstream as MS
from tsunamisim_v2 import oracle as O
from tsunamisim_v2 import realday as R
from tsunamisim_v2 import zonedisc as ZD
from tsunamisim_v2 import zoneint as ZI

SEASONS = ROOT / "runs" / "v2" / "seasons"
GENERATOR_VERSION = "v2-season-12"
CODE_COMMIT_ENV = "TSUNAMISIM_CODE_COMMIT"   # a relabel's pinned commit, recorded in each table's meta and labelled row
# v2-season-12 (2026-12-28): the site term eps is drawn from N(0, sigma^2) truncated to +-8 sigma (a draw beyond is
# redrawn; prior.draw_site_eps; docs/v2/oracle.md, "The site term's truncated prior"). No site-term draw of the five
# final seasons, the five scratch seasons or their catalogues' zone priors passed 8 sigma (checked 2026-12-28), so
# those seasons are byte-identical under it apart from this label
# v2-season-11 (2026-12-26): the Gaussian law's start state by lag-clean-2 (gaugenoise v2-gnoise-3: a pre-origin
# spike is replaced only toward the record's 24-h median; docs/v2/oracle.md, "The start state, lag-clean-2")
# v2-season-8 (red team round 3): discrepancy v2-disc-3 at DARTs (the base series smoothed after the first wave, a
# late mean amplitude and a smooth Matern-3/2 residual; the maintainer's choice, 2026-12-22, docs/v2/oracle.md,
# "v2-disc-3"); gauges keep v2-disc-2's class
# v2-season-7 (red team round 2): a quantised gauge record is dithered by its own quantum and the signal added
# unrounded (option B), in place of v2-season-6's signal rounded to the quantum; dartsim-3 (the seismic transient
# in the likelihood, only the detecting sample masked)
# v2-season-6 (red-team generator findings, 2026-12-21): magstream-2, dartsim-2 (seismic transient, fine 15-s noise,
# no 15-min samples in event mode) and gauge signals rounded to the record's native quantum; season.json pins it,
# so a v2-season-5 season (m2r1) does not resume with this code
# a step this large between consecutive real 15-min DART samples is a redeployment or a sensor reset, not sea level:
# such a DART is left out of the episode (the real-day pool holds steps of 8 m to 2 km). v2-season-5 tests the step
# on the residual of V1's tide fit to the whole record (``dart_tide_step``), so the tide across a transmission gap is
# not taken for a step (v2-season-4 tested the raw heights, ``dart_level_step``, and dropped about one good DART per
# episode; the manifest still lists the DARTs that rule would have dropped, "dart_level_step_v4")
DART_STEP_M = 1.0
# the real gauge records are despiked when the pool is read (M1's rule for the cleaned metric, published.despike:
# a sample more than 5 robust sigmas from the median of its +-2 neighbours is set missing), so the world's noise
# matches the oracle's noise model; agents see the despiked records
GAUGE_DESPIKE = {"half": 2, "k": 5.0, "floor_m": 0.002}
SPIKE_STAT_M = 0.5          # manifest diagnostic: a pre-origin residual step above this (raw - tide_agent)
POOL_JSON_CACHE = 256       # parsed raw gauge files kept per worker (see RealDays)
POOL_DART_CACHE = 64        # cleaned DART station-years kept per worker
DATA_V2 = ROOT / "data" / "v2"
DEFAULT_INPUTS = {
    "receivers": DATA_V2 / "greens" / "receivers_pacific_4m_c2.json",
    "magstream": DATA_V2 / "magstream" / "params.json",
    "final_error": DATA_V2 / "magstream" / "final_error.json",
    "discrepancy": DATA_V2 / "discrepancy" / "discrepancy.json",
    "dart_noise": DATA_V2 / "dartsim" / "noise_ar2.json",
    "dart_seismic": DATA_V2 / "dartsim" / "seismic.json",
    "stations": DATA_V2 / "realdays" / "stations.json",
    "pool": DATA_V2 / "realdays" / "pool.json",
}
ZONE = "kuril_kamchatka"
# The prior parameter files a season can run on (data/v2/prior/<name>.json). Each names its basis ("basis"), and the
# bases differ in unit count, so a store's unit count names its zone (zone_of; a clash is refused).
ZONES = ("kuril_kamchatka",        # kuril_kamchatka, 7 rows: 602 units (8')
         "kuril_kamchatka_r14",    # kuril_kamchatka_r14: 1,204 units (4')
         "japan_trench",           # japan_trench_r18: 468 units (M3)
         "peru_chile",             # peru_chile_r14: 2,800 units (M3)
         "tonga_kermadec",         # tonga_kermadec_r14: 1,414 units (M3)
         "aleutians",              # aleutians_zone, two bases: 1,902 units (M3)
         "cascadia")               # cascadia_zone, two bases: 936 units (M3)
REALDAYS = DATA_V2 / "realdays"


def store_n_src(path: str | Path) -> int:
    """Unit sources in a packed store, from an array header (no array read)."""
    import zipfile
    with zipfile.ZipFile(path) as zf:
        name = next(n for n in zf.namelist() if n.startswith("G_"))
        with zf.open(name) as f:
            v = np.lib.format.read_magic(f)
            rd = np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0
            shape = rd(f)[0]
    return int(shape[0])


def basis_of(zone: str) -> str:
    """The basis name of a prior parameter file: the stem of its "basis" path (japan_trench -> japan_trench_r18), or
    the file's own name if it names none."""
    b = prior.load_params(zone).get("basis")
    return Path(b).stem if b else zone


@functools.cache
def zone_sizes() -> dict[int, str]:
    """Unit count -> zone (prior parameter file) for every zone of ZONES whose files exist."""
    out: dict[int, str] = {}
    for z in ZONES:
        try:
            n = len(faults.load_basis(basis_of(z)).sources)
        except FileNotFoundError:
            continue
        if n in out:
            raise RuntimeError(f"zones {out[n]} and {z} both have {n} unit sources: zone_of cannot tell them apart")
        out[n] = z
    return out


def zone_of(n_src: int) -> str:
    """The zone (prior parameter file, which names the basis) of a store with n_src unit sources: the bases differ in
    size, so a store's unit count names its zone. A dry-run sub-store keeps the full basis's count in its catalogue
    (n_src). A count no basis has (the tests' toy stores) gets the default, ZONE."""
    return zone_sizes().get(int(n_src), ZONE)


def realday_zone(zone: str) -> str:
    """The real-day pool's zone name of a prior parameter file (its "zone": kuril_kamchatka_r14 -> kuril_kamchatka)."""
    return str(prior.load_params(zone).get("zone") or zone)


def realday_stations(zone: str) -> Path:
    """The zone's real-day stations file (scripts/v2_fetch_realdays.py stations --zone): Kuril-Kamchatka's is
    data/v2/realdays/stations.json, every other zone's stations_<zone>.json. The pool's blocks (pool.json) and its
    gauges are the same for every zone; the DARTs are the zone's."""
    rz = realday_zone(zone)
    return REALDAYS / ("stations.json" if rz == ZONE else f"stations_{rz}.json")


def check_stations_zone(stations_doc: dict, zone: str, path) -> None:
    """Refuse a stations file of another zone than the season's (its DARTs would be the other zone's)."""
    have = str(stations_doc.get("zone") or "").replace("-", "_")
    known = {realday_zone(z) for z in ZONES if prior.params_path(z).exists()}
    want = realday_zone(zone)
    if have in known and have != want:
        raise SystemExit(f"the stations file {path} is zone {have}'s, the season's zone is {want}: use "
                         f"{realday_stations(zone)} (scripts/v2_fetch_realdays.py stations --zone {want})")
SITE_GRID = "pacific_4m_c2"      # site factors of a receivers file without a grid tag (the toy tests' is tagged too)
GREENS_DATA = DATA_V2 / "greens"
# dry runs only: the exact discrepancy oracle (oracle.run_episode, every row, shift and station at every minute, no
# pruning) on a catalogue without the zone_int meta. A DRY RUN on the 8' 20,000-row catalogue did not finish one
# episode in about 15 CPU-minutes, nor a 2,000-row cut in 8 minutes; the toy tests use 10 rows.
EXACT_ORACLE_MAX_ROWS = 100
# PCG64 stream numbers (SeedSequence entropy [season seed, episode index, stream])
STREAM_DRAW, STREAM_SITE, STREAM_SCEN, STREAM_FINAL = 0, 1, 2, 3
MAX_PRIOR_ATTEMPTS = 2000           # dry runs: prior draws until one lies on the sub-store's unit sources


def log(msg: str) -> None:
    print(f"[season] {msg}", flush=True)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def rng_of(seed: int, index: int, stream: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64([int(seed), int(index), int(stream)]))


def seed_of(*parts) -> int:
    return int.from_bytes(hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()[:8], "little")


def episode_id(season: str, seed: int, index: int) -> str:
    """Random-looking and stable: reveals neither the index nor the scenario without the season seed."""
    h = hashlib.sha256(f"tsunamisim-v2|{season}|{seed}|{index}".encode()).hexdigest()[:12]
    return f"v2-{season}-{h}"


# ============================================================================================ inputs

@dataclass
class SeasonConfig:
    season: str
    seed: int
    n: int
    catalogue: str                      # oracle catalogue npz
    store: str                          # packed Green's functions npz
    mode: str = "continuous"            # continuous: truth is a fresh prior draw (decision 8);
    #                                     catalogue: truth is a catalogue row (decision 15, approved 2026-12-20: the
    #                                     design; on a zone-int catalogue the zone residual is drawn per episode)
    truth_rows: int = 0                 # catalogue mode: the truth is drawn from the first truth_rows rows (0: all)
    dry_run: bool = False
    dart_te: bool = False               # the zone-int oracle with the DART tide error (off: v2-oracle-0.8-no-te). Off
    #                                     is left out of season.json, so a season begun without it resumes without it
    refresh_any: bool = False           # and its conditional zone draws refreshed at any minute (off: the marks only,
    #                                     0.8-marks). Off is left out, so a season begun without it resumes without it
    gauge_mix: bool = False             # and the gauge innovations a Gaussian scale mixture (v2-oracle-0.8; off:
    #                                     Gaussian, 0.8-no-mix). Off is left out, so a season begun without it resumes
    #                                     without it
    gauge_noise: str = "real"           # the gauge records from the origin on: "real" (the real day's record plus the
    #                                     wave; left out of season.json), "model" (v2-season-9, docs/v2/oracle.md
    #                                     "Option A": draws of the oracle's own noise model plus the wave) or "gauss"
    #                                     (v2-season-10/11: the same fit with Gaussian core-sd innovations, "The
    #                                     Gaussian law"; 11: start state lag-clean-2); both gaugenoise.py, the fits kept in <season>/noise/, which the
    #                                     oracle reads
    out: str = ""                       # season dir (default runs/v2/seasons/<season>)
    inputs: dict = field(default_factory=lambda: {k: str(v) for k, v in DEFAULT_INPUTS.items()})

    @property
    def dir(self) -> Path:
        return Path(self.out) if self.out else SEASONS / self.season

    def to_json(self) -> dict:
        """The season's definition (not where it is written, so a copy elsewhere is byte-identical)."""
        d = asdict(self)
        d.pop("out")
        if not d["dart_te"]:
            d.pop("dart_te")
        if not d["refresh_any"]:
            d.pop("refresh_any")
        if not d["gauge_mix"]:
            d.pop("gauge_mix")
        if d["gauge_noise"] == "real":
            d.pop("gauge_noise")
        d["generator_version"] = GENERATOR_VERSION
        return d


class Physics:
    """Everything the generator and the oracle share, loaded once per process."""

    def __init__(self, cfg: SeasonConfig):
        inp = cfg.inputs
        self.cat = O.read_catalogue(cfg.catalogue)
        self.store = greens.GreensStore(cfg.store, kinds=("dart", "gauge", "zone"))
        rdoc = json.loads(Path(inp["receivers"]).read_text())
        self.receivers = rdoc["receivers"]
        check_receivers(self.receivers, self.store, inp["receivers"], cfg.store)
        self.rmap = O.receiver_rows(self.store, self.receivers)
        self.zone = zone_of(self.cat.n_src)
        # a prior variant (inputs["prior_params"], e.g. the kinematic one) or the zone's own params file
        self.params = prior.load_params(inp.get("prior_params") or self.zone)
        # the site factors of the receivers' grid (f_g corrects the model at the gauge's wet cell of that grid)
        self.site_grid = site_grid_of(rdoc)
        built = self.cat.meta.get("site_grid")
        if built and built != self.site_grid:
            raise SystemExit(f"the catalogue was built with the site factors of grid {built}, the season's receivers "
                             f"are on grid {self.site_grid}: rebuild the catalogue with this store's receivers")
        self.site_table = prior.load_site_table(self.params, self.site_grid)
        self.ms = json.loads(Path(inp["magstream"]).read_text())
        fe = inp.get("final_error") or ""
        self.layer = json.loads(Path(fe).read_text())["layer"] if fe else None
        dz = inp.get("discrepancy") or ""
        self.disc = Dz.load_params(dz) if dz else Dz.off_params()
        self.unit_rows = store_unit_rows(cfg.store)
        self.dart_noise = json.loads(Path(inp["dart_noise"]).read_text())
        self.seismic = json.loads(Path(inp["dart_seismic"]).read_text())
        self.zones = C.zone_table(self.store.ids)
        self.v1_zones = D.load_zones(paths.data_root(None))
        self.gauge_cols = {g: k for k, g in enumerate(self.cat.gauge_ids) if g}
        self.basis = faults.load_basis(basis_of(self.zone))
        st_path = inp.get("stations") or ""
        if st_path and Path(st_path).exists():
            check_stations_zone(json.loads(Path(st_path).read_text()), self.zone, st_path)
        self.zs = None
        self.zi = self.cat.meta.get("zone_int")
        self.zprior = None
        if cfg.gauge_noise not in ("real", *GN.LAWS):
            raise SystemExit(f"gauge_noise is real, model or gauss, not {cfg.gauge_noise!r}")
        # the gauge noise model the season's oracle reads (gauge_noise "model" draws from it): the zone-int oracle
        # with the mixture reads oracle.gauge_mix_params(); the others a Gaussian AR
        self.gmix = O.gauge_mix_params() if cfg.gauge_noise in GN.LAWS and self.zi and cfg.gauge_mix else None
        if self.zi:
            # v2-oracle-0.4: the rows carry no zone residual; the world draws it per episode and the oracle integrates
            # it, with the catalogue's packed prior draws (zoneint.build_prior), which must use the season's model
            self.zprior = ZI.ZonePrior(Path(cfg.catalogue).parent / self.zi["prior_dir"])
            if self.zprior.meta["discrepancy_gauge"] != self.disc["gauge"].to_json():
                raise SystemExit("the zone-int catalogue's prior draws use another gauge discrepancy than the season")
            if abs(float(self.zprior.meta["sigma_eps"]) - prior.site_sigma(self.params)) > 1e-12:
                raise SystemExit("the zone-int catalogue's prior draws use another site-term sd than the prior")
        zd = self.cat.meta.get("zone_disc")
        if zd:
            # the catalogue's rows carry their own zone discrepancy (zonedisc): the world's must be the same model
            if ZD.params_from_meta(zd) != self.disc["gauge"]:
                raise SystemExit("the catalogue's zone discrepancy differs from the season's gauge discrepancy")
            self.zs = ZD.ZoneSeries(cfg.catalogue, zd)
        if self.cat.n_src != self.store.n_src:
            raise SystemExit(f"catalogue has {self.cat.n_src} unit sources, the store {self.store.n_src}")
        if [z["zone_id"] for z in self.zones] != self.cat.zone_ids:
            raise SystemExit("catalogue zones differ from the store's zone table")
        self._prior = None

    @property
    def prior(self) -> prior.Prior:
        if self._prior is None:
            self._prior = prior.Prior(self.params, self.basis)
        return self._prior


def store_receivers(store: str | Path) -> Path | None:
    """The receivers file a packed store was computed on, from its committed manifest
    (data/v2/greens/<tag>_manifest.json, <tag> the name of the store's directory): the 4' store and the 8' (c2) one
    have different receivers (cells, and so DART receiver ids). None when there is no manifest (the tests' toy
    stores, a dry-run sub-store, a store moved under another name)."""
    mp_ = GREENS_DATA / f"{Path(store).resolve().parent.name}_manifest.json"
    if not mp_.exists():
        return None
    rel = json.loads(mp_.read_text()).get("receivers", {}).get("path")
    return (ROOT / rel) if rel else None


def site_grid_of(receivers_doc: dict) -> str:
    """The grid whose site factors go with a receivers file: its grid tag (receivers_pacific_4m.json: pacific_4m)."""
    return str((receivers_doc.get("grid") or {}).get("tag") or SITE_GRID)


def check_receivers(receivers: list[dict], store, receivers_path, store_path) -> None:
    """The receivers file must be the one the store was computed on. The oracle and the generator find a DART's row
    by its receiver id, which names the grid cell, so with a receivers file of another grid every DART would drop out
    of every episode, silently. Refused: a file none of whose DART receivers is a row of the store (while the store
    has DART rows). Logged: the file's DART receivers that are not rows although the store has rows for their station
    (a receiver moved after the store was computed; the tests' toy stores hold one receiver per station)."""
    have = set(store.ids["dart"])
    darts = [r["id"] for r in receivers if r["kind"] == "dart"]
    if have and darts and not have.intersection(darts):
        raise SystemExit(f"no DART receiver of {receivers_path} is a row of the store {store_path} (e.g. "
                         f"{darts[0]}): the receivers are on another grid. Use the receivers file the store was "
                         f"computed on (its manifest's, data/v2/greens/<tag>_manifest.json)")
    stations = {str(i).split(":")[1] for i in have}
    missing = sorted(i for i in darts if i not in have and str(i).split(":")[1] in stations)
    if missing:
        log(f"warning: {len(missing)} DART receivers of {receivers_path} are not rows of the store (e.g. "
            f"{missing[0]}): a DART nearest to one of them drops out of its episodes")


def disc_on_inputs(cfg: SeasonConfig) -> bool:
    dz = cfg.inputs.get("discrepancy") or ""
    return bool(dz) and Dz.params_on(Dz.load_params(dz))


def check_oracle_inputs(cfg: SeasonConfig, store_sha256: str) -> None:
    """Refuse, before the first episode, a season whose oracle would crawl or would not be the season's oracle.

    - The catalogue must have been built on the season's store (its meta's store_sha256).
    - With the discrepancy model on (the default; ``inputs["discrepancy"]``), the catalogue must carry the zone_int
      meta (``catalogue --zone-int``): the oracle is then ``integrated.run_episode`` (v2-oracle-0.8; 0.8-no-mix with
      --no-gauge-mix; 0.8-marks with --no-refresh-any too; 0.8-no-te with --no-dart-te as well), staged with 50-nat pruning of rows and of
      discrepancy shifts. Any other catalogue sends the oracle to
      ``oracle.run_episode`` with no pruning: the exact discrepancy Kalman filter for every row, shift and station at
      every minute, hours per episode on a real catalogue; on a plain catalogue its tables are also only diagnostics
      (the zone gauges' discrepancy is not in the rows). Dry runs on at most EXACT_ORACLE_MAX_ROWS rows may still use
      it (the toy tests). V2_SKIP_ORACLE=1 writes no oracle tables and skips this rule."""
    cat = O.read_catalogue(cfg.catalogue)
    built = cat.meta.get("store_sha256")
    if built and built != store_sha256:
        raise SystemExit(f"the catalogue {cfg.catalogue} was built on another store (sha256 {built[:12]}...) than the "
                         f"season's {cfg.store} ({store_sha256[:12]}...): rebuild it on this store")
    if os.environ.get("V2_SKIP_ORACLE") == "1" or not disc_on_inputs(cfg) or cat.meta.get("zone_int"):
        return
    if cfg.dry_run and cat.n <= EXACT_ORACLE_MAX_ROWS:
        return
    kind = "a zone-disc catalogue (rows carry their own zone discrepancy)" if cat.meta.get("zone_disc") else \
        "a plain catalogue"
    raise SystemExit(
        f"the catalogue {cfg.catalogue} ({cat.n} rows) has no zone_int meta: it is {kind}. With the discrepancy model "
        f"on, the season's oracle is the zone-integrated one (v2-oracle-0.8), which needs a catalogue built with "
        f"`v2_generate_season.py catalogue --zone-int data/v2/discrepancy/discrepancy.json ...` (docs/v2/oracle.md, "
        f"'Commands'). On this catalogue the oracle would run the exact discrepancy filter over every row, shift and "
        f"station at every minute: hours per episode (a DRY RUN on the 8' 20,000-row catalogue did not finish one "
        f"episode in 15 CPU-minutes). Dry runs on at most {EXACT_ORACLE_MAX_ROWS} rows may use it; V2_SKIP_ORACLE=1 "
        f"generates without oracle tables.")


def store_unit_rows(path: str | Path) -> dict[int, int] | None:
    """A dry-run sub-store's map from basis unit index to store row (``pack_units`` writes the units it holds), or
    None for a full store, whose rows are the basis indices."""
    with np.load(path) as z:
        if "units" not in z.files:
            return None
        units = [int(u) for u in z["units"]]
    return None if units == list(range(len(units))) else {u: j for j, u in enumerate(units)}


class RealDays:
    """The real-day pool (scripts/v2_fetch_realdays.py): blocks of 5 anchor days, gauge records by V1's builder,
    cleaned NDBC DART rows. Downloads are switched off."""

    def __init__(self, stations_path: str | Path, pool_path: str | Path):
        import fetch_dart as FD
        import fetch_sealevel as FS
        import v2_fetch_realdays as RD

        def _no_network(*a, **k):
            raise RuntimeError("the season generator never downloads: fetch the real-day pool first")

        FS.http_get = _no_network
        FD.http_get = _no_network
        RD._install_caches()
        # The pool's memos (parsed raw gauge files, 4,096 entries; cleaned DART station-years, 512) are sized for the
        # noise gate, which re-reads a block's files for each of its days. An episode reads about 133 gauge files
        # once each, and episodes rarely share a block, so a worker held 15 GB after some 30 episodes. Keep about
        # two episodes' worth.
        FS.gz_read_json = functools.lru_cache(maxsize=POOL_JSON_CACHE)(
            lambda p, _read=RD._gz_json_cached.__wrapped__: _read(str(p)))
        RD._dart_rows_year = functools.lru_cache(maxsize=POOL_DART_CACHE)(RD._dart_rows_year.__wrapped__)
        self.RD = RD
        self.blocks = json.loads(Path(pool_path).read_text())["blocks"]
        self.darts = json.loads(Path(stations_path).read_text())["darts"]

    def block_start(self, b: dict) -> float:
        return D.iso_to_epoch(b["start_utc"])

    def gauge(self, block: dict, gauge_id: str, origin: float) -> dict | None:
        """V1's gauge record of a real day, its raw series despiked (GAUGE_DESPIKE); rec["despike"] counts the
        samples set missing and flags a pre-origin residual step above SPIKE_STAT_M before and after."""
        rec = self.RD.gauge_record(block, gauge_id, origin)
        if rec is None:
            return None
        raw = np.asarray(rec["raw"], np.float64)
        clean = despike(raw, **GAUGE_DESPIKE)
        t = np.asarray(rec["_grid"], np.float64)
        tide = np.asarray(rec["tide_agent"], np.float64)
        out = dict(rec)
        out["raw"] = clean
        out["despike"] = {"n": int(np.sum(np.isfinite(raw) & ~np.isfinite(clean))),
                          "step_before": pre_origin_step(t, raw, tide, origin) > SPIKE_STAT_M,
                          "step_after": pre_origin_step(t, clean, tide, origin) > SPIKE_STAT_M}
        return out

    def dart_background(self, station: str, t0: float, t1: float) -> list[tuple[float, float]]:
        return [(t, h) for t, tt, h in self.RD.dart_rows(station, t0, t1) if tt == 1 and math.isfinite(h)]


def despike(x: np.ndarray, half: int = 2, k: float = 5.0, floor_m: float = 0.002) -> np.ndarray:
    """``published.despike``, vectorised (tested equal): a sample further than k robust sigmas (1.4826 MAD of its
    +-half neighbours, at least floor_m) from their median is set to NaN; a sample with fewer than 2 finite
    neighbours is kept."""
    x = np.asarray(x, np.float64)
    n = x.size
    if n == 0:
        return x.copy()
    pad = np.concatenate([np.full(half, np.nan), x, np.full(half, np.nan)])
    offs = [o for o in range(-half, half + 1) if o != 0]
    nb = np.stack([pad[half + o:half + o + n] for o in offs], axis=1)            # [n, 2 half]
    cnt = np.isfinite(nb).sum(axis=1)
    ok = np.isfinite(x) & (cnt >= 2)
    out = x.copy()
    if not ok.any():
        return out
    nbo = nb[ok]
    med = np.nanmedian(nbo, axis=1)
    s = np.maximum(floor_m, 1.4826 * np.nanmedian(np.abs(nbo - med[:, None]), axis=1))
    bad = np.abs(x[ok] - med) > k * s
    idx = np.flatnonzero(ok)[bad]
    out[idx] = np.nan
    return out


def pre_origin_step(t: np.ndarray, raw: np.ndarray, tide: np.ndarray, origin: float) -> float:
    """The largest change between consecutive finite pre-origin samples of raw - tide (a spike's footprint)."""
    e = (raw - tide)[t < origin]
    e = e[np.isfinite(e)]
    return float(np.max(np.abs(np.diff(e)))) if e.size > 1 else 0.0


def dart_level_step(bg: list[tuple[float, float]]) -> float:
    """The largest change between consecutive samples (in time order, across gaps) of a real 15-min DART record
    (v2-season-4's rule; kept for the manifest's diagnostic)."""
    h = np.array([x[1] for x in sorted(bg)], np.float64)
    return float(np.max(np.abs(np.diff(h)))) if h.size > 1 else 0.0


def dart_tide_step(bg: list[tuple[float, float]]) -> float:
    """The largest change between consecutive samples of a real 15-min DART record after V1's tide fit to the whole
    record is removed (``tsunamisim_core.dart.tide_fit``: harmonic, spike-masked, robust), so a gap's tide is not a
    step."""
    srt = sorted(bg)
    t = np.array([x[0] for x in srt], np.float64)
    h = np.array([x[1] for x in srt], np.float64)
    if h.size < 2:
        return 0.0
    pred, _method = D1.tide_fit(t, h, np.full(t.size, 15.0))
    r = h - pred(t)
    r = r[np.isfinite(r)]
    return float(np.max(np.abs(np.diff(r)))) if r.size > 1 else 0.0


def dart_position(meta: dict, t: float) -> tuple[float, float] | None:
    """V1's rule (scripts/fetch_dart.position_at): the NCEI deployment in place at t, else NDBC's current position."""
    for dep in meta.get("deployments", []):
        if D.iso_to_epoch(dep["start_utc"]) <= t < D.iso_to_epoch(dep["end_utc"]):
            return float(dep["lat"]), float(dep["lon"])
    cur = meta.get("current")
    return (float(cur["lat"]), float(cur["lon"])) if cur else None


# ============================================================================================ one episode

def _truth_row(cfg: SeasonConfig, rng: np.random.Generator, n_cat: int) -> int:
    """The first draw of an episode's STREAM_DRAW generator: its catalogue row (catalogue mode)."""
    return int(rng.integers(min(cfg.truth_rows, n_cat) if cfg.truth_rows else n_cat))


def quake_row(cfg: SeasonConfig, index: int, n_cat: int) -> int:
    """Episode ``index``'s catalogue row, as ``draw`` draws it, without the real-day pool: the row is the stream's
    first draw, so it depends only on the season seed, the index, ``truth_rows`` and the catalogue's size."""
    return _truth_row(cfg, rng_of(cfg.seed, index, STREAM_DRAW), n_cat)


def draw(cfg: SeasonConfig, index: int, n_cat: int, n_blocks: int) -> dict:
    """Step 1: the scenario (a catalogue row, or the index of a fresh prior draw) and the real day: a block and an
    origin minute in its 5 anchor days."""
    rng = rng_of(cfg.seed, index, STREAM_DRAW)
    row = _truth_row(cfg, rng, n_cat)
    block = int(rng.integers(n_blocks))
    minute = int(rng.integers(5 * 1440))
    return {"row": row, "block": block, "minute": minute}


def scenario_of(cfg: SeasonConfig, ph: Physics, index: int, row: int) -> dict:
    """The true source: units, slips, Mw, hypocentre, geometry and the 62 site terms (zone gauges first)."""
    if cfg.mode == "catalogue":
        u, s = ph.cat.scenario_slip(row)
        return {"kind": "catalogue", "row": row, "catalogue_index": int(ph.cat.index[row]), "units": u, "slip": s,
                "mw": float(ph.cat.mw[row]), "hypo": tuple(float(x) for x in ph.cat.hypo[row]),
                "geom": {"centroid": tuple(float(x) for x in ph.cat.centroid[row]),
                         "strike": float(ph.cat.mech[row, 0]), "dip": float(ph.cat.mech[row, 1]),
                         "rake": float(ph.cat.mech[row, 2])},
                "eps": (prior.draw_site_eps(rng_of(cfg.seed, index, STREAM_SITE), len(ph.cat.gauge_ids), ph.params)
                        if ph.zi else np.asarray(ph.cat.eps[row], np.float64))}
    if cfg.mode != "continuous":
        raise ValueError(f"unknown mode {cfg.mode!r}")
    # A full store holds every unit source, so the first draw is the truth. A dry-run sub-store holds some: draws are
    # repeated (attempt 1, 2, ... with their own seeds) until one lies on them, which is the prior restricted to the
    # sub-store, the same restriction the dry-run catalogue has.
    for attempt in range(MAX_PRIOR_ATTEMPTS):
        sseed = seed_of("continuous", cfg.season, cfg.seed) if attempt == 0 else \
            seed_of("continuous", cfg.season, cfg.seed, attempt)
        sc = ph.prior.scenario(sseed, index)
        if ph.unit_rows is None or all(int(x) in ph.unit_rows for x in sc.units):
            break
    else:
        raise RuntimeError(f"episode {index}: no prior draw on the sub-store's units in {MAX_PRIOR_ATTEMPTS} attempts")
    u = np.asarray(sc.units, np.int64)
    s = np.asarray(sc.slip_m, np.float64)
    order = np.argsort(u, kind="stable")
    u, s = u[order], s[order]
    geom = O.source_geometry(ph.basis, u, s)                 # on the full basis, before any re-indexing
    if ph.unit_rows is not None:
        u = np.array([ph.unit_rows[int(x)] for x in u], np.int64)
    eps = prior.draw_site_eps(rng_of(cfg.seed, index, STREAM_SITE), len(ph.cat.gauge_ids), ph.params)
    hypo = (float(sc.hypo_lat), float(sc.hypo_lon), float(sc.hypo_depth_km))
    out = {"kind": "continuous", "prior_seed": sseed, "prior_index": index, "prior_attempt": attempt, "units": u,
           "slip": s, "mw": float(sc.mw), "hypo": hypo, "geom": geom, "eps": eps}
    kin = kinematic.draw(ph.params, sseed, index, sc.m0_nm)     # None unless a variant's kinematic block is on
    if kin is not None:
        bu = np.asarray(sc.units, np.int64)[order]
        out.update(kin=kin, hypo_unit=int(sc.hypo_unit),
                   kin_scenario={"units": bu, "slip_m": s, "hypo_unit": int(sc.hypo_unit), "hypo_lat": hypo[0],
                                 "hypo_lon": hypo[1], "hypo_depth_km": hypo[2]})
    return out


def disc_draw(cfg: SeasonConfig, ph: Physics, index: int, cls: str, sid: str, x: np.ndarray) -> dict | None:
    """The station discrepancy of station ``sid`` (class dart or gauge) for its unperturbed lattice series x, from
    its own seed (so a station's draw does not depend on which other stations an episode has); None when off."""
    p = ph.disc[cls]
    if not p.on():
        return None
    return Dz.draw(rng_from(seed_of("disc", cfg.season, cfg.seed, index, sid)), x, p)


def rng_from(seed: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(seed))


def station_series(ph: Physics, sc: dict, kind: str, rows: list[int], dynamic: bool = False) -> np.ndarray:
    """The truth's wave at store rows of ``kind`` through ``kinematic.station_series``, the catalogue's entry point:
    instantaneous unless the scenario carries a rupture timing (``sc["kin"]``, from a kinematic prior variant)."""
    kin = sc.get("kin")
    if kin is None:
        return kinematic.station_series(ph.store, ph.basis, {"units": sc["units"], "slip_m": sc["slip"]}, kind, rows,
                                        dynamic=dynamic)
    return kinematic.station_series(ph.store, ph.basis, sc["kin_scenario"], kind, rows, kin, dynamic=dynamic,
                                    unit_rows=ph.unit_rows)


def zone_series(ph: Physics, sc: dict, i: int) -> np.ndarray:
    z = ph.zones[i]
    return station_series(ph, sc, z["kind"], [z["row"]])[0]


def zone_disc_id(z: dict) -> str:
    return z["gauge"] if z["gauge"] else f"zone:{z['zone_id']}"


def continuous_truth(ph: Physics, sc: dict, origin: float, event_id: str, draws: dict | None = None) -> dict:
    """Truth of a fresh draw: V1 engine ETAs and V1's truth on the store series, as the catalogue's own rows. With
    ``draws`` (station id -> discrepancy), each zone's series is perturbed by its station's discrepancy before the
    site factor (a gauge zone shares its gauge's draw: the truth is that gauge's record)."""
    etas = C.zone_etas(sc["hypo"][0], sc["hypo"][1], sc["mw"], ph.zones)[None, :]
    one = {"mw": np.array([sc["mw"]]), "indptr": np.array([0, sc["units"].size]), "units": sc["units"],
           "slip_m": sc["slip"]}
    nz = len(ph.zones)
    if draws is None and sc.get("kin") is None:
        out = C.outcomes(ph.store, ph.zones, one, etas, sc["eps"][None, :nz], ph.site_table)
    else:
        out = {"H2": np.zeros((1, nz), np.float32), "Z": np.zeros((1, nz), np.float32),
               "T_z": np.zeros((1, nz), np.float32), "T_end": np.full((1, nz, 3), np.nan, np.float32),
               "observed": np.zeros((1, nz), bool), "censored": np.zeros((1, nz), bool)}
        dt = float(ph.store.t_s[1] - ph.store.t_s[0])
        for i, z in enumerate(ph.zones):
            fg = prior.site_factor(ph.site_table, z["gauge"]) if z["gauge"] else 1.0
            x = Dz.apply(zone_series(ph, sc, i), (draws or {}).get(zone_disc_id(z)))
            r = C.truth_record(x * fg * math.exp(float(sc["eps"][i])), float(etas[0, i]), dt)
            out["H2"][0, i], out["Z"][0, i], out["T_z"][0, i] = r["H2"], r["Z"], r["T_z"]
            out["T_end"][0, i] = r["T_end"]
            out["observed"][0, i], out["censored"][0, i] = r["observed"], r["censored"]
    tmp = O.Catalogue(tag="truth", index=np.zeros(1, np.int64), mw=np.array([sc["mw"]]), hypo=np.array([sc["hypo"]]),
                      centroid=np.array([sc["geom"]["centroid"]]), mech=np.zeros((1, 3)), indptr=one["indptr"],
                      units=sc["units"], slip=sc["slip"], n_src=ph.store.n_src, zone_ids=ph.cat.zone_ids,
                      observed=out["observed"], Y=C.Y(out).astype(np.float64), T_z=out["T_z"].astype(np.float64),
                      T_end=out["T_end"].astype(np.float64), gauge_ids=ph.cat.gauge_ids, eps=sc["eps"][None, :],
                      censored=out["censored"])
    return O.catalogue_truth(tmp, 0, origin, event_id)


def on_lattice(t: np.ndarray, origin: float, dt: float = 60.0) -> bool:
    k = (np.asarray(t, np.float64) - origin) / dt
    return bool(np.all(np.abs(k - np.rint(k)) < 1e-6))


def gauge_series(ph: Physics, sc: dict, gid: str) -> np.ndarray:
    """x_g on the store lattice (unscaled, 0 at the origin's sample onward as the store has it)."""
    return station_series(ph, sc, "gauge", [ph.rmap["gauge"][gid]])[0]


def gauge_signal(ph: Physics, sc: dict, gid: str, t: np.ndarray, origin: float, d: dict | None = None) -> np.ndarray:
    """f_g exp(eps_g) x'_g(t): the Tier-1 signal at a gauge's samples (0 before the origin), x' the series with the
    gauge's discrepancy ``d`` (x itself when None)."""
    dt = float(ph.store.t_s[1] - ph.store.t_s[0])
    k = (np.asarray(t, np.float64) - origin) / dt
    if np.any(np.rint(k) >= ph.store.t_s.size):
        raise ValueError("stream times run past the Green's functions")
    x = Dz.apply_at(gauge_series(ph, sc, gid), d, t, origin, dt)
    col = ph.gauge_cols.get(gid)
    scale = prior.site_factor(ph.site_table, gid) * (math.exp(float(sc["eps"][col])) if col is not None else 1.0)
    return scale * x


def gauge_record(cfg: SeasonConfig, ph: Physics, rec: dict, gid: str, index: int, origin: float,
                 sig: np.ndarray) -> tuple[dict, dict | None]:
    """One gauge's file (``eventdir.gauge_doc``) from its real-day record and its wave ``sig`` (0 before the origin),
    and its hidden noise entry (None in the real mode).

    Finding 3, option B: a quantised record (1 cm or 1 mm, as the file shows it before the origin) is first
    de-quantised by its own quantum (a uniform dither of one quantum, scenario-free, over the whole record). The real
    mode then adds the unrounded wave; the file stores it to the mm, so the record is real sea level + wave and the
    oracle's linear filter holds, apart from the mm rounding it already fits. The model mode (v2-season-9,
    ``gaugenoise``) keeps that record before the origin and from the origin on writes draws of the oracle's own noise
    model (fitted on the file's 24 h before the origin) plus the wave, on the file's mm lattice, with the real
    record's gaps; a record whose fit window the oracle cannot use stays real (the oracle leaves it out)."""
    t = np.asarray(rec["_grid"], np.float64)
    raw0 = np.asarray(rec["raw"], np.float64)
    q = R.native_quantum(E._r3(raw0[t < origin]))
    rawd = raw0 + R.dither(q, len(raw0), seed_of("dither", cfg.season, cfg.seed, index, gid))
    if cfg.gauge_noise not in GN.LAWS:
        return E.gauge_doc(rec, rawd + sig), None
    tide3 = np.asarray(E._r3(rec["tide_agent"]), np.float64)
    e = np.asarray(E._r3(rawd), np.float64) - tide3           # the residual as the oracle reads it from the file
    model = GN.fit_model(t, e, origin, gid, ph.gmix, cfg.gauge_noise)
    if model is None:
        return E.gauge_doc(rec, rawd + sig), {"status": "real", "reason": "fit_window",
                                              "n_fit_finite": int(np.isfinite(e[GN.fit_window(t, origin)]).sum())}
    post = t >= origin
    observed = post & np.isfinite(raw0) & np.isfinite(tide3)
    res = GN.continue_record(t, e, tide3, origin, model, sig, observed,
                             rng_from(seed_of("gnoise", cfg.season, cfg.seed, index, gid)))
    raw = np.where(post, res["raw"], rawd + sig)
    entry = {"status": "model", "model": model, "n_post": res["n_post"], "n_observed": res["n_observed"],
             "n_latent": res["n_latent"], "n_null_tide": int(np.sum(post & np.isfinite(raw0) & ~np.isfinite(tide3))),
             **GN.record_diag(t, res["e"] - sig, origin, model, observed)}
    return E.gauge_doc(rec, raw), entry


def noise_blob(ph: Physics, eid: str, noise: dict) -> bytes:
    """The episode's hidden noise file (``gaugenoise``): per gauge its model (the oracle's fit) or why it stayed
    real, and the noise mixture file the fits used."""
    gm = {"version": ph.gmix["version"], "sha256": ph.gmix["sha256"]} if ph.gmix else None
    return E.dumps({"episode_id": eid, "version": GN.VERSION, "gauge_mix": gm, "gauges": noise})


def episode_darts(cfg: SeasonConfig, ph: Physics, pool: RealDays, index: int, eid: str, origin: float,
                  origin_utc: str, sc: dict, disc_on: bool, draws: dict, dropped: dict,
                  models: dict | None = None) -> list[dict]:
    """Step 3b of ``build_episode``: the episode's DART files (a real 15-min record plus the signal, through the DART
    emulator). Adds each DART's discrepancy draw to ``draws``, the DARTs left out to ``dropped`` and, when given,
    each built station's emulator episodes (``episodes_model``) to ``models``. ``dart_rebuild`` runs this same code
    alone. Every draw is the station's own (``disc_draw``, the emulator's seed), so it does not depend on the gauges."""
    darts = []
    for meta in sorted(pool.darts, key=lambda m: m["station"]):
        st = meta["station"]
        pos = dart_position(meta, origin)
        if pos is None:
            dropped["dart_no_position"].append(st)
            continue
        row = O.dart_receiver(ph.rmap, st, pos[0], pos[1])
        if row is None:
            dropped["dart_no_receiver"].append(st)
            continue
        bg = pool.dart_background(st, origin - D1.WINDOW_BEFORE_S - dartsim.HISTORY_S - 2 * 3600.0,
                                  origin + D1.WINDOW_AFTER_S + 6 * 3600.0)
        pre = [x for x in bg if origin - D1.WINDOW_BEFORE_S <= x[0] < origin]
        if len(pre) < 96:          # less than a day of 15-min samples in the 3 days before the origin
            dropped["dart_no_data"].append(st)
            continue
        if dart_level_step(bg) > DART_STEP_M:
            dropped["dart_level_step_v4"].append(st)
        if dart_tide_step(bg) > DART_STEP_M:
            dropped["dart_level_step"].append(st)
            continue
        eta = station_series(ph, sc, "dart", [row])[0]
        if sc.get("kin") is not None:
            # the seafloor offset at the origin as the emulator expects it, the dynamic part timed by the rupture
            eta = station_series(ph, sc, "dart", [row], dynamic=True)[0] + eta[0]
        if disc_on:
            # the discrepancy acts on the dynamic part (a bottom-pressure sensor rides the seafloor: the emulator
            # removes the coseismic offset eta[0] itself)
            d = disc_draw(cfg, ph, index, "dart", f"dart:{st}", eta - eta[0])
            if d is not None:
                draws[f"dart:{st}"] = d
                eta = Dz.apply(eta - eta[0], d) + eta[0]
        dist = float(faults.gc_km(sc["hypo"][0], sc["hypo"][1], pos[0], pos[1]))
        nm = ph.dart_noise["stations"].get(st) or ph.dart_noise["pooled"]
        built = dartsim.emulate(origin, dist, sc["mw"], bg, origin + ph.store.t_s, eta, nm, ph.seismic,
                                seed_of("dart", cfg.season, cfg.seed, index, st))
        if not built["samples"]:
            dropped["dart_no_data"].append(st)
            continue
        if models is not None:
            models[st] = built["episodes_model"]
        darts.append(E.dart_doc(eid, origin_utc, meta, pos[0], pos[1], built, D1.LATENCY_S))
    return darts


def build_episode(cfg: SeasonConfig, ph: Physics, pool: RealDays, index: int) -> dict:
    t_wall = time.time()
    eid = episode_id(cfg.season, cfg.seed, index)
    dr = draw(cfg, index, ph.cat.n, len(pool.blocks))
    block = pool.blocks[dr["block"]]
    origin = pool.block_start(block) + 60.0 * dr["minute"]
    origin_utc = D.epoch_to_iso(origin)
    sc = scenario_of(cfg, ph, index, dr["row"])
    root = cfg.dir / "root"
    timing = {}
    draws: dict[str, dict] = {}            # station id -> discrepancy draw (decision 15, continued)
    disc_on = Dz.params_on(ph.disc)
    zd = ph.cat.meta.get("zone_disc") if cfg.mode == "catalogue" else None
    if zd:
        # the truth row's own zone draws (zonedisc): its outcomes are the truth, its zone gauges' records carry them
        x = ZD.zone_series(ph.store, ph.zones, sc["units"], sc["slip"])
        draws.update(ZD.row_draws(x, ph.zones, ph.disc["gauge"], zd["seed"], sc["catalogue_index"]))
    elif disc_on:
        for z in ph.zones:
            zid = zone_disc_id(z)
            if zid not in draws:
                i = ph.zones.index(z)
                d = disc_draw(cfg, ph, index, "gauge", zid, zone_series(ph, sc, i))
                if d is not None:
                    draws[zid] = d

    # step 3a: gauges (real raw + Tier-1 signal; V1's tide_agent from the real pre-origin record)
    t0 = time.time()
    gauges, dropped = [], {"gauge_no_data": [], "gauge_off_lattice": [], "gauge_no_receiver": [],
                           "dart_no_position": [], "dart_no_receiver": [], "dart_no_data": [], "dart_level_step": [],
                           "dart_level_step_v4": []}
    despiked: dict[str, int] = {}
    spike_steps = {"before": [], "after": []}
    noise: dict[str, dict] = {}             # gauge id -> its hidden noise entry (gauge_noise "model" or "gauss")
    for gid in sorted({g for g in ph.cat.gauge_ids if g}):
        if gid not in ph.rmap["gauge"]:
            dropped["gauge_no_receiver"].append(gid)
            continue
        rec = pool.gauge(block, gid, origin)
        if rec is None:
            dropped["gauge_no_data"].append(gid)
            continue
        t = np.asarray(rec["_grid"], np.float64)
        if not on_lattice(t, origin):
            dropped["gauge_off_lattice"].append(gid)
            continue
        if disc_on and gid not in draws:
            d = disc_draw(cfg, ph, index, "gauge", gid, gauge_series(ph, sc, gid))
            if d is not None:
                draws[gid] = d
        doc, nrec = gauge_record(cfg, ph, rec, gid, index, origin, gauge_signal(ph, sc, gid, t, origin, draws.get(gid)))
        gauges.append(doc)
        if nrec is not None:
            noise[gid] = nrec
        ds_ = rec.get("despike")
        if ds_:
            if ds_["n"]:
                despiked[gid] = ds_["n"]
            for k_ in ("before", "after"):
                if ds_[f"step_{k_}"]:
                    spike_steps[k_].append(gid)
    timing["gauges_s"] = time.time() - t0

    # step 3b: DARTs (real 15-min record + signal through the DART emulator)
    t0 = time.time()
    darts = episode_darts(cfg, ph, pool, index, eid, origin, origin_utc, sc, disc_on, draws, dropped)
    timing["darts_s"] = time.time() - t0

    # step 4: the product stream; step 5: truth
    # the hidden final solution (decision 15): every released solution scatters around it, not around the truth
    scen = O.magstream_scenario(sc["mw"], sc["hypo"], sc["geom"], origin)
    final, delta = MS.final_solution(scen, ph.layer, rng_of(cfg.seed, index, STREAM_FINAL))
    code = "v2" + hashlib.sha256(eid.encode()).hexdigest()[:8]
    comcat = MS.sample(final, ph.ms, seed_of("magstream", cfg.season, cfg.seed, index), code=code)
    if cfg.mode == "catalogue" and not ph.zi:
        truth = O.catalogue_truth(ph.cat, dr["row"], origin, eid)
    else:
        # a zone-int catalogue's row: the source is the row, the zone residual this episode's own draw
        truth = continuous_truth(ph, sc, origin, eid, draws if disc_on else None)
    files = E.write_event(root, eid, comcat, gauges, darts, truth)
    disc_row = None
    if disc_on:
        ddir = cfg.dir / "disc"
        ddir.mkdir(parents=True, exist_ok=True)
        blob = E.dumps({"episode_id": eid, "version": ph.disc["version"], "draws": draws})
        (ddir / f"{eid}.json").write_bytes(blob)
        disc_row = {"version": ph.disc["version"], "path": f"disc/{eid}.json", "sha256": sha256_bytes(blob),
                    "tau": {k: v["tau"] for k, v in sorted(draws.items())}}
    noise_row = None
    if cfg.gauge_noise in GN.LAWS:
        blob = noise_blob(ph, eid, noise)
        ndir = cfg.dir / "noise"
        ndir.mkdir(parents=True, exist_ok=True)
        (ndir / f"{eid}.json").write_bytes(blob)
        noise_row = {"version": GN.VERSION, "path": f"noise/{eid}.json", "sha256": sha256_bytes(blob),
                     "n_model": sum(r["status"] == "model" for r in noise.values()),
                     "n_real": sum(r["status"] == "real" for r in noise.values()),
                     "n_latent": sum(r.get("n_latent", 0) for r in noise.values()),
                     "n_null_tide": sum(r.get("n_null_tide", 0) for r in noise.values())}
    erow = E.event_row(eid, origin_utc, code, E.final_solution(comcat), zone=realday_zone(ph.zone))

    # step 6: oracle tables, from the files exactly as written (V2_SKIP_ORACLE=1: diagnostics only, no tables)
    t0 = time.time()
    if os.environ.get("V2_SKIP_ORACLE") == "1":
        return _finish(cfg, eid, index, sc, delta, block, origin_utc, erow, dropped, disc_row, gauges, darts, comcat,
                       files, None, None, timing, t_wall, despiked, spike_steps, noise_row)
    res, opath = oracle_tables(cfg, ph, load_event(root, erow), eid, index, origin, disc_on)
    timing["oracle_s"] = time.time() - t0
    return _finish(cfg, eid, index, sc, delta, block, origin_utc, erow, dropped, disc_row, gauges, darts, comcat,
                   files, res, opath, timing, t_wall, despiked, spike_steps, noise_row)


def oracle_tables(cfg: SeasonConfig, ph: Physics, ed, eid: str, index: int, origin: float, disc_on: bool):
    """Step 6: the episode's oracle tables from its files exactly as written -> (result, path of oracle/<eid>.npz).
    The generator calls it as each episode is built; ``label`` calls it later on an episode built with
    V2_SKIP_ORACLE=1. The zone-int oracle's conditional draws are seeded by the episode, so both give the same
    tables. With gauge_noise "model" the oracle reads the gauge noise models the generator stored (noise/)."""
    fits = O.stored_gauge_fits(cfg.dir / "noise" / f"{eid}.json") if cfg.gauge_noise in GN.LAWS else None
    if ph.zi:
        res = oracle_int(ph, ed, [ph.cat.n], index, cfg, gauge_fits=fits)[ph.cat.n]
    else:
        res = O.run_episode(ph.cat, ph.store, ed, ed.comcat, ph.ms, ph.rmap, ph.site_table, ph.gauge_cols,
                            ph.dart_noise, origin + 180.0, origin + 86400.0, layer=ph.layer,
                            disc=ph.disc if disc_on else None, zs=ph.zs, gauge_fits=fits)
    res.meta.update({"episode_id": eid, "mode": cfg.mode})
    commit = os.environ.get(CODE_COMMIT_ENV)
    if commit:                          # the pinned commit a relabel ran (set by its job; checked against the code there)
        res.meta["code_commit"] = commit
    return res, O.write_result(cfg.dir / "oracle" / f"{eid}.npz", res)


def oracle_row(eid: str, res, opath) -> dict:
    """The manifest row's ``oracle`` entry."""
    return {"path": f"oracle/{eid}.npz", "sha256": hindcast.sha256_file(opath), "n_streams": res.meta["n_streams"],
            "ess_min": float(np.min(res.tables["ess"]))}


def oracle_int(ph: Physics, ed, sizes, index: int, cfg: SeasonConfig, prune_nats: float = INT.PRUNE_NATS,
               log=None, gauge_fits: dict | None = None):
    """The integrated oracles (v2-oracle-0.8 with the season's ``dart_te``, ``refresh_any`` and ``gauge_mix``,
    0.8-no-mix without ``gauge_mix``, 0.8-marks with ``dart_te`` alone, else 0.8-no-te) of an episode of a zone-int catalogue, for each N in
    ``sizes``; the conditional zone draws are seeded by the episode."""
    origin = float(ed.origin)
    res, _ = INT.run_episode(ph.cat, ph.store, ed, ed.comcat, ph.ms, ph.rmap, ph.site_table, ph.dart_noise,
                             origin + 180.0, origin + 86400.0, ph.disc, ph.zprior, ph.zones, sizes=list(sizes),
                             prune_nats=prune_nats, layer=ph.layer, seed=seed_of("oracle-int", cfg.season, cfg.seed,
                                                                                 index), log=log, dart_te=cfg.dart_te,
                             refresh_any=cfg.refresh_any, gauge_mix=cfg.gauge_mix, gauge_fits=gauge_fits)
    return res


def _finish(cfg, eid, index, sc, delta, block, origin_utc, erow, dropped, disc_row, gauges, darts, comcat, files, res,
            opath, timing, t_wall, despiked=None, spike_steps=None, noise_row=None) -> dict:
    srow = {k: v for k, v in sc.items() if k not in ("units", "slip", "eps", "geom", "kin", "kin_scenario")}
    if sc.get("kin") is not None:
        srow["kinematics"] = sc["kin"].to_json()
    srow.update({"n_units": int(sc["units"].size), "eps_sha256": sha256_bytes(np.asarray(sc["eps"]).tobytes()),
                 "slip_sha256": sha256_bytes(np.asarray(sc["slip"]).tobytes()),
                 "final_error_delta": {k: round(v, 6) for k, v in delta.items()}})
    orow = None if res is None else oracle_row(eid, res, opath)
    row = {"episode_id": eid, "index": index, "season": cfg.season, "season_seed": cfg.seed, "mode": cfg.mode,
           "dry_run": cfg.dry_run, "generator_version": GENERATOR_VERSION, "scenario": srow,
           "real_day": {"block_id": block["block_id"], "origin_utc": origin_utc}, "event_row": erow,
           "dropped": dropped, "discrepancy": disc_row, "n_gauges": len(gauges), "n_darts": len(darts),
           "despiked": despiked or {}, "pre_origin_spike_steps": spike_steps or {"before": [], "after": []},
           "n_comcat_rows": len(comcat), "files": files, "oracle": orow}
    if noise_row is not None:
        row["gauge_noise"] = noise_row
    mdir = cfg.dir / "manifest.d"
    mdir.mkdir(parents=True, exist_ok=True)
    tmp = mdir / f".{eid}.json.tmp"           # written last and whole: a manifest row marks a finished episode
    tmp.write_bytes(E.dumps(row, indent=1))
    os.replace(tmp, mdir / f"{eid}.json")
    timing["total_s"] = time.time() - t_wall
    tdir = cfg.dir / "timing"
    tdir.mkdir(parents=True, exist_ok=True)
    (tdir / f"{eid}.json").write_text(json.dumps({"episode_id": eid, "index": index, **timing}) + "\n")
    return row


def load_event(root: Path, erow: dict) -> D.EventData:
    """V1's loader on one folder, with the events.json row given (events.json is written at the merge)."""
    edir = paths.event_dir(root, erow["event_id"])
    gauges = {g.gauge_id: g for g in (D.load_gauge_file(p) for p in sorted((edir / "gauges").glob("*.json")))}
    darts = {d.station: d for d in (D.load_dart_file(p) for p in sorted((edir / "dart").glob("*.json")))}
    return D.EventData(event=erow, path=edir, comcat=D.load_comcat(edir), bulletins=D.load_bulletins(edir),
                       gauges=gauges, darts=darts, travel_times=D.load_travel_times(edir))


def label_episode(cfg: SeasonConfig, ph: Physics, index: int) -> dict:
    """The oracle tables of an episode built with V2_SKIP_ORACLE=1 (step 6, run later): ``oracle_tables`` on the
    episode's files as written, then the manifest row gains its ``oracle`` entry (the row is rewritten last and
    whole). An episode whose row already has one is left alone. The origin is the one in the episode's files, which
    is the generator's (a whole minute of the real day)."""
    eid = episode_id(cfg.season, cfg.seed, index)
    mpath = cfg.dir / "manifest.d" / f"{eid}.json"
    row = json.loads(mpath.read_text())
    if row.get("oracle") is not None:
        return row
    t0 = time.time()
    ed = load_event(cfg.dir / "root", row["event_row"])
    res, opath = oracle_tables(cfg, ph, ed, eid, index, float(ed.origin), Dz.params_on(ph.disc))
    row["oracle"] = {**oracle_row(eid, res, opath),
                     "labelled": {"generator_version": GENERATOR_VERSION,
                                  "oracle_version": res.meta.get("oracle_version"),
                                  "code_commit": res.meta.get("code_commit")}}
    tmp = mpath.with_name(f".{eid}.json.tmp")
    tmp.write_bytes(E.dumps(row, indent=1))
    os.replace(tmp, mpath)
    tpath = cfg.dir / "timing" / f"{eid}.json"
    timing = json.loads(tpath.read_text()) if tpath.exists() else {"episode_id": eid, "index": index}
    timing["oracle_s"] = time.time() - t0
    timing["labelled"] = True
    tpath.parent.mkdir(parents=True, exist_ok=True)
    tpath.write_text(json.dumps(timing) + "\n")
    return row


# ============================================================================================ season

_W: dict = {}


def _init(cfg_json: dict, out: str) -> None:
    if "ph" in _W:                      # forked from a parent that loaded the inputs: share them
        return
    cfg = SeasonConfig(**{k: v for k, v in cfg_json.items() if k != "generator_version"}, out=out)
    _W["cfg"] = cfg
    _W["ph"] = Physics(cfg)
    _W["pool"] = RealDays(cfg.inputs["stations"], cfg.inputs["pool"])


def _job(index: int) -> tuple[int, str]:
    row = build_episode(_W["cfg"], _W["ph"], _W["pool"], index)
    return index, row["episode_id"]


def _label_job(index: int) -> tuple[int, str]:
    return index, label_episode(_W["cfg"], _W["ph"], index)["episode_id"]


def _context():
    """fork on Linux (workers share the parent's Green's functions and catalogue pages), spawn elsewhere."""
    return mp.get_context("fork" if sys.platform.startswith("linux") else "spawn")


def season_json(cfg: SeasonConfig) -> dict:
    h = {k: hindcast.sha256_file(v) for k, v in cfg.inputs.items()}
    h["catalogue"] = hindcast.sha256_file(cfg.catalogue)
    h["store"] = hindcast.sha256_file(cfg.store)
    return {**cfg.to_json(), "input_sha256": h}


def _executor(ctx, workers: int, cfg: SeasonConfig):
    return cf.ProcessPoolExecutor(workers, mp_context=ctx, initializer=_init, initargs=(cfg.to_json(), cfg.out))


def _cap(path: str | None, workers: int) -> int:
    """At most this many episodes in flight: min(workers, the first word of the --cap-file), read afresh (>= 1)."""
    if not path or not Path(path).exists():
        return workers
    w = Path(path).read_text().split()
    return max(1, min(workers, int(w[0]))) if w else workers


def _pool_pass(cfg: SeasonConfig, ctx, workers: int, todo: list[int], out: list[str], failed: dict,
               t0: float, cap_file: str | None = None, job=None) -> tuple[set[int], bool]:
    """One pool over the episodes ``todo``, one submitted per free worker (at most ``_cap`` in flight, re-read before
    each submission and at least once a minute). Returns (indices done, whether the pool broke: a worker died, e.g.
    out of memory, and the episodes in flight were lost)."""
    job = job or _job                    # looked up at call time (the tests replace _job)
    done: set[int] = set()
    nxt = 0
    with _executor(ctx, workers, cfg) as ex:
        futs: dict = {}
        while True:
            while len(futs) < _cap(cap_file, workers) and nxt < len(todo):
                futs[ex.submit(job, todo[nxt])] = todo[nxt]
                nxt += 1
            if not futs:
                return done, False
            fin, _ = cf.wait(futs, timeout=60 if cap_file else None, return_when=cf.FIRST_COMPLETED)
            for f in fin:
                i = futs.pop(f)
                try:
                    _, eid = f.result()
                except cf.BrokenExecutor:
                    log(f"the pool broke (a worker died) at episode {i}; in flight: {sorted([i, *futs.values()])}")
                    return done, True
                except Exception as e:  # noqa: BLE001  (one episode's error is logged; the others go on)
                    failed[i] = f"{type(e).__name__}: {e}"
                    log(f"episode {i}: FAILED" + (", no oracle tables" if job is _label_job else ", no manifest row") + "\n"
                        + "".join(traceback.format_exception(e)))
                    continue
                done.add(i)
                out.append(eid)
                el = time.time() - t0
                log(f"episode {i}: {eid} ({len(out)} done, {el:.0f} s, {len(todo) - nxt} not yet submitted)")


def generate(cfg: SeasonConfig, start: int, stop: int, workers: int = 1, pool: RealDays | None = None,
             restarts: int = 4, cap_file: str | None = None) -> list[str]:
    """Episodes [start, stop) of the season. An episode with a manifest row (written last, whole) is finished and
    skipped (season.json, checked first, pins the inputs and the generator version). An episode that raises is
    logged with its traceback and the others go on. With workers > 1, a pool that breaks (a dead worker) is started
    again with 3/4 of the workers for the episodes not done, at most ``restarts`` times; workers fork on Linux from
    this process with the inputs loaded (shared pages), spawn elsewhere. Exits non-zero listing the episodes
    without a manifest row, if any. ``cap_file``: at most its number of episodes in flight (``_cap``; on a shared
    machine the forked pool starts at its full size and the number running is raised or lowered as it runs)."""
    sj = season_json(cfg)
    check_oracle_inputs(cfg, sj["input_sha256"]["store"])
    cfg.dir.mkdir(parents=True, exist_ok=True)
    p = cfg.dir / "season.json"
    if p.exists() and json.loads(p.read_text()) != json.loads(E.dumps(sj)):
        raise SystemExit(f"{p} holds another season's inputs: use a new season name or directory")
    p.write_bytes(E.dumps(sj, indent=1))
    E.write_static(cfg.dir / "root")
    mdir = cfg.dir / "manifest.d"
    idx = [i for i in range(start, stop) if not (mdir / f"{episode_id(cfg.season, cfg.seed, i)}.json").exists()]
    if len(idx) < stop - start:
        log(f"{stop - start - len(idx)} of the episodes [{start}, {stop}) have a manifest row: skipped")
    t0 = time.time()
    out: list[str] = []
    failed: dict[int, str] = {}
    todo = idx
    if workers <= 1:
        ph = Physics(cfg)
        pool = pool or RealDays(cfg.inputs["stations"], cfg.inputs["pool"])
        for k, i in enumerate(idx, 1):
            try:
                out.append(build_episode(cfg, ph, pool, i)["episode_id"])
            except Exception as e:  # noqa: BLE001  (one episode's error is logged; the others go on)
                failed[i] = f"{type(e).__name__}: {e}"
                log(f"episode {i}: FAILED, no manifest row\n" + "".join(traceback.format_exception(e)))
                continue
            log(f"episode {i}: {out[-1]} ({k}/{len(idx)}, {time.time() - t0:.0f} s)")
        todo = []
    else:
        ctx = _context()
        if ctx.get_start_method() == "fork":
            _W.update(cfg=cfg, ph=Physics(cfg), pool=pool or RealDays(cfg.inputs["stations"], cfg.inputs["pool"]))
        w = workers
        for attempt in range(restarts + 1):
            done, broken = _pool_pass(cfg, ctx, w, todo, out, failed, t0, cap_file)
            todo = [i for i in todo if i not in done and i not in failed]
            if not broken or not todo:
                break
            if attempt < restarts:
                w = max(1, w * 3 // 4)
                log(f"starting the pool again with {w} workers for the {len(todo)} episodes not done")
    missing = sorted(set(failed) | set(todo))
    if missing:
        raise SystemExit(f"{len(missing)} episodes without a manifest row: {missing}"
                         + (f"; failed: {failed}" if failed else ""))
    return out


def new_seed_file(path: Path, season: str, adopt: Path | None = None, adopt_season: str = "") -> None:
    """A rebuilt season's private seed, drawn once (docs/v2/oracle.md, "Seeds are drawn once"): {"season", "seed"}
    written to ``path`` (mode 0600), which must not exist. ``adopt``: a season directory whose season.json seed is
    taken instead of a new draw; its season must be ``adopt_season`` (default: ``season``). The pilot season m2r3p
    adopts the seed of the v08-law pilot, which was built under the name m2r3. Every later build of the season reads
    the file (``rebuild --seed-file``); nothing else draws a rebuilt season's seed. Never printed."""
    p = Path(path)
    if p.exists():
        raise SystemExit(f"{p} exists: a season's seed is drawn once")
    if adopt is not None:
        sj = json.loads((Path(adopt) / "season.json").read_text())
        if sj.get("season") != (adopt_season or season):
            raise SystemExit(f"{adopt} is another season's directory")
        seed = int(sj["seed"])
        del sj
    else:
        seed = secrets.randbits(62)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump({"season": season, "seed": seed}, f)
    del seed


def read_seed_file(path: Path, season: str) -> int:
    """The seed in a season's seed file (``new_seed_file``), which must be this season's."""
    d = json.loads(Path(path).read_text())
    if d.get("season") != season or set(d) != {"season", "seed"}:
        raise SystemExit(f"{path} is not season {season}'s seed file")
    return int(d["seed"])


def rebuild_config(src_dir: Path, season: str, seed_file: Path, out: str = "",
                   gauge_noise: str = "gauss") -> SeasonConfig:
    """A new season with a released season's inputs (catalogue, store, stations, prior, oracle settings, episode
    count; its season.json) under a new name, with ``gauge_noise`` and the season's seed from its seed file
    (docs/v2/oracle.md, "Option A": the released seasons publish their truths, and a season's seed fixes each
    episode's real day, origin and scenario). The seed is never drawn here: it was drawn once into the seed file
    (``new_seed_file``), so a build under a later generator version keeps every episode's earthquake. A season.json
    already in the new directory must hold the same season and seed. Nothing is printed."""
    sj = json.loads((Path(src_dir) / "season.json").read_text())
    dst = Path(out) if out else SEASONS / season
    if dst.resolve() == Path(src_dir).resolve():
        raise SystemExit("rebuild writes a new season directory, never the released one")
    seed = read_seed_file(seed_file, season)
    p = dst / "season.json"
    if p.exists():
        cur = json.loads(p.read_text())
        if cur.get("season") != season:
            raise SystemExit(f"{p} belongs to another season")
        if int(cur["seed"]) != seed:
            raise SystemExit(f"{p} holds another seed than {seed_file}")
        del cur
    return _rebuilt(sj, season, seed, str(dst), gauge_noise)


def _rebuilt(sj: dict, season: str, seed: int, out: str, gauge_noise: str) -> SeasonConfig:
    """A released season's season.json as a new season's config: its inputs and settings, a new name and seed."""
    keep = {k: v for k, v in sj.items()
            if k not in ("generator_version", "input_sha256", "season", "seed", "gauge_noise", "out")}
    return SeasonConfig(season=season, seed=seed, out=out, gauge_noise=gauge_noise, **keep)


EQLIST_VERSION = "v2-eqlist-1"


def quake_list(src_dir: Path, season: str, seed_file: Path, n: int, catalogue: str = "") -> dict:
    """The earthquakes of a rebuilt season's first ``n`` episodes, without the seed (Tier 2's wave runs need nothing
    else): per episode its index, catalogue row, the physics catalogue's index, Mw and hypocentre (lat, lon, depth
    km). ``catalogue``: where the released season's catalogue is on this machine (default: its season.json path); it
    must hash to the season.json's. The list is a hidden truth of an unreleased season: never in git or a log."""
    sj = json.loads((Path(src_dir) / "season.json").read_text())
    cfg = _rebuilt(sj, season, read_seed_file(seed_file, season), "", "model")
    if cfg.mode != "catalogue":
        raise SystemExit(f"{src_dir}: a {cfg.mode}-mode season; the list is for catalogue mode")
    want, source = sj["input_sha256"]["catalogue"], sj["season"]
    del sj
    path = catalogue or cfg.catalogue
    if hindcast.sha256_file(path) != want:
        raise SystemExit(f"{path} is not the season's catalogue (sha256 differs from its season.json's)")
    cat = O.read_catalogue(path)
    eps = []
    for i in range(min(n, cfg.n)):
        row = quake_row(cfg, i, cat.n)
        eps.append({"index": i, "row": row, "catalogue_index": int(cat.index[row]), "mw": float(cat.mw[row]),
                    "hypo": [float(x) for x in cat.hypo[row]]})
    return {"version": EQLIST_VERSION, "season": season, "source_season": source,
            "catalogue": Path(cfg.catalogue).name, "catalogue_sha256": want, "truth_rows": cfg.truth_rows,
            "n_catalogue": int(cat.n), "episodes": eps}


def check_quake_list(lst: dict, season_dir: Path) -> dict:
    """A built season against its earthquake list: each listed episode's manifest row must hold the same row,
    catalogue index, Mw and hypocentre. Returns counts (and the indices that differ or have no row yet)."""
    cfg = season_config(Path(season_dir))
    if cfg.season != lst["season"]:
        raise SystemExit(f"{season_dir} is season {cfg.season}, the list is {lst['season']}'s")
    same, differ, missing = 0, [], []
    for e in lst["episodes"]:
        p = Path(season_dir) / "manifest.d" / f"{episode_id(cfg.season, cfg.seed, e['index'])}.json"
        if not p.exists():
            missing.append(e["index"])
            continue
        sc = json.loads(p.read_text())["scenario"]
        ok = (sc["row"] == e["row"] and sc["catalogue_index"] == e["catalogue_index"] and sc["mw"] == e["mw"]
              and [float(x) for x in sc["hypo"]] == e["hypo"])
        if ok:
            same += 1
        else:
            differ.append(e["index"])
    return {"same": same, "differ": differ, "missing": missing}


def nowave_export(season_dir: Path, indices: list[int], dest: Path, gauge_noise: str | None = None,
                  zone_only: bool = True, pool: RealDays | None = None) -> int:
    """No-wave twins of a generated season's episodes for the gauge false-signal test (docs/v2/oracle.md, "The gauge
    false-signal test"; the layout ``scripts/v2_gauge_fsig.py`` reads): per episode <dest>/<index>/gauges/ (each gauge
    record as ``build_episode`` writes it, with the wave set to 0: same dither, same noise model and noise stream),
    meta.json (gauge id -> file name), event_row.json and, with gauge_noise "model", noise.json (the twin's noise
    file, whose models the harness reads). ``gauge_noise``: the season's own mode when None ("real" exports the real
    day's record); ``zone_only``: the zone gauges only (the test's records). Returns the number of gauge files."""
    cfg = season_config(Path(season_dir))
    if gauge_noise is not None:
        cfg = replace(cfg, gauge_noise=gauge_noise)
    ph = Physics(cfg)
    pool = pool or RealDays(cfg.inputs["stations"], cfg.inputs["pool"])
    zset = {z["gauge"] for z in ph.zones if z.get("gauge")}
    n_files = 0
    for i in indices:
        eid = episode_id(cfg.season, cfg.seed, i)
        row = json.loads((Path(season_dir) / "manifest.d" / f"{eid}.json").read_text())
        dr = draw(cfg, i, ph.cat.n, len(pool.blocks))
        block = pool.blocks[dr["block"]]
        origin = pool.block_start(block) + 60.0 * dr["minute"]
        if D.epoch_to_iso(origin) != row["real_day"]["origin_utc"]:
            raise SystemExit(f"episode {i}: the origin differs from the manifest row's")
        out = Path(dest) / str(i)
        files, noise = {}, {}
        for gid in sorted({g for g in ph.cat.gauge_ids if g}):
            if (zone_only and gid not in zset) or gid not in ph.rmap["gauge"]:
                continue
            rec = pool.gauge(block, gid, origin)
            if rec is None:
                continue
            t = np.asarray(rec["_grid"], np.float64)
            if not on_lattice(t, origin):
                continue
            doc, nrec = gauge_record(cfg, ph, rec, gid, i, origin, np.zeros(t.size))
            name = paths.gauge_filename(gid)
            E._write(out / "gauges" / name, E.dumps(doc))
            files[gid] = name
            n_files += 1
            if nrec is not None:
                noise[gid] = nrec
        E._write(out / "meta.json", E.dumps({"index": i, "gauge_noise": cfg.gauge_noise, "files": files}, indent=1))
        E._write(out / "event_row.json", E.dumps(row["event_row"], indent=1))
        if cfg.gauge_noise in GN.LAWS:
            E._write(out / "noise.json", noise_blob(ph, eid, noise))
    return n_files


TIER2_OBS_VERSION = "v2-tier2-obs-1"
SUBST_KINDS = ("dart", "gauge", "zone")


class SubstStore:
    """The store with one source's waves given (Tier 2: GeoClaw's series on the store lattice, docs/v2/tier2.md,
    "Tier-2 observation files"): ``series_sparse`` of that source returns the given rows. A wave of any other source,
    and every other use of the Green's functions, raises, so nothing in the episode reads the linear store unseen."""

    def __init__(self, store, X: dict, units, slips):
        self.t_s, self.ids, self.n_src = store.t_s, store.ids, store.n_src
        self.X = X
        self.source = ([int(u) for u in units], [float(s) for s in slips])

    def series_sparse(self, units, slips, kind: str, rows=None) -> np.ndarray:
        if ([int(u) for u in units], [float(s) for s in slips]) != self.source:
            raise ValueError("SubstStore: a wave of another source was asked for")
        x = self.X[kind]
        return np.array(x if rows is None else x[list(rows)], dtype=np.float64)


def read_subst(path: Path, store) -> dict:
    """A substitution file: t_s (the store lattice), ids_<kind> (the store's rows) and X_<kind> [row, t] (m, finite)
    for kind in dart, gauge, zone; optional linear_kept_<kind>. Returns {"X", "sha256", "linear_kept"}."""
    data = Path(path).read_bytes()
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        if not np.array_equal(np.asarray(z["t_s"], np.float64), store.t_s):
            raise ValueError(f"{Path(path).name}: t_s is not the store lattice")
        X = {}
        for k in SUBST_KINDS:
            if [str(v) for v in z[f"ids_{k}"]] != list(store.ids[k]):
                raise ValueError(f"{Path(path).name}: ids_{k} are not the store's rows")
            x = np.asarray(z[f"X_{k}"], np.float64)
            if x.shape != (len(store.ids[k]), store.t_s.size) or not np.all(np.isfinite(x)):
                raise ValueError(f"{Path(path).name}: X_{k} is not [row, t] or not finite")
            X[k] = x
        kept = {k: np.asarray(z[f"linear_kept_{k}"]).tolist() for k in SUBST_KINDS if f"linear_kept_{k}" in z.files}
    return {"X": X, "sha256": hashlib.sha256(data).hexdigest(), "linear_kept": kept}


def tier2_build(season_dir: Path, indices: list[int], dest: Path, subst_of, pool: RealDays | None = None,
                series_truth: bool = True) -> list:
    """Tier-2 builds of a generated season's episodes (docs/v2/tier2.md, "Tier-2 observation files"): the generator
    unchanged, its input swapped. Each episode is built by ``build_episode`` exactly as the season built it, every
    random stream the same, with the true source's waves (``series_sparse``: every gauge, DART and zone series, so
    the records, the discrepancy draws on them and the truth) taken from ``subst_of(index)``'s file (``read_subst``)
    instead of the linear store. No oracle tables (V2_SKIP_ORACLE). ``dest`` becomes a season directory of these
    episodes (root/events, disc, noise, manifest.d, timing); the season's own directory is only read. A substitution
    file of the store's own linear series (the control) gives the season's files byte for byte (``tier2_compare``).
    The truth follows the waves only where the season computes it from them (a zone-int catalogue, or continuous
    mode); a plain catalogue's truth is its row's stored outcomes, so such a season is refused unless
    ``series_truth`` is False (the toy tests). Returns per episode {index, episode_id, subst_sha256, linear_kept}."""
    season_dir, dest = Path(season_dir), Path(dest)
    cfg0 = season_config(season_dir)
    if dest.resolve() == cfg0.dir.resolve():
        raise SystemExit("tier2: dest is the season itself")
    cfg = replace(cfg0, out=str(dest))
    ph = Physics(cfg0)
    if series_truth and cfg.mode == "catalogue" and not ph.zi:
        raise SystemExit("tier2: a plain catalogue's truth is its stored outcomes, not the substituted waves")
    pool = pool or RealDays(cfg.inputs["stations"], cfg.inputs["pool"])
    out = []
    prev = os.environ.get("V2_SKIP_ORACLE")
    os.environ["V2_SKIP_ORACLE"] = "1"
    try:
        for i in indices:
            eid = episode_id(cfg.season, cfg.seed, i)
            if (dest / "manifest.d" / f"{eid}.json").exists() or (dest / "root" / "events" / eid).exists():
                raise SystemExit(f"tier2: episode {i} is already built under {dest}")
            dr = draw(cfg, i, ph.cat.n, len(pool.blocks))
            sc = scenario_of(cfg, ph, i, dr["row"])
            if sc.get("kin") is not None:
                raise SystemExit(f"tier2: episode {i} has a timed rupture (not supported)")
            sub = read_subst(subst_of(i), ph.store)
            ph2 = copy.copy(ph)
            ph2.store = SubstStore(ph.store, sub["X"], sc["units"], sc["slip"])
            build_episode(cfg, ph2, pool, i)
            out.append({"index": i, "episode_id": eid, "subst_sha256": sub["sha256"], "linear_kept": sub["linear_kept"]})
    finally:
        if prev is None:
            os.environ.pop("V2_SKIP_ORACLE", None)
        else:
            os.environ["V2_SKIP_ORACLE"] = prev
    return out


def tier2_files(season_dir: Path, eid: str) -> dict[str, Path]:
    """An episode's files in a season directory, by name: events/<rel> (root/events/<id>/...), disc.json, noise.json."""
    sd = Path(season_dir)
    ev = sd / "root" / "events" / eid
    out = {f"events/{p.relative_to(ev).as_posix()}": p for p in sorted(ev.rglob("*")) if p.is_file()}
    for name, p in (("disc.json", sd / "disc" / f"{eid}.json"), ("noise.json", sd / "noise" / f"{eid}.json")):
        if p.exists():
            out[name] = p
    return out


def tier2_compare(season_dir: Path, dest: Path, indices: list[int]) -> dict:
    """A Tier-2 build's episodes against the season's own, byte for byte: per episode the files that are the same,
    differ, or are on one side only, and the manifest row's keys that differ (aside from generator_version, the
    building code's label, and oracle: a build writes no tables, a labelled season's row has its labels). The control
    must match in full."""
    cfg = season_config(Path(season_dir))
    out = {}
    for i in indices:
        eid = episode_id(cfg.season, cfg.seed, i)
        a, b = tier2_files(dest, eid), tier2_files(season_dir, eid)
        same = [k for k in sorted(a.keys() & b.keys()) if a[k].read_bytes() == b[k].read_bytes()]
        ra = json.loads((Path(dest) / "manifest.d" / f"{eid}.json").read_text())
        rb = json.loads((Path(season_dir) / "manifest.d" / f"{eid}.json").read_text())
        row_diff = sorted(k for k in ra.keys() | rb.keys()
                          if k not in ("generator_version", "oracle") and ra.get(k) != rb.get(k))
        out[i] = {"same": len(same), "differ": sorted(set(a.keys() & b.keys()) - set(same)),
                  "only_build": sorted(a.keys() - b.keys()), "only_season": sorted(b.keys() - a.keys()),
                  "row_differ": row_diff}
    return out


def tier2_identical(c: dict) -> bool:
    return not (c["differ"] or c["only_build"] or c["only_season"] or c["row_differ"])


# ---------------------------------------------------------------- DART-only rebuilds (docs/v2/tier2.md, "DART files")

DART_REBUILD_VERSION = "v2-dart-rebuild-1"
RUN_BASIS = "1-min run (no 15-s burst)"   # core.dart: the basis of a trigger taken from a burst-less 1-min run
DART_DROPPED = ("dart_no_position", "dart_no_receiver", "dart_no_data", "dart_level_step", "dart_level_step_v4")


def dart_rebuild(season_dir: Path, indices: list[int], dest: Path, built_dir: Path | None = None, subst_of=None,
                 pool: RealDays | None = None) -> list[dict]:
    """Rebuild only the DART files of built episodes with this code's emulator (``dartsim.VERSION``): step 3b of
    ``build_episode`` (``episode_darts``) run alone, from the episode's own draws. Nothing else is rebuilt.

    ``season_dir`` gives the season's config and inputs; ``built_dir`` (default ``season_dir``) holds the episodes
    whose DART files are replaced (a Tier-2 build's directory with ``subst_of``, whose waves replace the true source's
    as in ``tier2_build``). Writes under ``dest`` (never the season or the built directory, never over an episode
    already there): root/events/<id>/dart/<station>.json; dartmeta/<id>.json, each built station's emulator episodes
    (for ``dart_check``); and manifest.d/<id>.json last, the built row with its DART files' sha256 replaced and a
    ``dart_rebuild`` entry (the old sha256s). Raises unless the episode's real day, its DART discrepancy draws, its
    DARTs left out and its set of DART files are the built episode's own. With the built episodes' emulator the
    files come out byte for byte (``dart_compare``, the control)."""
    season_dir, dest = Path(season_dir), Path(dest)
    built = Path(built_dir) if built_dir else season_dir
    if dest.resolve() in (season_dir.resolve(), built.resolve()):
        raise SystemExit("dart-rebuild: dest is the season or the built directory")
    cfg = season_config(season_dir)
    ph = Physics(cfg)
    pool = pool or RealDays(cfg.inputs["stations"], cfg.inputs["pool"])
    disc_on = Dz.params_on(ph.disc)
    commit = os.environ.get(CODE_COMMIT_ENV)
    out = []
    for i in indices:
        eid = episode_id(cfg.season, cfg.seed, i)
        if (dest / "manifest.d" / f"{eid}.json").exists() or (dest / "root" / "events" / eid).exists():
            raise SystemExit(f"dart-rebuild: episode {i} is already under {dest}")
        row = json.loads((built / "manifest.d" / f"{eid}.json").read_text())
        dr = draw(cfg, i, ph.cat.n, len(pool.blocks))
        block = pool.blocks[dr["block"]]
        origin = pool.block_start(block) + 60.0 * dr["minute"]
        origin_utc = D.epoch_to_iso(origin)
        if {"block_id": block["block_id"], "origin_utc": origin_utc} != row["real_day"]:
            raise SystemExit(f"dart-rebuild: episode {i}'s real day is not its row's")
        sc = scenario_of(cfg, ph, i, dr["row"])
        php, sub_sha = ph, None
        if subst_of is not None:
            if sc.get("kin") is not None:
                raise SystemExit(f"dart-rebuild: episode {i} has a timed rupture (not supported)")
            sub = read_subst(subst_of(i), ph.store)
            php = copy.copy(ph)
            php.store = SubstStore(ph.store, sub["X"], sc["units"], sc["slip"])
            sub_sha = sub["sha256"]
        draws: dict[str, dict] = {}
        dropped: dict[str, list] = {k: [] for k in DART_DROPPED}
        models: dict[str, list] = {}
        darts = episode_darts(cfg, php, pool, i, eid, origin, origin_utc, sc, disc_on, draws, dropped, models)
        if dropped != {k: row["dropped"][k] for k in DART_DROPPED}:
            raise SystemExit(f"dart-rebuild: episode {i}'s DARTs left out are not its row's")
        if disc_on:
            old = json.loads((built / "disc" / f"{eid}.json").read_bytes())["draws"]
            if {k: v for k, v in old.items() if k.startswith("dart:")} != json.loads(E.dumps(draws)):
                raise SystemExit(f"dart-rebuild: episode {i}'s DART discrepancy draws are not its disc file's")
        rel = f"events/{eid}/dart/"
        old_files = {k: v for k, v in row["files"].items() if k.startswith(rel)}
        new_files = {f"{rel}{d['station']}.json": d for d in darts}
        if new_files.keys() != old_files.keys():
            raise SystemExit(f"dart-rebuild: episode {i}'s DART files are not its row's")
        new_sha = {k: E._write(dest / "root" / k, E.dumps(d)) for k, d in sorted(new_files.items())}
        E._write(dest / "dartmeta" / f"{eid}.json",
                 E.dumps({"episode_id": eid, "dartsim": dartsim.VERSION, "episodes_model": models}, indent=1))
        row2 = dict(row)
        row2["files"] = {k: new_sha.get(k, v) for k, v in row["files"].items()}
        row2["dart_rebuild"] = {"version": DART_REBUILD_VERSION, "dartsim": dartsim.VERSION, "code_commit": commit,
                                "subst_sha256": sub_sha, "n_files": len(new_sha),
                                "n_changed": sum(new_sha[k] != old_files[k] for k in new_sha), "old_sha256": old_files}
        mdir = dest / "manifest.d"
        mdir.mkdir(parents=True, exist_ok=True)
        tmp = mdir / f".{eid}.json.tmp"
        tmp.write_bytes(E.dumps(row2, indent=1))
        os.replace(tmp, mdir / f"{eid}.json")
        out.append({"index": i, "episode_id": eid, "n_files": len(new_sha),
                    "n_changed": row2["dart_rebuild"]["n_changed"]})
    return out


def _dart_files(root: Path, eid: str) -> dict[str, Path]:
    d = Path(root) / "root" / "events" / eid / "dart"
    return {p.name: p for p in sorted(d.glob("*.json"))} if d.exists() else {}


def dart_compare(built_dir: Path, dest: Path, indices: list[int], season_dir: Path | None = None) -> dict:
    """A DART-only rebuild against the built episodes' DART files, byte for byte, and its manifest rows against the
    built rows (only the DART files' sha256 and the ``dart_rebuild`` entry may differ). The control must match."""
    cfg = season_config(Path(season_dir or built_dir))
    out = {}
    for i in indices:
        eid = episode_id(cfg.season, cfg.seed, i)
        a, b = _dart_files(dest, eid), _dart_files(built_dir, eid)
        same = [k for k in sorted(a.keys() & b.keys()) if a[k].read_bytes() == b[k].read_bytes()]
        out[i] = {"same": len(same), "differ": sorted(set(a.keys() & b.keys()) - set(same)),
                  "only_build": sorted(a.keys() - b.keys()), "only_season": sorted(b.keys() - a.keys()),
                  "row_differ": _dart_row_differ(built_dir, dest, eid)}
    return out


def _dart_row_differ(built_dir: Path, dest: Path, eid: str) -> list[str]:
    """What in a rebuilt row differs from the built row beyond what may: the DART files' sha256 (as the files
    written) and ``dart_rebuild``."""
    ra = json.loads((Path(dest) / "manifest.d" / f"{eid}.json").read_text())
    rb = json.loads((Path(built_dir) / "manifest.d" / f"{eid}.json").read_text())
    bad = sorted(k for k in ra.keys() | rb.keys() if k not in ("files", "dart_rebuild") and ra.get(k) != rb.get(k))
    rel = f"events/{eid}/dart/"
    fa, fb = ra.get("files", {}), rb.get("files", {})
    if list(fa) != list(fb) or any(fa[k] != fb[k] for k in fa if not k.startswith(rel)):
        bad.append("files")
    bad += [f"files:{k.rsplit('/', 1)[-1]}" for k in fa if k.startswith(rel)
            and fa[k] != hashlib.sha256((Path(dest) / "root" / k).read_bytes()).hexdigest()]
    return bad


def _known_episodes(models: list[dict]) -> list[dict]:
    """The emulator's episodes as dartsim-4's release model takes them: start, trigger at its burst, end (epoch s)."""
    return [{"start": D1.epoch(e["start"]), "trigger": dartsim.burst_start(D1.epoch(e["trigger"])),
             "end": D1.epoch(e["end"])} for e in models]


def _own_release(t: float, known: list[dict], latency_s: float) -> tuple[float | None, int | None]:
    """When a 1-min sample at ``t`` may first be seen (the trigger of an episode it belongs to, or itself once that
    trigger has passed, plus the latency) and the episode that sets it (its order in ``known``); (None, None) outside
    every episode."""
    own = [(max(t, k["trigger"]), j) for j, k in enumerate(known) if k["start"] - 1.0 <= t <= k["end"] + 1.0]
    if not own:
        return None, None
    r, j = min(own)
    return r + latency_s, j


def trigger_basis_bad(doc: dict) -> int:
    """1 unless trigger_basis says "15-s burst" exactly when the file has a 15-s sample at trigger_utc (and no basis
    without a trigger), else 0."""
    tu, basis = doc.get("trigger_utc"), doc.get("trigger_basis")
    if tu is None:
        return int(basis is not None)
    t = D1.epoch(tu)
    burst = any(s[2] == 0.25 and abs(D1.epoch(s[0]) - t) < 0.5 for s in doc.get("samples", []))
    return int((basis == "15-s burst") != burst)


def dart_explain(old: dict, new: dict, models: list[dict]) -> dict:
    """Two DART files of one station made from the same rows, an old release model's and dartsim-4's, checked against
    the episodes the emulator built (``episodes_model``; ``_known_episodes``).

    Every row of the new file (changed or not):
    - a 1-min sample comes out at max(its time, the trigger of the episode covering it, the earliest if several) plus
      the latency, a 15-s sample at its time plus the latency (``release_bad`` otherwise, ``release_early`` among
      them if earlier); a 1-min sample no episode covers is ``outside_episodes``;
    - trigger_utc is ``_expected_trigger`` (``trigger_bad`` otherwise); trigger_basis says "15-s burst" exactly when a
      15-s sample is at trigger_utc (``trigger_basis_bad``).

    ``episodes_model`` keeps each trigger in whole seconds, but build_samples got the emulator's own time: a trigger
    less than 0.5 s after a 15-s sample time is stored on it, and its burst (``dartsim.burst_start``) then starts 15 s
    later than the stored time gives. So a stored trigger on the 15-s grid may stand for either burst start: the
    episodes are taken as the variant (each such trigger's burst at the stored time or 15 s later) with the fewest
    rows and triggers off, the stored times first on a tie (``known_trigger_plus15`` counts the episodes moved).

    Every changed row (same timestamp, any field different) must keep its height and mode (only the release moved:
    ``released_later``, ``released_earlier``; among the earlier ones ``withheld_before``, which the old model withheld
    to the end of the window, and ``held_to_later_trigger``, which it released only with a later trigger), or be the 15-min / 1-min swap the new release order makes at that timestamp: the kept
    sample is the one released first, the finer on a tie (``swap_to_15``, ``swap_to_1``). Anything else, a timestamp
    on one side only, or any other field changed (``header_differ``) is ``unexplained``.

    A changed trigger_utc / trigger_basis is counted by the old basis (``trigger_old_none``, ``trigger_old_run``,
    ``trigger_old_burst``) and listed in ``trigger_changes``. Also counted: the old file's 1-min samples released
    before their episode allows (``old_early``) and its trigger before the emulator's first own trigger at or after
    the origin (``old_trigger_early``), and a new trigger after that one (``trigger_late``, e.g. after a gap)."""
    known = _known_episodes(models)
    lat = float(new.get("latency_s", D1.LATENCY_S))
    best = _new_rows_check(new, known, lat)
    amb = [j for j, e in enumerate(models) if D1.epoch(e["trigger"]) % dartsim.DT15_S == 0.0]
    if (best["release_bad"] or best["trigger_bad"] or best["outside_episodes"]) and amb:
        subsets = ([[j for b, j in enumerate(amb) if m >> b & 1] for m in range(1, 1 << len(amb))]
                   if len(amb) <= 6 else [amb])
        for sub in subsets:
            kv = [dict(k, trigger=k["trigger"] + dartsim.DT15_S) if j in sub else k for j, k in enumerate(known)]
            r = _new_rows_check(new, kv, lat)
            r["known_trigger_plus15"] = len(sub)
            cost = lambda x: (x["release_bad"] + x["trigger_bad"] + x["outside_episodes"], x["known_trigger_plus15"])
            if cost(r) < cost(best):
                best = r
    known = best.pop("known")
    res = {"rows": len(new.get("samples", [])), "changed": 0, "released_later": 0, "released_earlier": 0,
           "withheld_before": 0, "held_to_later_trigger": 0, "swap_to_15": 0, "swap_to_1": 0, "unexplained": 0, "header_differ": 0, **best,
           "old_early": 0, "trigger_changed": 0, "trigger_old_none": 0, "trigger_old_run": 0, "trigger_old_burst": 0,
           "trigger_late": 0, "examples": [], "trigger_changes": []}
    trig_keys = ("samples", "trigger_utc", "trigger_basis")
    ha = {k: v for k, v in old.items() if k not in trig_keys}
    hb = {k: v for k, v in new.items() if k not in trig_keys}
    if ha != hb:
        res["header_differ"] = 1
        res["unexplained"] += 1
        res["examples"].append({"kind": "header",
                                "keys": sorted(k for k in ha.keys() | hb.keys() if ha.get(k) != hb.get(k))})
    origin = D1.epoch(new["origin_utc"])
    tm = lambda x: None if x is None else round((x - origin) / 60.0, 2)
    to = D1.epoch(old["trigger_utc"]) if old.get("trigger_utc") else None
    tn = D1.epoch(new["trigger_utc"]) if new.get("trigger_utc") else None
    own = [k["trigger"] for k in known if k["trigger"] >= origin - 0.5]
    first_own = min(own) if own else None
    res["trigger_late"] = int(tn is not None and first_own is not None and tn > first_own + 0.5)
    res["old_trigger_early"] = int(to is not None and (first_own is None or to < first_own - 0.5))
    res["trigger_basis_bad"] = trigger_basis_bad(new)
    res["old_trigger_basis_bad"] = trigger_basis_bad(old)
    if (old.get("trigger_utc"), old.get("trigger_basis")) != (new.get("trigger_utc"), new.get("trigger_basis")):
        res["trigger_changed"] += 1
        ob = old.get("trigger_basis")
        kind = {None: "trigger_old_none", RUN_BASIS: "trigger_old_run", "15-s burst": "trigger_old_burst"}.get(ob)
        if kind is None:
            kind = "trigger_old_other"
            res[kind] = res.get(kind, 0) + 1
        else:
            res[kind] += 1
        res["trigger_changes"].append({"kind": kind, "old_min": tm(to), "old_basis": ob, "new_min": tm(tn),
                                       "new_basis": new.get("trigger_basis"), "first_own_min": tm(first_own),
                                       "ok": not best["trigger_bad"]})
    for t_, _h, mode, rel in old.get("samples", []):
        if mode == 1.0:
            r, _ = _own_release(D1.epoch(t_), known, lat)
            res["old_early"] += r is not None and D1.epoch(rel) < r - 0.5
    A = {s[0]: s for s in old.get("samples", [])}
    B = {s[0]: s for s in new.get("samples", [])}
    if A.keys() != B.keys():
        res["unexplained"] += 1
        res["examples"].append({"kind": "timestamps", "only_old": len(A.keys() - B.keys()),
                                "only_new": len(B.keys() - A.keys())})
    withheld = origin + D1.WINDOW_AFTER_S + lat
    for t_ in sorted(A.keys() & B.keys()):
        o, n = A[t_], B[t_]
        if o == n:
            continue
        res["changed"] += 1
        t = D1.epoch(t_)
        ro, rn = D1.epoch(o[3]), D1.epoch(n[3])
        if o[1:3] == n[1:3]:
            if rn > ro + 0.5:
                res["released_later"] += 1
            elif rn < ro - 0.5:
                res["released_earlier"] += 1
                res["withheld_before"] += abs(ro - withheld) < 0.5
                res["held_to_later_trigger"] += any(k["trigger"] > t + 0.5 and abs(ro - k["trigger"] - lat) < 0.5
                                                    for k in known)
            else:
                res["unexplained"] += 1     # a release string that differs by less than a second
            continue
        r1, _ = _own_release(t, known, lat)
        if o[2] == 1.0 and n[2] == 15.0 and r1 is not None and rn < r1 - 0.5:
            res["swap_to_15"] += 1          # the 1-min sample there now comes out after the 15-min one
        elif o[2] == 15.0 and n[2] == 1.0 and rn <= ro + 0.5:
            res["swap_to_1"] += 1           # the 1-min sample there now comes out first (or with it: the finer)
        else:
            res["unexplained"] += 1
            if len(res["examples"]) < 5:
                res["examples"].append({"kind": "row", "t_min": tm(t), "modes": [o[2], n[2]],
                                        "height_same": o[1] == n[1],
                                        "release_min_after_t": [round((ro - t) / 60.0, 2), round((rn - t) / 60.0, 2)]})
    return res


def _new_rows_check(new: dict, known: list[dict], lat: float) -> dict:
    """The new file's own rows against the episodes (``dart_explain``): release_bad (a 15-min sample off its batch
    release counted too), release_early, outside_episodes, trigger_bad, trigger_hidden_backfill, and ``known``."""
    r = {"release_bad": 0, "release_early": 0, "outside_episodes": 0, "trigger_bad": 0, "trigger_hidden_backfill": 0,
         "known_trigger_plus15": 0, "known": known}
    for t_, _h, mode, rel in new.get("samples", []):
        t, rl = D1.epoch(t_), D1.epoch(rel)
        if mode == 0.25:
            want = t + lat
        elif mode == 1.0:
            want, _ = _own_release(t, known, lat)
            if want is None:
                r["outside_episodes"] += 1
                continue
        else:
            want = (math.floor(t / D1.BATCH_S) + 1) * D1.BATCH_S + lat
        if abs(rl - want) >= 0.5:
            r["release_bad"] += 1
            r["release_early"] += rl < want
    got = D1.epoch(new["trigger_utc"]) if new.get("trigger_utc") else None
    want, alt = _expected_trigger(new, known, lat)
    ok = lambda x: (x is None) == (got is None) and (x is None or abs(x - got) < 0.5)
    r["trigger_bad"] = int(not ok(want) and not (alt is not None and ok(alt)))
    r["trigger_hidden_backfill"] = int(not ok(want) and alt is not None and ok(alt))
    return r


def _expected_trigger(doc: dict, known: list[dict], lat: float) -> tuple[float | None, float | None]:
    """trigger_utc as build_samples sets it from the emulator's episodes (core.dart ``_known_episodes``), read back
    from the file: an episode's trigger is the earliest max(time, its trigger) over its event-mode samples (those
    within its start - 1 s and end + 1 s), and the candidates are these and the starts of the 15-s groups from its
    trigger to its end, the first one at or after the origin and within the search window (None if there is none).

    The file keeps one sample per timestamp, so a 1-min back-fill minute released after the 15-min sample there is
    not in it; it would set its episode's trigger to the trigger itself. Where such a minute may be missing (a
    15-min sample at or before the trigger, inside the episode, released before trigger + latency) and no
    event-mode sample is at or before the trigger, the second value is the trigger with that minute (else None)."""
    origin = D1.epoch(doc["origin_utc"])
    S = [(D1.epoch(s[0]), s[2], D1.epoch(s[3])) for s in doc.get("samples", [])]
    groups = [g for g, _ in D1._groups(sorted(t for t, m, _ in S if m == 0.25), D1.BURST_GAP_S)]
    lo, hi = origin, origin + D1.TRIGGER_SEARCH_S
    out = []
    for hidden in (False, True):
        cands = []
        for k in known:
            a, b = k["start"] - 1.0, k["end"] + 1.0
            ev = [max(t, k["trigger"]) for t, m, _ in S if m != 15.0 and a <= t <= b]
            if hidden and not any(x <= k["trigger"] for x in ev) and any(
                    m == 15.0 and a <= t <= k["trigger"] and rl < k["trigger"] + lat for t, m, rl in S):
                ev.append(k["trigger"])
            if ev:
                cands.append(min(ev))
                cands += [g for g in groups if k["trigger"] - 1.0 <= g <= b]
        c = [x for x in cands if lo <= x <= hi]
        out.append(min(c) if c else None)
    return out[0], (out[1] if out[1] != out[0] else None)


def dart_check(built_dir: Path, dest: Path, indices: list[int], season_dir: Path | None = None) -> dict:
    """A DART-only rebuild against the built episodes: ``dart_explain`` for every DART file (an unchanged file is
    still checked for early releases) and the manifest rows as in ``dart_compare``. Returns per episode the counts,
    and their totals."""
    cfg = season_config(Path(season_dir or built_dir))
    per, tot = {}, {}
    for i in indices:
        eid = episode_id(cfg.season, cfg.seed, i)
        a, b = _dart_files(built_dir, eid), _dart_files(dest, eid)
        models = json.loads((Path(dest) / "dartmeta" / f"{eid}.json").read_text())["episodes_model"]
        r = {"files": len(b), "files_changed": 0, "files_one_side": len(a.keys() ^ b.keys()),
             "row_differ": _dart_row_differ(built_dir, dest, eid), "examples": []}
        for k in sorted(a.keys() & b.keys()):
            x, y = a[k].read_bytes(), b[k].read_bytes()
            r["files_changed"] += x != y
            e = dart_explain(json.loads(x), json.loads(y), models.get(k[:-5], []))
            r["examples"] += [dict(v, station=k[:-5]) for v in e.pop("examples")][: max(0, 5 - len(r["examples"]))]
            r.setdefault("trigger_changes", []).extend(dict(v, station=k[:-5]) for v in e.pop("trigger_changes"))
            for c, v in e.items():
                r[c] = r.get(c, 0) + v
        per[i] = r
        for c, v in r.items():
            if isinstance(v, int):
                tot[c] = tot.get(c, 0) + v
        tot["episodes"] = tot.get("episodes", 0) + 1
        tot["episodes_changed"] = tot.get("episodes_changed", 0) + bool(r["files_changed"])
        tot["rows_differ"] = tot.get("rows_differ", 0) + bool(r["row_differ"])
    return {"episodes": per, "totals": tot}


def dart_check_passes(tot: dict) -> bool:
    """Every sample of every new file at its own release and inside an episode, every trigger_utc and trigger_basis
    as the episodes set them, every change explained, nothing on one side only, no row out of place."""
    return not any(tot.get(k, 0) for k in ("unexplained", "header_differ", "release_bad", "outside_episodes",
                                           "files_one_side", "rows_differ", "trigger_bad", "trigger_basis_bad"))


def season_config(season_dir: Path) -> SeasonConfig:
    """The season's SeasonConfig from its season.json (written where it was generated: the inputs are its paths)."""
    sj = json.loads((season_dir / "season.json").read_text())
    return SeasonConfig(**{k: v for k, v in sj.items() if k not in ("generator_version", "input_sha256")},
                        out=str(season_dir))


def label(season_dir: Path, start: int = 0, stop: int | None = None, workers: int = 1,
          cap_file: str | None = None, restarts: int = 4) -> list[str]:
    """The oracle tables of the episodes [start, stop) built with V2_SKIP_ORACLE=1 (``label_episode``); episodes
    without a manifest row are not built yet and are skipped, those with tables are left alone. The season's inputs
    must hash to its season.json's (the catalogue and the store included), and the catalogue must pass the oracle's
    check (``check_oracle_inputs``, without the skip). The episode files keep the generator version that wrote them;
    each labelled row records the code that labelled it (its generator and oracle versions, and the commit a
    relabel's job sets in TSUNAMISIM_CODE_COMMIT). Exits non-zero listing the episodes that failed."""
    cfg = season_config(season_dir)
    sj = json.loads((season_dir / "season.json").read_text())
    now = season_json(cfg)["input_sha256"]
    bad = sorted(k for k in set(now) | set(sj["input_sha256"]) if now.get(k) != sj["input_sha256"].get(k))
    if bad:
        raise SystemExit(f"{season_dir}: inputs differ from season.json's: {bad}")
    skip = os.environ.pop("V2_SKIP_ORACLE", None)
    try:
        check_oracle_inputs(cfg, now["store"])
    finally:
        if skip is not None:
            os.environ["V2_SKIP_ORACLE"] = skip
    mdir = season_dir / "manifest.d"
    stop = cfg.n if stop is None else min(stop, cfg.n)
    todo = []
    for i in range(start, stop):
        mp_ = mdir / f"{episode_id(cfg.season, cfg.seed, i)}.json"
        if mp_.exists() and json.loads(mp_.read_text()).get("oracle") is None:
            todo.append(i)
    log(f"label [{start}, {stop}): {len(todo)} episodes without oracle tables")
    t0 = time.time()
    out: list[str] = []
    failed: dict[int, str] = {}
    if workers <= 1:
        ph = Physics(cfg)
        for k, i in enumerate(todo, 1):
            try:
                out.append(label_episode(cfg, ph, i)["episode_id"])
            except Exception as e:  # noqa: BLE001  (one episode's error is logged; the others go on)
                failed[i] = f"{type(e).__name__}: {e}"
                log(f"episode {i}: FAILED, no oracle tables\n" + "".join(traceback.format_exception(e)))
                continue
            log(f"episode {i}: {out[-1]} labelled ({k}/{len(todo)}, {time.time() - t0:.0f} s)")
        todo = []
    else:
        ctx = _context()
        if ctx.get_start_method() == "fork":
            _W.update(cfg=cfg, ph=Physics(cfg))
        w = workers
        for attempt in range(restarts + 1):
            done, broken = _pool_pass(cfg, ctx, w, todo, out, failed, t0, cap_file, job=_label_job)
            todo = [i for i in todo if i not in done and i not in failed]
            if not broken or not todo:
                break
            if attempt < restarts:
                w = max(1, w * 3 // 4)
                log(f"starting the pool again with {w} workers for the {len(todo)} episodes not labelled")
    missing = sorted(set(failed) | set(todo))
    if missing:
        raise SystemExit(f"{len(missing)} episodes without oracle tables: {missing}"
                         + (f"; failed: {failed}" if failed else ""))
    return out


def merge(season_dir: Path) -> dict:
    rows = [json.loads(p.read_text()) for p in sorted((season_dir / "manifest.d").glob("*.json"))]
    rows.sort(key=lambda r: r["index"])
    root = season_dir / "root"
    static = E.write_static(root)
    ev_sha = E.write_events_index(root, [r["event_row"] for r in rows])
    sj = json.loads((season_dir / "season.json").read_text())
    man = {"season": sj, "n_episodes": len(rows), "dry_run": bool(sj.get("dry_run")),
           "root_files": {"events.json": ev_sha, **static}, "episodes": rows}
    (season_dir / "manifest.json").write_bytes(E.dumps(man, indent=1))
    D.load_events(root)
    D.load_zones(root)
    return man


# ============================================================================================ oracle catalogue

def pack_units(unit_dir: Path, receivers: list[dict], units: list[int], out: Path) -> Path:
    """A sub-store from the unit runs present (dry runs): G_<kind> (len(units), n_rec, n_t) in store row order."""
    idx = {k: [n for n, r in enumerate(receivers) if r["kind"] == k] for k in greens.KINDS}
    first, _ = greens.read_unit(greens.unit_path(unit_dir, units[0]))
    n_t = first.shape[1]
    stacks = {k: np.zeros((len(units), len(idx[k]), n_t), np.float32) for k in greens.KINDS}
    for j, u in enumerate(units):
        eta, _ = greens.read_unit(greens.unit_path(unit_dir, u))
        for k in greens.KINDS:
            stacks[k][j] = eta[idx[k]]
    arrays = {f"G_{k}": stacks[k] for k in greens.KINDS}
    arrays.update({f"ids_{k}": np.array([receivers[n]["id"] for n in idx[k]]) for k in greens.KINDS})
    arrays["t_s"] = 60.0 * np.arange(n_t)
    arrays["units"] = np.asarray(units, np.int64)
    out.parent.mkdir(parents=True, exist_ok=True)
    hindcast._write_npz(out, arrays)
    return out


def build_catalogue(cat_dir: Path, store_path: Path, out: Path, receivers_path: Path, dry_units: Path | None = None,
                    max_n: int | None = None, workers: int = 1, zone_disc: Path | None = None,
                    zone_int: Path | None = None) -> dict:
    zone = ZONE
    if dry_units is None and Path(store_path).exists():       # a full store's unit count names its basis
        zone = zone_of(store_n_src(store_path))
    basis = faults.load_basis(basis_of(zone))
    params = prior.load_params(zone)
    rdoc = json.loads(receivers_path.read_text())
    receivers = rdoc["receivers"]
    site_grid = site_grid_of(rdoc)           # the season's generator checks it against its own receivers' grid
    table = prior.load_site_table(params, site_grid)
    sc = hindcast.read_npz(cat_dir / "scenarios.npz")
    meta = json.loads(sc.pop("meta").tobytes().decode())
    etas = hindcast.read_npz(cat_dir / "etas.npz")["eta_s"]
    n = len(sc["mw"])
    keep = np.arange(n)
    remap = None
    info = {"source": str(cat_dir), "n_source": int(n), "dry_run": dry_units is not None}
    if dry_units is not None:
        have = sorted(int(p.stem.split("_")[1]) for p in dry_units.glob("unit_*.npz"))
        hs = set(have)
        ok = [i for i in range(n) if all(int(u) in hs for u in C.scenario_slip(sc, i)[0])]
        keep = np.asarray(ok[: max_n or len(ok)], np.int64)
        pack_units(dry_units, receivers, have, store_path)
        remap = {u: j for j, u in enumerate(have)}
        info.update({"dry_run_units": len(have), "n_covered": len(ok)})
    elif store_unit_rows(store_path) is not None:      # an existing dry-run sub-store: use it as it is
        remap = store_unit_rows(store_path)
        ok = [i for i in range(n) if all(int(u) in remap for u in C.scenario_slip(sc, i)[0])]
        keep = np.asarray(ok[: max_n or len(ok)], np.int64)
        info.update({"dry_run": True, "dry_run_units": len(remap), "n_covered": len(ok)})
    elif max_n:
        keep = keep[:max_n]
    store = greens.GreensStore(store_path, kinds=("gauge", "zone"))
    zones = C.zone_table(store.ids)
    units, slips, ptr = [], [], [0]
    for i in keep:
        u, s = C.scenario_slip(sc, int(i))
        u = np.array([remap[int(x)] for x in u], np.int64) if remap else np.asarray(u, np.int64)
        units.append(u)
        slips.append(np.asarray(s, np.float64))
        ptr.append(ptr[-1] + u.size)
    sub = {k: np.asarray(sc[k])[keep] for k in C.SCEN_FIELDS if k in sc}
    sub.update({"index": np.asarray(sc["index"])[keep], "indptr": np.asarray(ptr, np.int64),
                "units": np.concatenate(units), "slip_m": np.concatenate(slips)})
    zg = [z["gauge"] for z in zones]
    extras = [g["gauge_id"] for g in json.loads((paths.data_root(None) / "gauges_extra.json").read_text())]
    gauge_ids = zg + [g for g in extras if g not in zg]
    eps = np.stack([C.site_eps(params, meta["seed"], int(i), len(gauge_ids)) for i in sub["index"]])
    out_path = cat_dir / "outcomes.npz"
    zd_meta = None
    zi_meta = None
    if zone_int is not None:
        # v2-oracle-0.4: the zone residual (site terms and the zone gauges' discrepancy) is drawn per episode and
        # integrated by the oracle, so the rows carry no outcomes and no site terms; the oracle's prior predictive
        # is the catalogue's packed prior draws (zoneint.build_prior)
        if remap is not None:
            raise SystemExit("--zone-int needs the full store")
        disc = Dz.load_params(zone_int)
        nz = len(zones)
        oc = {"H2": np.zeros((keep.size, nz)), "Z": np.zeros((keep.size, nz)), "T_z": np.zeros((keep.size, nz)),
              "T_end": np.full((keep.size, nz, 3), np.nan), "observed": np.ones((keep.size, nz), bool),
              "censored": np.zeros((keep.size, nz), bool)}
        eps = np.zeros_like(eps)
        fg = np.array([prior.site_factor(table, z["gauge"]) if z["gauge"] else 1.0 for z in zones])
        zi_meta = {"version": "v2-zoneint-1", "discrepancy": disc["version"],
                   "discrepancy_sha256": hindcast.sha256_file(zone_int),
                   "params_revision": disc["doc"].get("params_revision", 0), "sigma_eps": prior.site_sigma(params),
                   "prior_dir": out.with_name(out.stem + "_zoneprior").name, "M0": ZI.M0}
    elif zone_disc is not None:
        # every row carries its own zone discrepancy (zonedisc; the catalogue-truth convergence experiment)
        if remap is not None:
            raise SystemExit("--zone-disc needs the full store")
        disc = Dz.load_params(zone_disc)
        series = out.with_name(out.stem + "_zone_series.npy")
        t0 = time.time()
        oc, zinfo = ZD.build(store_path, zones, sub, etas[keep], eps[:, :len(zones)], table, disc["gauge"],
                             meta["seed"], series, workers=workers, log=log)
        np.savez(ZD.rows_path(series), **zinfo)
        info["outcomes_s"] = round(time.time() - t0, 1)
        zd_meta = ZD.meta(disc, hindcast.sha256_file(zone_disc), meta["seed"], zones, series.name, len(keep))
        zd_meta["series_sha256"] = ZD.sha256_file(series)
        zd_meta["rows_sha256"] = hindcast.sha256_file(ZD.rows_path(series))
    elif out_path.exists() and remap is None:
        oc = hindcast.read_npz(out_path)
        oc.pop("meta", None)
        oc = {k: np.asarray(v)[keep] for k, v in oc.items()}
        if not np.allclose(oc["eps"], eps[:, :len(zones)], atol=1e-6):
            raise SystemExit("outcomes.npz site terms differ from catalogue.site_eps: the eps streams disagree")
    else:
        t0 = time.time()
        oc = C.outcomes(store, zones, sub, etas[keep], eps[:, :len(zones)], table)
        info["outcomes_s"] = round(time.time() - t0, 1)
    sub_basis = basis if remap is None else _SubBasis(basis, sorted(remap, key=remap.get))
    tag = f"{cat_dir.name}{'-dry' if remap is not None else ''}{'-zd' if zd_meta else ''}"
    cmeta = {"catalogue_meta": meta, **info, "store_sha256": hindcast.sha256_file(store_path), "site_grid": site_grid}
    if zd_meta:
        cmeta["zone_disc"] = zd_meta
    if zi_meta:
        cmeta["zone_int"] = zi_meta
        tag += "-zi"
    cat = O.catalogue_from_arrays(tag, sub, oc, sub_basis, [z["zone_id"] for z in zones], gauge_ids, eps,
                                  meta=cmeta)
    if zi_meta:
        pinfo = ZI.build_prior(cat, store_path, etas[keep], zones, fg, disc["gauge"], prior.site_sigma(params),
                               out.with_name(out.stem + "_zoneprior"), meta["seed"], workers=workers, log=log,
                               meta={"catalogue_tag": tag})
        info["zone_prior"] = {k: pinfo[k] for k in ("series_computed", "seconds", "M")}
    O.write_catalogue(out, cat)
    info.update({"n": cat.n, "digest": cat.digest(), "out": str(out)})
    return info


class _SubBasis:
    """The unit sources a dry-run sub-store holds, re-indexed 0..k-1."""

    def __init__(self, basis, units: list[int]):
        self.sources = [basis.sources[u] for u in units]
        self.n = len(units)


# ============================================================================================ CLI

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("catalogue")
    c.add_argument("--catalogue-dir", required=True)
    c.add_argument("--store", required=True, help="packed greens.npz (written there with --dry-run-units)")
    c.add_argument("--out", required=True)
    c.add_argument("--receivers", default="", help="the store's receivers file (default: its manifest's)")
    c.add_argument("--dry-run-units", default=None)
    c.add_argument("--max-n", type=int, default=None)
    c.add_argument("--zone-disc", default=None, help="discrepancy params: every row carries its own zone discrepancy")
    c.add_argument("--zone-int", default=None, help="discrepancy params: the zone residual is integrated by the oracle "
                                                    "(v2-oracle-0.4): no outcomes, the packed prior draws instead")
    c.add_argument("--workers", type=int, default=1)
    g = sub.add_parser("generate")
    g.add_argument("--season", required=True)
    g.add_argument("--seed", type=int, required=True)
    g.add_argument("--n", type=int, required=True)
    g.add_argument("--catalogue", required=True)
    g.add_argument("--store", required=True)
    g.add_argument("--mode", default="continuous", choices=["continuous", "catalogue"],
                   help="continuous (decision 8, the default) or catalogue (truth is a catalogue row)")
    g.add_argument("--truth-rows", type=int, default=0, help="catalogue mode: truths from the first rows only")
    g.add_argument("--start", type=int, default=0)
    g.add_argument("--stop", type=int, default=None)
    g.add_argument("--workers", type=int, default=1)
    g.add_argument("--cap-file", default=None, help="at most this file's number of episodes in flight, read again as "
                                                    "it runs (a shared machine)")
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--dart-te", action=argparse.BooleanOptionalAction, default=True,
                   help="zone-int oracle: the DART tide error (the default); --no-dart-te: v2-oracle-0.8-no-te "
                        "(a season begun without it resumes only with it)")
    g.add_argument("--refresh-any", action=argparse.BooleanOptionalAction, default=True,
                   help="zone-int oracle: conditional zone draws refreshed at any minute a set's ESS falls below "
                        "half its draws (the default; needs --dart-te); --no-refresh-any: at the "
                        "15-min marks only (0.8-marks; a season begun without it resumes only with it)")
    g.add_argument("--gauge-mix", action=argparse.BooleanOptionalAction, default=True,
                   help="zone-int oracle: the gauge innovations a Gaussian scale mixture fitted on the real-day pool "
                        "(v2-oracle-0.8, the default; needs --refresh-any); --no-gauge-mix: Gaussian (0.8-no-mix; a "
                        "season begun without it resumes only with it)")
    g.add_argument("--out", default="")
    g.add_argument("--receivers", default="", help="the store's receivers file (default: its manifest's, "
                                                   "data/v2/greens/<tag>_manifest.json; else the 8' (c2) file)")
    g.add_argument("--stations", default="", help="the real-day stations file (default: the store's zone's, "
                                                  "data/v2/realdays/stations[_<zone>].json)")
    g.add_argument("--prior-params", default="",
                   help="a prior params file or name (e.g. kuril_kamchatka_kinematic) instead of the zone's own; its "
                        "kinematic block, if on, times the truth's rupture")
    lb = sub.add_parser("label", help="the oracle tables of episodes built with V2_SKIP_ORACLE=1")
    lb.add_argument("--season", required=True)
    lb.add_argument("--out", default="")
    lb.add_argument("--start", type=int, default=0)
    lb.add_argument("--stop", type=int, default=None)
    lb.add_argument("--workers", type=int, default=1)
    lb.add_argument("--cap-file", default=None)
    sd_ = sub.add_parser("seed", help="draw a rebuilt season's private seed once, into its seed file")
    sd_.add_argument("--season", required=True)
    sd_.add_argument("--seed-file", required=True)
    sd_.add_argument("--adopt", default=None, help="a season directory whose seed is taken instead of a new draw")
    sd_.add_argument("--adopt-season", default="", help="the adopted directory's season name (default: --season)")
    ql = sub.add_parser("eqlist", help="the earthquakes of a rebuilt season's first episodes, without the seed")
    ql.add_argument("--from", dest="src", required=True, help="the released season's directory")
    ql.add_argument("--season", required=True)
    ql.add_argument("--seed-file", required=True)
    ql.add_argument("--n", type=int, default=75)
    ql.add_argument("--catalogue", default="", help="the released catalogue's path here (default: season.json's)")
    ql.add_argument("--dest", required=True, help="the list file (a hidden truth: never in git or a log)")
    qc = sub.add_parser("eqcheck", help="a built season against its earthquake list (counts only)")
    qc.add_argument("--season", required=True)
    qc.add_argument("--out", default="")
    qc.add_argument("--list", required=True)
    rb = sub.add_parser("rebuild", help="a new season with a released season's inputs and the season's private seed "
                                        "from its seed file (docs/v2/oracle.md, \"Option A\")")
    rb.add_argument("--from", dest="src", required=True, help="the released season's directory")
    rb.add_argument("--season", required=True)
    rb.add_argument("--seed-file", required=True, help="the season's seed file (``seed``); a seed is never drawn here")
    rb.add_argument("--out", default="")
    rb.add_argument("--gauge-noise", default="gauss", choices=["real", "model", "gauss"],
                    help="gauss (v2-season-11, the default: Gaussian core-sd draws), model (the v08 law) or real")
    rb.add_argument("--start", type=int, default=0)
    rb.add_argument("--stop", type=int, default=None)
    rb.add_argument("--workers", type=int, default=1)
    rb.add_argument("--cap-file", default=None)
    nw = sub.add_parser("nowave", help="no-wave twins of episodes for the gauge false-signal test")
    nw.add_argument("--season", required=True)
    nw.add_argument("--out", default="")
    nw.add_argument("--dest", required=True)
    nw.add_argument("--indices", required=True, help="a file of episode indices (whitespace-separated) or a-b")
    nw.add_argument("--gauge-noise", default=None, choices=["real", "model", "gauss"],
                    help="the season's own mode by default")
    nw.add_argument("--all-gauges", action="store_true", help="every gauge, not only the zone gauges")
    t2 = sub.add_parser("tier2", help="Tier-2 builds: episodes rebuilt with given waves of the true source")
    t2.add_argument("--season", required=True)
    t2.add_argument("--out", default="")
    t2.add_argument("--dest", required=True)
    t2.add_argument("--indices", required=True, help="a file of episode indices (whitespace-separated) or a-b")
    t2.add_argument("--subst", required=True, help="the substitution files, {index:03d} for the index "
                                                    "(e.g. in/m2r3/{index:03d}.npz)")
    t2.add_argument("--compare", action="store_true",
                    help="then compare with the season's own files, byte for byte (counts only)")
    for name in ("dart-rebuild", "dart-check"):
        dp = sub.add_parser(name, help="DART-only rebuilds of built episodes" if name == "dart-rebuild"
                            else "a DART-only rebuild's changes against the built files, sorted by kind")
        dp.add_argument("--season", required=True)
        dp.add_argument("--out", default="")
        dp.add_argument("--built", default="", help="the built episodes (default the season; a Tier-2 build's dir)")
        dp.add_argument("--dest", required=True)
        dp.add_argument("--indices", required=True, help="a file of episode indices (whitespace-separated) or a-b")
        if name == "dart-rebuild":
            dp.add_argument("--subst", default="", help="with --built a Tier-2 build: its substitution files, "
                                                         "{index:03d} for the index")
            dp.add_argument("--compare", action="store_true",
                            help="then compare with the built DART files, byte for byte (counts only)")
        else:
            dp.add_argument("--json", required=True, help="where the per-episode counts go")
    m = sub.add_parser("merge")
    m.add_argument("--season", required=True)
    m.add_argument("--out", default="")
    a = ap.parse_args()
    if a.cmd == "seed":
        new_seed_file(Path(a.seed_file), a.season, Path(a.adopt) if a.adopt else None, a.adopt_season)
        log(f"wrote season {a.season}'s seed file")
        return 0
    if a.cmd == "eqlist":
        lst = quake_list(Path(a.src), a.season, Path(a.seed_file), a.n, a.catalogue)
        E._write(Path(a.dest), E.dumps(lst, indent=1))
        log(f"wrote the list of {len(lst['episodes'])} episodes of {a.season}")
        return 0
    if a.cmd == "rebuild":
        cfg = rebuild_config(Path(a.src), a.season, Path(a.seed_file), a.out, a.gauge_noise)
        stop = cfg.n if a.stop is None else min(a.stop, cfg.n)
        generate(cfg, a.start, stop, a.workers, cap_file=a.cap_file)
        return 0
    if a.cmd == "catalogue":
        rec = Path(a.receivers) if a.receivers else (store_receivers(a.store) or DEFAULT_INPUTS["receivers"])
        info = build_catalogue(Path(a.catalogue_dir), Path(a.store), Path(a.out), rec,
                               Path(a.dry_run_units) if a.dry_run_units else None, a.max_n, a.workers,
                               Path(a.zone_disc) if a.zone_disc else None,
                               Path(a.zone_int) if a.zone_int else None)
        log(json.dumps(info))
        return 0
    if a.cmd == "generate":
        if a.refresh_any and not a.dart_te:
            ap.error("--refresh-any is the tide-error oracle plus refreshes at any minute: with --no-dart-te pass "
                     "--no-refresh-any too (v2-oracle-0.8-no-te)")
        if a.gauge_mix and not a.refresh_any:
            ap.error("--gauge-mix (v2-oracle-0.8) is the any-minute oracle plus the gauge noise mixture: with "
                     "--no-refresh-any pass --no-gauge-mix too")
        cfg = SeasonConfig(season=a.season, seed=a.seed, n=a.n, catalogue=str(Path(a.catalogue).resolve()),
                           store=str(Path(a.store).resolve()), mode=a.mode, dry_run=a.dry_run, out=a.out,
                           truth_rows=a.truth_rows, dart_te=a.dart_te, refresh_any=a.refresh_any,
                           gauge_mix=a.gauge_mix)
        rec = Path(a.receivers) if a.receivers else store_receivers(a.store)
        if rec is not None:
            cfg.inputs["receivers"] = str(rec.resolve())
        st = Path(a.stations) if a.stations else realday_stations(zone_of(store_n_src(a.store)))
        if a.stations or st.exists():
            cfg.inputs["stations"] = str(st.resolve())
        if a.prior_params:
            pp = Path(a.prior_params)
            cfg.inputs["prior_params"] = str((pp if pp.suffix else prior.params_path(a.prior_params)).resolve())
        stop = a.n if a.stop is None else min(a.stop, a.n)
        generate(cfg, a.start, stop, a.workers, cap_file=a.cap_file)
        return 0
    sd = Path(a.out) if a.out else SEASONS / a.season
    if a.cmd == "nowave":
        if "-" in a.indices and not Path(a.indices).exists():
            lo, hi = (int(v) for v in a.indices.split("-"))
            idx = list(range(lo, hi))
        else:
            idx = [int(v) for v in Path(a.indices).read_text().split()]
        n = nowave_export(sd, idx, Path(a.dest), a.gauge_noise, not a.all_gauges)
        log(f"wrote {n} gauge files for {len(idx)} episodes under {a.dest}")
        return 0
    if a.cmd == "tier2":
        if "-" in a.indices and not Path(a.indices).exists():
            lo, hi = (int(v) for v in a.indices.split("-"))
            idx = list(range(lo, hi))
        else:
            idx = [int(v) for v in Path(a.indices).read_text().split()]
        rows = tier2_build(sd, idx, Path(a.dest), lambda i: Path(a.subst.format(index=i)))
        log(f"tier2: built {len(rows)} episodes under {a.dest}")
        if a.compare:
            c = tier2_compare(sd, Path(a.dest), idx)
            log(f"tier2 compare: {sum(tier2_identical(v) for v in c.values())} of {len(c)} episodes identical; "
                f"{sum(v['same'] for v in c.values())} files same, {sum(len(v['differ']) for v in c.values())} differ, "
                f"{sum(len(v['only_build']) + len(v['only_season']) for v in c.values())} on one side only, "
                f"{sum(bool(v['row_differ']) for v in c.values())} manifest rows differ")
        return 0
    if a.cmd in ("dart-rebuild", "dart-check"):
        if "-" in a.indices and not Path(a.indices).exists():
            lo, hi = (int(v) for v in a.indices.split("-"))
            idx = list(range(lo, hi))
        else:
            idx = [int(v) for v in Path(a.indices).read_text().split()]
        built = Path(a.built) if a.built else sd
        if a.cmd == "dart-check":
            res = dart_check(built, Path(a.dest), idx, season_dir=sd)
            E._write(Path(a.json), E.dumps(res, indent=1))
            log("dart-check " + json.dumps(res["totals"]))
            return 0 if dart_check_passes(res["totals"]) else 3
        sub_of = (lambda i: Path(a.subst.format(index=i))) if a.subst else None
        rows = dart_rebuild(sd, idx, Path(a.dest), built_dir=built, subst_of=sub_of)
        log(f"dart-rebuild: {len(rows)} episodes, {sum(r['n_files'] for r in rows)} DART files "
            f"({sum(r['n_changed'] for r in rows)} changed) under {a.dest}")
        if a.compare:
            c = dart_compare(built, Path(a.dest), idx, season_dir=sd)
            n_ok = sum(tier2_identical(v) for v in c.values())
            log(f"dart-rebuild compare: {n_ok} of {len(c)} episodes identical; "
                f"{sum(v['same'] for v in c.values())} files same, {sum(len(v['differ']) for v in c.values())} differ, "
                f"{sum(len(v['only_build']) + len(v['only_season']) for v in c.values())} on one side only, "
                f"{sum(bool(v['row_differ']) for v in c.values())} manifest rows differ")
            return 0 if n_ok == len(c) else 3
        return 0
    if a.cmd == "label":
        label(sd, a.start, a.stop, a.workers, a.cap_file)
        return 0
    if a.cmd == "eqcheck":
        r = check_quake_list(json.loads(Path(a.list).read_text()), sd)
        log(f"{a.season}: {r['same']} episodes as listed, {len(r['differ'])} differ, {len(r['missing'])} not built")
        return 1 if r["differ"] else 0
    man = merge(sd)
    log(f"merged {man['n_episodes']} episodes -> {sd / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.exit(main())
