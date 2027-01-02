"""V2 seasons for the Hugging Face builders: the release config, the public view of a season, deterministic shards,
the per-file licences, unpacking and the leak checks. Used by scripts/hub_dataset.py --config and
scripts/hub_space.py --config; nothing here uploads anything.

    .venv/bin/python scripts/hub_seasons.py check-config hub/v2/release.json [--allow-placeholders]
    .venv/bin/python scripts/hub_seasons.py unpack --dataset <dataset dir> --season <name> --dest <season dir>
    .venv/bin/python scripts/hub_seasons.py expand <dir> --out <dir>      # every archive opened, for grep scans
    .venv/bin/python scripts/hub_seasons.py private-names <dir>           # no private season file name (exit 1)
    .venv/bin/python scripts/hub_seasons.py labels --dataset <dir> --space <dir>   # no DRY RUN/STAND-IN label (exit 1)

**The season's private files are never opened.** A generated season directory holds `manifest.json`, `season.json`
and `manifest.d/`, which carry the private season seed and the generator's inputs. This module reads a season only
through an allow-list (`root/events.json`, `root/zones.json`, `root/gauges_extra.json`, the five kinds of file in
`root/events/<episode_id>/`, `oracle/<id>.npz`, `refined/<id>.npz`, `rows/<id>.json`, `report.json`, `sbc.json`)
and refuses any path whose parts name a private file (`assert_public`). The episode index comes from the play rows,
the oracle path from the episode id. A public index, `season_index.json`, replaces the manifest for everything the
public needs (scripts/v2_season_report.py score-logs and pick read it when there is no manifest.json).

**The public view.** `stage_public` builds, under a scratch folder, the season as the public will have it after
`unpack`: `root/` (a link to the season's root), `oracle/<id>.npz` (links to the chosen tables), `rows/<id>.json`,
`season_index.json`, `report.json`. Both builders score and replay from that view only, so every published number
can be recomputed from published files. With seismograms (the config's `seismic`), each event folder that has them
is staged as links to its files plus `seismic/` as published: without the channels the episode does not model
(`Season.public_seismic`, scripts/hub_seismic.py `strip_channels`), which the desk serves as no data. That reads
the hidden fields' channel list and release schedule (`seismic/<id>.json`), which are never published.

**Shards.** A season of 2,000 episodes has about 87 files per episode; the Hub advises fewer than about 100,000
files per repository. Event folders are packed into `root/events-NNNNN.tar.gz` and oracle tables into
`oracle/oracle-NNNNN.tar`, `episodes_per_shard` episodes each in index order. Tar members are sorted, with mtime 0,
uid and gid 0, mode 0644 and no user names; gzip has mtime 0 and no file name. Same inputs, same bytes."""

from __future__ import annotations

import argparse
import fnmatch
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tarfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

INDEX_VERSION = "v2-season-index-1"
PRIVATE_NAMES = ("manifest.json", "season.json", "manifest.d")      # carry the season seed: never opened, never copied
ROOT_FILES = ("events.json", "zones.json", "gauges_extra.json")
EVENT_FILES = ("comcat_versions.json", "bulletins.json", "truth.json")
EVENT_DIRS = ("gauges", "dart")
EPISODES_PER_SHARD = 100
SEISMIC_PER_SHARD = 50                                     # about 0.4 GB a shard with both bands in full
SEISMIC_MODES = ("all", "models", "none")                  # or an int: the first N published episodes in play order
HUB = ROOT / "hub" / "v2"                                  # the card, terms, viewer and list of a config without "hub"
PLACEHOLDER = re.compile(r"\{\{[A-Z0-9_]+\}\}")
SELECT_MODES = ("all", "played", "available", "models")   # or an int: the first N in play order
ROLES = ("train", "held-out")
LABELS = ("STAND-IN", "DRY RUN")                           # what a release's dataset and Space must not carry
# The only DRY RUN or STAND-IN text a release build may hold: (tree, exact path, exact string, why). ``labels`` takes
# each string out of its own file only; any label left anywhere, in these files or others, is a hit.
LABEL_ALLOWED = (
    ("dataset", "data/v2/prior/kinematic_directivity_8m.json", '"status": "DRY RUN diagnosis, not a gate"',
     ("a V2 research record published as it was written: the status of a diagnosis run, not a label of a season, "
      "a replay or a result")),
    ("dataset", "data/v2/prior/sensitivity_8m.json", '"status": "DRY RUN sensitivity, not a gate; no prior is changed"',
     ("a V2 research record published as it was written: the status of a sensitivity run, not a label of a season, "
      "a replay or a result")),
    ("dataset", "data/v2/magstream/final_error_check.json", '"label": "DRY RUN, partial store: 255 unit sources"',
     ("a V2 research record published as it was written: a check run on a partial store, as its text says; not a "
      "label of a season, a replay or a result")),
    ("space", "app.js", "s.label === 'DRY RUN' ? '<span class=\"dry\">DRY RUN: not a result</span>'",
     "viewer code: the banner it shows only for a replay of a season labelled DRY RUN, which a release build refuses"),
    ("space", "app.js",
     ("R.seismic.stand_in ? '<span class=\"dry\">STAND-IN: made-up seismograms and a scripted player</span>'"),
     "viewer code: the banner it shows only for stand-in seismograms, which a release build refuses"),
)
REMOVAL_NOTE = ("Withdrawn from the bundle on the rights holder's request; its facts (citation, source URL, SHA-256) "
                "stay in this manifest.")


# ---------------------------------------------------------------- small helpers

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(p: Path):
    return json.loads(Path(p).read_text())


def dumps(obj) -> str:
    return json.dumps(obj, indent=1, ensure_ascii=False) + "\n"


def assert_public(path: str | Path) -> None:
    """Refuse a path that names one of a season's private files (they hold the season seed)."""
    parts = Path(path).parts
    bad = [p for p in parts if p in PRIVATE_NAMES]
    if bad:
        raise SystemExit(f"refusing a private season file: {Path(path).as_posix()} (never opened or published)")


def placeholders_in(obj) -> list[str]:
    """Every {{NAME}} left in a JSON-able value."""
    out: list[str] = []
    if isinstance(obj, str):
        out += PLACEHOLDER.findall(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out += placeholders_in(k) + placeholders_in(v)
    elif isinstance(obj, list):
        for v in obj:
            out += placeholders_in(v)
    return out


# ---------------------------------------------------------------- the release config

@dataclass
class ModelRun:
    dir: Path
    tag: str | None = None
    label: str | None = None


@dataclass
class SeasonSpec:
    name: str
    dir: Path
    zone: str
    role: str
    episodes: str | int = "all"
    report: Path | None = None
    sbc: Path | None = None
    model_runs: list[ModelRun] = field(default_factory=list)
    episodes_per_shard: int = EPISODES_PER_SHARD
    note: str | None = None
    seismic: str | int | None = None          # whose seismograms are published; None: the season has none
    seismic_per_shard: int = SEISMIC_PER_SHARD


def _path(x: str | None, base: Path) -> Path | None:
    if x is None:
        return None
    p = Path(os.path.expandvars(os.path.expanduser(x)))
    return p if p.is_absolute() else (base / p)


def active(cfg: dict) -> dict:
    """The config without its excluded seasons (``"include": false``): what is built, and where a placeholder counts."""
    return {**cfg, "seasons": [s for s in cfg.get("seasons", []) if s.get("include", True)]}


def load_config(path: str | Path, allow_placeholders: bool = False) -> dict:
    """The release config (hub/v2/release.json, or a dry run's): seasons, the real-event track, labels and the Space.
    Relative paths are from the repository root (or $TSUNAMISIM_RUNS for paths starting with runs/ when set). A config
    with a {{PLACEHOLDER}} left is refused unless ``allow_placeholders``.

    A season with ``"include": false`` is not built: it is listed as deferred with its ``deferred`` reason (the card
    and the leaderboard say so), and a placeholder in it does not count. Turning a zone on is that one line. A
    season's ``note`` (for example an unchecked prior) is shown beside it in the card. ``selection`` is the path of the
    hidden task selection (scripts/v3_select_tasks.py): the main score's headline pools its main set (None when the
    config has none, or a placeholder in a draft)."""
    raw = read_json(path)
    deferred = []
    for s in raw.get("seasons", []):
        if s.get("include", True) is not True:
            if s.get("include") is not False:
                raise SystemExit(f"season {s.get('name') or s.get('zone')}: include must be true or false")
            if s.get("role") not in ROLES or not s.get("zone") or not isinstance(s.get("deferred"), str) \
                    or not s["deferred"].strip():
                raise SystemExit(f"excluded season {s.get('zone')}: needs zone, role and a deferred reason")
            deferred.append({"zone": s["zone"], "role": s["role"], "reason": s["deferred"]})
    cfg = active(raw)
    left = sorted(set(placeholders_in(cfg)))
    if left and not allow_placeholders:
        raise SystemExit(f"{path}: unfilled placeholders {', '.join(left)} (fill them, see the release checklist)")
    base = ROOT
    runs_base = os.environ.get("TSUNAMISIM_RUNS")
    seasons = []
    for s in cfg.get("seasons", []):
        if s.get("role") not in ROLES:
            raise SystemExit(f"season {s.get('name')}: role must be one of {ROLES}")
        ep = s.get("episodes", "all")
        if not (isinstance(ep, int) and ep > 0) and ep not in SELECT_MODES:
            raise SystemExit(f"season {s.get('name')}: episodes must be a positive count or one of {SELECT_MODES}")

        sm = s.get("seismic")
        if isinstance(sm, str) and sm.isdigit():      # a filled placeholder is a string
            sm = int(sm)
        if sm is not None and not PLACEHOLDER.fullmatch(str(sm)) and sm not in SEISMIC_MODES and not (type(sm) is int and sm > 0):
            raise SystemExit(f"season {s.get('name')}: seismic must be a positive count or one of {SEISMIC_MODES}")

        def p(x, _rb=runs_base):
            if x is None:
                return None
            if _rb and str(x).startswith("runs/"):
                return Path(_rb) / str(x)[len("runs/"):]
            return _path(x, base)

        seasons.append(SeasonSpec(
            name=s["name"], dir=p(s.get("dir") or f"runs/v2/seasons/{s['name']}"), zone=s["zone"], role=s["role"],
            episodes=ep, report=p(s.get("report")), sbc=p(s.get("sbc")),
            model_runs=[ModelRun(p(m["dir"]), m.get("tag"), m.get("label")) for m in s.get("model_runs", [])],
            episodes_per_shard=int(s.get("episodes_per_shard", EPISODES_PER_SHARD)), note=s.get("note"),
            seismic=sm, seismic_per_shard=int(s.get("seismic_per_shard", SEISMIC_PER_SHARD))))
    names = [s.name for s in seasons]
    if len(set(names)) != len(names):
        raise SystemExit(f"duplicate season names: {names}")
    real = cfg.get("real_track") or {}
    out = dict(cfg)
    out["seasons"] = seasons
    out["real_track"] = {**real, "runs": [_path(r, base) if not (runs_base and str(r).startswith("runs/")) else
                                          Path(runs_base) / str(r)[len("runs/"):] for r in real.get("runs", [])]}
    out["labels"] = cfg.get("labels") or {}
    sel = cfg.get("selection")         # the hidden task selection (scripts/v3_select_tasks.py), read at build time
    out["selection"] = (None if sel is None or PLACEHOLDER.fullmatch(str(sel)) else
                        Path(runs_base) / str(sel)[len("runs/"):] if runs_base and str(sel).startswith("runs/") else
                        _path(sel, base))
    out["hub_named"] = "hub" in cfg
    out["hub"] = _path(cfg.get("hub"), base) or HUB
    out["deferred"] = deferred
    out["placeholders_left"] = left
    out["path"] = str(path)
    return out


def require_filled(cfg: dict) -> None:
    """A release build of a config that names its ``hub`` folder needs every placeholder of that folder's list filled,
    in every file the list covers (the README, the contract, the card and the config), not only in the files it
    builds from."""
    if not (cfg.get("release") and cfg.get("hub_named")):
        return
    import hub_placeholders as HP

    left = HP.left(HP.load_registry(cfg["hub"] / "placeholders.json"))
    if left:
        raise SystemExit("unfilled placeholders, not for a release: "
                         + "; ".join(f"{n} ({', '.join(fs)})" for n, fs in sorted(left.items())))


# ---------------------------------------------------------------- reading a season through the allow-list

class Season:
    """One generated season, read only through the allow-list."""

    def __init__(self, spec: SeasonSpec):
        self.spec = spec
        self.dir = spec.dir
        if not (self.dir / "root" / "events.json").exists():
            raise SystemExit(f"season {spec.name}: no root/events.json under {self.dir}")

    # every read goes through here
    def path(self, rel: str) -> Path:
        assert_public(rel)
        return self.dir / rel

    def report(self) -> dict:
        """The season report (scripts/v2_season_report.py report): <season>/report.json, else the committed copy under
        data/v2/seasons/<name>/, else the config's path."""
        for p in (self.spec.report, self.path("report.json"), ROOT / "data" / "v2" / "seasons" / self.spec.name /
                  "report.json"):
            if p is not None and p.exists():
                assert_public(p)
                return read_json(p)
        raise SystemExit(f"season {self.spec.name}: no report.json (run scripts/v2_season_report.py report)")

    def sbc(self) -> dict | None:
        for p in (self.spec.sbc, self.path("sbc.json"), ROOT / "data" / "v2" / "seasons" / self.spec.name / "sbc.json"):
            if p is not None and p.exists():
                assert_public(p)
                return read_json(p)
        return None

    def rows(self) -> dict[str, dict]:
        out = {}
        d = self.path("rows")
        for p in sorted(d.glob("*.json")) if d.exists() else []:
            r = read_json(p)
            out[r["episode_id"]] = r
        return out

    def event_ids(self) -> list[str]:
        return [e["event_id"] for e in read_json(self.path("root/events.json"))]

    def has_event_dir(self, eid: str) -> bool:
        return self.path(f"root/events/{eid}").is_dir()

    def oracle(self, eid: str) -> tuple[Path, str] | None:
        """The episode's oracle tables, as scripts/v2_season_report.oracle_path chooses them: the eval key when the
        task has one (``evalkey/<id>.npz``, tsunamisim_v2.evalkey), else the continuous refinement's when it covers
        the whole episode, else the generator's catalogue tables."""
        key = self.path(f"evalkey/{eid}.npz")
        if key.exists():
            from tsunamisim_v2 import evalkey as EK
            try:
                EK.read_key(self.dir, eid)
            except ValueError as e:
                raise SystemExit(f"season {self.spec.name}: {e}") from None
            return key, "evalkey"
        ref = self.path(f"refined/{eid}.npz")
        if ref.exists():
            from tsunamisim_v2 import oracle as O
            if O.read_result(ref).meta.get("complete"):
                return ref, "refined"
        p = self.path(f"oracle/{eid}.npz")
        return (p, "catalogue") if p.exists() else None

    def event_files(self, eid: str) -> list[tuple[str, Path]]:
        """(path in the season, file) for every file of one event folder; anything outside the five known kinds stops
        the build (a new file kind needs a licence rule and a leak check before it is published). With ``seismic``
        set in the config, the event's seismograms are left to ``seismic_files``; without it they stop the build."""
        d = self.path(f"root/events/{eid}")
        out = []
        for p in sorted(d.rglob("*")):
            if p.is_dir():
                continue
            rel = p.relative_to(d).as_posix()
            if self.spec.seismic is not None and rel.startswith("seismic/"):
                continue
            ok = rel in EVENT_FILES or (rel.count("/") == 1 and rel.split("/")[0] in EVENT_DIRS and rel.endswith(".json"))
            if not ok:
                raise SystemExit(f"season {self.spec.name}: unknown file root/events/{eid}/{rel}; add a licence rule and "
                                 "a leak check before publishing it")
            out.append((f"root/events/{eid}/{rel}", p))
        return out

    def seismic_files(self, eid: str, root: Path | None = None) -> list[tuple[str, Path]]:
        """(path in the season, file) of one episode's seismograms (scripts/hub_seismic.py, the format): the
        season's, or those under ``root`` (``stage_public``'s ``root/``, the published ones)."""
        import hub_seismic as SEIS

        d = self.path(f"root/events/{eid}/seismic") if root is None else Path(root) / "events" / eid / "seismic"
        names = sorted(p.name for p in d.iterdir()) if d.is_dir() else []
        if names != sorted(SEIS.FILES):
            raise SystemExit(f"season {self.spec.name}: root/events/{eid}/seismic has {names}, not {list(SEIS.FILES)}")
        return [(f"root/events/{eid}/seismic/{n}", d / n) for n in names]

    def public_seismic(self, eid: str, dest: Path) -> dict:
        """One episode's seismograms as published, written to ``dest``: ``root/events/<id>/seismic`` without the
        channels the episode does not model (scripts/hub_seismic.py ``strip_channels``). Reads the hidden fields'
        channel list and release schedule (``seismic/<id>.json``, never published). Returns ``check_event``."""
        import hub_seismic as SEIS

        from tsunamisim_v3.seismic import desk as DK

        f = self.path(f"seismic/{eid}.json")
        if not f.is_file():
            raise SystemExit(f"season {self.spec.name}: no hidden fields seismic/{eid}.json, so the unmodelled "
                             "channels cannot be left out")
        fields = read_json(f)
        if fields.get("episode_id") != eid:
            raise SystemExit(f"season {self.spec.name}: seismic/{eid}.json is another episode's fields")
        return SEIS.strip_channels(self.path(f"root/events/{eid}/seismic"), dest, DK.dark_channels(fields),
                                   fields["release"])

    def seismic_ids(self, selected: list[dict]) -> list[str]:
        """The published episodes whose seismograms are published too, in play order (the config's ``seismic``)."""
        ids, mode = [r["episode_id"] for r in selected], self.spec.seismic
        if mode in (None, "none"):
            return []
        if mode == "models":
            logged = {p.name.split(".")[0] for mr in self.spec.model_runs for p in (mr.dir / "episodes").glob("*.json")}
            return [e for e in ids if e in logged]
        if mode != "all" and not isinstance(mode, int):
            raise SystemExit(f"season {self.spec.name}: seismic is {mode!r}: choose whose seismograms are published")
        return ids if mode == "all" else ids[:mode]

    def select(self) -> list[dict]:
        """The published episodes, in index order: {episode_id, index, oracle_path, oracle_kind}. Every published
        episode needs its event folder, its oracle tables and its play row (the row gives the index)."""
        rows = self.rows()
        ids = self.event_ids()
        mode = self.spec.episodes
        if mode == "all":
            cand = ids
        elif mode == "played":
            cand = [e for e in ids if e in rows]
        elif mode == "models":      # only the episodes some model run of this season played (logs <eid>.<tag>.json)
            logged = {p.name.split(".")[0] for mr in self.spec.model_runs for p in (mr.dir / "episodes").glob("*.json")}
            cand = [e for e in ids if e in logged]
        else:  # "available" or a count: the episodes generated, played and with tables
            cand = [e for e in ids if e in rows and self.has_event_dir(e) and self.oracle(e) is not None]
        out, missing = [], []
        for eid in cand:
            orc = self.oracle(eid) if self.has_event_dir(eid) else None
            if eid not in rows or orc is None:
                missing.append(eid)
                continue
            out.append({"episode_id": eid, "index": int(rows[eid]["index"]), "oracle_path": orc[0],
                        "oracle_kind": orc[1]})
        stale = [r["episode_id"] for r in out if rows[r["episode_id"]].get("label_version")
                 != (_evalkey_version() if r["oracle_kind"] == "evalkey" else None)]
        if stale:
            raise SystemExit(f"season {self.spec.name}: {len(stale)} episode(s) have a play row played on another "
                             f"label than the one published (an eval key and its row go together: play the row "
                             f"again on the key), e.g. {stale[:3]}")
        if missing:
            raise SystemExit(f"season {self.spec.name}: {len(missing)} episode(s) lack an event folder, oracle tables or a "
                             f"play row, e.g. {missing[:3]} (episodes: {mode!r})")
        out.sort(key=lambda r: r["index"])
        if isinstance(mode, int):
            out = out[:mode]
        if not out:
            raise SystemExit(f"season {self.spec.name}: no episode to publish")
        return out


def labelled_report(season, cfg: dict) -> dict:
    """The season's report; a dry-run config (``"dry_run": true``) labels it DRY RUN whatever the season was."""
    rp = season.report()
    if cfg.get("dry_run"):
        rp = {**rp, "dry_run": True, "label": "DRY RUN", "dry_run_note": "labelled DRY RUN by the build config"}
    return rp


# ---------------------------------------------------------------- what the agent of a season sees

def world_of(spec: SeasonSpec) -> str:
    """The world a season's episodes are played on: "v3s1" (with the seismic desk) for a season with seismograms (the
    config's ``seismic``), else "v2t1"."""
    return "v3s1" if spec.seismic is not None else "v2t1"


def presentation(world: str):
    """The presentation module of a world: the agent's prompt version, tools and pages come from it."""
    if world == "v2t1":
        from tsunamisim_v2 import present
    elif world == "v3s1":
        from tsunamisim_v3 import present
    else:
        raise SystemExit(f"no presentation for world {world!r}")
    return present


class _DeskNotOpened:
    """The desk of a presenter that only shows (the system prompt, the tools, a first page): none of them reads the
    desk, and a desk request through it stops the build."""

    n_wphase = 0

    def __init__(self, shift_s: int):
        self.shift_s = shift_s

    def call(self, name, *_a, **_k):
        raise SystemExit(f"{name}: the seismic desk is not opened here (the builders only show what the agent sees)")


def view_presenter(s, world: str, anchor=None):
    """The presenter of ``world`` for session ``s``, to show what the agent sees (prompt text, tools, pages) without
    playing desk requests. v3s1's is tsunamisim_v3.present's own, on a desk that is not opened."""
    P = presentation(world)
    if world == "v3s1":
        from tsunamisim_v2 import present as P2

        return P.Presenter(s, _DeskNotOpened(P2.origin_offset_s(s.event_id)), anchor)
    return P.Presenter(s, anchor)


# ---------------------------------------------------------------- the public index and the public view

def _evalkey_version() -> str:
    from tsunamisim_v2 import evalkey as EK

    return EK.VERSION


def season_index(season: Season, selected: list[dict], report: dict) -> dict:
    """The season's public index: what the manifest gives the scorer, without the season seed or the generator's
    inputs. root_files["events.json"] is the hash of the season's events.json, the file the model logs were played
    on (``harness.events_sha256``); it is published unchanged."""
    root_files = {f: sha256_file(season.path(f"root/{f}")) for f in ROOT_FILES}
    eps = []
    seis = set(season.seismic_ids(selected))
    for r in selected:
        eps.append({"episode_id": r["episode_id"], "index": r["index"],
                    "oracle": {"path": f"oracle/{r['episode_id']}.npz", "sha256": sha256_file(r["oracle_path"]),
                               "kind": r["oracle_kind"]}})
        if season.spec.seismic is not None:
            eps[-1]["seismograms"] = r["episode_id"] in seis
    return {"index_version": INDEX_VERSION, "season": {"season": report.get("season", season.spec.name),
                                                       "mode": report.get("mode")},
            "zone": season.spec.zone, "role": season.spec.role, "dry_run": bool(report.get("dry_run")),
            "label": report.get("label"), "n_episodes": len(eps),
            "n_episodes_season": report.get("n_episodes_manifest"), "root_files": root_files, "episodes": eps,
            "note": ("The season's public index: episode ids, play order (index) and oracle tables. The generator's "
                     "manifest stays private: it holds the season seed. root/events.json lists every episode of the "
                     "season; the episodes published here have their event folder and oracle tables.")}


def stage_public(season: Season, selected: list[dict], report: dict, dest: Path) -> Path:
    """The season as the public will have it after unpack, as links under ``dest`` (see the module docstring)."""
    if dest.exists():
        shutil.rmtree(dest)
    (dest / "oracle").mkdir(parents=True)
    (dest / "rows").mkdir()
    root = dest / "root"
    root.mkdir()
    for f in ROOT_FILES:
        os.symlink(season.path(f"root/{f}").resolve(), root / f)
    (root / "events").mkdir()
    rows = season.rows()
    strip = []
    for r in selected:
        eid = r["episode_id"]
        src = season.path(f"root/events/{eid}")
        if season.spec.seismic is not None and (src / "seismic").is_dir():
            (root / "events" / eid).mkdir()
            for c in sorted(src.iterdir()):
                if c.name != "seismic":
                    os.symlink(c.resolve(), root / "events" / eid / c.name)
            strip.append((season.spec, eid, root / "events" / eid / "seismic"))
        else:
            os.symlink(src.resolve(), root / "events" / eid)
        os.symlink(Path(r["oracle_path"]).resolve(), dest / "oracle" / f"{eid}.npz")
        (dest / "rows" / f"{eid}.json").write_text(dumps(rows[eid]))
    _run_jobs(_public_seismic_job, strip)
    (dest / "season_index.json").write_text(dumps(season_index(season, selected, report)))
    (dest / "report.json").write_text(dumps(report))
    return dest


def _public_seismic_job(job: tuple) -> dict:
    spec, eid, dest = job
    return Season(spec).public_seismic(eid, dest)


def _run_jobs(fn, jobs: list, workers: int | None = None) -> list:
    """``fn`` over ``jobs``, in order, in parallel processes: ``workers``, else $HUB_WORKERS, else the CPU count up to
    32. Each job's output depends only on its inputs, never on the number of workers."""
    n = workers or int(os.environ.get("HUB_WORKERS") or min(32, os.cpu_count() or 1))
    if n <= 1 or len(jobs) < 2:
        return [fn(j) for j in jobs]
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=min(n, len(jobs))) as ex:
        return list(ex.map(fn, jobs))


# ---------------------------------------------------------------- shards

def _tarinfo(name: str, size: int) -> tarfile.TarInfo:
    ti = tarfile.TarInfo(name)
    ti.size, ti.mtime, ti.mode, ti.uid, ti.gid, ti.uname, ti.gname = size, 0, 0o644, 0, 0, "", ""
    return ti


def write_tar(members: list[tuple[str, Path]], out: Path, gz: bool) -> dict:
    """A deterministic tar (gzip optional) of (arcname, file), sorted by arcname. An uncompressed tar is written
    straight to disk, one member in memory at a time (the seismogram shards are large)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    if not gz:
        with tarfile.open(out, mode="w", format=tarfile.PAX_FORMAT) as tf:
            for name, p in sorted(members):
                assert_public(name)
                data = Path(p).read_bytes()
                tf.addfile(_tarinfo(name, len(data)), io.BytesIO(data))
        return {"bytes": out.stat().st_size, "sha256": sha256_file(out), "members": len(members)}
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tf:
        for name, p in sorted(members):
            assert_public(name)
            data = Path(p).read_bytes()
            tf.addfile(_tarinfo(name, len(data)), io.BytesIO(data))
    zb = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=zb, mtime=0, compresslevel=9) as f:
        f.write(buf.getvalue())
    raw = zb.getvalue()
    out.write_bytes(raw)
    return {"bytes": len(raw), "sha256": sha256_bytes(raw), "members": len(members)}


def _write_tar_job(job: tuple) -> dict:
    return write_tar(*job)


def write_tars(jobs: list[tuple[list[tuple[str, Path]], Path, bool]], workers: int | None = None) -> list[dict]:
    """write_tar over many shards, in order, in parallel processes: ``workers``, else $HUB_WORKERS, else the CPU count
    up to 32. Each shard's bytes depend only on its members, never on the number of workers."""
    return _run_jobs(_write_tar_job, jobs, workers)


def chunks(xs: list, n: int) -> list[list]:
    return [xs[i:i + n] for i in range(0, len(xs), n)]


# ---------------------------------------------------------------- licences

def load_licence_rules(path: Path) -> dict:
    rules = read_json(path)
    if rules.get("then"):                       # a later release's own rules first, then the ones it builds on
        rules = {**rules, "rules": rules["rules"] + read_json(ROOT / rules["then"])["rules"]}
    for r in rules["rules"]:
        if not ({"from_file", "from_networks"} & set(r)) and not {"licence", "nc", "source"} <= set(r):
            raise SystemExit(f"{path}: rule {r.get('match')} needs licence, nc and source (or from_file, from_networks)")
    return rules


def published_sources() -> dict[str, dict]:
    """data/v2/hindcast/published_sources.json, by repository path of each bundled file."""
    p = ROOT / "data" / "v2" / "hindcast" / "published_sources.json"
    out = {}
    for s in read_json(p)["sources"]:
        for f in s.get("files") or []:
            if f.get("path"):
                out[f["path"]] = s
    return out


def licence_row(rel: str, file: Path, rules: dict, pub: dict[str, dict] | None = None) -> dict:
    """{source, source_url, licence, nc, terms_text?, removal_note?} for one published file, by the first matching
    rule of hub/v2/licences.json (a gauge or DART record carries its own terms, ``from_file``). A file no rule matches
    stops the build. ``rel`` is the repository path for data/v2 files, else the path in the unpacked season."""
    pub = pub if pub is not None else {}
    if rel in pub:
        s = pub[rel]
        explicit = str(s.get("licence_explicit")).lower() == "true"
        row = {"source": s.get("data_citation") or s.get("citation"), "source_url": s.get("landing_url"),
               "licence": s["licence"], "nc": False, "licence_explicit": explicit}
        if s.get("terms_text"):
            row["terms_text"] = s["terms_text"]
        if not explicit or "not permitted" in s["licence"]:
            row["removal_note"] = REMOVAL_NOTE
        return row
    for r in rules["rules"]:
        if not any(fnmatch.fnmatchcase(rel, m) for m in ([r["match"]] if isinstance(r["match"], str) else r["match"])):
            continue
        if r.get("from_networks"):          # an event's seismograms: the terms of the networks it holds
            import hub_seismic as SEIS

            return SEIS.licence_row(Path(file).parent / "stations.json")
        if r.get("from_file"):
            d = read_json(file)
            if "licence" not in d or "nc" not in d:
                raise SystemExit(f"{rel}: the record carries no licence/nc fields")
            src = d.get("source") or ""
            src = r.get("source_names", {}).get(src, src)
            if d.get("owner"):
                src = f"{src}; station owner: {d['owner']}"
            row = {"source": f"{src}{r.get('source_suffix', '')}", "source_url": r.get("source_url"),
                   "licence": d["licence"], "nc": bool(d["nc"])}
        else:
            row = {"source": r["source"], "source_url": r.get("source_url"), "licence": r["licence"], "nc": bool(r["nc"])}
        for k in ("terms_text", "removal_note"):
            if r.get(k):
                row[k] = r[k]
        if "not permitted" in row["licence"] or row["licence"].startswith("no explicit licence"):
            row.setdefault("removal_note", REMOVAL_NOTE)
        return row
    raise SystemExit(f"no licence rule matches {rel} (add one to the release's licences.json)")


# ---------------------------------------------------------------- unpack and expand

def _extract(tar_path: Path, dest: Path) -> None:
    with tarfile.open(tar_path) as tf:
        for m in tf.getmembers():
            assert_public(m.name)
            if not m.isfile() or m.name.startswith("/") or ".." in Path(m.name).parts:
                raise SystemExit(f"{tar_path}: unexpected member {m.name}")
        try:
            tf.extractall(dest, filter="data")
        except TypeError:                       # Python without extraction filters
            tf.extractall(dest)


def unpack(dataset: Path, season: str, dest: Path) -> Path:
    """A published season back as a season directory: root/ (with every event folder), oracle/, rows/<id>.json,
    season_index.json, report.json, and selection.json when the rows carry their task set (the main score's main set
    and quiet tasks; outside root/, so no agent reads it). Then: run_episode.py --data-root <dest>/root, and
    v2_season_report.py score-logs --season <name> --out <dest> --runs <run> [--selection <dest>/selection.json]."""
    src = dataset / "seasons" / season
    if not (src / "season_index.json").exists():
        raise SystemExit(f"no season {season} under {dataset}/seasons")
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "root").mkdir(exist_ok=True)
    for f in ROOT_FILES:
        shutil.copy2(src / "root" / f, dest / "root" / f)
    for p in sorted((src / "root").glob("events-*.tar.gz")):
        _extract(p, dest)
    for p in sorted((src / "oracle").glob("oracle-*.tar")):
        _extract(p, dest)
    for p in sorted((src / "seismic").glob("seismic-*.tar")):       # absent when the seismograms were not downloaded
        _extract(p, dest)
    (dest / "rows").mkdir(exist_ok=True)
    rows = [json.loads(line) for line in (src / "rows.jsonl").read_text().splitlines() if line.strip()]
    for r in rows:
        (dest / "rows" / f"{r['episode_id']}.json").write_text(dumps(r))
    for f in ("season_index.json", "report.json", "sbc.json"):
        if (src / f).exists():
            shutil.copy2(src / f, dest / f)
    idx = read_json(dest / "season_index.json")
    if rows and all("set" in r for r in rows):        # the published task sets, as score-logs' --selection reads them
        lb = dataset / "leaderboard.json"
        ver = ((read_json(lb).get("selection") or {}).get("selection_version") if lb.exists() else None)
        (dest / "selection.json").write_text(dumps({
            "selection_version": f"{ver} (the published sets)" if ver else "the published sets",
            "score_version": rows[0].get("score_version"),
            "tasks": {idx["season"]["season"]: [{"episode_id": r["episode_id"], "set": r["set"]} for r in rows]}}))
    bad = [e["episode_id"] for e in idx["episodes"] if sha256_file(dest / e["oracle"]["path"]) != e["oracle"]["sha256"]]
    if bad:
        raise SystemExit(f"oracle tables differ from the index: {bad[:5]}")
    return dest


def expand(src: Path, out: Path) -> dict:
    """A plain copy of ``src`` with every archive opened (tar, tar.gz, .gz, and the members of every .npz), so a
    plain ``grep -r`` sees every byte the dataset carries. Returns counts."""
    n = {"files": 0, "archives": 0}
    if out.exists():
        shutil.rmtree(out)

    def put(rel: str, data: bytes):
        p = out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        n["files"] += 1

    def one(rel: str, data: bytes):
        if rel.endswith((".tar", ".tar.gz")):
            n["archives"] += 1
            with tarfile.open(fileobj=io.BytesIO(data)) as tf:
                for m in tf.getmembers():
                    if m.isfile():
                        one(f"{rel}!/{m.name}", tf.extractfile(m).read())
        elif rel.endswith(".gz"):
            n["archives"] += 1
            one(rel[:-3], gzip.decompress(data))
        elif rel.endswith(".npz") or data[:4] == b"PK\x03\x04":
            n["archives"] += 1
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                for name in zf.namelist():
                    put(f"{rel}!/{name}", zf.read(name))
            put(rel + ".raw", data)
        else:
            put(rel, data)

    for p in sorted(src.rglob("*")):
        if p.is_file():
            one(p.relative_to(src).as_posix(), p.read_bytes())
    return n


def _opened(src: Path):
    """(path, bytes) of every file under ``src`` with its archives opened as in ``expand``: a tar's members, a gzip's
    content, and a zip's members followed by the zip itself."""
    def one(rel: str, data: bytes):
        if rel.endswith((".tar", ".tar.gz")):
            with tarfile.open(fileobj=io.BytesIO(data)) as tf:
                for m in tf.getmembers():
                    if m.isfile():
                        yield from one(f"{rel}!/{m.name}", tf.extractfile(m).read())
            return
        if rel.endswith(".gz"):
            yield from one(rel[:-3], gzip.decompress(data))
            return
        if rel.endswith(".npz") or data[:4] == b"PK\x03\x04":
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                for name in zf.namelist():
                    yield from one(f"{rel}!/{name}", zf.read(name))
        yield rel, data

    for p in sorted(src.rglob("*")):
        if p.is_file():
            yield from one(p.relative_to(src).as_posix(), p.read_bytes())


def scan_text(src: Path, needles: list[str]) -> list[str]:
    """Paths under ``src`` (archives opened as in ``expand``) whose bytes contain any needle: for tests and for the
    path scan; the season-seed scan of a release uses grep on an ``expand`` copy instead, so no tool reads the seed."""
    bn = [s.encode() for s in needles]
    return [rel for rel, data in _opened(src) if any(b in data for b in bn)]


def label_scan(src: Path, tree: str) -> dict:
    """The DRY RUN and STAND-IN labels under a built ``tree`` ("dataset" or "space"), archives opened: ``hits``, the
    paths that still carry one after each ``LABEL_ALLOWED`` string of that tree is taken out of its own path (a
    release needs none); ``allowed``, the entries found with their reasons; ``unused``, entries whose path or string
    is not there (not a failure: a build without data/v2, say)."""
    mine = [(path, text, why) for t, path, text, why in LABEL_ALLOWED if t == tree]
    hits, found = [], set()
    for rel, data in _opened(src):
        for i, (path, text, _why) in enumerate(mine):
            if rel == path and text.encode() in data:
                found.add(i)
                data = data.replace(text.encode(), b"")
        if any(lb.encode() in data for lb in LABELS):
            hits.append(rel)
    return {"hits": hits,
            "allowed": [{"path": mine[i][0], "text": mine[i][1], "why": mine[i][2]} for i in sorted(found)],
            "unused": [{"path": mine[i][0], "text": mine[i][1]} for i in range(len(mine)) if i not in found]}


def file_names_private(src: Path) -> list[str]:
    """Published season paths (and shard members) that name a season's private file. ``src`` is a dataset folder;
    only its seasons/ are checked (data/v2 has public files called manifest.json)."""
    bad = []
    for p in sorted((src / "seasons").rglob("*")) if (src / "seasons").exists() else []:
        rel = p.relative_to(src).as_posix()
        if any(part in PRIVATE_NAMES for part in Path(rel).parts[2:]):
            bad.append(rel)
        if p.is_file() and rel.endswith((".tar", ".tar.gz")):
            with tarfile.open(p) as tf:
                bad += [f"{rel}!/{m}" for m in tf.getnames() if any(x in PRIVATE_NAMES for x in Path(m).parts)]
    return bad


# ---------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check-config")
    p.add_argument("config")
    p.add_argument("--allow-placeholders", action="store_true")
    p = sub.add_parser("unpack")
    p.add_argument("--dataset", required=True)
    p.add_argument("--season", required=True)
    p.add_argument("--dest", required=True)
    p = sub.add_parser("expand")
    p.add_argument("src")
    p.add_argument("--out", required=True)
    p = sub.add_parser("private-names", help="paths under seasons/ that name a private season file (exit 1 if any)")
    p.add_argument("src")
    p = sub.add_parser("labels", help="DRY RUN or STAND-IN text outside LABEL_ALLOWED (exit 1 if any)")
    p.add_argument("--dataset")
    p.add_argument("--space")
    a = ap.parse_args(argv)
    if a.cmd == "check-config":
        cfg = load_config(a.config, a.allow_placeholders)
        out = {"seasons": [], "deferred": cfg["deferred"], "placeholders_left": cfg["placeholders_left"]}
        for s in cfg["seasons"]:
            row = {"name": s.name, "zone": s.zone, "role": s.role, "dir_exists": s.dir.exists()}
            if s.dir.exists() and not PLACEHOLDER.search(s.name):
                sel = Season(s).select()
                row.update(n_episodes=len(sel), n_refined=sum(r["oracle_kind"] == "refined" for r in sel))
            out["seasons"].append(row)
        print(json.dumps(out, indent=1))
        return 0
    if a.cmd == "unpack":
        print(unpack(Path(a.dataset), a.season, Path(a.dest)))
        return 0
    if a.cmd == "labels":
        if not (a.dataset or a.space):
            ap.error("labels: give --dataset, --space or both")
        out = {t: label_scan(Path(d), t) for t, d in (("dataset", a.dataset), ("space", a.space)) if d}
        print(json.dumps(out, indent=1))
        return 1 if any(v["hits"] for v in out.values()) else 0
    if a.cmd == "private-names":
        bad = file_names_private(Path(a.src))
        print(json.dumps({"private_names": bad}))
        return 1 if bad else 0
    print(json.dumps(expand(Path(a.src), Path(a.out))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
