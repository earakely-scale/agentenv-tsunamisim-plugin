"""Where things live: the repo, the shipped data (data/v1), per-event folders and gauge file names."""

from __future__ import annotations

import os
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
REPO_ROOT = PKG_DIR.parent.parent
DATA_VERSION = "v1"


def data_root(explicit: str | os.PathLike | None = None) -> Path:
    """The data root (the folder that holds events.json and zones.json).

    Order: an explicit path, $TSUNAMISIM_DATA, the repo's data/v1, then the copy packaged in the wheel
    (tsunamisim_core/data/v1)."""
    if explicit:
        return Path(explicit).resolve()
    env = os.environ.get("TSUNAMISIM_DATA")
    if env:
        return Path(env).resolve()
    repo = REPO_ROOT / "data" / DATA_VERSION
    if (repo / "events.json").exists():
        return repo
    packaged = PKG_DIR / "data" / DATA_VERSION
    if (packaged / "events.json").exists():
        return packaged
    return repo


def event_dir(root: str | os.PathLike, event_id: str) -> Path:
    return Path(root) / "events" / event_id


def gauge_filename(gauge_id: str) -> str:
    """`coops:1617760` -> `coops_1617760.json`."""
    return gauge_id.replace(":", "_") + ".json"


def gauge_id_from_filename(name: str) -> str:
    stem = name.removesuffix(".json")
    src, _, rest = stem.partition("_")
    return f"{src}:{rest}" if rest else stem


def runs_root() -> Path:
    return REPO_ROOT / "runs"


def fixture_root() -> Path:
    """The synthetic test fixture's data root (tests/fixtures/data/v1); only present in a source checkout."""
    return REPO_ROOT / "tests" / "fixtures" / "data" / DATA_VERSION
