"""The eval set's key, ``evalkey-1`` (docs/v3/model-runs.md, "The cut at R_idle 3, and an eval key from eight
labels"): one task's label made ``N_LABELS`` times, each time with its own seed and its own top-up streams, and the
mean of their tables as the task's one label. Everything is derived from the mean: R_idle, the Bayes levels, every
score and the scored minutes.

The label code is not changed. ``label_streams`` swaps two things for one labelling, as a relabel with a new seed
would:

- the zone engine's episode seed, ``seed_of("oracle-int", season, season seed, index)`` in the generator, becomes
  ``seed_of("oracle-int-evalkey-1", season, c_j, index)``;
- the top-up draws (``zoneint.prior_rng`` with extra >= 1) move to streams of their own,
  ``SeedSequence([PRIOR_SEED_TAG, catalogue seed, row, zone, extra, t_j])``. The packed draws (extra 0) stay the
  catalogue's, so every label shares them.

``c_j`` and ``t_j`` come from the withheld master seed (``label_seeds``). The check (``check``) compares the two
fixed halves of the labels, 0-3 and 4-7."""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path

import numpy as np

from . import oracle as O
from . import regret as RG

VERSION = "evalkey-1"
N_LABELS = 8
HALVES = ((0, 1, 2, 3), (4, 5, 6, 7))
DIR = "evalkey"                       # <season dir>/evalkey/<episode id>.npz
BUDGET = 256                          # label A's COND_BUDGET, M_HIGH and TAIL_DRAWS
LIMITS = {
    "policy_score": 0.10,             # check 3's five policies: |score(H1) - score(H2)|
    "cross_score": 0.90,              # each half's Bayes action scored under the other half
    "r_idle_rel_main": 0.25,          # main: |R_idle(H1) - R_idle(H2)| <= 0.25 x the key's R_idle
    "r_idle_abs_quiet": 0.25,         # quiet: the same difference, absolute
    "main_r_idle": RG.IDLE_CUTOFF,    # the type under the key: main >= 0.7, quiet < 0.7
}
POLICIES = ("R2", "R3", "bayes_late10", "bayes_lower", "bayes_higher")
LATE_MIN = 10
# meta a member label has that differs from label to label and is not carried into the key (the seeds are withheld)
WITHHELD = ("seed",)
MEMBER_FIELDS = ("seconds", "code_commit")


def seed_of(*parts) -> int:
    """The generator's seed derivation (``v2_generate_season.seed_of``), here so that this module needs no script."""
    return int.from_bytes(hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()[:8], "little")


def label_seeds(master: int, season: str, index: int, j: int) -> tuple[int, int]:
    """(c_j, t_j) of label ``j`` of one task: the label's seed and its top-up streams' seed."""
    if not 0 <= int(j) < N_LABELS:
        raise ValueError(f"label number {j} outside 0..{N_LABELS - 1}")
    return (seed_of(f"{VERSION}-label", int(master), season, int(index), int(j)),
            seed_of(f"{VERSION}-topup", int(master), season, int(index), int(j)))


def episode_seed(season: str, c: int, index: int) -> int:
    """The zone engine's episode seed of a label with seed ``c``."""
    return seed_of(f"oracle-int-{VERSION}", season, int(c), int(index))


def own_topup_rng(prior_rng, t: int):
    """``zoneint.prior_rng`` with the top-up draws (extra >= 1) on streams of their own, seeded by ``t``; the packed
    draws (extra 0) unchanged."""
    def rng(cat_seed: int, row_id: int, zone: int, extra: int = 0) -> np.random.SeedSequence:
        if int(extra) == 0:
            return prior_rng(cat_seed, row_id, zone, extra)
        from . import zoneint as ZI

        return np.random.SeedSequence([ZI.PRIOR_SEED_TAG, int(cat_seed), int(row_id), int(zone), int(extra), int(t)])
    return rng


@contextlib.contextmanager
def label_streams(gen, season: str, index: int, master: int, j: int):
    """For one labelling of task ``index`` in ``season``: the generator module ``gen`` (``v2_generate_season``) and
    ``zoneint`` give label ``j``'s episode seed and top-up streams, and the label budgets are label A's. Restored on
    exit."""
    from . import integrated as INT
    from . import zoneint as ZI

    c, t = label_seeds(master, season, index, j)
    seed0, rng0 = gen.seed_of, ZI.prior_rng
    budgets = (INT.COND_BUDGET, INT.M_HIGH, INT.TAIL_DRAWS)
    if budgets != (BUDGET,) * 3:
        raise ValueError(f"the label budgets are {budgets}, not label A's {BUDGET}")

    def seed_of_label(*parts):
        if parts and parts[0] == "oracle-int":
            if str(parts[1]) != season or int(parts[3]) != int(index):
                raise ValueError("label_streams is set for another task")
            return episode_seed(season, c, index)
        return seed0(*parts)

    gen.seed_of, ZI.prior_rng = seed_of_label, own_topup_rng(rng0, t)
    try:
        yield
    finally:
        gen.seed_of, ZI.prior_rng = seed0, rng0


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def average(members: list[O.OracleResult], member_sha256: list[str] | None = None) -> O.OracleResult:
    """The mean of the members' tables (float64, stored float32); ``p_se`` = sqrt(sum se^2) / n. The members must be
    one task's labels: the same minutes, zones, origin, horizon, row posterior (``ess``), episode and oracle version.
    The key's meta is what every member has alike (the seeds left out), its label version, the number of labels and
    each member's file hash, seconds and top-up counts."""
    n = len(members)
    if n < 2:
        raise ValueError("an average needs at least two labels")
    a = members[0]
    for i, m in enumerate(members[1:], 1):
        same = {"minutes": np.array_equal(m.t_grid, a.t_grid), "zones": m.zone_ids == a.zone_ids,
                "origin": m.origin == a.origin, "horizon": m.horizon == a.horizon,
                "ess": np.array_equal(m.tables["ess"], a.tables["ess"]),
                "episode": m.meta.get("episode_id") == a.meta.get("episode_id"),
                "oracle version": m.meta.get("oracle_version") == a.meta.get("oracle_version")}
        bad = [k for k, v in same.items() if not v]
        if bad:
            raise ValueError(f"label {i} differs from label 0 in {', '.join(bad)}: not one task's labels")
        if m.meta.get("label_version"):
            raise ValueError(f"label {i} is already a key ({m.meta['label_version']})")
    if a.meta.get("label_version"):
        raise ValueError(f"label 0 is already a key ({a.meta['label_version']})")
    tables = {k: np.mean(np.stack([m.tables[k].astype(np.float64) for m in members]), axis=0).astype(np.float32)
              for k in O.TABLE_KEYS}
    se2 = np.sum(np.stack([m.tables["p_se"].astype(np.float64) ** 2 for m in members]), axis=0)
    tables["p_se"] = (np.sqrt(se2) / n).astype(np.float32)
    tables["ess"] = np.array(a.tables["ess"], np.float64)
    enc = [{k: json.dumps(v, sort_keys=True, default=O._json_default) for k, v in m.meta.items()} for m in members]
    keys = set().union(*enc)
    common = {k: a.meta[k] for k in sorted(keys) if k not in WITHHELD and all(e.get(k) == enc[0].get(k) for e in enc)}
    differ = sorted(k for k in keys if k not in common and k not in WITHHELD)
    if member_sha256 is not None and len(member_sha256) != n:
        raise ValueError("one file hash per label")
    mem = []
    for i, m in enumerate(members):
        ze = m.meta.get("zone_engine") or {}
        mem.append({"label": i, **({"sha256": member_sha256[i]} if member_sha256 else {}),
                    **{k: m.meta.get(k) for k in MEMBER_FIELDS if k in m.meta},
                    "topups": ze.get("topups"), "draws": ze.get("draws")})
    meta = {**common, "label_version": VERSION, "n_labels": n, "complete": True,
            "tables": f"averaged: the mean of {n} labels' tables ({VERSION})", "members": mem,
            "members_differ": differ}
    return O.OracleResult(tables=tables, t_grid=np.array(a.t_grid, np.float64), origin=a.origin, horizon=a.horizon,
                          zone_ids=list(a.zone_ids), meta=meta)


def is_key(res: O.OracleResult) -> bool:
    return res.meta.get("label_version") == VERSION and bool(res.meta.get("complete"))


def key_path(season_dir: str | Path, episode_id: str) -> Path:
    return Path(season_dir) / DIR / f"{episode_id}.npz"


def read_key(season_dir: str | Path, episode_id: str) -> Path | None:
    """The task's key when the season has one for it, else None. A file there that is not a complete key raises."""
    p = key_path(season_dir, episode_id)
    if not p.exists():
        return None
    meta = O.read_result(p).meta
    if meta.get("label_version") != VERSION or not meta.get("complete"):
        raise ValueError(f"{episode_id}: {DIR}/{p.name} is not a complete {VERSION} key "
                         f"(label_version {meta.get('label_version')!r})")
    return p


# ---------------------------------------------------------------- the check on the halves

def _idle(ec: np.ndarray) -> float:
    if ec.shape[2] == 0:
        return 0.0
    return RG.regret_of_levels(ec, np.zeros((ec.shape[0], ec.shape[2]), np.int8))["R"]


def scored(ec: np.ndarray, levels: np.ndarray, k: int) -> dict:
    """A level matrix over all the label's minutes, scored as play scores it: R over every minute, less the idle
    regret of the ``k`` minutes before the session's first page, against R_idle over the scored minutes."""
    cut, r_idle = _idle(ec[:, :, :k]), _idle(ec[:, :, k:])
    r = RG.regret_of_levels(ec, levels)["R"]
    return {"R": float(r), "R_idle": float(r_idle), **RG.task_score(max(r - cut, 0.0), r_idle)}


def bayes_full(ec: np.ndarray, k: int) -> np.ndarray:
    """The Bayes levels over the scored minutes, 0 before the session's first page."""
    lv = np.zeros((ec.shape[0], ec.shape[2]), np.int8)
    lv[:, k:] = O.bayes_levels(ec[:, :, k:])
    return lv


def variants(full: np.ndarray, k: int) -> dict[str, np.ndarray]:
    """Check 3's three Bayes-based policies from Bayes levels ``full``: 10 minutes late, one level lower where above
    none, one level higher where below a major warning (over the scored minutes)."""
    T = full.shape[1]
    late = np.zeros_like(full)
    late[:, k + LATE_MIN:] = full[:, k:T - LATE_MIN]
    lower = np.maximum(full.astype(int) - 1, 0).astype(np.int8)
    higher = full.copy()
    higher[:, k:] = np.minimum(full[:, k:].astype(int) + 1, 3).astype(np.int8)
    return {"bayes_late10": late, "bayes_lower": lower, "bayes_higher": higher}


def check(ec_h1: np.ndarray, ec_h2: np.ndarray, ec_key: np.ndarray, k: int, r2: np.ndarray, r3: np.ndarray,
          task_set: str) -> dict:
    """The key's check on one task: the halves' expected costs, the key's, the session cut ``k``, R2's and R3's
    levels (one Session run each) and the task's set ("main" or "quiet"). Each part has its numbers and ``pass``."""
    if task_set not in ("main", "quiet"):
        raise ValueError(f"task set {task_set!r}")
    pols = {"R2": r2, "R3": r3, **variants(bayes_full(ec_key, k), k)}
    c1 = {}
    for n in POLICIES:
        s1, s2 = scored(ec_h1, pols[n], k)["score"], scored(ec_h2, pols[n], k)["score"]
        c1[n] = {"H1": s1, "H2": s2, "diff": abs(s1 - s2), "pass": abs(s1 - s2) <= LIMITS["policy_score"]}
    x12 = scored(ec_h2, bayes_full(ec_h1, k), k)["score"]
    x21 = scored(ec_h1, bayes_full(ec_h2, k), k)["score"]
    ri1, ri2, rik = _idle(ec_h1[:, :, k:]), _idle(ec_h2[:, :, k:]), _idle(ec_key[:, :, k:])
    gap = abs(ri1 - ri2)
    tol = LIMITS["r_idle_rel_main"] * rik if task_set == "main" else LIMITS["r_idle_abs_quiet"]
    keeps = rik >= LIMITS["main_r_idle"] if task_set == "main" else rik < LIMITS["main_r_idle"]
    out = {"set": task_set, "minutes_cut": int(k),
           "policies": c1,
           "cross": {"H1_under_H2": x12, "H2_under_H1": x21, "pass": min(x12, x21) >= LIMITS["cross_score"]},
           "r_idle": {"H1": ri1, "H2": ri2, "key": rik, "gap": gap, "tol": tol, "pass": gap <= tol},
           "type": {"key_R_idle": rik, "pass": bool(keeps)}}
    out["fail"] = ([f"policy {n}" for n, v in c1.items() if not v["pass"]]
                   + [p for p in ("cross", "r_idle", "type") if not out[p]["pass"]])
    out["pass"] = not out["fail"]
    return out
