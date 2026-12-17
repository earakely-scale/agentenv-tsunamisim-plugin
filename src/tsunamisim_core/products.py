"""Products: the agent's issued threat products (validation, EXERCISE stamp, the level timeline) and the derived
observation products it reads (the de-meaned gauge residual and the de-tided DART residual).

Every derived observation uses only data released before the episode starts (information feasibility)."""

from __future__ import annotations

import math
import numpy as np

from .data import LEVEL_NAMES, Dart, Gauge, epoch_to_iso

EXERCISE = "EXERCISE EXERCISE EXERCISE"
MAX_HEADLINE = 300


# ---------------------------------------------------------------- issued products

def validate_levels(levels, zone_ids: list[str]) -> tuple[dict[str, int], list[str]]:
    """Return (clean levels, errors). Accepts {zone_id: level} or [{zone_id, level}]. Levels are ints 0..3."""
    errors: list[str] = []
    clean: dict[str, int] = {}
    known = set(zone_ids)
    if isinstance(levels, list):
        pairs = []
        for row in levels:
            if isinstance(row, dict) and "zone_id" in row and "level" in row:
                pairs.append((row["zone_id"], row["level"]))
            else:
                errors.append(f"bad entry {row!r}: expected {{zone_id, level}}")
    elif isinstance(levels, dict):
        pairs = list(levels.items())
    else:
        return {}, ["levels must be an object {zone_id: level}"]
    if not pairs and not errors:
        errors.append("levels is empty: list at least one zone")
    for zid, lv in pairs:
        if zid not in known:
            errors.append(f"unknown zone_id {zid!r}")
            continue
        if isinstance(lv, bool) or not isinstance(lv, (int, float)) or not math.isfinite(lv) or float(lv) != int(lv) \
                or not 0 <= int(lv) <= 3:
            errors.append(f"{zid}: level must be an integer 0..3 (got {lv!r})")
            continue
        clean[zid] = int(lv)
    return clean, errors


def stamp_headline(headline: str | None) -> str:
    h = " ".join(str(headline or "").split())[:MAX_HEADLINE]
    return f"{EXERCISE} {h}".strip()


def make_product(seq: int, t: float, levels: dict[str, int], headline: str, by: str = "agent") -> dict:
    return {"seq": seq, "issued_utc": epoch_to_iso(t), "t": float(t), "levels": dict(sorted(levels.items())),
            "headline": stamp_headline(headline), "exercise": True, "by": by}


def levels_at(products: list[dict], t: float, zone_ids: list[str] | None = None) -> dict[str, int]:
    """Levels in effect at time t (products with issue time <= t, in order)."""
    cur: dict[str, int] = {}
    for p in sorted(products, key=lambda p: (p["t"], p["seq"])):
        if p["t"] <= t:
            cur.update(p["levels"])
    if zone_ids is not None:
        cur = {z: cur.get(z, 0) for z in zone_ids}
    return cur


def level_matrix(products: list[dict], zone_ids: list[str], t_grid: np.ndarray) -> np.ndarray:
    """int8 [Z, T]: the level of each zone at each scored minute (a product counts from its issue time on)."""
    idx = {z: i for i, z in enumerate(zone_ids)}
    out = np.zeros((len(zone_ids), t_grid.size), dtype=np.int8)
    for p in sorted(products, key=lambda p: (p["t"], p["seq"])):
        start = int(np.searchsorted(t_grid, p["t"] - 1e-6, side="left"))
        for zid, lv in p["levels"].items():
            if zid in idx:
                out[idx[zid], start:] = lv
    return out


def timeline(products: list[dict], zone_ids: list[str], t_start: float, horizon: float) -> dict:
    """Per zone, the level change points [[t_utc, level], ...] from t_start to the horizon (zones never raised are
    omitted). Products before t_start count from t_start; products at or after the horizon are dropped."""
    out: dict[str, list] = {}
    cur = {z: 0 for z in zone_ids}
    for p in sorted(products, key=lambda p: (p["t"], p["seq"])):
        if p["t"] >= horizon:
            continue
        t = max(p["t"], t_start)
        for zid, lv in p["levels"].items():
            if zid not in cur or cur[zid] == lv:
                continue
            seq = out.setdefault(zid, [[epoch_to_iso(t_start), 0]])
            if seq[-1][0] == epoch_to_iso(t):
                seq[-1][1] = lv
            else:
                seq.append([epoch_to_iso(t), lv])
            cur[zid] = lv
    return out


def describe_levels(levels: dict[str, int]) -> dict[str, list[str]]:
    """Group zone ids by level name for compact display (level 0 omitted)."""
    out: dict[str, list[str]] = {}
    for zid, lv in sorted(levels.items()):
        if lv:
            out.setdefault(LEVEL_NAMES[lv], []).append(zid)
    return out


# ---------------------------------------------------------------- derived observation products

def gauge_offset(g: Gauge, origin: float, known_at: float) -> tuple[float, int]:
    """Mean of raw - tide_agent over origin - 3 h .. origin, using samples visible at `known_at` (falls back to the
    median over the 24 h before origin). Returns (offset_m, n_samples)."""
    t = g.t
    vis = t + g.latency_s <= known_at
    r = g.raw - g.tide
    for lo, fn in ((origin - 3 * 3600, np.mean), (origin - 24 * 3600, np.median)):
        sel = vis & (t >= lo) & (t < origin) & np.isfinite(r)
        if sel.sum() >= 30 or (fn is np.median and sel.any()):
            return float(fn(r[sel])), int(sel.sum())
    return 0.0, 0


# Tidal periods in hours.
PERIODS_H = {"M2": 12.4206012, "S2": 12.0, "N2": 12.65834751, "K1": 23.93447213, "O1": 25.81933871}


def _design(t: np.ndarray, t_ref: float, names: tuple[str, ...]) -> np.ndarray:
    x = (t - t_ref) / 3600.0
    cols = [np.ones_like(x), x / 24.0]
    for n in names:
        w = 2 * np.pi / PERIODS_H[n]
        cols += [np.cos(w * x), np.sin(w * x)]
    return np.stack(cols, axis=1)


def dart_tide_fit(d: Dart, origin: float, known_at: float) -> tuple[np.ndarray, str]:
    """A pre-event tide for DART heights: a least-squares harmonic fit (mean, trend and the constituents the record
    can resolve) on samples before origin that were released by `known_at`. Uses a shipped `tide_agent` if present.
    Returns (tide on d.t, method)."""
    if d.tide is not None:
        return d.tide, "shipped"
    sel = (d.t < origin) & (d.release <= known_at) & np.isfinite(d.height)
    sel &= d.t >= origin - 15 * 86400
    if sel.sum() < 8:
        base = float(np.nanmedian(d.height[sel])) if sel.any() else float("nan")
        return np.full(d.t.shape, base), "none" if not sel.any() else "mean"
    span_d = (d.t[sel].max() - d.t[sel].min()) / 86400.0
    if span_d >= 15:
        names = ("M2", "S2", "N2", "K1", "O1")
    elif span_d >= 2:
        names = ("M2", "K1")
    elif span_d >= 0.6:
        names = ("M2",)
    else:
        return np.full(d.t.shape, float(np.median(d.height[sel]))), "mean"
    A = _design(d.t[sel], origin, names)
    coef, *_ = np.linalg.lstsq(A, d.height[sel], rcond=None)
    return _design(d.t, origin, names) @ coef, "harmonic:" + "+".join(names)


def decimate(t: np.ndarray, min_gap_s: float = 60.0) -> np.ndarray:
    """Indices that keep samples at least `min_gap_s` apart (the first sample always kept)."""
    keep = []
    last = -np.inf
    for i, ti in enumerate(t):
        if ti - last >= min_gap_s - 1e-6:
            keep.append(i)
            last = ti
    return np.array(keep, dtype=int)


def rnd(x, nd: int = 3):
    """Round for JSON; NaN -> None."""
    if x is None:
        return None
    x = float(x)
    return None if not np.isfinite(x) else round(x, nd) + 0.0   # + 0.0 turns -0.0 into 0.0
