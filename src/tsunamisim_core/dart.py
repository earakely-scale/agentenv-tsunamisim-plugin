"""DART bottom-pressure data: parsing and cleaning (build time), loading, visibility and de-tided residuals (run time).

Per-event files live in ``data/v1/events/<event_id>/dart/<station>.json`` (contract section 3) with samples
``[t_utc, height_m, mode, release_utc]``: ``mode`` is the sample interval in minutes (15 standard, 1 event mode,
0.25 the 15-s burst at the start of event mode) and ``release_utc`` is when the sample becomes visible to the agent.

Release model (also written into every file and documented in docs/data-dart.md):

- ``trigger_utc`` is the first event-mode sample that is not back-fill at or after the origin: the start of the
  first 15-s burst in [origin, origin + 24 h] or, for a 1-min run with no 15-s burst that starts at or after the
  origin (event mode set by command), the first sample of that run. Null if neither exists.
- Event-mode samples (1-min and 15-s) at or after the start of their event-mode episode are released at
  ``t + latency_s`` (default 180 s).
- 1-min samples back-filled for times before their episode's trigger are released at ``trigger + latency_s``.
- Standard 15-min samples are released in six-hour batches: a sample with t in [6k h, 6(k+1) h) UTC is released at
  ``6(k+1) h + latency_s`` (NDBC: DART II sends 24 15-min values once every six hours).
- 15-s groups longer than 30 min, and burst-less 1-min runs covering whole clock hours, are retrieved blocks (not
  triggers): released at block end + latency_s if that is before the origin, otherwise withheld until
  origin + 24 h + latency_s.

Only numpy and the standard library are used here; ``scipy`` is not needed.
"""
from __future__ import annotations

import gzip
import json
import math
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

LATENCY_S = 180.0
BATCH_S = 6 * 3600.0
WINDOW_BEFORE_S = 3 * 86400.0
WINDOW_AFTER_S = 24 * 3600.0
TRIGGER_SEARCH_S = 24 * 3600.0
RADIUS_KM = 9000.0
FILL_VALUE = 9999.0
MODE_OF_T = {1: 15.0, 2: 1.0, 3: 0.25}
T_OF_MODE = {15.0: 1, 1.0: 2, 0.25: 3}
GRID_S = {1: 900, 2: 60, 3: 15}
BURST_GAP_S = 600.0  # 15-s samples closer than this belong to one burst
MAX_BURST_S = 1800.0  # a longer 15-s group is a retrieved high-resolution block, not a trigger burst
RUN_GAP_S = 20 * 60.0  # 1-min samples closer than this belong to one event-mode run
EARTH_R_KM = 6371.0
SPIKE_FLOOR_M = 3.0

# Tide constituents (degrees per hour) for the agent-side fit
CONSTITUENTS_DEG_PER_H = {"M2": 28.9841042, "S2": 30.0, "N2": 28.4397295, "K1": 15.0410686, "O1": 13.9430356}

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "v1"

RELEASE_MODEL_TEXT = (
    "trigger_utc = start of the first 15-s burst at or after origin (or, if a 1-min event-mode run without a 15-s "
    "burst starts at or after origin, its first sample); event-mode samples (1-min, 15-s) at or after their "
    "episode's trigger are released at t + latency_s; 1-min samples back-filled before the trigger are released at "
    "trigger + latency_s; standard 15-min samples with t in [6k h, 6(k+1) h) UTC are released at 6(k+1) h + "
    "latency_s (DART II sends 24 15-min values once every six hours); 15-s groups longer than 30 min are retrieved "
    "high-resolution blocks, and burst-less 1-min runs covering whole clock hours are retrieved 1-min blocks; neither "
    "is a trigger; both are released at block end + latency_s if that is before origin, otherwise withheld until "
    "origin + 24 h + latency_s (retrieval time unknown)."
)


# ---------------------------------------------------------------------------------------------------------------
# time helpers


def iso(t: float) -> str:
    """Epoch seconds -> ISO-8601 UTC string (whole seconds, ending in Z)."""
    return datetime.fromtimestamp(round(t), tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def epoch(s: str | float) -> float:
    """ISO-8601 UTC string (or epoch number) -> epoch seconds."""
    if isinstance(s, (int, float)):
        return float(s)
    s = s.strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.timestamp()


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_R_KM * math.asin(min(1.0, math.sqrt(a)))


# ---------------------------------------------------------------------------------------------------------------
# build-time parsing and cleaning (NDBC "YY MM DD hh mm ss T HEIGHT" text)


def parse_ndbc_text(text: str) -> tuple[list[tuple[float, int, float]], int]:
    """Parse NDBC DART text rows into (t_epoch, T, height) in file order. Returns (rows, n_malformed)."""
    rows: list[tuple[float, int, float]] = []
    bad = 0
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        p = line.split()
        try:
            if len(p) < 8:
                raise ValueError(line)
            y, mo, d, hh, mm, ss, tt = (int(x) for x in p[:7])
            h = float(p[7])
            if y < 100:
                y += 2000
            t = datetime(y, mo, d, hh, mm, ss, tzinfo=UTC).timestamp()
        except (ValueError, OverflowError):
            bad += 1
            continue
        if tt not in MODE_OF_T:
            bad += 1
            continue
        rows.append((t, tt, h))
    return rows, bad


def read_ndbc_file(path: str | Path) -> tuple[list[tuple[float, int, float]], int]:
    path = Path(path)
    raw = path.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return parse_ndbc_text(raw.decode("ascii", errors="replace"))


def _on_grid(t: float, tt: int) -> bool:
    return round(t) % GRID_S[tt] == 0


def clean_rows(rows: Iterable[tuple[float, int, float]]) -> tuple[list[tuple[float, int, float]], dict[str, int]]:
    """Remove fill values, exact duplicates, shifted duplicate blocks and (t, T) conflicts.

    - fill: height >= 9999 (NDBC missing value 9999.000) or not finite.
    - exact duplicate: same (t, T, height) seen before.
    - conflict: same (t, T) with a different height; the first row in file order is kept.
    - shifted duplicate block: off-grid rows (e.g. 1-min rows at hh:mm:15) are grouped by type, offset and clock
      hour; a group is a copy of on-grid data (the repeated hour blocks NDBC archives contain) and is dropped
      when at least 80 % of its rows equal the on-grid row of the same grid cell or of the previous cell (copies
      are sometimes lagged by one sample). Other off-grid groups (e.g. an hour present only as a shifted copy) are real data
      with an odd time stamp and are kept as they are.
    Returns the rows sorted by (t, T) and counts of what was removed.
    """
    stats = {"rows_in": 0, "fill": 0, "exact_duplicate": 0, "shifted_duplicate": 0, "conflict": 0,
             "off_grid_kept": 0}
    seen: dict[tuple[int, int], float] = {}
    rows = list(rows)
    stats["rows_in"] = len(rows)
    for t, tt, h in rows:
        if not math.isfinite(h) or h >= FILL_VALUE - 1e-6:
            stats["fill"] += 1
            continue
        key = (round(t), tt)
        if key in seen:
            if abs(seen[key] - h) < 5e-4:
                stats["exact_duplicate"] += 1
            else:
                stats["conflict"] += 1
            continue
        seen[key] = h
    off = sorted(k for k in seen if not _on_grid(*k))
    groups: list[list[tuple[int, int]]] = []
    for k in off:
        ti, tt = k
        g = groups[-1] if groups else None
        if g and g[-1][1] == tt and (g[-1][0] % GRID_S[tt]) == (ti % GRID_S[tt]) and \
                g[-1][0] // 3600 == ti // 3600:
            g.append(k)
        else:
            groups.append([k])
    drop: set[tuple[int, int]] = set()
    for g in groups:
        tt = g[0][1]
        step = GRID_S[tt]
        match = 0
        for ti, _ in g:
            cell = ti - ti % step
            h = seen[(ti, tt)]
            r0, r1 = seen.get((cell, tt)), seen.get((cell - step, tt))
            match += (r0 is not None and abs(r0 - h) < 5e-4) or (r1 is not None and abs(r1 - h) < 5e-4)
        if match >= 0.8 * len(g):
            drop.update(g)
            stats["shifted_duplicate"] += len(g)
        else:
            stats["off_grid_kept"] += len(g)
    out = [(float(k[0]), k[1], v) for k, v in seen.items() if k not in drop]
    out.sort(key=lambda r: (r[0], r[1]))
    return out, stats


def merge_sources(primary: Sequence[tuple[float, int, float]], secondary: Sequence[tuple[float, int, float]]
                  ) -> tuple[list[tuple[float, int, float]], int]:
    """Union of two cleaned row sets; on (t, T) clashes the primary row wins. Returns (rows, n_added_from_secondary)."""
    keys = {(round(t), tt) for t, tt, _ in primary}
    out = list(primary)
    added = 0
    for t, tt, h in secondary:
        if (round(t), tt) not in keys:
            out.append((t, tt, h))
            added += 1
    out.sort(key=lambda r: (r[0], r[1]))
    return out, added


def _groups(times: Sequence[float], gap: float) -> list[tuple[float, float]]:
    """Group sorted times into runs separated by more than ``gap`` seconds. Returns [(start, end)]."""
    runs: list[tuple[float, float]] = []
    for t in times:
        if runs and t - runs[-1][1] <= gap:
            runs[-1] = (runs[-1][0], t)
        else:
            runs.append((t, t))
    return runs


def event_mode_episodes(rows: Sequence[tuple[float, int, float]]
                        ) -> tuple[list[dict[str, Any]], list[tuple[float, float]], list[tuple[float, float]]]:
    """Find event-mode episodes and retrieved 15-s and 1-min blocks.

    15-s samples are grouped (gaps <= 10 min). A group lasting at most 30 min is a trigger burst (event mode sends
    15-s values for the first few minutes); a longer group is a retrieved high-resolution block (NDBC: the TWCs can
    retrieve 15-s data in one-hour blocks), which is not a trigger. Each 1-min run (samples within 20 min of each
    other) is an episode whose trigger is the first trigger burst starting between 15 min before the run and its
    end; 1-min samples before that trigger are back-fill. A burst-less 1-min run covering whole clock hours
    (hh:00 to hh:59) is a retrieved 1-min block, not a trigger. Trigger bursts outside every run are their own
    episodes. Returns (episodes [{start, end, trigger, basis, bursts}] sorted by trigger, retrieved 15-s blocks,
    retrieved 1-min blocks), blocks as [(start, end)].
    """
    t1 = sorted(t for t, tt, _ in rows if tt == 2)
    t3 = sorted(t for t, tt, _ in rows if tt == 3)
    groups3 = _groups(t3, BURST_GAP_S)
    bursts = [s for s, e in groups3 if e - s <= MAX_BURST_S]
    blocks = [(s, e) for s, e in groups3 if e - s > MAX_BURST_S]
    used: set[float] = set()
    eps: list[dict[str, Any]] = []
    blocks1: list[tuple[float, float]] = []
    for start, end in _groups(t1, RUN_GAP_S):
        inside = [b for b in bursts if start - 900.0 <= b <= end + 60.0]
        if inside:
            trig, basis = inside[0], "15-s burst"
            used.update(inside)
        elif round(start) % 3600 == 0 and round(end + 60.0) % 3600 == 0:
            # whole clock hours of 1-min data with no burst: a retrieved block, not a trigger
            blocks1.append((start, end))
            continue
        else:
            trig, basis = start, "1-min run (no 15-s burst)"
        eps.append({"start": min(start, trig), "end": end, "trigger": trig, "basis": basis, "bursts": inside})
    for b in bursts:
        if b not in used:
            eps.append({"start": b, "end": b, "trigger": b, "basis": "15-s burst", "bursts": [b]})
    eps.sort(key=lambda e: e["trigger"])
    return eps, blocks, blocks1


def _known_episodes(rows: Sequence[tuple[float, int, float]], known: Sequence[dict[str, float]]
                    ) -> list[dict[str, Any]]:
    """``event_mode_episodes``' list from episodes the caller knows. The trigger is the earliest time one of the
    episode's event-mode samples can come out (the later of its time and the known trigger): the known trigger, or the
    first sample after a gap that swallowed the back-fill and the burst. An episode with no sample is left out."""
    bursts = [s for s, _ in _groups(sorted(t for t, tt, _ in rows if tt == 3), BURST_GAP_S)]
    t3 = {round(t) for t, tt, _ in rows if tt == 3}
    out = []
    for k in known:
        t = [t for t, tt, _ in rows if tt != 1 and k["start"] - 1.0 <= t <= k["end"] + 1.0]
        if t:
            trig = min(max(x, k["trigger"]) for x in t)
            out.append({"start": min(t), "end": max(t), "trigger": trig,
                        "basis": "15-s burst" if round(trig) in t3 else "1-min run (no 15-s burst)",
                        "bursts": [b for b in bursts if k["trigger"] - 1.0 <= b <= k["end"] + 1.0]})
    return sorted(out, key=lambda e: e["trigger"])


def build_samples(rows: Sequence[tuple[float, int, float]], origin: float, latency_s: float = LATENCY_S,
                  known_episodes: Sequence[dict[str, float]] | None = None) -> dict[str, Any]:
    """Window cleaned rows to [origin - 3 d, origin + 24 h], attach release times, keep one sample per timestamp.

    Release times follow the module's release model. Where several modes share a timestamp the sample released
    first is kept (ties: the finer mode). Returns {samples, trigger_utc, trigger_basis, episodes, stats}.

    ``known_episodes`` ([{start, trigger, end}], epoch s; the DART emulator knows them) replaces the episodes
    inferred from the rows, which depend on rows that come later: a re-trigger's back-fill that touches the episode
    before it reads as one run, and a gap makes the rest of an episode a run or a retrieved block of its own. With
    them, a 1-min sample is released at the later of its time and its episode's trigger, + latency, and the trigger
    is announced with the first event-mode sample that comes out (``_known_episodes``).
    """
    w0, w1 = origin - WINDOW_BEFORE_S, origin + WINDOW_AFTER_S
    # episodes are found on rows with some margin so a run that starts before the window is seen whole
    margin = 6 * 3600.0
    near = [r for r in rows if w0 - margin <= r[0] <= w1 + margin]
    eps, blocks, blocks1 = event_mode_episodes(near)
    if known_episodes:
        eps, blocks, blocks1 = _known_episodes(near, known_episodes), [], []

    def release(t: float, tt: int) -> float:
        if tt == 1:
            return (math.floor(t / BATCH_S) + 1) * BATCH_S + latency_s
        for s, e in blocks if tt == 3 else blocks1:
            if s <= t <= e:
                # retrieved block: retrieval time unknown. Before the origin it is harmless to show it from its
                # end; after the origin it is withheld until after the window (never visible in an episode).
                return e + latency_s if e + latency_s <= origin else w1 + latency_s
        if tt == 3:
            return t + latency_s
        if known_episodes:
            own = [max(t, k["trigger"]) for k in known_episodes if k["start"] - 1.0 <= t <= k["end"] + 1.0]
            return min(own, default=t) + latency_s
        for e in eps:
            if e["start"] - 1.0 <= t <= e["end"] + 1.0:
                if t < e["trigger"]:
                    return e["trigger"] + latency_s
                return t + latency_s
        return t + latency_s

    best: dict[int, tuple[float, int, float, float]] = {}
    dropped_overlap = 0
    for t, tt, h in near:
        if not (w0 <= t <= w1):
            continue
        rel = release(t, tt)
        key = round(t)
        cand = (t, tt, h, rel)
        if key in best:
            dropped_overlap += 1
            cur = best[key]
            if (rel, -tt) < (cur[3], -cur[1]):
                best[key] = cand
        else:
            best[key] = cand
    keep = [best[k] for k in sorted(best)]
    # trigger: first trigger burst (any, incl. re-triggers inside a run) or first start of a burst-less 1-min run,
    # at or after the origin and within 24 h
    cands = [(b, "15-s burst") for e in eps for b in e["bursts"]]
    cands += [(e["trigger"], e["basis"]) for e in eps if known_episodes or e["basis"] != "15-s burst"]
    cands = sorted(c for c in cands if origin <= c[0] <= origin + TRIGGER_SEARCH_S)
    trig, basis = cands[0] if cands else (None, None)
    in_mode_at_origin = any(e["start"] < origin <= e["end"] + 60.0 and e["trigger"] < origin for e in eps)
    counts = {"15": 0, "1": 0, "0.25": 0}
    for _, tt, _, _ in keep:
        counts[_mode_key(MODE_OF_T[tt])] += 1
    samples = [[iso(t), round(h, 3), MODE_OF_T[tt], iso(rel)] for t, tt, h, rel in keep]
    return {
        "samples": samples,
        "trigger_utc": iso(trig) if trig is not None else None,
        "trigger_basis": basis,
        "event_mode_at_origin": bool(in_mode_at_origin),
        "episodes": [{"start_utc": iso(e["start"]), "end_utc": iso(e["end"]), "trigger_utc": iso(e["trigger"]),
                      "basis": e["basis"], "bursts_utc": [iso(b) for b in e["bursts"]]}
                     for e in eps if e["end"] >= w0 and e["start"] <= w1],
        "retrieved_15s_blocks": [[iso(a), iso(b)] for a, b in blocks if b >= w0 and a <= w1],
        "retrieved_1min_blocks": [[iso(a), iso(b)] for a, b in blocks1 if b >= w0 and a <= w1],
        "stats": {"same_time_other_mode_dropped": dropped_overlap, "counts_by_mode": counts},
    }


def _mode_key(m: float) -> str:
    return "0.25" if m == 0.25 else str(int(m))


# ---------------------------------------------------------------------------------------------------------------
# run time: load, visible, residual


def path_for(event_id: str, station: str, data_dir: str | Path | None = None) -> Path:
    base = Path(data_dir) if data_dir is not None else DATA_DIR
    return base / "events" / event_id / "dart" / f"{station}.json"


def _arrays(samples: Sequence[Sequence[Any]]) -> dict[str, np.ndarray]:
    n = len(samples)
    t = np.empty(n)
    h = np.empty(n)
    m = np.empty(n)
    r = np.empty(n)
    for i, s in enumerate(samples):
        t[i] = epoch(s[0])
        h[i] = np.nan if s[1] is None else float(s[1])
        m[i] = float(s[2])
        r[i] = epoch(s[3]) if len(s) > 3 and s[3] is not None else t[i]
    return {"t": t, "h": h, "mode": m, "release": r}


def load(event_id: str, station: str, data_dir: str | Path | None = None) -> dict[str, Any]:
    """Load one DART file. Adds numpy arrays ``t``, ``h``, ``mode``, ``release`` (epoch s) and ``origin`` (epoch s)."""
    rec = json.loads(path_for(event_id, station, data_dir).read_text())
    rec.update(_arrays(rec["samples"]))
    rec["origin"] = epoch(rec["origin_utc"]) if rec.get("origin_utc") else None
    return rec


def _as_arrays(samples: Any) -> dict[str, np.ndarray]:
    if isinstance(samples, dict) and "t" in samples and "release" in samples:
        return {k: np.asarray(samples[k]) for k in ("t", "h", "mode", "release")}
    if isinstance(samples, dict) and "samples" in samples:
        return _arrays(samples["samples"])
    return _arrays(samples)


def visible(samples: Any, now: str | float) -> dict[str, np.ndarray]:
    """Samples released at or before ``now``: dict of arrays t, h, mode, release (sorted by t)."""
    a = _as_arrays(samples)
    now_s = epoch(now)
    k = (a["release"] <= now_s) & (a["t"] <= now_s)
    return {key: v[k] for key, v in a.items()}


def _design(t_h: np.ndarray, t_mid_h: float, names: Sequence[str] = tuple(CONSTITUENTS_DEG_PER_H)) -> np.ndarray:
    cols = [np.ones_like(t_h), (t_h - t_mid_h) / 24.0]
    for name in names:
        ang = np.radians(CONSTITUENTS_DEG_PER_H[name]) * t_h
        cols += [np.cos(ang), np.sin(ang)]
    return np.column_stack(cols)


def _wls(x: np.ndarray, y: np.ndarray, w: np.ndarray, ridge: float) -> np.ndarray:
    sw = np.sqrt(w)
    a = x * sw[:, None]
    b = y * sw
    ata = a.T @ a
    reg = ridge * np.trace(ata) / ata.shape[0] * np.eye(ata.shape[0])
    reg[0, 0] = 0.0
    reg[1, 1] = 0.0
    return np.linalg.solve(ata + reg, a.T @ b)


def _harmonic(t: np.ndarray, h: np.ndarray, w: np.ndarray, names: Sequence[str], ridge: float) -> Any:
    t0 = t.min()
    th = (t - t0) / 3600.0
    mid = 0.5 * (th.min() + th.max())
    x = _design(th, mid, names)
    keep = np.ones(t.size, bool)
    coef = _wls(x, h, w, ridge)
    for _ in range(2):
        r = h - x @ coef
        mad = np.median(np.abs(r[keep] - np.median(r[keep])))
        keep = np.abs(r) <= max(0.05, 6 * 1.4826 * mad)
        if keep.sum() < x.shape[1] + 2:
            break
        coef = _wls(x[keep], h[keep], w[keep], ridge)

    def predict(tt: Any, _c=coef, _t0=t0, _mid=mid, _n=tuple(names)) -> np.ndarray:
        tt = np.asarray(tt, float)
        return _design((tt - _t0) / 3600.0, _mid, _n) @ _c

    return predict


def spike_mask(h: np.ndarray, *, window: int = 11, floor_m: float = SPIKE_FLOOR_M, k_mad: float = 10.0
               ) -> np.ndarray:
    """True for samples deviating from a ``window``-sample running median by more than max(floor_m, k_mad * MAD).

    DART archives keep transmission glitches (single samples tens of metres off, short corrupted blocks). The floor
    (3 m) sits above any DART tsunami amplitude on record, so real waves are not flagged.
    """
    h = np.asarray(h, float)
    n = h.size
    if n < 3:
        return np.zeros(n, bool)
    w = min(window, n if n % 2 else n - 1)
    half = w // 2
    pad = np.pad(h, half, mode="constant", constant_values=np.nan)
    med = np.nanmedian(np.lib.stride_tricks.sliding_window_view(pad, w), axis=1)
    dev = np.abs(h - med)
    mad = np.nanmedian(dev)
    return dev > max(floor_m, k_mad * 1.4826 * mad)


def tide_fit(t: np.ndarray, h: np.ndarray, mode: np.ndarray, *, ridge: float = 1e-3) -> tuple[Any, str]:
    """Fit a tide model to (t, h). Returns (predict(t) -> h, method).

    - span >= 24 h and >= 16 samples: harmonic M2, S2, N2, K1, O1 + mean + linear drift, weighted by sample
      interval, lightly ridge-regularised (a 3-day window cannot fully separate M2/S2/N2 or K1/O1);
    - 12 h <= span < 24 h and >= 10 samples: reduced harmonic M2, K1 + mean + drift;
    - span >= 1 h and >= 4 samples: robust local linear fit on the last 6 h;
    - otherwise the mean (or NaN with no data).
    Spikes (see :func:`spike_mask`) are removed first; harmonic fits then drop, in two passes, samples deviating
    by more than max(5 cm, 6 MAD) from the previous fit.
    """
    ok = np.isfinite(h)
    t, h, mode = t[ok], h[ok], mode[ok]
    if t.size >= 3:
        ok = ~spike_mask(h)
        t, h, mode = t[ok], h[ok], mode[ok]
    if t.size == 0:
        return (lambda tt: np.full(np.shape(tt), np.nan)), "none"
    w = mode / 15.0
    span_h = (t.max() - t.min()) / 3600.0
    if span_h >= 24.0 and t.size >= 16:
        return _harmonic(t, h, w, tuple(CONSTITUENTS_DEG_PER_H), ridge), "harmonic-M2S2N2K1O1"
    if span_h >= 12.0 and t.size >= 10:
        return _harmonic(t, h, w, ("M2", "K1"), ridge), "harmonic-M2K1"
    if span_h >= 1.0 and t.size >= 4:
        sel = t >= t.max() - 6 * 3600.0
        ts, hs = t[sel], h[sel]
        if ts.size < 3:
            ts, hs = t, h
        tc = ts.max()
        x = np.vander((ts - tc) / 3600.0, 2)
        coef, *_ = np.linalg.lstsq(x, hs, rcond=None)
        r = hs - x @ coef
        mad = np.median(np.abs(r - np.median(r)))
        keep = np.abs(r) <= max(0.05, 6 * 1.4826 * mad)
        if keep.sum() >= 3:
            coef, *_ = np.linalg.lstsq(x[keep], hs[keep], rcond=None)

        def predict_p(tt: Any, _c=coef, _tc=tc) -> np.ndarray:
            tt = np.asarray(tt, float)
            return np.vander((tt - _tc) / 3600.0, 2) @ _c

        return predict_p, "robust-poly1"
    mean = float(np.mean(h))
    return (lambda tt: np.full(np.shape(tt), mean)), "mean"


def quality(samples: Any, origin: str | float) -> dict[str, Any]:
    """Build-time quality summary over the whole window (all samples visible): spikes, the median post-origin
    residual (a step or tide-fit failure shows as a large offset), and the pre-origin fit RMS."""
    o = epoch(origin)
    q = residual(samples, o + WINDOW_AFTER_S + 2 * BATCH_S, origin=o)
    good = ~q["spike"] & np.isfinite(q["residual"])
    pre, post = good & (q["t"] < o), good & (q["t"] >= o)
    med_post = float(np.median(q["residual"][post])) if post.any() else None
    rms_pre = float(np.sqrt(np.mean(q["residual"][pre] ** 2))) if pre.any() else None
    flags = []
    if int(q["spike"].sum()):
        flags.append("spikes")
    if med_post is not None and abs(med_post) > 0.3:
        flags.append("post_origin_offset")
    if rms_pre is not None and rms_pre > 0.1:
        flags.append("noisy_pre_origin")
    if q["method"] != "harmonic-M2S2N2K1O1":
        flags.append(f"tide_fit_{q['method']}")
    return {"n_spikes": int(q["spike"].sum()),
            "post_origin_median_residual_m": None if med_post is None else round(med_post, 3),
            "pre_origin_fit_rms_m": None if rms_pre is None else round(rms_pre, 4),
            "tide_method_full_window": q["method"], "flags": flags}


def residual(samples: Any, now: str | float, origin: str | float | None = None) -> dict[str, Any]:
    """Visible samples with a de-tided residual: height minus a tide fit made only on visible samples before origin.

    ``samples`` is a record from :func:`load` (its ``origin_utc`` is used) or a samples list (then pass
    ``origin``). Returns {t, h, mode, release, tide, residual, spike (arrays), method, n_fit}; ``spike`` marks
    transmission glitches (kept in the data, as they were really transmitted) that consumers should ignore.
    """
    if origin is None:
        if isinstance(samples, dict) and samples.get("origin_utc"):
            origin = samples["origin_utc"]
        else:
            raise ValueError("origin is required when samples is not a loaded record")
    o = epoch(origin)
    v = visible(samples, now)
    pre = v["t"] < o
    predict, method = tide_fit(v["t"][pre], v["h"][pre], v["mode"][pre])
    tide = predict(v["t"]) if v["t"].size else np.empty(0)
    return {**v, "tide": tide, "residual": v["h"] - tide, "spike": spike_mask(v["h"]), "method": method,
            "n_fit": int(pre.sum())}
