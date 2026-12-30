"""Build the static Hugging Face Space (the replay viewer) from episode logs. Nothing is uploaded.

    .venv/bin/python scripts/hub_space.py runs/refs [runs/<model-run> ...] [--out build/hf-space]
        [--data-root data/v1] [--rescore] [--no-isochrones] [--label TAG=NAME ...] [--default-event ID]

Reads every episode log `runs/<run>/episodes/<event_id>.<tag>.json` (schema tsunamisim-episode/1, see
src/tsunamisim_core/logs.py) and writes, under --out:

- the viewer (hub/space/index.html, style.css, app.js) and data/land.json (Natural Earth coastlines);
- data/replays/<event_id>__<tag>.json, one replay per episode: the event, the player, every zone with its truth
  (H2, Z, T_z, T_end and the truth level by decision D1: 3 m and 1 m on the crest Z, 0.3 m on the half-swing H2), the
  level timeline, the de-tided residual of each scored zone's gauge (2-min bins over origin to the horizon, the sample
  of largest magnitude in each bin, so crests and troughs survive), the travel-time isochrones (1-h contours of
  tsunamisim_core.forecast.travel_time_field at the final epicentre), the desk log (wake-up digests, tool calls with
  short argument and result summaries, products), the score and the comparison across every player on the event;
- data/index.json: {default: {event, player}, events: [{id, label, split}], runs: [{event, tag, name, kind, file}]};
- README.md with the Hugging Face Space front matter.

The residual is the truth residual (tsunamisim_core.truth.residual): CO-OPS gauges are de-tided with CO-OPS's
prediction, other gauges with the whole-window harmonic fit stored in truth.json (`tide_models`), falling back to the
agent's pre-event tide when no fit is stored. When the same (event, tag) appears in several run folders, the last one
given wins. --rescore scores every log again with the current truth (tsunamisim_core.logs.rescore_log).

V2: --config hub/v2/release.json builds the V2 Space instead (scripts/hub_space_v2.py): replays of simulated Tier-1
episodes with what the agent saw and the oracle's posterior, beside the real-event track's replays."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsunamisim_core import data as D
from tsunamisim_core import paths
from tsunamisim_core import truth as TR
from tsunamisim_core.tides import TideModel

VIEWER = ROOT / "hub" / "space"
VIEWER_FILES = ("index.html", "style.css", "app.js")
DEFAULT_EVENT = "2025-07-29-kamchatka"
REPO = "https://github.com/earakely-scale/agentenv-tsunamisim-plugin"
DATASET = "https://huggingface.co/datasets/earakely-scale/TsunamiSimEnv-AgentEnv"
REF_NAMES = {"R0": "R0 idle (reference)", "R1": "R1 always-max (reference)",
             "R2": "R2 magnitude rule (reference)", "R3": "R3 forecast rule (reference)",
             "R5": "R5 PTWC's real products (reference)", "clairvoyant": "Clairvoyant (reference)"}
REF_ORDER = ("R5", "R3", "R2", "R1", "R0", "clairvoyant")
SPLIT_ORDER = {"eval": 0, "showcase": 1, "dev": 2}
SERIES_STEP_S = 120.0
WINDOW = {"lon": (85.0, 305.0), "lat": (-70.0, 70.0)}  # isochrone window, a margin around the viewer's map
ISO_TOL_DEG = 0.15
ISO_MIN_POINTS = 3
DETAIL_MAX = 700
MAX_REPLAY_BYTES = 400_000
_BRANDS = {"gpt": "GPT", "claude": "Claude", "gemini": "Gemini", "qwen": "Qwen", "qwen3": "Qwen3", "llama": "Llama",
           "deepseek": "DeepSeek", "grok": "Grok", "kimi": "Kimi", "glm": "GLM", "mistral": "Mistral", "o3": "o3",
           "o4": "o4"}


# ---------------------------------------------------------------- small helpers

def rel(origin: float, iso: str | None) -> int | None:
    t = D.iso_to_epoch(iso)
    return None if t is None else round(t - origin)


def fmt_rel(s: float | None) -> str:
    if s is None:
        return "-"
    sg = "-" if s < 0 else "+"
    a = abs(round(s))
    return f"T{sg}{a // 3600}:{a % 3600 // 60:02d}"


def rnd(x, nd: int = 3):
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if math.isfinite(v) else None


def trim(text: str, n: int = DETAIL_MAX) -> str:
    text = (text or "").strip()
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def model_label(model: str | None, tag: str) -> str:
    """`openai/gpt-6.1-terra` -> `GPT-6.1 Terra`, `claude-opus-5-5` -> `Claude Opus 5.5` (adjacent number parts are a
    version); unknown shapes keep their last path part."""
    base = (model or tag).split("/")[-1]
    toks = [t for t in re.split(r"[-_ ]+", base) if t]
    if not toks:
        return tag
    head = _BRANDS.get(toks[0].lower(), toks[0])
    rest = toks[1:]
    if rest and re.match(r"^\d", rest[0]):
        head = f"{head}-{rest.pop(0)}"
    words: list[str] = []
    for w in rest:
        if words and w.isdigit() and words[-1].replace(".", "").isdigit():
            words[-1] = f"{words[-1]}.{w}"
        else:
            words.append(w if re.search(r"\d", w) or w.isupper() else w.capitalize())
    return " ".join([head, *words])


def player_name(tag: str, policy: str | None, model: str | None = None, effort: str | None = None,
                labels: dict | None = None) -> str:
    if labels and tag in labels:
        return labels[tag]
    if policy != "model":
        return REF_NAMES.get(tag, f"{tag} (reference)")
    name = model_label(model, tag)
    return f"{name} ({effort})" if effort else name


def player_info(log: dict, labels: dict | None = None) -> dict:
    tag = log["tag"]
    kind = "model" if log.get("policy") == "model" else "reference"
    name = player_name(tag, log.get("policy"), log.get("model"), log.get("reasoning_effort"), labels)
    out = {"tag": tag, "name": name, "kind": kind, "policy": log.get("policy"), "model": log.get("model"),
           "end_reason": log.get("end_reason"), "n_turns": log.get("n_turns"), "n_tool_calls": log.get("n_tool_calls")}
    if log.get("error"):
        out["error"] = trim(str(log["error"]), 300)
    return out


def truth_level(h2: float | None, z: float | None) -> int:
    """Decision D1: the 3 m and 1 m warnings on the crest Z, the 0.3 m advisory on the half-swing H2."""
    z = z or 0.0
    h2 = h2 or 0.0
    if z >= 3.0:
        return 3
    if z >= 1.0:
        return 2
    if h2 >= 0.3:
        return 1
    return 0


# ---------------------------------------------------------------- loading the runs

def load_runs(run_dirs: list[Path], data_root=None, rescore: bool = False) -> dict:
    """{(event_id, tag): {"log", "run", "path"}}; later run folders override earlier ones."""
    from tsunamisim_core.logs import public_log, rescore_log

    out = {}
    for rd in run_dirs:
        eps = sorted((rd / "episodes").glob("*.json"))
        if not eps:
            print(f"warning: no episode logs under {rd}/episodes", file=sys.stderr)
        for p in eps:
            log = public_log(json.loads(p.read_text()))      # no replay sees a log's private keys
            if rescore:
                log["score"] = rescore_log(log, data_root)
            key = (log["event"]["event_id"], log["tag"])
            if key in out:
                print(f"note: {key[0]}.{key[1]} from {rd.name} replaces the one from {out[key]['run']}",
                      file=sys.stderr)
            out[key] = {"log": log, "run": rd.name, "path": p}
    return out


# ---------------------------------------------------------------- gauge residual series

def zone_tide(g: D.Gauge, stored: dict | None) -> tuple[np.ndarray, str]:
    """The truth tide for a gauge (as scripts/build_truth.py does it), from the repository alone."""
    if g.source == "coops" and np.isfinite(g.tide).mean() > 0.9:
        return g.tide, "coops-prediction"
    if stored:
        return TideModel.from_dict(stored).predict(g.t), "harmonic-fit-whole-window"
    return g.tide, "agent-tide (pre-event fit)"


def binned_series(t: np.ndarray, r: np.ndarray, origin: float, t_end: float, step: float) -> list:
    """Values in centimetres (ints) on bins [origin + i * step, + step): the finite sample of largest |r| in each
    bin, else None."""
    n = math.ceil(t_end / step)
    rel_t = t - origin
    ok = np.isfinite(r) & (rel_t >= 0) & (rel_t < n * step)
    idx = np.floor(rel_t[ok] / step).astype(np.int64)
    vals = r[ok]
    out = [None] * n
    if idx.size:
        order = np.lexsort((-np.abs(vals), idx))
        first = np.ones(order.size, dtype=bool)
        first[1:] = idx[order][1:] != idx[order][:-1]
        for k in order[first]:
            out[int(idx[k])] = round(float(vals[k]) * 100.0)
    return out


def gauge_series(root: Path, event_id: str, gauge_id: str, origin: float, eta: float, t_end: float,
                 stored: dict | None) -> dict | None:
    p = paths.event_dir(root, event_id) / "gauges" / paths.gauge_filename(gauge_id)
    if not p.exists():
        return None
    g = D.load_gauge_file(p)
    tide, label = zone_tide(g, stored)
    r, _flags, _mean = TR.residual(g.t0, g.dt, g.raw, tide, origin, eta)
    step = max(SERIES_STEP_S, float(g.dt))
    return {"gauge": gauge_id, "name": g.name, "detide": label, "t0": 0, "dt": int(step), "scale": 0.01,
            "resid": binned_series(g.t, r, origin, t_end, step)}


# ---------------------------------------------------------------- isochrones (marching squares)

# corner bits: c0 (i, j), c1 (i, j+1), c2 (i+1, j+1), c3 (i+1, j); edges e0 c0-c1, e1 c1-c2, e2 c3-c2, e3 c0-c3
_SEGS = {1: ((3, 0),), 2: ((0, 1),), 3: ((3, 1),), 4: ((1, 2),), 6: ((0, 2),), 7: ((3, 2),), 8: ((2, 3),),
         9: ((0, 2),), 11: ((1, 2),), 12: ((1, 3),), 13: ((0, 1),), 14: ((0, 3),)}
_SADDLE = {(5, True): ((0, 1), (2, 3)), (5, False): ((3, 0), (1, 2)),
           (10, True): ((3, 0), (1, 2)), (10, False): ((0, 1), (2, 3))}


def contour_lines(f: np.ndarray, xs: np.ndarray, ys: np.ndarray, level: float) -> list[np.ndarray]:
    """Polylines [(x, y), ...] where f crosses `level` (marching squares; cells with a non-finite corner are skipped,
    so lines break at land). f has shape (len(ys), len(xs))."""
    nx = f.shape[1]
    fin = np.isfinite(f)
    a = np.where(fin, f, -np.inf) >= level
    c0, c1, c2, c3 = a[:-1, :-1], a[:-1, 1:], a[1:, 1:], a[1:, :-1]
    ok = fin[:-1, :-1] & fin[:-1, 1:] & fin[1:, 1:] & fin[1:, :-1]
    case = (c0.astype(np.int8) + 2 * c1 + 4 * c2 + 8 * c3).astype(np.int8)
    cells = np.argwhere(ok & (case != 0) & (case != 15))
    if cells.size == 0:
        return []

    def key(i: int, j: int, e: int) -> int:
        if e == 0:
            return (i * nx + j) * 2
        if e == 2:
            return ((i + 1) * nx + j) * 2
        if e == 3:
            return (i * nx + j) * 2 + 1
        return (i * nx + j + 1) * 2 + 1

    pts: dict[int, tuple[float, float]] = {}

    def point(k: int) -> None:
        if k in pts:
            return
        cell, vert = divmod(k, 2)
        i, j = divmod(cell, nx)
        if vert:
            v0, v1 = f[i, j], f[i + 1, j]
            fr = (level - v0) / (v1 - v0)
            pts[k] = (float(xs[j]), float(ys[i] + fr * (ys[i + 1] - ys[i])))
        else:
            v0, v1 = f[i, j], f[i, j + 1]
            fr = (level - v0) / (v1 - v0)
            pts[k] = (float(xs[j] + fr * (xs[j + 1] - xs[j])), float(ys[i]))

    adj: dict[int, list[int]] = defaultdict(list)
    for i, j in cells:
        i, j = int(i), int(j)
        cs = int(case[i, j])
        if cs in (5, 10):
            centre = (f[i, j] + f[i, j + 1] + f[i + 1, j + 1] + f[i + 1, j]) / 4.0 >= level
            segs = _SADDLE[(cs, bool(centre))]
        else:
            segs = _SEGS[cs]
        for e1, e2 in segs:
            k1, k2 = key(i, j, e1), key(i, j, e2)
            point(k1)
            point(k2)
            adj[k1].append(k2)
            adj[k2].append(k1)
    visited: set[int] = set()
    lines = []
    for start in [k for k, v in adj.items() if len(v) == 1] + list(adj):
        if start in visited:
            continue
        line, cur = [start], start
        visited.add(start)
        while True:
            nxt = next((n for n in adj[cur] if n not in visited), None)
            if nxt is None:
                if len(line) > 2 and start in adj[cur]:
                    line.append(start)
                break
            line.append(nxt)
            visited.add(nxt)
            cur = nxt
        lines.append(np.array([pts[k] for k in line]))
    return lines


def simplify(p: np.ndarray, tol: float) -> np.ndarray:
    """Douglas-Peucker (iterative) on a polyline of shape (n, 2)."""
    n = len(p)
    if n < 3:
        return p
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        d = p[b] - p[a]
        seg = p[a + 1:b] - p[a]
        norm = math.hypot(d[0], d[1])
        dist = np.hypot(seg[:, 0], seg[:, 1]) if norm == 0 else np.abs(d[0] * seg[:, 1] - d[1] * seg[:, 0]) / norm
        k = int(np.argmax(dist))
        if dist[k] > tol:
            m = a + 1 + k
            keep[m] = True
            stack += [(a, m), (m, b)]
    return p[keep]


def isochrone_set(field: np.ndarray, lats: np.ndarray, lons: np.ndarray, t_end: float, step_s: float = 3600.0,
                  window: dict | None = None, tol: float = ISO_TOL_DEG) -> list[dict]:
    """[{t, lines: [[[lon, lat], ...], ...]}] for t = 1 h, 2 h, ... up to t_end, inside a Pacific-centred window
    (longitudes 0-360)."""
    window = window or WINDOW
    lon360 = np.mod(lons, 360.0)
    order = np.argsort(lon360, kind="stable")
    lon_s = lon360[order]
    cols = order[(lon_s >= window["lon"][0]) & (lon_s <= window["lon"][1])]
    rows = np.flatnonzero((lats >= window["lat"][0]) & (lats <= window["lat"][1]))
    f = np.asarray(field, dtype=float)[np.ix_(rows, cols)]
    xs, ys = lon360[cols], lats[rows]
    out = []
    k = 1
    while k * step_s <= t_end + 1e-9:
        lines = []
        for ln in contour_lines(f, xs, ys, k * step_s):
            s = simplify(ln, tol)
            if len(s) < ISO_MIN_POINTS:
                continue
            pts = [[round(float(x), 1), round(float(y), 1)] for x, y in s]
            dedup = [pts[0]] + [q for q0, q in itertools.pairwise(pts) if q != q0]
            if len(dedup) >= ISO_MIN_POINTS:
                lines.append(dedup)
        if lines:
            out.append({"t": int(k * step_s), "lines": lines})
        k += 1
    return out


def event_isochrones(ev: dict, t_end: float) -> list[dict]:
    from tsunamisim_core import forecast as F
    from tsunamisim_core.geo import load_bathy

    grid = load_bathy()
    field = F.travel_time_field(ev["lat"], ev["lon"], ev.get("mw_final"), grid=grid)
    return isochrone_set(field, grid.lats, grid.lons, t_end)


# ---------------------------------------------------------------- the desk log

def _parse(out):
    """(parsed output or None, preview text or None)."""
    if isinstance(out, dict) and "_truncated" in out:
        return None, str(out.get("preview") or "")
    return out, None


def _num(txt: str, key: str):
    m = re.search(rf'"{re.escape(key)}":(-?[0-9.]+(?:e-?[0-9]+)?|null|"[^"]*")', txt)
    if not m or m.group(1) == "null":
        return None
    v = m.group(1)
    return v.strip('"') if v.startswith('"') else float(v)


def _hm(origin: float, iso) -> str:
    return fmt_rel(rel(origin, iso)) if iso else "-"


def args_title(name: str, args) -> str:
    if not isinstance(args, dict):
        return f"{name}(invalid arguments)"
    if name == "get_gauge":
        return f"get_gauge({args.get('gauge_id')}, {args.get('minutes', 180)} min)"
    if name == "get_dart":
        return f"get_dart({args.get('station')}, {args.get('minutes', 180)} min)"
    if name == "forecast":
        return f"forecast(use_dart={str(args.get('use_dart', True)).lower()})"
    if name == "set_reminder":
        return f"set_reminder({args.get('minutes')} min)"
    if name == "get_bulletins" and args.get("since"):
        return f"get_bulletins(since {args['since']})"
    if name == "issue_product":
        lv = args.get("levels")
        return f"issue_product({len(lv) if isinstance(lv, dict) else '?'} zones)"
    if not args:
        return f"{name}()"
    return f"{name}({trim(json.dumps(args, separators=(',', ':')), 80)})"


def _forecast_detail(o, pv: str | None, origin: float) -> str:
    if o is not None:
        src = o.get("source") or {}
        zones = o.get("zones") or []
        used = o.get("used_dart") or []
        tail = ""
    else:
        src = {k: _num(pv, k) for k in ("mag", "mag_type", "lat", "lon")}
        src["source"] = _num(pv[pv.find('"release_utc"'):], "source") if '"release_utc"' in pv else None
        zones = [{"zone_id": m.group(1), "median_m": float(m.group(2)), "p1": float(m.group(3))}
                 for m in re.finditer(r'\{"zone_id":"([^"]+)"[^{}]*?"median_m":(-?[0-9.]+)[^{}]*?"p1":(-?[0-9.]+)',
                                      pv)]
        um = re.search(r'"used_dart":\[([^\]]*)\]', pv)
        used = [x for x in (um.group(1).replace('"', "").split(",") if um else []) if x]
        tail = f" (the log kept the first {len(zones)} zones)"
    head = f"source M{src.get('mag')} {src.get('mag_type') or ''} ({src.get('source') or '?'})".replace("  ", " ")
    top = sorted((z for z in zones if z.get("median_m") is not None), key=lambda z: -z["median_m"])[:3]
    tops = ", ".join(f"{z['zone_id']} {z['median_m']:.2f} m (P≥1 m {z.get('p1') or 0:.2f})" for z in top)
    return f"{head}; {len(used)} DART(s) used; largest medians: {tops or 'none'}{tail}"


def _gauge_detail(o, pv: str | None, origin: float) -> str:
    src = o if o is not None else {k: _num(pv, k) for k in ("name", "n", "last_visible_utc", "max_abs_residual_m")}
    bits = [str(src.get("name") or ""), f"{int(src.get('n') or 0)} samples"]
    if src.get("last_visible_utc"):
        bits.append(f"last visible {_hm(origin, src['last_visible_utc'])}")
    if src.get("max_abs_residual_m") is not None:
        at = f" at {_hm(origin, src.get('max_abs_residual_utc'))}" if src.get("max_abs_residual_utc") else ""
        bits.append(f"max |residual| {float(src['max_abs_residual_m']):.2f} m{at}")
    elif o is None:
        bits.append("(the log kept only the first part of the output)")
    return ", ".join(b for b in bits if b)


def _dart_detail(o, pv: str | None, origin: float) -> str:
    if o is not None:
        rows = o.get("samples") or []
        res = [r[2] for r in rows if len(r) > 2 and r[2] is not None]
        part = ""
    else:
        rows = re.findall(r'\["[0-9T:\-]+Z",(?:-?[0-9.]+|null),(-?[0-9.]+(?:e-?[0-9]+)?|null),[0-9.]+\]', pv)
        res = [float(x) for x in rows if x != "null"]
        part = " (in the part the log kept)"
    peak = f", max |residual| {max(abs(x) for x in res):.3f} m{part}" if res else ""
    return f"{len(rows)} samples{peak}"


def _quake_detail(o, pv: str | None, origin: float) -> str:
    sols = (o or {}).get("solutions")
    if sols is None:
        return f"solutions (output cut in the log): {pv.count('release_utc') if pv else '?'} seen"
    if not sols:
        return "no solution released yet"
    s = sols[-1]
    return (f"{len(sols)} solution(s); latest M{s.get('mag')} {s.get('mag_type') or ''} ({s.get('source')}, "
            f"{s.get('product')}) at {s.get('lat')}, {s.get('lon')}, depth {s.get('depth_km')} km")


def _bulletin_detail(o, pv: str | None, origin: float) -> str:
    if o is not None:
        rows = o.get("bulletins") or []
        if not rows:
            return "no new bulletin"
        b = rows[-1]
        return f"{len(rows)} bulletin(s); latest {b.get('center')} {b.get('pil')}: {trim(b.get('headline') or '', 160)}"
    heads = re.findall(r'"center":"([^"]*)","pil":"([^"]*)","headline":"([^"]*)"', pv or "")
    if not heads:
        return "bulletins (output cut in the log)"
    c, p, h = heads[-1]
    return f"bulletins (output cut in the log); {c} {p}: {trim(h, 160)}"


def _situation_detail(o, pv: str | None, origin: float) -> str:
    src = o if o is not None else {"n_solutions": _num(pv, "n_solutions"), "n_products_issued": _num(pv, "n_products_issued")}
    sol = (o or {}).get("latest_solution") or {}
    mag = f"latest M{sol.get('mag')} ({sol.get('source')}), " if sol else ""
    return f"{mag}{int(src.get('n_solutions') or 0)} solution(s), {int(src.get('n_products_issued') or 0)} product(s)"


def _list_detail(key: str):
    def f(o, pv: str | None, origin: float) -> str:
        if o is not None:
            rows = o.get(key) or []
            extra = ""
            if key == "darts":
                extra = f", {sum(1 for r in rows if r.get('triggered'))} triggered"
            return f"{len(rows)} {key}, ETAs from {o.get('eta_basis')}{extra}"
        return f"{key} with ETAs from {_num(pv, 'eta_basis') or '?'}"
    return f


_DETAIL = {"forecast": _forecast_detail, "get_gauge": _gauge_detail, "get_dart": _dart_detail,
           "get_earthquake": _quake_detail, "get_bulletins": _bulletin_detail, "get_situation": _situation_detail,
           "list_zones": _list_detail("zones"), "list_gauges": _list_detail("gauges"),
           "list_darts": _list_detail("darts")}


def summarize_call(name: str, args, output, origin: float) -> tuple[str, str]:
    """(title, detail) for one tool call: the arguments in short and a one-line result."""
    title = args_title(name, args)
    o, pv = _parse(output)
    if isinstance(o, dict) and "error" in o:
        return title, "error: " + trim(str(o["error"]), 240)
    if name == "set_reminder" and isinstance(o, dict):
        note = f" ({o['note']})" if o.get("note") else ""
        return title, f"wake by {_hm(origin, o.get('reminder_utc'))}{note}"
    if name == "issue_product" and isinstance(o, dict):
        return title, ("accepted" if o.get("accepted") else trim(json.dumps(o), 200))
    fn = _DETAIL.get(name)
    if fn:
        try:
            return title, trim(fn(o, pv, origin), 400)
        except (TypeError, ValueError, KeyError, AttributeError):
            pass
    txt = json.dumps(o, separators=(",", ":"), ensure_ascii=False) if o is not None else pv
    return title, trim(txt or "", 200)


def levels_text(levels: dict) -> str:
    by = defaultdict(list)
    for z, lv in sorted(levels.items()):
        by[int(lv)].append(z)
    names = {3: "major", 2: "warning", 1: "advisory", 0: "cancel/none"}
    return "; ".join(f"{names[k]}: {', '.join(by[k])}" for k in (3, 2, 1, 0) if by.get(k))


def digest_body(digest: str) -> str:
    lines = [ln for ln in (digest or "").splitlines() if ln.strip()]
    keep = [ln for i, ln in enumerate(lines) if not (i == 0 and ln.startswith("Wake-up"))
            and not ln.startswith(("Turn ", "Levels in effect"))]
    return trim("\n".join(keep))


def desk_log(log: dict, origin: float) -> list[dict]:
    """Viewer log entries {t, kind, title, detail}, kind in wake | text | tool | product, in time order."""
    rows = []  # (t, rank, seq, entry)
    seq = 0

    def add(t, rank, entry):
        nonlocal seq
        rows.append((t if t is not None else 0, rank, seq, entry))
        seq += 1

    for turn in log.get("turns", []):
        t = rel(origin, turn.get("t_utc"))
        reasons = ", ".join(turn.get("reasons") or [])
        title = "Paged" if turn.get("turn") == 1 else f"Wake-up {turn.get('turn')}"
        if reasons and reasons != "paged":
            title = f"{title}: {reasons}"
        add(t, 0, {"t": t, "kind": "wake", "title": title,
                   "detail": digest_body(turn.get("digest", ""))})
        agent = turn.get("agent") or {}
        for txt in agent.get("text") or []:
            if txt and txt.strip():
                add(t, 0, {"t": t, "kind": "text", "title": "Agent", "detail": trim(txt, 600)})
        for c in turn.get("calls", []):
            name = c.get("name")
            out = c.get("output")
            if name == "end_turn":
                continue
            if name == "issue_product" and isinstance(out, dict) and out.get("accepted"):
                continue  # shown as a product entry
            title, detail = summarize_call(name, c.get("args"), out, origin)
            tc = rel(origin, c.get("t_utc"))
            add(tc, 2, {"t": tc, "kind": "tool", "title": title, "detail": detail})
    for p in log.get("products", []):
        t = rel(origin, p.get("issued_utc"))
        head = (p.get("headline") or "").replace("EXERCISE EXERCISE EXERCISE", "").strip()
        add(t, 1, {"t": t, "kind": "product", "title": trim(f"#{p.get('seq')} {head}", 160),
                   "detail": trim(levels_text(p.get("levels") or {}), 900)})
    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    return [r[3] for r in rows]


# ---------------------------------------------------------------- replays

def score_block(sc: dict | None) -> dict:
    sc = sc or {}
    return {"C": rnd(sc.get("C"), 4), "miss": rnd(sc.get("miss"), 4), "fa": rnd(sc.get("fa"), 4),
            "fa_zone_hours": rnd(sc.get("fa_zone_hours"), 2), "C_idle": rnd(sc.get("C_idle"), 4),
            "S": rnd(sc.get("S_event"), 4), "stratum": sc.get("stratum"),
            "per_zone": {z: rnd(v.get("cost"), 4) for z, v in (sc.get("per_zone") or {}).items()}}


def event_context(root: Path, event_id: str, t_end: float, with_isochrones: bool = True) -> dict:
    """Everything a replay shares with the other players on its event: zones with truth, series, isochrones."""
    ev = D.get_event(root, event_id)
    origin = D.iso_to_epoch(ev["origin_utc"])
    truth = D.load_truth(root, event_id) or {"zones": {}}
    tt = D.load_travel_times(paths.event_dir(root, event_id))
    stored = truth.get("tide_models") or {}
    zones, series = [], {}
    for z in D.load_zones(root):
        zid = z["zone_id"]
        zt = truth["zones"].get(zid) or {}
        eta_abs = tt["zones"].get(zid) or D.iso_to_epoch(zt.get("eta"))
        row = {"id": zid, "name": z["name"], "lat": z["lat"], "lon": z["lon"], "region": z["region"],
               "country": z.get("country"), "gauge": zt.get("gauge") or (z["gauges"] or [None])[0],
               "eta": None if eta_abs is None else round(eta_abs - origin)}
        if zt.get("observed"):
            te = zt.get("T_end") or {}
            row["truth"] = {"observed": True, "H2": rnd(zt.get("H2")), "Z": rnd(zt.get("Z")),
                            "level": truth_level(zt.get("H2"), zt.get("Z")), "T_z": rel(origin, zt.get("T_z")),
                            "T_end": {k: rel(origin, te.get(k)) for k in ("0.3", "1", "3")},
                            "censored": bool(zt.get("censored")), "completeness": rnd(zt.get("completeness"))}
            s = gauge_series(root, event_id, row["gauge"], origin, eta_abs if eta_abs is not None else origin, t_end,
                             stored.get(row["gauge"]))
            if s is not None:
                series[zid] = s
        else:
            row["truth"] = {"observed": False, "level": 0, "T_z": None,
                            "reason": zt.get("qc_reject") or zt.get("reason") or
                            (f"completeness {zt['completeness']:.0%} < 90%" if zt.get("completeness") is not None
                             else "no truth")}
        zones.append(row)
    iso = event_isochrones(ev, t_end) if with_isochrones else []
    return {"event": ev, "origin": origin, "zones": zones, "series": series, "isochrones": iso}


def replay(log: dict, ctx: dict, compare: list[dict], labels: dict | None = None) -> dict:
    origin = ctx["origin"]
    ev = ctx["event"]
    t_end = rel(origin, log.get("horizon_utc")) or 86400
    levels = {}
    for zid, steps in (log.get("levels_timeline") or {}).items():
        st = [[rel(origin, ts), int(lv)] for ts, lv in steps]
        if any(lv > 0 for _, lv in st):
            levels[zid] = st
    return {
        "schema": "tsunamisim-replay/1",
        "event": {"id": ev["event_id"], "name": ev["name"], "place": ev.get("place"), "origin_utc": ev["origin_utc"],
                  "lat": ev["lat"], "lon": ev["lon"], "mw": ev.get("mw_final"), "split": ev.get("split"),
                  "task_id": log.get("task_id")},
        "player": player_info(log, labels),
        "t_start": 0, "t_page": rel(origin, log.get("t_start_utc")), "t_end": t_end,
        "zones": ctx["zones"], "levels": levels, "series": ctx["series"], "isochrones": ctx["isochrones"],
        "log": desk_log(log, origin), "score": score_block(log.get("score")), "compare": compare,
    }


def fit_size(rep: dict, limit: int = MAX_REPLAY_BYTES) -> tuple[str, int]:
    """Compact JSON; if over the limit, shorten tool details, then drop them, then thin the isochrones."""
    txt = json.dumps(rep, separators=(",", ":"), ensure_ascii=False)
    steps = 0
    while len(txt.encode()) > limit and steps < 3:
        steps += 1
        if steps == 1:
            for e in rep["log"]:
                if e["kind"] == "tool":
                    e["detail"] = trim(e["detail"], 120)
        elif steps == 2:
            for e in rep["log"]:
                if e["kind"] in ("tool", "wake"):
                    e["detail"] = ""
        else:
            rep["isochrones"] = rep["isochrones"][1::2]
        txt = json.dumps(rep, separators=(",", ":"), ensure_ascii=False)
    return txt, steps


def compare_rows(entries: list[dict], labels: dict | None) -> list[dict]:
    rows = []
    for e in entries:
        log = e["log"]
        sc = log.get("score") or {}
        p = player_info(log, labels)
        rows.append({"tag": p["tag"], "name": p["name"], "kind": p["kind"], "C": rnd(sc.get("C"), 4),
                     "miss": rnd(sc.get("miss"), 4), "fa": rnd(sc.get("fa"), 4),
                     "fa_zone_hours": rnd(sc.get("fa_zone_hours"), 2), "S": rnd(sc.get("S_event"), 4),
                     "n_products": len(log.get("products") or []), "end_reason": log.get("end_reason")})
    return rows


def player_order(tag: str, kind: str, name: str) -> tuple:
    if kind == "model":
        return (0, name.lower())
    return (1, REF_ORDER.index(tag) if tag in REF_ORDER else 99, tag)


def choose_default(runs: dict, labels: dict | None, default_event: str) -> str | None:
    """The best model (highest pooled S over the eval events it played, else over all events; ties on lower C),
    else R5, else the first player on the default event."""
    from tsunamisim_core.scoring import skill

    by_tag = defaultdict(list)
    for (eid, tag), e in runs.items():
        log = e["log"]
        if log.get("policy") == "model" and log.get("score"):
            by_tag[tag].append(log)
    best, best_key = None, None
    for tag, logs in by_tag.items():
        ev_logs = [lg for lg in logs if lg["event"].get("split") == "eval"] or logs
        rows = [{"C": lg["score"]["C"], "C_idle": lg["score"]["C_idle"], "stratum": lg["score"].get("stratum"),
                 "fa": lg["score"].get("fa", 0.0), "fa_zone_hours": lg["score"].get("fa_zone_hours", 0.0)}
                for lg in ev_logs]
        o = skill(rows)["overall"]
        k = (o["S"] if o["S"] is not None else -1e9, -o["C"])
        if (default_event, tag) not in runs:
            continue
        if best_key is None or k > best_key:
            best, best_key = tag, k
    if best:
        return best
    if (default_event, "R5") in runs:
        return "R5"
    tags = sorted(t for (e, t) in runs if e == default_event)
    return tags[0] if tags else None


def event_label(ev: dict) -> str:
    return f"{ev['name']}, M{ev.get('mw_final')} · {ev['origin_utc'][:10]} ({ev.get('split')})"


# ---------------------------------------------------------------- README

README = """---
title: TsunamiSimEnv
emoji: 🌊
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
license: cc-by-nc-4.0
short_description: Replays of an AI duty scientist at a tsunami warning desk
---

# TsunamiSimEnv · the PTWC desk, replayed

An AgentEnv environment in which the agent plays the duty scientist at the Pacific Tsunami Warning Center (PTWC)
during a real tsunami. The earthquake solutions (USGS ComCat), the National Tsunami Warning Center's bulletins, the
DART deep-ocean buoys and the tide gauges arrive on their real historical timeline on a virtual clock, and the agent
keeps a threat level (none, advisory, warning, major warning) in effect for each of {n_zones} coastal zones. A
deterministic verifier scores every zone and minute against what the zone's tide gauge really measured.

**This Space holds replays only.** Each replay plays back a recorded episode log; nothing here calls a model or
issues anything. Every product in it is stamped EXERCISE. TsunamiSimEnv is a research simulation, not a warning
service and not for operational use.

## What you see

- **The map:** each zone coloured by the level the player had in effect at the replay time; after the wave reached
  the zone, an outer ring in the colour of the level the gauge measurement called for. Pale lines are the 1-hour
  travel-time isochrones from the final epicentre, drawn as the wave front passes them.
- **The tide gauge:** click a zone. The line is the de-tided water level at its gauge (the residual the verifier
  used, the largest value in each 2-minute bin), with the 0.3, 1 and 3 m thresholds and the player's level as a
  shaded band.
- **The desk log:** every wake-up, tool call and product, in time order, revealed as the replay plays.
- **Every player on this event:** cost C (misses plus false alarms, per zone and minute; lower is better), its miss
  and false-alarm parts, false-alarm zone-hours, and skill S = 1 - C / C(idle) where idle has a cost.

Open a replay directly with `?event=<event_id>&player=<tag>&t=<seconds after origin>`.

## Players

{players}

{n_replays} replays over {n_events} events: {events}. The default view is {default}.

## How it is scored

Costs are in deaths-equivalent (de): one statistical death, with injuries, lost time and disruption converted to it
at one value of a statistical life. Each zone has, for the thresholds 0.3 m (advisory), 1 m (warning) and 3 m (major),
the cost of a full miss and of one needless hour at that level, scaled by the people exposed there. Per zone and
minute, a level below a threshold the zone reached pays part of the full miss: half for the people not warned before
the first wave (a warning 60 min ahead avoids all of that half, 30 min about 75%, 15 min about 40%) and half spread
over the minutes from the first wave until an hour after the last wave above the threshold. A level whose threshold
the zone never reached, or kept up more than an hour after the last wave above it, pays the needless-hour cost. The
0.3 m advisory is judged on half the largest swing (H2), the 1 m and 3 m warnings on the highest crest above the
predicted tide (Z). Pooled skill S = 1 - sum C / sum C(idle) over a set of events. Details: the dataset card and the
contract in the repository's `docs/` folder.

**Adopted weights (decision D2):** derived from measured costs of needless warnings and of missed threats, and from
the people exposed in each zone (the repository's `docs/weights-d2.md`). Outside review is welcome.

## Links

- Code, the environment and this viewer: [agentenv-tsunamisim-plugin]({repo}) (Apache-2.0).
- Tasks, the shipped data, every run and the leaderboard: [the dataset]({dataset}).
- Built on the [AgentEnv Framework](https://www.agentenvframework.com).

## Data and attribution

- Earthquake solutions: USGS ComCat (public domain).
- Tide gauges: NOAA CO-OPS (public domain) and the IOC Sea Level Station Monitoring Facility (UNESCO-IOC / VLIZ,
  doi:10.14284/482, CC BY-NC 4.0).
- DART buoys: NOAA NDBC (public domain; some stations are owned by other national agencies and distributed by NDBC).
- Warning products (bulletins shown to the agent; PTWC's real products for the R5 reference): NWS, via the Iowa
  Environmental Mesonet's text archive.
- Bathymetry for the travel times: NOAA NCEI ETOPO 2022 (public domain, doi:10.25921/fd45-gt74). Coastlines: Natural Earth (public domain).

No agency named here is affiliated with this work or endorses it: not NOAA, the NWS, PTWC, NTWC, NDBC, USGS or
UNESCO-IOC.

## Licence

The replays contain gauge series derived in part from IOC SLSMF data, which are CC BY-NC 4.0, so this Space is
published under CC BY-NC 4.0 (non-commercial). The viewer code is Apache-2.0 in the GitHub repository.
"""


def readme(index: dict, n_zones: int) -> str:
    players = {}
    for r in index["runs"]:
        players.setdefault(r["tag"], r)
    lines = []
    for tag, r in sorted(players.items(), key=lambda kv: player_order(kv[0], kv[1]["kind"], kv[1]["name"])):
        n = sum(1 for x in index["runs"] if x["tag"] == tag)
        lines.append(f"- `{tag}`: {r['name']}, {n} event{'s' if n != 1 else ''}")
    names = {"eval": "held-out (eval)", "showcase": "showcase (2011 Tohoku)", "dev": "development (dev)"}
    cnt = defaultdict(int)
    for e in index["events"]:
        cnt[e.get("split")] += 1
    evs = ", ".join(f"{n} {names.get(sp, sp)}" for sp, n in sorted(cnt.items(), key=lambda kv: SPLIT_ORDER.get(kv[0], 9)))
    d = index.get("default") or {}
    lab = next((e["label"] for e in index["events"] if e["id"] == d.get("event")), d.get("event"))
    pl = next((r["name"] for r in index["runs"] if r["tag"] == d.get("player")), d.get("player"))
    return README.format(n_zones=n_zones, players="\n".join(lines), n_replays=len(index["runs"]),
                         n_events=len(index["events"]), events=evs, default=f"{lab}, played by {pl}", repo=REPO,
                         dataset=DATASET)


# ---------------------------------------------------------------- main

def build(run_dirs: list[Path], out: Path, data_root=None, rescore: bool = False, isochrones: bool = True,
          labels: dict | None = None, default_event: str = DEFAULT_EVENT, quiet: bool = False) -> dict:
    root = paths.data_root(data_root)
    runs = load_runs(run_dirs, root, rescore)
    if not runs:
        raise SystemExit("no episode logs found")
    if out.exists():
        shutil.rmtree(out)
    (out / "data" / "replays").mkdir(parents=True)
    for f in VIEWER_FILES:
        shutil.copy2(VIEWER / f, out / f)
    shutil.copy2(VIEWER / "data" / "land.json", out / "data" / "land.json")
    by_event = defaultdict(list)
    for (eid, _tag), e in runs.items():
        by_event[eid].append(e)
    events = sorted((D.get_event(root, eid) for eid in by_event),
                    key=lambda ev: (SPLIT_ORDER.get(ev.get("split"), 9), ev["origin_utc"]))
    index_runs, sizes = [], {}
    for ev in events:
        eid = ev["event_id"]
        entries = sorted(by_event[eid], key=lambda e: player_order(e["log"]["tag"], player_info(e["log"])["kind"],
                                                                   player_info(e["log"], labels)["name"]))
        t_end = max((rel(D.iso_to_epoch(ev["origin_utc"]), e["log"].get("horizon_utc")) or 86400) for e in entries)
        ctx = event_context(root, eid, t_end, isochrones)
        cmp_rows = compare_rows(entries, labels)
        for e in entries:
            log = e["log"]
            rep = replay(log, ctx, cmp_rows, labels)
            txt, steps = fit_size(rep)
            fname = f"{eid}__{log['tag']}.json"
            (out / "data" / "replays" / fname).write_text(txt + "\n")
            sizes[fname] = len(txt.encode())
            if steps and not quiet:
                print(f"note: {fname} shortened ({steps} step(s)) to stay under {MAX_REPLAY_BYTES} bytes",
                      file=sys.stderr)
            p = rep["player"]
            index_runs.append({"event": eid, "tag": p["tag"], "name": p["name"], "kind": p["kind"], "file": fname,
                               "run": e["run"], "C": rep["score"]["C"], "S": rep["score"]["S"]})
        if not quiet:
            print(f"{eid}: {len(entries)} replays, {len(ctx['series'])} gauge series, "
                  f"{len(ctx['isochrones'])} isochrones", file=sys.stderr)
    dev = default_event if default_event in by_event else events[0]["event_id"]
    index = {"title": "TsunamiSimEnv", "default": {"event": dev, "player": choose_default(runs, labels, dev)},
             "events": [{"id": ev["event_id"], "label": event_label(ev), "split": ev.get("split")} for ev in events],
             "runs": index_runs, "runs_from": [d.name for d in run_dirs]}
    (out / "data" / "index.json").write_text(json.dumps(index, indent=1, ensure_ascii=False) + "\n")
    (out / "README.md").write_text(readme(index, len(D.load_zones(root))))
    return {"index": index, "sizes": sizes, "runs": runs}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", help="run folders, each with episodes/*.json")
    ap.add_argument("--config", help="V2: a release config (hub/v2/release.json); the runs come from it")
    ap.add_argument("--allow-placeholders", action="store_true", help="V2: accept a config with {{PLACEHOLDERS}} left")
    ap.add_argument("--out", default=str(ROOT / "build" / "hf-space"))
    ap.add_argument("--data-root")
    ap.add_argument("--rescore", action="store_true", help="score every log again with the current truth")
    ap.add_argument("--no-isochrones", action="store_true")
    ap.add_argument("--label", action="append", default=[], help="TAG=Display name (repeatable)")
    ap.add_argument("--default-event", default=DEFAULT_EVENT)
    a = ap.parse_args(argv)
    labels = dict(x.split("=", 1) for x in a.label)
    if a.config:
        sys.path.insert(0, str(ROOT / "scripts"))
        import hub_seasons as HSN
        import hub_space_v2 as V2

        cfg = HSN.load_config(a.config, a.allow_placeholders)
        cfg["labels"] = {**cfg["labels"], **labels}
        res = V2.build(cfg, Path(a.out), not a.no_isochrones, allow_placeholders=a.allow_placeholders)
        sz = sorted(res["sizes"].values())
        print(json.dumps({"out": a.out, "replays": len(sz), "default": res["index"]["default"],
                          "max_bytes": sz[-1], "median_bytes": sz[len(sz) // 2], "total_bytes": sum(sz),
                          "fidelity_differ": {r["file"]: r["fidelity_differ"] for r in res["index"]["runs"]
                                              if r.get("fidelity_differ")}}))
        return 0
    if not a.runs:
        ap.error("give run folders, or --config")
    res = build([Path(r) for r in a.runs], Path(a.out), a.data_root, a.rescore, not a.no_isochrones, labels,
                a.default_event)
    sz = sorted(res["sizes"].values())
    print(json.dumps({"out": a.out, "replays": len(sz), "default": res["index"]["default"],
                      "max_bytes": sz[-1], "median_bytes": sz[len(sz) // 2],
                      "total_bytes": sum(sz)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
