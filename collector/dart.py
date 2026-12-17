"""DART polling job: poll every NDBC realtime2 ``.dart`` file every ~2 minutes and keep only lines not seen before,
each stamped with when we first saw it, so reporting delay = first-seen time - sample time can be measured.

Each poll is a conditional ranged GET (``If-None-Match`` + ``Range: bytes=0-16383``): the files are newest-first, so
the first 16 KB hold the last few days of 15-min data; an unchanged file costs a 304. If a chunk has no overlap with
what we have already seen, the whole file is fetched once. Rows carry the server's ``Last-Modified`` (when NDBC wrote
the file) and the CDN ``Age`` header, because www.ndbc.noaa.gov is behind CloudFront with ``max-age=600``.
"""

from __future__ import annotations

import email.utils
import hashlib
import json
import re
import signal
import subprocess
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

from .net import Fetcher
from .sources import NDBC_ACTIVE, dart_ids_from_active
from .store import Store, iso, parse_iso, utcnow

DART_URL = "https://www.ndbc.noaa.gov/data/realtime2/{}.dart"
_LINE = re.compile(r"^\s*(\d{4})\s+(\d{1,2})\s+(\d{1,2})\s+(\d{1,2})\s+(\d{1,2})\s+(\d{1,2})\s+(\d+)\s+(-?[\d.]+)\s*$")
KEEP_DAYS = 3.0
RANGE_SMALL = 16 * 1024
RANGE_LARGE = 64 * 1024
MISSING_RECHECK_S = 1800  # re-check a 404 station every 30 min


def parse_dart_text(text: str, drop_last: bool = False) -> list[dict]:
    """Parse realtime2 .dart lines -> [{key, t (datetime), T, h, line, h8}] (header and junk lines skipped)."""
    lines = text.split("\n")
    if drop_last and lines and not text.endswith("\n"):
        lines = lines[:-1]
    out = []
    for ln in lines:
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        m = _LINE.match(ln)
        if not m:
            continue
        y, mo, d, hh, mi, ss, typ, height = m.groups()
        try:
            t = datetime(int(y), int(mo), int(d), int(hh), int(mi), int(ss), tzinfo=UTC)
        except ValueError:
            continue
        norm = " ".join(ln.split())
        out.append(
            {
                "key": f"{t:%Y%m%d%H%M%S}:{typ}",
                "t": t,
                "T": int(typ),
                "h": float(height),
                "line": norm,
                "h8": hashlib.sha256(norm.encode()).hexdigest()[:8],
            }
        )
    return out


def http_date_iso(s: str | None) -> str | None:
    if not s:
        return None
    try:
        return iso(email.utils.parsedate_to_datetime(s))
    except (TypeError, ValueError, IndexError):
        return None


def parse_duration(s: str | float) -> float:
    """'6m', '5h50m', '90s', '360' (seconds) -> seconds."""
    if isinstance(s, (int, float)):
        return float(s)
    s = s.strip().lower()
    if re.fullmatch(r"\d+(\.\d+)?", s):
        return float(s)
    total, n = 0.0, 0
    for num, unit in re.findall(r"(\d+(?:\.\d+)?)([hms])", s):
        total += float(num) * {"h": 3600, "m": 60, "s": 1}[unit]
        n += len(num) + 1
    if n != len(s):
        raise ValueError(f"bad duration: {s!r}")
    return total


class DartPoller:
    def __init__(
        self,
        store: Store,
        fetcher: Fetcher,
        *,
        clock: Callable[[], float] = time.time,
        now: Callable[[], datetime] = utcnow,
        log: Callable[[str], None] = print,
    ):
        self.store = store
        self.fetcher = fetcher
        self.clock = clock
        self.now = now
        self.log = log
        self.st = store.section("dart")
        self.stations: dict = self.st.setdefault("stations", {})
        self.rows: list[dict] = []
        self.stats = self._zero_stats()

    @staticmethod
    def _zero_stats() -> dict:
        return {
            "polls": 0,
            "requests": 0,
            "http": {},
            "errors": 0,
            "new_rows": 0,
            "revised": 0,
            "full_fetches": 0,
            "baselines": 0,
        }

    # ---- station list ----------------------------------------------------------------------------------------------
    def load_station_list(self) -> list[str]:
        hdrs = {}
        if self.st.get("active_etag"):
            hdrs["If-None-Match"] = self.st["active_etag"]
        r = self.fetcher.get(NDBC_ACTIVE, hdrs)
        if r.ok:
            ids = dart_ids_from_active(r.body)
            if ids:
                self.st["station_list"] = ids
                self.st["station_list_utc"] = iso(self.now())
                self.st["active_etag"] = r.headers.get("etag")
        elif r.status != 304:
            self.log(f"[dart] activestations.xml failed ({r.error}); using saved list")
        return list(self.st.get("station_list") or [])

    # ---- one poll of one station -----------------------------------------------------------------------------------
    def poll_station(self, sid: str) -> None:
        s = self.stations.setdefault(sid, {})
        now_e = self.clock()
        if s.get("next_check") and now_e < s["next_check"]:
            return
        url = DART_URL.format(sid)
        rng = s.get("range", RANGE_SMALL)
        hdrs = {"Range": f"bytes=0-{rng - 1}"}
        if s.get("etag") and s.get("baseline_utc"):
            hdrs["If-None-Match"] = s["etag"]
        r = self.fetcher.get(url, hdrs, retries=1, accept_gzip=False, timeout=30)
        self.stats["requests"] += 1
        self.stats["http"][str(r.status)] = self.stats["http"].get(str(r.status), 0) + 1
        fetched = datetime.fromtimestamp(r.fetched_epoch or self.clock(), UTC)
        if r.status == 404:
            s.setdefault("missing_since", iso(fetched))
            s["next_check"] = now_e + MISSING_RECHECK_S
            return
        s.pop("missing_since", None)
        s.pop("next_check", None)
        if r.status == 304:
            s["last_fetch"] = iso(fetched)
            return
        if not r.ok:
            self.stats["errors"] += 1
            return
        partial = r.status == 206
        more = False
        if partial:
            m = re.match(r"bytes\s+(\d+)-(\d+)/(\d+|\*)", r.headers.get("content-range", ""))
            more = bool(m and m.group(3) != "*" and int(m.group(2)) + 1 < int(m.group(3)))
        parsed = parse_dart_text(r.body.decode("latin-1"), drop_last=more)
        via = "range" if partial else "full"
        seen: dict = s.get("seen") or {}
        floor = parse_iso(s.get("floor"))
        if s.get("baseline_utc") and more and parsed:
            overlap = any(p["key"] in seen for p in parsed)
            newest_seen = parse_iso(s.get("newest"))
            if not overlap and newest_seen and min(p["t"] for p in parsed) > newest_seen:
                r2 = self.fetcher.get(url, None, retries=1, accept_gzip=True, timeout=60)  # gap: read whole file
                self.stats["requests"] += 1
                self.stats["full_fetches"] += 1
                if r2.ok:
                    r = r2
                    parsed = parse_dart_text(r2.body.decode("latin-1"))
                    via = "full"
        if parsed:
            span_h = (max(p["t"] for p in parsed) - min(p["t"] for p in parsed)).total_seconds() / 3600
            s["range"] = RANGE_LARGE if span_h < 12 else RANGE_SMALL
        lm = http_date_iso(r.headers.get("last-modified"))
        if not s.get("baseline_utc"):  # first sight: remember what is there, store nothing (latency unknown)
            s["seen"] = {p["key"]: p["h8"] for p in parsed}
            s["floor"] = iso(min((p["t"] for p in parsed), default=fetched))
            s["baseline_utc"] = iso(fetched)
            self.stats["baselines"] += 1
        else:
            age = r.headers.get("age")
            for p in parsed:
                if floor and p["t"] < floor:
                    continue
                old = seen.get(p["key"])
                if old == p["h8"]:
                    continue
                row = {
                    "station": sid,
                    "sample_utc": iso(p["t"]),
                    "T": p["T"],
                    "height_m": None if p["h"] >= 9999 else p["h"],
                    "line": p["line"],
                    "fetched_utc": iso(fetched),
                    "prev_fetch_utc": s.get("last_fetch"),
                    "http_last_modified": lm,
                    "prev_last_modified": s.get("lm_iso"),
                    "cache_age_s": int(age) if age and age.isdigit() else None,
                    "via": via,
                }
                if old is not None:
                    row["revised"] = True
                    self.stats["revised"] += 1
                seen[p["key"]] = p["h8"]
                self.rows.append(row)
                self.stats["new_rows"] += 1
            s["seen"] = seen
        if parsed:
            newest = max(p["t"] for p in parsed)
            if not s.get("newest") or newest > parse_iso(s["newest"]):
                s["newest"] = iso(newest)
        s["etag"] = r.headers.get("etag")
        s["lm_iso"] = lm
        s["last_fetch"] = iso(fetched)

    # ---- persistence -----------------------------------------------------------------------------------------------
    def prune(self) -> None:
        cut = self.now() - timedelta(days=KEEP_DAYS)
        ck = f"{cut:%Y%m%d%H%M%S}"
        for s in self.stations.values():
            seen = s.get("seen")
            if seen:
                s["seen"] = {k: v for k, v in seen.items() if k.split(":")[0] >= ck}
                fl = parse_iso(s.get("floor"))
                if fl is None or fl < cut:
                    s["floor"] = iso(cut)

    def flush(self, commit_cmd: str | None = None, run_id: str | None = None) -> dict:
        now = self.now()
        out = {"job": "dart", "flushed_utc": iso(now), "run_id": run_id, "rows": len(self.rows), **self.stats}
        out["missing"] = sorted(k for k, v in self.stations.items() if v.get("missing_since"))
        if self.rows:
            body = "\n".join(json.dumps(r, separators=(",", ":")) for r in self.rows) + "\n"
            row = self.store.put(
                "ndbc_dart",
                f"{now:%H%M%S}Z_dart.jsonl",
                body.encode(),
                now,
                "https://www.ndbc.noaa.gov/data/realtime2/",
                kind="dart-lines",
                meta={
                    "n_rows": len(self.rows),
                    "stations": len({r["station"] for r in self.rows}),
                    "first_fetch": min(r["fetched_utc"] for r in self.rows),
                    "last_fetch": max(r["fetched_utc"] for r in self.rows),
                },
            )
            out["path"] = row["path"]
        self.prune()
        self.store.append_run(out, now)
        self.store.save_state()
        self.rows = []
        self.stats = self._zero_stats()
        if commit_cmd:
            try:
                cp = subprocess.run(commit_cmd, shell=True, timeout=600, capture_output=True, text=True, check=False)
                out["commit_rc"] = cp.returncode
                self.log(f"[dart] commit: {cp.stdout.strip()[-300:]}")
                if cp.returncode:
                    self.log(f"[dart] commit failed rc={cp.returncode}: {cp.stderr[-800:]}")
            except subprocess.TimeoutExpired:
                out["commit_rc"] = "timeout"
                self.log("[dart] commit command timed out")
        return out


def run_dart(
    store: Store,
    fetcher: Fetcher,
    *,
    duration_s: float,
    interval_s: float = 120.0,
    commit_every_s: float = 900.0,
    commit_cmd: str | None = None,
    stations: list[str] | None = None,
    stop_before_boundary_s: float | None = None,
    boundary_margin_s: float = 240.0,
    run_id: str | None = None,
    log: Callable[[str], None] = print,
) -> dict:
    t0 = time.time()
    deadline = t0 + duration_s
    if stop_before_boundary_s:
        nb = (int(t0 // stop_before_boundary_s) + 1) * stop_before_boundary_s
        deadline = min(deadline, nb - boundary_margin_s)
    stop = {"flag": False}

    def _sig(signum, frame):
        stop["flag"] = True
        log(f"[dart] signal {signum}: flushing and stopping")

    for sg in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sg, _sig)
        except ValueError:  # not main thread (tests)
            pass

    poller = DartPoller(store, fetcher, log=log)
    ids = stations or poller.load_station_list()
    if not ids:
        log("[dart] no DART station list available (activestations.xml failed and nothing saved); stopping")
        return {"status": "error", "error": "no station list"}
    log(f"[dart] {len(ids)} stations, until {iso(datetime.fromtimestamp(deadline, UTC))}")
    summary = {
        "stations": len(ids),
        "polls": 0,
        "flushes": [],
        "deadline_utc": iso(datetime.fromtimestamp(deadline, UTC)),
    }
    last_flush = time.time()
    while not stop["flag"] and time.time() < deadline:
        tp = time.time()
        for sid in ids:
            if stop["flag"]:
                break
            try:
                poller.poll_station(sid)
            except Exception as e:  # noqa: BLE001 (one bad station must not stop the job)
                poller.stats["errors"] += 1
                log(f"[dart] {sid}: {type(e).__name__}: {e}")
        poller.stats["polls"] += 1
        summary["polls"] += 1
        log(f"[dart] poll {summary['polls']} took {time.time() - tp:.1f}s; pending rows {len(poller.rows)}")
        if time.time() - last_flush >= commit_every_s:
            summary["flushes"].append(poller.flush(commit_cmd, run_id))
            last_flush = time.time()
        wake = tp + interval_s
        while not stop["flag"] and time.time() < min(wake, deadline):
            time.sleep(min(1.0, max(0.0, min(wake, deadline) - time.time())))
    summary["flushes"].append(poller.flush(commit_cmd, run_id))
    summary["elapsed_s"] = round(time.time() - t0, 1)
    return summary
