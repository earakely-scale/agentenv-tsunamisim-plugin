"""Content-addressed, append-only file store under ``<out>/collect/``.

Layout (see docs/collector.md):
  collect/YYYY/MM/DD/<source>/<file>[.gz]   stored documents (gzip when larger than 50 KB)
  collect/index/YYYY-MM-DD.jsonl            one line per stored file
  collect/runs/YYYY-MM-DD.jsonl             one line per cycle / flush (what each source returned)
  collect/state/<job>.json                  dedupe state (last feed hashes, seen documents, DART lines)
Stored files are never rewritten. ``.gitattributes`` marks the jsonl logs ``merge=union`` so two jobs appending to
the same day's index rebase cleanly.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

GZIP_OVER = 50 * 1024
GITATTRIBUTES = "collect/index/*.jsonl merge=union\ncollect/runs/*.jsonl merge=union\n"
_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def utcnow() -> datetime:
    return datetime.now(UTC)


def iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso(s: str | None) -> datetime | None:
    if not s:
        return None
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def safe_name(s: str, maxlen: int = 150) -> str:
    s = _SAFE.sub("_", s).strip("._")
    return (s or "x")[:maxlen]


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def _append(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


class Store:
    def __init__(self, root: str | Path, job: str):
        self.root = Path(root)
        self.job = job
        self.base = self.root / "collect"
        self.state_path = self.base / "state" / f"{job}.json"
        self.state: dict = {}
        if self.state_path.exists():
            try:
                self.state = json.loads(self.state_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                self.state = {}
        self.written: list[str] = []  # repo-relative paths written this process
        ga = self.root / ".gitattributes"
        if not ga.exists():
            _atomic_write(ga, GITATTRIBUTES.encode())

    # ---- documents -------------------------------------------------------------------------------------------------
    def put(
        self,
        source: str,
        name: str,
        data: bytes,
        fetched: datetime,
        url: str,
        *,
        meta: dict | None = None,
        kind: str = "doc",
    ) -> dict:
        """Store ``data`` as collect/YYYY/MM/DD/<source>/<name>; returns the index row."""
        raw_sha = sha256(data)
        name = safe_name(name)
        payload = data
        if len(data) > GZIP_OVER:
            payload = gzip.compress(data, compresslevel=9, mtime=0)
            name += ".gz"
        d = fetched.astimezone(UTC)
        rel_dir = f"collect/{d:%Y}/{d:%m}/{d:%d}/{safe_name(source)}"
        path = self.root / rel_dir / name
        if path.exists() and path.read_bytes() != payload:
            stem, dot, ext = name.partition(".")
            name = f"{stem}_{raw_sha[:8]}{dot}{ext}"
            path = self.root / rel_dir / name
        if not path.exists():
            _atomic_write(path, payload)
        rel = f"{rel_dir}/{name}"
        row = {
            "fetched_utc": iso(fetched),
            "source": source,
            "url": url,
            "path": rel,
            "sha256": sha256(payload),
            "bytes": len(payload),
            "raw_sha256": raw_sha,
            "raw_bytes": len(data),
            "gzip": payload is not data,
            "kind": kind,
            "job": self.job,
        }
        if meta:
            row["meta"] = meta
        self.append_index(row, fetched)
        self.written.append(rel)
        return row

    def append_index(self, row: dict, when: datetime) -> None:
        p = self.base / "index" / f"{when.astimezone(UTC):%Y-%m-%d}.jsonl"
        _append(p, json.dumps(row, ensure_ascii=False, sort_keys=False))
        self.written.append(str(p.relative_to(self.root)))

    def append_run(self, row: dict, when: datetime) -> None:
        p = self.base / "runs" / f"{when.astimezone(UTC):%Y-%m-%d}.jsonl"
        _append(p, json.dumps(row, ensure_ascii=False))
        self.written.append(str(p.relative_to(self.root)))

    # ---- state -----------------------------------------------------------------------------------------------------
    def save_state(self) -> None:
        _atomic_write(
            self.state_path,
            json.dumps(self.state, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8"),
        )
        self.written.append(str(self.state_path.relative_to(self.root)))

    def section(self, name: str) -> dict:
        return self.state.setdefault(name, {})

    def prune_seen(self, now: datetime, days: float) -> int:
        """Drop seen-document and content-hash entries older than ``days``."""
        cutoff = iso(now - timedelta(days=days))
        n = 0
        for sec in ("docs", "hashes"):
            d = self.state.get(sec, {})
            old = [k for k, v in d.items() if (v.get("t") if isinstance(v, dict) else v) < cutoff]
            for k in old:
                del d[k]
            n += len(old)
        return n
