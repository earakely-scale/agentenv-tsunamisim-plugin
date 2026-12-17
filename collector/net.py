"""Polite HTTP fetching: one request at a time, a minimum gap per host, timeouts, retries with backoff.

``Fetcher.get`` never raises: failures come back as a ``Response`` with ``status`` None (network error) or the HTTP
status, and ``error`` set. A fake ``transport`` can be injected for tests.
"""

from __future__ import annotations

import gzip
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field

from . import USER_AGENT

RETRY_STATUSES = {429, 500, 502, 503, 504}
MAX_BYTES = 25 * 1024 * 1024  # refuse bodies above 25 MB (untrusted servers)


class TooLarge(Exception):
    pass


@dataclass
class Response:
    url: str
    status: int | None
    headers: dict = field(default_factory=dict)
    body: bytes = b""
    error: str | None = None
    elapsed_s: float = 0.0
    attempts: int = 1
    fetched_epoch: float = 0.0  # when the (last) response arrived

    @property
    def ok(self) -> bool:
        return self.status in (200, 206)


def _default_transport(url: str, headers: dict, timeout: float) -> tuple[int, dict, bytes]:
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read(MAX_BYTES + 1)
            status = r.status
            hdrs = {k.lower(): v for k, v in r.headers.items()}
    except urllib.error.HTTPError as e:
        status = e.code
        hdrs = {k.lower(): v for k, v in (e.headers or {}).items()}
        try:
            body = e.read(64 * 1024) if status != 304 else b""
        except Exception:  # noqa: BLE001
            body = b""
    if len(body) > MAX_BYTES:
        raise TooLarge(f"body larger than {MAX_BYTES} bytes")
    return status, hdrs, body


def _decode_body(headers: dict, body: bytes) -> bytes:
    enc = (headers.get("content-encoding") or "").lower().strip()
    if enc in ("gzip", "x-gzip"):
        return gzip.decompress(body)
    if enc == "deflate":
        try:
            return zlib.decompress(body)
        except zlib.error:
            return zlib.decompress(body, -zlib.MAX_WBITS)
    return body


class Fetcher:
    def __init__(
        self,
        *,
        user_agent: str = USER_AGENT,
        timeout: float = 30.0,
        min_gap_s: float = 0.5,
        retries: int = 2,
        backoff_s: tuple[float, ...] = (3.0, 10.0, 30.0),
        transport: Callable[[str, dict, float], tuple[int, dict, bytes]] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
    ):
        self.user_agent = user_agent
        self.timeout = timeout
        self.min_gap_s = min_gap_s
        self.retries = retries
        self.backoff_s = backoff_s
        self.transport = transport or _default_transport
        self.sleep = sleep
        self.clock = clock
        self._last_by_host: dict[str, float] = {}
        self.n_requests = 0
        self.n_bytes = 0

    def _wait_for_host(self, host: str) -> None:
        last = self._last_by_host.get(host)
        if last is not None:
            gap = self.min_gap_s - (self.clock() - last)
            if gap > 0:
                self.sleep(gap)

    def get(
        self,
        url: str,
        headers: dict | None = None,
        *,
        retries: int | None = None,
        accept_gzip: bool = True,
        timeout: float | None = None,
    ) -> Response:
        host = urllib.parse.urlsplit(url).netloc.lower()
        hdrs = {"User-Agent": self.user_agent, "Accept": "*/*"}
        if accept_gzip and not any(k.lower() == "range" for k in (headers or {})):
            hdrs["Accept-Encoding"] = "gzip"
        hdrs.update(headers or {})
        n_retries = self.retries if retries is None else retries
        t_start = self.clock()
        attempt = 0
        while True:
            attempt += 1
            self._wait_for_host(host)
            err: str | None = None
            status: int | None = None
            rh: dict = {}
            body = b""
            try:
                status, rh, body = self.transport(url, hdrs, timeout or self.timeout)
                self.n_bytes += len(body)
                body = _decode_body(rh, body) if status in (200, 206) else body
            except TooLarge as e:
                err = f"too-large: {e}"
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                err = f"{type(e).__name__}: {getattr(e, 'reason', e)}"
            except Exception as e:  # noqa: BLE001 (http.client oddities, bad gzip, ...)
                err = f"{type(e).__name__}: {e}"
            finally:
                self.n_requests += 1
                self._last_by_host[host] = self.clock()
            if err is None and status is not None and status not in RETRY_STATUSES:
                if status not in (200, 206, 304):
                    err = f"HTTP {status}"
                return Response(url, status, rh, body, err, self.clock() - t_start, attempt, self.clock())
            if err is None:
                err = f"HTTP {status}"
            if attempt > n_retries or err.startswith("too-large"):
                return Response(url, status, rh, b"", err, self.clock() - t_start, attempt, self.clock())
            delay = self.backoff_s[min(attempt - 1, len(self.backoff_s) - 1)]
            ra = rh.get("retry-after") if rh else None
            if ra and ra.strip().isdigit():
                delay = min(max(delay, float(ra.strip())), 120.0)
            self.sleep(delay)
