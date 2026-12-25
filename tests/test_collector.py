"""Offline tests for the forward collector (collector/): no network, fake HTTP transport."""

from __future__ import annotations

import gzip
import json
import re
import urllib.error
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from collector import sources as S
from collector.dart import DartPoller, parse_dart_text, parse_duration, run_dart
from collector.net import Fetcher
from collector.store import GITATTRIBUTES, Store

ROOT = Path(__file__).resolve().parents[1]


class FakeNet:
    """URL -> list of responses (last one repeats). A response is (status, headers, body) or an Exception."""

    def __init__(self, routes: dict):
        self.routes = {k: (v if isinstance(v, list) else [v]) for k, v in routes.items()}
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, url, headers, timeout):
        self.calls.append((url, dict(headers)))
        for pat, seq in self.routes.items():
            if url == pat or (pat.endswith("*") and url.startswith(pat[:-1])):
                r = seq.pop(0) if len(seq) > 1 else seq[0]
                if callable(r) and not isinstance(r, Exception):
                    r = r(url, headers)
                if isinstance(r, Exception):
                    raise r
                return r
        return 404, {}, b"not found"


def fetcher(net, **kw):
    return Fetcher(transport=net, sleep=lambda s: None, min_gap_s=0, **kw)


# ---- net ----------------------------------------------------------------------------------------------------------
def test_fetcher_retries_then_succeeds_and_never_raises():
    sleeps = []
    net = FakeNet({"https://a/x": [(503, {}, b""), urllib.error.URLError("boom"), (200, {}, b"ok")]})
    f = Fetcher(transport=net, sleep=sleeps.append, min_gap_s=0, retries=2, backoff_s=(1, 2))
    r = f.get("https://a/x")
    assert r.ok and r.body == b"ok" and r.attempts == 3 and sleeps == [1, 2]
    r = fetcher(FakeNet({"https://a/y": urllib.error.URLError("down")}), retries=1).get("https://a/y")
    assert r.status is None and "URLError" in r.error and not r.ok
    r = fetcher(FakeNet({}), retries=3).get("https://a/missing")
    assert r.status == 404 and r.attempts == 1  # no retry on 404


def test_fetcher_gzip_304_user_agent_and_host_gap():
    body = b'{"a": 1}'
    net = FakeNet(
        {
            "https://h/g": (200, {"content-encoding": "gzip"}, gzip.compress(body)),
            "https://h/n": (304, {"etag": "x"}, b""),
        }
    )
    t = [0.0]
    sleeps = []
    f = Fetcher(
        transport=net, sleep=lambda s: (sleeps.append(s), t.__setitem__(0, t[0] + s)), clock=lambda: t[0], min_gap_s=0.5
    )
    assert f.get("https://h/g").body == body
    assert f.get("https://h/n").status == 304
    assert sleeps and abs(sleeps[0] - 0.5) < 1e-9  # second request to the same host waited
    ua = net.calls[0][1]["User-Agent"]
    assert ua.startswith("TsunamiSimEnv-collector/0.1 (+https://github.com/earakely-scale/")


# ---- store --------------------------------------------------------------------------------------------------------
def test_store_put_gzip_index_and_collision(tmp_path):
    st = Store(tmp_path, "fast")
    assert (tmp_path / ".gitattributes").read_text() == GITATTRIBUTES
    now = datetime(2026, 12, 17, 5, 0, 0, tzinfo=UTC)
    small = st.put("src", "a.json", b"{}", now, "https://x/a")
    assert small["path"] == "collect/2026/12/17/src/a.json" and not small["gzip"] and small["bytes"] == 2
    big = b"x" * (60 * 1024)
    row = st.put("src", "big.txt", big, now, "https://x/big")
    assert row["gzip"] and row["path"].endswith("big.txt.gz") and row["raw_bytes"] == len(big)
    p = tmp_path / row["path"]
    assert gzip.decompress(p.read_bytes()) == big
    assert gzip.compress(big, 9, mtime=0) == p.read_bytes()  # deterministic gzip
    other = st.put("src", "a.json", b'{"b":1}', now, "https://x/a")  # same name, different content
    assert other["path"] != small["path"] and other["path"].startswith("collect/2026/12/17/src/a_")
    rows = [json.loads(x) for x in (tmp_path / "collect/index/2026-12-17.jsonl").read_text().splitlines()]
    assert len(rows) == 3
    for r in rows:
        assert {"fetched_utc", "source", "url", "path", "sha256", "bytes"} <= set(r)
    st.save_state()
    assert json.loads((tmp_path / "collect/state/fast.json").read_text()) == {}


# ---- normalizers --------------------------------------------------------------------------------------------------
JMA_FEED = """<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" lang="ja"><title>t</title><updated>{u}</updated><id>feed#short_{n}</id>
<entry><title>震源・震度情報</title><id>https://www.data.jma.go.jp/developer/xml/data/20261217000000_0_VXSE53_010000.xml</id>
<updated>2026-12-17T00:00:00Z</updated><link type="application/xml" href="https://www.data.jma.go.jp/developer/xml/data/20261217000000_0_VXSE53_010000.xml"/></entry>
<entry><title>降灰予報</title><id>v</id><updated>{v}</updated><link type="application/xml" href="https://www.data.jma.go.jp/developer/xml/data/2026121700{n}_0_VFVO53_010000.xml"/></entry>
</feed>"""


def test_norm_jma_ignores_feed_header_and_volcano_entries():
    a = JMA_FEED.format(u="2026-12-17T09:00:00+09:00", n="01", v="x").encode()
    b = JMA_FEED.format(u="2026-12-17T09:01:00+09:00", n="02", v="y").encode()
    n = S.norm_atom(S.JMA_KEEP)
    assert n(a) == n(b)
    ents = S.atom_entries(a, S.JMA_KEEP)
    assert len(ents) == 1 and ents[0]["links"][0].endswith("_VXSE53_010000.xml")


def test_norm_usgs_ignores_generated_and_updated():
    f = {
        "type": "Feature",
        "id": "us1",
        "geometry": {"coordinates": [1, 2, 3]},
        "properties": {"mag": 7.1, "time": 1, "updated": 5, "felt": 3, "types": ",origin,"},
    }
    a = {"metadata": {"generated": 1}, "features": [f]}
    b = json.loads(json.dumps(a))
    b["metadata"]["generated"] = 2
    b["features"][0]["properties"].update(updated=9, felt=99)
    assert S.norm_usgs(json.dumps(a).encode()) == S.norm_usgs(json.dumps(b).encode())
    b["features"][0]["properties"]["types"] = ",origin,moment-tensor,"
    assert S.norm_usgs(json.dumps(a).encode()) != S.norm_usgs(json.dumps(b).encode())


def test_dart_ids_and_ndbc_norm():
    xml = (
        b'<?xml version="1.0"?><stations created="2026-12-17T00:05:03UTC" count="3">'
        b'<station id="21413" lat="30" lon="152" type="dart" dart="y"/>'
        b'<station id="46402" type="dart"/><station id="41001" type="buoy"/></stations>'
    )
    assert S.dart_ids_from_active(xml) == ["21413", "46402"]
    assert S.norm_ndbc_active(xml) == S.norm_ndbc_active(xml.replace(b"00:05:03", b"01:05:03"))


def test_ioc_latency_csv():
    rows = [
        {
            "Code": "hilo",
            "sensor": "prs",
            "lasttime": "2026-12-17 05:00:00.000",
            "lastupdate": "2026-12-17 05:04:30.000",
        },
        {"Code": "abcd", "sensor": "rad", "lasttime": None},
    ]
    out = S.ioc_latency_csv(rows).decode().splitlines()
    assert out[0] == "code,sensor,lasttime,lastupdate,latency_s"
    assert out[1] == "abcd,rad,,,"
    assert out[2] == "hilo,prs,20261217T050000Z,20261217T050430Z,270"


# ---- fast cycle end to end ----------------------------------------------------------------------------------------
# The bosai quake list keeps entries up to 7 days old (sources.src_jma_bosai), so the "recent" entry is dated relative
# to the test run; a fixed date makes the test fail a week after it was written.
_JST = timezone(timedelta(hours=9))
_RECENT_QUAKE_JST = (datetime.now(UTC) - timedelta(hours=1)).astimezone(_JST).replace(microsecond=0)


def _fast_routes(feed_version="01", fail_usgs=False):
    jma_doc = b'<?xml version="1.0"?><Report><Head><Title>x</Title></Head></Report>'
    tsunami_atom = (
        b'<?xml version="1.0" encoding="UTF-8"?><feed xmlns="http://www.w3.org/2005/Atom"><entry>'
        b"<title>X</title><updated>2026-12-17T00:00:00Z</updated>"
        b'<link rel="related" title="CapXML document" href="https://www.tsunami.gov/events/PHEB/2026/12/17/abc/1/WEPA40/PHEBCAP.xml" type="application/cap+xml" />'
        b'<link rel="alternate" title="Bulletin" href="https://www.tsunami.gov/events/PHEB/2026/12/17/abc/1/WEPA40/WEPA40.txt" type="application/xml" />'
        b"</entry></feed>"
    )
    quake_list = json.dumps(
        [
            {
                "ctt": _RECENT_QUAKE_JST.strftime("%Y%m%d%H%M%S"),
                "rdt": _RECENT_QUAKE_JST.isoformat(),
                "json": "20261217000100_20261217000000_VXSE5k_1.json",
                "mag": "7.0",
            },
            {"ctt": "20251001000000", "rdt": "2025-10-01T09:00:00+09:00", "json": "old_VXSE5k_1.json"},
            {"json": "../../etc/passwd"},
        ]
    ).encode()
    routes = {
        "https://www.data.jma.go.jp/developer/xml/feed/eqvol.xml": (
            200,
            {"etag": '"e1"'},
            JMA_FEED.format(u="u", n=feed_version, v="v").encode(),
        ),
        "https://www.data.jma.go.jp/developer/xml/feed/eqvol_l.xml": (
            200,
            {},
            JMA_FEED.format(u="u", n=feed_version, v="v").encode(),
        ),
        "https://www.data.jma.go.jp/developer/xml/data/*": lambda u, h: (200, {}, jma_doc + u.encode()),
        S.JMA_BOSAI_QUAKE_LIST: (200, {}, quake_list),
        S.JMA_BOSAI_QUAKE_BASE + "*": (200, {}, b'{"Head": {}}'),
        S.JMA_BOSAI_TSUNAMI_LIST: (200, {}, b"[]"),
        "https://www.tsunami.gov/events/xml/PHEBAtom.xml": (200, {}, tsunami_atom),
        "https://www.tsunami.gov/events/xml/PAAQAtom.xml": (200, {}, b'<?xml version="1.0"?><feed></feed>'),
        "https://www.tsunami.gov/events/PHEB/*": lambda u, h: (200, {}, f"TSUNAMI STATEMENT {u}\n".encode()),
        S.NWS_ALERTS_URL + "*": (200, {}, json.dumps({"updated": feed_version, "features": []}).encode()),
        "https://api.weather.gov/products/types/TSU": (200, {}, b'{"@graph": []}'),
        "https://api.weather.gov/products/types/TIB": (
            200,
            {},
            json.dumps(
                {
                    "@graph": [
                        {
                            "id": "5ed8f400-62e1-47b6-97b4-2523616f8cc8",
                            "issuanceTime": "2026-12-16T21:21:00+00:00",
                            "issuingOffice": "PAAQ",
                            "wmoCollectiveId": "WEAK53",
                            "productCode": "TIB",
                        }
                    ]
                }
            ).encode(),
        ),
        "https://api.weather.gov/products/5ed8f400-62e1-47b6-97b4-2523616f8cc8": (200, {}, b'{"productText": "x"}'),
        S.USGS_FEEDS[0][1]: (500, {}, b"")
        if fail_usgs
        else (200, {}, json.dumps({"metadata": {"generated": feed_version}, "features": []}).encode()),
        S.USGS_FEEDS[1][1]: RuntimeError("weird transport crash") if fail_usgs else (200, {}, b'{"features": []}'),
        S.BMKG_FEEDS[0][1]: (200, {}, b'{"Infogempa": {"gempa": {}}}'),
        S.BMKG_FEEDS[1][1]: (200, {}, b"<html>maintenance</html>"),  # invalid -> not stored
        S.IOC_STATIONLIST: (
            200,
            {},
            json.dumps(
                [
                    {
                        "Code": "hilo",
                        "sensor": "prs",
                        "lasttime": "2026-12-17 05:00:00",
                        "lastupdate": "2026-12-17 05:03:00",
                        "Lat": 19.7,
                    }
                ]
            ).encode(),
        ),
        S.NDBC_ACTIVE: (
            200,
            {},
            (b'<?xml version="1.0"?><stations created="x"><station id="46402" type="dart"/></stations>'),
        ),
    }
    return routes


def _index_rows(root):
    rows = []
    for p in sorted((root / "collect/index").glob("*.jsonl")):
        rows += [json.loads(x) for x in p.read_text().splitlines()]
    return rows


def test_run_fast_stores_dedupes_and_tolerates_failures(tmp_path):
    net = FakeNet(_fast_routes(fail_usgs=True))
    rep = S.run_fast(Store(tmp_path, "fast"), fetcher(net, retries=0), log=lambda m: None)
    rows = _index_rows(tmp_path)
    srcs = {r["source"] for r in rows}
    assert {
        "jma_xml_feed",
        "jma_xml",
        "jma_bosai_quake",
        "jma_bosai_tsunami",
        "tsunamigov",
        "nws_alerts",
        "nws_products",
        "bmkg",
        "ioc_stationlist",
        "ndbc_activestations",
    } <= srcs
    assert rep["usgs"]["4.5_day"]["status"] == "error" and rep["usgs"]["significant_week"]["status"] == "error"
    assert rep["bmkg"]["gempaterkini"]["status"] == "invalid"
    # bosai: old (> 7 days) and path-traversal entries are skipped
    bosai = [r for r in rows if r["source"] == "jma_bosai_quake"]
    assert len(bosai) == 1 and bosai[0]["meta"]["mag"] == "7.0"
    names = {Path(r["path"]).name for r in rows}
    assert "PHEB_2026_12_17_abc_1_WEPA40_WEPA40.txt" in names and "PHEB_2026_12_17_abc_1_WEPA40_PHEBCAP.xml" in names
    assert "20261216T212100Z_PAAQ_WEAK53_TIB_5ed8f400-62e1-47b6-97b4-2523616f8cc8.json" in names
    assert not any("VFVO" in r["path"] for r in rows)  # volcano documents are not fetched
    for r in rows:  # every index row points at a real file with the right hash
        p = tmp_path / r["path"]
        assert p.exists() and p.stat().st_size == r["bytes"]
    run = json.loads((tmp_path / "collect/runs").glob("*.jsonl").__next__().read_text().splitlines()[-1])
    assert run["job"] == "fast" and "usgs" in run["sources"]

    # second cycle, same content (but volatile fields changed): nothing new stored; hourly/daily sources not due
    n1 = len(rows)
    net2 = FakeNet(_fast_routes(feed_version="02"))
    rep2 = S.run_fast(Store(tmp_path, "fast"), fetcher(net2, retries=0), log=lambda m: None)
    rows2 = _index_rows(tmp_path)
    new = rows2[n1:]
    assert {r["source"] for r in new} == {"usgs"}  # usgs failed in cycle 1, so its first success is stored now
    assert rep2["ioc_stationlist"]["status"] == "not-due" and rep2["ndbc_activestations"]["status"] == "not-due"
    assert rep2["nws_alerts"]["status"] == "unchanged"
    assert not any(u.startswith("https://www.data.jma.go.jp/developer/xml/data/") for u, _ in net2.calls)
    # conditional request sent with the saved ETag
    eq = next(h for u, h in net2.calls if u.endswith("/eqvol.xml"))
    assert eq.get("If-None-Match") == '"e1"'


def test_fetch_docs_gives_up_after_404_and_defers_over_cap(tmp_path):
    st = Store(tmp_path, "fast")
    net = FakeNet({"https://d/ok*": (200, {}, b"<?xml version='1.0'?><a/>")})
    ctx = S.Ctx(st, fetcher(net, retries=0), datetime.now(UTC), deadline=1e18, max_docs=2, log=lambda m: None)
    items = [S.Item("https://d/missing.xml", "m.xml")] + [
        S.Item(f"https://d/ok{i}.xml", f"ok{i}.xml") for i in range(3)
    ]
    rep = S.fetch_docs(ctx, "t", items, validate=S.is_xml, cap=2, feed_url="https://d/feed")
    assert rep["failed"] == 1 and rep["stored"] == 1 and rep["deferred"] == 2
    assert st.state["docs"]["https://d/missing.xml"]["st"] == "gave-up:404"
    assert st.state["feeds"]["https://d/feed"]["pending"] is True
    rep = S.fetch_docs(ctx, "t", items, validate=S.is_xml, cap=5, feed_url="https://d/feed")
    assert rep["new"] == 2 and rep["stored"] == 0 and rep["dup"] == 2  # identical bodies stored once
    idx = _index_rows(tmp_path)
    dups = [r for r in idx if r["kind"] == "dup"]
    assert len(dups) == 2 and all(r["path"] == idx[0]["path"] and r["sha256"] == idx[0]["sha256"] for r in dups)
    assert st.state["feeds"]["https://d/feed"]["pending"] is False


# ---- DART ---------------------------------------------------------------------------------------------------------
HDR = "#YY  MM DD hh mm ss T   HEIGHT\n#yr  mo dy hr mn  s -        m\n"


def dart_text(lines):
    return (HDR + "".join(f"{t:%Y %m %d %H %M %S} {typ} {h:.3f}\n" for t, typ, h in lines)).encode("latin-1")


def test_parse_dart_text_and_duration():
    t0 = datetime(2026, 12, 17, 5, 0, tzinfo=UTC)
    txt = dart_text([(t0, 1, 4718.015), (t0 - timedelta(minutes=15), 1, 9999.0)]).decode() + "2026 12 17 04 3"
    rows = parse_dart_text(txt, drop_last=True)
    assert [r["key"] for r in rows] == ["20261217050000:1", "20261217044500:1"]
    assert rows[0]["h"] == 4718.015 and rows[0]["T"] == 1
    assert parse_duration("5h50m") == 21000 and parse_duration("6m") == 360 and parse_duration("90") == 90
    with pytest.raises(ValueError):
        parse_duration("6x")


class DartServer:
    """Serves one station's newest-first .dart file with Range/ETag semantics."""

    def __init__(self):
        self.lines = []  # (t, T, h) newest first
        self.version = 0
        self.lm = "Thu, 17 Dec 2026 05:00:00 GMT"

    def set(self, lines, lm):
        self.lines = sorted(lines, key=lambda x: (x[0], x[1]), reverse=True)
        self.version += 1
        self.lm = lm

    def __call__(self, url, headers):
        etag = f'"v{self.version}"'
        if headers.get("If-None-Match") == etag:
            return 304, {"etag": etag}, b""
        body = dart_text(self.lines)
        h = {"etag": etag, "last-modified": self.lm, "age": "42"}
        m = re.match(r"bytes=0-(\d+)", headers.get("Range", ""))
        if m:
            end = min(int(m.group(1)), len(body) - 1)
            h["content-range"] = f"bytes 0-{end}/{len(body)}"
            return 206, h, body[: end + 1]
        return 200, h, body


def test_dart_poller_baseline_new_revised_gap_and_flush(tmp_path):
    t0 = datetime(2026, 12, 17, 0, 0, tzinfo=UTC)
    srv = DartServer()
    base = [(t0 + timedelta(minutes=15 * i), 1, 4700.0 + i / 1000) for i in range(40)]
    srv.set(base, "Thu, 17 Dec 2026 10:00:00 GMT")
    net = FakeNet(
        {
            "https://www.ndbc.noaa.gov/data/realtime2/46402.dart": srv,
            "https://www.ndbc.noaa.gov/data/realtime2/21413.dart": (404, {}, b""),
        }
    )
    now = [t0 + timedelta(hours=10)]
    st = Store(tmp_path, "dart")
    p = DartPoller(st, fetcher(net, retries=0), now=lambda: now[0], log=lambda m: None)
    p.poll_station("46402")
    p.poll_station("21413")
    assert p.rows == [] and p.stats["baselines"] == 1  # first sight: nothing stored
    assert st.state["dart"]["stations"]["21413"]["missing_since"]
    p.poll_station("46402")  # unchanged -> 304
    assert net.calls[-1][1].get("If-None-Match") == '"v1"' and p.rows == []
    # two new 1-min lines and one revised old line arrive
    t_new = t0 + timedelta(hours=10, minutes=1)
    lines = base[:-1] + [(base[-1][0], 1, 1234.5), (t_new, 2, 4701.0), (t_new + timedelta(minutes=1), 2, 4701.1)]
    srv.set(lines, "Thu, 17 Dec 2026 10:03:00 GMT")
    p.poll_station("46402")
    assert len(p.rows) == 3
    rev = [r for r in p.rows if r.get("revised")]
    assert len(rev) == 1 and rev[0]["height_m"] == 1234.5
    r = next(r for r in p.rows if r["sample_utc"] == "2026-12-17T10:01:00Z")
    assert r["T"] == 2 and r["http_last_modified"] == "2026-12-17T10:03:00Z"
    assert r["prev_last_modified"] == "2026-12-17T10:00:00Z" and r["cache_age_s"] == 42 and r["via"] == "range"
    assert r["prev_fetch_utc"] is not None and r["fetched_utc"] is not None
    # a burst bigger than the (adaptive 64 KB) range with no overlap -> whole file is read once, nothing is lost
    burst_start = t_new + timedelta(minutes=2)
    burst = [(burst_start + timedelta(seconds=15 * i), 3, 4701.0) for i in range(3000)]
    srv.set(lines + burst, "Thu, 17 Dec 2026 15:00:00 GMT")
    n_before = len(p.rows)
    p.poll_station("46402")
    assert p.stats["full_fetches"] == 1 and len(p.rows) - n_before == 3000
    # flush writes one jsonl batch + index row + state; the commit command runs
    out = p.flush(commit_cmd=f"echo ok > {tmp_path / 'hook'}")
    assert out["rows"] == n_before + 3000 and out["commit_rc"] == 0 and (tmp_path / "hook").exists()
    stored = tmp_path / out["path"]
    data = gzip.decompress(stored.read_bytes()) if stored.suffix == ".gz" else stored.read_bytes()
    assert len(data.decode().splitlines()) == out["rows"]
    idx = _index_rows(tmp_path)
    assert idx[-1]["source"] == "ndbc_dart" and idx[-1]["meta"]["n_rows"] == out["rows"]
    saved = json.loads((tmp_path / "collect/state/dart.json").read_text())
    assert saved["dart"]["stations"]["46402"]["baseline_utc"]
    # a fresh poller (next run) resumes from saved state: nothing is re-stored
    p2 = DartPoller(Store(tmp_path, "dart"), fetcher(net, retries=0), now=lambda: now[0], log=lambda m: None)
    p2.poll_station("46402")
    assert p2.rows == []


def test_dart_station_silent_longer_than_keep_window_still_stores(tmp_path):
    t0 = datetime(2026, 12, 1, tzinfo=UTC)
    srv = DartServer()
    srv.set([(t0, 1, 4700.0)], "Tue, 01 Dec 2026 00:10:00 GMT")
    net = FakeNet({"https://www.ndbc.noaa.gov/data/realtime2/46402.dart": srv})
    now = [t0]
    st = Store(tmp_path, "dart")
    p = DartPoller(st, fetcher(net, retries=0), now=lambda: now[0], log=lambda m: None)
    p.poll_station("46402")
    now[0] = t0 + timedelta(days=10)
    p.prune()  # seen set empties, floor moves to now - 7 d
    t1 = t0 + timedelta(days=10)
    srv.set([(t0, 1, 4700.0), (t1, 1, 4700.5)], "Fri, 11 Dec 2026 00:10:00 GMT")
    p.poll_station("46402")
    assert [r["sample_utc"] for r in p.rows] == ["2026-12-11T00:00:00Z"]


def test_run_dart_short_run_with_station_override(tmp_path):
    srv = DartServer()
    srv.set([(datetime(2026, 12, 17, tzinfo=UTC), 1, 4700.0)], "Thu, 17 Dec 2026 00:10:00 GMT")
    net = FakeNet({"https://www.ndbc.noaa.gov/data/realtime2/46402.dart": srv})
    rep = run_dart(
        Store(tmp_path, "dart"),
        fetcher(net, retries=0),
        duration_s=0.5,
        interval_s=0.2,
        commit_every_s=0.1,
        stations=["46402"],
        log=lambda m: None,
    )
    assert rep["polls"] >= 1 and rep["flushes"] and (tmp_path / "collect/state/dart.json").exists()


# ---- workflow -----------------------------------------------------------------------------------------------------
def test_workflow_file_shape():
    wf = (ROOT / ".github/workflows/collect.yml").read_text()
    # both jobs run on the collector VM (collector/vm/); the workflow is manual only (backfill, VM down)
    assert "workflow_dispatch:" in wf and "schedule:" not in wf and "cron:" not in wf
    assert "contents: write" in wf and "group: collect-fast" in wf and "group: collect-dart" in wf
    assert "cancel-in-progress: false" in wf and "--commit-every 15m" in wf and "--interval 2m" in wf
    assert "\t" not in wf
    for script in ("checkout_store.sh", "commit.sh"):
        assert (ROOT / "collector" / script).exists()
    for f in ("vm/cloud-init.sh", "vm/env.sh", "vm/fast_cycle.sh", "vm/dart_chunk.sh", "vm/systemd/tsunamisim-fast.timer",
              "vm/systemd/tsunamisim-fast.service", "vm/systemd/tsunamisim-dart.service"):
        assert (ROOT / "collector" / f).exists()
    hb = (ROOT / ".github/workflows/collector-heartbeat.yml").read_text()
    assert "collector-down" in hb and "issues: write" in hb and "branches/collect" in hb
