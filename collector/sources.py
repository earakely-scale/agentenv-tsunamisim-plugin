"""The 10-minute ("fast") collection cycle: warning-centre feeds, their linked products, and slow-changing lists.

Every source runs inside its own try/except, so a failing source never stops the others. Feeds are stored only
when their normalized content changes (volatile fields such as generation timestamps are ignored); linked documents
are fetched once (seen-URL set) and stored once (content-hash set).
"""

from __future__ import annotations

import csv
import io
import json
import re
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from .net import Fetcher, Response
from .store import Store, iso, parse_iso, sha256, utcnow

# --------------------------------------------------------------------------------------------------------------------
# URLs
JMA_XML_FEEDS = [
    ("eqvol", "https://www.data.jma.go.jp/developer/xml/feed/eqvol.xml", True),  # (name, url, store snapshot)
    ("eqvol_l", "https://www.data.jma.go.jp/developer/xml/feed/eqvol_l.xml", False),
]
# Earthquake / tsunami JMA XML types (VXSE5x quake info, VTSE41/51/52 tsunami, VZSE40 notices, VYSE Nankai,
# WEPA60 international tsunami info). Volcano types (VFVO*, VFSV*) are skipped.
JMA_KEEP = re.compile(r"_(VXSE\d\d|VTSE\d\d|VZSE\d\d|VYSE\d\d|WEPA\d\d)_")
JMA_BOSAI_QUAKE_LIST = "https://www.jma.go.jp/bosai/quake/data/list.json"
JMA_BOSAI_QUAKE_BASE = "https://www.jma.go.jp/bosai/quake/data/"
JMA_BOSAI_TSUNAMI_LIST = "https://www.jma.go.jp/bosai/tsunami/data/list.json"
JMA_BOSAI_TSUNAMI_BASE = "https://www.jma.go.jp/bosai/tsunami/data/"
TSUNAMIGOV_FEEDS = [
    ("PHEBAtom", "https://www.tsunami.gov/events/xml/PHEBAtom.xml"),  # PTWC
    ("PAAQAtom", "https://www.tsunami.gov/events/xml/PAAQAtom.xml"),  # NTWC
]
# api.weather.gov lists exactly three tsunami alert event types (checked via /alerts/types on 2026-12-17);
# "Tsunami Information Statement" is not a CAP alert type there, so statements come via NWS products (TIB) below.
NWS_ALERT_EVENTS = ["Tsunami Warning", "Tsunami Advisory", "Tsunami Watch"]
NWS_ALERTS_URL = "https://api.weather.gov/alerts/active?event="
NWS_PRODUCT_TYPES = ["TSU", "TIB"]  # Tsunami Watch/Warning, Tsunami Bulletin (both NTWC PAAQ and PTWC PHEB)
USGS_FEEDS = [
    ("4.5_day", "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/4.5_day.geojson"),
    ("significant_week", "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/significant_week.geojson"),
]
BMKG_FEEDS = [
    ("autogempa", "https://data.bmkg.go.id/DataMKG/TEWS/autogempa.json"),
    ("gempaterkini", "https://data.bmkg.go.id/DataMKG/TEWS/gempaterkini.json"),
]
IOC_STATIONLIST = "https://www.ioc-sealevelmonitoring.org/service.php?query=stationlist&showall=all"
NDBC_ACTIVE = "https://www.ndbc.noaa.gov/activestations.xml"

SEEN_DAYS = 40  # keep seen-document / hash entries this long (bosai quake list spans about a month)
MAX_FAILS = 3  # give up on a linked document after this many failed cycles


@dataclass
class Ctx:
    store: Store
    fetcher: Fetcher
    now: datetime
    deadline: float  # epoch seconds; doc fetching stops after this
    max_docs: int = 100
    log: Callable[[str], None] = print
    clock: Callable[[], float] = time.time


@dataclass
class Item:
    url: str
    name: str
    meta: dict = field(default_factory=dict)
    headers: dict = field(default_factory=dict)


# --------------------------------------------------------------------------------------------------------------------
# normalizers: map a raw body to the bytes whose hash decides "changed"
_ENTRY = re.compile(rb"<entry\b.*?</entry>", re.DOTALL)
_LINK_HREF = re.compile(rb"""<link\b[^>]*?href=["']([^"']+)["'][^>]*>""", re.DOTALL)
_TAG = {t: re.compile(rb"<" + t + rb"\b[^>]*>(.*?)</" + t + rb">", re.DOTALL) for t in (b"title", b"updated", b"id")}


def atom_entries(body: bytes, keep: re.Pattern | None = None) -> list[dict]:
    out = []
    for m in _ENTRY.finditer(body):
        e = m.group(0)
        links = [h.decode("utf-8", "replace") for h in _LINK_HREF.findall(e)]
        links += [h.decode("utf-8", "replace") for h in re.findall(rb"""<a\b[^>]*href=["']([^"']+)["']""", e)]
        rec = {"raw": e, "links": links}
        for t, rx in _TAG.items():
            mm = rx.search(e)
            rec[t.decode()] = mm.group(1).decode("utf-8", "replace").strip() if mm else None
        if keep is not None and not any(keep.search(u) for u in links):
            continue
        out.append(rec)
    return out


def norm_atom(keep: re.Pattern | None = None) -> Callable[[bytes], bytes]:
    def f(body: bytes) -> bytes:
        return b"\n".join(e["raw"] for e in atom_entries(body, keep))

    return f


def canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def norm_nws_alerts(body: bytes) -> bytes:
    d = json.loads(body)
    feats = sorted(d.get("features", []), key=lambda f: str(f.get("id")))
    return canon(feats)


USGS_KEEP = ("mag", "magType", "time", "place", "status", "tsunami", "alert", "net", "code", "ids", "types", "title")


def norm_usgs(body: bytes) -> bytes:
    d = json.loads(body)
    rows = []
    for f in d.get("features", []):
        p = f.get("properties") or {}
        rows.append([f.get("id"), {k: p.get(k) for k in USGS_KEEP}, (f.get("geometry") or {}).get("coordinates")])
    rows.sort(key=lambda r: str(r[0]))
    return canon(rows)


def norm_json(body: bytes) -> bytes:
    return canon(json.loads(body))


def norm_ndbc_active(body: bytes) -> bytes:
    return re.sub(rb'\screated="[^"]*"', b"", body, count=1)


def is_json(body: bytes) -> bool:
    try:
        json.loads(body)
        return True
    except ValueError:
        return False


def is_xml(body: bytes) -> bool:
    head = body.lstrip()[:400].lower()
    return head.startswith((b"<?xml", b"<feed", b"<stations", b"<alert", b"<report"))


def is_text(body: bytes) -> bool:
    head = body.lstrip()[:400].lower()
    return len(body) > 0 and not head.startswith(b"<!doctype html") and not head.startswith(b"<html")


# --------------------------------------------------------------------------------------------------------------------
# generic feed + linked-document helpers
def stamp(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%H%M%SZ")


def poll_feed(
    ctx: Ctx,
    *,
    source: str,
    url: str,
    fname: str,
    validate: Callable[[bytes], bool],
    norm: Callable[[bytes], bytes],
    snapshot: bool = True,
    headers: dict | None = None,
    conditional: bool = True,
) -> tuple[dict, Response | None]:
    """Fetch a feed; store a snapshot when the normalized content changed. Returns (report, response-if-ok)."""
    feeds = ctx.store.section("feeds")
    st = feeds.setdefault(url, {})
    hdrs = dict(headers or {})
    if conditional and not st.get("pending"):
        if st.get("etag"):
            hdrs["If-None-Match"] = st["etag"]
        if st.get("lm"):
            hdrs["If-Modified-Since"] = st["lm"]
    r = ctx.fetcher.get(url, hdrs)
    rep = {"url": url, "http": r.status, "ms": int(r.elapsed_s * 1000), "bytes": len(r.body)}
    if r.status == 304:
        st["t_ok"] = iso(ctx.now)
        rep["status"] = "unchanged-304"
        return rep, None
    if not r.ok:
        rep.update(status="error", error=r.error)
        return rep, None
    if not validate(r.body):
        rep.update(status="invalid", error="body failed validation", head=r.body[:120].decode("utf-8", "replace"))
        return rep, None
    st["t_ok"] = iso(ctx.now)
    st["etag"] = r.headers.get("etag")
    st["lm"] = r.headers.get("last-modified")
    try:
        nh = sha256(norm(r.body))
    except Exception as e:  # noqa: BLE001
        rep.update(status="invalid", error=f"normalize failed: {e}")
        return rep, None
    if nh == st.get("norm"):
        rep["status"] = "unchanged"
        return rep, r
    st["norm"] = nh
    st["t_changed"] = iso(ctx.now)
    if snapshot:
        row = ctx.store.put(
            source,
            f"{stamp(ctx.now)}_{fname}",
            r.body,
            ctx.now,
            url,
            kind="feed",
            meta={"http_last_modified": r.headers.get("last-modified")} if r.headers.get("last-modified") else None,
        )
        rep.update(status="stored", path=row["path"])
    else:
        rep["status"] = "changed-not-stored"
    return rep, r


def fetch_docs(
    ctx: Ctx,
    source: str,
    items: list[Item],
    *,
    validate: Callable[[bytes], bool],
    cap: int,
    feed_url: str | None = None,
) -> dict:
    docs = ctx.store.section("docs")
    hashes = ctx.store.section("hashes")
    fails = ctx.store.section("fails")
    todo = [it for it in items if it.url not in docs]
    rep = {"listed": len(items), "new": len(todo), "stored": 0, "dup": 0, "failed": 0, "deferred": 0}
    for i, it in enumerate(todo):
        if i >= cap or ctx.clock() > ctx.deadline:
            rep["deferred"] = len(todo) - i
            break
        r = ctx.fetcher.get(it.url, it.headers)
        if r.ok and validate(r.body):
            h = sha256(r.body)
            meta = dict(it.meta)
            if r.headers.get("last-modified"):
                meta["http_last_modified"] = r.headers["last-modified"]
            got = utcnow()
            if h in hashes:  # same bytes already stored under another URL: index the URL, do not store twice
                prev = hashes[h]
                ctx.store.append_index(
                    {
                        "fetched_utc": iso(got),
                        "source": source,
                        "url": it.url,
                        "path": prev["p"],
                        "sha256": prev.get("s"),
                        "bytes": prev.get("b"),
                        "raw_sha256": h,
                        "raw_bytes": len(r.body),
                        "kind": "dup",
                        "job": ctx.store.job,
                        "meta": meta or None,
                    },
                    got,
                )
                docs[it.url] = {"t": iso(ctx.now), "st": "dup"}
                rep["dup"] += 1
            else:
                row = ctx.store.put(source, it.name, r.body, got, it.url, meta=meta or None)
                hashes[h] = {"t": iso(ctx.now), "p": row["path"], "s": row["sha256"], "b": row["bytes"]}
                docs[it.url] = {"t": iso(ctx.now), "st": "ok"}
                rep["stored"] += 1
            fails.pop(it.url, None)
        else:
            n = fails.get(it.url, 0) + 1
            fails[it.url] = n
            rep["failed"] += 1
            rep.setdefault("errors", []).append({"url": it.url, "http": r.status, "error": r.error or "invalid"})
            if n >= MAX_FAILS or r.status in (403, 404, 410):
                docs[it.url] = {"t": iso(ctx.now), "st": f"gave-up:{r.status}"}
                fails.pop(it.url, None)
    if feed_url:
        pending = rep["deferred"] > 0 or any(it.url in fails for it in todo)
        ctx.store.section("feeds").setdefault(feed_url, {})["pending"] = pending
    if "errors" in rep:
        rep["errors"] = rep["errors"][:5]
    return rep


# --------------------------------------------------------------------------------------------------------------------
# sources
def src_jma_xml(ctx: Ctx) -> dict:
    out: dict = {}
    for name, url, snap in JMA_XML_FEEDS:
        rep, r = poll_feed(
            ctx,
            source="jma_xml_feed",
            url=url,
            fname=f"{name}.xml",
            validate=is_xml,
            norm=norm_atom(JMA_KEEP),
            snapshot=snap,
        )
        if r is not None:
            items = []
            for e in atom_entries(r.body, JMA_KEEP):
                for u in e["links"]:
                    if JMA_KEEP.search(u) and u.startswith("https://www.data.jma.go.jp/"):
                        items.append(
                            Item(
                                u,
                                u.rsplit("/", 1)[-1],
                                {"feed": name, "feed_updated": e["updated"], "title": e["title"]},
                            )
                        )
            seen = set()
            items = [it for it in items if not (it.url in seen or seen.add(it.url))]
            rep["docs"] = fetch_docs(ctx, "jma_xml", items, validate=is_xml, cap=ctx.max_docs, feed_url=url)
        out[name] = rep
    return out


def _bosai(ctx: Ctx, *, kind: str, list_url: str, base: str, snapshot: bool, max_age_days: float) -> dict:
    rep, r = poll_feed(
        ctx,
        source=f"jma_bosai_{kind}",
        url=list_url,
        fname="list.json",
        validate=is_json,
        norm=norm_json,
        snapshot=snapshot,
    )
    if r is None:
        return rep
    cutoff = ctx.now - timedelta(days=max_age_days)
    items = []
    for e in json.loads(r.body):
        js = e.get("json") if isinstance(e, dict) else None
        if not js or "/" in js or ".." in js:
            continue
        try:
            rdt = datetime.fromisoformat(e.get("rdt"))
            if rdt.tzinfo is None:
                rdt = None  # cannot compare a naive time safely: keep the entry
        except (TypeError, ValueError):
            rdt = None
        if rdt is not None and rdt < cutoff:
            continue
        meta = {
            k: e.get(k)
            for k in ("ctt", "eid", "rdt", "ttl", "ift", "at", "anm", "mag", "maxi", "en_ttl")
            if e.get(k) is not None
        }
        items.append(Item(base + js, js, meta))
    items.sort(key=lambda it: it.meta.get("ctt", ""), reverse=True)  # newest first
    rep["docs"] = fetch_docs(ctx, f"jma_bosai_{kind}", items, validate=is_json, cap=ctx.max_docs, feed_url=list_url)
    return rep


def src_jma_bosai(ctx: Ctx) -> dict:
    return {
        # the quake list spans ~1 month and changes with every felt quake: used for discovery, not snapshotted
        "quake": _bosai(
            ctx, kind="quake", list_url=JMA_BOSAI_QUAKE_LIST, base=JMA_BOSAI_QUAKE_BASE, snapshot=False, max_age_days=7
        ),
        "tsunami": _bosai(
            ctx,
            kind="tsunami",
            list_url=JMA_BOSAI_TSUNAMI_LIST,
            base=JMA_BOSAI_TSUNAMI_BASE,
            snapshot=True,
            max_age_days=SEEN_DAYS,
        ),
    }


def _tsunamigov_name(url: str) -> str:
    # https://www.tsunami.gov/events/PHEB/2026/11/30/26334002/1/WEGM42/WEGM42.txt -> PHEB_2026_11_30_26334002_1_WEGM42_WEGM42.txt
    tail = url.split("/events/", 1)[-1]
    return tail.replace("/", "_")


def src_tsunamigov(ctx: Ctx) -> dict:
    out: dict = {}
    for name, url in TSUNAMIGOV_FEEDS:
        rep, r = poll_feed(
            ctx, source="tsunamigov", url=url, fname=f"{name}.xml", validate=is_xml, norm=norm_atom(None)
        )
        if r is not None:
            items, seen = [], set()
            for e in atom_entries(r.body):
                for u in e["links"]:
                    u = u.strip()
                    if not u.startswith("https://www.tsunami.gov/events/") or u in seen:
                        continue
                    if u.endswith(".txt") or u.lower().endswith("cap.xml"):
                        seen.add(u)
                        items.append(
                            Item(
                                u,
                                _tsunamigov_name(u),
                                {"feed": name, "entry_updated": e["updated"], "entry_title": e["title"]},
                            )
                        )
            rep["docs"] = fetch_docs(ctx, "tsunamigov", items, validate=is_text, cap=ctx.max_docs, feed_url=url)
        out[name] = rep
    return out


def src_nws_alerts(ctx: Ctx) -> dict:
    url = NWS_ALERTS_URL + ",".join(e.replace(" ", "%20") for e in NWS_ALERT_EVENTS)
    rep, r = poll_feed(
        ctx,
        source="nws_alerts",
        url=url,
        fname="alerts_tsunami.json",
        validate=is_json,
        norm=norm_nws_alerts,
        headers={"Accept": "application/geo+json"},
        conditional=False,
    )
    if r is not None:
        rep["n_alerts"] = len(json.loads(r.body).get("features", []))
    return rep


def src_nws_products(ctx: Ctx) -> dict:
    out: dict = {}
    for code in NWS_PRODUCT_TYPES:
        url = f"https://api.weather.gov/products/types/{code}"
        rep, r = poll_feed(
            ctx,
            source="nws_products",
            url=url,
            fname=f"list_{code}.json",
            validate=is_json,
            norm=norm_json,
            snapshot=False,
            headers={"Accept": "application/ld+json"},
            conditional=False,
        )
        if r is not None:
            items = []
            for p in json.loads(r.body).get("@graph", []):
                pid = str(p.get("id", ""))
                if not re.fullmatch(r"[0-9a-fA-F-]{8,64}", pid):
                    continue
                t = (p.get("issuanceTime") or "").replace("-", "").replace(":", "").replace("+0000", "Z")
                name = f"{t[:15]}Z_{p.get('issuingOffice')}_{p.get('wmoCollectiveId')}_{code}_{pid}.json"
                items.append(
                    Item(
                        f"https://api.weather.gov/products/{pid}",
                        name,
                        {k: p.get(k) for k in ("issuanceTime", "issuingOffice", "wmoCollectiveId", "productCode")},
                        {"Accept": "application/ld+json"},
                    )
                )
            rep["docs"] = fetch_docs(ctx, "nws_products", items, validate=is_json, cap=ctx.max_docs, feed_url=url)
        out[code] = rep
    return out


def src_usgs(ctx: Ctx) -> dict:
    out = {}
    for name, url in USGS_FEEDS:
        rep, r = poll_feed(
            ctx, source="usgs", url=url, fname=f"{name}.geojson", validate=is_json, norm=norm_usgs, conditional=False
        )
        if r is not None:
            rep["n_events"] = len(json.loads(r.body).get("features", []))
        out[name] = rep
    return out


def src_bmkg(ctx: Ctx) -> dict:
    out = {}
    for name, url in BMKG_FEEDS:
        out[name], _ = poll_feed(ctx, source="bmkg", url=url, fname=f"{name}.json", validate=is_json, norm=norm_json)
    return out


IOC_VOLATILE = {
    "lasttime",
    "lastupdate",
    "lastvalue",
    "first",
    "last",
    "updatedata",
    "timestampdata",
    "timestampupdate",
    "observations",
    "statday",
    "status",
    "status_description",
}


def ioc_latency_csv(rows: list[dict]) -> bytes:
    """code,sensor,lasttime,lastupdate,latency_s (times compact UTC 'YYYYmmddTHHMMSSZ')."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["code", "sensor", "lasttime", "lastupdate", "latency_s"])

    def p(s):
        try:
            return datetime.strptime(s[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC)
        except (TypeError, ValueError):
            return None

    out = []
    for r in rows:
        lt, lu = p(r.get("lasttime")), p(r.get("lastupdate"))
        lat = int((lu - lt).total_seconds()) if lt and lu else ""
        out.append(
            [
                r.get("Code"),
                r.get("sensor"),
                lt.strftime("%Y%m%dT%H%M%SZ") if lt else "",
                lu.strftime("%Y%m%dT%H%M%SZ") if lu else "",
                lat,
            ]
        )
    out.sort(key=lambda x: (str(x[0]), str(x[1])))
    w.writerows(out)
    return buf.getvalue().encode()


def src_ioc_stationlist(ctx: Ctx) -> dict:
    url = IOC_STATIONLIST
    r = ctx.fetcher.get(url, timeout=90)
    rep = {"url": url, "http": r.status, "ms": int(r.elapsed_s * 1000), "bytes": len(r.body)}
    if not r.ok or not is_json(r.body):
        rep.update(status="error", error=r.error or "invalid json")
        return rep
    rows = json.loads(r.body)
    if not isinstance(rows, list):
        rep.update(status="invalid", error="not a list")
        return rep
    st = ctx.store.section("feeds").setdefault(url, {})
    st["t_ok"] = iso(ctx.now)
    lat = ioc_latency_csv(rows)
    rep["n_stations"] = len(rows)
    lh = sha256(lat)
    if lh != st.get("lat_hash"):
        row = ctx.store.put(
            "ioc_stationlist",
            f"{stamp(ctx.now)}_latency.csv",
            lat,
            ctx.now,
            url,
            kind="feed",
            meta={"derived": "code,sensor,lasttime,lastupdate,latency_s from stationlist"},
        )
        st["lat_hash"] = lh
        rep["latency_path"] = row["path"]
    static = canon(
        sorted(
            ({k: v for k, v in x.items() if k not in IOC_VOLATILE} for x in rows if isinstance(x, dict)),
            key=lambda x: (str(x.get("Code")), str(x.get("sensor"))),
        )
    )
    sh = sha256(static)
    if sh != st.get("static_hash"):
        row = ctx.store.put("ioc_stationlist", f"{stamp(ctx.now)}_stationlist.json", r.body, ctx.now, url, kind="feed")
        st["static_hash"] = sh
        rep["stationlist_path"] = row["path"]
    rep["status"] = "stored" if ("latency_path" in rep or "stationlist_path" in rep) else "unchanged"
    return rep


def src_ndbc_active(ctx: Ctx) -> dict:
    rep, r = poll_feed(
        ctx,
        source="ndbc_activestations",
        url=NDBC_ACTIVE,
        fname="activestations.xml",
        validate=is_xml,
        norm=norm_ndbc_active,
    )
    if r is not None:
        rep["n_dart"] = len(dart_ids_from_active(r.body))
    return rep


def dart_ids_from_active(body: bytes) -> list[str]:
    ids = []
    for m in re.finditer(rb"<station\b([^>]*)/?>", body):
        attrs = {k.decode(): v.decode("utf-8", "replace") for k, v in re.findall(rb'(\w+)="([^"]*)"', m.group(1))}
        if attrs.get("type") == "dart" and re.fullmatch(r"[A-Za-z0-9]{3,10}", attrs.get("id", "")):
            ids.append(attrs["id"])
    return sorted(set(ids))


@dataclass
class Source:
    name: str
    run: Callable[[Ctx], dict]
    every_s: float = 0.0  # minimum seconds between successful runs (0: every cycle)


FAST_SOURCES = [
    Source("jma_xml", src_jma_xml),
    Source("jma_bosai", src_jma_bosai),
    Source("tsunamigov", src_tsunamigov),
    Source("nws_alerts", src_nws_alerts),
    Source("nws_products", src_nws_products),
    Source("usgs", src_usgs),
    Source("bmkg", src_bmkg),
    Source("ioc_stationlist", src_ioc_stationlist, every_s=55 * 60),
    Source("ndbc_activestations", src_ndbc_active, every_s=23.5 * 3600),
]


def _any_error(rep) -> bool:
    if isinstance(rep, dict):
        if rep.get("status") in ("error", "invalid", "crashed"):
            return True
        return any(_any_error(v) for v in rep.values() if isinstance(v, dict))
    return False


def run_fast(
    store: Store,
    fetcher: Fetcher,
    *,
    only: list[str] | None = None,
    max_docs: int = 100,
    budget_s: float = 420.0,
    force: bool = False,
    log: Callable[[str], None] = print,
) -> dict:
    now = utcnow()
    t0 = time.time()
    ctx = Ctx(store, fetcher, now, t0 + budget_s, max_docs, log)
    last_ok = store.section("last_ok")
    report: dict = {}
    for s in FAST_SOURCES:
        if only and s.name not in only:
            continue
        prev = parse_iso(last_ok.get(s.name))
        if not force and s.every_s and prev and (now - prev).total_seconds() < s.every_s:
            report[s.name] = {"status": "not-due", "last_ok": last_ok.get(s.name)}
            log(f"[fast] {s.name}: not due (last ok {last_ok.get(s.name)})")
            continue
        ts = time.time()
        try:
            rep = s.run(ctx)
        except Exception as e:  # noqa: BLE001 (a failing source must not stop the others)
            rep = {
                "status": "crashed",
                "error": f"{type(e).__name__}: {e}",
                "trace": traceback.format_exc(limit=3)[-600:],
            }
        if not _any_error(rep):
            last_ok[s.name] = iso(now)
        rep["_s"] = round(time.time() - ts, 2)
        report[s.name] = rep
        log(f"[fast] {s.name}: {json.dumps(_brief(rep), ensure_ascii=False)}")
    store.prune_seen(now, SEEN_DAYS)
    run_row = {
        "job": "fast",
        "started_utc": iso(now),
        "elapsed_s": round(time.time() - t0, 1),
        "requests": fetcher.n_requests,
        "bytes_in": fetcher.n_bytes,
        "sources": _brief_all(report),
    }
    store.append_run(run_row, now)
    store.save_state()
    return report


def _brief(rep):
    if not isinstance(rep, dict):
        return rep
    keep = (
        "status",
        "http",
        "error",
        "path",
        "n_alerts",
        "n_events",
        "n_stations",
        "n_dart",
        "latency_path",
        "stationlist_path",
        "listed",
        "new",
        "stored",
        "dup",
        "failed",
        "deferred",
        "last_ok",
    )
    out = {k: v for k, v in rep.items() if k in keep}
    for k, v in rep.items():
        if isinstance(v, dict) and k not in ("errors",):
            out[k] = _brief(v)
    return out


def _brief_all(report: dict) -> dict:
    return {k: _brief(v) for k, v in report.items()}
