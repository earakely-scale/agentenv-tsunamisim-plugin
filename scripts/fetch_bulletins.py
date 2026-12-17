#!/usr/bin/env python3
"""Fetch PTWC and NTWC tsunami products from the Iowa Environmental Mesonet (IEM) AFOS archive.

For each V1 event, for each issuing office (PHEB = PTWC, PAAQ = NTWC) and each UTC date that overlaps the window
[origin - 10 min, origin + 30 h], this lists the archive with
  https://mesonet.agron.iastate.edu/api/1/nws/afos/list.json?cccc=<CCCC>&date=YYYY-MM-DD
keeps tsunami products (PIL starting TSU or TIB) entered inside the window, and downloads each text with
  https://mesonet.agron.iastate.edu/api/1/nwstext/<product_id>
Raw responses are cached under raw/events/iem/ (git-ignored). Then:

- products are de-duplicated on (WMO header, issue time, text hash);
- products about a different earthquake (their stated origin time is more than 10 min from the event's) are dropped;
- NTWC products go to data/v1/events/<event_id>/bulletins.json (center "NTWC"), for the agent, with every sentence
  that states one of PTWC's own product decisions replaced by a marker (tsunamisim_core.bulletins.redact_ptwc_actions);
- PTWC products never go to bulletins.json; they are parsed into data/v1/events/<event_id>/operator_raw.json
  (reference R5), see tsunamisim_core.bulletins.parse_ptwc_product.

JMA has no public archive of its tsunami bulletins for these dates; that gap is recorded in docs/data-events.md.

Usage: python scripts/fetch_bulletins.py [--refresh] [--offline] [--event EVENT_ID ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsunamisim_core import bulletins as B

DATA = ROOT / "data" / "v1"
RAW = ROOT / "raw" / "events" / "iem"
UA = "TsunamiSimEnv-build/0.1 (+https://github.com/earakely-scale/agentenv-tsunamisim-plugin)"
LIST_URL = "https://mesonet.agron.iastate.edu/api/1/nws/afos/list.json?cccc={cccc}&date={date}"
TEXT_URL = "https://mesonet.agron.iastate.edu/api/1/nwstext/{pid}"
OFFICES = {"PHEB": "PTWC", "PAAQ": "NTWC"}
WINDOW_BEFORE_S = 10 * 60
WINDOW_AFTER_S = 30 * 3600
ORIGIN_MATCH_S = 10 * 60
LICENCE = "Public domain (US NWS products; archive: Iowa Environmental Mesonet)"


def http_get(url: str, tries: int = 5, timeout: float = 60.0) -> bytes:
    delay = 2.0
    last: Exception | None = None
    for _ in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code in (400, 404, 422):
                raise
            time.sleep(delay)
            delay *= 2
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last = exc
            time.sleep(delay)
            delay *= 2
    raise RuntimeError(f"GET failed after {tries} tries: {url}: {last}")


def parse_iso(s: str) -> float:
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC).timestamp()


def iso(t: float) -> str:
    return datetime.fromtimestamp(t, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def dates_between(t0: float, t1: float) -> list[str]:
    d = datetime.fromtimestamp(t0, tz=UTC).date()
    end = datetime.fromtimestamp(t1, tz=UTC).date()
    out = []
    while d <= end:
        out.append(d.isoformat())
        d += timedelta(days=1)
    return out


def cached(path: Path, url: str, refresh: bool, offline: bool) -> bytes | None:
    if path.exists() and not refresh:
        return path.read_bytes()
    if offline:
        return None
    data = http_get(url)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    time.sleep(0.25)
    return data


def list_products(cccc: str, date: str, refresh: bool, offline: bool) -> list[dict]:
    path = RAW / "list" / f"{cccc}_{date}.json"
    data = cached(path, LIST_URL.format(cccc=cccc, date=date), refresh, offline)
    if data is None:
        return []
    doc = json.loads(data)
    return list(doc.get("data") or [])


def fetch_text(pid: str, refresh: bool, offline: bool) -> str | None:
    path = RAW / "text" / f"{pid}.txt"
    data = cached(path, TEXT_URL.format(pid=pid), refresh, offline)
    return None if data is None else data.decode("utf-8", errors="replace")


def is_tsunami_pil(pil: str) -> bool:
    return pil.startswith(("TSU", "TIB"))


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n")


def manifest_row(path: Path, source: str, source_url: str, licence: str) -> dict:
    return {
        "path": str(path.relative_to(ROOT)),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
        "source": source,
        "source_url": source_url,
        "licence": licence,
        "nc": False,
    }


def update_manifest(rows: list[dict]) -> None:
    mpath = DATA / "manifest.d" / "events.json"
    existing = json.loads(mpath.read_text()) if mpath.exists() else []
    by_path = {r["path"]: r for r in existing}
    for r in rows:
        by_path[r["path"]] = r
    write_json(mpath, sorted(by_path.values(), key=lambda r: r["path"]))


# PTWC products kept for the operator reference: Hawaii, PTWS (Pacific-wide), Guam/CNMI, American Samoa.
# Caribbean/Atlantic products PTWC also issues (TIBCAR, TIBCAX, TIBSP1, TSUCAX, ...) are not Pacific and are skipped.
PTWC_SUFFIXES = ("HWX", "PAC", "GUM", "PPG")
# NTWC products shown to the agent: the primary English products for Alaska / BC / US West Coast.
# TSUAK1 (WEAK51) is the public duplicate of TSUWCA, TSUSPN/TIBSPN are Spanish duplicates, TSUAT1/TSUATE/TIBATE/TIBSPA
# are Atlantic products. TIBAK1 (WEAK53) is used for information statements only when no TIBWCA (WEPA43) was issued
# within 3 minutes (NTWC stopped issuing TIBWCA after 2012).
NTWC_PRIMARY = ("TSUWCA", "TIBWCA")
NTWC_INFO_FALLBACK = "TIBAK1"


def _etns(prod_body: str, office: str) -> set[str]:
    return {f"{office}.{v['phen']}.{v['sig']}.{v['etn']}" for v in B.vtec(prod_body) if v["office"] == office}


def process_event(ev: dict, refresh: bool, offline: bool, pool: ThreadPoolExecutor) -> dict:
    origin = parse_iso(ev["origin_utc"])
    t0, t1 = origin - WINDOW_BEFORE_S, origin + WINDOW_AFTER_S
    listed: list[dict] = []
    for cccc in OFFICES:
        for date in dates_between(t0, t1):
            for row in list_products(cccc, date, refresh, offline):
                pil = str(row.get("pil", "")).strip()
                if not is_tsunami_pil(pil):
                    continue
                t = parse_iso(row["entered"].replace(".000", ""))
                if t0 <= t <= t1:
                    listed.append({**row, "_cccc": cccc, "_t": t})
    # IEM can list the same product_id more than once (count > 1); fetch each id once.
    pids = sorted({r["product_id"] for r in listed})
    texts = dict(zip(pids, pool.map(lambda p: fetch_text(p, refresh, offline), pids)))

    stats = {"listed": len(listed), "unique_ids": len(pids), "dupes": 0, "other_quake": 0, "no_origin": 0,
             "missing_text": 0, "not_used_pil": {}, "by_pil": {}, "ptwc_sentences_removed": 0}
    # Pass 1: split, de-duplicate, read issue time, stated origin and VTEC event numbers.
    seen: set[tuple] = set()
    items = []
    for r in sorted(listed, key=lambda r: (r["_t"], r["product_id"])):
        raw_text = texts.get(r["product_id"])
        if raw_text is None:
            stats["missing_text"] += 1
            continue
        for prod in B.split_afos(raw_text):
            key = (prod["wmo"], prod["wmo_time"] or r["entered"], hashlib.sha256(prod["body"].encode()).hexdigest())
            if key in seen:
                stats["dupes"] += 1
                continue
            seen.add(key)
            items.append({
                "row": r, "prod": prod, "pil": prod["pil"] or r["pil"], "office": r["_cccc"],
                "issued": B.issue_time_from(prod, r["_t"]),
                "origin": B.stated_origin(prod["body"], ref_epoch=origin),
                "etns": _etns(prod["body"], r["_cccc"]),
            })
    other_etns: set[str] = set()
    match_etns: set[str] = set()
    for it in items:
        if it["origin"] is None:
            continue
        (other_etns if abs(it["origin"] - origin) > ORIGIN_MATCH_S else match_etns).update(it["etns"])

    # Pass 2: keep the event's products.
    ptwc_products, ntwc_all, skipped = [], [], []
    for it in items:
        r, prod, pil = it["row"], it["prod"], it["pil"]
        reason = None
        if it["origin"] is not None and abs(it["origin"] - origin) > ORIGIN_MATCH_S:
            reason = f"stated origin {iso(it['origin'])} is not the event origin"
        elif it["origin"] is None and it["etns"] and (it["etns"] & other_etns) and not (it["etns"] & match_etns):
            reason = "no stated origin; VTEC event number belongs to another earthquake"
        if reason:
            stats["other_quake"] += 1
            skipped.append({"product_id": r["product_id"], "issued_utc": iso(it["issued"]), "pil": pil,
                            "reason": reason})
            continue
        if it["office"] == "PHEB":
            if not pil.endswith(PTWC_SUFFIXES):
                stats["not_used_pil"][pil] = stats["not_used_pil"].get(pil, 0) + 1
                continue
            stats["by_pil"][pil] = stats["by_pil"].get(pil, 0) + 1
            stats["no_origin"] += it["origin"] is None
            parsed = B.parse_ptwc_product(prod["body"], pil=pil, wmo=prod["wmo"])
            parsed["issued_utc"] = iso(it["issued"])
            parsed["product_id"] = r["product_id"]
            parsed["origin_stated"] = it["origin"] is not None
            ptwc_products.append(parsed)
        else:
            ntwc_all.append(it)
    # NTWC selection
    tibwca_times = [it["issued"] for it in ntwc_all if it["pil"] == "TIBWCA"]
    ntwc_bulletins = []
    for it in ntwc_all:
        pil = it["pil"]
        use = pil in NTWC_PRIMARY or (
            pil == NTWC_INFO_FALLBACK and not any(abs(it["issued"] - t) <= 180 for t in tibwca_times))
        if not use:
            stats["not_used_pil"][pil] = stats["not_used_pil"].get(pil, 0) + 1
            continue
        stats["by_pil"][pil] = stats["by_pil"].get(pil, 0) + 1
        stats["no_origin"] += it["origin"] is None
        # The agent plays PTWC: sentences stating PTWC's own product decisions are replaced by a marker.
        body, n_red = B.redact_ptwc_actions(it["prod"]["body"])
        stats["ptwc_sentences_removed"] += n_red
        ntwc_bulletins.append({
            "issued_utc": iso(it["issued"]),
            "center": "NTWC",
            "pil": pil,
            "wmo": it["prod"]["wmo"],
            "product_id": it["row"]["product_id"],
            "message_number": B.message_number(body),
            "headline": B.headline(body),
            "text": body,
        })
    order = lambda x: (x["issued_utc"], x["pil"], x["product_id"])
    ntwc_bulletins.sort(key=order)
    ptwc_products.sort(key=order)
    B.apply_threat_passed(ptwc_products)
    stats["ntwc_listed_all"] = len(ntwc_all)
    return {"ptwc": ptwc_products, "ntwc": ntwc_bulletins, "skipped": skipped, "stats": stats}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--offline", action="store_true", help="use cached raw files only")
    ap.add_argument("--event", nargs="*")
    args = ap.parse_args(argv)
    events = json.loads((DATA / "events.json").read_text())
    if args.event:
        events = [e for e in events if e["event_id"] in set(args.event)]
    mrows: list[dict] = []
    summary = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for ev in events:
            eid = ev["event_id"]
            try:
                res = process_event(ev, args.refresh, args.offline, pool)
            except Exception as exc:  # noqa: BLE001
                print(f"[bulletins] {eid}: FAILED {exc}", file=sys.stderr)
                summary[eid] = {"error": str(exc)}
                continue
            edir = DATA / "events" / eid
            src_url = LIST_URL.format(cccc="PHEB|PAAQ", date="<dates>")
            bpath = edir / "bulletins.json"
            write_json(bpath, res["ntwc"])
            mrows.append(manifest_row(bpath, "NWS NTWC products via IEM AFOS archive", src_url, LICENCE))
            opath = edir / "operator_raw.json"
            write_json(opath, {"event_id": eid, "source": "NWS PTWC products via IEM AFOS archive",
                               "products": res["ptwc"], "skipped_other_quake": res["skipped"]})
            mrows.append(manifest_row(opath, "NWS PTWC products via IEM AFOS archive", src_url, LICENCE))
            st = res["stats"]
            summary[eid] = {"ptwc": len(res["ptwc"]), "ntwc": len(res["ntwc"]), **st}
            print(f"[bulletins] {eid}: PTWC={len(res['ptwc'])} NTWC={len(res['ntwc'])} (of {st['ntwc_listed_all']})"
                  f" listed={st['listed']} dupes={st['dupes']} other_quake={st['other_quake']}"
                  f" no_origin={st['no_origin']} missing_text={st['missing_text']}"
                  f" ptwc_sentences_removed={st['ptwc_sentences_removed']} used={st['by_pil']}"
                  f" not_used={st['not_used_pil']}")
    write_json(RAW / "summary.json", summary)
    if mrows:
        update_manifest(mrows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
