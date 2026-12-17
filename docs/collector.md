# Forward collector: live warning products and sensor feeds

TsunamiSimEnv replays real events on their real timeline. For past events some of that timeline is gone: JMA keeps
only about 7 days of XML online, tsunami.gov's Atom feeds hold only the latest message, NWS keeps products for about a
week, and nobody archives *when* a DART sample first became public. The forward collector captures these products and
feeds as they appear, so future events come with complete timelines and so DART reporting delay can be measured.

Code: `collector/` (Python standard library only). Runs on: an always-on VM (`collector/vm/`, below), with
`.github/workflows/collect.yml` (GitHub Actions) for manual backfill. Data: the orphan branch **`collect`** of this
repository. The default branch never carries collected data.

## What runs when

| Job | Where and when | What it does |
|---|---|---|
| `fast` | VM, systemd timer every 10 min (`tsunamisim-fast.timer`) | one collection cycle over every source below (about 10 s when nothing changed) |
| `dart` | VM, continuously (`tsunamisim-dart.service`), in chunks that end 1 min before each 6-hour UTC boundary | polls every NDBC realtime2 DART file every 2 min, commits every 15 min |

Both jobs can also be run on Actions by hand: Actions → collect → Run workflow (`job`: fast or dart, `duration` for
dart, e.g. `20m`), for backfill or while the VM is down. On Actions each job has its own concurrency group
(`collect-fast`, `collect-dart`, `cancel-in-progress: false`). The VM and Actions can push at the same time: both use
`collector/commit.sh`, which rebases on concurrent pushes, and the day's index and run logs are `merge=union`.

## Collector VM

The VM (EC2 `t4g.nano`, Ubuntu 24.04, arm64, 8 GB disk, no inbound ports, maintained by the repository owner) is set
up entirely by `collector/vm/cloud-init.sh` as its user data:

- It creates a `collector` system user, generates an ed25519 deploy key on the machine (the private key never leaves
  it) and prints the public key. The repository owner adds it as a deploy key with write access ("collector VM"),
  which is the VM's only credential. GitHub's SSH host keys are pinned from `https://api.github.com/meta`.
- It clones `collector/` from `main` (sparse, over HTTPS) and installs the systemd units in `collector/vm/systemd/`.
  Each cycle and each DART chunk first updates that clone to the newest `main`, so collector changes reach the VM
  without logging in.
- `fast_cycle.sh` and `dart_chunk.sh` run the same commands as the Actions jobs, each from a fresh shallow, sparse
  checkout of `collect` (`checkout_store.sh`), deleted afterwards, so the disk never fills. Commits are by
  "TsunamiSimEnv collector (VM)" (`COLLECT_GIT_NAME` / `COLLECT_GIT_EMAIL` in `collector/vm/env.sh`).

`.github/workflows/collector-heartbeat.yml` checks every 6 hours that `collect` has had a commit within the last hour
(the fast job commits its run log every 10 min). If not, it opens an issue labelled `collector-down`, and it closes
that issue once commits resume. To look at the VM, use the cloud provider's session manager (there is no SSH):
`systemctl status tsunamisim-dart tsunamisim-fast.timer`, `journalctl -u tsunamisim-dart -n 100`,
`journalctl -u tsunamisim-fast -n 50`.

## Sources

"Stored when" says what makes a new copy. A feed is never stored twice unchanged: its *normalized* content is hashed
and compared with the last stored copy, where normalizing drops fields that change on every request (generation
times, feed ids). Linked documents are fetched once (seen-URL set) and stored once (content-hash set; a second URL
with the same bytes gets an index line of `kind: "dup"` pointing at the first file).

| Source dir | URL | Cadence | Stored when | Licence |
|---|---|---|---|---|
| `jma_xml_feed` | `https://www.data.jma.go.jp/developer/xml/feed/eqvol.xml` | 10 min | the set of earthquake/tsunami entries changed (feed header and volcano entries ignored) | JMA terms (below) |
| (discovery only) | `https://www.data.jma.go.jp/developer/xml/feed/eqvol_l.xml` | 10 min | never stored (235 KB, mostly volcano entries); used to find documents missed by the short feed | JMA |
| `jma_xml` | each linked document of type `VXSE*`, `VTSE*`, `VZSE*`, `VYSE*`, `WEPA*` (e.g. VXSE51/52/53, VTSE41/51/52) | when first listed | once per URL; the feed entry's `updated` and `title` go in the index `meta` | JMA |
| (discovery only) | `https://www.jma.go.jp/bosai/quake/data/list.json` | 10 min | never stored (spans about a month, changes with every felt quake) | JMA |
| `jma_bosai_quake` | each linked JSON (`.../bosai/quake/data/<json>`) reported in the last 7 days | when first listed | once per URL; the list entry (`ctt`, `eid`, `rdt`, `ttl`, `at`, `anm`, `mag`, `maxi`) goes in `meta` | JMA |
| `jma_bosai_tsunami` | `https://www.jma.go.jp/bosai/tsunami/data/list.json` and each linked JSON | 10 min | list: on change; documents: once | JMA |
| `tsunamigov` | `https://www.tsunami.gov/events/xml/PHEBAtom.xml` (PTWC), `.../PAAQAtom.xml` (NTWC) | 10 min | feed: when its entries changed; linked CAP (`*CAP.xml`) and bulletin text (`*.txt`): once | US Government work, public domain |
| `nws_alerts` | `https://api.weather.gov/alerts/active?event=Tsunami%20Warning,Tsunami%20Advisory,Tsunami%20Watch` | 10 min | the set of active alerts changed (top-level `updated` ignored) | US Government work, public domain |
| `nws_products` | `https://api.weather.gov/products/types/TSU` and `/TIB`, then each `/products/<id>` | 10 min | each product once (lists not stored) | US Government work, public domain |
| `usgs` | `https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/4.5_day.geojson` and `significant_week.geojson` | 10 min | any event's id, time, location, magnitude, status, alert, tsunami flag or product `types` changed (`metadata.generated`, `updated`, felt counts ignored) | USGS, public domain |
| `bmkg` | `https://data.bmkg.go.id/DataMKG/TEWS/autogempa.json` and `gempaterkini.json` | 10 min | content changed | BMKG: credit BMKG as the source (see note) |
| `ioc_stationlist` | `https://www.ioc-sealevelmonitoring.org/service.php?query=stationlist&showall=all` | hourly | `<HHMMSS>Z_latency.csv`: every hour it changed; full station list (gzip): when any non-volatile field changed | IOC SLSMF, CC BY-NC 4.0, DOI 10.14284/482 (non-commercial) |
| `ndbc_activestations` | `https://www.ndbc.noaa.gov/activestations.xml` | daily | content changed (the `created` attribute ignored) | NOAA, public domain |
| `ndbc_dart` | `https://www.ndbc.noaa.gov/data/realtime2/<station>.dart` for every station with `type="dart"` in activestations.xml (76 on 2026-12-17) | every 2 min | new or changed lines only, batched every 15 min | NOAA, public domain |

Licence notes:

- **JMA** (all `jma_*`): JMA's terms of use (https://www.jma.go.jp/jma/kishou/info/coment.html, English:
  https://www.jma.go.jp/jma/en/copyright.html, linked from the feed's `<rights>`) follow the Government of Japan
  Standard Terms of Use 2.0: free reuse including commercial, with the source credited ("Source: Japan
  Meteorological Agency"); JMA states they are compatible with CC BY 4.0. The bosai JSON is the data behind JMA's
  website, not a documented API; its format can change without notice.
- **BMKG**: the open-data portal (data.bmkg.go.id) asks users to credit BMKG as the data source. We could not
  re-read the terms page on 2026-12-17 (it sits behind a bot check), so treat the licence as "attribution required,
  unverified" until someone confirms it.
- **IOC**: the station list is metadata of the IOC Sea Level Station Monitoring Facility; we treat it like the
  sea-level data (CC BY-NC 4.0), i.e. `nc: true` if it ever lands in `data/v1/`.
- Everything from NOAA (NWS, tsunami.gov, NDBC) and USGS is a US Government work in the public domain.

Not collected (known gaps): tsunami.gov has no directory listing (403), so if PTWC issues two messages within one
10-minute cycle only the one in the Atom feed is linked there; the NWS `TIB`/`TSU` product lists usually fill that
gap. api.weather.gov has no "Tsunami Information Statement" alert type (it lists only Warning, Advisory and Watch);
statements arrive as `TIB` products. JMA XML volcano types, JMA's long feed and the bosai quake list are not stored
(see above). GitHub's cron can start runs late (commonly 5 to 20 min at busy times); the index records real fetch
times, so this only widens gaps, it never mislabels data.

## Storage layout (branch `collect`)

```
.gitattributes                         collect/index/*.jsonl and collect/runs/*.jsonl merge=union
collect/YYYY/MM/DD/<source>/<file>     stored documents, by UTC fetch date; gzip (+ ".gz") when larger than 50 KB
collect/index/YYYY-MM-DD.jsonl         one line per stored file (and per "dup" URL)
collect/runs/YYYY-MM-DD.jsonl          one line per fast cycle and per DART flush: what each source returned
collect/state/fast.json, dart.json     dedupe state (feed hashes and ETags, seen URLs and hashes, DART seen lines)
```

File names: feed snapshots are `<HHMMSS>Z_<feed>.<ext>` (fetch time); documents keep their publisher name (JMA,
bosai), the path after `/events/` with `/` → `_` (tsunami.gov, e.g. `PHEB_2026_11_30_26334002_1_WEGM42_WEGM42.txt`),
or `<issuance>_<office>_<wmo id>_<type>_<product id>.json` (NWS products). Stored files are never rewritten; a name
clash with different bytes gets `_<sha8>` appended. Gzip uses `mtime=0`, so the same bytes always give the same file.

Index line (`collect/index/*.jsonl`):

```json
{"fetched_utc": "2026-12-17T05:28:40Z", "source": "jma_xml", "url": "https://www.data.jma.go.jp/...xml",
 "path": "collect/2026/12/17/jma_xml/20261217052600_0_VXSE53_010000.xml", "sha256": "<of the file at path>",
 "bytes": 3456, "raw_sha256": "<of the decompressed content>", "raw_bytes": 3456, "gzip": false,
 "kind": "doc", "job": "fast", "meta": {"feed": "eqvol", "feed_updated": "2026-12-17T05:26:00Z", "title": "..."}}
```

`kind` is `feed` (snapshot), `doc` (linked document), `dup` (URL whose bytes were already stored; `path` points at
the first copy) or `dart-lines`. `meta.http_last_modified` is the server's `Last-Modified` when it sent one.

DART batch (`collect/YYYY/MM/DD/ndbc_dart/<HHMMSS>Z_dart.jsonl[.gz]`), one line per new sample line:

```json
{"station": "46402", "sample_utc": "2026-12-17T05:15:00Z", "T": 1, "height_m": 4718.015,
 "line": "2026 12 17 05 15 00 1 4718.015", "fetched_utc": "2026-12-17T06:02:11Z",
 "prev_fetch_utc": "2026-12-17T06:00:09Z", "http_last_modified": "2026-12-17T06:01:30Z",
 "prev_last_modified": "2026-12-17T05:00:40Z", "cache_age_s": 41, "via": "range"}
```

`T` is NDBC's measurement type (1 = 15-min, 2 = 1-min, 3 = 15-s); `height_m` is null for the 9999 fill value;
`line` is the original line (whitespace collapsed); `revised: true` marks a line whose height changed for a time
already seen.

IOC latency CSV: `code,sensor,lasttime,lastupdate,latency_s` with compact UTC times (`20261217T050000Z`);
`latency_s = lastupdate − lasttime` is a proxy for how late the station's last sample reached the IOC server.

## Measuring DART reporting delay

For each DART line, the time it became public lies in `(prev_fetch_utc, fetched_utc]` (our polls, 2 min apart),
and NDBC's own write time is bounded by `(prev_last_modified, http_last_modified]` from the file's `Last-Modified`
header. So:

- delay upper bound = `fetched_utc − sample_utc`;
- better estimate = `http_last_modified − sample_utc` (when NDBC wrote the file that first contained the line).

Caveats: www.ndbc.noaa.gov is served through CloudFront with `cache-control: max-age=600`, so a poll can see a copy
up to 10 min old (`cache_age_s` is the CDN's `Age` header); `http_last_modified` is unaffected by that. The first
time a station is seen (`baseline_utc` in the state), its existing lines are only remembered, not stored, because
their arrival time is unknown. Between two runs there is a gap (a few minutes between scheduled 6-hour runs; as long
as the pause between manual runs while the schedule is off); lines that appear in the gap are stored by the next run
with the wide `prev_fetch_utc` interval that shows it, unless their sample time is older than the 3-day memory below.
Each poll is a conditional ranged GET (`If-None-Match`, `Range: bytes=0-16383`, or 64 KB when the newest 16 KB span
less than 12 h, as in event mode); if a chunk has no overlap with lines already seen, the whole file is read once, so a
burst is not lost.
The state remembers each station's lines for 3 days; a line whose sample time is older than that is never treated
as new (late backfill older than 3 days stays in NDBC's own archive). Stations listed in activestations.xml but
without a realtime2 file (33 of 76 on 2026-12-17, HTTP 404) are re-checked every 30 min.

## Reading the data

```bash
git clone --filter=blob:none --no-checkout --single-branch --branch collect \
    https://github.com/earakely-scale/agentenv-tsunamisim-plugin.git collect-data
cd collect-data && git sparse-checkout set --no-cone '/collect/index/' '/collect/2026/12/17/' && git checkout collect
```

```python
import gzip, json, pathlib
root = pathlib.Path("collect-data")
rows = [json.loads(l) for p in sorted(root.glob("collect/index/*.jsonl")) for l in p.read_text().splitlines()]
def read(row):
    b = (root / row["path"]).read_bytes()
    return gzip.decompress(b) if row["path"].endswith(".gz") else b
dart = [json.loads(l) for r in rows if r["source"] == "ndbc_dart" for l in read(r).decode().splitlines()]
```

## Politeness and safety

- User-Agent `TsunamiSimEnv-collector/0.1 (+https://github.com/earakely-scale/agentenv-tsunamisim-plugin)`; no
  personal names or emails in any request.
- One request at a time (the program is sequential), at least 0.5 s between requests to the same host (0.2 s for
  the DART poller, which makes ~76 mostly-304 requests per 2 min to a CDN), timeouts (30 s; 90 s for the IOC list),
  up to 2 retries with backoff on network errors, 429 and 5xx (honouring `Retry-After` up to 120 s), no retry on
  404. Conditional requests (`If-None-Match` / `If-Modified-Since`) wherever the server supports them; `gzip`
  transfer encoding requested.
- A failing source never stops the others (each runs in its own `try`); a document that fails 3 cycles in a row, or
  returns 403/404/410, is given up and recorded in the state.
- Downloads are data: nothing fetched is executed; bodies above 25 MB are refused; JSON/XML bodies are validated
  before storing (an HTML error page with status 200 is reported as `invalid`, not stored).

## Growth

Measured on 2026-12-17: the first cycle (empty state) made 123 requests, read 2.0 MB and stored 120 files (1.1 MB,
mostly a week of JMA documents); a second cycle 90 s later made 13 requests, read 3.4 KB and stored nothing. Expected
steady state, compressed: IOC hourly latency CSV ≈ 20 KB × 24, DART ≈ 0.1 to 0.2 MB, USGS ≈ 0.2 to 0.4 MB, JMA and
others ≈ 0.2 MB per day, so roughly 1 MB per day or 0.3 to 0.5 GB per year in git. The jobs only ever download the
state and today's logs (shallow, blob-less, sparse clone via `collector/checkout_store.sh`), so run time does not
grow with the archive. Plan to move each finished year out of the branch (e.g. into a release asset or a dataset
repository) once the branch passes 1 GB.

## Operations

- Local dry run (writes nowhere but `--out`):
  `python -m collector fast --out /tmp/store` and
  `python -m collector dart --out /tmp/store --duration 6m --commit-every 3m`.
- `collector/checkout_store.sh DIR` clones the branch (or starts it as an orphan branch if it does not exist yet);
  `collector/commit.sh DIR MESSAGE` adds only new/modified files, commits, and pushes, rebasing on concurrent pushes
  (the union merge driver joins the two jobs' appends to the same index file).
- GitHub limits to keep in mind: a job may run at most 6 h (the DART job stops at 5 h 50 min); scheduled workflows
  in a public repository are disabled after 60 days without repository activity, and scheduled runs can start late
  or be skipped at busy times.
- Tests: `python -m pytest tests/test_collector.py -q` (offline, fake HTTP).
