# Events data: ComCat versions, bulletins and PTWC's real products

This covers the per-event files `comcat_versions.json`, `bulletins.json`, `operator_raw.json` and `operator.json` in
`data/v1/events/<event_id>/`, how they are built, and what is missing. Formats follow `docs/CONTRACT-v1.md` section 3.

Rebuild (raw downloads are cached under `raw/events/`, which git ignores):

```
.venv/bin/python scripts/fetch_comcat.py            # ComCat -> comcat_versions.json
.venv/bin/python scripts/fetch_bulletins.py         # IEM AFOS -> bulletins.json (NTWC), operator_raw.json (PTWC)
.venv/bin/python scripts/build_operator.py          # operator_raw.json + zones.json -> operator.json (R5)
.venv/bin/python -m pytest tests/test_events.py -q
```

`fetch_bulletins.py --offline` reparses the cached raw files without any network access. All three scripts add their
rows to `data/v1/manifest.d/events.json`. Requests use the User-Agent
`TsunamiSimEnv-build/0.1 (+https://github.com/earakely-scale/agentenv-tsunamisim-plugin)`, at most 2 at a time, with
retries and exponential backoff.

## 1. ComCat versions (`comcat_versions.json`)

Source: `https://earthquake.usgs.gov/fdsnws/event/1/query?eventid=<comcat_id>&format=geojson&includesuperseded=true`
(USGS, public domain). Every `origin`, `moment-tensor` and `finite-fault` product version from every source is kept,
oldest first; exact duplicates are dropped and deleted products (status `DELETE`) are skipped.

| Field | Origin | Moment tensor | Finite fault |
|---|---|---|---|
| `release_utc` | product `updateTime`, rounded **up** to the whole second | same | same |
| `lat`, `lon`, `depth_km` | `latitude`, `longitude`, `depth` | `derived-latitude/longitude/depth` (fallback: plain) | `latitude`, `longitude`, `depth` |
| `mag`, `mag_type` | `magnitude`, `magnitude-type` | `derived-magnitude`, `derived-magnitude-type` | `derived-magnitude`, `derived-magnitude-type` |
| `strike`, `dip`, `rake` | null | nodal plane 1 | null |

Extra fields: `code` (ComCat product code), `origin_utc` (the product's own event time; ComCat's finite-fault
products often carry a date-only `00:00:00` time, kept as published), `review_status`, `withheld`, `release_suspect`.

- `withheld: true` marks products from source `pt` (PTWC's own solutions). The agent plays PTWC and the design
  withholds PTWC's internal origins, so the session must not show them. NTWC (`at`) solutions stay visible.
- `release_suspect: true` marks an origin or moment tensor released less than 60 s after its own event time, which is
  not physically possible for a magnitude 7+ solution: ComCat's `updateTime` is then not a real publication time. One
  case: Rat Islands 2026, NTWC origin `attpaoox` (Mwp 7.5), whose `updateTime` equals its event time (03:07:45Z). The
  row is kept unchanged in the file, and the session never shows a `release_suspect` row (`Session.__init__`; red
  team W3), so the agent's first Rat Islands solution is USGS's (`us`, Mww 7.4) at origin + 11.8 min.
- ComCat's `internal-origin` and `internal-moment-tensor` products are not public and are not included.

Kamchatka 2025 (`us6000qw60`), first releases:

| release_utc | source | product | mag | note |
|---|---|---|---|---|
| 23:34:09 | pt | origin | 8.0 Mi | withheld |
| 23:36:07 | at | origin | 8.0 Mi | first visible solution (+11.2 min) |
| 23:43:57 | us | origin | 8.0 mww | |
| 00:22:52 (30 Jul) | us | origin + moment tensor | 8.7 Mww | updateTime 00:22:51.040 |
| 01:32:39 | us | origin + moment tensor | 8.8 Mww | |
| 07:25:49 | us | finite fault | 8.83 Mw | then five more finite-fault versions by 09:04 |

Counts per event: 13 to 50 versions. First visible (not withheld, not suspect) solution after origin: Santa Cruz
10.0 min, Iquique 9.8, Iquique aftershock 10.0, Illapel 7.6, Ecuador 8.6, Kaikoura 11.8, New Ireland 9.9, Simeonof
7.5, Loyalty 11.1, Kermadec 10.2, Chignik 4.2, Michoacan 6.1, Mindanao 2023 9.8, Sand Point 5.2, Kamchatka foreshock
13.7, Kamchatka 11.2, Kamchatka M7.8 9.4, Davao 12.1, Aomori 15.3, Tonga 9.8, Sanriku 19.0, Sarangani 19.3, Rat Islands
11.8.

**Gap: no real-time versions for the six events before 2013** (2006 Kuril, 2007 Pisco, 2009 Samoa, 2010 Maule, 2011
Tohoku, 2012 Haida Gwaii). ComCat's superseded versions for these events were all re-released later (earliest
releases 2014-11-07 for all but Haida Gwaii, 2014-01-03; the latest in 2022). For these events `comcat_versions.json`
contains only post-hoc solutions, all released years after the event, so an episode on its real clock would see no
ComCat solution at all. Nothing was invented to fill this gap: instead the session falls back to the earthquake
parameters printed in NTWC's bulletins (`data.bulletin_solutions`, `source: "at-bulletin"`, one solution per change,
released at the bulletin's issue time), which are what the warning centres broadcast at the time (contract section 3;
`docs/desk-v1.md`). From 2013 Santa Cruz on, ComCat keeps the real-time versions (first visible solution at +4 to
+12 min for the 2013 to 2023 events).

Bulletin solutions of the events added on 2026-12-17 (NTWC parameter blocks): 2006 Kuril M7.7 at +16.8 min, M8.1 at
+55.8 min; 2007 Pisco M7.5 at +14.1 min, M7.9 at +39.0 min; 2009 Samoa M7.9 at +13.8 min, M8.3 at +70.8 min, then
M8.0 at +4.2 h and a relocation at +5.4 h. NTWC bulletins before about 2010 give the depth in miles only ("DEPTH - 21
MILES"); `data.parse_bulletin_parameters` converts it (21 miles = 34 km) when no kilometre value is given. The
2010-2012 bulletins, which give kilometres, parse as before.

## 2. Bulletins (`bulletins.json`, NTWC only) and PTWC products (`operator_raw.json`)

Source: the Iowa Environmental Mesonet (IEM) AFOS archive of NWS text products (public domain NWS products).

- `https://mesonet.agron.iastate.edu/api/1/nws/afos/list.json?cccc=<PHEB|PAAQ>&date=YYYY-MM-DD` (listing by issuing
  office works and finds every PIL; listing by `pil=` also works).
- `https://mesonet.agron.iastate.edu/api/1/nwstext/<product_id>` (one product per id; used).
- `cgi-bin/afos/retrieve.py?pil=...&fmt=text` also works but returns concatenated products; not used.

Window: origin − 10 min to origin + 30 h, every UTC date overlapping it. Tsunami products are PILs starting `TSU` or
`TIB`. De-duplication is on (WMO header, issue time, text hash); IEM's repeated listings (`count` 2) are the same
product id and are fetched once.

**Which earthquake.** The window can contain products about other earthquakes (aftershocks, unrelated events). A
product whose stated origin time (parsed from `ORIGIN TIME ...`, `TIME - ...` or `AT <time> <zone> ON <date>`, in UTC,
HST, ChST, SST, AKST/AKDT, PST/PDT and others) is more than 10 min from the event origin is dropped and listed in
`operator_raw.json` → `skipped_other_quake` (PTWC) or counted (NTWC). A product that states no origin (for example a
cancellation) is dropped only if its VTEC event number belongs to another earthquake's product. Dropped as other
earthquakes: Iquique 10 (the 3 April 2014 M7.7 aftershock), Davao 17, Mindanao 2023 15, Rat Islands 10, Kaikoura 8,
New Ireland 7, Loyalty 5, Pisco 4, Samoa 4, others 0 to 3. The aftershock itself is an event of its own
(2014-04-03-iquique-aftershock), and the mainshock's products are dropped from it.

**Issue time.** `issued_utc` is the WMO header time (DDHHMM, resolved against the archive's entry time). It is the
transmission minute, truncated: IEM's own `entered` time is the in-text issuance line and can be 1 to 5 min earlier
than the header (e.g. Kamchatka PTWS message 3: text 0107 UTC, header 0109). tsunami.gov's per-message JSON gives
`bulletinIssueTime` with seconds (Kamchatka message 1: 2025-07-29T23:34:36Z, header 2334), so the true issue time lies
within the minute after `issued_utc`.

### NTWC → `bulletins.json` (shown to the agent)

`[{issued_utc, center: "NTWC", pil, wmo, product_id, message_number, headline, text}]`. Kept: the primary English
products for Alaska, British Columbia and the US West Coast, `TSUWCA` (WEPA41) and `TIBWCA` (WEPA43), and `TIBAK1`
(WEAK53) information statements when no `TIBWCA` was issued within 3 min (NTWC stopped issuing `TIBWCA` after 2012).
Not kept: `TSUAK1` (WEAK51, public duplicate of `TSUWCA`), `TSUSPN`/`TIBSPN` (Spanish duplicates), Atlantic products
(`TSUAT1`, `TSUATE`, `TIBATE`, `TIBSPA`).

PTWC's own products never go to `bulletins.json`, and neither do NTWC's sentences reporting them. NTWC bulletins
before about 2011 often say what PTWC did ("THE PACIFIC TSUNAMI WARNING CENTER IN EWA BEACH HAWAII HAS ISSUED A
TSUNAMI WARNING FOR AREAS OF THE PACIFIC OUTSIDE OF ..."), which would tell the agent, who plays PTWC, PTWC's real
call (red team finding C). The build (`fetch_bulletins.py`, `tsunamisim_core.bulletins.redact_ptwc_actions`) splits
each bulletin into paragraphs (blank lines) and sentences (a full stop followed by white space), normalises white
space, and replaces a sentence with `[SENTENCE ON PTWC'S OWN PRODUCTS REMOVED FOR THIS EXERCISE]` when both hold:

- its subject is PTWC: it begins with `[THE] [NOAA|NWS] PACIFIC TSUNAMI WARNING CENTER` or `PTWC`;
- after the name it reports a product action: a level or product word (`WARNING`, `WATCH`, `ADVISORY`,
  `CANCELLATION`, `FINAL MESSAGE|BULLETIN|STATEMENT`, `INFORMATION STATEMENT|BULLETIN`, `THREAT MESSAGE`) or an
  action verb (`CANCEL...`, `CONTINU...`, `EXTEND...`, `EXPAND...`, `UPGRAD...`, `DOWNGRAD...`, `END...`, `LIFT...`,
  `RESCIND...`, `CLOS... ITS|THEIR INVESTIGATION`).

The rule is the same for every event; the white space around a removed sentence and every other byte of the text
are kept, so the parameter blocks (`data.bulletin_solutions`) are unchanged. 13 sentences are replaced, all in
pre-2011 bulletins:

| Event | Message | Sentence removed (whitespace-normalised) |
|---|---|---|
| 2006 Kuril | 1 | THE PACIFIC TSUNAMI WARNING CENTER IN EWA BEACH HAWAII HAS ISSUED A TSUNAMI WARNING FOR AREAS OF THE PACIFIC OUTSIDE OF CALIFORNIA/ OREGON/ WASHINGTON/ BRITISH COLUMBIA AND ALASKA. |
| 2007 Pisco | 2, 3 | the same sentence, twice |
| 2007 Pisco | 4 | ... IS CLOSING ITS INVESTIGATION AND WILL ISSUE A FINAL MESSAGE FOR AREAS OUTSIDE CALIFORNIA/ ... ALASKA. |
| 2009 Samoa | 1 (TIBWCA) | ... WILL ISSUE A TSUNAMI WARNING FOR REGIONS NEAR THE EPICENTER. |
| 2009 Samoa | 3 | ... HAS CANCELLED THE WARNING FOR COUNTRIES IN THE SAMOA REGION. |
| 2009 Samoa | 5 | ... HAS CANCELLED THEIR WARNING FOR COUNTRIES AROUND SAMOA AND CONTINUED THE ADVISORY FOR HAWAII. |
| 2009 Samoa | 7 | ... CONTINUES ITS ADVISORY FOR HAWAII. |
| 2010 Maule | 1 to 4 (TIBWCA) | ... WILL ISSUE A TSUNAMI WARNING FOR REGIONS NEAR THE EPICENTER. (four times) |
| 2010 Maule | 25 | ... IS CONTINUING ITS WARNING AND WATCH FOR AREAS OUTSIDE THE STATES AND PROVINCES PREVIOUSLY LISTED. |

Kept, because they state no PTWC decision: the pointers "PACIFIC COASTAL REGIONS OUTSIDE CALIFORNIA/ ... SHOULD REFER
TO THE PACIFIC TSUNAMI WARNING CENTER MESSAGES ..." (subject is not PTWC; 78 sentences), the jurisdiction note "THE
PACIFIC TSUNAMI WARNING CENTER IN EWA BEACH HAWAII WILL ISSUE MESSAGES FOR HAWAII AND OTHER AREAS OF THE PACIFIC ..."
(29; says who covers the area, not what level), and "MESSAGES WILL BE ISSUED HOURLY ... UNTIL THE PACIFIC TSUNAMI
WARNING CENTER ISSUES A CANCELLATION OR FINAL MESSAGE." (3; NTWC's own schedule, PTWC only in a subordinate clause).
`tests/test_events.py::test_no_bulletin_states_a_ptwc_product_decision` scans every shipped bulletin with a looser
pattern (PTWC's name followed anywhere in the sentence by an action verb); it finds the 13 sentences in the archive
text and none in the shipped files.

### PTWC → `operator_raw.json` (reference R5, never shown to the agent)

`{event_id, source, products: [...], skipped_other_quake: [...]}`, each product:
`{issued_utc, pil, wmo, product_id, kind, message_number, headline, hawaii, territory, countries, flags, passed,
cancellation, info, vtec, origin_stated, implied_zero?}` with `kind` one of `hawaii` (TSUHWX, TIBHWX), `ptws`
(TSUPAC/TIBPAC since the October 2014 product change), `ptws-legacy` (older TSUPAC/TIBPAC bulletins), `guam`
(TSUGUM/TIBGUM, Guam and CNMI) and `samoa` (TSUPPG/TIBPPG, American Samoa). PTWC's Caribbean products (TIBCAR, TIBCAX,
TIBSP1) are skipped.

Level rules (implemented in `src/tsunamisim_core/bulletins.py`):

- **Hawaii**: VTEC first: an active `TS.W` → 2 (3 if the text forecasts heights over 3 m), `TS.Y` → 1, `TS.A` → 0 with
  `watch: true`; all lines `CAN`/`EXP` → 0. Without VTEC (information statements) the text decides: warning → 2,
  advisory → 1, watch → 0 (watch), information, cancellation, ended → 0. `islands` is `"statewide"` unless the
  in-effect statement names islands (Hawaii/Big Island, Maui, Molokai, Lanai, Kahoolawe, Oahu, Kauai, Niihau). Every
  Hawaii product in this data is statewide; none forecasts more than 3 m.
- **PTWS threat messages**: "MORE (or GREATER) THAN 3 METERS" → 3, "1 TO 3 METERS" → 2, "0.3 TO 1 METERS" → 1,
  "LESS THAN 0.3 METERS" → 0, for the countries listed after "COASTS OF". The first, magnitude-only message of an event
  says "HAZARDOUS TSUNAMI WAVES ... ARE POSSIBLE (WITHIN 300/1000 KM | WITHIN THE NEXT THREE HOURS) ALONG (SOME|THE)
  COASTS OF ..." without a height: mapped to 2 and flagged `unquantified` (this is a choice; see issues). A message
  saying "THE TSUNAMI THREAT HAS NOW (LARGELY) PASSED", "THERE IS NO LONGER A TSUNAMI THREAT" or "NO TSUNAMI AMPLITUDES
  ABOVE 0.3 METERS FOR ANY COAST" sets every country an earlier PTWS message mentioned to 0 (`implied_zero`). PTWC
  never writes per-coast "threat has passed" lines in this data; the passed statements are global. The legacy
  boilerplate "LOCAL AUTHORITIES CAN ASSUME THE THREAT IS PASSED" does not count.
- **Legacy PTWC bulletins** (2006 to April 2014): "TSUNAMI WARNING IS (IN EFFECT|REMAINS IN EFFECT) FOR a / b / c"
  → 2, "TSUNAMI WATCH ..." → 1, information bulletin → none. Each bulletin restates the complete lists, so a country
  listed before and absent now is set to 0; "IS NOW CANCELLED FOR <list>" sets those to 0; a cancellation sets all.
- **US territories**: VTEC like Hawaii, mapped to `GUAM` + `NORTHERN MARIANAS` (TSUGUM) or `AMERICAN SAMOA` (TSUPPG);
  information statements → 0.

Country names are canonicalised (`canon_country`: `N. MARIANAS`, `CNMI` → `NORTHERN MARIANAS`; `FR. POLYNESIA` →
`FRENCH POLYNESIA`; `BELAU` → `PALAU`; `CHINESE TAIPEI` → `TAIWAN`; `... IS.` → `... ISLAND(S)`; a `USA-` prefix is
ignored; `MINAMITORISHIMA`, the Japanese name the 2013 bulletins use, → `MARCUS ISLAND`). PTWC occasionally drops a
separator at a line end ("COLOMBIA COSTA RICA") or writes two dots; such runs are split into known names. Santa Cruz
2013 bulletins 6 and 8 run two names together without a space ("CHUUKJARVIS ISLAND"); that one string is split into
`CHUUK` and `JARVIS ISLAND` by an explicit table (`_RUN_TOGETHER`), since their forecast-point tables list both. All
60 distinct names parsed across the 29 events resolve to the 66 known PTWS names in `KNOWN_COUNTRIES`.

### `operator.json` (R5)

`scripts/build_operator.py` maps `operator_raw.json` onto `data/v1/zones.json` with
`tsunamisim_core.bulletins.operator_levels`: Hawaii products set every zone with `region: "hawaii"` (or the named
islands); country levels set zones whose `country` or `ptwc_coast` matches. For zones in Guam/CNMI or American Samoa
the territory's domestic products take precedence over PTWS country lists when the event has any domestic product for
that territory (PTWS messages themselves tell those places to follow PTWC's domestic messages). Output products carry
`kind` `"hawaii"` or `"ptws"` (contract enum) plus `subkind` (`hawaii`, `ptws`, `ptws-legacy`, `guam`, `samoa`).
Products that set no zone are dropped. With the current zones.json (46 zones) every zone is reached by some event.

### Counts per event (PTWC products kept / NTWC bulletins kept, of NTWC tsunami products in the window)

| event | PTWC | kinds | NTWC | Hawaii max level |
|---|---|---|---|---|
| 2006-11-15-kuril | 10 | 4 legacy, 6 hawaii | 6 of 12 | 1 |
| 2007-08-15-pisco | 8 | 4 legacy, 4 hawaii | 4 of 8 | 1 |
| 2009-09-29-samoa | 11 | 4 legacy, 7 hawaii | 9 of 18 | 1 |
| 2010-02-27-maule | 46 | 27 legacy, 19 hawaii | 25 of 50 | 2 |
| 2011-03-11-tohoku | 43 | 27 legacy, 16 hawaii | 29 of 56 | 2 |
| 2012-10-28-haida-gwaii | 16 | 3 legacy, 13 hawaii | 13 of 26 | 2 |
| 2013-02-06-santa-cruz | 10 | 7 legacy, 3 hawaii | 3 of 3 | 0 |
| 2014-04-01-iquique | 28 | 7 legacy, 20 hawaii, 1 samoa | 4 of 4 | 1 |
| 2014-04-03-iquique-aftershock | 7 | 3 legacy, 2 hawaii, 2 samoa | 2 of 2 | 0 |
| 2015-09-16-illapel | 74 | 27 ptws, 23 hawaii, 2 guam, 22 samoa | 23 of 65 | 1 |
| 2016-04-16-ecuador | 8 | 5 ptws, 1 hawaii, 1 guam, 1 samoa | 2 of 4 | 0 |
| 2016-11-13-kaikoura | 9 | 3 ptws (info), 2 hawaii, 2 guam, 2 samoa | 3 of 9 | 0 |
| 2016-12-17-new-ireland | 10 | 4 ptws, 2 hawaii, 2 guam, 2 samoa | 2 of 6 | 0 |
| 2020-07-22-simeonof | 10 | 3 ptws, 3 hawaii, 2 guam, 2 samoa | 5 of 18 | 0 |
| 2021-02-10-loyalty | 13 | 7 ptws, 2 hawaii, 2 guam, 2 samoa | 2 of 5 | 0 |
| 2021-03-04-kermadec | 30 | 20 ptws, 4 hawaii, 2 guam, 4 samoa | 4 of 8 | 0 (watch) |
| 2021-07-29-chignik | 10 | 3 ptws, 3 hawaii, 2 guam, 2 samoa | 7 of 22 | 0 (watch) |
| 2022-09-19-michoacan | 11 | 7 ptws, 2 hawaii, 1 guam, 1 samoa | 1 of 5 | 0 |
| 2023-12-02-mindanao | 8 | 3 ptws, 1 hawaii, 3 guam, 1 samoa | 1 of 5 | 0 |
| 2025-07-16-sand-point | 4 | 1 ptws (info), 1 hawaii, 1 guam, 1 samoa | 5 of 18 | 0 |
| 2025-07-20-kamchatka-foreshock | 7 | 3 ptws, 2 hawaii, 1 guam, 1 samoa | 1 of 3 | 0 (watch) |
| 2025-07-29-kamchatka | 66 | 24 ptws, 20 hawaii, 9 guam, 13 samoa | 30 of 90 | 2 |
| 2025-09-18-kamchatka-m78 | 10 | 4 ptws, 4 hawaii, 1 guam, 1 samoa | 3 of 9 | 0 |
| 2025-10-10-davao | 7 | 4 ptws, 1 hawaii, 1 guam, 1 samoa | 1 of 5 | 0 |
| 2025-12-08-aomori | 8 | 5 ptws, 1 hawaii, 1 guam, 1 samoa | 2 of 5 | 0 |
| 2026-03-24-tonga-deep | 4 | 1 ptws (info), 1 hawaii, 1 guam, 1 samoa | 2 of 8 | 0 |
| 2026-04-20-sanriku | 7 | 3 ptws, 2 hawaii, 1 guam, 1 samoa | 1 of 2 | 0 |
| 2026-06-07-sarangani | 14 | 6 ptws, 2 hawaii, 3 guam, 3 samoa | 2 of 5 | 0 |
| 2026-11-30-rat-islands | 6 | 2 ptws, 2 hawaii, 1 guam, 1 samoa | 4 of 18 | 0 |

Every event has PTWC products in IEM. Kaikoura 2016, Sand Point 2025 and Tonga 2026 have only information statements
from PTWC (no threat message). "Legacy" counts the pre-October-2014 TSUPAC/TIBPAC bulletins (`ptws-legacy`).

Kamchatka 2025 checks: PTWS message 1 header 23:34Z (M8.0; tsunami.gov says 23:34:36Z), threat "hazardous waves
possible" for Russia and Japan; Hawaii watch 23:34Z, watch supplement 00:18Z, **warning 00:43Z** (2:43 pm HST),
downgraded to advisory 08:38Z, final (cancellation) 18:59Z on 30 July; Guam/CNMI watch 23:35Z, advisory 00:56Z,
cancelled 08:39Z; American Samoa advisory 01:39Z, cancelled 13:19Z; PTWS final message 02:02Z on 31 July (header;
text 0157 UTC) sets 59 countries to 0.

## 3. Gaps and known limits

- **ComCat, 2006 to 2012**: no real-time solution versions (section 1); the session uses NTWC bulletin parameters.
- **JMA**: JMA's tsunami bulletins for past events are not publicly archived (JMA publishes current products only),
  so `bulletins.json` holds no JMA products and the `get_bulletins` tool says it returns NTWC's bulletins only. The
  forward collector (`collector/`, `docs/collector.md`) now saves JMA's XML products as they are issued, so future
  events can carry them; no V1 event uses them.
- **Missing messages in IEM** (message-number gaps): Maule 2010 Hawaii message 1 (the stream starts at message 2, an
  advisory, 06:49Z) and NTWC TSUWCA messages 1 to 4; PTWS bulletin 26 is absent but a bulletin numbered 20 appears at
  08:59Z on 28 Feb (likely PTWC's typo for 26). Tohoku 2011 Hawaii message 14 and NTWC TSUWCA messages 1 to 2.
  Illapel 2015 NTWC TSUWCA messages 2 to 3. Pisco 2007 PTWS bulletin 2; Santa Cruz 2013 PTWS bulletin 7. Apparent
  gaps where numbering continues from information statements (Haida Gwaii, Iquique and Pisco TSUHWX, the 2014
  aftershock's TSUPAC, the TSUPPG streams) are not gaps. Kuril 2006 Hawaii message 2 is not missing: IEM has it
  (12:17Z, issued after message 3), but its text gives the origin as "0200 PM HST 30 NOV 2006" (PTWC's typo), so the
  parser drops it as another earthquake's (`skipped_other_quake`); message 4, four minutes later, repeats the same
  Hawaii watch with the right origin.
- **Issue-time precision**: minute (WMO header). The tsunami.gov per-message JSON
  (`https://www.tsunami.gov/events/PHEB/<yyyy>/<mm>/<dd>/<PTWC event id>/<message>/<WMO id>/PHEB.json`, PTWC event id
  = ComCat `pt` origin code without `pt`) has seconds for recent events; not used in V1.
- **No per-island Hawaii products and no level-3 Hawaii products** occur in this data; the code paths exist and are
  unit-tested on synthetic text only.

## 4. Splits (decision Q2, 2026-12-17)

`scripts/split_events.py` writes the `split` field of `events.json` and refreshes its manifest row (`--write`);
`--check` and `tests/test_events.py::test_split_follows_the_rule_and_the_strata_targets` fail if the file and the rule
disagree. The rule:

1. 2011 Tohoku is the showcase, and every event from 2025 or 2026 is eval (the "recent" slice, reported alongside).
2. The three events the prompt was developed on in the 2026-12-16 pilot (Haida Gwaii 2012, Iquique 2014, Chignik
   2021; `docs/runner.md`) stay dev.
3. Every other pre-2025 threat event goes to eval; the other pre-2025 advisory and null events alternate dev, eval,
   dev, … in origin-time order within their stratum.

Strata are `scoring.stratum` on truth v1b-2 (the same as on v1b-1): threat when some observed zone has Z ≥ 1 m,
advisory when some observed zone has H2 ≥ 0.3 m, null otherwise.

Why this rule:

- Q2 asks for at least 4 threat events in eval. Only 6 events are threat events, and Tohoku is the showcase. With 4 in
  eval, dev keeps 1: Iquique 2014.
- Rule 2 keeps out of eval every event that a model was run on while the prompt was being tuned.
- Strata are fixed by truth, so the split cannot change with any player's result.
- Related events stay together. The Iquique mainshock and its aftershock are both dev, and the three Kamchatka 2025
  events are all eval.
- The two 8-zone events, 2006 Kuril and 2007 Pisco, go one to each split.

| Event | Stratum | Split | Rule |
|---|---|---|---|
| 2006-11-15-kuril | advisory | dev | 3 (advisory 1) |
| 2007-08-15-pisco | advisory | eval | 3 (advisory 2) |
| 2009-09-29-samoa | threat | eval | 3 |
| 2010-02-27-maule | threat | eval | 3 |
| 2011-03-11-tohoku | threat | showcase | 1 |
| 2012-10-28-haida-gwaii | advisory | dev | 2 |
| 2013-02-06-santa-cruz | advisory | dev | 3 (advisory 3) |
| 2014-04-01-iquique | threat | dev | 2 |
| 2014-04-03-iquique-aftershock | null | dev | 3 (null 1) |
| 2015-09-16-illapel | threat | eval | 3 |
| 2016-04-16-ecuador | null | eval | 3 (null 2) |
| 2016-11-13-kaikoura | null | dev | 3 (null 3) |
| 2016-12-17-new-ireland | null | eval | 3 (null 4) |
| 2020-07-22-simeonof | null | dev | 3 (null 5) |
| 2021-02-10-loyalty | null | eval | 3 (null 6) |
| 2021-03-04-kermadec | null | dev | 3 (null 7) |
| 2021-07-29-chignik | null | dev | 2 |
| 2022-09-19-michoacan | advisory | eval | 3 (advisory 4) |
| 2023-12-02-mindanao | null | eval | 3 (null 8) |
| 2025-07-29-kamchatka | threat | eval | 1 |
| 2026-06-07-sarangani | advisory | eval | 1 |
| the other eight 2025-2026 events | null | eval | 1 |

| Split | Events | Threat | Advisory | Null | Idle cost ΣC(idle) | Mw |
|---|---:|---:|---:|---:|---:|---|
| dev | 9 | 1 | 3 | 5 | 80.24 | 7.7–8.3 |
| eval | 19 | 4 | 3 | 12 | 504.21 | 7.3–8.8 |
| eval, historical (before 2025) | 9 | 3 | 2 | 4 | 283.03 | 7.6–8.8 |
| eval, recent (2025–2026) | 10 | 1 | 1 | 8 | 221.19 | 7.3–8.8 |
| showcase | 1 | 1 | 0 | 0 | 241.43 | 9.1 |

Kamchatka 2025 now holds 43% of the eval idle cost (216.05 of 504.21). Before the re-split it held 98% (red team
G3).

What used which events (nothing calibrated or tuned may use eval events):

- **Forecast calibration:** refit on the 9 dev events only on 2026-12-17 (`docs/forecast-v1.md` section 4). The
  tests require `fitted.events` to equal the dev split.
- **Prompt p1–p3:** tuned in the 2026-12-16 pilot on Haida Gwaii, Iquique and Chignik. All three are dev.
- **DART run-time rules** (`dart_window_h`, `dart_spike_m`, `dart_min_pred_m`, `dart_aggregate`): chosen on
  2026-12-16 on the dev set of that day, which included Maule and Illapel, both eval now. Re-checked on the new dev set
  only, they no longer give R3 its best dev skill (`docs/forecast-v1.md` section 3). They are unchanged, pending a
  decision.
- **Truth QC rules:** the same rules apply to every event. The control-window rule was motivated by Kermadec 2021,
  which is dev.

**Open:** the brief also asked for at least 2 threat events in dev. That cannot hold together with 4 in eval. The
alternative is rule 3 with the threat events alternating eval, dev in origin-time order: Samoa eval, Maule dev,
Illapel eval. That split gives 18 eval events (3 threat) and 10 dev events (2 threat), and Kamchatka would hold 60% of
the eval idle cost. Its calibration, with Maule in dev, fits a magnitude slope of −0.66 against −0.94 (see
`docs/forecast-v1.md` section 4, Limitations). Switching means changing rule 3 and re-running `split_events.py --write`,
`calibrate_forecast.py`, `build_travel_times.py --manifest-only` and the references.
