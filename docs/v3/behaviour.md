# V3 behaviour track: M1 to M3 (design and results)

Status: built on branch `v3-behaviour`, 2026-12-23 and 24. The behaviour track stays secondary (decision 4, A): it is
reported next to V1's scorer (v1c-1), never instead of it. HO-1 run 0 failed on S2 and stays on record; the new model
version v3b-1 is tested once on a fresh survey under protocol HO-2 (`docs/v3/ho2.md`), which waits for the
maintainer's go. Pending decisions 3, 5, 8, 9 and 10 are applied at the PLAN's recommended option, each a single
switch (listed at the end).

| Piece | Module | Version | Gate | Result |
|---|---|---|---|---|
| M1 products | `products.py` | v3p-1 | (with M1) | built |
| M1 municipal orders | `municipal.py` | v3m-1 | calibration diagnostics within tuning sampling error | pass: 9 of 9 statistics within sampling error (final v3b-1 fit with M2) |
| M2 exposure and covariates | `exposure.py`, `geo.py` | v3e-1 | population totals against the census | **FAIL** on (2): Saitama +1.14%, Nara -1.04%; (1) and (3) pass exactly |
| M2 roads | `roads.py` | v3e-1 | queue against tuning congestion (provisional; no SUMO) | provisional pass (sanriku2026 50.4% vs 51%, Shingu 7.2% vs 3.2%); needs a decision (B4) |
| M2 CTM queue | `behaviour.py` | v3b-1 | (with the queue gate) | built |
| M3 cost | `cost.py`, `gates.py` | v3c-1 | v1fixed reproduces v1c-1 exactly; monotonicity | exactness **pass** (203 episodes, 0 differ); monotonicity **FAIL** (10 of 1,782 chains, US zones only, largest step 0.004 de) |
| HO-2 | `ho2.py` | protocol | committed before any run | committed, not run |

Model versions: v3b-0 is HO-1's model (unchanged; its outputs are pinned by a digest test). v3b-1 adds M1 (public
products per national grammar, municipal orders by level with receipt, issue and lifting lags, two strata) and M2 (a
cell transmission queue and the zone covariates), refitted on the same tuning data
(`data/v3/behaviour_params_v3b1.json`).

## M1: products and municipal orders

**Products** (`products.py`). The agent's level per zone becomes the national product the public sees: JMA's 津波注意報,
津波警報 and 大津波警報 in Japan (bands, and the word forms 「高い」 and 「巨大」 for M > 8 near Japan); NWS advisory and
warning in the US, with level 3 read as a warning that also evacuates Hawaii's extreme zone [A]. Cell broadcast
follows each country's rule: JP 緊急速報メール on the issue of a warning or major warning only (no advisories, updates or
cancellations; JMA 2021-10-12 and KDDI au); US WEA for warnings only. Every other zone is INTL: no grammar, and the
cost falls back to V1 there (the model is not calibrated outside JP residents). Sources are pinned under
`data/v3/sources/m1/grammar/`.

**Municipal orders** (`municipal.py`). Orders follow the product after an issue lag (10 minutes [A]: no source gives
issue times), cover a pre-set area by level, and are lifted after the downgrade or cancellation with the measured
lags. From the Cabinet Office's questionnaire of 248 municipalities after the 2025 Kamchatka warning: an order covers
the standard zone at warning and major warning and 0.113 of it at advisory; it covers the extended (maximum-class)
zone at major warning, 0.549 of it at warning and 0.113 at advisory. Receipt given cover is set so that the in-zone
receipt matches sanriku2026 (56.7%): g2 = g1 = 0.818; g3 = 0.849 (chile2010, sampled in order areas). Lifting lags:
warning end 75 / 15 / 11 / 8 of 115 municipalities within 15 / 30 / 60 / 60+ minutes (6 earlier); advisory end 34 /
1 / 1 of 36. FDMA's Kamchatka reports (219 municipalities, 1,996,154 people under orders at 14:15 on 2025-07-30) are
pinned and bound the issue lag only from above.

**Strata.** Each zone's in-zone population is the standard zone (D2's E2) and the extended zone (E3 - E2); the
surveys' "in zone" is the maximum-class hazard map, so their samples mix both, w_std = E2 / E3 of them in the standard
zone (JP-SANRIKU's 0.318 for sanriku2026 and the HO-2 scenario; JP-KII's 0.323 for shingu2025). Shingu's own order
time (10:51 JST, 71 minutes after the warning) replaces the lag rule in its scenario.

**M1 gate: calibration diagnostics within tuning sampling error.** Each fitted statistic against its tuning datum:
two-sided p >= 0.05, binomial for shares and a Monte Carlo G-test (20,000 draws, seed 20261223) for binned
distributions. Final v3b-1 fit (M1 + M2: CTM queue, covariates):

| Statistic | Model | Tuning datum | n | p | Within |
|---|---|---|---|---|---|
| evacuated, sanriku2026 | 26.7% | 26.1% | 464 | 0.83 | yes |
| evacuated, shingu2025 | 26.8% | 30.9% | 81 | 0.45 | yes |
| car, of evacuees, sanriku2026 | 70.7% | 70.2% | 121 | 0.92 | yes |
| car, of evacuees, shingu2025 (in zone) | 52.2% | 55.0% | 20 | 0.83 | yes |
| congestion, of car evacuees, sanriku2026 | 50.4% | 51.0% | 85 | 1.00 | yes |
| congestion, of car evacuees, shingu2025 | 7.2% | 3.2% | 31 | 0.72 | yes |
| walking time bins, sanriku2026 | 78 / 15 / 4 / 2 / 1 % | 79 / 13 / 4 / 4 / 0 % | 23 | 1.00 | yes |
| driving time bins, sanriku2026 | 60 / 17 / 9 / 6 / 3 / 3 / 3 / 0 % | 59 / 15 / 15 / 4 / 1 / 1 / 4 / 0 % | 67 | 0.70 | yes |
| departure time bins, miyagi2025 | 40 / 36 / 16 / 8 % | 40 / 36 / 16 / 8 % | 1067 | 1.00 | yes |

Fit: nll 254.100 (1076 evaluations, converged); parameters `data/v3/behaviour_params_v3b1.json`, SHA-256 `b277ab78aa189072268a35140c2eb3a6e101a96485d052b96d9db37d1f251b65`. The departure bins are fitted exactly (four bins, three free shares, three parameters), so their p = 1 is not a test. Checks outside the fit (not gated): Miyagi's mixed-zone car share 52.2% against 66.4%; Shingu's median return 400.7 minutes after origin against 359.1 read from its Fig. 7; Shingu's in-zone share travelling over 60 minutes 0.04% against 8%.

An earlier fit without covariates and with the first CTM (see Queue) also passed all nine (nll 256.326).

## M2: exposure, roads, queue and covariates

**Exposure** (`exposure.py`; `python -m tsunamisim_v3.exposure --build`, output `data/v3/exposure_v3e1.json`).

- Japan: the 2020 census 500 m grid population (e-Stat T001141, all 151 first-level squares with data), over the
  maximum-class tsunami inundation of the hazard map portal (the prefectures' 津波浸水想定, zoom-12 tiles, about 30 m
  pixels; the portal marks them open data, PDL1.0). Each cell's in-zone population is its population times its
  inundated pixel share (uniform within the cell [A]). Depth classes are kept from the portal's legend.
- Hawaii: 2020 census blocks (TIGER POP20 at each block's internal point) inside the state's tsunami evacuation zone
  or extreme tsunami evacuation zone (Hawaii Statewide GIS; Maui County's zones date from 2013, the others from 2025).
- Zones as in V1 and D2: within 100 km of the zone point, nearest of the same country's zone points, Tokyo Bay north
  of the Uraga channel excluded from JP-BOSO. Guam and American Samoa have no open evacuation-zone layer: D2's values
  and the reference covariates are kept there.
- Calibration regions: sanriku2026 = the in-zone residents of Hokkaido, Aomori and Iwate (the survey's frame: 1,000
  respondents per prefecture, so prefectures are weighted by their in-zone share); shingu2025 = Shingu City.

Measured (`exposure_v3e1.json`; sanriku2026 pools its three prefectures with weights proportional to 1,000 x in-zone / total, 0.295 / 0.564 / 0.141; distances are population-weighted medians):

| Region | Population in zone | Total in extent | Median distance to safety (km) | Car commuting share | Urban share | Exit capacity (veh/h) | P / C |
|---|---|---|---|---|---|---|---|
| JP-HOKKAIDO-E | 39,349 | 171,906 | 0.1006 | 0.7827 | 0.7194 | 540,800 | 0.0728 |
| JP-SANRIKU | 183,522 | 1,697,297 | 0.1196 | 0.7846 | 0.4847 | 3,239,500 | 0.0567 |
| JP-BOSO | 346,905 | 13,673,518 | 0.0884 | 0.4688 | 0.8179 | 4,108,500 | 0.0844 |
| JP-KII | 195,517 | 868,107 | 0.127 | 0.6906 | 0.5647 | 2,175,100 | 0.0899 |
| shingu2025 | 5,467 | 18,273 | 0.0953 | 0.7107 | 0.5295 | 64,200 | 0.0852 |
| sanriku2026 | 766,816 | 7,675,070 | 0.178 | 0.7436 | 0.6616 | 9,207,700 | 0.0833 |
| HI-HILO | 11,243 | 111,106 | 0.7703 | 0.8937 | 0.8543 | 58,900 | 0.1909 |
| HI-KAWAIHAE | 4,334 | 85,384 | 0.5565 | 0.952 | 0.6486 | 43,050 | 0.1007 |
| HI-KAHULUI | 48,315 | 164,117 | 0.482 | 0.9214 | 0.9381 | 191,550 | 0.2522 |
| HI-HONOLULU | 250,933 | 1,017,227 | 0.6319 | 0.7922 | 0.986 | 632,950 | 0.3964 |
| HI-NAWILIWILI | 12,645 | 73,298 | 0.8279 | 0.9256 | 0.7638 | 76,000 | 0.1664 |
| HI-ALL | 327,470 | 1,451,132 | 0.6194 | 0.822 | 0.9614 | 1,002,450 | 0.3267 |

The mesh in-zone populations are below D2's P_inund for Japan (JP-HOKKAIDO-E about 58,000, JP-SANRIKU 314,000, JP-BOSO 1.2 million, JP-KII 310,000), as memo C's flag of a high bias in D2 suggested; Hawaii's are close to D2's (Hilo 8,500, Honolulu 200,000). The cost keeps D2's E values (decision B12 below).

**Population gate** (fixed before measuring, in the build notes): (1) the sum of all 500 m cells equals the 2020 census
total of Japan exactly; (2) each prefecture in a zone extent or calibration region, rebuilt from cells through the
1 km municipality lists (a cell shared by several municipalities split equally), within 1% of its census total;
(3) Hawaii's blocks sum to the state's and each county's census totals exactly. 

Result: **(1) pass** (126,146,099 = 126,146,099, 151 files, no suppressed totals); **(3) pass** (1,455,271 and every county exactly); **(2) fail**: of the 16 prefectures in scope, Saitama (11) is +1.14% and Nara (29) -1.04%; the others are within 1% (Hokkaido 0.00%, Aomori 0.00%, Iwate -0.04%, Wakayama -0.98%, Tokyo -0.76%, Kanagawa +0.45%). The misses come from the check's own approximation (a 1 km square listed under several municipalities is split equally between them, so population moves across prefecture lines along inland borders); the zone extents and calibration regions are built from 500 m cells and do not use that split, except that the prefecture and municipality of a cell come from the same lists. Per the rules the tolerance and the method were not changed after measuring: this is a hard-gate failure, reported with a decision (B3 below). Everything downstream was built anyway and is labelled provisional on that decision.

**Roads** (`roads.py`). A road leaves the zone where a segment joins a node inside the zone (an inundated pixel; inside
Hawaii's zones) to one outside. Each OSM way counts once per region, with its outbound lanes (oneway roads only when
they run outbound) times a saturation flow per lane by class [A] (motorway 1,800 vehicles per hour, trunk 1,500,
primary 1,200, secondary 1,000, tertiary 800, unclassified 600, residential 500). The zone's road load is its in-zone
population per vehicle per hour of exit capacity, P / C. OSM came from one-off Overpass extracts of the tiles along
the zone boundaries (1,032 tiles, OSM base 2026-12-24 01:49 to 02:32 UTC; 468,400 ways read, 61,154 crossing segments kept), reduced to the roads that leave a zone and pinned as
`data/v3/sources/m2/osm_crossings.json` (ODbL 1.0).

**Queue.** v3b-1 replaces the point queue with a cell transmission model (Daganzo 1994) on each of the 50 links
(`behaviour._ctm_queue`): 6 cells of one free-flow minute, each passing at most the link's exit rate, a jam storage of
0.25 of the link's all-drive demand [A], evacuees entering at the cell of their distance through an entry buffer, and
a merge that shares a cell's free space between the through flow and the entries in proportion to their sending
flows. Travel times come from the cumulative curves (first in, first out in each buffer and cell). With one cell and
ample storage it reproduces the point queue within 10%, and under a heavy US load its delays stay within 5% of the
point queue's, as they must when the exit binds (both tested). The US shadow traffic multiplies the load by 12.5
(HDOT's initial 92% of trips unnecessary), uncalibrated until the HDOT study (decision 8, A).

A correction made during this work: the first CTM (commit 46f1a2b1) took each cell's travel time from Little's law on
its instantaneous occupancy and let an entry buffer claim free space in proportion to its whole content. Under a heavy
load the buffer starved the through flow and the travel times ran away (a US zone: mean car delay 32,176 minutes,
maximum 9.2 million, against the point queue's 553). The cumulative-curve times and the capped entry flow fix it
(554 against 553); the parameters were refitted after the fix, and no HO-2 run had been made.

**Covariates.** Each is a shift from a reference region, so the calibrated parameters remain the reference's:

| Covariate | Measure | Enters the model as | Reference |
|---|---|---|---|
| car use | census commuting by car: JP table 18 (自家用車 / (total - not stated)), US ACS B08301 (car, truck or van / (workers - worked from home)) | `car_shift` = c (logit s - logit s_ref) added to the car logit, c = 1 [A] | JP: sanriku2026; US: all Hawaii zones |
| distance to safety | population-weighted median straight-line distance from in-zone people to dry land (JP: pixels; US: the nearest populated block outside the zones) | `dist_shift` = ln(d / d_ref) added to the ln-km mean | JP: sanriku2026; US: all Hawaii zones |
| road load | P / C | `t_clear_factor` = (P/C) / (P/C)_ref multiplies the clearance time | JP: sanriku2026; US: all Hawaii zones |
| urbanity | in-zone share in DIDs (JP, by municipality) or urban blocks (US) | recorded only: the tuning data cannot fit a coefficient; it acts through car use and distance | - |

The US references are Hawaii's own because the two censuses define car commuting differently (JP counts students and
several modes) and the US distance method is coarser: US zones keep the JP-calibrated base and the covariates only
rank them among themselves. The road load is within-country too: the zone boundaries differ in kind (a raster of the
inundation in Japan, evacuation-zone polygons in Hawaii), and the US level of load is already set by the uncalibrated
shadow multiplier (x12.5, decision 8). Measured against sanriku2026 instead, Hawaii's factors would be 1.2 to 4.8 on top
of the x12.5, and the mean car queue delay of Honolulu's evacuees under the 2025 Kamchatka warning would be 1,700
minutes against 340 without covariates (decision B6).

Measured covariates (shifts from the reference; Guam and American Samoa stay at the reference):

| Zone or region | car_shift | dist_shift | t_clear_factor |
|---|---|---|---|
| JP-HOKKAIDO-E | +0.217 | -0.571 | 0.874 |
| JP-SANRIKU | +0.228 | -0.398 | 0.680 |
| JP-BOSO | -1.190 | -0.700 | 1.014 |
| JP-KII | -0.262 | -0.338 | 1.079 |
| shingu2025 | -0.166 | -0.625 | 1.023 |
| sanriku2026 | +0.000 | +0.000 | 1.000 |
| HI-HILO | +0.599 | +0.218 | 0.584 |
| HI-KAWAIHAE | +1.457 | -0.107 | 0.308 |
| HI-KAHULUI | +0.932 | -0.251 | 0.772 |
| HI-HONOLULU | -0.192 | +0.020 | 1.214 |
| HI-NAWILIWILI | +0.991 | +0.290 | 0.509 |

The road load barely separates the two calibration scenarios (Shingu 0.0852 people per vehicle-hour of exit capacity, sanriku2026 0.0833): Shingu's low congestion (1 of 31) is not explained by its roads at this resolution. Within Hawaii, Honolulu is the most loaded zone (1.21 x the Hawaii pool) and Kawaihae the least (0.31).

**Calibration with covariates.** The two calibration scenarios carry their covariates (`v3b1_facts.json`): sanriku2026
is the reference (0, 0, 1) and shingu2025 gets its own, so the joint fit no longer has to use one road load and one
car share for a far-field urban case and a near-field rural one. Result: nll 254.100 (the earlier fit without covariates and with the first CTM: 256.326); Shingu's car share is now fitted at 52.2% (survey 55%) instead of the shared 68%.

A correction made during this work: the fit compared both surveys' car shares with sanriku2026's simulated share, so Shingu's car covariate could not enter it. Each source's car share now comes from its own scenario (`calibrate.fit_mode_queue`; v3b-0's pinned file keeps its single share and is unchanged).

**Queue gate (provisional; needs a decision).** The PLAN's gate compares the queue with M5's SUMO runs in the showcase
towns; M5 moved to V3.1. Meanwhile: the model's car congestion share against the tuning data, within sampling error
(two-sided binomial p >= 0.05): sanriku2026 50.4% against 51% of 85 (p = 1.0) and shingu2025 7.2% against 1 of 31 (p = 0.72): **provisional pass**. Both are fitted statistics, so this checks that one clearance time and the covariates can carry both scenarios, not the queue's physics. Tohoku 2011 (34% of car evacuees in congestion) is not simulated (catastrophic near field). Mean car queue delays under the 2025 Kamchatka warning (operator's products): JP-SANRIKU 3.0 minutes, JP-KII 8.8, JP-BOSO 1.2, JP-HOKKAIDO-E 5.4; Hawaii 143 (Kawaihae) to 406 (Honolulu), from decision 8's x12.5. Whether to keep this gate until M5's SUMO runs is decision B4.

## M3: the behaviour-driven cost

`cost.py` (v3c-1) is V1's scorer with two inputs replaced, for JP and US zones at thresholds k = 2 and 3:

- **Exposure** replaces 1(l < k): the share of the zone's people still exposed (at home or en route, queued cars
  included), from the behaviour model under the agent's products. Before arrival it is the share at the arrival time
  T_z (so V1's page normalisation still applies); after arrival the share at each minute, which is what makes a
  premature cancellation costly. k = 2 uses the standard zone, k = 3 the whole maximum-class zone. Normalised to the
  attainable range, (x - x_best) / (x_none - x_best) clipped to [0, 1], with x_none the exposure without products
  and x_best under a major warning from the page on (decision B1; the PLAN's x / x_none is the option "plan").
- **Evacuation burden** replaces (A_zk / 60) 1(l >= k): evacuees away from home times D2's 2.77e-6 de per
  evacuee-hour times (1 + shadow ratio), on the minutes V1 counts as needless (JP shadow 1.0, D2's S = 2; US 11.5).
- **Lethality (M4) is pluggable**: given a zone's flooded cells (population, stratum, first-flooding time, depth,
  speed) and a lethality function L(D, U), the k = 2 and 3 life-safety terms become sum P x_stratum(T) L(D, U).
- k = 1 and INTL zones keep V1's inputs; `behaviour="v1fixed"` keeps them everywhere.
- Queue vehicle-hours are reported, not charged again (decision 10, A).

`TrackSettings(covariates=True)` applies M2's zone covariates (`exposure_v3e1.json`). Runtime on a laptop:
`score_products_v3` took 1.3 to 2.2 s per event of data/v1 (the products and the idle reference) at 20,000 people per
zone.

**M3 gates** (`python -m tsunamisim_v3.gates --out data/v3/m3_gates.json`):

1. **Exactness**: with `v1fixed` the track reproduces v1c-1 to the last digit. **Pass**: 203 episodes (the 29 events of data/v1 under the operator's products, no products and a major warning everywhere from the page, plus random product lists), 0 differ.
2. **Monotonicity**: under model B each JP and US zone's life-safety cost must not rise when a product comes
   earlier (issue at 3, 15, 30, 60 or 120 minutes, or never), when it is higher (none, advisory, warning, major, at
   3 and 30 minutes) or when its cancellation comes later (30 minutes before arrival to 6 hours after, or never),
   on every event of data/v1 that floods the zone. **FAIL** (final parameters, covariates on, 20,000 people per zone, seed 20261223;
   `data/v3/m3_gates.json`):

   | Chain | Chains | Violating | Steps down | Largest step (de) |
   |---|---|---|---|---|
   | earlier | 594 | 5 | 9 | 0.0040 |
   | higher | 594 | 5 | 5 | 0.0011 |
   | no premature cancellation | 594 | 0 | 0 | 0 |

   Every violation is in a US zone (Hilo, Kahului, Pago Pago) under the far-field Tohoku 2011 and Kamchatka 2025
   events; the 202 JP zone-event pairs of each kind (606 chains) are all monotone. Two mechanisms, found by rerunning
   eight of the ten chains with each switched off (`mono_diag2.py` in the build notes): (1) under the US shadow load
   (x12.5, uncalibrated, decision 8) a level-3 product also evacuates the extreme zone, whose cars join the standard
   zone's hours-long queues, so a few more of the standard zone are still en route at arrival (with the US load at
   JP's, every level-3 and "higher" chain is monotone); (2) evacuees go home when their dwell runs out (median 4 hours),
   so before an arrival 7 to 10 hours away an earlier warning leaves slightly more people at home at arrival (with
   returns off, the level-2 chain is monotone). With both off, all eight are monotone (the other two are the same zones and events). The steps are small (at most
   0.004 de, against event costs of 1 to 200 de), but the gate is hard: it is reported as failed and not loosened
   (decision B2). An earlier run on the M1-only fit with the first CTM and no covariates also failed (3 chains, 0.011
   de, mechanism 2).

**The track next to V1** (all 29 events of data/v1 under the operator's products; v3b-1, attainable normalisation, covariates on; events where either cost is at least 1 de):

| Event | V1 C (de) | V1 idle | Track C | Track miss | Track burden | Track idle | Queue vehicle-hours |
|---|---|---|---|---|---|---|---|
| 2006-11-15-kuril | 0.08 | 0.02 | 2.68 | 0.02 | 2.66 | 0.02 | 13,366 |
| 2007-08-15-pisco | 0.04 | 0.00 | 2.16 | 0.00 | 2.16 | 0.00 | 10,473 |
| 2009-09-29-samoa | 3.44 | 0.51 | 6.56 | 0.27 | 6.29 | 0.51 | 20,056 |
| 2010-02-27-maule | 64.18 | 7.55 | 62.95 | 0.97 | 61.98 | 7.55 | 196,099 |
| 2011-03-11-tohoku | 204.09 | 198.75 | 128.93 | 80.92 | 48.01 | 190.12 | 274,177 |
| 2012-10-28-haida-gwaii | 6.72 | 0.02 | 24.45 | 0.00 | 24.45 | 0.02 | 256,946 |
| 2013-02-06-santa-cruz | 1.88 | 0.01 | 2.26 | 0.00 | 2.26 | 0.01 | 2,758 |
| 2014-04-01-iquique | 7.10 | 1.21 | 11.21 | 0.57 | 10.64 | 1.21 | 10,660 |
| 2015-09-16-illapel | 54.58 | 45.61 | 63.68 | 13.24 | 50.44 | 45.61 | 11,072 |
| 2021-03-04-kermadec | 3.75 | 0.00 | 3.75 | 0.00 | 3.75 | 0.00 | 0 |
| 2022-09-19-michoacan | 1.57 | 0.02 | 1.57 | 0.00 | 1.56 | 0.02 | 0 |
| 2023-12-02-mindanao | 5.56 | 0.00 | 5.56 | 0.00 | 5.56 | 0.00 | 0 |
| 2025-07-29-kamchatka | 156.59 | 13.71 | 99.37 | 0.88 | 98.49 | 13.71 | 266,893 |
| 2025-10-10-davao | 5.18 | 0.00 | 5.18 | 0.00 | 5.18 | 0.00 | 0 |
| 2025-12-08-aomori | 2.87 | 0.00 | 5.30 | 0.00 | 5.30 | 0.00 | 8,393 |
| 2026-04-20-sanriku | 5.13 | 0.00 | 4.76 | 0.00 | 4.76 | 0.00 | 9,184 |
| 2026-06-07-sarangani | 14.81 | 0.15 | 14.87 | 0.02 | 14.85 | 0.15 | 303 |

All 29 events: V1 539.3 de, track 446.9 de. Parameters SHA-256 b277ab78aa18.

The track is below V1 on the two largest events (Tohoku 2011: 128.9 against 204.1; Kamchatka 2025: 99.4 against
156.6) and above it on US false alarms, where the evacuation burden carries the x11.5 shadow ratio (Haida Gwaii 2012:
24.4 against 6.7). These are descriptive: the track is secondary and has no gate of its own against V1.

## Decisions

Pending PLAN decisions, applied provisionally at the recommended option (each one switch):

| Decision | Applied | Switch |
|---|---|---|
| 3 regional gate | A: prefecture breakdown descriptive now (HO-2's tables are pooled, so B is not possible on it) | `ho2.py` |
| 5 Miyagi and Shingu | A: keep both | `calibrate.py` sources |
| 8 US shadow | A: x12.5, marked uncalibrated | `Params.load_mult["US"]`, `cost.SHADOW_RATIO` |
| 9 non-car congestion visibility | A: 0.5 | `Params.v_seen_walk` |
| 10 queue cost | A: per person-hour in a queue (no extra charge) | `cost.py` |

New decisions from this work are listed with options and recommendations in the hand-back report and repeated here:

| | Decision | Options | Recommended | Applied now |
|---|---|---|---|---|
| B1 | Miss normalisation of model B | (A) attainable range, (x - x_best) / (x_none - x_best): a major warning from the page scores 0; (B) the PLAN's x / x_none: even a perfect warning keeps about three quarters of the zone at home, so the miss barely moves with the products (Tohoku, provisional parameters: 212.4 against V1's 204.1); (C) report both | A | A |
| B2 | M3 monotonicity failure ("earlier" and "higher"; 10 of 1,782 chains, all in Hawaii and American Samoa, largest step 0.004 de; JP 0 of 606) | (A) restate the gate for the calibrated part: JP zones (all 606 chains monotone), and record the US chains; (B) change the model: evacuees stay away while their level is a warning or higher (the dwell clock starts at the downgrade), US zones keep V1's inputs until the HDOT study calibrates the shadow load (decision 8), then refit and rerun the gate; (C) keep the gate and the track fails M3 until the model changes | B: a cost that charges an earlier or higher warning more teaches an agent to delay or lower far-field warnings; the fatigue returns can stay as a reported sensitivity | none (gate reported as failed) |
| B3 | Population gate (2) failure (Saitama +1.14%, Nara -1.04%) | (A) accept: the misses come from the check's equal split of shared 1 km squares, the zone extents use 500 m cells, and the calibration prefectures are within 0.04%; (B) redefine (2) with an area-weighted split from municipal boundaries, a new source, and rerun; (C) drop the M2 covariates and use the M1-only v3b-1 fit (nll 256.3, sampling gate passes) | A | A (everything downstream is provisional on it) |
| B4 | Queue gate without SUMO (M5 moved to V3.1) | (A) provisional gate: the CTM's car congestion shares within the tuning sampling error (passes: sanriku2026 50.4% vs 51%, p = 1.0; Shingu 7.2% vs 3.2%, p = 0.72), with SUMO in V3.1; (B) hold the queue as unvalidated and report the point queue next to it; (C) wait for M5 | A | A |
| B5 | INTL zones and k = 1 keep V1's inputs | (A) keep (the model is calibrated on Japanese residents only); (B) apply the JP model to INTL zones uncalibrated | A | A |
| B6 | Road load reference in the US | (A) within the US (all Hawaii zones), so the level stays decision 8's x12.5 and the covariate only ranks Hawaii's zones; (B) sanriku2026 for both countries (Hawaii 1.2 to 4.8 on top of x12.5: Honolulu's mean car queue delay 1,700 minutes under the 2025 Kamchatka warning); (C) no road covariate in the US | A | A |
| B7 | JP shadow ratio in the evacuation burden | (A) 1.0 (D2's S = 2); (B) 0 (no shadow in Japan) | A | A |
| B8 | Car-use coefficient C_CAR | (A) 1: a census logit difference moves the evacuation car logit one for one (Shingu: car shift -0.166, model 52.2% against the survey's 55%, n = 20); (B) fit it from Miyagi against Sanriku (two points); (C) 0.5 | A | A |
| B9 | Within-country references for car use and distance | (A) within each country (the census definitions and distance methods differ); (B) one reference with a method correction | A | A |
| B10 | Municipal issue lag | (A) 10 minutes [A] (no source gives issue times; FDMA bounds it from above; Hamamatsu 0, Shingu 71); (B) 0; (C) 30 (both reported as HO-2 no-refit variants) | A | A |
| B11 | Advisory "other" areas and g1 = g2 | (A) "other", "seaward" and "not set" cover no residents at advisory; receipt at advisory equals warning's; (B) count "other" as the hazard-map zone | A | A |
| B12 | Exposure in the cost: D2's E values or M2's populations | (A) keep D2's E values (the track stays comparable with v1c-1; M2's populations feed only the covariates); (B) switch to M2's (Japan's in-zone populations are lower: JP-BOSO 0.35 million against D2's 1.2 million), a new cost version | A now, B with V3's cost release | A |
| B13 | GSI elevation tiles | (A) pin the derived land mask (500 KB) with each source tile's SHA-256; (B) pin the 1,411 tiles (110 MB) | A | A |
| B14 | Repository size | (A) keep the M2 sources in git (46 MB: 20 MB census mesh, 8.2 MB OSM crossings, 4.7 MB + 1.9 MB Hawaii zones); (B) move the large sources to the Hugging Face dataset and keep the SHA-256 in the manifest | A for this branch; B if the maintainer wants a small repository | A |
| B15 | OSM extract provenance | (A) accept the one-off extracts from two public Overpass instances (overpass.openstreetmap.fr, VK's maps.mail.ru; overpass-api.de did not answer), with the query and base times recorded; (B) re-extract from a dated Geofabrik file for exact reproducibility | A | A |
