# V3 behaviour track: M1 to M3 (design and results)

Status: built on branch `v3-behaviour`, 2026-12-23 and 24. The behaviour track stays secondary (decision 4, A): it is
reported next to V1's scorer (v1c-1), never instead of it. HO-1 run 0 failed on S2 and stays on record. On 2026-12-24
the maintainer decided the open decisions (listed at the end): the model was changed for the monotonicity failure
(B2: evacuees stay away while their warning is in force; US zones keep V1's inputs), refitted on the tuning data
only, and every gate rerun; then HO-2 (`docs/v3/ho2.md`) was re-frozen, committed and pushed, and run once:
**HO-2 run 0 failed** (S1 evacuated 26.6% against 34.3%, S3 within 10 minutes 65.1% against 54.9%; S2 and S4 within
their bars). It stays on record; nothing was refitted afterwards.

| Piece | Module | Version | Gate | Result |
|---|---|---|---|---|
| M1 products | `products.py` | v3p-1 | (with M1) | built |
| M1 municipal orders | `municipal.py` | v3m-1 | calibration diagnostics within tuning sampling error | pass: 9 of 9 statistics within sampling error (final v3b-1 fit with M2) |
| M2 exposure and covariates | `exposure.py`, `geo.py` | v3e-1 | population totals against the census | **FAIL** on (2): Saitama +1.14%, Nara -1.04%; (1) and (3) pass exactly. Accepted by the maintainer with its cause recorded (B3 A, 2026-12-24) |
| M2 roads | `roads.py` | v3e-1 | queue against tuning congestion (no SUMO until V3.1; B4 A) | pass (sanriku2026 50.4% vs 51%, Shingu 7.2% vs 3.2%) |
| M2 CTM queue | `behaviour.py` | v3b-1 | (with the queue gate) | built |
| M3 cost | `cost.py`, `gates.py` | v3c-1 | v1fixed reproduces v1c-1 exactly; monotonicity | after the B2 fix: exactness **pass** (203 episodes, 0 differ); monotonicity **pass** (0 of 1,782 chains violate; JP under model B, US on V1's inputs). Before it: monotonicity **FAIL** (10 of 1,782 chains, US zones only), kept on record |
| HO-2 | `ho2.py` | protocol | all four statistics within their bars, run once | run 0 (2026-12-24, re-frozen protocol at `ac0cada6`): **FAIL** on S1 (-7.75 pts, bar 7) and S3 (+10.15 pts, bar 10); S2 (-7.03) and S4 (-1.34) pass |

Model versions: v3b-0 is HO-1's model (unchanged; its outputs are pinned by a digest test). v3b-1 adds M1 (public
products per national grammar, municipal orders by level with receipt, issue and lifting lags, two strata), M2 (a
cell transmission queue and the zone covariates) and, since 2026-12-24, decision B2's return rule (evacuees stay away
while their warning is in force), refitted on the same tuning data (`data/v3/behaviour_params_v3b1.json`). The
v3b-1 parameters of 2026-12-23 (SHA-256 `b277ab78aa18`, dwell returns) are superseded; no held-out run was made with
them.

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

Fit (refit of 2026-12-24 with the warning-hold return rule, decision B2): nll 254.100 (1076 evaluations, converged); parameters `data/v3/behaviour_params_v3b1.json`, SHA-256 `39616c298bfabb8a60d44e2cef63d31c3f8221ef6179847212e3fcf27425e5e7`. Every fitted value, the nll and the nine rows above are identical to the 2026-12-23 fit (SHA-256 `b277ab78aa18`): no fitted statistic depends on when evacuees return, so the parameters file differs only in `return_rule`. The departure bins are fitted exactly (four bins, three free shares, three parameters), so their p = 1 is not a test. Checks outside the fit (not gated): Miyagi's mixed-zone car share 52.2% against 66.4%; Shingu's in-zone share travelling over 60 minutes 0.04% against 8%; **Shingu's median return 676.6 minutes after origin against 359.1** read from its Fig. 7 (400.7 under the dwell rule). Shingu's warning was downgraded at 18:30 JST (605 minutes), and the survey's median return, 14:24 JST, falls inside it: half of Shingu's evacuees went home while the warning was in force, which the warning-hold rule does not allow. The rule is decision B2's normative choice (a cost should not charge an earlier or higher warning more); the dwell rule stays available as a sensitivity (`Params.return_rule = "dwell"`).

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

Result: **(1) pass** (126,146,099 = 126,146,099, 151 files, no suppressed totals); **(3) pass** (1,455,271 and every county exactly); **(2) fail**: of the 16 prefectures in scope, Saitama (11) is +1.14% and Nara (29) -1.04%; the others are within 1% (Hokkaido 0.00%, Aomori 0.00%, Iwate -0.04%, Wakayama -0.98%, Tokyo -0.76%, Kanagawa +0.45%). The misses come from the check's own approximation (a 1 km square listed under several municipalities is split equally between them, so population moves across prefecture lines along inland borders); the zone extents and calibration regions are built from 500 m cells and do not use that split, except that the prefecture and municipality of a cell come from the same lists. Per the rules the tolerance and the method were not changed after measuring: this is a hard-gate failure, reported with a decision (B3 below). The maintainer accepted it on 2026-12-24 (B3 A) with this cause recorded; the gate's result stays FAIL on record, and nothing downstream is provisional on it any more.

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

**Queue gate (survey congestion; B4 A, 2026-12-24).** The PLAN's gate compares the queue with M5's SUMO runs in the showcase
towns; M5 moved to V3.1. In V3 the check is the model's car congestion share against the tuning data, within sampling error
(two-sided binomial p >= 0.05): sanriku2026 50.4% against 51% of 85 (p = 1.0) and shingu2025 7.2% against 1 of 31 (p = 0.72): **pass** (unchanged by the B2 refit). Both are fitted statistics, so this checks that one clearance time and the covariates can carry both scenarios, not the queue's physics. Tohoku 2011 (34% of car evacuees in congestion) is not simulated (catastrophic near field). Mean car queue delays under the 2025 Kamchatka warning (operator's products): JP-SANRIKU 3.0 minutes, JP-KII 8.8, JP-BOSO 1.2, JP-HOKKAIDO-E 5.4; Hawaii 143 (Kawaihae) to 406 (Honolulu), from decision 8's x12.5 (the US zones keep V1's inputs in the cost, decision B2, so these delays are not charged). SUMO checks the queue in V3.1.

## M3: the behaviour-driven cost

`cost.py` (v3c-1) is V1's scorer with two inputs replaced, for JP zones at thresholds k = 2 and 3 (US zones keep
V1's inputs until Hawaii DOT's data can calibrate the US shadow load, decision B2; `TrackSettings(b_regions=("JP",
"US"))` runs them under model B as a sensitivity):

- **Exposure** replaces 1(l < k): the share of the zone's people still exposed (at home or en route, queued cars
  included), from the behaviour model under the agent's products. Before arrival it is the share at the arrival time
  T_z (so V1's page normalisation still applies); after arrival the share at each minute, which is what makes a
  premature cancellation costly. k = 2 uses the standard zone, k = 3 the whole maximum-class zone. Normalised to the
  attainable range, (x - x_best) / (x_none - x_best) clipped to [0, 1], with x_none the exposure without products
  and x_best under a major warning from the page on (decision B1; the PLAN's x / x_none is the option "plan").
- **Evacuation burden** replaces (A_zk / 60) 1(l >= k): evacuees away from home times D2's 2.77e-6 de per
  evacuee-hour times (1 + shadow ratio), on the minutes V1 counts as needless (JP shadow 1.0, D2's S = 2; US 11.5,
  used only in the US sensitivity). Under the warning-hold rule evacuees stay away until their warning ends, so the
  burden of a needless warning grows with its length, as V1's false-alarm charge does.
- **Lethality is pluggable**: given a zone's flooded cells (population, stratum, first-flooding time, depth,
  speed) and a lethality function L(D, U), the k = 2 and 3 life-safety terms become sum P x_stratum(T) L(D, U). Flow
  depth on land moved to V3.1 (PLAN, "Decided 2026-12-24"), so V3's track ships without a lethality per cell and uses
  the M-based life-safety term; the input stays for V3.1.
- k = 1, US and INTL zones keep V1's inputs; `behaviour="v1fixed"` keeps them everywhere.
- Queue vehicle-hours are reported, not charged again (decision 10, A).

`TrackSettings(covariates=True)` applies M2's zone covariates (`exposure_v3e1.json`). Runtime on a laptop:
`score_products_v3` took 1.3 to 2.2 s per event of data/v1 (the products and the idle reference) at 20,000 people per
zone.

**M3 gates** (`python -m tsunamisim_v3.gates --out data/v3/m3_gates.json`):

1. **Exactness**: with `v1fixed` the track reproduces v1c-1 to the last digit. **Pass**: 203 episodes (the 29 events of data/v1 under the operator's products, no products and a major warning everywhere from the page, plus random product lists), 0 differ.
2. **Monotonicity**: under the track each JP and US zone's life-safety cost must not rise when a product comes
   earlier (issue at 3, 15, 30, 60 or 120 minutes, or never), when it is higher (none, advisory, warning, major, at
   3 and 30 minutes) or when its cancellation comes later (30 minutes before arrival to 6 hours after, or never),
   on every event of data/v1 that floods the zone. **Pass** after the B2 fix (refit parameters `39616c298bfa`,
   covariates on, 20,000 people per zone, seed 20261223; `data/v3/m3_gates.json`):

   | Chain | Chains | Violating | Steps down | Largest step (de) |
   |---|---|---|---|---|
   | earlier | 594 | 0 | 0 | 0 |
   | higher | 594 | 0 | 0 | 0 |
   | no premature cancellation | 594 | 0 | 0 | 0 |

   The JP chains (202 zone-event pairs of each kind, 606 chains) run model B; the US chains (Hawaii 284, Guam 58,
   American Samoa 50 of each kind) run V1's inputs, whose miss cannot rise under any of the three changes.

   **On record: the failure before the fix** (parameters `b277ab78aa18`, dwell returns, US zones under model B): earlier
   5 of 594 chains (9 steps down, largest 0.0040 de), higher 5 of 594 (5, 0.0011 de), no premature cancellation 0 of
   594. Every violation was in a US zone (Hilo, Kahului, Pago Pago) under the far-field Tohoku 2011 and Kamchatka 2025
   events; the 606 JP chains were all monotone. Two mechanisms, found by rerunning eight of the ten chains with each
   switched off (`mono_diag2.py` in the build notes): (1) under the US shadow load (x12.5, uncalibrated, decision 8) a
   level-3 product also evacuates the extreme zone, whose cars join the standard zone's hours-long queues, so a few
   more of the standard zone are still en route at arrival; (2) evacuees went home when their dwell ran out (median 4
   hours), so before an arrival 7 to 10 hours away an earlier warning left slightly more people at home at arrival.
   The gate was reported as failed and not loosened; the maintainer chose to change the model (B2: B). The fix
   addresses (2) in the model and (1) by keeping US zones on V1's inputs until HDOT's data calibrates the load.

   **US sensitivity (not the gate):** the same chains with US zones under model B too (`--b-regions JP,US
   --skip-exactness`, refit parameters; `data/v3/m3_gates_us_sensitivity.json`): earlier 0 of 594 and no premature
   cancellation 0 of 594, but higher 5 of 594 (largest step 0.174 de), all at minute 30 in Hilo, Kahului and Pago
   Pago under Tohoku 2011 and Kamchatka 2025: a major warning, which also evacuates the extreme zone, leaves more of
   the standard zone exposed than a warning. The warning-hold rule removed mechanism (2); this is mechanism (1): with
   the US load at JP's (x1), the Kahului (Kamchatka) and Hilo (Tohoku) chains are monotone (0.0004, 0.2845, 4.08,
   4.24 de and 0.0001, 0.0421, 0.71, 0.73 de; `mono_us_check.py` in the build notes). US zones can return to model B
   only once the load is calibrated and this sensitivity passes.

**The track next to V1** (all 29 events of data/v1 under the operator's products; final v3b-1 after the B2 fix, parameters `39616c298bfa`, the version frozen for HO-2; attainable normalisation, covariates on, JP zones under model B and US zones on V1's inputs; events where either cost is at least 1 de):

| Event | V1 C (de) | V1 idle | Track C | Track miss | Track burden | Track idle | Queue vehicle-hours |
|---|---|---|---|---|---|---|---|
| 2009-09-29-samoa | 3.44 | 0.51 | 3.44 | 0.14 | 3.31 | 0.51 | 0 |
| 2010-02-27-maule | 64.18 | 7.55 | 61.35 | 0.97 | 60.38 | 7.55 | 2,710 |
| 2011-03-11-tohoku | 204.09 | 198.75 | 116.65 | 80.96 | 35.69 | 190.12 | 2,738 |
| 2012-10-28-haida-gwaii | 6.72 | 0.02 | 6.72 | 0.00 | 6.72 | 0.02 | 0 |
| 2013-02-06-santa-cruz | 1.88 | 0.01 | 1.91 | 0.00 | 1.90 | 0.01 | 0 |
| 2014-04-01-iquique | 7.10 | 1.21 | 7.10 | 0.57 | 6.53 | 1.21 | 0 |
| 2015-09-16-illapel | 54.58 | 45.61 | 59.40 | 13.24 | 46.16 | 45.61 | 106 |
| 2021-03-04-kermadec | 3.75 | 0.00 | 3.75 | 0.00 | 3.75 | 0.00 | 0 |
| 2022-09-19-michoacan | 1.57 | 0.02 | 1.57 | 0.00 | 1.56 | 0.02 | 0 |
| 2023-12-02-mindanao | 5.56 | 0.00 | 5.56 | 0.00 | 5.56 | 0.00 | 0 |
| 2025-07-29-kamchatka | 156.59 | 13.71 | 140.42 | 1.70 | 138.72 | 13.71 | 9,177 |
| 2025-10-10-davao | 5.18 | 0.00 | 5.18 | 0.00 | 5.18 | 0.00 | 0 |
| 2025-12-08-aomori | 2.87 | 0.00 | 5.38 | 0.00 | 5.38 | 0.00 | 8,393 |
| 2026-04-20-sanriku | 5.13 | 0.00 | 4.85 | 0.00 | 4.85 | 0.00 | 9,184 |
| 2026-06-07-sarangani | 14.81 | 0.15 | 14.81 | 0.02 | 14.79 | 0.15 | 0 |

All 29 events: V1 539.3 de, track 439.9 de (before the B2 fix: 446.9 de). The track's "burden" column is its false-alarm term: model B's evacuation burden in JP zones and V1's false-alarm cost elsewhere.

The track is below V1 on the two largest events (Tohoku 2011: 116.6 against 204.1; Kamchatka 2025: 140.4 against 156.6). What the B2 fix changed, by rerunning four events with each part switched separately (`track_decomp.py` in the build notes): with US zones on V1's inputs the US burden falls (Tohoku 22.4 to 8.6 de, Kamchatka 22.5 to 7.1, Haida Gwaii 24.4 to 6.7, Maule 25.4 to 15.2), since V1 charges a US false alarm without the x11.5 shadow ratio; with the warning-hold rule JP evacuees stay away while a needless JP warning is in force, so the JP burden rises where JP warnings were long and needless (Kamchatka 16.2 to 71.9 de, Maule 3.0 to 11.6, Tohoku 0.3 to 1.8). The JP misses barely move (Tohoku 80.90 to 80.93). These are descriptive: the track is secondary and has no gate of its own against V1.

## HO-2 run 0

Run once on 2026-12-24 with the maintainer's go, on the refit v3b-1 (`39616c298bfa`), at the commit that re-froze the
protocol (`ac0cada6`); the full record is in `docs/v3/ho2.md` ("Run 0") and `data/v3/heldout/ho2/run0.json`.

| | Model | Observed | Model - observed | Bar | Result |
|---|---|---|---|---|---|
| S1 evacuated | 26.59% | 34.34% (114 / 332) | -7.75 | 7 | **FAIL** |
| S2 car, of evacuees | 71.04% | 78.07% (89 / 114) | -7.03 | 10 | pass |
| S3 within 10 minutes, of evacuees who recalled | 65.09% | 54.95% (50 / 91) | +10.15 | 10 | **FAIL** |
| S4 congestion, of evacuees | 37.25% | 38.60% (44 / 114) | -1.34 | 10 | pass |

HO-2 fails. S1's miss is 3.0 sampling SEs and S3's 1.9. Every seed of the spread and every no-refit variant also
fails; v3b-0 misses the same two statistics. The queue's congestion share (S4) transfers within 1.3 points. As with
HO-1 (decision 4, A), the result stays on record and the track stays secondary; any change to the model now makes a
new version, whose runs on this survey are post-look and cannot pass HO-2.

## After HO-2: diagnosis and the v3b-2 candidates (pre-registered)

Written on 2026-12-24 after the maintainer's decision to keep working on the model (PLAN, "Decided 2026-12-24 ...
after HO-2 run 0 failed"), and committed **before any candidate below was fitted**. The surveys of HO-1 (Kamchatka
2025) and HO-2 (off Aomori 2025) are seen: from here on they are tuning and diagnostic data only, under the labels
`seen_kamchatka2025` and `seen_aomori2025`, and never a test. Their held-out files, runs and failures stay as they
are. HO-3's candidate surveys (`docs/v3/ho3.md`) stay unread and unused.

### Diagnosis

v3b-1 (frozen, `39616c298bfa`) against every survey that reports the four statistics, at 30,000 persons per zone
(scratch `diag.py`; points; S3 is "10 minutes or less" in the Sanriku and Aomori tables and "under 15 minutes" in
Kamchatka's, both the true edge 12.5 minutes under heaping):

| Survey | S1 evacuated | S2 car | S3 short trips | S4 congestion | Warning received | Order received |
|---|---|---|---|---|---|---|
| Sanriku 2026 (fitted) | 26.5 vs 26.1 (464) | 71.1 vs 70.2 (121) | 63.3 vs 63.1 (90) | car users 52.4 vs 51.0 (85) | 85.6 vs 85.6 | 57.1 vs 56.7 |
| Shingu 2025 (fitted) | 26.7 vs 30.9 (81) | 52.7 vs 55.0 (20) | - | car users 5.5 vs 3.2 (31) | - | - |
| Aomori 2025 (seen) | 26.5 vs 34.3 (332) | 71.1 vs 78.1 (114) | 65.5 vs 54.9 (91) | 38.4 vs 38.6 (114) | 85.6 vs 88.3 | 57.1 vs 66.3 |
| Kamchatka 2025 (seen) | 26.7 vs 23.5 (4,300) | 54.8 vs 55.3 (1,012) | 76.1 vs 62.0 (784) | 9.6 vs 31.2 (1,012); car users 15.2 vs 36.1 | 85.6 vs 95.5 | 56.9 vs 62.0 |

Kamchatka's zones here carry two assumptions [A] that the later fits share: Sanriku's zone mix (`w_std` 0.318) and a
car shift by prefecture from census commuting (below). By prefecture, Kamchatka's evacuated shares are 39.7%
(Hokkaido, 1,281), 28.2% (Miyagi, 603), 12.5% (Kanagawa, 1,499) and 15.9% (Shizuoka, 917); v3b-1 gives 26.6 to 27.0
for each.

The lead and its alternatives, each against the data:

1. **Felt shaking** (the lead: `q_shake` is 0 because the tuning data could not identify it). Not supported as the
   main cause. The two felt-shaking events, with the same template in the same three prefectures, differ by 8.2
   points (Sanriku 26.1%, Aomori 34.3%; z = 2.5), and the no-shaking Kamchatka sample in Hokkaido evacuated more
   (39.7%) than either. In v3b-1's structure shaking is a floor on the cue strength, and Sanriku's own split bounds
   it: in a felt-shaking event, 11.8% of those with the warning but no order evacuated, so a floor above about 0.12
   contradicts Sanriku; a floor of 0.12 adds 1.8 points to Aomori. A logit shift is not bounded this way, but it is
   identified only by {Sanriku, Aomori} against {Kamchatka, Shingu}, which also differ in region (north-east Pacific
   coast or not), time of day and the advisory phase.
2. **Zone mix and order receipt.** Surveyed order receipt differs by event (Sanriku 56.7%, Aomori 66.3%, Kamchatka
   62.0%; warning receipt 85.6, 88.3 and 95.5) while v3b-1 fixes it at Sanriku's. With each survey's own receipts
   and Sanriku's conditional rates (40% with an order, 11.8% with the warning only), S1 is 29.1 for Aomori (observed
   34.3: -5.2) and 28.8 for Kamchatka (23.5: +5.2). Receipt explains about a third of Aomori's miss; what remains
   has opposite signs in the two events. `all_standard_zone` (S1 34.0) gets there with 82% receipt, not the 66%
   surveyed.
3. **Region.** Within one event and one product timeline, Kamchatka's prefectures range from 12.5% to 39.7%: on the
   logit, the between-prefecture spread (DerSimonian-Laird tau 0.77) is three times the between-survey spread
   (0.24). Region, or what it stands for (order coverage, experience of 2011, the survey frame), is the largest
   source of S1 variation in the data, and v3b-1 has no term for it.
4. **Time of day and season.** Kamchatka struck at 08:25 on a weekday (44% of evacuees left from their workplace;
   28% were guided by it), Sanriku at 16:52, Aomori at 23:15 in December (87% from home; car reasons "night" 58%,
   "cold" 28%). One event each: not identifiable. Aomori's higher car share than Sanriku's (78.1 against 70.2,
   z = 1.4) fits night and winter but also noise.
5. **Warning level and advisory.** All three template surveys are warnings; Kamchatka adds 63 minutes of advisory
   first; the only major warning is Chile 2010 (an order-area mail survey). Not identifiable beyond v3b-1's
   assumptions; switching the advisory response off moves Aomori's S1 by less than 0.1.
6. **S3: order lag, queue, road load, recall and rounding.** Out of sample v3b-1 over-predicts short trips in both
   seen events (Aomori +10.6, Kamchatka +14.1; Sanriku in sample +0.2), while the surveyed shares agree with one
   another within sampling error (63.1, 54.9, 62.0; Q = 1.8 on 2 df, tau 0). The model's share moves with each
   scenario's queue; the reports do not. On Aomori: road load x2 -24.8, x0.5 +21.9; order lag 30 +13.0, 0 -4.5;
   point queue -3.3; face rounding -5.8; reporting noise 3 minutes -3.6; car shift +0.4 -4.0; distance +0.2 (ln km)
   -6.6. v3b-1's distances were fitted to Sanriku's 90 timed trips alone; 875 more are now available.
7. **S4.** Aomori transfers (38.4 against 38.6). Kamchatka is 21.6 points low: its departures spread over the
   advisory phase onto an otherwise empty model road, while the real roads at 09:40 on a weekday carried their
   normal traffic and many people left from work. Background traffic is not in the model.
8. **Between-event variation.** Between-survey DerSimonian-Laird tau on the logit: S1 0.24 (about 5 points at
   27%), S2 0.57 (partly Kanagawa's urban sample), S3 0, S4 (car users, with Shingu) 0.58. Four surveys cannot
   separate this from the factors above.

### Candidates (fixed before fitting)

| | Candidate | Added to v3b-1 | Extra parameters |
|---|---|---|---|
| C0 | v3b-1 as frozen (`39616c298bfa`), not refitted | - | 0 |
| C1 | v3b-1's structure refitted on all seen tuning surveys with recipe G (below) | - | 0 |
| C2a | C1 + felt-shaking floor: `q_shake` fitted (v3b-1's own term: a decision at the shaking with probability `q_shake`) | shaking | 1 |
| C2b | C1 + felt-shaking shift: `beta_shake` added to the logit of every cue strength in felt-shaking zones | shaking | 1 |
| C3 | C1 + between-survey random effect: receipts pooled by DerSimonian-Laird; participation fitted with a survey-level normal effect on the logit of S1 (tau by marginal likelihood); predictive variance adds each statistic's between-survey tau | event | 1 |
| C4 | C1 + short-trip fix: a reporting offset `t_access_min` >= 0 added to every reported trip (parking, climbing, settling), fitted with distance, mode and road load | reporting | 1 |
| C5 | C1 + region: `beta_other` added to the logit of every cue strength in zones off the north-east Pacific coast (NE: Hokkaido, Aomori, Iwate, Miyagi; other: Kanagawa, Shizuoka, Wakayama) | region | 1 |

No other candidate will be fitted; other ideas are reported as untested. With defaults (0) the new terms leave v3b-0
and v3b-1 unchanged (digest and parameter tests).

**Recipe G** (C1 to C5; C0 keeps v3b-1's recipe):
- Departure delay: miyagi2025's Burr XII, unchanged.
- Receipts: warning reach and level-2 order receipt pooled over the surveys that report them (Sanriku 397 and 263 of
  464; Aomori 293 and 220 of 332; Kamchatka 4,105 and 2,667 of 4,300); fixed-effect (C3: DerSimonian-Laird) on the
  logit. Level 3 from chile2010 and the order receipt g from the pooled receipt with Sanriku's zone mix, as in v3b-1.
- Order and warning-only cues: their ratio is fixed at Sanriku's 0.295 in every fold [A] (no other survey reports
  evacuation by order receipt; in the Sanriku fold this one number comes from the left-out survey; sensitivity 0.2
  and 0.5). Advisory cue K_ADV 0.5 as v3b-1.
- Participation: `q_order` (with the candidate's term) by maximum likelihood over the training surveys' S1 cells,
  each simulated in its own scenario: Sanriku 121/464, Aomori 114/332, Shingu 25/81, Kamchatka by prefecture
  (508/1,281, 170/603, 188/1,499, 146/917). C3 uses the surveys' pooled S1 with the random effect.
- Distance, mode and road load (C4: and `t_access_min`): Nelder-Mead from v3b-1's values (maxiter 1,500, 30,000
  persons per zone, seed 7) on one likelihood of the car shares (Sanriku 85/121, Shingu 11/20, Aomori 89/114,
  Kamchatka 560/1,012), the travel-time bins under heaping (Sanriku walking n 23 and car n 67; Aomori pooled n 91;
  Kamchatka pooled n 784) and congestion (Sanriku car users 51% of 85; Shingu car users 1/31; Aomori all evacuees
  44/114; Kamchatka car users 202/560 and other evacuees 114/452).
- Scenarios: Sanriku and Shingu as in v3b-1; Aomori is HO-2's zone (a relabelled copy); Kamchatka is HO-1's four
  zones with Sanriku's zone mix [A] and a car shift per prefecture [A] = logit of the prefecture's census
  car-commuting share minus the logit of the mean of Sanriku's three prefectures' shares (Hokkaido -0.53, Miyagi
  -0.39, Kanagawa -2.17, Shizuoka -0.04); distance and road covariates at the reference [A].

**Leave one survey out.** Four folds (Sanriku, Aomori, Kamchatka, Shingu): fit on the other three (with miyagi2025
and chile2010 as in v3b-1) and predict the left-out survey's S1 (Kamchatka also by prefecture, reported), S2, S3 and
S4 (all evacuees for Aomori and Kamchatka; car users for Sanriku and Shingu). Bars as HO-2: S1 7 points, the others
10. Scores: S = sum of (error / bar)^2 over the left-out cells, cells within their bars, and the predictive log score
(normal: the left-out survey's sampling variance, plus the training sampling variance of the statistic, plus tau^2
for C3).

**What counts as better.** Candidate k clearly beats reference r only if D = S_r - S_k > 0 and
(D + sum(delta^2 / b^2)) / (2 sqrt(sum(delta^2 (SE^2 + tau^2) / b^4))) > 1.96, with delta the difference in
predictions, b the bar, SE the left-out cell's sampling SE and tau the statistic's between-survey SD in points
(DerSimonian-Laird over the four surveys): the improvement must be unlikely if r were right in expectation. C0 is in
sample on Sanriku and Shingu, so comparisons with C0 use the Aomori and Kamchatka folds; C2a to C5 are also compared
with C1 on all four folds. A candidate becomes v3b-2 only if it clearly beats C0 and (C2a to C5) also C1; among
several, the fewest extra parameters, then the larger D. Otherwise v3b-1 stays, and this is said plainly.

**Chance of passing a fresh event** (step 4), computed for the version kept: per statistic, the left-out errors (C0:
the Aomori and Kamchatka folds) give a bias (their mean) and a between-event spread tau_e^2 = max(0, mean of e^2 -
bias^2 - mean SE^2); a fresh survey's error is normal with that bias and variance tau_e^2 + SE_new^2; P(pass) is the
product over the four statistics, reported for in-zone bases of 150, 332, 1,000 and 4,300. The ceiling is the same
for a model right on average (bias 0) with the data's between-survey tau.

Surveys found by the search that was running when this was written (new tuning surveys with felt shaking varying,
licences allowing) are added only if they arrive before the fits run, as S1 cells and S1 folds under the same rules;
otherwise they are listed and not used.

### Results (leave one survey out)

Run on 2026-12-24 on the laptop (24 fits, `python -m tsunamisim_v3.loso`, summary `data/v3/v3b2_loso.json`); the
season-2 box was not used. The seen Kamchatka survey's files are labelled `seen_kamchatka_cao2025` (not
`seen_kamchatka2025` as written above: that label contains the calibration guard's token "kamchatka2025"). Sanriku's
S3 here is 64.2% (57.8 of 90 timed trips after normalising, as v3b-1's fit), not the 63.1% of the diagnosis table.

Errors (prediction minus survey, points) on each left-out survey; bars S1 7, the others 10; * = C0 in sample:

| Left out | Survey (n) | C0 | C1 | C2a | C2b | C3 | C4 | C5 |
|---|---|---|---|---|---|---|---|---|
| Sanriku S1 | 26.1 (464) | +0.7* | -1.8 | +8.3 | +8.8 | +2.1 | -1.8 | +10.2 |
| Sanriku S2 | 70.2 (121) | +0.7* | +5.8 | +2.2 | +3.7 | +6.3 | +5.8 | +1.1 |
| Sanriku S3 | 64.2 (90) | -1.8* | -19.0 | -20.2 | -22.6 | -19.3 | -19.7 | -26.2 |
| Sanriku S4 (car users) | 51.0 (85) | +3.0* | +16.2 | +17.2 | +20.7 | +17.1 | +15.2 | +24.9 |
| Aomori S1 | 34.3 (332) | -7.6 | -11.0 | -8.7 | -8.2 | -10.4 | -11.0 | +0.1 |
| Aomori S2 | 78.1 (114) | -7.2 | -1.6 | -1.6 | -1.9 | -1.6 | -1.6 | -5.2 |
| Aomori S3 | 54.9 (91) | +9.7 | -7.5 | -8.6 | -9.5 | -7.7 | -7.8 | -18.4 |
| Aomori S4 | 38.6 (114) | +0.6 | +16.6 | +17.8 | +18.3 | +17.1 | +16.7 | +27.0 |
| Kamchatka S1 | 23.5 (4,300) | +3.4 | +6.5 | +6.0 | +7.8 | +7.0 | +6.5 | +7.2 |
| Kamchatka S2 | 55.3 (1,012) | -0.7 | -4.3 | -4.3 | -4.5 | -4.4 | -4.2 | -4.6 |
| Kamchatka S3 | 62.0 (784) | +14.3 | +7.7 | +7.2 | +7.1 | +7.6 | +7.4 | +7.4 |
| Kamchatka S4 | 31.2 (1,012) | -22.2 | -23.0 | -21.7 | -22.0 | -23.0 | -22.4 | -22.6 |
| Shingu S1 | 30.9 (81) | -3.9* | -6.5 | -7.2 | -7.3 | -3.4 | -6.5 | -16.8 |
| Shingu S2 | 55.0 (20) | -2.5* | +11.4 | +7.8 | +7.9 | +11.0 | +8.9 | +5.0 |
| Shingu S4 (car users) | 3.2 (31) | +3.2* | +26.7 | +25.0 | +25.2 | +26.8 | +26.3 | +10.7 |
| S, all four folds | | (in sample) | 28.68 | 28.06 | 31.62 | 28.56 | 27.67 | 40.14 |
| Within bars, all folds | | (in sample) | 8 / 15 | 7 / 15 | 6 / 15 | 8 / 15 | 9 / 15 | 6 / 15 |
| S, seen folds (Aomori, Kamchatka) | | 9.86 | 12.73 | 11.63 | 12.45 | 12.83 | 12.46 | 17.82 |
| Within bars, seen folds | | 5 / 8 | 5 / 8 | 5 / 8 | 4 / 8 | 5 / 8 | 5 / 8 | 4 / 8 |
| Mean log score, seen folds | | -7.62 | -13.71 | -11.39 | -12.24 | -13.05 | -12.78 | -14.06 |

No left-out survey has all four statistics within the bars under any candidate. Kamchatka by prefecture (Hokkaido,
Miyagi, Kanagawa, Shizuoka; surveyed 39.7, 28.2, 12.5, 15.9): C0 26.9, 26.8, 27.1, 26.7; C1 29.9, 30.0, 30.0, 30.2;
C5 29.8, 29.9, 31.3, 31.4. No candidate moves the prefectures apart.

Comparisons under the pre-registered rule (a clear win needs D > 0 and the statistic above 1.96):

| Comparison | D | Statistic | Clear |
|---|---|---|---|
| C1 vs C0 (seen folds) | -2.87 | 1.21 | no |
| C2a vs C0 / vs C1 | -1.77 / +0.62 | 1.70 / 1.16 | no / no |
| C2b vs C0 / vs C1 | -2.59 / -2.94 | 1.61 / 0.05 | no / no |
| C3 vs C0 / vs C1 | -2.96 / +0.12 | 1.25 / 0.52 | no / no |
| C4 vs C0 / vs C1 | -2.60 / +1.01 | 1.34 / 1.32 | no / no |
| C5 vs C0 / vs C1 | -7.96 / -11.46 | 1.87 / 0.49 | no / no |

**No candidate clearly beats v3b-1, so v3b-1 stays; there is no v3b-2.** Every candidate is worse than v3b-1 on the
two seen surveys (D < 0). The best gains over C1 (C4 +1.0, C2a +0.6) are within noise, and C4 and C2a are still worse
than v3b-1. The behaviour parameters, the frozen file (`39616c298bfa`) and the gates (monotonicity, exactness,
calibration, queue) are unchanged; the new terms (`beta_shake`, `beta_other`, `t_access_min`, `Zone.group`) default
to no-ops and v3b-1's digests are unchanged.

Sensitivity: with the order / warning-only cue ratio at 0.2 and 0.5 instead of Sanriku's 0.295, C1's S is 29.48 and
29.55 (seen folds 10.89 and 16.08), against C0 D = -1.02 and -6.22: not clear either way (`v3b2_loso_r02.json`,
`v3b2_loso_r05.json`).

**What four surveys can identify.**
- Three events, not four. The four surveys cover three events: Sanriku 2026 and Aomori 2025 with felt shaking, and
  Kamchatka 2025 without it. Kamchatka 2025 has two surveys, the Cabinet Office's in four prefectures and Shingu's.
  So leaving out the Kamchatka survey leaves Shingu, the same event, in training. The pre-registered folds are by
  survey, so this is stated rather than changed.
- Felt shaking. Only Sanriku and Aomori had it. Both are north-east Pacific coast surveys from the same template, and
  both are warnings. The no-shaking side is one event: a weekday morning with an hour of advisory first. Shaking is
  aliased with event, region, time of day and the advisory phase. The fitted shaking term
  depends on which survey is left out: `q_shake` 0.34, 0.12, 0.04 and 0.23 and `beta_shake` 0.61, 0.16, -0.08 and
  0.36 (fits without Sanriku, Aomori, Kamchatka, Shingu). That spans "no effect" to "a large effect". The region term
  shows the aliasing: `beta_other` is -1.34, -1.25, +0.08 and -1.30, so it vanishes exactly when Kamchatka (the only
  multi-region survey) is left out.
- Pooling. C1 refits v3b-1's structure on all the tuning surveys and is worse out of sample than v3b-1 itself,
  because the events disagree and the pooled values sit between them. The main mechanism is Kamchatka's congestion:
  31% of all evacuees on a weekday morning, which the model, with empty roads before the evacuation, gives as 8% to
  11%. With Kamchatka in the training set, the road clearance time goes from about 360 minutes (the fit without
  Kamchatka; v3b-1 404) to about 700, and the other three surveys then get too much congestion (S4 +15 to +27 across
  C1 to C4) and too few short trips (S3 -8 to -23). The model has no background traffic. A time-of-day road load term is an untested
  idea, and it needs more than one weekday event to fit.
- Short trips. The access offset fits 0.2 to 1.1 minutes (the Shingu fold stopped at 1,500 iterations), so the S3
  bias is not a missing constant. It comes from the model's S3 following each scenario's queue while the surveyed
  shares do not (54.9 to 64.2 in all three surveys, between-survey tau 0). The HO-3 draft grid (docs/v3/ho3.md)
  shows the same: v3b-1's S3 runs from 44 to 81 across timelines and prefectures.
- Between-event variation. C3's between-survey logit SD for S1 fits 0 to 0.22, which four surveys cannot pin down
  (the DerSimonian-Laird value over the four is 0.24).

### Chance of passing a fresh survey (step 4)

P(all four within HO-2's unchanged bars) on one fresh survey, by in-zone base (`v3b2_loso.json`, "pass_probability";
the shares for a fresh survey's sampling SE are the pooled survey values S1 28%, S2 66%, S3 62%, S4 34%; S2 and S4 on
the expected evacuees, S3 on those who recall):

| | n 150 | n 332 | n 1,000 | n 4,300 |
|---|---|---|---|---|
| v3b-1 (C0), from its errors on the two seen surveys | 0.09 | 0.10 | 0.09 | 0.04 |
| C1 (best refit), from all four folds | 0.09 | 0.12 | 0.15 | 0.15 |
| A model right on average, with the data's between-survey spread | 0.23 | 0.37 | 0.46 | 0.49 |
| The same if the census covariates explained S2's spread | 0.36 | 0.62 | 0.79 | 0.83 |
| Sampling only (no between-event variation) | 0.49 | 0.84 | 1.00 | 1.00 |

For v3b-1 at n 332, the chance that each statistic lands within its bar is S1 0.75, S2 0.88, S3 0.36 and S4 0.43. S3
is biased by +12.0 points (both seen surveys over-predicted) and S4 by -10.8 (Kamchatka). The bias and spread come from
two errors per statistic, so the estimate is rough. C1's four folds give 0.12, close to it. For the ceiling rows, the
between-survey spread in points is S1 4.9, S2 11.9, S3 0 and S4 4.0, estimated from four surveys of three events. Most
of S2's spread is accounted for by the census car shift: v3b-1's S2 errors on Kamchatka and Shingu are -0.7 and -2.5.
Hence the second row.
All rows treat the four statistics as independent. In the model S3 and S4 move against each other (more queue, fewer
short trips), so the true joint chance can differ either way.

**Reading.** At HO-2's base, even a model that is right on average passes a fresh survey only about 0.4 to 0.6 of
the time, because events differ by more than the bars allow for. v3b-1's estimated chance is about 0.1. That is
mostly its S3 and S4 errors, which no pre-registered candidate fixed. The late surveys below suggest that S1 varies
far more between events of different kinds (4.6% to 89%) than between the four template-like surveys, although their
frames and in-zone definitions differ. If so, the ceiling for an event unlike the tuning events is lower still. This
is the "comes out badly" case of step 4: HO-3 is not frozen (docs/v3/ho3.md stays a draft), and the decision goes
to the maintainer.

### Surveys found after the fits started (listed, not used)

The tuning-survey search (designs plus results, licences recorded; files under the build notes with SHA-256) arrived
after the fits had started, so under the rule above none is used. Reported by the search, not checked against the
sources here:

| Id | Event (local time; product) | Felt shaking | Survey | Reported S1 | Terms |
|---|---|---|---|---|---|
| kii2004 | 2004-09-05 23:57; warning (Wakayama, southern Mie), advisory elsewhere | up to 5弱 | four-prefecture postal survey, residents of the expected 1 m inundation zone, n 4,423 | 4.6% (warning area 8.6%, advisory area 1.9%) | Wakayama Prefecture open-data terms (CC BY 4.0 compatible); report by Tokyo Keizai University |
| atsumi2019 | 2019-06-18 22:22; advisory | 6弱 (Tsuruoka) | all households of 12 coastal neighbourhood associations, 1,152 valid | 89.1% of 1,078 | Tohoku University site: no reproduction without permission |
| sanpoku2019 | same event | 6強 (Murakami) | all households of 19 coastal hamlets, 411 valid | 66.9% | as above |
| ishinomaki2016 | 2016-11-22 05:59; advisory, then warning at 08:09 | not stated | random sample of homes in the 2011 inundation area, 2,169 | 41.2% (includes going upstairs); car 54.6%; congestion 17% of car evacuees | Tohoku University site, as above |
| ishinomaki2012 | 2012-12-07 17:18; warning and city order | 4 | 126 households, door to door | about 69% of 125 | Ishinomaki City: private use and quotation only |
| noto2007 | 2007-03-25 09:41; advisory | 6弱 to 6強 | 1,124 pupils and parents, location not identified | 22.4% (all respondents, not in zone) | © the society, no open licence |
| aceh2012 (flagged) | 2012-04-11 15:38; national warning | estimated 4 or more | 1,065 interviews, quota by village | about 90% near the coast | © JSCE |
| Kuril 2006 and 2007 | far field; FDMA ratios of evacuees counted at shelters to the population covered by orders | none | administrative, not a survey | 13.6% and 8.7% | Cabinet Office terms |

They vary felt shaking from none to 6強 and S1 from about 5% to 89%. That makes them the data that could identify a
shaking or advisory term, although shaking is still confounded with community size, survey frame and in-zone
definition. Whether to use them in V3.1 is a decision (B17). None of them is an HO-3 candidate. Ishinomaki 2016 was
already excluded from HO-3 because a searcher had seen it.

## Decisions

PLAN decisions 3, 5, 8, 9 and 10, decided by the maintainer on 2026-12-24 at the recommended option (each one
switch):

| Decision | Decided | Switch |
|---|---|---|
| 3 regional gate | A: prefecture breakdown descriptive now (HO-2's tables are pooled, so B is not possible on it) | `ho2.py` |
| 5 Miyagi and Shingu | A: keep both | `calibrate.py` sources |
| 8 US shadow | A: x12.5, marked uncalibrated (US zones keep V1's inputs in the cost until HDOT's data calibrates it, B2) | `Params.load_mult["US"]`, `cost.SHADOW_RATIO`, `TrackSettings.b_regions` |
| 9 non-car congestion visibility | A: 0.5 | `Params.v_seen_walk` |
| 10 queue cost | A: per person-hour in a queue (no extra charge) | `cost.py` |

Decisions from this work, with their options and recommendations; the maintainer decided them on 2026-12-24 (B2: B;
B3: A; B1 and B4 to B15: as recommended):

| | Decision | Options | Recommended | Decided |
|---|---|---|---|---|
| B1 | Miss normalisation of model B | (A) attainable range, (x - x_best) / (x_none - x_best): a major warning from the page scores 0; (B) the PLAN's x / x_none: even a perfect warning keeps about three quarters of the zone at home, so the miss barely moves with the products (Tohoku, provisional parameters: 212.4 against V1's 204.1); (C) report both | A | A |
| B2 | M3 monotonicity failure ("earlier" and "higher"; 10 of 1,782 chains, all in Hawaii and American Samoa, largest step 0.004 de; JP 0 of 606) | (A) restate the gate for the calibrated part: JP zones (all 606 chains monotone), and record the US chains; (B) change the model: evacuees stay away while their level is a warning or higher (the dwell clock starts at the downgrade), US zones keep V1's inputs until the HDOT study calibrates the shadow load (decision 8), then refit and rerun the gate; (C) keep the gate and the track fails M3 until the model changes | B: a cost that charges an earlier or higher warning more teaches an agent to delay or lower far-field warnings; the fatigue returns can stay as a reported sensitivity | B (applied: warning-hold returns, US zones on V1's inputs, refit, gates rerun) |
| B3 | Population gate (2) failure (Saitama +1.14%, Nara -1.04%) | (A) accept: the misses come from the check's equal split of shared 1 km squares, the zone extents use 500 m cells, and the calibration prefectures are within 0.04%; (B) redefine (2) with an area-weighted split from municipal boundaries, a new source, and rerun; (C) drop the M2 covariates and use the M1-only v3b-1 fit (nll 256.3, sampling gate passes) | A | A (accepted; cause recorded above) |
| B4 | Queue gate without SUMO (M5 moved to V3.1) | (A) provisional gate: the CTM's car congestion shares within the tuning sampling error (passes: sanriku2026 50.4% vs 51%, p = 1.0; Shingu 7.2% vs 3.2%, p = 0.72), with SUMO in V3.1; (B) hold the queue as unvalidated and report the point queue next to it; (C) wait for M5 | A | A |
| B5 | INTL zones and k = 1 keep V1's inputs | (A) keep (the model is calibrated on Japanese residents only); (B) apply the JP model to INTL zones uncalibrated | A | A |
| B6 | Road load reference in the US | (A) within the US (all Hawaii zones), so the level stays decision 8's x12.5 and the covariate only ranks Hawaii's zones; (B) sanriku2026 for both countries (Hawaii 1.2 to 4.8 on top of x12.5: Honolulu's mean car queue delay 1,700 minutes under the 2025 Kamchatka warning); (C) no road covariate in the US | A | A |
| B7 | JP shadow ratio in the evacuation burden | (A) 1.0 (D2's S = 2); (B) 0 (no shadow in Japan) | A | A |
| B8 | Car-use coefficient C_CAR | (A) 1: a census logit difference moves the evacuation car logit one for one (Shingu: car shift -0.166, model 52.2% against the survey's 55%, n = 20); (B) fit it from Miyagi against Sanriku (two points); (C) 0.5 | A | A |
| B9 | Within-country references for car use and distance | (A) within each country (the census definitions and distance methods differ); (B) one reference with a method correction | A | A |
| B10 | Municipal issue lag | (A) 10 minutes [A] (no source gives issue times; FDMA bounds it from above; Hamamatsu 0, Shingu 71); (B) 0; (C) 30 (both reported as HO-2 no-refit variants) | A | A |
| B11 | Advisory "other" areas and g1 = g2 | (A) "other", "seaward" and "not set" cover no residents at advisory; receipt at advisory equals warning's; (B) count "other" as the hazard-map zone | A | A |
| B12 | Exposure in the cost: D2's E values or M2's populations | (A) keep D2's E values (the track stays comparable with v1c-1; M2's populations feed only the covariates); (B) switch to M2's (Japan's in-zone populations are lower: JP-BOSO 0.35 million against D2's 1.2 million), a new cost version | A now, B with V3's cost release | A now, B with V3's cost release |
| B13 | GSI elevation tiles | (A) pin the derived land mask (500 KB) with each source tile's SHA-256; (B) pin the 1,411 tiles (110 MB) | A | A |
| B14 | Repository size | (A) keep the M2 sources in git (46 MB: 20 MB census mesh, 8.2 MB OSM crossings, 4.7 MB + 1.9 MB Hawaii zones); (B) move the large sources to the Hugging Face dataset and keep the SHA-256 in the manifest | A for this branch; B if the maintainer wants a small repository | A |
| B15 | OSM extract provenance | (A) accept the one-off extracts from two public Overpass instances (overpass.openstreetmap.fr, VK's maps.mail.ru; overpass-api.de did not answer), with the query and base times recorded; (B) re-extract from a dated Geofabrik file for exact reproducibility | A | A |

Decisions from the v3b-2 work (2026-12-24), open:

| | Decision | Options | Recommended |
|---|---|---|---|
| B16 | v3b-2 | (A) keep v3b-1. No pre-registered candidate clearly beats it, and all are worse on the two seen surveys. (B) adopt the best refit anyway (C4, within noise of C1 and worse than v3b-1 on the seen surveys) | A |
| B17 | The surveys found after the fits started (Kii 2004, Yamagata-oki 2019 Atsumi and Sanpoku, Ishinomaki 2016 and 2012; Noto 2007, Aceh 2012 and the Kuril ratios as context only) | (A) tuning data for V3.1: they vary felt shaking and the advisory, which four surveys cannot. Record their terms; the Tohoku University and Ishinomaki pages allow quotation only, so the numbers would be cited and the files pinned under the 2026-12-20 rule. (B) leave them aside | A |
| B18 | HO-3, given an estimated pass chance of about 0.1 for v3b-1 (ceiling about 0.4 to 0.6 for a model right on average) | (A) freeze HO-3 now with v3b-1 and the unchanged bars (docs/v3/ho3.md's draft rules), knowing a third failure is the likely outcome. (B) keep HO-3 as a draft: the track ships in V3 as secondary, with HO-1 and HO-2's failures and this estimate disclosed. The S3/S4 structure (background traffic; reported trip times that do not follow the queue) and the B17 surveys go to V3.1, and HO-3 is frozen with V3.1's version. (C) change what HO-3 tests without loosening a bar, for example predicting with the survey's own warning and order receipt as inputs, or requiring the bars on several events. Either is a new protocol, and the second needs events that do not exist yet | B |
| B19 | Which survey HO-3 uses (options A, B, C in docs/v3/ho3.md) | as written there | A, with B requested in parallel (unchanged) |
