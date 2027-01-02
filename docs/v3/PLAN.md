# TsunamiSimEnv V3 ("Living Pacific"): build plan

Status: draft, 2026-12-18; order of work set 2026-12-22 and revised 2026-12-23 (below, before HO-1). Groundwork (M0) only: this plan, the pinned data under `data/v3/`, and a behaviour-model
prototype with its calibration and held-out harness (`src/tsunamisim_v3/`). Nothing here needs V2 M4. The held-out
protocol HO-1 below was committed before the model was first run on the held-out scenario; its one clean run is
recorded in `docs/v3/heldout.md`. Run 0 fails on S2: the model's car share is 68.4% against the survey's 55.3%. S1,
S3 and S4 pass.

## What V3 is

V3 keeps V1's seat and adds a living public. The agent is still the PTWC duty scientist, with V1's tools, per-minute
costs and session, and V2's synthetic oceans. V3 adds four things:

1. **Flow depth on land.** V2 M4's nonlinear inundation turns a coastal wave into depth and speed on land, cell by
   cell, so harm can be counted where people are. This part waits for V2 M4.
2. **A public that responds.** In V1, protection is a fixed curve: a level held L minutes before arrival protects
   BETA x F(L) of the exposure (F from the Miyagi departure shares), the same for every product and every place. In
   V3, who leaves, when, by what mode, how long they sit in traffic, and when they come back all depend on the
   agent's products: their level, timing, upgrades, downgrades and cancellations, with the municipal orders that
   follow them. The cost then follows the people.
3. **A near-field desk.** A second seat (the JMA / NWPTAC near-field duty officer of the roadmap's four seats)
   working from synthetic ocean-bottom pressure on the real S-net, DONET and N-net layouts, and synthetic
   REGARD-like GNSS products. Decision 7 below concerns the layouts.
4. **The agent's own seismic analysis** (the headline feature; maintainer's decision of 2026-12-21, option A of
   three). PTWC's duty scientists compute their own location and magnitude. In V1 and V2 the agent only receives
   finished USGS-style solutions. In V3 it analyses seismograms with tools, and the oracle conditions on the same
   seismograms, so regret stays exact. See "The seismic desk".

Other centres' bulletins (NTWC, national warning centres) also return in V3. V2 drops its always-empty bulletin feed
from synthetic episodes (V2 decision of 2026-12-21, no eval awareness).

Like V2, V3 only adds files until its switch-over: `src/tsunamisim_v3/`, `tests/test_v3_*.py`, `docs/v3/` and small
pinned files under `data/v3/`. The behaviour track is secondary until its gates pass (roadmap): the primary score
stays V1/V2's cost; the behaviour-driven cost is reported next to it.

Guiding rules (V1/V2's, plus three):

- **One code path.** V3 calls V1's session, tools, truth processor and scorer, and V2's oceans. The behaviour model
  replaces the scorer's inputs (the miss density m and the false-alarm rate A), never the scorer.
- **Determinism.** Same seed and inputs give the same bytes. The behaviour model uses one PCG64 child stream per
  zone (`SeedSequence([seed, zone])`) and common random numbers, so parameters change outcomes smoothly.
- **Information feasibility.** Nothing the agent sees depends on data released after the current virtual time.
  The public reacts to products as issued; the agent sees the public only through what an emergency manager could
  see then (assumption for M3: shelter counts with a delay).
- **Held-out discipline (new).** Test data are never read by calibration code (enforced by a path guard and a test).
  A held-out protocol is written and committed before the model's first run on the test scenario, and each model
  version gets one clean run. Later runs on the same test are labelled post-look.
- **Documents too, including restricted ones (revised 2026-12-20).** By the maintainer's decisions (V2 decision 14),
  source files with no stated licence are pinned as well as their numbers (2026-12-18). Files whose terms forbid
  redistribution outright, such as the Miyagi survey PDF, are pinned too (2026-12-20). Each such file's terms are quoted in the
  manifest, with the licence "redistribution not permitted by the source's terms; included at the maintainer's
  decision of 2026-12-20" and a removal note: the file is withdrawn on the rights holder's request, and its facts and
  checksum stay. Until 2026-12-18 the rule was facts only for any file without a redistribution grant.
- **Synthetic NIED feeds only (new).** No NIED record is fetched, stored or redistributed.

## Package layout

```
src/tsunamisim_v3/
  behaviour.py   population model: cues -> decision -> departure -> mode -> queue -> return     [built, prototype]
  calibrate.py   fit on tuning data only -> data/v3/behaviour_params.json                       [built]
  heldout.py     protocol HO-1 against the Cabinet Office Kamchatka survey                      [built]
  products.py    agent levels -> public products per region (JMA grammar, US grammar, WEA rule) [M1]
  municipal.py   municipal order rules (lags, coverage) from FDMA's municipal survey             [M1]
  exposure.py    in-zone population per zone (e-Stat mesh, US Census blocks), hour-of-day        [M2]
  roads.py       zone road capacity from OpenStreetMap; shadow-traffic multipliers              [M2]
  cost.py        behaviour-driven cost: replaces m and A in V1's scorer                          [M3]
  flowdepth.py   V2 M4 inundation -> depth per cell -> lethality                                 [M4, needs V2 M4]
  abm/           SUMO + pedestrian model in three showcase towns -> response surfaces           [M5]
  nearfield/     station layouts, synthetic OBP and GNSS feeds, the near-field tools             [M6]
data/v3/
  manifest.json  every pinned file and raw source: URL, SHA-256, bytes, licence, terms quote     [built]
  tuning/        facts extracted from the tuning surveys (one JSON per source)                  [built]
  scenarios/     product timelines of the calibration and held-out scenarios                    [built]
  heldout/       the held-out survey table (xlsx, redistributable) and its extracted statistics [built]
  behaviour_params.json  calibrated parameters with fit diagnostics and sensitivity refits      [built]
```

## The behaviour model

### What it has to do

Inputs per zone: the timeline of public products (level and time), municipal orders, felt shaking, region (JP or
US), prior false alarms, and later the hour of day and the zone's population and roads. Outputs per zone and
minute: the shares at home, en route and at safety; queue delays; evacuee-hours; returns. It has to respond in the
right direction to everything the agent controls (level, timing, upgrade, downgrade, cancellation), and it has to
reproduce a held-out survey it was not fitted to.

### Options

| | Option | Responds to timing, cancellations, congestion | Cost per episode | Data needs | Verdict |
|---|---|---|---|---|---|
| A | Fixed-rate lookup (participation by level, V1's F curve) | No | Nil | Low | Too blunt: an early cancellation and a late one look the same |
| B | Aggregate seeded population model (built) | Yes, through cues, stand-downs and point queues | ~0.1 s for 4 zones x 50k people | Surveys only | Recommended core |
| C | Agent-based traffic and pedestrian simulation (SUMO + walkers) per town | Yes, on the real network | Minutes per run | Road networks, shelters, populations | Too heavy for every episode and every zone |
| D | Hybrid: B in every zone and episode; C in three showcase towns | Yes | B's, plus offline C runs | Both | **Recommended** |

**Recommendation: D.** B runs inside every episode for all zones. C (SUMO, Lopez et al. 2018, with a pedestrian
layer in the style of Mas et al. 2012 and Wang et al. 2016) runs offline in three showcase towns (Hilo, Crescent
City, one Japanese town), to check B's queue against network dynamics and to supply per-town response surfaces over
(level, onset lead time, duration, cancel time, prior false alarms), as the roadmap sets out. The roadmap's Rayleigh
departure curves (Mas 2012, Mostafizi 2019) were tried: a Weibull (Rayleigh is the k = 2 case) cannot match the
Miyagi shares (sharp mass inside 30 minutes, heavy tail), so B uses a Burr XII delay, which matches them exactly.

### Model B as built (`behaviour.py`)

Each zone is a sample of in-zone residents (50,000 in the held-out run). Each person has a reach v, a latent
threshold u, a receipt latency, a departure delay, a distance to safety, a mode draw and a road link.

| Component | Form | Source | Status |
|---|---|---|---|
| Information reach by level | v < reach[L]; downgrades and the all-clear reach everyone informed | sanriku2026 (86% got the warning), chile2010 (98% heard the major warning) | calibrated; advisory reach = warning reach [A] |
| Receipt latency | Exp, mean 10 min, one per person | Sorensen 2000 (diffusion of warnings) | [A] |
| Municipal orders | follow each upgrade to level >= 2 after a lag; cover by level; lifted below level 2 | sanriku2026 (57% got the order); chile2010 (85%, order areas) | calibrated; lag 10 min [A] |
| Decision | latent threshold: decide at the first receipt with q > u; q = max(info cue, order cue, shaking cue) | PADM (Lindell and Perry 2012): cues -> threat perception -> action | calibrated |
| Cue strengths | q_order, q_info[warning]; advisory = 0.5 x warning [A]; major info-only = warning [A] | sanriku2026 split (40% of order recipients; 12% of warning-only), scaled to the pooled in-zone rate | calibrated |
| Felt shaking | extra cue q_shake from t = 0 | not identifiable from tuning data | [A] = 0 |
| Prior false alarms | logit shift gamma x count | Dow and Cutter 1998; Trainor et al. 2015 (weak or no cry-wolf effect) | [A] = 0, swept |
| Departure delay | Burr XII, F(x) = 1 - (1 + (x/s)^c)^-k (Burr 1942) | miyagi2025 Q6 | calibrated (exact) |
| Stand-down | at departure, leave only if q > u still | (follows from the latent threshold) | structural |
| Distance to safety | lognormal (km) | sanriku2026 travel times | calibrated |
| Mode | car with probability expit(a + b ln d) | Fu and Wilmot 2004 (logit evacuation choice); sanriku2026, shingu2025 car shares | calibrated |
| Speeds | walk 1.2 m/s; car 30 km/h free flow | Wood and Schmidtlein 2012 (walking speeds); [A] | [A] |
| Congestion | fluid point queue per road link (Vickrey 1969 bottleneck); 50 links with lognormal clearance times; each departer adds its car probability of work | sanriku2026 (51% of car evacuees), shingu2025 (1 of 31) | calibrated; CTM (Daganzo 1994) in M2 |
| Shadow traffic | JP: absorbed in the fitted clearance time; US: x12.5 | honolulu2025 (HDOT: 92% of vehicle trips unnecessary) | US uncalibrated until the HDOT study |
| Return | earlier of arrival + dwell (lognormal, median 240 min) and (receipt of a cue below threshold) + Exp(30 min) | shingu2025 Fig. 7 (by eye) | [A] |
| Survey measurement | reported time = true + logistic noise (1 min), heaped to 5 min; congestion reported above a logistic threshold around 5 min; non-car evacuees on a congested link report it with probability 0.5 | Huttenlocher, Hedges and Bradburn 1990 (rounding of elapsed time) | [A]; 0 and 1 reported as bounds |

### Calibration rules (fixed before the held-out run)

1. **Only tuning data.** `data/v3/tuning/` and the calibration scenarios `data/v3/scenarios/{sanriku2026,
   shingu2025}.json`. `calibrate.read_json` refuses any path containing `heldout` or `kamchatka2025`;
   `tests/test_v3_behaviour.py` watches every file a fit opens.
2. **In-zone samples set individual behaviour.** Participation and car share are fitted only on respondents inside
   the hazard-map zone, matching the test sample: sanriku2026 (121/464 evacuated; 85/121 by car) and shingu2025
   inside (25/81; 11/20). Miyagi is mixed in and out of zone, so its participation (25.5%) and car share (66.4%)
   are checks.
3. **Where no in-zone measure exists, the best available one.** Departure delay: miyagi2025 Q6 (the only
   distribution). Road load: every congestion measure from a non-catastrophic event, each simulated in its own
   scenario: sanriku2026 (near field, single warning) and shingu2025 (far field, phased advisory, warning and a
   71-minute order lag). Tohoku 2011 (34% of car users) is a check: a catastrophic near-field event with a
   survivor sample.
4. **Participation pooling.** DerSimonian and Laird (1986) random effects on the logit scale over the in-zone
   rates; the order/no-order split and the receipt shares from sanriku2026. Level 3 reach and cover from chile2010
   (marked uncalibrated for today's grammar: the 2010 major warning at 3 m is today's warning band).
5. **One joint likelihood** for distance, mode and road load: car shares (binomial), sanriku2026 walking and car
   travel-time bins (multinomial, under the measurement model), and car congestion in both scenarios (binomial).
6. **Measurement model** as in the table, the same for tuning and test. Primary: heaping to 5 minutes. Variant:
   face value (rounding to the minute).

The shaking cue is set to zero in the fit: sanriku2026 had felt shaking and shingu2025 none, yet their in-zone rates
are close (26% and 31%), so these data cannot separate a shaking effect.

### Calibration results

Primary fit, `data/v3/behaviour_params.json` (`python -m tsunamisim_v3.calibrate`, about 7 minutes with variants):

| Part | Fitted values | Fit against tuning data |
|---|---|---|
| Departure delay | Burr XII c = 3.80, k = 0.466, scale 14.7 min | Miyagi Q6 reproduced exactly: 39.7 / 36.4 / 16.3 / 7.7% (renormalised for 0.9% no answer) |
| Participation | pooled in-zone warning rate 26.8% (95% CI 23.3 to 30.7; tau^2 = 0, Q = 0.80); q_order 0.411, q_warning 0.121, q_advisory 0.061; reach 0.856 (advisory, warning), 0.984 (major); order cover 0.567 (warning), 0.849 (major) | sanriku2026 26.1%, shingu2025 inside 30.9%; check chile2010 level 3: model 36.6% vs 37.5% |
| Distance and mode | distance median 1.03 km (ln-sd 0.99); car logit a = 1.06, b = 1.65 (car and walk equally likely at 0.53 km) | car share 68.0% (sanriku2026 70.2%, n = 121; shingu2025 inside 55%, n = 20); check Miyagi (mixed zone) 66.4% |
| Travel times | (from distance, speeds and queues) | sanriku2026 walking 78 / 15 / 4 / 1 / 1% vs 79 / 13 / 4 / 4 / 0%; car 59 / 17 / 10 / 5 / 3 / 2 / 3 / 0% vs 59 / 15 / 15 / 4 / 1 / 1 / 4 / 0% |
| Road load | clearance time 407 min if everyone drove; link spread 0.43 | car congestion sanriku2026 48.5% (51%, n = 85); shingu2025 15.8% (3.2%, n = 31) |

The single clearance time cannot fully separate the near-field single warning (Sanriku) from the phased far-field
case (Shingu): the fit compromises. Checks not fitted: Shingu departures more than an hour after the quake 85%
(survey: more than half); travel "within 5 minutes" the modal answer (model 65%); Shingu in-zone travel over 60
minutes 0.1% (survey 8%; the model has no errands en route); Shingu median return 404 minutes after origin (survey
about 359, read by eye).

Refit variants (all converged):

| Variant | Car share | Congestion Sanriku / Shingu | Clearance (min) | q_order / q_warning |
|---|---|---|---|---|
| primary | 68.0% | 48.5 / 15.8% | 407 | 0.411 / 0.121 |
| face-value measurement | 68.0% | 49.1 / 16.1% | 409 | 0.411 / 0.121 |
| road load from sanriku2026 only | 68.0% | 51.4 / (not fitted) | 422 | 0.411 / 0.121 |
| participation from sanriku2026 only | 67.9% | 48.2 / 15.7% | 417 | 0.400 / 0.118 |
| participation from shingu2025 only | 68.0% | 48.4 / 15.7% | 353 | 0.473 / 0.140 |
| car share including Miyagi | 66.6% | 48.5 / 15.8% | 416 | 0.411 / 0.121 |
| congestion threshold 2 min | 68.1% | 47.2 / 24.3% | 317 | 0.411 / 0.121 |
| congestion threshold 10 min | 68.1% | 45.4 / 11.1% | 458 | 0.411 / 0.121 |

## How agent products drive behaviour

- **Level.** The agent's zone levels map to public products (`products.py`, M1). Japan: advisory, warning, major
  warning with JMA's height bands (1, 3, 5, 10, >10 m; "huge" for the first major-warning message of an M8+). US:
  advisory, watch and warning; WEA fires only for warnings (roadmap), while watches and advisories reach the public
  only through local channels (Honolulu sent its first public message during the 2025 watch). The level sets reach,
  order coverage and cue strength. Major > warning > advisory in participation is a test.
- **Timing.** A product issued earlier is received earlier (latency), so departures start earlier and more people are
  safe at the first wave. The ETA does not change decisions in B (open question 11).
- **Upgrades** are new cues; an upgrade to warning or major triggers municipal orders after a lag (FDMA rule
  tables, M1).
- **Downgrades and cancellations** reach everyone already informed. People not yet departed stand down if their
  cue falls below their threshold; people at safety return after a lag. A premature all-clear therefore puts people
  back at home before the wave, and a late one keeps them away longer: both are now priced.
- **Prior false alarms** shift cue strengths (logit); default zero, with a fatigue sweep (Aceh 2012: 86% still
  evacuated). This trust state affects only the behaviour track, never the agent's primary score.

## How behaviour changes the cost

V1's cost per zone, minute and threshold (`src/tsunamisim_core/scoring.py`, SCORING_VERSION v1c-1) is

c_z(t) = sum_k [ M_zk m_zk(t) 1(Y_zk >= th_k) 1(l_z(t) < k) + (A_zk / 60) 1(not ok_zk(t)) 1(l_z(t) >= k) ],

with m = BETA [F(L) - F(L - 1)] before arrival (BETA = 0.5, F through 0.393, 0.754 and 1 at 15, 30 and 60 minutes)
and A_zk the deaths-equivalent of one needless zone-hour at level >= k (decision D2, `docs/weights-d2.md`). V3
keeps the form and replaces the two behavioural inputs:

1. **Protection.** The behaviour model gives x_z(t), the share of the zone's in-zone population not yet safe at
   time t (home or en route), for the products the agent actually issued. The protected share at arrival is
   pi_z = 1 - x_z(T_z) / x_z^none(T_z), against a no-product baseline. Before M4 the miss term becomes
   M_zk (1 - pi_z) per event, which keeps V1's calibration of M (de of a full miss) and makes protection depend on
   timing, cancellations and congestion. After M4 the life-safety cost is summed over land cells:
   sum_cells P_cell x_z(T_cell) L(D_cell, U_cell), with flow depth D and speed U from V2 M4 and a depth-mortality
   function L to be chosen in M4. People queued in cars at the arrival time are counted as exposed.
2. **Evacuation cost.** Evacuee-hours (including shadow evacuees) at D2's 2.77e-6 de per evacuee-hour replace
   (A_zk / 60) per needless zone-minute. Queue vehicle-hours are reported separately (their valuation is open
   question 10).

`cost_terms` in `behaviour.py` already returns the exposed share at the ETA, evacuee-hours and their de, and queue
vehicle-hours. With behaviour fixed to V1's curve (`behaviour = "v1fixed"`), M3's scorer must reproduce v1c-1 to the
last digit. In the showcase towns, the roadmap's H = sum over towns of [persons in flooded cells at arrival +
evacuation person-hours + vehicle-hours in gridlock] is computed over 50 seeds x 50 draws.

## The near-field desk

- **Seat.** The near-field duty officer (JMA / NWPTAC-like). Products within minutes of origin in JMA's grammar
  (bands to 10 m, "huge"), then updates.
- **Feeds (synthetic only).** Ocean-bottom pressure at the S-net (150 units), DONET (51) and N-net (36) station
  layouts: V2 Tier-1 sea-surface Green's functions at the station points, plus the static seafloor step (Okada),
  seismic transients near the source, tides removed and a noise model, with outages. REGARD-like GNSS finite-fault
  products (Kawamoto et al. 2017) with a latency of a few minutes [A].
- **Tools.** `get_offshore_pressure(station_ids, t0, t1)` and `get_gnss_products(t)`, with release latency and
  information feasibility; the agent's forecast tool stays on V1's coarse engine (inverse-crime guard), as in V2.
- **Layouts and NIED's terms.** NIED's data policy forbids redistribution of "data files … including observation
  waveforms and hypocenter information", defines data to include "other data derived thereof", and requires
  registration (quoted in `data/v3/manifest.json`). Station-coordinate lists come through NIED's registered
  services. Whether a coordinate list counts as such data is unclear, so I fetched nothing from NIED except the
  public policy page. Decision 7 lays out the options. Nothing found so far pushes toward real records.
- **Gate (M6).** Synthetic feeds pass information-feasibility tests; the pressure noise matches published noise
  levels for these networks (from papers, not records); the near-field oracle (V2 machinery) gives finite regret
  headroom.

## The seismic desk

Decided on 2026-12-21 (maintainer, option A): the headline feature of V3, not added to V2. The other options were
(B) adding it to V2 before release, at a delay of at least two weeks, and (C) PTWC's own magnitudes as one more
emulated feed in V2, with no analysis by the agent.

- **Why.** Realism: PTWC computes its own location and magnitude, often before USGS posts one. Difficulty: the
  agent picks stations, rejects bad data, chooses time windows and judges when an early magnitude is too low for a
  great earthquake. Eval awareness: a model that knows how PTWC works may expect its own analysis.
- **Fairness.** Regret compares the agent with the Bayes action on the information released. If the agent could
  read seismograms that the oracle ignores, good use of them would count as regret. So:
  1. **The oracle conditions on the seismograms.** Seismic waveforms are linear in slip, so the store is the
     tsunami store's superposition: one response per fault patch and station. The oracle's seismic likelihood is
     then exact over the catalogue. The seismograms carry rupture timing, so early magnitudes of great earthquakes
     saturate by physics, not by an emulator rule.
  2. **Tools are fixed functions of the waveforms visible at the call.** Examples: arrival picks, an early
     magnitude per station, a W-phase inversion on chosen stations (the window is the method's own, from the agent's hypocentre and origin time). The oracle conditions on every
     released waveform, so the agent's choices change what it sees, not the information set.
  3. **No inverse crime.** The synthetic seismograms carry a calibrated model-error term, such as a per-station
     amplitude and timing error, and the agent's tools use a different Earth model from the generator's.
  4. **Real seismic noise and outages** from the same real days as the DART and gauge records (open FDSN
     networks; each network's licence pinned).
  5. **USGS-style solutions stay** (V2's magstream). In the generator their errors are independent of the synthetic
     waveforms. This is a known simplification: real USGS errors come from the same data.
- **Gates.**
  - Superposition of the seismic store.
  - Error calibration: the W-phase and early-magnitude errors on synthetic episodes match real ones on historical
    events.
  - Information feasibility: no waveform before its arrival plus telemetry latency.
  - SBC of the oracle with the seismic likelihood.
  - A red-team pass.
- **Cost.**
  - A seismic store and real-day noise records for every zone.
  - The oracle's seismic likelihood, which means more compute per episode.
  - The tools.

## Milestones and gates

| Milestone | Content | Gate |
|---|---|---|
| M0 (this) | PLAN, pinned data, prototype B, calibration, HO-1 run 0 | Suite green; ruff clean; HO-1 run 0 recorded as committed |
| M1 Behaviour v1 | `products.py` (JP and US grammar, WEA rule), `municipal.py` (FDMA rules, roadmap: 219 municipalities, 1,996,154 people) | Calibration diagnostics within tuning sampling error; HO-1 passes, or the lead picks a path after a failure (decision 4) |
| M2 Exposure and roads | e-Stat mesh and US Census populations, OSM capacities, CTM upgrade of the queue, US shadow traffic | Population totals against census; queue against M5's SUMO runs in the showcase towns |
| M3 Cost | `cost.py`; behaviour track in the scorer next to v1c-1 | v1fixed reproduces v1c-1 exactly; monotonicity (earlier, higher, no premature cancel -> lower life-safety cost) |
| M4 Flow depth | V2 M4 depth and speed -> lethality per cell | V2 M4 gates; depth-mortality function chosen and documented |
| M5 Showcase towns | SUMO + pedestrians in Hilo, Crescent City, one Japanese town; response surfaces | B within the agreed band of C on arrival curves and queue delay; rank agreement across draws (decision 6) |
| M6 Near-field desk | layouts (decision 7), synthetic OBP and GNSS, tools, the second seat | as above |
| M7 Switch-over | behaviour track joins the primary score if every behaviour gate passed | lead's call |
| M8 Seismic desk | seismic store and real-day seismic noise per zone, analysis tools, the oracle's seismic likelihood ("The seismic desk") | superposition; error calibration against historical events; information feasibility; SBC; red team |

## Order of work (maintainer, 2026-12-22)

1. **M8, the seismic desk, starts first**, out of milestone order: the seismic store on the kept compute boxes, the
   real-day seismic noise, then the tools and the oracle's seismic likelihood. It needs nothing from M1 to M7.
2. **In the same stretch, V2's oracle calibration fix** (the slow residual in the gauge noise, Kuril-Kamchatka's
   early overconfidence and the cluster-aware SBC gate; `docs/v2/oracle.md`, "The release seasons: the SBC gate and
   late p − hit"), shipped as a V2 update. M8's SBC gate is run only after it: both use the same oracle, and a
   miss would otherwise be ambiguous.
3. **Then V2's Tier 2 (M4)**, which M4 and M5 here wait for.
4. **The behaviour track stays secondary** (decision 4, A): M2's covariates and one test on a fresh survey.

**Revised 2026-12-23 (maintainer): ship V3 sooner.**

- **Parallel streams.** Every piece that waits on nothing starts now, each with its own boxes and its own branch:
  V2's Tier 2 (M4 in V2's plan, then M4 here), the behaviour track (M1 to M3), and the seismic desk split into the
  agent's tools with real noise, the oracle's seismic likelihood and a capped pilot of the P-window store. V2's oracle
  fix carries on as before, and M8's SBC gate still waits for it.
- **V3.1.** M5 (SUMO and pedestrians in the showcase towns) and M6 (the near-field desk, the second seat) move to a
  V3.1. Decisions 6, 7 and 11 go with them. V3 ships the seismic desk, the behaviour track as a secondary score on
  B's queue model, and flow depth on land.
- **The P-window store** (decision S3, B) gets a pilot with a spending cap first; the full store is built only if the
  pilot's measured cost fits.
- **The decisions these streams would wait on** go to the maintainer together, now, rather than one at a time.

**Decided 2026-12-23 (maintainer), for the parallel streams:**

- **The P-window pilot's cap** is 10 box-hours. The pilot used 3.8.
- **Lethality on land** comes from a published function for people still in the water, using depth and flow speed.
  It must not already include how many people evacuated.
- **Tier 2's gate** requires both:
  - policies rank the same on Tier 2 as on Tier 1, with Kendall τ ≥ 0.7 over at least 8 policies;
  - the approximate reference passes the same calibration checks as V2's release gate (SBC and late p − hit).
- **M2's queue** is checked against the congestion shares reported in the tuning surveys. The SUMO check follows in
  V3.1.

**Decided 2026-12-24 (maintainer), on the streams' results:**

- **The seismic desk is too decisive.** The oracle identifies the true catalogue row by minute 2–4 in every episode
  run. Next, the seismic model-error term is calibrated on real seismograms of past large earthquakes against our
  synthetics; this is M8's planned error-calibration gate. A waveform-shape error is added if the real misfits need
  it, and then the desk's decisiveness is measured again.
- **The P-window store:** build the full store as design B (0.1° to 30°, 0.2° beyond), about 23–32 box-hours.
- **V2 Tier 2:** first the episodes the gate needs, one season per zone, on the 2′ grid, with savings that don't touch
  scored gauges, after upgrading to Clawpack 5.15.0. Measure the cost on the first runs before growing the bank.
- **Flow depth on land moves to V3.1**, with M5. V3 ships the seismic desk and the behaviour track (secondary).
  FD-1 to FD-3 and the lethality function go with it. No published tsunami function met all three conditions set on
  2026-12-23. The closest is Jonkman (2008), for river and coastal floods: it uses depth, speed and rise rate, with no
  evacuation built in.
- **The behaviour track's monotonicity gate failed** in US zones (10 of 1,782 chains). Fix the model: evacuees stay
  away while their warning is in force, and US zones keep V1's inputs until Hawaii DOT's data can calibrate the shadow
  load. Then refit and check again.
- **The population gate's part (2) failed narrowly** (Saitama +1.14 %, Nara −1.04 %, against 1 %). Accepted, with
  its cause recorded: the check's own even split of shared squares.
- **HO-2** runs once after the monotonicity fix, on the refit version. The protocol is frozen again first; no survey
  number has been read.
- **Every other decision the streams raised** is taken as recommended, under the maintainer's standing instruction:
  - seismic likelihood L1–L8 (L4 B, L6 B, the rest A);
  - seismic tools T1–T9 (T3 B, the rest A, so all 365 real days of noise);
  - Tier 2 T2-2 B, T2-3 A for the gate with C as a report, T2-4 A, T2-5 B, T2-6 B, T2-7 B;
  - behaviour B4–B15 A, and HO-2 H1 A and H2 A.

  The agent's travel-time tool stays on iasp91. The world's Earth model differs from it by 1.5–3 s, a realistic
  model error, whereas giving the agent the generator's own model would be an inverse crime.

**Decided 2026-12-24 (maintainer), after HO-2 run 0 failed (S1 and S3; `ho2.md`):**

- **Keep working on the behaviour model.** The maintainer chose to continue with other approaches. HO-1's and HO-2's
  failures stay on record. Both surveys have now been seen, so they may be used only as tuning data, labelled as such;
  neither can count as a clean test again. A new version gets one run on a fresh survey, under a protocol (HO-3)
  frozen before that run, and the run needs the maintainer's go.
- **Keep the warning-hold return rule, and disclose its cost in realism.** Shingu's median return in the model is
  676.6 minutes after the quake, against 359.1 in the survey (400.7 before the rule). A better return model goes to
  V3.1.
- This work is off V3's critical path: the track is secondary and doesn't enter the main score. How the track ships if
  no version has passed by V3's release is still open.

**Seismic calibration C1–C5 (2026-12-24), taken as recommended under the maintainer's standing instruction**
(`seismic_likelihood.md`; W band only so far):

- **Result: the desk is still too decisive.** With laws calibrated on 22 real earthquakes, real noise and the shape
  term, the oracle still leaves one catalogue row by minute 4–5 in every episode.
- C1 B, amplitude error as a mix of three truncated normals. C2 C, a 10 s lead before P with shifts up to 27 s. C3 B,
  the shape term stays off in V3. C4 B, W channels low-passed at 10 mHz.
- C5 B, one amplitude factor and one time shift per event, shared by all stations. A cheap check on the existing runs
  comes first, because this error may blur the magnitude without making the oracle keep more rows. If it doesn't
  move the decisiveness, whether V3 accepts a decisive desk goes to the maintainer.

**Decided 2026-12-25 (maintainer), on the behaviour track. This replaces the earlier lines that have V3 ship it:**

- **V3 doesn't ship an experimental behaviour track: it works, or it is dropped.** On the evidence it can't be shown
  to work before V3's release, so **V3 ships without it**, and V3's cost stays V1/V2's. Six candidate models were
  compared by leaving one survey out. None beat v3b-1, which has about a 10 % estimated chance of passing HO-2's bars
  on a fresh survey (`behaviour.md`), and no adequate fresh survey is available (`ho3.md`).
- HO-1's and HO-2's failures stay on record. The code and data stay in the repository, outside V3's score, tools and
  headline results. No bar was loosened.
- **HO-3, for a later version:** the government survey after the next Japanese tsunami warning, or the raw Noto 2024
  data if it arrives first. Requests went to Niigata City and Toyama Prefecture on 2026-12-25. HO-3 isn't frozen
  until a version is worth testing.
- The surveys found after the fits (B17) may be used for tuning in V3.1, within their hosts' terms.

**Seismic desk, C5 B's check (2026-12-25):** an event error shared by all stations doesn't move the decisiveness
(`seismic_likelihood.md`, "Phase 3"). **C7 decided 2026-12-25 (maintainer): B.** V3 accepts the decisive desk and says
so in its docs, including that a real centre stays uncertain for longer; the shared event error stays on for realism.
C8 (regional errors) goes to V3.1. C6 is taken as recommended:
the 10 mHz low-pass is zero-phase, because the causal one delays the W phase by about 42 s.

**V2 gauge noise (2026-12-25):** none of the three candidates qualifies (`docs/v2/oracle.md`). **Decided 2026-12-25
(maintainer):** the generator keeps the real record before the origin and continues it with noise drawn from the
oracle's own model (0.8's), as the seismic desk does. The five release seasons are rebuilt, relabelled and put through
the gate. The docs state the loss of realism, and that earlier model scores aren't directly comparable.

**V2 Tier 2 bank (2026-12-25, maintainer): at most $500, everything included**, from this decision on (T2-8; the
200-per-zone plan was projected at $2,230–3,850 on demand). It runs on spot capacity, in blocks balanced over the
five zones, up to 75 episodes per zone. The size and the calibration rule are fixed again before any gate result is
seen. Ranking needs about 20 per zone. At 75 per zone the calibration check has 80 % power against a miss of the full
tolerance (0.03), and less with fewer; the docs state the size reached and what it can't detect. Taken as
recommended or cheapest: T2-9 A, T2-11 A, T2-12 B, and T2-10 A (no dispersion runs; the partial run's effect is
stated as a limitation).

**Decided 2026-12-26 (maintainer), on the V2 noise pilot and the seismic gates:**

- **Gauge noise after the origin is Gaussian with the model's core σ.** The mixture law built first is about twice as
  strong as real noise in the tsunami band and wanders up to 103 m. The Gaussian law measures 1.0–1.35 times real
  there. It has no spikes, which the docs state. It gets a new pilot.
- **The calibration rule is fixed before the final runs.** With this many episodes, V2's limit of 0.03 per decile
  fails a correct oracle in 78 % of draws on the seismic desk. The new limit comes from the expected sampling
  variation: each decile within max(0.03, 3 × its episode-cluster se). It is written down, with its false-failure
  rate and its power, before any final season is scored. **G6's failure on the old rule stays on record** (C12 C), and
  G6 is rerun on fresh seeds.
- **The five-season rebuild runs on spot capacity**, projected at $220–400, apart from Tier 2's $500.
- Taken as recommended:
  - seismic C9 B (a 2 s lead before P, which also settles T11), C10 A and C11 A;
  - tools T12 A (picker threshold 6), T13 A, and T14 B.
- T10 B for V3: it ships on the 73 days of real seismic noise held, one per block. The other 292 days need about a
  week at EarthScope's daily limit and about 65–70 box-hours, so they go to V3.1. This replaces T3's "all 365 days".

**Decided 2026-12-26 (maintainer): four changes to ship V3 sooner. No accuracy check is dropped.**

1. The seismic desk is joined to V2's oracle now, on the noise pilot's season (`m2r3p`), not after the rebuild.
2. No separate V2 update. The gauge fix ships with V3. The five rebuilt seasons are labelled in full once, with the
   seismic data included. Before that, the gauge fix is gated on its own on 500 episodes per season. V2's public
   pages state the cause of the late overconfidence and the planned fix (added 2026-12-26).
3. Up to 25 spot boxes at once per job. The $400 (rebuild) and $500 (Tier 2) limits stay.
4. The release work (docs, dataset builder, replay Space) starts now, with results filled in at the end.

**Decided 2026-12-26 (maintainer), before any final season is built or scored:**

- **The calibration rule is pooled.** The per-season rule above fails a correct oracle in 10.5–12.7 % of draws over five
  seasons (simulated on the v08 pilot's labels). The new rule: (a) the five seasons pooled have every judged decile
  within max(0.03, 3 se), and (b) each season has every judged decile within max(0.03, 4 se). It fails a correct oracle
  0.6–1.8 % of the time. It catches a 0.05 miss shared by all seasons at least 99 % of the time, but a 0.05 miss in
  one middle decile of one season only 10–17 %. G1 and G3 don't change. The gauge-only gate uses episodes 0–499 and
  the joined gate 500–999 (later 500–1499, below).
- **The seismic noise switches at a hidden time, not at the origin.** Real noise runs until 10–60 minutes before the
  origin (one draw per episode, the same for all channels), then the model's noise. The P band is continuous over the
  record, not cut to a window around P, which gave away the source region.
- **Licences (T15 A).** The five files that import Pyrocko or ga-wphase stay Apache-2.0, with a note in each and in
  `NOTICE`.
- **The final seasons are built although the pilot failed its written ±0.03 rule.** On `m2r3p` (200 episodes,
  v2-season-10) decile 0.8–0.9 missed by +0.0363 (1.8 se). Every other check passed, and so does the new per-season
  rule. A correct oracle fails ±0.03 in one season 37–58 % of the time. The failure stays on record, and every final
  gate table reports that decile.
- Lead's choice: every seismic time shown to the agent carries the same origin offset as the alarm and the solutions.
  The internal origin is a whole minute, so without this the alarm rounded down gave it away. The tsunami data stay on
  whole minutes, up to 60 s before the shown origin (disclosed).
- Lead's choice, as a minor fix: the gauge noise's start-state rule becomes `lag-clean-2`. The first rule could start
  one two-level gauge (`ioc:tumc2`) at the wrong level, about 1.5 m off for hours.

**Seismic integration, state on 2026-12-26 (pilot season `m2r3p` only):** the hidden switch, the continuous P band and
the shown clock are built, and the desk is served in sessions. Phase 5's G6, G7 and G8 passed. World 3's P responses
were 620.8 s late; world 4 fixes them, and any gate result that used the old ones is rerun or marked. Lead's choice:
channels with noise under 3 counts, or flat before the switch, are dropped from the files and the likelihood (0.45 %
of W and 1.24 % of P channel records are under 3 counts).

**Decided by the maintainer after the gauge-only gate passed** (all five final seasons, episodes 0–499; tables and the
small lean in `docs/v2/oracle.md`):

- **The joined gate reads 1,000 episodes per season (500–1499),** in two tables that must both pass. Same rule.
- **Every episode's seismograms are published**, losslessly compressed, about 135 GB for five seasons.

Still open before the joined gate:

- the cause of the lean (probabilities about 0.9 points high on average; the zone model is ruled out);
- exactness against a brute force: three checks ended without testing it, because the true source was not among the
  rows they used. They are rerun with it included;
- the other four zones through the full joined pipeline.

**Decided 2026-12-27 (maintainer):**

- **Strong shaking: real strong-motion or low-gain channels in V3.** The simulated world had no full scale. About 4.5 %
  of P-band channels pass a 24-bit digitizer's range, and 2 of 20 Cascadia scratch episodes overflow the file format.
  The lead recommended a lower gain with a disclosure for V3; the maintainer chose the real channels, though V3 may
  then miss January 15. The design and its time estimate come first.
  **Changed the same day (maintainer), on the noise sample:** V3 uses no strong-motion channels. Most are triggered or
  record 1 sample/s, and 52 of 57 sampled channel-days have noise under 3 counts, where whole-count rounding would make
  the oracle inexact. Instead every broadband clips at its real digitizer's full scale, and the oracle integrates the
  amplitude over exactly the interval that gives the clips seen. Strong motion is an open question for V3.1.
- **The gauge oracle's eps integral is fixed.** With metre-scale waves, pruning puts jumps in log L(eps), the
  interpolant overshoots them, and an unconverged value is kept, so a wrong catalogue row can win with certainty (7 of
  500 scratch episodes settled on a wrong row; 4 were traced, all to this). The built seasons follow the law; only labels
  change. Order: fix, pilot on scratch episodes, relabel episodes 0–499, rerun the gauge-only gate under the same
  rule. The first gate's results stay on record as the faulty oracle's.
- V2 gets no public note about this, because V3 replaces it.
- The rebuild and labelling budget goes from $400 to at most $600, if needed: the fixed oracle takes longer per label.
  Tier 2's $500 is separate and unchanged.

The brute-force rerun passed on three episodes that include the true source. All three settle by minute 3–4, so one
with several rows alive for longer is still to be compared. The other four zones passed their 20-episode checks.

**Decided 2026-12-28:**

- **Models (maintainer): the release round plays Claude Opus 5.6 instead of Claude Opus 5.5,** beside GPT-6.1 Terra. The
  list prices are the same and the $100 cap stays. Its rows are not comparable with the last release's 5.5 rows.
- **Labelling budget (maintainer).** The whole-job projection passed $550, so launches stopped. Approved: the last label
  slice, the gauge-only gates and the final seismic build. The joined labelling (episodes 500-1499) and the brute-force
  rerun need a new decision on a costed plan.
- **Oracle 0.9.3 (lead).** The site term's prior is cut at 8 sd in the generator and the oracle. No draw of a final or
  scratch season passes 8 sd, so no season is rebuilt. Each row is integrated over the whole support; what lies outside
  the core is scanned, and a proven bound was checked on 31 runs. The labels are tested, not proven.
- **Whole-count rounding (lead).** The seismic likelihood leaves it out, and the old bound of 0.93 % was wrong (99th
  percentile 14.8 %). The check fixed beforehand passed (largest change of p 3.8e-4 against 0.01, 20 episodes), so it is
  disclosed and not modelled.
- **Scope (maintainer).** V3 also gets regional errors in the seismic data, and towns: flooding on land, deaths and
  evacuation traffic, Hilo first. More noise days, the near-field desk, the behaviour model, strong motion, sub-minute
  origins and the return model are parked. The regional errors were dropped later the same day (below).
- **Towns budget (maintainer).** Hard cap $300, separate from the other budgets. The Hilo runs may use the Tier 2 job's
  temporary role on spot machines. That role is deleted once both jobs have ended.
- **Hilo hindcast (lead).** The check is the 2011 tsunami. The 1960 one is not attempted, and this is disclosed.
- **Pilot audit.** Claude Opus 5.6 played two pilot episodes with prompt p7-v3s1 and again with a reworded p8-v3s1. It
  avoided 53 % of the idle desk's loss over the two with p7 and 30 % with p8, at about $52 in all. Two episodes are not a
  result, and the scores are provisional because of the stations below.
- **Prompt (lead).** p7-v3s1 stays. p8 did not change the model's belief that it was a drill, and it scored worse.
- **Stations without modelled signal (maintainer, option A).** The audit found that stations within 5 degrees of a unit
  source or beyond 90 degrees carry noise only, in every episode. V3 shows them all as having no data, and their traces are
  left out of the public files. The oracle never read them, so labels and built seasons do not change.
- **Regional seismic errors stay out (maintainer).** On 20 pilot episodes they moved none of the minutes at which the
  oracle settles. Their effect on an agent was not measured. Station errors stay independent given the event's error, and
  this is disclosed (`regional_errors.md` on `v3-integration`).
- **Faster ruptures (maintainer).** Centroid times ran 20 % longer than Ye et al. (2016) at the median, and 11 % of the
  episodes were above twice that relation. Every rupture speed is multiplied by 1.13, so the mean below 15 km is their
  2.26 km/s. This was fixed before any result. Only V3's seismic files are rebuilt; the V2 catalogue, the tsunami bank and
  the gauge-only labels do not change. The joined labelling waits for the rebuild.
- **Gauge-only gate: pass** in all five seasons and pooled, on 2,500 episodes with oracle 0.9.3 (`v2-noisefix`, 9b7d5e9d).
  A lean of hit - p = -0.0066 (se 0.0032) remains and is disclosed.
- **Hilo 2011 hindcast (G4): fail.** The model is about 2 times too low at 7 survey points (K 2.09 against 0.8-1.25,
  spread 2.02 against 1.6). No town runs start until the cause is known and the maintainer has decided.
- **Towns: a time-limited attempt (maintainer).** The wave is too low offshore because the source leaves out the horizontal
  term, Hilo Bay over-responds, and Kings Landing is unexplained. The time and money limits are the lead's: until
  2027-01-02, at most $40 of the $300. The gate's points and limits do not move, and the first failure stays on record. If
  it still fails, towns go to the next version unless the maintainer decides otherwise.
- **Towns are out of V3 (maintainer).** The second attempt at the Hilo 2011 hindcast also failed (K 1.45, spread 1.95;
  `towns.md` section 7 on `v3-tier2`). The agent's task never used street-level flooding. Nothing on towns is promised for
  a later version. The towns budget is closed at about $17 of $300, and the Ofunato licence no longer needs checking.
- **Rupture rebuild budget (maintainer).** At most $45 for the rebuild and the repeated checks. The pilot has to pass
  before the final seasons are rebuilt.
- **Main score (maintainer).** One score per simulated task, computed when it ends:
  clip(1 - R_agent / max(R_idle, 1), 0, 1), with R the expected-cost regret in deaths-equivalent. The oracle scores 1. The
  raw regret stays beside it as a secondary number.
- **Task selection (maintainer).** Tasks where doing nothing scores more than 0.3 (R_idle < 0.7) leave the main set.
  Dropped tasks, drawn at random, come back as a quiet set for the false-alarm check: 5 % of the final count (the lead's
  pick from the maintainer's 1-8 %). They are in the training mix but not in the headline average. The calibration gates
  run on all labelled tasks before any selection. Uneven counts by region are accepted.

The streams' results (2026-12-24) are in `behaviour.md` and `ho2.md`, `seismic_tools.md`, `seismic_likelihood.md`,
`pstore.md`, `docs/v2/tier2.md` and `flowdepth.md`.

**Decided 2026-12-30 (maintainer), before joined labelling:**

- **DART release timing.** The emulator released a re-trigger's back-filled 1-min samples live when they touched the
  previous event-mode episode, up to 2 hours before that re-trigger (186 of 631 sampled episodes have a case; median
  warning 49 min). Fixed in dartsim-4 (9f7425a8 on v3-integration). The DART files of all 10,000 tasks are rebuilt
  before any joined label, a few episodes first; at most $90. Only the affected readings may change.
- **Joined labels for all 10,000 tasks, in two steps.** First episodes 500-1499 of each season (5,000), with the
  accuracy gate and the brute-force check on world 7. The other 5,000 follow only if both pass and the projected
  total stays within the limit. The whole rebuild and labelling job's limit goes from $600 to $740.
- **Tier 2 continues** within its $500 limit. The filtered far-DART reading that set off the stop rule (0.692) stays
  on record as a failure. The corrected reading (0.997) was made after seeing it, so a second, independent filter has
  to agree; if it doesn't, the work stops again. Tier 2's DART files are rebuilt with dartsim-4 too.
  **Limit raised to $530 later the same day (maintainer):** labels ran slower than Tier 1's (1.43 times on the one
  episode that finished, already above 1.66 on another), and the first label box ran short of memory and was stopped
  with 1 of 275 done. One larger machine finishes all 275 episodes, only if a measured projection fits.

- **Release model round approved**, at the suggested budget: Claude Opus 5.6 and GPT-6.1 Terra on the same episodes,
  hard cap $300 for everything in the round, smoke runs and reruns included. It starts after the joined gate, the
  brute-force check and the task selection. A plan that doesn't fit in $300 comes back to the maintainer first.
- **The human reference is what the real warning centre did.** The 19 held-out real earthquakes are reserved for
  showing it: PTWC's real warnings next to the models' on the same events, over the 7 US zones PTWC warns directly,
  with misses, false alarms and first warning times. It is labelled "PTWC's real warnings", not a human score, and
  kept apart from the 0-1 score on simulated tasks. Those tasks get no human score, and nobody is recruited to play
  them for V3.
- **A held-out eval set of about 50 tasks**, checked far more closely than the rest and costing at most $500 to run
  once on one model. Working design (lead): the 19 real earthquakes plus 31 simulated tasks from the two held-out
  regions, a few of them quiet, reported as two results and never averaged. The selection rule and the quality limits
  are fixed before any candidate is looked at, and no model result is used.
- **The release model round stays at $300.** Its few simulated tasks are published as examples, not a ranking.

**Decided 2027-01-01 (maintainer), after the labels and the accuracy check:**

- **State.** All 10,000 joined labels are done. The accuracy check passes on all of them, pooled and in all five
  seasons, and the brute-force check on world 7 passes (its limit went from $25 to $75; it cost $57.48). Selection kept
  3,780 tasks: 3,591 main and 189 quiet, 2,273 for training and 1,507 held out.
- **Tier 2 stays out of V3.** Its gate failed (`docs/v2/tier2.md` on `v3-tier2`): the nine policies rank alike on both
  tiers (tau 0.889, limit 0.7), but the approximate oracle gives large waves too much probability in all five zones.
  No V3 task or label uses Tier 2. V3 publishes the failure as a known limit: scores are exact within the linear wave
  model only. The cause is looked for from existing files, without holding up the release. Tier 2 cost $495.50 of $530.
- **The answer keys are fixed before release.** A second label of the 31 simulated eval tasks, with a new seed and 4
  times the draws, failed the checks as written: 0 of 31 on the label comparison, 23 of 31 on the score comparison
  (`docs/v3/model-runs.md` on `v3-integration`). The noise sits mostly in tasks where doing nothing costs little.
  In order, each step's rule written down before it runs:
  1. Find out whether it is sampling noise or a fault. A fault, or no clear answer, stops the work.
  2. The 31 eval tasks use the 4x label, checked against a third label of equal size by how far scores move.
  3. The 932 kept tasks with R_idle below 2 are relabelled at 4x. Tasks that no longer meet the selection rule are
     dropped and nothing is added back.
- **Limits.** The eval checks' limit goes from $20 to $35. The relabelling (estimated $65-80) counts against the
  rebuild and labelling job's $740, with the stop for the maintainer still at a projected $690.

**Decided later on 2027-01-01 (maintainer), after the noise check; it replaces steps 2 and 3 above:**

- **The noise check found no fault.** 39 relabels of the two most suspicious tasks put both labels inside the normal
  spread. But 4 times the draws did not reliably shrink the noise, and averaging separate labels helped only partly on
  the low-stakes task. Details: `docs/v3/model-runs.md` on `v3-integration`.
- **V3 drops main tasks with R_idle below 3** and keeps all 189 quiet tasks: 2,766 tasks are expected, 1,670 for
  training and 1,096 held out. The relabelling of 932 tasks is cancelled. The cutoff was set after measuring label
  noise on 31 tasks and before any model played. The evidence doesn't firmly separate a cutoff of 2 from 3.
- **The eval set stays at 50 tasks** (19 real, 31 simulated). The 8 simulated tasks below the cutoff are replaced. Each
  answer key is the average of 8 new labels, checked by comparing two halves: scores within 0.10 (0.05 before, which
  was tighter than the measured noise), and every task has to pass.
- **Limits.** The eval checks' limit goes from $35 to $45.
- **The model round has the maintainer's go** within its $300, once the eval set passes. The smoke runs come first, and
  a plan that no longer fits comes back to the maintainer.

## Held-out protocol HO-1 (fixed 2026-12-18, before the model's first run on the test scenario)

**Test data.** Cabinet Office, カムチャツカ半島付近の地震に伴う津波に関する住民調査, 単純集計結果 (e-Stat
statInfId 000040371420, pinned as `data/v3/heldout/estat_000040371420_tanjun_shukei.xlsx`, SHA-256 4f9c2641…).
Online panel, n = 4,300 in-zone residents of Hokkaido (1,281), Miyagi (603), Kanagawa (1,499) and Shizuoka (917).

**Gate statistics and bars** (the lead's decision D3):

| | Statistic | Observed | Bar | Sampling SE |
|---|---|---|---|---|
| S1 | evacuated, of all respondents (問5) | 1,012 / 4,300 = 23.53% | +/- 7 points | 0.65 |
| S2 | car, of evacuees (附問5-2, multiple answers) | 560 / 1,012 = 55.34% | +/- 10 points | 1.56 |
| S3 | under 15 minutes to the destination, of evacuees who recalled (附問5-3) | 486 / 784 = 61.99% | +/- 10 points | 1.73 |
| S4 | congestion seen, of evacuees (附問5-4) | 316 / 1,012 = 31.23% | +/- 10 points | 1.46 |

**Why these bars.** They are 4.5 to 11 sampling SEs wide, so they test transfer error (a model fitted on other
surveys, places and an event type), not sampling noise. For scale, the two in-zone tuning rates differ by 5 points
(26% and 31%), and the in-zone and mixed car shares by 0 to 15 points. Within 7 points of 23.5% keeps the
evacuation cost (linear in participation) within about 30%. Within 10 points on mode, speed and congestion is the
coarsest band that still separates a car-dominated from a walking evacuation and a gridlocked from a free one.

**Pass.** All four within their bars, for the primary run. No partial credit.

**Primary run.** `python -m tsunamisim_v3.heldout --run-label run0` at the commit that adds this protocol:
parameters `data/v3/behaviour_params.json` (primary fit); scenario `data/v3/scenarios/kamchatka2025.json` (JMA
product times by prefecture, ETAs, order lag 10 minutes [A], design weights = respondents per prefecture); 50,000
people per prefecture; seed 20251127; heaping measurement; non-car congestion visibility 0.5.

**Model-to-survey mapping.** S1: share of the simulated in-zone population that departs. S2: mean car probability
of evacuees (multiple answers counted as car if a car was used; the 7 who abandoned a car are not in 560). S3: share
of evacuees whose reported travel time (departure to arrival, heaped) is under 15 minutes, that is, true time under
12.5 minutes; non-recall (228 of 1,012) is assumed missing at random. S4: share of evacuees reporting congestion
(car users above the delay threshold; non-car evacuees on a congested link, with probability 0.5). Survey shares are
unweighted, so prefectures are weighted by respondents.

**Reported with it, not gated.**
- Monte Carlo spread over 5 seeds (20251127 to 20251131).
- Refit variants (each a full recalibration): face-value measurement; road load from sanriku2026 only; participation
  from sanriku2026 only and from shingu2025 only; car share including Miyagi; congestion threshold 2 and 10
  minutes.
- No-refit variants: non-car congestion visibility 0 and 1; advisory response off; order lag 71 minutes (Shingu's).
- Secondary, descriptive: evacuation by prefecture (the 2025-12-01 Cabinet Office material gives evacuees by region:
  508/1,281, 170/603, 188/1,499, 146/917) and congestion among car users (202/560 = 36.1%). The model has no regional
  covariates, so it cannot reproduce regional spread; this measures what that omission costs.
- The tuning fits next to the test numbers, Miyagi included ("report both").

**One clean run.** Run 0 is recorded verbatim (`data/v3/heldout/run0.json`, `docs/v3/heldout.md`) with its commit and
input hashes. Any change after run 0 makes a new model version, and its runs on this survey are labelled post-look.
They cannot pass HO-1 (decision 4).

**Disclosure.** The four observed values were in the brief before any design work, and I read the full test table
while extracting it (including the prefecture footnote). The design choices were made by rules (calibration rules 1 to
6), and the variants that a different choice would have produced are reported. Three choices were made after a rough
hand estimate of the outcome and are flagged as such: (1) adding shingu2025's congestion datum to the road-load fit
(the only far-field congestion measure; without it a hand estimate overshot S4); (2) using in-zone car shares only
(rule 2) instead of pooling Miyagi; (3) switching the departure delay from Weibull to Burr XII (Miyagi misfit). For
(1) and (2) the alternative is a reported variant (`road_sanriku_only`, `car_with_miyagi`). The roadmap's fifth
criterion (rank tau >= 0.8 across 50 draws) is not defined well enough to fix now and is left out of HO-1
(decision 6).

## Data and licences

Every file and raw source is listed in `data/v3/manifest.json` with URL, SHA-256, size and a quote of its terms.

| Source | Role | Terms (short; quotes in the manifest) | Pinned |
|---|---|---|---|
| Cabinet Office, Kamchatka survey tables (e-Stat 000040371420) | held-out test | e-Stat terms: free reuse incl. commercial; numeric data outside copyright; GSTU 2.0 / CC BY 4.0 compatible | the xlsx (27 KB) and extracted JSON |
| Cabinet Office, Kamchatka survey report (e-Stat 000040371351) | not used (cross-tabs are test material) | same | no (raw/, hash) |
| Cabinet Office 2025-12-01 material (r7_3shiryo1) | secondary test facts | bousai.go.jp: no reuse licence stated | facts only |
| Cabinet Office 2025-10-30 material (r7_2shiryo3) | JMA product and first-wave times | same | facts only |
| Cabinet Office, 2026-04-20 Sanriku survey | tuning | same | facts only |
| CAO/FDMA 2010 Chile survey | check | same | facts only |
| 2011 Tohoku interview survey | check | same | facts only |
| Miyagi Prefecture survey (2025-10-28) | tuning | copyright; no reproduction except private use or quotation | facts only |
| Hasegawa and Takabatake 2026, JDR 21(4):837 (Shingu) | tuning | CC BY-ND 4.0 | facts only (figures read, not redistributed) |
| Honolulu AAR (July 2025 warning) | tuning (US shadow traffic) | honolulu.gov: free to copy unless stated otherwise, no warranty; vendor co-prepared, hosted on veoci | facts only |
| Berkeley AAR and survey summary (2024-12-05 warning) | context | not checked | no |
| NIED MOWLAS data policy | near-field constraints | redistribution of data files prohibited; registration | nothing fetched from NIED |

Not redistributable or not cleared, for the lead: every bousai.go.jp PDF (no stated licence; the site moved to the
National Disaster Management Agency on 2026-11-02, and its notice covers links and disclaimers only), the Miyagi
PDF (copyright, quotation only), the Honolulu AAR PDF (vendor co-prepared, no warranty), the Berkeley AAR (terms not
checked), and anything from NIED.

## Decisions for the lead

Decisions 1 and 2 are settled by the maintainer's licence decision of 2026-12-18 (V2 decision 14). Pin the
bousai.go.jp PDFs and the Honolulu AAR PDF. Pin the CC BY-ND paper unchanged; the licence allows verbatim copies.
The Miyagi PDF stays facts only: its terms forbid reproduction beyond private use and quotation. This is to be done
in V3's next round.


1. **bousai.go.jp licence gap.** Options: (A) keep facts only, as now; (B) cite the older Cabinet Office terms (GSTU
   2.0) as covering these PDFs; (C) ask the agency. *Recommend A*: the numbers are facts and nothing needs the PDFs.
2. **Miyagi and Honolulu as facts only.** Options: (A) as now; (B) also pin the PDFs. *Recommend A.*
3. **The prefecture breakdown exists** (2025-12-01 footnote), contrary to the brief. Options: (A) descriptive only,
   as in HO-1; (B) a regional gate in a later protocol (HO-2) once regional covariates exist. *Recommend A now,
   B with M2's census covariates.*
4. **After an HO-1 failure.** Options: (A) record it, keep the behaviour track secondary, and add covariates (car
   ownership, urbanity, distance from census and OSM) in M2, testing them on a fresh held-out survey; (B) re-tune
   on the Kamchatka survey and test elsewhere (it would become tuning data); (C) widen the bars. *Recommend A*;
   candidate fresh tests: later Cabinet Office surveys, the HDOT study for the US, a Tonga 2022 survey.
   **Decided 2026-12-22 (maintainer): A.** Run 0's failure on S2 stays on record and the behaviour track stays
   secondary. M2 adds car ownership, urbanity and distance; the new model version is tested once on a fresh survey,
   under a protocol (HO-2) fixed before its first run.
5. **Same-event tuning.** Miyagi (lead's choice) and Shingu (Wakayama, mine) are the same event as the test, in
   other samples. Options: (A) keep both; (B) drop Shingu (the far-field congestion datum goes too). *Recommend A*;
   the `road_sanriku_only` variant shows what B would do.
6. **The roadmap's "rank tau >= 0.8 across 50 draws."** Undefined: rank of what (towns, scenarios, policies) between
   what (B and C, or draws of the model)? Options: (A) Kendall tau between B's and C's cost rankings of a fixed set
   of agent policies over 50 parameter draws (M5 gate); (B) drop it. *Recommend A.*
7. **Near-field layouts and NIED's terms.** Options: (A) "S-net-like" synthetic layouts built from the published
   network geometry (unit counts, cable segments, spacing) in open-access papers such as Aoi et al. 2020, with no
   NIED file; (B) coordinates digitised from open-access figures; (C) ask NIED whether a station list may be
   redistributed. *Recommend A now, C if exact positions turn out to matter.*
8. **US shadow traffic.** The US road-load multiplier (x12.5) comes from the AAR's quote of HDOT's initial finding.
   The public-records request to HDOT is pending (reply due 2027-01-04); nobody was contacted. Options: (A) keep
   x12.5, marked uncalibrated, until the reply; (B) leave US congestion unmodelled until then. *Recommend A.*
9. **Non-car congestion visibility.** Unidentified by tuning data; 0.5 primary, 0 and 1 reported. Options: (A) keep;
   (B) set 0 (walkers report only their own delays). *Recommend A* until a tuning survey asks walkers.
10. **Value of gridlock time.** Options: (A) the D2 rate per person-hour in queue; (B) a higher rate (exposure in
    cars). *Recommend A for M3*, revisit with M4's lethality for people in cars.
11. **Imminence.** Should a short time to arrival strengthen the cue (people respond to "arrives in 10 minutes")? Not
    in B; candidates come from the near-field data in M6.
