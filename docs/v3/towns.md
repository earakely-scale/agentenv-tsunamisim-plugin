# V3 towns: flooding on land, deaths and town traffic (M4 and M5 in V3)

> **Closed for V3 (2026-12-29).** The maintainer decided to skip towns for V3. V3 has no town flooding, no deaths
> per cell and no town traffic, and nothing on this page is promised for a later version. Both G4 hindcast attempts
> at Hilo failed and stay on record as they are: attempt 1 (K 2.09, κ 2.02) and attempt 2 with the authors'
> horizontal term (K 1.45, κ 1.95 on the fixed points; K 1.19, κ 2.16 on the MSL version). The held-out Kamchatka
> 2025 check, run with attempt 2's grids, supported the model's response at Hilo's tide gauge (DARTs 1.09, gauge
> maximum 1.08, RMS 1.21). No town bank, G3 run or Ofunato work was done. The code and data stay on this branch,
> unused by V3. The page below is kept as written; its status line and plans describe the work before it closed.

Status (before closing): design only, 2026-12-28. Nothing here is built or run. There is no paid compute until the maintainer approves
a budget, and Tier 2's $500 is not used for any of it. This page starts from `flowdepth.md` (towns, grids, the three
open choices FD-1 to FD-3), `behaviour.md`, `PLAN.md` (M4, M5, decision 6) and V1/V2's cost code
(`src/tsunamisim_core/scoring.py`, `src/tsunamisim_v2/oracle.py`, `docs/weights-d2.md`). The decisions are at the end,
as A/B/C.

## Summary

- **Towns.** Hilo (zone HI-HILO) and Ofunato (JP-SANRIKU; FD-1 A).
  - Crescent City can't be scored. V1's 46 zones are PTWC's area of responsibility, and California is NTWC's, so no
    product the agent issues applies there.
  - It can be modelled for a report only (decision T-1).
- **Elevation data (FD-2).** Japan does have open nearshore bathymetry finer than 15″:
  - the Cabinet Office's 2005 grid for the Japan Trench and Kuril Trench, 50 m along the whole Pacific coast from
    Hokkaido to Shizuoka, on the G-spatial Information Center;
  - GtTM, a 2″ (about 50 m) grid derived from it, under CC BY 4.0.

  The Cabinet Office grid's licence could not be read (the site refuses automated access). GtTM is hosted by NIED,
  which collides with V3's rule against NIED records. Land comes from GSI's 5 m DEM at 1″.
- **No finished bank run can be reused as a town run.** The bank keeps no checkpoints and no frames, and restarts
  aren't bit-identical. Town runs are new runs, using the bank's build, configuration and case files.
- **Deaths (FD-3).** Recommended: Jonkman et al. (2008). It is still the only published function found that meets all
  three of the maintainer's conditions: depth and speed, people still exposed, no evacuation inside.
  - It was fitted to river and coastal floods.
  - Its rapidly-rising-water branch (50 % at 4.3 m) is close to the Banda Aceh tsunami fragility of Koshimura et al.
    (2009), which gives 50 % at 3.9 m by depth alone, after an event with almost no warning.
- **Who is still there.** By default V1/V2's own inputs:
  - the share each level moves, c (warning 0.35, range 0.25–0.60);
  - the Miyagi departure curve F;
  - the pre-arrival share BETA = 0.5.

  The behaviour model stays out. Across the stated range of c, the deaths among people still there move by up to
  about 1.9 times.
- **Traffic.** SUMO in both towns, report only. No evacuation traffic study for either town is public. Hawaii DOT's
  hourly counts for July 2025 (received 2026-12-28, section 4) allow a normal-day check and a reported warning-day
  comparison in Hilo, but cannot calibrate evacuation demand, so no SUMO output is validated well enough to score.
- **Scoring is feasible and exact,** in two forms:
  - **cheapest:** the two zones' miss costs recalibrated from the town runs, re-scored from the labels already made,
    with no new oracle run;
  - **full:** deaths per catalogue row from a surrogate fitted to town runs. The oracle is exact by construction, the
    surrogate's error is measured, and the two zones need new tables.

  Neither version gives the agent anything new to see or do. Only two zones' prices change, which weakens the case for
  scoring (section 6).
- **Hilo's 2011 hindcast (G4) fails:** K 2.09 and κ 2.02 (section 7).
  - The diagnosis puts the shortfall offshore, from the vertical-only source; Tier 1 is as low on the same source.
  - Hilo's tide gauge matches its record, because the model's bay over-resonates (option D); the nest's bathymetry
    matches the DEM.
  - No G3 run or town bank has been launched. A second attempt with the authors' horizontal term is drafted,
    not run; the maintainer decides.
  - A time-limited second try on Hilo (to 2027-01-02, at most $40) is planned in section 7, with its tests and
    readings written before running and the 7 points kept blind until attempt 2's configuration is frozen.
    Before any run: Kuril's recorded gain is 2.8 times 2011's, so 2011's record is atypically low and the model's
    excess is not shown to be an error; the horizontal term passes its field check. R1 (finer, wider, earlier grids)
    and R3 (cfl 0.5) change nothing beyond their thresholds, so attempt 2 is attempt 1 plus the horizontal term.
  - **Attempt 2 fails too:** K 1.45 and κ 1.95 on the fixed points; K 1.19 and κ 2.16 on the MSL version. κ fails on
    Kings Landing. The held-out Kamchatka 2025 check supports the model's response at Hilo's gauge. Towns move to the
    next version unless the maintainer decides otherwise ($10.71 spent of the $40).
- **Cost** at the bank's measured spot rates ($1.18 per box-hour, all-in):
  - cheapest useful version (two towns, scored through recalibrated constants, no SUMO): **$80–300**;
  - full version (surrogate, SUMO, hindcasts): **$120–480**, plus relabelling the two zones at the labelling stream's
    rate, not costed here.

  The engineering, not the compute, sets the wall time:
  - about 2 weeks for the cheapest version once the Japanese data is cleared;
  - 5–6 weeks for the full one.

  V3's January 10–15 target is at risk even for the cheapest version.

## 1. Flooding

### Towns (FD-1 resolved)

| Town | Zone (V1) | Source zones of V2 that reach it | Why | Validation events |
|---|---|---|---|---|
| Hilo, Hawai'i | HI-HILO (E2 7,069; E3 15,486) | all five (Kuril-Kamchatka, Japan Trench, Aleutians, Cascadia, Peru-Chile), far field | the far-field reference: 96 deaths in Hilo in 1946 and 61 in 1960; 2011 harbour currents | 1946, 1960, 2011 |
| Ofunato, Iwate | JP-SANRIKU (E2 110,000; E3 345,384) | Japan Trench near field; Kuril-Kamchatka regional; the rest far field | near field and far field in one town; 53 deaths in Ofunato in 1960 (Chile, no warning before arrival); the 2011 joint survey's dense heights; the 2026 Iwate survey (tuning data) has car shares and congestion | 1960, 2010, 2011 |

**FD-1: Ofunato (A)**, not Hanasaki (B) or Kushimoto (C).
- The near-field desk, on which `flowdepth.md`'s case for Hanasaki rested, has moved to V3.1.
- Ofunato's zone is one of V2's five source zones' near field (Japan Trench). Its validation set is the richest:
  1960, 2010 and 2011.
- Kushimoto lies on the Nankai Trough, which V2 doesn't model.

**Ofunato's caveat:** its coast was rebuilt after 2011. The bay-mouth breakwater was rebuilt by 2017, and there are
new seawalls and raised land. Today's DEM is not the 2011 town, so a 2011 hindcast tests the hydrodynamics only
approximately (gate G4). Hilo's 1960 downtown is parkland today, which has the same effect. The breakwater has to be
added to the grid from its published dimensions if the DEM leaves it out.

**Crescent City.** `flowdepth.md` listed it under "(northern California)", but V1 has no such zone. V1's zones are
PTWC's area of responsibility: Hawaii, the US Pacific territories and other nations. The US West Coast and Alaska are
NTWC's. A town whose warnings the agent doesn't issue can't enter the agent's cost. Decision T-1 offers it as
reported only, or a second PTWC town instead (Kahului or Pago Pago, both with NCEI DEMs).

### Grids

As in `flowdepth.md`, with three changes to cut cost:
- **Nest.** GeoClaw levels 5 (3″, ratio 5) and 6 (1″, ratio 3) are allowed only in a box of about 10 × 10 km around
  the town and its harbour. They are forced from the first wave's arrival at the town's gauge (`coops:1617760`,
  `ioc:ofun`).
- **Build.** The bank's build: Clawpack 5.15.0 with the topography fix and the longer AMR free list, exe `76d62ba4…`.
  Town DEMs are more topography files over a moving seafloor, which needs the fix.
- **Outputs.**
  - fgmax at 1″: maximum depth, speed, momentum flux and first-wet time;
  - fgout every 30 s over the box: the rise rate (Jonkman's rapid-rise branch) and the flow's time history.

  A few MB per run.
- **Change 1: stop early.** A town run ends 6 h after the first wave reaches the town, not at the bank's 24–36 h. From
  Japan, Hilo's run is about 14 h; for Ofunato from the Japan Trench it is 6 h.
- **Change 2: refine only the town.** No 15″ refinement around other gauges.
- **Change 3: sea level at MSL** (lead's choice), the datum of Tier 2's outer grids. The town DEMs (NCEI's are at mean
  high water) are shifted by the local tidal datum offset. MHW is reported as a sensitivity: it floods more.
- **Physics.** SWE only, as in Tier 2 (T2-10 A). Manning n 0.025, with 0.035 reported. Dispersion and debris are not
  modelled, which is a stated limitation.

**Which episodes get a town run.** Rows from the catalogue, stratified by the Tier-1 crest at the town's gauge and
drawn with a recorded seed:
- **classes:** Tier-1 crest below 1 m, 1–3 m and at least 3 m, which are V1's thresholds;
- **exclusions:** no final-season episode, so no hidden truth is involved;
- **screen:** a row is run only if its Tier-1 crest at the town is at least 0.3 m. Below that, D0 = 0 is assigned,
  and the rule is checked on 10 rows below the screen.

**Hilo's draw (fixed 2026-12-28, before the draw; `towns.DRAW`, `towns.draw_rows`, `scripts/v3_towns.py draw`).**
- **Frame:** every row of the five season catalogues (n20000 each). Each row's Tier-1 crest Z at HI-HILO comes from
  `crest`: the store's unperturbed series × the gauge's site factor (3.43), through V1's truth record, with eps = 0.
- **No hidden truth:** only catalogue rows are used. No season's episode list is read, so "no final-season episode"
  is met by never selecting from a season. Reading the lists to exclude their rows would itself use the hidden truth.
- **Strata, in this order:**
  - 10 rows below the screen (series peak 0.2–0.3 m, so Z < 0.3 m);
  - 10 rows with Z 0.3–1 m;
  - 25 rows with Z 1–3 m;
  - 25 rows with Z ≥ 3 m.
- **Drawing:** uniform without replacement, with one numpy PCG64 generator, seed 20261228. The frame is sorted by
  (catalogue, row) first.
- **Class means:** pooling the catalogues weights each one by how often it gives a crest in the class. Means per
  catalogue are reported beside them.
- **G3's row:** the drawn row with the largest Z.

### Elevation data and licences (FD-2 resolved)

| Town | Data | Resolution | Licence | State |
|---|---|---|---|---|
| Hilo | NOAA NCEI "Hilo, Hawaii 1/3 arc-second MHW Coastal DEM" (Tsunami Inundation Gridding Project, 2011; doi:10.25923/t53r-vs76), built for NOAA's tsunami forecast models | 1/3″ | U.S. Government work, public domain | found and confirmed in NCEI's catalogue; not downloaded |
| Ofunato, land | GSI 基盤地図情報 数値標高モデル, 5 m (DEM5A, laser) | 5 m | GSI content terms (Public Data License 1.0: attribution and a note of processing). Whether a published resampled grid needs a Survey Act (測量法) application is unanswered | found; the question to GSI (FD-2 A) is still to be sent, by the maintainer, not by me |
| Ofunato, sea (1) | Cabinet Office, Central Disaster Management Council, 日本海溝・千島海溝周辺海溝型地震に関する専門調査会, terrain data (2005). Built from Japan Coast Guard digital bathymetry, basic sea maps and charts, and GSI's 50 m land grid. Covers the whole Pacific coast from Hokkaido to Shizuoka at 50 m, nested in 150, 450 and 1,350 m; Tokyo Datum, its own transverse Mercator | 50 m (≈ 2″) | distributed on the G-spatial Information Center; **licence not read**: the site refused automated access (403/503), so a person has to read the dataset page | found (described in GtTM's build notes, below) |
| Ofunato, sea (2) | GtTM, Global tsunami Terrain Model (Chikasada 2020, OpenTSUNAMI-kiyuu; doi:10.17598/NIED.0021). All Japan at 2″, from the Cabinet Office's Nankai (2012) and Japan Trench/Kuril (2005) grids and GEBCO 2019 | 2″ | **CC BY 4.0** (verbatim on its page: "permits use, sharing, adaptation, distribution and reproduction in any medium or format as long as you give appropriate credit to Naotaka CHIKASADA 2020 and the source"). Hosted by NIED (bosai.go.jp) under an NIED DOI | found |
| fallback, sea | GEBCO 2024 / ETOPO 2022 | 15″ | open | Ofunato Bay is 1.5–3 km wide, 3–6 cells at 15″: not usable for inundation |

**FD-2 resolved, with a decision (T-2).** Open nearshore data at about 50 m does exist for Ofunato (and Hanasaki).
It is coarser than the 1″ target at sea but adequate under a 1″ land grid. The land then comes from GSI 5 m at 1″, and
the sea is upsampled from 50 m.
- **A.** The Cabinet Office grid directly, if its G-spatial page allows redistribution.
- **B.** GtTM, CC BY 4.0, as an explicit exception to "no NIED record is fetched, stored or redistributed" (PLAN).
  That rule was written for MOWLAS records, whose policy forbids redistribution, but GtTM's own licence allows it.
- **C.** Neither clears: Ofunato is modelled for a report only, or V3 scores Hilo alone.

**Why Ofunato is waiting (2026-12-28).** The maintainer approved Hilo first. T-2 stays open until a person has read
the Cabinet Office dataset's page on the G-spatial Information Center. That site is offline for a security shutdown,
planned from 2026-12-29 00:00 to 2027-01-03 24:00 JST (notice: https://aigid.jp/2026/12/3563/), with services
returning in stages after that. The licence is read once it is back. Until then:
- no copy of the dataset or of its page is sought from archives or mirrors;
- nothing is downloaded from the Cabinet Office, NIED or GSI;
- Hilo goes on alone.

The 2011 hindcast can use the 2005 grid's pre-2011 land at 50 m, which gives a fairer 2011 town than today's DEM.

Each file pulled gets its URL, SHA-256 and licence in the manifest, as the existing pins do. A grid derived from GSI
data carries PDL 1.0's attribution and a note of the processing.

### Population and evacuation zones

| Data | Use | Licence | State |
|---|---|---|---|
| US Census 2020 P.L. 94-171 block populations and TIGER/Line blocks | Hilo residents per 1″ land cell (uniform within the block's land cells) | public domain | not pulled |
| e-Stat 2020 census, 1/4 regional mesh (250 m) | Ofunato residents per cell (the behaviour track pinned 500 m squares) | e-Stat terms (CC BY 4.0 compatible) | not pulled |
| Hawaii Statewide GIS Program: Tsunami Evacuation Zones and Extreme Tsunami Evacuation Zones (Hawaii County, 2025) | which cells a warning (standard zone) or a major warning (extreme zone) moves | no licence stated; only the State's disclaimer. Used as input. The source files stay out of the repository and the dataset (maintainer, 2026-12-28); derived per-zone numbers are published with the source cited | pinned by SHA-256 (standard `3fe8701c…`, extreme `1f33a253…`) |
| Ofunato: Iwate Prefecture's 津波浸水想定 (2022) or the city's hazard map | Japan empties the whole mapped zone under a warning (as V1's A_z2 assumes) | terms not checked | not found yet |

People present follow V1's conventions (D2 section 3):
- residents × 1.1 (24-hour mean);
- Hawaii's hotel visitors added inside the standard zone (Hilo 4,400, as in E2). E2 is (P_warn + V) × 1.1, so
  visitors also take the 1.1. E3's 26 % more visitors in the extreme zone is not added in the town.

**Hilo's visitors (fixed 2026-12-28, before any deaths are reported; `towns.VISITORS`, `towns.place_visitors`,
`scripts/v3_towns.py visitors`).**
- **Properties:** OSM lodging features (tourism = hotel, hostel, guest_house, apartment or motel) in the box, one per
  name, whose cell is in the standard zone. That gives 15 properties.
- **Weights (rooms):**
  - OSM's rooms tag where present (SCP Hotel, 128; it is the former Hilo Seaside Hotel at 126 Banyan Way);
  - else the room counts in Table 19 of the 2014 Banyan Drive tourism market study for the State's DLNR (Grand
    Naniloa 325, Hilo Hawaiian 286, Reed's Bay 25 of its 60 units, Arnott's Lodge 20), used as facts;
  - else 18, the smallest property in that table.
  - Total: 964 rooms.
- **Placement:** each property's share of the 4,400 goes evenly to the standard-zone land cells within 60 m of it.
- **Result:** 161 cells.
- **Visitors per room:** the 4,400 is V1's figure, about 4.6 per room here. It is kept as V1's exposure, not
  re-derived.
- **Licence:** OSM is ODbL 1.0, so the visitors layer is a derived database. It goes into the dataset only with
  ODbL's attribution and share-alike.

The town's share of its zone's exposure is computed. For Hilo it is most of HI-HILO's E2. Ofunato is part of
JP-SANRIKU's 100 km extent.

### Validation (hindcasts)

| Town | Event | Source model | Observations |
|---|---|---|---|
| Hilo | 1946 Aleutian, 1960 Chile, 2011 Tohoku | published source models (one per event, cited when chosen) | NCEI/WDS historical runup database (public domain); 1960 inundation limit (USGS Circular 1187) |
| Ofunato | 1960 Chile, 2010 Chile, 2011 Tohoku | same | 2011 Tohoku Earthquake Tsunami Joint Survey Group heights (terms to check); NCEI database |

The deaths of 1946 and 1960 are a tempting check of Jonkman's function on tsunamis. They need the population of that
time per cell, so they are reported, not gated.

**How G4 is computed (fixed 2026-12-28, before any hindcast run).** Code: `towns.dedupe_observations`,
`towns.model_height`, `towns.aida`; `scripts/v3_towns.py obs` and `g4`.
- **Hilo 2011.** Source: Satake et al. (2013), already pinned for V2 (`tohoku2011-satake2013`). It runs with the
  Tier 2 bank's source physics: the total slip at once, vertical Okada only. The authors' horizontal-motion term is not
  modelled. Sea level is MSL, with no tide.
- **Observations.** NCEI's runup records of the event (tsunami event 5413) inside the town box: survey records (type 5)
  with a height. Records with the same place name and height within 150 m are one observation at their mean position
  (the database repeats survey points). This gives 7 observations from 14 records, 0.74–2.26 m, in
  `data/v3/towns/hilo/g4_obs_2011_tohoku.json`. The tide-gauge record (1.33 m) is reported only.
- **Model height.** The largest maximum surface elevation (h + B, MSL) over cells ever wet within 50 m of the point,
  else within 150 m. A point with no wet cell within 150 m is counted as dry in the model and left out of K and κ.
- **The 2011 source leaves out horizontal motion.** Satake et al. computed their tsunami with the horizontal-motion
  term; the hindcast uses vertical Okada only, as the Tier 2 bank does.
- **No Chile-source event is checked for Hilo** (maintainer, 2026-12-28). 1960 Chile was Hilo's deadliest tsunami
  after 1946 (61 deaths in Hilo, NCEI). It was left out for two reasons:
  - NCEI's 24 records in the box mostly share one rounded position (19.733° N, 155.067° W), so they can't be
    compared point by point;
  - no machine-readable, tsunami-constrained source was found in a short search (Ho et al. 2019, JGR 124, 2812–2828,
    is the candidate).

  G4 needs one passing event per town, so 2011 carries Hilo. Hilo's validation therefore covers a Japan source only,
  not Chile's long-period waves.

## 2. Deaths per cell

### The search (2026-12-28, brief)

| | Function | Depth and speed? | Exposure separate (no evacuation inside)? | Fitted to | Verdict |
|---|---|---|---|---|---|
| A | Jonkman, Vrijling and Vrouwenvelder (2008), Natural Hazards 46:353–389 (equations from Jonkman 2007, thesis §7.4): breach zone F = 1 where h v ≥ 7 m²/s and v ≥ 2 m/s; rapidly rising water (w ≥ 0.5 m/h, h ≥ 2.1 m) F = Φ((ln h − 1.46)/0.28); elsewhere F = Φ((ln h − 7.60)/2.75) | yes, plus rise rate | **yes** | river and coastal floods (1953 North Sea, 1959 Ise Bay) | meets all three conditions |
| B | USACE HEC-LifeSim (Technical Reference Manual 2.0, 2020): people sorted into lethality zones by depth-velocity stability of people, vehicles and buildings; a fatality-rate distribution per zone from historic dam and levee failures | yes | yes (warning and evacuation are a separate module) | dam-break and levee floods (fast, like tsunamis) | meets the conditions in form, but the zones need a building inventory (US National Structure Inventory); none for Japan |
| C | Koshimura, Namegaya and Yanagisawa (2009), JSCE B 65(4):320–331: death ratio Φ((h − 3.92)/1.15), Banda Aceh 2004 | **depth only** | close: almost no warning | a tsunami | fails the speed condition |
| D | Suppasri et al. (2016), Front. Built Environ. 2:32: FR = 1.26 H^1.23 (%) | depth only | **no**: 2011's evacuation is inside | a tsunami | fails two conditions |
| E | USBR RCEM (2015): fatality rate against depth × velocity, by warning class | yes | no: the warning class is part of the curve | dam failures | fails condition 3 |
| F | Hazus 6.1 tsunami casualties | 2 m depth line | no: its own evacuation model | expert-set | fails conditions 1 and 3 |
| G | Harbitz et al. (2016), Coastal Engineering: vulnerability by depth and building class | depth | in part | tsunami (Ishinomaki hindcast) | fails the speed condition |

A 2026 study (Stochastic Environmental Research and Risk Assessment, doi:10.1007/s00477-026-03198-y) finds that
evacuation efficiency explains most of 2011's fatality ratios, ahead of depth. This is why a fatality ratio over the
whole population (D, E) can't be used with a separate evacuation input.

**Recommendation (FD-3): A, Jonkman 2008**, the maintainer's three conditions applied as written.

**Its mismatch, stated in the docs.**
- It was fitted to river and coastal floods, with slower currents and no debris-laden bores.
- Its breach-zone threshold comes from dike breaches.
- Tsunami water rises far faster than 0.5 m/h, so the rapid-rise branch applies wherever h ≥ 2.1 m. That branch gives
  50 % at 4.3 m, close to the tsunami fragility C (50 % at 3.9 m after an event with almost no warning).
- Below 2.1 m it falls back on the slow branch: about 0.6 % at 2 m. That is probably low for a tsunami bore: C gives
  5 % at 2 m.

C (depth only, tsunami-fitted) and B's zone rates where they apply (Hilo) are reported beside A as sensitivities. Each
equation is re-read from the thesis before implementation. The extraction here is `flowdepth.md`'s.

### From flow to deaths

For a town run (or a catalogue row through section 5's surrogate):

    D0 = sum over land cells j of P_j × F(h_j, v_j, w_j)

- P_j: the people present in cell j (section 1);
- h_j, v_j: the fgmax depth and speed;
- w_j: the rise rate from fgout over the 30 minutes before the maximum depth.

D0 is the deaths if nobody leaves. Cells that never get wet contribute nothing. People in cars are counted at their
home cell (SUMO, section 4, reports how many are on flooded roads at arrival instead).

## 3. Who is still there

The behaviour model (v3b-1) failed HO-1 and HO-2, and V3 ships nothing experimental. So the default is the evacuation
input V1/V2's cost already uses (`docs/weights-d2.md` §4.2; `scripts/derive_weights.py`):
- the share a level moves:
  - advisory, of beach and harbour users: c1 0.70 (range 0.50–0.90);
  - warning: c2 0.35 (0.25–0.60), anchored on CAO 2010 (37.5 %), Miyagi 2025 (25.5 %) and Iwate 2026 (26–40 %);
  - major warning: about 0.40 in the w3 derivation [A], range 0.25–0.70 [A];
- the departure curve F: 0.393, 0.754 and 1 at 15, 30 and 60 minutes after the level (Miyagi 2025);
- BETA = 0.5: half of a miss is avoidable only before arrival, and half by holding the level during the hours after
  it.

A cell in the zone a level empties loses c × F(L) of its people by arrival, L being the lead in minutes. Deaths among
the people still there are therefore D0 × (1 − c F(L)), cell by cell. The cost charges the avoidable part, c F(L) D0,
which is how V1's M already works: M is deaths a warning avoids, c × D × footprint.

**How the deaths of those still there move across the stated range** (share of D0 still exposed):

| Lead L | warning, c = 0.25 | 0.35 (V1) | 0.60 | major, c = 0.25 | 0.40 (V1) | 0.70 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 min | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 15 min | 0.90 | 0.86 | 0.76 | 0.90 | 0.84 | 0.72 |
| 30 min | 0.81 | 0.74 | 0.55 | 0.81 | 0.70 | 0.47 |
| ≥ 60 min | 0.75 | 0.65 | 0.40 | 0.75 | 0.60 | 0.30 |

With an hour's lead, the deaths of those still there move by 1.9 times across the warning's range and 2.5 times across
the major warning's. The deaths avoided, which is what the score charges for a miss, move by 2.4 and 2.8 times. D0 itself
(hazard, grid, the lethality function) is the larger uncertainty, and the docs report it as a band. In the full
version, both towns' deaths are reported over this grid of c, beside the scored central value.

### Alternatives

| | Who is still there | What it would claim | What has been tested |
|---|---|---|---|
| **A (recommended)** | V1/V2's c, F and BETA, per cell by evacuation-zone membership | deaths among people a level would not have moved, under V1's assumed compliance; not a prediction of behaviour in these towns | compliance anchored on three Japanese surveys; F fitted exactly to Miyagi 2025; nothing tested in Hilo or Ofunato |
| B | the behaviour model v3b-1 | response to timing, cancellations, returns and congestion | failed HO-1 (car share) and HO-2 (evacuation 26.6 % against 34.3 %; short trips); excluded from V3 by the maintainer's rule; about 10 % estimated chance of passing on a fresh survey |
| C | Hazus-style pedestrians: a lognormal departure time and walking times from USGS's Pedestrian Evacuation Analyst (published for Hawaii's standard and extreme zones) | spatial walking realism: people far from high ground are caught | Hazus's parameters are expert-set; USGS's times are modelled, not observed; no Japanese counterpart, so the two towns would differ in method |

A no-evacuation figure (D0) is reported under every option, as the hazard's scale.

## 4. Town traffic (SUMO)

| Item | Choice | Licence |
|---|---|---|
| Simulator | Eclipse SUMO (pinned release) | EPL-2.0 OR GPL-2.0-or-later (the core since 2017; bundled foreign code under its own licences) |
| Roads | OpenStreetMap through `netconvert`; lane counts and speeds checked against imagery-free defaults | ODbL 1.0: attribution; a published SUMO network is a derived database and must be ODbL |
| Population | section 1's cells | as above |
| Destinations | Hawaii's Tsunami Safe Zones (state open data); GSI's 指定緊急避難場所 data for Ofunato | state terms not read; GSI terms |
| Demand | option A's evacuees: c × residents in the zone; departures by F after the level; car share 0.55 (Kamchatka 2025 in-zone), range 0.40–0.75 (Iwate 2026 in-zone 0.70); walkers at 1.2 m/s (Wood and Schmidtlein 2012); background traffic by hour (Hilo: from Hawaii DOT's July 2025 Tuesday counts, below); shadow evacuees from outside the zone at 0, 1× and 12.5× (Honolulu 2025, uncalibrated), reported | — |
| Outputs | clearance time (90 % and 100 % of evacuees at a destination), delay per vehicle, longest queue, vehicles on cells wet before they clear (from the town run's first-wet times) | — |

**What it can be validated against.** No evacuation traffic study for Hilo or Ofunato is public, and Japan's 2011
probe data are proprietary.

**What Hawaii DOT sent (received 2026-12-28, in reply to the project's records request).** Hourly volumes by station,
direction and lane for every day of July 2025, at 90 permanent count stations (179 station-directions) on Oahu,
Hawaii Island, Maui County and Kauai, with a station list giving each station's location. The files are FHWA
Traffic Monitoring Guide 2013 hourly volume records. Their column layout was checked against the guide's table 7-9:
- every record is 143 columns long, one per lane per day;
- the day-of-week codes agree with the calendar;
- no hour is blank;
- every record's restriction code (column 143) is 0, so the counters flagged no device problem.

The reply stated no reuse terms. The raw files are therefore not committed. Ratios derived from them, citing the
source, are.

What the counts allow:
1. **G10's normal-day check in Hilo, a weak test.** Only one station lies inside Hilo's town box: Kanoelehua Avenue at
   MP 1.3, two directions, 3 and 4 lanes. Three more lie 8–10 km out:
   - Hawaii Belt Road MP 5.29;
   - Hawaii Belt Road (Route 19) MP 8.01;
   - Kaumana Drive MP 5.98, one of whose directions fails a sensor screen (a deviation over 25 % before the warning,
     or an hour of zero).

   They count only if the SUMO network reaches them. "GEH < 5 on ≥ 85 % of counted links" over 2 to 8 links checks
   the main southern artery, not the downtown grid or the routes to the safe zones.
2. **A reported warning-day comparison, not a gate.** The 29 July 2025 warning (issued 14:43 HST; first arrival
   estimated at 19:17) shows in the counts. The table compares 29 July with the mean of the four earlier Tuesdays
   (1, 8, 15, 22 July); each hour column covers the hour starting then.

   | Hour starting (HST) | 15:00 | 16:00 | 17:00 | 18:00 | 19:00 | 20:00 |
   |---|---|---|---|---|---|---|
   | Hawaii Island, 30 station-directions combined | 1.16 | 0.90 | 0.76 | 0.71 | 0.53 | 0.59 |

   - Over the same hours, those four Tuesdays stayed within 0.97–1.05 of their mean.
   - At Kanoelehua Avenue, direction 1 fell to 0.22 by the 16:00 hour.
   - Direction 5 rose to 1.30 in the 15:00 hour, then fell to 0.53.
   - Codes 1 and 5 are north and south in the guide's section 7.2, which was not among the files received.

   SUMO's warning-day volumes at the counted links will be reported beside these ratios.
3. **Hilo's background traffic by hour**, from the mean of the four Tuesdays.

What the counts do not allow: calibrating evacuation demand.
- They carry no trip purpose, origin or destination.
- They cannot separate evacuees from people going home early or staying off the road.
- Under congestion a count measures throughput, not demand.

The shadow loads 0, 1× and 12.5× therefore stay reported cases, still uncalibrated, and the car share keeps its
survey range.

The remaining checks:
1. Network sanity: no teleports, and under 1 % of trips unrouted.
2. Normal-day volumes in Ofunato against MLIT's road traffic census (全国道路・街路交通情勢調査), with the GEH
   statistic, if those counts can be obtained.
3. Ofunato's congestion share against the Iwate 2026 survey (51 % of car evacuees saw congestion). That survey is
   tuning data the project has already read, so this is a check, not a test.

**Compared only with the simpler queue model:** agreement would show the point queue mimics the network, not that
either is realistic. With the behaviour model out of V3, that comparison has nothing to check anyway.

**Trustworthy enough to score: nothing.** Report: clearance-time bands, congestion shares and vehicles exposed at
arrival, each over the car-share and compliance ranges, as a response surface over (level, lead time) per town. Deaths
in cars are not scored; Jonkman's function is for people on foot or in buildings.

## 5. Scoring

### How it enters the cost

V1's cost (v1c-1) charges a zone's miss of threshold k as M_zk × m_zk(t), where m is the normalised miss density
(BETA through F before arrival, 1 − BETA after), with M_zk constant per zone (D2):
- M_z2 = c2 × D2 × I2 × φ2 × E2;
- M_z3 = w3 × φ3 × E3.

φ is the assumed share of the zone that a wave floods, and D the assumed mortality. The town term replaces these
assumptions with the computed flooding for the town's share of the zone:

    M_zk(r) = (1 − s_town,k) × M_zk(V1) + I_k × sum over town cells j of [c_k 1(j in Z_k) − c_(k−1) 1(j in Z_(k−1))] × P_j F_j(r)

- r: the catalogue row;
- s_town,k: the town's share of the zone's exposure E_k;
- Z_k: the cells that level k empties (Hawaii: standard zone for a warning, extreme zone for a major warning; Japan:
  the whole mapped zone for both);
- the k = 2 term subtracts nothing: an advisory moves beach users, not residents;
- I_2 = 1.3, I_3 = 1.2: de per death, injuries added (D2).

The advisory term (beach users, E1), the false-alarm terms A_zk, BETA, F and the minute grid are unchanged. A row
whose town stays dry pays only the zone's V1 remainder.

### Exactness: the oracle needs every row, not only the run ones

The oracle's expected cost is linear in posterior sums over catalogue rows (`oracle.tables`: a1, a2, a3, apost, b).
A row-dependent M stays linear: each sum is weighted by M_zk(r). The oracle is exact for whatever M_zk(r) is, provided
it is a fixed number for every row, including rows never run. Two ways to give every row a number:

1. **Cheapest: constants per class.** M_z2 and M_z3 of HI-HILO and JP-SANRIKU become the town-run means of the formula
   above over the rows in each Tier-1 crest class (1–3 m, ≥ 3 m), plus the zone remainder.
   - V1's tables already condition on exactly those classes. `Weights` re-scores any M from the stored tables (the
     docstring: "Any M, A, beta … re-score from them without a new run"), so **every label already made re-scores
     exactly, with no oracle run**.
   - The error is the spread of town deaths within a class around its mean. It is measured on the town runs and
     reported.
   - One approximation is inherited from V1's incremental form. For a row of the ≥ 3 m class, a warning is credited
     with the 1–3 m class's c2 D0, not with that row's own. Its size is measured and stated.
2. **Full: a surrogate per row.** log D0(r) = g(the row's Tier-1 crest at the town gauge and, if needed, the period
   of its largest wave, which the Tier-1 store gives for any row), fitted monotone in the crest on the town runs.
   - g is defined for every catalogue row, so the oracle is exact for it by construction.
   - Its error is measured on held-out town runs (gate G7).
   - The two zones need D-weighted tables. The stored labels keep the tables, not the posterior weights (`OracleResult`),
     so this means either relabelling those episodes or computing the extra tables in the next planned labelling pass
     (the joined labelling still waits on a costed plan). The extra tables are cheap next to the likelihood.

In both, the realised cost of an episode uses the same function of its true row. The town run of a scored episode is
reported beside it ("physics deaths"), with the surrogate's error. Nothing else in the oracle changes. The cost is
separable by zone, so Bayes levels and regret in the other 44 zones are untouched. The new scoring version (v3c-1) is
reported beside v1c-1. The Tier-2 gate keeps v1c-1, as pre-registered.

**Effect on the Bayes level.** In HI-HILO and JP-SANRIKU the price of a miss changes:
- **upward** where the computed flooding is worse than V1's φ assumed (D2 notes Hilo 1946 implies φ3 ≈ 0.2 against
  V1's 0.07);
- **downward** where the town stays dry.

So the Bayes action warns earlier or later there. Regret labels of every policy change in those two zones only.

**Reported-only fallback (C).** If gate G7 fails or the decisions come too late, V3 reports town deaths per episode
(physics and surrogate) and leaves v1c-1 as the score. This is always available, and it needs no oracle change.

**Point 5 is feasible.** Nothing here needs an inexact scorer. The open question is realism: whether a surrogate or
class constants fitted on about 60 runs per town represent the flooding well enough. That is why gate G7 has a pass
mark.

## 6. What the agent sees and can do differently

Nothing new.
- **Observations:** the same feeds (gauges, DARTs, seismograms, solutions).
- **Actions:** the same zone levels. Products have no town-specific content, so the agent can't warn Hilo apart from
  HI-HILO.
- **Prompt:** the decision-cost text would show the two zones' new constants (cheapest) or say that their miss cost
  depends on the source (full).

The only change is the price of a miss in two zones out of 46. A good agent's warnings in those zones shift a little.
This weakens the case for scoring:
- the town term makes the cost more realistic for two zones;
- it makes the reported harm concrete (deaths in Hilo and Ofunato per episode);
- it doesn't test any new skill.

Extensions that would give the agent something to do are outside this design and not recommended for V3:
- a town inundation-forecast tool, like NOAA's forecast models for Hilo. It would be a function of visible data, so
  the oracle stays exact;
- town-level products.

## 7. Gates, order of work, wall time and cost

### Gates and pass marks (fixed before any town run)

| Gate | Test | Pass mark |
|---|---|---|
| G1 Data | every file pinned with URL, SHA-256 and licence; the 1″ town grids reproduce their sources at cell centres | median absolute difference ≤ 0.1 m; datum offsets recorded |
| G2 Setup | one scratch episode per town: the town run against the same run without town levels | gauge series row-by-row identical until the town levels start (as the bank's stock-build test) |
| G3 Convergence | the largest-crest fit row per town at 1″ and at 1/3″ | inundated area within ± 15 %; median absolute difference of maximum depth over cells wet in both ≤ 0.3 m or 15 %; D0 within a factor 1.5. A failure means 1/3″ for the town bank (nest cost about 27 times) or a report. How (fixed 2026-12-28, before the run; `towns.G3`, `scripts/v3_towns.py g3`): the 1/3″ run adds level 7 (ratio 3) over the same box, with fgmax on the 1/3″ cells and fgout on the 1″ cells (each sub-cell takes its 1″ cell's rise rate). The 1″ side uses the scored rule (land and people on the 1″ cells). In the 1/3″ run each 1″ cell's people are spread evenly over its sub-cells that are land by that run's own topography. Depths are compared at the 1″ cell centres, over land wet in both. "15 %" is of the median 1″ depth there |
| G4 Hindcasts | Aida's K and κ against observed heights: Hilo 1960 and 2011; Ofunato 2010 and 2011 | per event 0.8 ≤ K ≤ 1.25 and κ ≤ 1.6, and at least one event per town passes (JSCE's design standard is 0.95–1.05 and 1.45; real-event sources are uncertain). 1946 and 1960 deaths reported only |
| G5 Population | cell populations against the census totals of the units covered | within 1 % |
| G6 Lethality | Jonkman's branches against values computed by hand from the published equations at 12 listed points; monotone in h, v and w | exact to 1e-12 |
| G7 Surrogate | cheapest: each class mean of M (a bootstrap over town runs, 2,000 resamples, seeded), at least 15 runs with D0 > 0 per class per town; full: held-out test runs (40 per town, never used in the fit) | cheapest: the 90 % interval of each class mean within a factor 2 of the mean; full: \|log10(surrogate / run)\| ≤ 0.3 for ≥ 70 % of test runs with D0 ≥ 1, and the test set's total within ± 35 % |
| G8 Exactness | the oracle's expected cost with the town term against a brute-force sum over rows, 20 episodes; the term switched off | equal to 1e-12 relative; v1c-1 reproduced to the last digit |
| G9 Monotonicity | earlier or higher levels never raise the town miss cost | by construction; tested on 1,000 random level paths |
| G10 SUMO (reported) | network sanity; normal-day volumes (if counts are obtained); Ofunato's congestion share | no teleports, < 1 % unrouted; GEH < 5 on ≥ 85 % of counted links; within ± 10 points of the Iwate 2026 share, labelled a tuning-data check |

### Order of work and wall time

| Step | Work | Days | Needs |
|---|---|---:|---|
| 0 | maintainer's decisions T-1 to T-7; GSI and Cabinet Office terms read by a person | — | — |
| 1 | DEMs: download, pin, datum, 1″ town grids, Ofunato breakwater; G1 | 2–4 | T-2 |
| 2 | population cells and evacuation zones; G5 | 2 | T-1 |
| 3 | town nest on one scratch episode per town: G2 and the cost measured (cap $20) | 2 | 1 |
| 4 | convergence G3 and hindcasts G4 | 3–4 | 3 |
| 5 | Jonkman and the D0 code; G6 | 1 | — |
| 6 | the town bank: stratified rows, about 60 per town (cheapest) or 100 (full) | 1–2 of compute on up to 25 spot boxes | 4 |
| 7 | class constants or surrogate; G7; the oracle's town term; G8, G9; v3c-1 re-score | 3 (cheapest), 6–8 (full) | 6 |
| 8 | SUMO networks, demand, response surfaces; G10 | 7–10, in parallel from step 2 | 2 |
| 9 | docs, dataset card, known gaps | 2 | all |

- **Cheapest useful version:** steps 0–7 and 9, about 2 weeks after the Japanese data clears.
- **Full version:** all steps, 5–6 weeks.
- **V3's January 10–15 target:** the cheapest version makes it only with decisions by about December 30 and no wait
  on Japanese terms. Otherwise, Hilo first and Ofunato in a point release.

### Cost (spot, us-west-2, the bank's measured rates)

**Basis.** Measured in Tier 2's bank (265 finished 2′ episodes, 2026-12-26 to 28):
- $1.18 per box-hour all-in (c7i.16xlarge spot $1.15 plus volume and address);
- $1.43 per episode at a mean of 43.6 core-hours (median 33.9);
- GeoClaw at a median of 1.0 × 10⁶ cell updates per CPU-second (10th percentile 0.85 × 10⁶).

**A town run** is the 2′ base for 0.3–1.0 of a bank run's simulated time (the early stop), so 13–44 core-hours. The
nest adds 2–15 core-hours:
- cells: about 111,000 (Hilo) to 135,000 (Ofunato) at 1″;
- steps: 43,000–180,000 over 6 h;
- margin: 1.5 times for wetting and drying.

That totals **$0.50–1.95 per town run**. A 1/3″ convergence run costs **$2–15**. On-demand prices would be about 2.4
times these.

| Version | Runs | Compute | Total, low–high |
|---|---|---|---|
| **Cheapest useful**: Hilo + Ofunato, scored through class constants (T-5 A), hindcasts, no SUMO | about 134 town runs + 2 at 1/3″ | $67–261 + $4–30 | **$80–300** |
| **Full**: surrogate (T-5 B) with 40 held-out runs per town, hindcasts, SUMO response surfaces | about 212 town runs + 4 at 1/3″; SUMO about 600 runs at 0.1–0.3 core-hours | $106–413 + $8–60 + $2–6 | **$120–480**, plus relabelling the two zones at the labelling stream's rate (not costed: the labels keep tables, not posterior weights) |
| Crescent City reported only (T-1 B) | about 50 more town runs | | + $25–100 |

Storage is a few MB per run, under $2 a month. Nothing here uses Tier 2's $500, and no run starts before a budget is
approved.

### Hilo, measured (2026-12-28)

Budget: $300 for Hilo (maintainer), with a separate ledger. G3 and the town bank together are capped at $120 inside
it. Ofunato waits (see "Why Ofunato is waiting").

| Step | Result |
|---|---|
| G1 | **pass.** The 1″ topography file reproduces the DEM to a median 0.00025 m (max 0.0005 m). The 1″ cell averages are within a median 0.009 m of the DEM at cell centres (land 0.013 m). The topography GeoClaw used (fgmax B) agrees with them equally well. `data/v3/towns/hilo/g1_topo.json` |
| G5 | **pass.** The 612 Census 2020 blocks inside the margin are conserved exactly (38,436 people). Hawaii County reads 200,629, as published. The box holds 17,046 residents (standard zone 5,258; extreme band 4,365). `g5_population.json` |
| G6 | **pass.** Exact to 1e-12 at the 12 hand-computed points; monotone (`tests/test_v3_towns.py`) |
| Scratch run (G2) | **pass.** Aleutians row 9912 (Mw 8.87, Tier-1 crest 2.79 m at the gauge, ETA 4.29 h, run to 10.3 h): all 239 gauges are row-by-row identical to the run without town levels until the levels start at 13,639 s. `g2_scratch_row9912.json` |
| Cost of a town run | 12.3 core-h (16 threads, 46 min). The 2′ level takes 56 % of the wall time and the 3″ and 1″ nest 31 %, at 1.24 × 10⁶ cell updates per CPU-second. About $0.45 at the bank's spot rate. The box was shared for about a third of the run, so this is an upper figure. Longer runs (farther sources) cost more: `towns.COST` |
| Scratch flooding | 2.38 km² of land inundated; deepest 2.87 m on land; fastest flow 5.6 m/s. With visitors placed: 23,591 people present in the box and 3,600 in wet cells. D0 is 15.1 by Jonkman (15.0 of it in the standard zone) and 32.5 by Koshimura. Without visitors: 9.3 and 10.8 |
| G4, Hilo 2011 | **fail.** K = 2.09 (pass 0.8–1.25) and κ = 2.02 (pass ≤ 1.6) over the 7 observations, none dry in the model. The model's maximum surface is about half the surveyed heights: median ratio 1.87; 0.98–2.14 in Hilo Bay and 10.6 at Kings Landing, Keaukaha. Without Kings Landing, K = 1.60 and κ = 1.29 (reported only). The run completed to 13.7 h (Satake et al. 2013, Mw 9.01, vertical Okada, SWE, MSL, no tide). It cost 20.1 core-h at 24 threads; `towns.COST` estimated 16.8. As the rule says, no town bank or G3 run was launched and the draw was not pushed. The result went to the maintainer, and the gate's rule and points stay as fixed. `g4_2011.json` |

### G4 diagnosis (2026-12-28): what each result would mean, written before any DART or gauge comparison

G4 failed (above). The diagnosis runs on the laptop only, from the hindcast already run, with no new run. It does
not re-score the gate: the rule and the 7 points stay as fixed. The criteria below were written and committed before
any comparison was made. "Within the band" means a model/observed ratio between 0.8 and 1.25, G4's own band for K.

**Data.**
- DART: NDBC bottom-pressure records of the event, as already pinned for V1
  (`data/v1/events/2011-03-11-tohoku/dart/`). The tide is removed with V1's harmonic fit (M2 S2 N2 K1 O1, mean and
  drift) to the 3 days before origin.
- Model: the hindcast's 15-s DART series, at the receiver placed at each DART's March 2011 deployment.
- Hilo gauge: CO-OPS 1617760 one-minute water level minus CO-OPS's tide prediction (V1's
  `gauges/coops_1617760.json`).

**Groups.**
- **Near source:** DARTs within 1,500 km of the epicentre.
- **Path to Hawaii:** DARTs farther than 1,500 km from the epicentre and within 1,000 km of the great circle from the
  epicentre to Hilo.
- **Elsewhere:** all other DARTs, reported for the basin as a whole.

**Measures, per DART.**
- **Arrival:** the first time |η| exceeds 10 % of its maximum in the window. For the observed record the threshold
  is max(10 % of its maximum, 3 × its pre-origin residual RMS), so noise cannot set it. The difference is observed minus model; the
  cross-correlation lag over the model's arrival −0.5 h to +2 h is also given.
- **First-wave amplitude:** the largest crest within 1 h of each one's own arrival.
- **Maximum:** the largest |η| from arrival to the end of the run (13.7 h).
- **First-wave period:** twice the time from that crest to the next trough.

**What would point where.**
- **Offshore cause:** on the path DARTs, and above all 51407 (about 150 km from Hilo), the model's first-wave
  amplitude is below the band (ratio < 0.8), by a factor similar to Hilo's.
  - If the near-source DARTs are also below the band, the source is suspected (the slip model, or vertical-only
    motion).
  - If the near-source DARTs are within the band and the path ones below it, propagation is suspected (damping over
    the Pacific on the 2′ level).
  - A model first-wave period more than 20 % longer than observed would support damping of the shorter components.
  - An arrival-time difference of more than 5 minutes on the path would point to the bathymetry or grid.
- **Local cause:** the path DARTs, above all 51407, are within the band for first-wave amplitude and maximum while
  Hilo's points are about 2 times low. Then the shortfall arises between 51407 and the shore, and the Hilo gauge
  separates the two local readings:
  - the gauge's nearest always-wet cell within the band (series and maximum) points to the survey comparison (what
    the heights are measured from, tide, runup against surface elevation);
  - the gauge also about 2 times low points to the local hydrodynamics (the town nest, the bathymetry, the bay's
    resonance or late waves).
- **Mixed:** results between these, or groups disagreeing, are reported as inconclusive. No cause is then named.

**What it would mean for the Tier 2 bank,** which uses the same source physics (vertical Okada, total slip at once)
and the same 2′ propagation level:
- an offshore shortfall from propagation, or from vertical-only motion, would bias the bank's far-field amplitudes
  low too, and is reported to the coordinator at once;
- a shortfall from Satake's slip model alone would not carry over, since the bank uses catalogue sources;
- a local cause would concern the town nest and the survey comparison, not the bank's gauges.

**Tier 1 check: the reading rule (written and committed before any Tier 1 result was compared).** The DART result
put the shortfall offshore, already at the near-source DARTs (below). The check separates Tier 2's runner from the
source physics.
- **Runs.** V2's linear Tier-1 solver (`scripts/v2_m1a.py run`) on the same Satake source:
  - vertical-only (`tohoku2011-satake2013-vertical-only`), as Tier 2 ran it;
  - with the horizontal term (`tohoku2011-satake2013`), as the authors' own forward model.
- **Grids.** The 4′ grid (`pacific_4m.npz`): the Tier-1 stores' grid and the bathymetry Tier 2 refines (its base
  topography is that grid). The 2′ grid (`pacific_2m_r3.npz`) is also run, as a numerics sensitivity.
- **Measures.** The same DART receivers and the same first-crest metric as above, at the same 15-s sampling.
- **Direct ratio.** R = Tier 2 first crest / Tier 1 first crest at each DART, vertical-only against vertical-only,
  so observation noise drops out. Read by group median:
  - near source (4 DARTs);
  - path to Hawaii (51407 alone, so single-station evidence).
- **Thresholds.** They come from the existing Tier 2 / Tier 1 comparison on catalogue sources (`docs/v2/tier2.md`,
  "2′ against 4′"): the first-wave medians at the DARTs were 0.90–1.02 over the six Kuril–Kamchatka pilot episodes.
  The outer band is V2's DART band, 0.8–1.25.
  - **No amplitude loss:** median R ≥ 0.90.
  - **Possible loss:** 0.80 ≤ R < 0.90.
  - **Amplitude loss:** R < 0.80.
  - **Tier 2 higher:** R > 1.25.
- **At 51407, as well:**
  - a Tier 2 / Tier 1 first-wave period ratio above 1.2 is read as damping of the shorter components;
  - a correlation of the two first-wave shapes below 0.9 (model arrival −10 to +60 min) is read as distortion.
- **Inputs matched and compared.** Fault patches, slip, rigidity, the initial uplift's peak and volume, smoothing,
  start time and output sampling. Every remaining difference is listed with the result.
- **What the source explains.** Tier 1 with the horizontal term over Tier 1 vertical-only, per DART, gives how much
  of the shortfall against the records this one source explains.
- **If Tier 2 loses amplitude** (R < 0.90 in either group), the bank runs already on disk are compared with their
  Tier-1 twins by magnitude and distance, with no new runs. The bank's own rule is "no Tier 2 against Tier 1 before
  the bank stops", so that comparison waits for the coordinator to confirm it overrides the rule.

**Rule for proposals.** No physics change is chosen because it brings K into the band. Any proposal needs evidence
other than these 7 points, its cost, and a statement of whether the Tier 2 bank would have to change too.

### G4 diagnosis: results (2026-12-28)

This ran on the laptop only, at $0, from the hindcast already run and from V2's linear solver. G4 stays failed, and
nothing below re-scores it. Steps added after a result was seen are marked **post hoc**. The derived numbers are in
`data/v3/towns/hilo/g4_diagnosis.json`; no raw records are committed.

**In short, ranked by evidence.**
1. **The offshore wave is already low near the source, and Tier 1 is as low as Tier 2 on the same vertical-only
   source.** Tier 2's first crest is 0.59 of the record near the source (median of 4 DARTs). It is 0.44 at 51407,
   about 150 km from Hilo, and 0.62 over the other 15 usable DARTs. Tier 1 vertical-only on the 4′ grid gives 0.66,
   0.79 and 0.61 on the same metric. By the criteria written before the comparison, this is an **offshore cause,
   with the source suspected**: the slip model, or vertical-only motion.
2. **Leaving out horizontal motion explains most of it.** Tier 1 with Satake et al.'s horizontal-motion term raises
   the first crest by a median factor of 1.45 near the source, 1.37 at 51407 and 1.47 elsewhere. Against the records
   it then gives 0.94, 1.09 and 0.91. V2 found the same for this source: a median of 0.68 without the term and 0.92
   with it (quoted below). V2's rule (ii) for published sources says to use the authors' term when they used it.
   G4's setup left it out, as written beforehand.
3. **No Tier-2-specific loss is shown, but the pre-stated rule was triggered.**
   - On the rule's own measure, R (Tier 2 over Tier 1) is 0.89 near the source ("possible loss") and 0.55 at 51407
     ("amplitude loss") on the 4′ grid. On the 2′ grid it is 0.91 and 0.39.
   - **Post hoc:** Tier 1's series carry a short-period oscillation that sets their first crest at several DARTs. It
     is absent from both Tier 2 and the records, and stronger on the 2′ grid than on the 4′.
   - With an 8-min low-pass on every series, R is 1.00 near the source, 1.07–1.08 at 51407 and 1.00–1.01 elsewhere,
     on both grids.
4. **Hilo's own gauge matches the record** within 5 % at its first crest, which is also its maximum (1.09 m against
   1.14 m), with the same timing and period. The shortfall at the survey points is not seen at the gauge.
5. **The survey comparison was not like for like at 4 of the 7 points.** The USGS heights are above MLLW, which at
   Hilo is 0.349 m below MSL. The model is at MSL, as are the UH heights.
6. **Kings Landing (0.21 m against 2.26 m) is not a resolution artefact.** The shore is resolved. In the model the
   whole east coast, and the open water off it, has about 0.2 m.

**DARTs, pre-stated measures.**
- The tide is removed by V1's pre-origin harmonic fit.
- "Obs crest" is the largest observed crest within 1 h of the model's arrival, shifted by the cross-correlation lag.
  This was **added after seeing the records**. Near the source, the earthquake's own pressure signal sets the
  pre-stated observed arrival at 3–25 min after origin, before any tsunami could arrive.
- A record counts as usable if its pre-origin RMS is at most 0.05 m and the crest is at least 10 times that RMS.

| DART | Group | Distance | Model crest | Obs crest | Ratio | Max ratio | Arrival, obs − model | Lag | Period, model / obs |
|---|---|---|---|---|---|---|---|---|---|
| 21418 | near source | 552 km | 0.895 m | 1.877 m | 0.48 | 0.48 | (−24.9 min: the quake) | +1.25 min | 9.5 / 6.0 min |
| 21401 | near source | 987 km | 0.367 | 0.680 | 0.54 | 0.54 | (−49.9: the quake) | +0.25 | 21.5 / 26.0 |
| 21413 | near source | 1,245 km | 0.591 | 0.803 | 0.74 | 0.74 | (−52.9: the quake) | −0.5 | 13.5 / 18.0 |
| 21419 | near source | 1,306 km | 0.344 | 0.543 | 0.63 | 0.63 | (−54.6: the quake) | +0.25 | 22.5 / 30.0 |
| 51407 | path to Hawaii | 6,181 km, 94 km off the great circle | 0.128 | 0.289 | 0.44 | 0.54 | +1.6 | +2.0 | 24 / 12 |

- **Near source:** median ratio 0.59. The pre-stated first-crest pick gives 0.73 and the maximum 0.59.
- **Path:** 51407 alone gives 0.44.
  - Its arrival is within 2 min, so there is no bathymetry or grid timing error.
  - Its model first-wave period is twice the record's (24 against 12 min), which by the criteria would support
    damping. At the other DARTs the model's period is not longer than the record's: near the source 9.5–22.5 min
    against 6–30 min, and elsewhere mostly within 20 %.
- **Elsewhere:** 15 usable DARTs, median 0.62 (range 0.32–1.16).
  - Left out: 21416's record (pre-origin RMS 5 m); 46409, 46410, 55023 and 56003, whose crests are too weak; 56001,
    which has no model receiver.
  - Where noise does not set the record's arrival, arrivals agree within ±10 min.

**Tier 1 check.** The reading rule is above and was committed first. V2's `v2-linear-0.2` ran on the same Satake
source with `scripts/v2_m1a.py run`, on the 4′ grid (the rule's primary) and on the 2′ grid (`pacific_2m_r3`, a
numerics sensitivity).

*Inputs.*

| | Tier 2 hindcast | Tier 1 vertical-only, 4′ (2′) | Tier 1 with the horizontal term, 4′ (2′) |
|---|---|---|---|
| Fault patches; maximum slip | 55; 69.14 m | same | same |
| Okada; rigidity | V2's `ffm.deformation`, μ/(λ+μ) = 0.5. Rigidity is not used: the file gives slip | same | same, plus the term |
| Patches lowered so their top is at the seafloor | 11 | 11 | 11 |
| Initial uplift, peak up / down | 10.41 / −10.53 m | 10.15 / −10.32 (10.29 / −10.53) m | 17.75 / −7.15 (20.73 / −7.24) m |
| Uplift volume, positive / net | 108.7 / 51.7 km³ | 114.3 / 43.8 (113.8 / 43.5) km³ | 155.2 / 90.2 (155.0 / 89.9) km³ |
| Where the uplift is evaluated | a 2′ lattice, each patch within 3° of it | the grid's cells | the grid's cells |
| Smoothing; start | none; all slip at t = 0 | same | same |
| Output compared | 15-s series sampled at 60 s | 60 s | 60 s |

**Remaining differences.**
- **Tier 2:** nonlinear shallow water on adaptive levels: 2′ over the path, with 1′ and 15″ near gauges; 51407 is on
  the 1′ level. It has Manning friction 0.025, wetting and drying, and GeoClaw's limiter.
- **Tier 1:** linear on a fixed grid, with no friction, a 10 m wall at the coast, Coriolis, and a 10-s step (5 s on
  2′).
- **Both:** no dispersion.
- **Sampling:** the rule asked for the same 15-s sampling, but Tier 1 writes every 60 s. Tier 2 was therefore sampled
  at Tier 1's times; 15 s divides 60 s exactly.

*Results, pre-stated measure: the first crest within 1 h of each series' own arrival.*

| Group | R = Tier 2 / Tier 1, 4′ | R, 2′ | Rule's reading (4′) | Tier 2 / obs | Tier 1 v-o / obs, 4′ | Tier 1 + horizontal / obs, 4′ (2′) | Horizontal factor, 4′ (2′) |
|---|---|---|---|---|---|---|---|
| Near source (4) | 0.89 (21401 0.82, 21413 0.92, 21418 0.87, 21419 0.96) | 0.91 | possible loss | 0.59 | 0.66 | 0.94 (0.97) | 1.45 (1.44) |
| 51407 | 0.55 | 0.39 | amplitude loss | 0.44 | 0.79 | 1.09 (1.48) | 1.37 (1.32) |
| Elsewhere (20 compared; 15 usable records) | 1.03 | 0.97 | no loss | 0.62 | 0.61 | 0.91 (0.93) | 1.47 (1.42) |

At 51407, on the 4′ grid:
- R of the maximum is 0.54;
- the first-wave period is 24 min for Tier 2 against 4 min for Tier 1, a ratio of 6;
- the shape correlation is 0.74.

By the rule these read as damping and distortion.

*Post hoc: what triggered the rule.*
- **Tier 1's oscillation.** Tier 1's series carry an oscillation near the shortest period the 60-s output can show.
  It sets Tier 1's first-crest period at 2–6 min at 21418, 21419, 21413 and 51407.
- **Share of energy at 51407.** Over the first-wave window (arrival −10 to +60 min), periods below 10 min hold:
  - for Tier 1, 43 % of the energy on 4′ and 76 % on 2′;
  - for Tier 2, 2 %;
  - for the record, 4 %.

The same 8-min low-pass was then applied to all four series: Tier 2, both Tier 1 runs and the record.

| Group | R, 4′ (2′) | Tier 2 / obs | Tier 1 v-o / obs, 4′ | Tier 1 + horizontal / obs, 4′ (2′) | Horizontal factor, 4′ (2′) |
|---|---|---|---|---|---|
| Near source | 1.00 (1.00); each 0.95–1.02 | 0.55 | 0.54 | 0.83 (0.82) | 1.48 (1.46) |
| 51407 | 1.07 (1.08) | 0.40 | 0.38 | 0.78 (0.76) | 2.07 (2.03) |
| Elsewhere | 1.00 (1.01); each 0.96–1.09 (0.97–1.22) | 0.58 | 0.57 | 0.86 (0.85) | 1.48 (1.49) |

At 51407:
- **Tier 2 and Tier 1:** the low-passed first waves correlate at 0.98 on 4′ and 1.00 on 2′. Their RMS ratio is 0.99
  and 1.08.
- **Tier 2 and the record:** they correlate at 0.94 unfiltered and 0.97 filtered. The shape is right and the
  amplitude low: Tier 2's RMS is 0.61 of the record's.
- **Tier 1 with the term:** its filtered RMS is 0.97 of the record's.

Near the source the record does carry real short-period energy; 21418's first wave has a 6-min period. A small Tier 2
loss below 8 min there (R 0.89 on 4′, 0.91 on 2′) is therefore not excluded. It is about 10 %, against the 1.7×
shortfall from the records.

*V2's recorded reasons for leaving the term out of catalogue sources.*
- **`docs/v2/hindcast.md` lines 134–136** (PLAN decision 16, item 2): "**The solver is frozen for Tier 1:**
  `v2-linear-0.2` on the 4′ grid, no Kajiura filter, no horizontal-motion term, no dispersion, instantaneous
  sources. This is what the M2 Green's functions already use. Ladder steps (a), (b), (d) and (e) are not adopted."
- **Lines 475–477, ladder step (b):** "**(b) Horizontal term on every slip source** (Tanioka & Satake 1996; Kamchatka
  and Maule, since Satake already has it): −3. It raises Kamchatka's ratios by about 8% (its initial peak from 3.51
  to 3.95 m) and Maule's by about 5% (4.61 to 4.88 m). Neither author used the term, and the result is worse on both
  metrics."
- **Lines 140–141, rule (ii) for published sources in a hindcast:** "match the source authors' forward model. Use
  their rupture timing if the file gives it, and their horizontal term if they used it."
- **Lines 125–126, V2's own Satake sensitivity run:** "Satake without the horizontal term: median 0.68, 7 of 24
  within 20%, against 0.92 and 14 of 24 with it: the term matters for Tohoku, as Satake et al. found."

**Hilo tide gauge.**
- **Record:** CO-OPS 1617760 one-minute water level minus CO-OPS's prediction, on MSL.
- **Model:** the gauge receiver's series, from a cell 126 m from the station whose 1″ bed is 11.4 m below MSL. It
  stays wet from the town levels' start to the end of the run, with no dry sample after arrival.

| | Arrival | First crest = maximum | Minimum | RMS (to 13.7 h) | Dominant period |
|---|---|---|---|---|---|
| Record | 8.03 h | 1.14 m at 8.70 h | −1.65 m | 0.447 m | 30 min |
| Model | 8.07 h | 1.09 m at 8.68 h | −1.31 m | 0.390 m | 30 min |

The cross-correlation is 0.63, at a 1-min lag. Hourly maxima, record against model:

| Hours after origin | 8–9 | 9–10 | 10–11 | 11–12 | 12–13 | 13–14 |
|---|---|---|---|---|---|---|
| Record | 1.14 m | 1.05 | 0.73 | 0.67 | 0.54 | 0.39 |
| Model | 1.09 m | 0.87 | 0.75 | 0.56 | 0.22 | 0.37 |

- After the run's end, the record's highest crest is 0.83 m at 16.0 h, below its first crest.
- The predicted tide at the record's maximum was −0.002 m (MSL datum).

**Reading.** By the criteria, a gauge within the band while the survey points are about 2 times low points to the
survey comparison. The DARTs, however, put the cause offshore. The readings disagree, so no single local cause is
named. Why the gauge agrees while 51407 is at 0.44 of its record is not explained here.

**Post hoc: the gain from 51407 to the gauge.** The gauge's first crest is 3.9 times 51407's in the records, but 8.5
times in the model. By RMS (the gauge to 13.7 h; 51407's first-wave window) it is 3.3 against 4.7. The model's gain
from 51407 to the gauge is therefore 1.4–2.2 times the observed one. A source that raised the offshore wave to the
records would then likely put the gauge above its record.

**Survey heights: what they are.** All 7 observations are NCEI type 5 records: "Runup Height (Post-tsunami survey
measurement) - the maximum elevation the wave reaches at the maximum inundation". NCEI adds that "it is not always
clear which reference level was used." The two sources' own reports say:
- **UH Tsunami Observer Program** (Miller & Roeber 2012; NCEI records 29275–29277: Pauahi St, Suisan, Coconut
  Island). These are runup heights, surveyed on 5 April 2011. "Our convention is to use Mean Sea Level (MSL) as a
  baseline. Therefore, the data were corrected to MSL for tidal elevations at the time of our measurements." They are
  rounded to the foot (±0.5 ft).
- **USGS OFR 2012-1229** (Trusdell et al. 2012; the other 11 records: Wailoa, Coconut Island, Bay Front, Kings
  Landing). These are runup heights at the high-water debris line, surveyed on 23 March 2011 with rod and binoculars.
  "All elevations were measured in meters, corrected to mean lower low water (MLLW); tidal corrections were based on
  NOAA high-resolution water-level gages."
- **Neither is a flow depth, and neither adds the tide at the time of the tsunami.** That tide was about MSL during the
  largest waves (−0.00 m, 8.4–9.5 h after origin), so MSL with no tide is the right model level.
- At Hilo, MSL is 0.349 m above MLLW (CO-OPS 1617760 datums, epoch 1983–2001).

Like for like, with the USGS heights on MSL (not re-scored; the gate stays as computed):

| Point | Source | As scored | On MSL | Model | Obs / model on MSL |
|---|---|---|---|---|---|
| Pauahi St | UH | 2.13 m | 2.13 m | 1.00 m | 2.14 |
| Suisan | UH | 1.52 | 1.52 | 0.81 | 1.87 |
| Coconut Is. (UH) | UH | 1.22 | 1.22 | 0.82 | 1.48 |
| Wailoa | USGS | 0.74 | 0.39 | 0.75 | 0.52 |
| Coconut Is. (USGS, 4 records) | USGS | 1.24 | 0.89 | 0.84 | 1.06 |
| Bay Front | USGS | 1.67 | 1.32 | 0.86 | 1.54 |
| Kings Landing | USGS | 2.26 | 1.91 | 0.21 | 9.0 |

**Kings Landing.**
- **Coordinates:** the mean of its records is 19.73498° N, 155.00900° W, 13 m from the nearest 1″ cell centre. That
  cell's ground is 0.29 m above MSL and was never wet. Record 29363's own cell, with ground at 0.07 m, was wet.
- **Model height:** within 50 m there are 8 cells, 4 of them wet, with a highest surface of 0.21 m. Within 150 m the
  highest surface is 0.22 m.
- **Shore:** resolved at 1″. The nearest cell below MSL is 49 m away. Depths beyond 2 m begin at 111 m and beyond
  5 m at 174 m, over a reef flat 0.5–1.7 m deep.
- **Nearest larger wave:** the nearest cell with a maximum surface of at least 0.5 m is 4,442 m away, inside Hilo Bay;
  for 1.0 m it is 4,658 m.
- **Offshore:** off Keaukaha, in 100–330 m of water, the model's maximum is 0.15–0.27 m, rising to about 1 m into the
  bay. The whole east coast of the box has about 0.2 m.

**What it means for the Tier 2 bank.**
- **The shortfall is offshore.** It comes with the vertical-only source, which Tier 1 and Tier 2 share. It was
  reported to the coordinator when the DART result came in.
- **Tier 2's runner:**
  - On the post hoc reading, Tier 2 reproduces Tier 1 in every DART group once Tier 1's oscillation is filtered out.
    This agrees with the earlier catalogue pilot ("2′ against 4′" in `docs/v2/tier2.md`), whose Tier 2 / Tier 1
    first-wave ratios at 51407 were 0.89–1.13.
  - On the pre-stated reading the rule was triggered. Comparing the bank's own runs with their Tier-1 twins waits
    for the coordinator, because the bank's rule forbids it before the bank stops.
- **Source physics:**
  - By V2's decision 16, the bank's catalogue sources are vertical-only in both tiers. The oracle stays exact, and
    the bank does not have to change.
  - If real megathrust tsunamis carry the horizontal contribution seen here, both tiers' amplitudes from such
    sources are low together. This is not shown in general: V2 measured the opposite for Kamchatka and Maule (step
    (b) above).
- **The coordinator's decisions (2026-12-29).**
  - The hold on the bank's last 2 runs is lifted, because the shortfall is in source physics both tiers share, and
    Tier 2 matches Tier 1 once the short-period oscillation is filtered out.
  - It is recorded that the committed raw rule was triggered and that the filter was post hoc.
  - The comparison of the bank's runs with their Tier-1 twins runs after the bank stops and before the Tier 2 gate
    evaluation. The raw and the 8-min low-passed measures are reported side by side.

### G4 diagnosis, option D: what each result would mean, written before looking (2026-12-29)

The coordinator chose option D: laptop only, $0, from the hindcast already run. It does not re-score G4. Three
checks follow, each with what its result would mean, committed before any of them is computed. Already known, from
the results above: G1 (the 1″ grid against the DEM, box-wide medians), the datum shift (the DEM report's
MHW − MSL = 0.351 m, with CO-OPS's 0.250 m reported), and Kings Landing's cells and shore.

**D1. The nest's bathymetry against the source DEM.**
- **Data.** NCEI's Hilo 1/3″ DEM shifted to MSL, against GeoClaw's 1″ cell values (fgmax `B`, the topography the
  run used).
- **Features.** Each is located in the DEM by its shape. The breakwater is the ridge above MSL running out into Hilo
  Bay. The harbour channel and basin are the dredged trough inside it. The reef flats are the shallow shelves under
  2 m deep off Keaukaha and in the bay.
  - **Breakwater:** cross-sections every 100 m along its length. Compare the highest DEM point in each section with
    the highest 1″ cell in it, and count the sections where the 1″ crest is below MSL.
  - **Channel and basin:** the mean depth along the axis, and the deepest point.
  - **Reef flats:** the mean depth over each flat, and the area shallower than 1 m.
  - **The gauge's cell and its 3 × 3 neighbours.**
- **What would mean what.**
  - **A breakwater that leaks:** a 1″ crest below MSL in more than 20 % of the sections, or a median crest more than
    1 m below the DEM's. The model then lets more wave energy into the harbour than the real breakwater does. That
    supports a local cause for the model's strong gain from 51407 to the gauge (point 3 of the diagnosis), and makes
    the gauge's agreement partly an artefact.
  - **Channel or basin off by more than 1 m** in mean depth: this changes the harbour's resonance, and is reported as
    a candidate local cause.
  - **Reef flats off by more than 0.3 m** in mean depth: this changes the runup at Keaukaha, and is reported.
  - **All features within these limits:** the nest's bathymetry is not the cause. Any local error then lies in the
    hydrodynamics (resonance, friction, the coarse-to-fine coupling) or in the DEM itself, which this check cannot
    test.

**D2. The bay's gain by period, from 51407 to the gauge, model against record.**
- **Data.** For the record: 51407 with its tide removed as above, and the Hilo gauge minus the CO-OPS prediction.
  For the model: Tier 2's series at both, on 60-s samples.
- **Window.** For each site, from its own arrival (as above) to 13.7 h after origin, the run's end. Hann taper.
- **Gain.** G(T) = gauge amplitude spectrum / 51407 amplitude spectrum, averaged over period bands: 8–15, 15–25,
  25–40 and 40–70 min. The ratio Q(T) = G_model / G_record is formed for each band. The band holding the most energy
  of the gauge record is named.
- **What would mean what.**
  - **Q > 1.25 in the gauge's main band:** the model's local response is too strong there.
    - If the excess sits in one band (Q ≤ 1.25 in at least two other bands), it points to the bay's resonance
      (bathymetry, breakwater, friction), to be read with D1.
    - If it is broad (Q > 1.25 in three or four bands), it points to transmission into the bay: the breakwater or
      channel in D1, or the coupling from the coarse levels to the nest.
  - **Q within 0.8–1.25 in every band:** the bay's gain is right. The 1.4–2.2× found post hoc then comes from a
    different spectrum arriving at 51407 (the model's first waves have a different shape), not from the bay.
  - **Q < 0.8 in the main band:** the model's local response is too weak, and the gauge's agreement would need an
    offshore excess at the gauge's periods that 51407 does not show. This is reported as inconsistent.
- **Caveats.** 51407 is about 150 km from Hilo, so G includes that last stretch of path, the same in model and
  record. The model's 51407 is about half the record, so a nonlinear bay response would lower G_model. Bands where
  either 51407 series is under 3 times its pre-arrival noise are left out.

**D3. The open east coast at Kings Landing.**
- **Wave direction.** From the model's arrival-time field (fgmax `arrival_time`) in water deeper than 20 m off
  Keaukaha, the direction of travel at Kings Landing is the arrival-time gradient. Also reported: the order in which
  the first wave reaches Kings Landing and the bay's head, and the time of Kings Landing's maximum (`h_time`).
  - **First wave arriving from the north or northeast**, square on to the coast: the coast is exposed, so 0.2 m
    there against about 1 m in the bay needs a reason in the model's offshore field. The max-surface field offshore
    is then traced back to the box edge.
  - **Arriving along the coast from the bay or from the east,** at a glancing angle: lower heights on the open coast
    than in the bay are plausible. The survey's about 2 m then needs a mechanism the model lacks (edge waves, bores on
    the reef flat, wind waves on top).
- **Refinement timing.** When levels 5 and 6 (3″, 1″) were forced on in the box (the region's start, and fgmax's
  first frame) against the first arrival and the time of the maximum at Kings Landing.
  - **The fine levels came on less than 30 min before the first arrival there, or the maximum falls in the first
    hour after they came on:** a timing artefact cannot be excluded.
  - **On 30 min or more before arrival, with the maximum later:** timing is excluded.
- **The survey's own notes.** From USGS OFR 2012-1229 (text and table 1) and NCEI's records 29362 and 29363:
  what was measured at Kings Landing (debris line, water mark or eyewitness), how, and any remark on quality.
  - **Marked uncertain** (estimated, storm debris possible, an inlet or stream): the point is weak evidence.
  - **A clear tsunami debris line with no remark:** the point stands.
- **Other surveyed points on that coast.** NCEI's records of the event on the east-facing coast, from the
  breakwater's root to Leleiwi Point and up to 5 km beyond the box, from every source. Each is given with its height,
  datum, source and, inside the box, the model's height by G4's rule.
  - **Neighbours also at 1.5 m or more:** the survey's about 2 m on that coast is consistent. The model's 0.2 m is
    then a model shortfall on the open coast, which D3's direction and timing results then locate.
  - **Neighbours at 0.5 m or less:** Kings Landing is an outlier (a local effect or the measurement), and the model's
    0.2 m agrees with the rest of the coast.
  - **Mixed, or fewer than 2 neighbours:** inconclusive.

### G4 diagnosis, option D: results (2026-12-29)

Laptop only, $0. The criteria are above and were committed first (dc62734b). Derived numbers are in
`data/v3/towns/hilo/g4_option_d.json`.

**In short.**
- **D1:** the nest's bathymetry matches the DEM at every feature checked, so it is not the cause.
- **D2:** the model's gain from 51407 to the gauge is too strong in two of four period bands: the gauge's main band
  (8–15 min), and the band holding its 30-min peak (25–40 min). By the criteria this points to the bay's resonance.
  With D1's result, the error lies in the hydrodynamics, not the bathymetry.
- **D3:** at Kings Landing the first wave runs along the coast from the east, at a glancing angle. The survey point
  stands: there is a clear debris line and no remark. No other surveyed point lies on that stretch of coast. By the
  pre-stated rule a timing artefact cannot be excluded.

**D1. The nest's bathymetry against the DEM.**
- **Breakwater.** It is 2.9 km long, in 30 sections of 100 m.
  - The DEM's crest has a median of 1.97 m above MSL; the 1″ cells' crest has 1.66 m. The difference is −0.32 m
    (−0.73 to −0.18 m).
  - No 1″ section is below MSL; the lowest is 1.37 m.
  - By the limits, the breakwater does not leak.
- **Harbour channel and basin.** These are the trough deeper than 9 m behind the breakwater (1.54 km²).
  - Mean depth: DEM 11.84 m, model 11.84 m.
  - Mean depth along the axis: 13.28 against 13.23 m.
  - Deepest point: 15.87 against 15.91 m.
- **Shallow areas (−2 to 0 m, larger than 0.01 km², 10 areas).** The largest (0.53 km²) is the nearshore strip from
  Keaukaha down the east coast, which includes the reef flat off Kings Landing.
  - Mean depth: DEM 0.86 m, model 0.94 m (+0.09 m).
  - The largest difference in any area is 0.27 m, in a 0.013 km² patch by the harbour. All are within the 0.3 m
    limit.
- **Gauge cell.** The model's bed is −11.40 m; the DEM within 46 m averages −11.06 m (range −13.2 to −6.3 m).
- **Reading:** every feature is within the limits, so the nest's bathymetry is not the cause. Any local error lies in
  the hydrodynamics (resonance, friction, the coarse-to-fine coupling) or in the DEM itself.

**D2. The bay's gain by period, from 51407 to the gauge.** Each window runs from the site's own arrival to 13.7 h.
The record's 51407 band amplitudes are 126–696 times its pre-origin noise, so no band is left out.

| Band | Gauge record's share of energy | G record | G model | Q = G model / G record | Model / record at 51407 | Model / record at the gauge |
|---|---|---|---|---|---|---|
| 8–15 min | **47 %** (main band) | 17.7 | 45.7 | **2.59** | 0.23 | 0.60 |
| 15–25 min | 15 % | 14.0 | 16.2 | 1.16 | 0.50 | 0.58 |
| 25–40 min | 22 % | 22.7 | 64.2 | **2.83** | 0.71 | 2.02 |
| 40–70 min | 15 % | 2.03 | 1.39 | 0.68 | 0.55 | 0.37 |

- **Reading by the criteria.** Q > 1.25 in the main band, with Q ≤ 1.25 in two other bands. This points to the bay's
  resonance rather than broad transmission. With D1, the bathymetry is excluded as the cause.
- **The 25–40 min band** holds the gauge's 30-min peak in both model and record. There the model's gauge has 2.0
  times the record's amplitude, while its 51407 has 0.71 times. Over 8–70 min, the gain is 10.2 in the model
  against 5.1 in the record.
- **Caveat on 8–15 min.** The model's 51407 has very little energy below 15 min (0.23 of the record), so the model's
  short-period energy at the gauge is probably made in the bay from longer waves, not passed on. The gain there
  is not a linear transfer, so that band is weaker evidence than 25–40 min.

**D3. The open coast at Kings Landing.**
- **Coast.** The shore there trends 97° (east–west) and faces north.
- **Direction of the first wave** (the arrival-time plane fit in water deeper than 20 m):
  - 300–1,500 m out: coming from 89°, so running west along the coast, at an apparent 42 m/s (3,446 cells; fit RMS
    2.7 s);
  - 300–3,000 m out: coming from 74°.
  - By the criteria this is a glancing arrival. Lower heights on the open coast than in the bay are then plausible,
    and the survey's 1.9 m (MSL) needs a mechanism the model lacks: edge waves, bores on the reef flat, or wind
    waves on top.
  - This measures the first arrival (1 cm), not necessarily the direction of the largest waves.
- **Arrival order.** The wave reaches the breakwater tip at 7.74 h, the gauge cell at 7.75 h and Kings Landing at
  7.79 h. The box first sees it at its northwest corner (7.73 h).
- **Refinement timing.**
  - Levels 5 and 6 were forced on at 7.11 h, 41 min before the first arrival at Kings Landing.
  - Kings Landing's maximum (0.21 m) came at 8.02 h, 14 min after arrival and 55 min after the levels came on.
    Offshore within 1.5 km, the median time of the maximum is the same (8.02 h).
  - Because the maximum falls within the first hour after the levels came on, the pre-stated rule says a timing
    artefact cannot be excluded.
  - Reported, not part of the rule: the levels were on before any wave reached the box. The model's later waves,
    which give the gauge its maximum at 8.68 h, are smaller still at Kings Landing.
- **The survey's own notes** (USGS OFR 2012-1229, table 1; NCEI records 29362–29363 and 29462–29463):
  - field notes Z-5, site KIN, surveyed 23 March 2011 at 20:30 UTC;
  - raw runup 2.32 m, tide correction −0.06 m, 2.26 m above MLLW;
  - inundation distance 41.5 m;
  - no flow direction and no remark; NCEI marks it not doubtful.
  - The method is the high-water debris line, sighted with binoculars against a 4 m rod held at the water's edge.
    The report's figure B3 is captioned "King's Landing, near Richardson Ocean Center, Hilo; runup, 2.3 m".
  - By the criteria, the point stands.
- **Other surveyed points on that coast.** NCEI has no other record of the event between the breakwater's root and 5
  km beyond the box. The pre-stated rule (fewer than 2 neighbours) makes this inconclusive.
  - Reported only, farther along the open east coast: Kapoho Beach Lots, about 30 km southeast, 2.27 m (USGS,
    MLLW); Opihikau, about 40 km, 2.13 m (NCEI 29278).

**What D adds to the diagnosis.**
- **The offshore shortfall stands** (source physics, both tiers).
- **The model's bay over-resonates,** most clearly around its 30-min peak, and that is why the gauge matches.
  - This is not from bathymetry.
  - Candidates not tested here: too little dissipation (Manning 0.025 in the bay), the spectrum arriving at the bay,
    and the coarse-to-fine coupling.
- **Kings Landing.** The first wave arrives at a glancing angle, and the model has no process that would lift a
  0.2 m offshore wave to a 1.9 m debris line there. The record itself is clean.

### G4 attempt 2: draft protocol (2026-12-29; NOT run, not coded)

This is drafted for the maintainer's decision after option D. Nothing here has been run, and no rerun has been coded.
**Attempt 1 stays on record as failed** (K 2.09, κ 2.02), and any attempt 2 is reported beside it, never instead
of it.

**Source and forward model: Satake et al. (2013), as its authors computed it.**
- Same file and patches as attempt 1: `tohoku2011-satake2013`, 55 patches, the final model's total slip.
- **Added: the horizontal-motion term** (Tanioka & Satake 1996), as V2's rule (ii) prescribes for this source
  (`docs/v2/hindcast.md` lines 140–141; the manifest's `horizontal: true`).
  - The term is V2's: η += u_e ∂h/∂x + u_n ∂h/∂y (`hindcast.box_uplift`).
  - The displacements u_e and u_n come from Okada on Tier 2's 2′ dtopo lattice.
  - The depth slopes come from the 4′ grid. That is the bathymetry Tier 2 actually uses over the source, since its
    base topography is that grid. They are taken by V2's `np.gradient` and interpolated bilinearly to the 2′ nodes.
- **Timing:** instantaneous, as in attempt 1 and V2's M1a. The file gives total slip only, so under rule (ii) no
  timing is added. No Kajiura filter, as the authors used none.
- **Check before the run:** the uplift field against Tier 1's with-term field on 4′ (peak 17.75 m, positive volume
  155.2 km³). Peak and positive volume must each be within 7 %. If not, stop and report. For scale, the vertical-only
  fields agreed to 2.5 % and 4.9 %.

**Everything else exactly as attempt 1.**
- The case: same GeoClaw build and configuration, levels, town levels forced on from 7.11 h, 13.7 h, MSL, no
  tide.
- The gate:
  - the same 7 observations, deduplicated as fixed (`data/v3/towns/hilo/g4_obs_2011_tohoku.json`);
  - the same model-height rule (wet cells within 50 m, else 150 m);
  - the same pass band, K in 0.8–1.25 and κ ≤ 1.6.
- Reported alongside, not gated: the DART and gauge measures of the diagnosis, and D2's gain by band.

**Height datum of every point.**

| Point | Source | Datum as published | Height as fixed (gate) | Height on MSL |
|---|---|---|---|---|
| Pauahi St | UH (Miller & Roeber 2012) | MSL, tide-corrected at survey; ±0.5 ft | 2.13 m | 2.13 m |
| Suisan | UH | MSL | 1.52 | 1.52 |
| Coconut Is. (UH) | UH | MSL | 1.22 | 1.22 |
| Wailoa | USGS OFR 2012-1229 | MLLW, tide-corrected at survey | 0.74 | 0.39 |
| Coconut Is. (USGS, 4 records) | USGS | MLLW | 1.24 | 0.89 |
| Bay Front | USGS | MLLW | 1.67 | 1.32 |
| Kings Landing | USGS | MLLW | 2.26 | 1.91 |

The model is on MSL with no tide. The tide during the largest waves was about MSL (−0.00 m), so the model level is
right as it stands.

**The USGS datum correction: a separate, disclosed choice.**
- **What it is.** Subtract 0.349 m from each USGS height: Hilo 1617760's MSL − MLLW, from CO-OPS datums for epoch
  1983–2001 (MSL 1.545 m, MLLW 1.196 m above station datum). The UH heights are already on MSL and do not change.
- **Disclosure.** It was found **after attempt 1's result**, during the diagnosis. It is therefore reported as a
  post hoc choice, never folded into the fixed points silently.
- **Direction.** Every corrected observation is lower and no model height changes, so **K always decreases**: on
  attempt 1 it moves K down, towards the band. κ can move either way. The size on attempt 1 is not given, because
  the gate is not re-scored.
- **How it would be used.** Before attempt 2 runs, the maintainer chooses one of two options:
  - **(i) fixed points only:** the gate counts the heights as fixed, and the MSL version is reported beside them;
  - **(ii) MSL points:** the gate counts the MSL heights, with the disclosure above, and the fixed version is
    reported beside them.

  Both versions are reported in either case. The choice cannot be made after attempt 2's result.

**What a pass would support.**
- With an incident wave from a source computed as its authors computed it, Tier 2's propagation to Hilo and the town
  nest's flooding (1″ topography, friction, wetting and drying) reproduce the surveyed heights within G4's band. The
  flooding layer is then fit to turn a realistic Japan-source wave into heights on land at Hilo.

**What a pass would not support.**
- **The town bank's own sources.** They stay vertical-only, like every catalogue source in both tiers (V2 decision
  16). A hindcast with the horizontal term checks the propagation and the flooding, not those sources. Their
  amplitudes are untested by it. If megathrust tsunamis do carry the horizontal contribution, the bank's town
  flooding would be low for such sources.
- **Compensating errors.** D2 found the model's bay over-resonating, most clearly near 30 min. A pass could be helped
  by that over-response while the offshore wave is right, so the gauge and D2's gain are reported beside the gate.
- **Other sources and coasts.** A pass covers neither Chile's long-period waves (no Chile event is checked for Hilo),
  nor the open east coast (Kings Landing would most likely stay far off), nor Ofunato.

**Cost and order if chosen.**
- Coding: about half a day for the term on the published-source dtopo path and its test against Tier 1's field.
- Run: one hindcast, about 20 core-h. That is about $0.75 of spot compute ($1–3 with start-up), or about $6 on
  season-12 on demand, inside the towns cap.
- The Tier 2 bank does not change.

### G4, a time-limited second try: plan, tests and readings, written before running (2026-12-29)

The maintainer asked for one more try to bring towns into V3, on Hilo only. It ends on 2027-01-02 at 18:00 PT and may
spend at most $40 of new money from the $300 towns budget (separate ledger). The Tier 2 bank comes first whenever it
needs attention. Everything below was committed before any of its tests ran.

**Rules that do not move.**
- The 7 points, the K band (0.8–1.25) and the κ limit (1.6) stay. Attempt 1 stays on record as failed. No point is
  dropped.
- Attempt 2 is gated on the fixed points, with the MSL-corrected version reported beside it. If the two disagree on
  pass or fail, the result goes to the maintainer.
- A change is adopted only for a physical or numerical reason shown on evidence other than the 7 points, never
  because it improves them. Friction is not a free knob: only a published harbour or land-cover value may be used.
- **Blind to the 7 points.** No model height at the 7 points, or at any other 2011 survey point in the box, is computed
  or looked at for any run below until attempt 2's configuration is frozen and committed. After attempt 2, they are
  computed for every run and reported.
- **Every hindcast run is counted and listed** (purpose, configuration, core-hours, cost), including stopped or failed
  ones. So far: Tier 2 attempt 1 (`hilo_h2011`) and four Tier 1 runs on the laptop for the diagnosis (4′ and 2′,
  vertical-only and with the horizontal term). The G2 scratch run was a catalogue row, not a hindcast.

**The κ arithmetic, checked first.** With the gate's own κ (`towns.aida`, the population standard deviation), Kings
Landing's model height must rise 2.09 times relative to the other six points (0.213 to 0.445 m) to reach κ = 1.6.
With the sample standard deviation it would be 2.35 times, close to the lead's estimate of about 2.4. κ ignores the
overall scale, so with Kings Landing at that threshold K is still about 1.89; passing K would also need every model
height to rise about 1.5 times. The other six alone give K 1.60 and κ 1.29.

**Why no small forced local run.** GeoClaw cannot force a boundary from a time series without a custom boundary
routine. The only published offshore wave for Hilo is NTHMP 2015's simulated control-point series (benchmark 2,
prepared by LeVeque and Cheung); its host is offline and its terms are unstated. A restart from a checkpoint just
before the wave reaches Hawaii would save only about a quarter of a run, because the Pacific's 2′ level does most of
its work later. Each test below is therefore a full run (about 19 core-hours). They run on season-12 on demand
($2.86 an hour), two at a time.

**Item 1. Other evidence for the bay's response (laptop, $0).**
- **Events, chosen from data coverage alone.** One-minute (or 15-second) records at DART 51407, the DART about 155 km
  west of Hilo, exist after these events' arrivals, together with Hilo's gauge (CO-OPS 1617760):
  - **diagnosis, records only:** 2006-11-15 Kuril (from the northwest, like 2011); 2012-10-28 Haida Gwaii (northeast);
    2014-04-01 Iquique and 2015-09-16 Illapel (southeast); 2021-03-04 Kermadec (southwest); and 2011 itself,
    recomputed on the same measure, for record and model;
  - **held out for the final check:** 2025-07-29 Kamchatka (Mw 8.8, from the northwest, like 2011). It has a
    published source fitted to DART records, already pinned in V2
    (`kamchatka2025-goldberg2026-teleseismic-and-dart`). 51407 was off station from June to September 2025, so its
    check uses Hilo's gauge and the path DARTs instead of a gain. Its Hilo record is not analysed until that check.
  - **left out:** 2010 Maule (51407's file has only 15-minute data then, and Hilo's one-minute record has a gap);
    every other V1 event (51407 has no one-minute data after its origin).
  - **Disclosure:** the inventory that chose these printed each event's largest Hilo residual (for example Haida Gwaii
    0.51 m, Kuril 0.60 m). No 51407 amplitude, gain or spectrum of any event was computed before this commit.
- **Data.** V1's pinned records, plus 51407's NDBC files for 2014 and 2015 (public domain; SHA-256 recorded with the
  result). Tides: V1's harmonic fit for the DART, CO-OPS's prediction for the gauge, as in D2.
- **Measure.** G = the gauge's amplitude spectral density over 51407's (Hann window, square root of the band's mean
  power), on equal 2-hour windows starting 5 minutes before each site's own predicted arrival (V1's
  `travel_times.json`). Bands: 8–20 min, 20–60 min and 8–60 min. With 2-hour windows, 8–60 min holds 13 frequencies
  and 20–60 min only 4, so a ratio's scatter is roughly ±30 %.
- **Usable band:** each record's band amplitude is at least 3 times its own amplitude in the same band over an equal
  window ending 1 hour before origin. Bands that fail are left out and listed.
- **Readings.**
  - **Kuril against 2011** (both from the northwest): Kuril's recorded G(8–60) within 0.67–1.5 times 2011's means
    2011's recorded gain is typical for that direction, and the model's excess (D2) is a model property. Above 1.5
    times, 2011's record is atypically low, and the model's excess is not shown to be an error. Below 0.67 times, the
    model's excess is larger still.
  - **Direction:** if the usable events' G(8–60) span more than a factor 2, 51407 is a direction-dependent reference,
    and only northwest events can be compared with 2011.
  - **2011 on the common measure:** Q = G model / G record on the 2-hour windows is reported beside D2's.
- **Published studies,** reported only: the resonance periods found for Hilo (for example Munger & Cheung 2008 for
  2006 Kuril; Cheung et al. 2013 for 2011), and the friction and grids of published Hilo models (Arcos & LeVeque 2015,
  GeoClaw; NTHMP 2015's benchmark 2).

**Item 2. Causes of the over-response.** Each is judged on Hilo's gauge and on the gain from 51407, never on the 7
points.
- **(a) Gauge sampling and station response (laptop).** The model's series averaged to one minute, as CO-OPS's
  one-minute data are. The record has an 18-minute gap from 10.25 h, and NTHMP 2015 reports the gauge "did not
  function properly" after about 10.3 h. D2's gain is recomputed with the gauge's window ending at 10.25 h (51407's
  of the same length) and reported beside D2. If Q in 25–40 min then falls to 1.25 or below, D2's main finding
  depended on the record's later part.
- **(b) Time step: R3,** attempt 1 with cfl 0.5 instead of 0.75. If the gauge's maximum or RMS changes by more than
  10 %, or a contour median (R1's measure C3) by more than 25 %, attempt 1 was not converged in time, and attempt 2
  uses cfl 0.5.
- **(c) Limiter: R4,** attempt 1 with the van Leer limiter instead of MC. Both are standard second-order limiters with
  no convergence order between them, so **R4 is reported only** and MC stays. A large change would be reported as a
  sign that the bay's response is not numerically robust.
- **(d) Friction: R2,** attempt 1 with Manning 0.035, the value of Arcos & LeVeque's (2015) GeoClaw runs at Hilo.
  0.025, NTHMP 2015's prescribed value for Hilo Harbor, **stays for attempt 2 whatever R2 shows.** R2 is reported
  only.
- **(e) Coarse-to-fine coupling, switch-on time and extent of the fine grids:** R1, below.
- **(f) Dispersion: not run.** SGN at 2′ costs 80–140 times SWE (`docs/v2/tier2.md`); on the fine levels alone it is
  untested here. It is stated as untested, with the published evidence.

**Item 3. Kings Landing: R1, a more resolved configuration** (attempt 1 otherwise unchanged):
- 15″ allowed over the whole Island of Hawaii and its shelf (154.75–156.10° W, 18.85–20.35° N) from 6.5 h (in attempt
  1, 15″ only within 0.15° of the gauge's node);
- 3″ forced over the Hilo–Puna coast (154.80–155.104° W, 19.45–19.80° N) from 6.5 h, on topography from the same
  NCEI DEM (filled from ETOPO where it has none);
- the 1″ box extended east to 154.95° W (from 154.979° W), on the same DEM;
- the town levels forced from 6.5 h, 74 minutes before the first wave reaches the box (attempt 1: 7.11 h).

The 3″ strip and 15″ island are one bundle, so which part matters is not separated. **Measures, all off the 7
points:**
- **C1:** Hilo gauge maximum and RMS (arrival to 13.7 h);
- **C2:** G from 51407 (2-hour windows and D2's bands);
- **C3:** the median and the maximum of the peak surface over cells 15–25 m deep, in two stretches of the original
  box: Hilo Bay (west of 155.05° W) and the Keaukaha coast (east of it);
- **C4, reported:** Kawaihae's gauge (CO-OPS 1617433, the island's other gauge) against its record, which the
  island-wide 15″ changes; and the peak surface at the nearest wet 3″ cell to Kapoho and Opihikau (independent, not
  gated).

**Reading.** If R1 changes C1 by more than 10 % or a C3 median by more than 25 %, attempt 1's configuration was not
converged, and attempt 2 uses R1's whichever way the change goes. Otherwise attempt 2 keeps attempt 1's.
- **Direction of the largest waves off Keaukaha** (from the 30-s fgout frames, in attempt 1 and R1): the time of each
  point's largest crest along the 20 m contour gives its alongshore direction. Reported. If the largest waves run
  along the coast from the east and R1 raises the Keaukaha median by more than 25 %, attempt 1's box was cutting off
  energy arriving along the coast from the Puna side.
- **Reef flat and edge waves:** the alongshore structure of R1's peak surface on the Keaukaha coast is reported. No
  run tests them separately.

**Item 4. The horizontal term (laptop).** Coded on the published-source dtopo path as the draft protocol says, with
its test. The check before any run: the uplift's peak and positive volume each within 7 % of Tier 1's with-term field
on 4′ (17.75 m, 155.2 km³). If not, stop and report.

**Attempt 2: one run.** Only after items 1–3 have settled the configuration, which is frozen and committed first. Its
configuration is attempt 1's, plus the horizontal term, plus R1's grids if R1 is adopted, plus cfl 0.5 if R3 is
adopted. Nothing else changes. Gated on the fixed points, with the MSL version beside it.

**The final check: Kamchatka 2025, held out.** One run with attempt 2's frozen grids and numerics. The source is
`kamchatka2025-goldberg2026-teleseismic-and-dart`, as V2 computes it (vertical only, its authors' setting).
- **Measures:** the path DARTs' first crests against their records (the groups of the 2011 diagnosis), and Hilo's
  gauge (first crest, maximum and RMS over the 3 hours after arrival) against its record.
- **Reading:** if the path DARTs are within 0.8–1.25 of their records and Hilo's maximum and RMS are too, the
  configured model's response at Hilo is supported on an independent event. If the path DARTs are within the band
  and Hilo is above 1.25, the over-response is confirmed on an independent event. If the path DARTs are outside the
  band, the check is inconclusive for the bay.
- It is reported with attempt 2's result. If attempt 2 passes while this check shows over-response, the pass is
  reported as possibly helped by compensating errors.

**Item 5. Hilo 1960** is assessed on paper only (data, source, survey points) and not run: choosing it after a 2011
failure is for the maintainer.

**Money and stopping.**
- 6 new runs are planned: R1–R4, attempt 2 and the Kamchatka check. At about 1.3 hours of season-12 for each pair,
  that is about $11–15. No launch after $35 spent and committed; the hard limit is $40.
- If attempt 2 passes, stop and report before G3 or the town bank (the earlier limits for those still apply). If it
  fails, or the time or money runs out, stop and report. Towns then move to the next version unless the maintainer
  decides otherwise.
- No Ofunato work until its licence is known.

### G4 second try: items 1, 2(a) and 4, and one amendment, before any run (2026-12-29)

Numbers: `data/v3/towns/hilo/g4_try2_pre_runs.json` (derived only; no raw record). Kamchatka 2025 was not read. No
model height at any survey point was computed. Hindcast runs so far: unchanged (attempt 1 and four Tier 1 laptop
runs); item 4's check builds the seafloor deformation only and runs no wave.

**Item 1: the recorded gain from 51407 to Hilo's gauge** (G on equal 2-hour windows from each site's predicted
arrival − 5 min):

| event (direction) | G 8–20 min | G 20–60 min | G 8–60 min | usable bands |
|---|---|---|---|---|
| 2011 Tohoku, record (NW) | 12.3 | 5.8 | **6.5** | all |
| 2011 Tohoku, model (attempt 1) | 19.0 | 6.5 | 6.7 | Q = 1.54 / 1.12 / **1.04** |
| 2006 Kuril (NW) | 19.4 | 15.9 | **18.0** | all (signal/noise 8–23) |
| 2012 Haida Gwaii (NE) | 26.3 | 32.8 | 29.9 | all |
| 2014 Iquique (SE) | 58.3 | 54.8 | 57.4 | all |
| 2015 Illapel (SE) | 75.6 | 27.5 | 55.8 | all |
| 2021 Kermadec (SW) | (6.8) | 5.2 | (5.4) | 20–60 min only |

- **Readings, as written before:**
  - Kuril's G(8–60) is **2.78 times** 2011's, above 1.5: 2011's recorded gain is atypically low for a northwest
    event, and **the model's excess (D2) is not shown to be an error.**
  - G(8–60) spans 6.5–57 (8.9 times; 3.2 times without 2011): **51407 is a direction-dependent reference.** Only
    northwest events compare with 2011, and Kuril is the only usable one.
  - 2011 on the common measure: Q is 1.54, 1.12 and 1.04. Over these windows (about the first 1.5 hours of waves at
    the gauge) the model's gain is close to the record's except at 8–20 min. D2's Q of about 2 comes from longer
    windows, so the excess builds in the later waves (item 2(a)).
- **Disclosures:**
  - **Processing was changed after a first pass,** which had none of: V1's spike mask on the DART residual, a
    straight line removed from each window, and a robust DART noise estimate. The first pass left Kuril out (its DART
    signal/noise was 1.1, from a 10-cm transient at about 5.4 h and residual tide in its noise window) and gave
    Haida Gwaii a meaningless G of 0.06 (51407's one-minute record there has glitches of tens of metres). Kuril's G
    was the same in both passes (18.0); Iquique, Illapel and 2011 barely changed (2011's Q(8–60) was 1.05). Under the
    first pass the Kuril reading could not have been made.
  - **The DART noise window differs from the plan.** 51407's files hold only 15-minute data before the origin, so its
    noise is the median band power of 40-minute pieces of its one-minute data before arrival − 10 minutes (81–229
    minutes available). The gauge's noise is the planned window ending 1 hour before origin, allowing gaps up to 10
    minutes.
  - 51407's position in 2014 and 2015 is not in V1; it is taken as 19.55° N, 156.55° W, between its 2011, 2012 and 2021
    sites (about 5 km apart), and those two events' DART arrivals come from V1's travel-time engine there.
  - The windows start at predicted arrivals. For 2011 the gauge's first wave (8.03 h, D2's pick) came 25 minutes after
    the prediction (7.61 h). Model and record share the windows, so Q is unaffected; D2's windows from each record's
    own arrival give a similar recorded G over 8–70 min (6.3).
  - 20–60 min holds 5 frequencies, not the 4 the plan said.
  - D2's signal/noise in an earlier commit was computed from 51407's 15-minute pre-origin data interpolated to one
    minute, which understates noise at short periods. For 2011 the signal is large enough for it not to matter
    (signal/noise ≥ 60 here).
- NDBC's yearly 51407 files for 2014 and 2015 (public domain) are pinned by SHA-256 in the results file.

**Item 2(a): D2 with the gauge's window ending at 10.25 h** (each series 2.22 h from its own arrival; 51407's of the
same length):

| band (min) | 8–15 | 15–25 | 25–40 | 40–70 | 8–70 |
|---|---|---|---|---|---|
| Q = G model / G record | 1.91 | 2.02 | **2.17** | 1.99 | 1.30 |

Q(25–40) stays above 1.25 (the gauge's main band, 40 % of its energy): **D2's finding did not depend on the record's
later part.** At 51407 the model has 0.29 of the record's amplitude at 8–15 min and 0.60 at 25–40 min; at the gauge
0.56 and 1.30. Averaging the model to one minute lowers it by at most 2.6 % at 8 minutes.

**Item 4: the horizontal term.** The dtopo path now adds Tier 1's horizontal term for published sources whose
authors used it, and refuses it otherwise. Its test compares it with `hindcast.box_uplift` on a sloping grid. The
field check, on Satake et al. (2013) on the 2′ lattice: peak uplift 17.749 m (Tier 1's 4′ field 17.75 m, −0.006 %);
positive volume 149.7 km³ (155.2 km³, −3.5 %). **It passes** (the rule was 7 % each). The vertical-only path is
unchanged (10.406 m and 108.7 km³, as attempt 1).

**One amendment to R1, before any run.** The 3″ strip is 154.7833–155.1042° W (154°47′ to 155°06′15″) and
19.40–19.80° N, instead of 154.80–155.104° W and 19.45–19.80° N. The planned box missed Opihikau (19.425° N) and put
Cape Kumukahi (154.81° W) and Kapoho about 1 km from its east edge. The NCEI DEM covers the whole strip with no
missing node, so no ETOPO fill is used. The strip's topography is every third node of the DEM (1″); the 1″
extension's (154.9792–154.95° W, the box's latitudes) is the DEM's own 1/3″ nodes; both shifted to MSL like the town
file. R1 also writes fgmax on the extension (1″) and the strip (3″). The C3 series come from the 30-s fgout frames
on the original box, for every run.

**Cost, revised.** The 3″ strip reaches water about 3,000 m deep, where a 3″ cell needs time steps about 3 times
shorter than in the bay. R1 may therefore cost 2–3 times attempt 1. The six runs are now projected at about $20–25,
still inside the $35 launch limit.

### G4 second try: R1 and R3, and attempt 2's configuration, frozen before it runs (2026-12-29)

Numbers: `data/v3/towns/hilo/g4_try2_r_runs.json`. No model height at the 7 points, or at any other survey point in
the box, has been computed for any run of this try.

**R1 (more resolved grids) and R3 (cfl 0.5), against attempt 1.** Both ran side by side on season-12 (32 threads
each, about 91 minutes, 45 CPU-hours each).

| measure | attempt 1 | R1 | R3 |
|---|---|---|---|
| C1 Hilo gauge maximum (record 1.15 m) | 1.085 m | 1.100 m (+1.3 %) | 1.077 m (−0.8 %) |
| C1 Hilo gauge RMS, 7.61–13.7 h | 0.406 m | 0.421 m (+3.6 %) | 0.403 m (−0.8 %) |
| C2 Q, common 2-h windows, 8–20 / 20–60 / 8–60 min | 1.57 / 1.12 / 1.05 | 1.60 / 1.12 / 1.05 | 1.57 / 1.13 / 1.05 |
| C2 Q, D2's windows, 8–15 / 15–25 / 25–40 / 40–70 min | 1.91 / 2.02 / 2.17 / 1.99 | 2.28 / 2.14 / 2.14 / 1.99 | 1.90 / 2.02 / 2.18 / 1.99 |
| C3 Hilo Bay, median (max) of peak surface, 3,636 cells | 0.302 (0.64) m | 0.338 (0.70) m (+11.7 %) | 0.297 (0.63) m (−1.7 %) |
| C3 Keaukaha, median (max), 1,536 cells | 0.243 (0.39) m | 0.243 (0.44) m (+0.1 %) | 0.239 (0.36) m (−1.7 %) |

- **Readings, as written before:** no change reaches 10 % on C1 or 25 % on a C3 median. **Neither R1 nor R3 is
  adopted.** Attempt 1's grids and time step were converged on these measures, and the over-response is not
  explained by the fine grids' extent, their switch-on time or the time step.
- **Direction of the largest waves off Keaukaha:** in both runs the largest crest on the 15–25 m cells comes later to
  the west, so it travels west along the coast, from the east. In attempt 1 most cells' largest crest is the first
  (8.02–8.03 h); in R1 a quarter of them have it at about 9.2 h or later. R1 leaves the Keaukaha median unchanged, so the box's
  east edge was not cutting off energy arriving along the coast.
- **C4, reported:**
  - Kawaihae's gauge reads zero (dry) in attempt 1 and R3, whose grids allow 15″ only near Hilo's gauge, so it has
    a value only in R1: model maximum 0.45 m against 1.11 m recorded (0.40), RMS 0.34 of the record. The offshore wave on that side of
    the island is low too, as at 51407.
  - The open Puna coast (outside the box; not gated): at the nearest wet 3″ cell, R1's peak surface is 0.17 m at
    Kapoho Beach Lots (surveyed runup 2.27 m) and 0.18 m at Opihikau (2.13 m). These are about 12–14 times lower,
    like Kings Landing in attempt 1 (0.21 against 2.26 m), so the shortfall on the open east coast is not specific to
    Kings Landing and does not go away with a 3″ grid switched on early. **Disclosure:** these two survey points
    were computed under C4 as the plan allowed, before this freeze; the freeze follows the pre-stated rule
    mechanically.
- **Processing note:** C3 uses fgout frames from 7.5 h. Before the town levels exist, fgout's depth comes from coarser
  cells with other topography, which made the first frame's surface meaningless. fgmax (h + B) gives the same
  medians within 1 %.
- **R2 (Manning 0.035) and R4 (van Leer)** are running, and are reported only: by the plan they cannot change attempt
  2's configuration.

**Attempt 2, frozen:** attempt 1's case (`--published tohoku2011-satake2013 --town hilo`, the same town topography,
grids, levels, town levels from 7.11 h, cfl 0.75, MC limiter, Manning 0.025, 13.7 h, MSL, no tide) **plus the
authors' horizontal-motion term** (`--horizontal`). One run, `hilo_t2_a2`.
- **Gate:** the 7 fixed points, the fixed model-height rule, K in 0.8–1.25 and κ ≤ 1.6 (`v3_towns.py g4`).
- **Beside it, the MSL version:** the four USGS heights lowered by 0.349 m (Wailoa 0.74, Coconut Island USGS 1.24,
  Bay Front 1.67 and Kings Landing 2.26 m as fixed); the three UH heights unchanged. If the two versions disagree on
  pass or fail, the result goes to the maintainer.
- After the run, the 7 points' heights are computed for every run of this try (attempt 1, R1–R4, attempt 2) and
  reported.

**The held-out check, frozen:** one run, `hilo_t2_k25`, `--published kamchatka2025-goldberg2026-teleseismic-and-dart
--town hilo`, with attempt 2's grids and numerics (vertical only, the authors' setting; town levels from the Hilo
zone's ETA − 30 min, as for every town run).
- **Path DARTs:** the 2011 diagnosis's rule unchanged (`dart_cmp.py`: groups by distance from the epicentre and
  distance from the epicentre–Hilo path; first crest within an hour of the model's arrival shifted by the
  cross-correlation lag; records with a first crest under 10 noise standard deviations left out). The measure is the
  median model/record first-crest ratio over usable DARTs in "path to Hawaii"; if fewer than two are usable, path and
  near-source DARTs together.
- **Hilo's gauge:** from V1's predicted arrival − 5 min to 3 hours later, the same first-crest rule, plus the maximum
  and the RMS; model over record for each.
- **Readings** (as in the plan): path DARTs within 0.8–1.25 and Hilo's maximum and RMS too: supported. Path DARTs in
  the band and Hilo above 1.25: over-response confirmed on an independent event. Path DARTs outside the band:
  inconclusive for the bay. Hilo below 0.8 with the DARTs in the band was not a pre-stated case and would be reported.

**Runs and money so far.** Tier 2 hindcast runs in this try: R1 and R3 (done), R2 and R4 (running); with attempt 1,
five. Tier 1 laptop runs: four, as before. season-12 has been on since 01:34:30Z; the six runs are now projected at
about $14 in all.

### G4 second try: results (2026-12-29)

Numbers: `data/v3/towns/hilo/g4_try2_results.json` and `g4_try2_r_runs.json`. The 7 points' model heights were
computed only after attempt 2 had run.

**Attempt 2 fails G4, on both versions.**

| attempt 2 (attempt 1 + the horizontal term) | K | κ | pass |
|---|---|---|---|
| fixed points (the gate) | 1.45 | 1.95 | no |
| MSL version (USGS heights − 0.349 m) | 1.19 | 2.16 | no |

The two versions agree. Attempt 1 stays on record as failed (K 2.09, κ 2.02). By the rule, **towns move to the next
version unless the maintainer decides otherwise.**

**The 7 points in every run** (model height, m; observed heights as fixed):

| point (observed) | attempt 1 | R1 | R2 | R3 | R4 | attempt 2 |
|---|---|---|---|---|---|---|
| Pauahi St (2.13) | 0.995 | 1.201 | 0.857 | 0.977 | 0.960 | 1.307 |
| Suisan (1.52) | 0.814 | 1.063 | 0.737 | 0.795 | 0.766 | 1.279 |
| Coconut Is., UH (1.22) | 0.824 | 0.818 | 0.783 | 0.808 | 0.790 | 1.179 |
| Wailoa (0.74) | 0.754 | 1.013 | 0.527 | 0.732 | 0.706 | 1.090 |
| Coconut Is., USGS (1.24) | 0.843 | 0.838 | 0.800 | 0.826 | 0.807 | 1.212 |
| Bay Front (1.67) | 0.857 | 1.038 | 0.763 | 0.837 | 0.815 | 1.134 |
| Kings Landing (2.26) | 0.213 | 0.214 | 0.213 | 0.205 | 0.197 | 0.346 |
| K / κ, fixed | 2.09 / 2.02 | 1.83 / 2.15 | 2.36 / 1.91 | 2.15 / 2.03 | 2.21 / 2.04 | 1.45 / 1.95 |
| K / κ, MSL | 1.72 / 2.23 | 1.51 / 2.37 | 1.94 / 2.07 | 1.77 / 2.24 | 1.82 / 2.24 | 1.19 / 2.16 |

- **κ fails on Kings Landing.** As a diagnostic only (no point is dropped), the other six give K 1.13 and κ 1.33 on
  the fixed points, and K 0.92 and κ 1.62 on the MSL version. On the fixed points Kings Landing's model height would
  have to rise another 1.9 times for κ to reach 1.6, and K would then be 1.32. On the MSL version no Kings Landing
  height brings κ below 1.56; Wailoa (0.39 m observed against 1.09 m modelled) then sets it.
- **R1 moved four bay points by 21–34 %** (Pauahi, Suisan, Wailoa, Bay Front), while the pre-stated measure on the
  15–25 m cells moved 12 % and Kings Landing did not move. So onshore heights in the bay are less converged in the
  grids than the offshore measure showed. Attempt 2 with R1's grids was not run. Scaling attempt 2's heights by R1's
  per-point changes (arithmetic, not a run) gives K 1.27 and κ 2.07 on the fixed points, and 1.04 and 2.30 on the MSL
  version: still a fail, on κ.
- R2 (Manning 0.035) lowers every bay point by 5–30 %, R4 (van Leer) by 3–6 %; neither moves Kings Landing.

**Offshore, gauge and bay (reported).** The horizontal term closes most of the offshore shortfall, and the gauge then
over-predicts:

| | attempt 1 | attempt 2 |
|---|---|---|
| DART first crests, model/record (robust rule, median): near source (4) | 0.59 | 0.84 |
| 51407 (path to Hawaii) | 0.44 | 0.77 |
| elsewhere (15) | 0.62 | 0.91 |
| Hilo gauge maximum (record 1.15 m) | 1.09 m | 1.64 m (1.43 times) |
| Hilo gauge RMS, 7.61–13.7 h | 0.41 m | 0.53 m |
| Q on D2's windows, 8–15 / 15–25 / 25–40 / 40–70 min | 1.91 / 2.02 / 2.17 / 1.99 | 1.74 / 1.59 / 1.87 / 1.92 |
| C3 medians, Hilo Bay / Keaukaha | 0.30 / 0.24 m | 0.44 / 0.39 m |

With an offshore wave close to the records, the model over-predicts the gauge by 43 % but under-predicts the bay's
surveyed heights by up to 1.6 times (Wailoa is over-predicted) and Kings Landing by 6.5 times.

**The held-out check, Kamchatka 2025** (attempt 2's grids and numerics, vertical only as its authors computed it;
rules fixed in commit 30aee120):
- DARTs: one usable DART in "path to Hawaii" (46413, 1.26), so the measure is path and near source together (five
  DARTs): **median 1.09**, inside 0.8–1.25.
- Hilo's gauge, 6.14–9.14 h: first crest 1.49 m against 1.36 m recorded (1.10), **maximum 1.49 against 1.38 m (1.08),
  RMS 0.64 against 0.53 m (1.21).** The model's first-crest pick is 37 minutes after the record's (7.72 against
  7.10 h).
- **Reading, as pre-stated: the configured model's response at Hilo is supported on an independent event.**

**What the try shows.**
- The bay's response at the gauge is supported on Kamchatka 2025. Kuril 2006's record shows 2011's recorded gain was
  atypically low. So D2's over-response is not shown to be a model error.
- The failure is on land and on the open coast. The bay's points are within about 1.6 times either way in attempt 2,
  but scattered. The open east coast (Kings Landing, and Kapoho and Opihikau reported) is 6–14 times low in every run. No
  tested change moves it: grid extent, resolution and switch-on time, time step, limiter, friction, and the
  horizontal term (×1.6). Untested causes include short-period and dispersive waves, runup on steep lava coasts, and
  the survey method (Kings Landing's height was sighted with binoculars against a rod, USGS OFR 2012-1229).
**Item 5: Hilo 1960, on paper only (not run).** It is not usable as a second event as things stand:
- **Survey points.** NCEI holds 24 records of 1960 inside the box. 18 share one rounded position (19.733° N,
  155.067° W) with heights from 2.1 to 10.7 m, so they cannot be compared point by point with a model. The tide-gauge
  entry (1.46 m) is far below the surveyed heights, which suggests the gauge did not record the peak. Usable point
  heights would mean digitising a published map (for example Eaton, Richter & Ault 1961, BSSA 51), with its licence
  checked first.
- **Source.** No machine-readable, tsunami-constrained 1960 slip model is pinned. Ho et al. (2019, JGR 124) and
  Fujii & Satake (2013, PAGEOPH) are candidates; neither has been checked for a downloadable subfault table and
  terms.
- **Topography.** The 2011 DEM shows today's town. After 1960, Hilo's flooded waterfront was cleared and is largely
  parkland today (section 1), so a 1960 hindcast on this DEM tests the bay but not the 1960 land.
- **Direction.** Item 1 shows that 51407-to-Hilo gains for southeast sources (56–57) are about 9 times 2011's. A
  Chile event would test a response the 2011 runs do not.
- **The gate.** G4 asks for at least one passing event per town, so a 1960 pass alone would carry Hilo. Choosing
  1960 after a 2011 failure is a decision for the maintainer, who left Chile sources out on 2026-12-28 for the first
  two reasons above.
- **What it would take:** digitised heights with a licence, a pinned source, a statement on the changed topography,
  and one run (about $5–8 at attempt 1's cost; more with R1's grids).

**Published studies, reported only.**
- NTHMP 2015's Hilo benchmark prescribes Manning 0.025 for Hilo Harbor. Its models differ by about 20 % in the first
  hour and about 40 % over the next three, and it reports the gauge "did not function properly" after about 10.3 h.
- Arcos & LeVeque's (2015) GeoClaw runs at Hilo used Manning 0.035, the van Leer limiter, Fujii's source, and a 1/3″
  harbour grid from 7.3 h. R2 and R4 test the first two.
- Munger & Cheung (2008, GRL, 2006 Kuril) and Cheung, Bai & Yamazaki (2013, JGR Oceans 118, 5703–5719, 2011) describe
  resonance of the Hawaiian shelves, bays and harbours. Their Hilo periods were not read: the repository holding them
  blocks automated access.

**Runs and money.**
- Tier 2 hindcast runs in this try: six (R1, R2, R3, R4, attempt 2, Kamchatka 2025). One more Kamchatka launch
  stopped at setup, because the source file was missing on the box; it simulated nothing. With attempt 1 that makes
  seven Tier 2 hindcast runs. Tier 1 laptop runs: four.
- season-12 ran 01:34:30–05:19:08Z, 3.744 h at $2.86: **$10.71 of new spend** (limit $40). The towns ledger stands
  at $16.52 of $300.

## Decisions for the maintainer

- **T-1. Towns.**
  - **A: Hilo and Ofunato,** both in scored zones.
  - **B:** A plus Crescent City, reported only (California is NTWC's; the agent issues nothing there).
  - **C:** A plus a second PTWC town (Kahului or Pago Pago), scored.

  *Recommend A.*
- **T-2 (FD-2). Japanese elevation data.**
  - **A:** GSI 5 m land (PDL 1.0) and the Cabinet Office's 2005 50 m sea grid from the G-spatial Information Center,
    if its page allows redistribution (read by a person); the maintainer also asks GSI the Survey Act question.
  - **B:** GtTM's 2″ sea grid (CC BY 4.0), as an explicit exception to the NIED rule.
  - **C:** neither; Ofunato reported only, or Hilo alone.

  *Recommend A, with B if A's terms don't allow redistribution.*
- **T-3 (FD-3). Lethality.**
  - **A: Jonkman 2008,** with its mismatch stated; Koshimura 2009 (depth only, tsunami) and LifeSim's zone rates
    (Hilo) reported as sensitivities.
  - **B:** LifeSim's lethality zones (US building inventory; nothing comparable for Ofunato).
  - **C:** Koshimura 2009, accepting that it ignores speed.

  *Recommend A.*
- **T-4. Who is still there.**
  - **A: V1/V2's c, F and BETA** per evacuation zone, with deaths reported over c's stated range.
  - **B:** the behaviour model (failed HO-1 and HO-2; excluded by the maintainer's rule).
  - **C:** Hazus-style walking with USGS travel times (US only).

  *Recommend A.*
- **T-5. Scoring.**
  - **A: the cheapest version:** the two zones' miss costs recalibrated from town runs; exact; every label re-scores
    with no oracle run.
  - **B:** the full version: per-row deaths through a surrogate; exact by construction; new tables for two zones
    (relabel, or ride along with the next labelling).
  - **C:** reported only in V3; the score stays v1c-1.

  *Recommend A,* falling back to C if G7 fails. Section 6's weak case argues against B's extra cost in V3.
- **T-6. Traffic.**
  - **A: SUMO in both towns, reported only.**
  - **B:** SUMO also feeding a reported count of deaths in cars (no published lethality for cars meets the conditions).
  - **C:** no SUMO in V3.

  *Recommend A.*
- **T-7. Budget.** Approve the cheapest version ($80–300) and SUMO (reported); the full version ($120–480 plus
  relabelling) only after the cheapest one's gates. *Recommend this.*

Lead's choices, unless the maintainer says otherwise:
- sea level at MSL with MHW reported;
- Manning n 0.025 with 0.035 reported;
- a town run stops 6 h after the first wave;
- town-run rows come from the catalogue, never from final seasons.

## Sources

- NOAA NCEI, Hilo, Hawaii 1/3 arc-second MHW Coastal DEM: https://catalog-beta.data.gov/dataset/hilo-hawaii-1-3-arc-second-mhw-coastal-digital-elevation-model
- GtTM, Global tsunami Terrain Model (licence quoted above): https://kiyuu.bosai.go.jp/GtTM/ and its build notes,
  https://kiyuu.bosai.go.jp/GtTM/GtTM作成手順.pdf (tables 1.1–1.5: the Cabinet Office grids, their mesh sizes,
  coverage and sources)
- Cabinet Office, Nankai model data release (download through the G-spatial Information Center; no terms on the
  page): https://www.bousai.go.jp/jishin/nankai/model/data_teikyou.html
- Hawaii Statewide GIS Program, Tsunami Evacuation Zones and Extreme Tsunami Evacuation Zones:
  https://geodata.hawaii.gov/arcgis/rest/services/Hazards/MapServer/2 and /12
- USGS, pedestrian tsunami evacuation results for Hawaii's standard and extreme zones:
  https://usgs.gov/data/pedestrian-tsunami-evacuation-results-two-tsunami-evacuation-zones-standard-and-extreme-and
- Eclipse SUMO licences: https://sumo.dlr.de/docs/Libraries_Licenses.html
- Hawaii Department of Transportation, hourly traffic volumes at permanent count stations, July 2025, sent in reply
  to a records request (received 2026-12-28; no reuse terms stated, so not redistributed). Format: FHWA Traffic
  Monitoring Guide (2013), section 7.3, table 7-9
- G-spatial Information Center (AIGID), notice of the security shutdown, 2026-12-29 to 2027-01-03 JST:
  https://aigid.jp/2026/12/3563/
- HEC-LifeSim Technical Reference Manual 2.0:
  https://usace-rmc.github.io/RMC-Software-Documentation/source-documents/desktop-applications/lifesim/technical-reference-manual/LifeSim-Technical-Reference-Manual.pdf
- USBR RCEM (2015): https://www.usbr.gov/damsafety/documents/RCEM-Methodology2015.pdf
- FEMA Hazus 6.1 Tsunami Model Technical Manual: https://www.fema.gov/sites/default/files/documents/Hazus_6.1_Tsunami_Model_Technical_Manual.pdf
- Suppasri et al. 2016: https://www.frontiersin.org/articles/10.3389/fbuil.2016.00032
- Harbitz et al. 2016, Coastal Engineering Journal (the RAPSODI project; NGI hosts a copy on ngi.no)
- Fatality factors in 2011 (2026): https://link.springer.com/article/10.1007/s00477-026-03198-y
- Miller, J. and V. Roeber 2012, Final Report: Tsunami Observer Program and the Tsunami of March 11, 2011,
  Environmental Center, University of Hawaii (copy hosted by NWS ITIC):
  https://www.weather.gov/media/itic-car/hawaii_runup_observations/miller_3-2011japantsunamiinhawaii_small.pdf
- Trusdell, F.A. et al. 2012, Tohoku-Oki earthquake tsunami runup and inundation data for sites around the Island
  of Hawaii, USGS Open-File Report 2012-1229: https://pubs.usgs.gov/of/2012/1229/
- NOAA NCEI, Global Historical Tsunami Database (HazEL), runup measurement types and per-record references:
  https://www.ngdc.noaa.gov/hazel/view/hazards/tsunami/runup-search
- NOAA CO-OPS, Hilo 1617760 datums (epoch 1983–2001): https://tidesandcurrents.noaa.gov/datums.html?id=1617760
- Jonkman, Vrijling and Vrouwenvelder 2008, doi:10.1007/s11069-008-9227-5; Koshimura, Namegaya and Yanagisawa 2009
  (as cited in `docs/weights-d2.md`)
