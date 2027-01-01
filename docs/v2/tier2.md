# V2 Tier 2: nonlinear truth with an approximate oracle (M4)

PLAN M4: the truth comes from a nonlinear, GeoClaw-class solver on nested grids down to the scored gauges, and the
reference is an approximate oracle (the Tier-1 linear posterior with a model-error term calibrated on paired linear
and nonlinear runs). Decision 9 moved the nested gauge grids here from M1. Flow depth on land
(`docs/v3/flowdepth.md`), which was to reuse these runs with town grids added, moved out of V3 (2026-12-24), and
the behaviour track it fed is dropped from V3; in V3 the runs serve only this gate. On 2026-12-29 the maintainer
closed towns for V3 with nothing promised for a later version (`docs/v3/towns.md`).

| Item | State (2026-12-26) |
|---|---|
| Code | `src/tsunamisim_v2/tier2.py` (numpy only: source as dtopo, topo readers and writers, gauge placement, gauge reading, pairing metrics, cost projection); `scripts/v2_tier2_pilot.py` (the runs' stages); `scripts/v2_tier2_gate.py` (the gate's policies, their Tier-1 rows, the power analysis); `tests/test_v2_tier2.py` |
| Solver | Clawpack 5.15.0 (GeoClaw, BSD-3-Clause), which has the moving-seafloor fix upstream (decision T2-6 B; "GeoClaw fix"), SWE and SGN Boussinesq (`bouss`, with PETSc 3.24.6, BSD-2-Clause). The pilot ran 5.14.0 with our patch |
| Pilot | done 2026-12-24: cost over the stop rule; the 4′ configuration under-resolves the far field ("Pilot results") |
| The 2′ bank | configuration fixed (decisions of 2026-12-24 and T2-12 B); capped at $500 all-in (T2-8); the free-list fix works ("Fixes and tests on one box"); runs on spot boxes from a queue in the bucket, tested end to end ("The spot bank"); episodes from the five final seasons (T2-13 A); running since 19:44 UTC on 2026-12-26 (375 episodes queued in 15 blocks, blocks opened by money) |
| Gate | fixed 2026-12-25 and amended three times on 2026-12-26 before any gate result (up to 75 per zone, blocks, stop by money; V2's calibration rule G2, per zone, as V2 finally fixes it; "The gate"); not run: it needs the final seasons labelled by V2's fixed oracle |
| Model-error term | not built: it is fitted on the bank (decision T2-8) |

## What a Tier-2 episode is

Same episode as Tier 1, different physics between the source and the stations:

- **Source.** The episode's catalogue row (slip on the zone's unit sources, Okada on Slab2), as a GeoClaw dtopo:
  `tier2.slip_dtopo` computes each unit's vertical Okada field with the same `ffm.deformation` call Tier 1 uses
  (no horizontal term, no Kajiura filter, within 3° of the unit), on a 2′ lattice, and sums them. The test
  `test_dtopo_is_the_tier1_uplift` checks the field equals Tier 1's `greens.unit_uplift` at shared points.
  Instantaneous: two frames (0 at t = 0, the full field at t = 1 s). Kinematic (`kinematic.py`'s onsets and rise
  time): frames every 10 s, each unit ramping linearly over the rise time from its onset. The seafloor moves on land
  too (GeoClaw applies dtopo to the topography everywhere), which Tier 1 cannot do.
- **Propagation.** Nonlinear shallow water (GeoClaw's f-wave Riemann solver, 2nd order, MC limiter) on the sphere
  (R = 6371 km as Tier 1, not GeoClaw's 6367.5 km), Coriolis, Manning n = 0.025, wetting and drying
  (dry tolerance 1 mm), g × 0.985² as Tier 1's speed factor (Watada et al. 2014's slowing applied everywhere,
  kept so the two tiers differ only in what Tier 2 adds). Extrapolating (open) boundaries on Tier 1's domain
  (110–295°E, 62°S–65°N).
- **Dispersion: none in V2's Tier 2 (decision T2-10 A, 2026-12-25).** The code keeps SGN Boussinesq (GeoClaw
  `bouss`, Bonneton et al. 2011 form, α = 1.153, on levels 1–2 where deeper than 10 m), but at 2′ it costs 80–140
  times SWE. Stated limitation: in the one SGN run (Mw 7.66, its first 10.3 h, partial), SGN over SWE was 0.91 at
  the DART peaks and 0.975 at the scored gauges, and no gauge changed warning band ("The 2′ bank").
- **Refinement (the bank, `BANK_2M`; decided 2026-12-24).** Level 1 20′; level 2 2′ wherever |η| > 1 mm, and
  forced over the rupture (±1°) until rupture end + 10 min; level 3 1′ within ±0.75° of each scored tide gauge;
  level 4 15″ within ±0.15° of it. Ratios 10, 2, 4 in space and variable in time. The 16 gauges no zone scores
  (observation only; mostly US gauges in Hawaii, on the west coast and in Alaska) are refined and read like the
  scored ones (decision T2-12 B; the cost runs of 2026-12-25 stopped them at 1′, `BANK_2M_1M`). The pilot used
  level 2 at 4′ (ratios 5, 4, 4) and refined all 62 gauges alike; at 4′ GeoClaw under-reads the far field ("Pilot
  results"). Topography: Tier 1's 4′ grid (ETOPO 2022 means, as GeoClaw nodes,
  padded by one edge-replicated row/column) under 15″ ETOPO 2022 patches of ±1° around every tide gauge (NOAA
  CoastWatch ERDDAP `ETOPO_2022_v1_15s`, public domain; each patch's request URL and SHA-256 in
  `data/v2/tier2/gauges_fine.json`).
- **Run length.** Long enough for every zone's truth window and the session: the longer of 24 h (the session's
  fixed horizon) and the latest zone's ETA − 30 min + 12 h + 7 min (`catalogue.truth_record`'s window and the
  despiker's samples), plus 15 min, rounded up to 0.1 h, at most 36 h (the store's length).
- **Stations.** All 239 receivers of the Tier-1 store are GeoClaw gauges (every 10 s, then resampled on the
  minute lattice; DARTs also at 15 s). DARTs stay at their positions. Each scored tide gauge is read at the nearest
  15″ node that is ocean-connected within its patch and at least 5 m deep (Tier 1 reads the nearest
  ocean-connected 4′ cell, often kilometres offshore). All 62 gauges place; the largest offset is 3.1 km
  (ioc:zihu); five reef or lagoon gauges sit at 55–140 m (Kwajalein, Malakal, Rarotonga, Lifou, Wake: 15″ ETOPO
  does not resolve their harbours). The 16 unscored gauges are read at their 1′ node: the nearest 1′ cell (the
  mean of the 15″ patch nodes inside it) that is ocean-connected and at least 5 m deep
  (`data/v2/tier2/gauges_1m.json`, stage `topo1m`). Each zone point is its zone's first tide gauge (same place,
  "Zone points") and is read at that gauge's 15″ node (decision T2-7 B). A coarse cell that is dry at a gauge
  (before its region refines) reads as sea level 0, not land.
- **What stays from Tier 1.** The world model on top of the noise-free series (per-episode site term, fixed site
  factors, station discrepancy, real-day noise) is unchanged until the maintainer decides how much of the site term
  the resolved coastal response replaces ("Decisions", T2-2). Truth outcomes per zone are computed from the zone's
  truth gauge as in Tier 1 (`catalogue.truth_record` on the nonlinear series).

## Pilot

Protocol, fixed before any nonlinear run:

- **Cases.** Kuril-Kamchatka (the only zone with a complete Tier-1 season on the box): the first six episodes of
  m2r2 in index order (Mw 8.28, 9.05, 8.00, 7.66, 8.05, 8.94; 6 to 686 units), each with the instantaneous source
  that m2r2's truth used, SWE. Then the timing and dispersion variants: two of them with kinematic timing (pilot
  draw, seed 20261224, published here; not a season seed), an outer-rise case (USGS finite fault of 2007-01-13
  Kuril, Mw 8.1 normal faulting, pinned in `data/v2/m1/prospective/ffm_sources.json`) with SWE and SGN and its 4′
  linear run, and one near-field Kuril-Kamchatka episode with SGN.
- **Read only the source from the season.** The season manifest holds the seed; the pilot reads a seed-free list
  (`episodes` stage: index, catalogue row, Mw, hypocentre) and nothing else of the episode.
- **Measured.** Wall time, the solver's CPU time (getrusage of the child), peak memory; core-hours = wall × threads
  (what a box-hour pays for). At every receiver: peak |η| over 24 h, nonlinear over linear; arrival shift (first
  sample at 5 % of the peak, as the discrepancy model); first-wave peak ratio (arrival to arrival + 40 min); rms of
  the difference over the rms of the linear series. DARTs on the dynamic part (the seafloor offset removed).
- **Production setting.** Six runs at once on one c7i.16xlarge (32 physical cores; hyperthreads gave nothing in
  M2), 5 OpenMP threads each, as a bank would run.
- **Cost projection.** Log-linear interpolation of core-hours in Mw through the measured SWE episodes (constant
  beyond them), applied to m2r2's 2,000 magnitudes: mean core-hours per episode, box-hours and dollars per season
  at $2.86 per box-hour (c7i.16xlarge on demand).
- **Stop rule (from the brief).** Stop before the bank and report if the projection exceeds twice the plan:
  more than 2 core-hours per episode or more than about $600 per season.

## GeoClaw fix

GeoClaw 5.14.0 marks the topography files that the moving seafloor updates (`topo0save` in
`topo_module.f90`) by testing each file against the dtopo's own topography entries. 5.14.0 moved the line that
counts those entries after the new topography ranking but left this loop's bounds as they were, so each file is
tested against the *last original topography file* instead. With one topography file the uplift is applied in
full; with Tier 2's 62 gauge patches it is not. Measured on m2r2 episode 4 (36-s runs, frame 0 written, change of
the cell bathymetry B between t = 0 and 36 s against the dtopo's uplift at the 4′ cell centres):

| Build, topography | Σ\|ΔB\| over Σ\|dz\| | median ΔB/dz where \|dz\| > 5 cm | corr(ΔB, dz) | the sea surface |
|---|---|---|---|---|
| stock 5.14.0, base + 62 patches | 112.1 / 278.1 | 0.000 | 0.335 | best matched by Tier 1's η0 moved 7 cells west and 4 south, scaled 0.365 |
| stock 5.14.0, base only | 277.5 / 277.7 | 1.000 | 1.000 | as η0 (corr 0.996, no shift) |
| fixed, base + 62 patches | 277.9 / 278.1 | 1.000 | 1.000 | as η0 (max ΔB 1.712 m at η0's maximum cell, 1.746 m) |
| Clawpack 5.15.0, base + 62 patches (2026-12-25) | 277.9 / 278.1 | 1.000 | 1.000 | as the fixed build (max ΔB 1.712 m; Σ\|Δη\| 277.1 against 277.3) |

The fix (`data/v2/tier2/geoclaw-5.14.0-topo0save.patch`) loops over the dtopo's entries and ORs over them;
`topo_module.f90` SHA-256 `09e95317…` before, `926a6f22…` after. The pilot's `run` stage hashes the file in
the Clawpack tree the executable was built from (`T2_TREE`, `T2_TREE_BOUSS`) and refuses the unpatched one; each
run's cost.json records both hashes and the executable's. How the wrong marking displaces the uplift was not traced
further. Every run made before the fix (kept on the boxes as `bug_*`) has wrong amplitudes; their timings are kept
as measurements of that build. Upstream fixed the same lines the same way in GeoClaw pull request #742 (merged
2026-10-08), which is in Clawpack 5.15.0 (released 2026-12-13; its GeoClaw commit `8d69d2fa` has the fixed loop).

**Clawpack 5.15.0 (decision T2-6 B, 2026-12-24).** The bank runs 5.15.0 as released: its `topo_module.f90`
(SHA-256 `d2e67977…`) loops over the dtopo's own entries with the same OR as our patch. The `run` stage accepts
only the two builds in `tier2.GEOCLAW_BUILDS` (5.15.0, and 5.14.0 with the patch, which the pilot's figures used)
and refuses stock 5.14.0 by name. 5.15.0's Python data writer imports xarray (and with it pandas) when it reads
the topography list, so the box venv has them (see "Licences and pins"). Rerun of the 36-s uplift check (m2r2
episode 4, level 2 forced everywhere as for the fixed build's row): identical to the patched 5.14.0 to the digits
shown (table above). Rerun of one complete episode (e3, the pilot's 4′ configuration, 36 h, 5 threads, same case
files): the series are bit-identical to the patched 5.14.0 run at all 75 DARTs and 55 tide gauges with a signal
over 5 mm (largest difference 0.0 m). Its cost was 4.06 core-hours (wall 2,925 s, CPU 14,599 s) against 4.34
(3,122 s, 15,587 s), under different loads on the box, so 5.15.0 is not slower on the same arithmetic.

## Pilot results

Measured 2026-12-24 on two c7i.16xlarge (`tsunamisim-v2-compute`, `tsunamisim-v2-season-12`), the fixed GeoClaw
build unless marked. Episodes are m2r2 Kuril-Kamchatka indices 0–5, with an instantaneous source unless marked
kinematic. "4′" is the protocol's configuration (20′, 4′, 1′, 15″). "2′" puts level 2 at 2′ (20′, 2′, 1′, 15″;
`--ratios 10,2,4`). Run directories, `report.json` and `compare.json` files are on the boxes under
`/opt/tsunamisim/t2/repo/runs/v2/tier2/pilot/`. Two checks were added after the protocol: the resolution test,
and reading zone points at the store's cell. Both are described below.

**Cost of the complete 36-h runs**

| Case | Mw | Config | Threads | Wall h | Core-h | CPU share L2 / L3 / L4 % |
|---|---|---|---|---|---|---|
| e3 | 7.66 | 4′ | 5 | 0.87 | 4.34 | 32 / 23 / 43 |
| e2 | 8.00 | 4′ | 5 | 2.82 | 14.08 | 36 / 24 / 39 |
| e4 | 8.05 | 4′ | 5 | 3.18 | 15.89 | 36 / 24 / 39 |
| e0 | 8.28 | 4′ | 5 | 4.62 | 23.10 | 39 / 23 / 37 |
| e5 | 8.94 | 4′ | 5 | 5.05 | 25.25 | 40 / 24 / 36 |
| e1 | 9.05 | 4′ | 5 | 5.10 | 25.51 | 40 / 25 / 35 |
| e0, kinematic | 8.28 | 4′ | 5 | 4.55 | 22.77 | 40 / 23 / 37 |
| e1, kinematic | 9.05 | 4′ | 5 | 5.06 | 25.30 | 40 / 25 / 35 |
| Kuril 2007-01-13 FFM (outer rise) | 8.10 | 4′ | 5 | 2.82 | 14.11 | 36 / 24 / 39 |
| e3 | 7.66 | 2′ | 8 | 3.01 | 24.07 | 80 / 7 / 13 |

These runs were stopped before the end. Each figure is the cost of the part that ran, not of an episode:

- e4 at 2′ reached 17.2 of 36 simulated hours in 3.03 h on 8 threads (24.2 core-h). That is already more than
  e4's complete 4′ run.
- The SGN runs (4 OpenMP threads × 2 MPI ranks, 4′) were stopped at 2.07 h wall, 16.6 core-h each. By then
  Kuril 2007 had reached 7.6 simulated hours and e0 had reached 7.9.
- The stock build's runs cost 4.31 (e3) and 4.35 (e4) core-h. They are smaller because the misapplied uplift
  made smaller waves, which need less refinement.

Peak memory was at most 2.2 GB per run.

**Projection and the stop rule.** The six complete 4′ SWE episodes were projected over m2r2's 2,000 magnitudes
(`tier2.project_cost`). The mean is 11.0 core-hours per episode (median 7.2), which is 687 box-hours or $1,965 per
season at $2.86 per box-hour. The stop rule's limits are 2 core-hours per episode and about $600 per season, so
it fires. The 4′ figure is also a lower bound, because 4′ is not resolved enough (next table). The only complete
2′ episode, e3, cost 5.5 times its 4′ run. If that factor held at every magnitude, the mean would be about 60
core-hours per episode, or about $10,800 per season. That figure is an assumption, not a measurement.

**Resolution: the far-field deficit is numerical** (e3, peak |η| at DARTs, GeoClaw over Tier-1 linear)

| Run | Record | DART peak NL/L median [p10, p90] (n) | Core-h |
|---|---|---|---|
| 4′, adaptive (the protocol), levels 1–2 | 6 h | 0.85 [0.65, 0.94] (44) | 0.21 |
| 4′ forced everywhere, levels 1–2 | 6 h | 0.85 [0.62, 0.94] (44) | 2.48 |
| 2′, adaptive, levels 1–2 | 6 h | 1.02 [0.96, 1.11] (44) | 1.62 |
| 4′, levels 1–4 | 36 h | 0.77 [0.59, 0.93] (64) | 4.34 |
| 2′, levels 1–4 | 36 h | 0.99 [0.82, 1.11] (64) | 24.07 |

Forcing 4′ everywhere changes nothing, so the adaptive refinement's lag is not the cause. Halving the cell
removes the deficit. Tier 1 is a leapfrog scheme on a C grid, which does not dissipate. GeoClaw is a
second-order Godunov scheme with the MC limiter, which damps short waves on the same 4′ grid. In deep water the
two equations agree, so the difference is GeoClaw's error at 4′.

**Comparison at the stations, 36 h** (peak |η| over 24 h, GeoClaw over Tier-1 linear, median [p10, p90])

| Case | DART peak | DART first wave | Tide-gauge peak | Tide-gauge first wave | DART / gauge arrival shift (min, median) |
|---|---|---|---|---|---|
| e3 4′ | 0.77 [0.59, 0.93] | 0.77 | 0.69 [0.13, 1.96] | 1.29 | 0 / +1 |
| e2 4′ | 0.80 [0.43, 0.98] | 0.95 | 0.80 [0.20, 2.12] | 1.38 | 0 / +2 |
| e4 4′ | 0.83 [0.41, 1.00] | 0.97 | 0.71 [0.24, 2.00] | 1.14 | 0 / +2 |
| e0 4′ | 0.89 [0.63, 0.99] | 0.96 | 0.86 [0.27, 2.00] | 1.22 | 0 / +2.5 |
| e5 4′ | 0.67 [0.38, 0.94] | 0.93 | 0.90 [0.43, 1.54] | 1.15 | −1 / +2.5 |
| e1 4′ | 0.65 [0.36, 0.85] | 0.90 | 0.73 [0.34, 1.71] | 1.13 | −1 / +2 |
| Kuril 2007 4′ (outer rise) | 0.42 [0.23, 0.88] | 0.79 | 0.59 [0.16, 1.50] | 1.05 | −5 / 0 |
| e3 2′ | 0.99 [0.82, 1.11] | 1.00 | 1.03 [0.14, 2.32] | 1.89 | +1 / +3 |
| e4 2′ (first 11 h only) | 0.99 [0.58, 1.05] | 1.01 | 1.12 [0.36, 2.56] (25) | 1.43 | 0 / +3 |

- **Tide gauges.** Tier 2 reads them at a 15″ node near the gauge. Tier 1 reads a 4′ cell 5.4 km away at the
  median, 78 m deep. The gauge ratios therefore mix the physics with the change of place, and their spread is
  wide (sd of ln ratio 1.1–3.5 over the complete runs).
- **Kinematic timing**, nonlinear over linear, both kinematic: DART 0.94 [0.66, 0.99] for e0 and 0.68
  [0.45, 0.93] for e1. Instantaneous over instantaneous was 0.89 and 0.65.
- **SGN dispersion**, SGN peak over SWE peak, same 4′ configuration, within the SGN run's 7.6–7.9 h record:
  - Kuril 2007: DART 0.94 [0.82, 1.00] (31), tide gauges 1.14 (4).
  - e0: DART 0.995 [0.90, 1.08] (44), tide gauges 0.91 (7).
- **Zone points** (outcomes for zones whose gauge is not in the store) — open problem:
  - The 36-h 4′ runs read them at the zone's own position, which at 4′ is often land or a few metres deep. The store
    reads the nearest ocean-connected cell, 5.7 km away at the median. Their zone ratios (medians 0.13–0.45) are
    not a valid comparison.
  - Since `zone_read = "cell"` they are read at the store's cell. The 2′ runs then give 0.56 [0.21, 1.02] (45)
    for e3 and 0.72 [0.29, 1.04] (20; first 11 h) for e4.

**What the pilot settles and what it does not**

- *Settles:* the cost exceeds the stop rule by measurement; the 4′ mean alone is 5.5 times the 2 core-hour
  limit. The protocol's 4′ open ocean is too coarse for a truth tier. GeoClaw at 4′ under-reads far-field DART
  peaks by 11–35 % at the median (58 % for the outer-rise source), against an answer it converges to at 2′.
- *Does not settle:* the full cost at 2′ across magnitudes (one complete run); the SGN cost per episode (the
  runs were stopped); how zone-point outcomes should be defined on Tier 2.

The bank, the model-error term and the gate were not started.

## Zone points (decision T2-7 B)

**Every zone point is its zone's first tide gauge.** In the store's receiver list each of the 46 zone points has
the coordinates of its zone's first tide gauge (0 km apart; the same 4′ cell). All 46 zones score that gauge in
all five release seasons (each season's `zones.json`), so no zone point is a truth station in any release season.
T2-7 B (place and refine zone points like tide gauges) is therefore met by reading each zone point at its gauge's
15″ node (`zone_read = "fine"`, the default): no patch, refinement region or cost is added, and the zone point's
series is the gauge's.

**Why zone points came out at 0.56–0.72 of the linear peak** (the pilot's 2′ runs, zone points then read at the
store's 4′ cell). Measured on e3 at 2′, 45 zone points with a signal over 1 cm:

| Measure (zone point, 24 h) | Tier 1 (linear 4′) | Tier 2 (GeoClaw 2′) |
|---|---|---|
| Peak, hours after arrival: median [p10, p90] | 3.5 [0.7, 13.1] | 0.8 |
| rms, 2–12 h after arrival over the first 40 min | 1.45 | 0.53 |

- GeoClaw over Tier 1: the first 40 min after arrival agree (rms ratio 0.91); 2–12 h after arrival GeoClaw keeps
  0.30 of Tier 1's rms.
- The peak ratio is 0.92 where Tier 1's peak falls within 1 h of arrival and 0.50 where it falls later (36 of 45).
- It is not the place or the grid: the ratio's correlation with the 15″ to 4′ depth ratio is 0.14, and GeoClaw
  recorded these points on level 4 (15″) for 71 % of the samples after arrival.
- So the difference is late coastal energy. Tier 1 has no friction, does not dissipate, and reflects at a 10 m
  wall, so energy trapped on the shelf rings for hours and its largest wave often comes late. GeoClaw with
  Manning friction, wetting and drying and a resolved coast lets it decay.
- The 45 scored gauges with a signal in the same run (GeoClaw at the 15″ node against Tier 1 at its 4′ cell) show
  both effects at once. The shallower read point raises the first 40 min (rms ratio 1.41 [0.48, 3.48]); 2–12 h
  after arrival GeoClaw keeps 0.63 [0.23, 1.70] of Tier 1's rms; late over early rms is 1.45 in Tier 1 and 0.61
  in GeoClaw. GeoClaw's peak comes 1.5 h after arrival at the median, Tier 1's 3.5 h. The peak ratio (1.05
  overall) is near 1 because the two effects cancel: 1.61 where Tier 1's peak is within 1 h of arrival (9
  gauges), 0.99 where it is later (36).

**Consequence for the model-error term (T2-2 B).** The nonlinear-over-linear difference at the coast depends on the
time since arrival: at the gauges about 1.4 in rms in the first 40 min and about 0.6 later. A term that only scales amplitudes per
station class would put Tier 1's late peaks into the approximate oracle, and the gate's late p − hit check would
see it. The fit therefore needs a component that depends on time since arrival (decision T2-11).

## The approximate oracle (design; not built)

The Tier-1 oracle is exact for the Tier-1 world: it enumerates the catalogue rows, whose linear series are the
world's noise-free signals, and integrates the site term and the station discrepancy. On Tier 2 the signals are
nonlinear, so every row's prediction carries a model error. The term is built so the oracle version is an input:

- **Form.** The model error enters where the oracle already has slack, as a modification of its world
  parameters, not of its code: for each station class (DART, gauge), the discrepancy class parameters
  (`discrepancy.ClassParams`: mean amplitude `mu_a`, amplitude sds `c0`/`c1`, shift mean and sd `mu_tau`/`s_tau`,
  timing sds `e0`/`e1`, additive residual `kappa0`/`kappa1`) are combined with the fitted model-error parameters
  of the same names: means multiply (amplitude) or add (shift), sds add in quadrature. For zone outcomes the site
  term's log sd (0.38) is combined the same way with the outcome model error (per outcome: H2, Z), with its mean
  shift. Optionally per Mw bin and by distance class (near field: the zone is the source zone).
- **Fit.** On the paired runs (every Tier-2 bank episode is a pair: the row's linear series is in the store), with
  the same fitting code the discrepancy model uses (the linear series as "prediction", the nonlinear one as
  "observation"), cross-validated by episode.
- **Versioned input.** `ModelError` records the oracle version and the discrepancy parameter file (version and
  SHA-256) it combines with; `apply(oracle_params, model_error)` refuses a mismatch. When the oracle moves
  (0.8 to 0.9: the gauge noise model), the model error does not need refitting unless the discrepancy classes
  change; the combination is recomputed and the gate re-run.

## The gate (fixed 2026-12-25, before any Tier-2 gate data)

The maintainer's gate (2026-12-23 and 2026-12-24) needs both a ranking check and a calibration check, and reports
the regret tolerance beside them. `scripts/v2_tier2_gate.py` (`GATE_VERSION = "v2-tier2-gate-0"`) holds the
policies, plays them on Tier 1 (`play-t1`) and runs the power analysis (`power`). It is not run on Tier 2 yet: it
must use V2's fixed oracle (branch `v2-noisefix`), and its Tier-2 half needs the bank.

**Episodes.** The first n episodes in index order of each zone's release season: `m2r2` (Kuril-Kamchatka),
`m3jt1` (Japan Trench), `m3ca1` (Cascadia), `m3al1` (the Aleutians), `m3pc1` (Peru-Chile). The same episodes on both
tiers. Every release-season episode is an interface source from the zone's catalogue (kind `catalogue`), so the
gate is interface-only as T2-3 A asks; the outer-rise stress set (T2-3 C) is reported apart. Seasons are drawn
independently of episode index, so the first n are a random sample.

**Policies (9; at least 8 needed).** V2's references R0 (idle), R1 (always the highest level), R2 (magnitude
rule), R3 (forecast rule); the oracle's Bayes action (`bayes`: the exact oracle on Tier 1, the approximate oracle on
Tier 2); and four variants that spread the field: R2lo and R2hi (R2 with its magnitude tiers read at Mw + 0.3 and
Mw − 0.3), R3nd (R3 forecasting from the seismic source alone, `use_dart = false`), and `bayes15` (the Bayes action
with every level change 15 min late). Replaying R0–R3 and `bayes` on 20 `m2r2` episodes reproduces the release
rows exactly (100 of 100 policy-episodes), and the replayed ρ(R3) is the release value on `m2r2` (0.841) and
`m3jt1` (0.793).

**Check 1, ranking.** ρ(π) = Σ R(π) / Σ R(R0) over all the gate's episodes (five zones together), R the regret
against the oracle's Bayes action as in V2's leaderboard. Pass if Kendall τ-b between the Tier-1 and Tier-2 ρ of
the nine policies is at least 0.7.

**Check 2, calibration.** V2's release-gate calibration checks of the approximate oracle against Tier-2 truth, the
five zones' pairs judged together: the SBC (V2's 13 check minutes; the rule V2 has once its oracle fix lands,
today every judged decile within ±0.03) and late p − hit (0.3 m, 1 m and 3 m at 720, 1,080 and 1,439 min). V2
gives late p − hit no pass/fail criterion, so the gate needs one (decision T2-9).

**Reported beside them (T2-4 A).** The approximate oracle's Bayes action's mean realised cost per episode on Tier 2,
against the exact oracle's on Tier 1 on the same episodes, with one episode-cluster se as the tolerance.

**Power analysis** (`v2_tier2_gate.py power`; Tier-1 rows of the nine policies on `m2r2` and `m3jt1` (2,000
episodes each) and `m3ca1` (1,701 of 2,000). The play stopped there when the box's disk filled: R3's forecast tool
caches one travel-time field per epicentre (about 21 MB) under `raw/ttt_cache/`, 56 GB by then; a later play must
point `TSUNAMISIM_CACHE_DIR` at a directory it clears per season. Three zones are enough to size the gate):

- *Ranking.* Sampling noise alone almost never fails τ ≥ 0.7. Drawing two disjoint samples of k episodes per zone
  from the three zones and ranking each: P(τ ≥ 0.7) is 0.84 at k = 5, 0.93 at 10, 0.98 at 15 and 0.997 at 25
  (5th percentile of τ 0.61, 0.67, 0.72, 0.78); against all episodes instead of a second sample, 0.97 at k = 5.
  The full-season ρ are R0 1, R1 12.9, R2 1.07, R2lo 1.31, R2hi 0.96, R3 0.82, R3nd 0.89, `bayes` 0,
  `bayes15` 0.063; R2, R2hi and R0, and R3 and R3nd, are the close pairs.
- *Calibration.* The episode-cluster se of the release seasons (`docs/v2/oracle.md`, "The release seasons") scaled
  as 1/√episodes, the five zones pooled by inverse variance (`n_needed`):

| Target | Episodes per zone |
|---|---:|
| SBC, V2's rule (every decile within ±0.03): a calibrated oracle passes with probability 0.80 | 146 |
| the same with probability 0.90 | 192 |
| SBC with a cluster-aware rule (pooled 0.3–0.9 gap within 2 se, each decile within 0.03 + 2 se): 80 % power to fail a pooled miss of 0.03 (the tolerance) | 72 |
| the same for a miss of 0.02 (Kuril-Kamchatka's real miss on Tier 1 was −0.022) | 161 |
| late p − hit at 0.3 m, 1,439 min: 80 % power to see a gap of 0.10 per episode at 2 se | 77 |
| the same for 0.15 | 34 |

  Under V2's rule a calibrated oracle passes with probability 0.23 at 50 per zone, 0.44 at 75, 0.61 at 100, 0.81
  at 150, 0.91 at 200 and 0.98 at 300. A cluster-aware rule passes a calibrated oracle with probability about 0.95
  at any size. Judged per zone instead of pooled, 72 and 161 become 288–759 and 646–1,706.
- *Regret tolerance.* The exact oracle's Bayes action's realised cost on Tier 1 is 6.3 per episode with sd 30.7
  over the three zones (`m2r2` 5.0 and 25.0, `m3jt1` 9.9 and 32.3, `m3ca1` 3.7 and 34.3). With n per zone the
  tolerance is about 30.7 / √(5n): 1.6 at n = 75, 1.1 at 160, 0.97 at 200.

**What the gate needed at first: 200 episodes per zone (1,000)** (superseded 2026-12-26: "Amended" below). The
calibration check sets the size; the ranking check needs a tenth of it. 200 per zone is the smallest size that works under either SBC rule: under V2's present rule
a calibrated approximate oracle passes with probability 0.91, and under a cluster-aware rule the check has 88 %
power to fail a Kuril-size miss (0.02). It also sees a late p − hit gap of 0.10 per episode with 99 % power. With
fewer episodes the gate can still run, but with a weaker check: 160 per zone needs the cluster-aware rule (0.84
under V2's rule), and 75 per zone sees only misses of the full tolerance (0.03). The cost of each is in "The 2′
bank".

### Amended 2026-12-26, before any Tier-2 gate result (decision T2-8: $500 for everything)

The maintainer capped the bank at $500, everything included, on spot capacity, at most 75 episodes per zone
(2026-12-25; `docs/v3/PLAN.md`). This replaces the size above; nothing else of the gate changes unless written here.
It is fixed before any Tier-2 gate data exist.

- **Episodes.** The seasons V2's fixed oracle is gated on: the rebuilt `m2r3`, `m3jt2`, `m3ca2`, `m3al2`, `m3pc2`
  (`docs/v2/oracle.md` on `v2-noisefix`, "New seasons, fresh seeds"). They get fresh seeds, and a season's seed fixes
  each episode's real day, origin and scenario, so their earthquakes are not the released seasons'. The bank's
  episodes are therefore known only once those seasons exist (decision T2-13). Tier 1's side of the ranking check is
  the same episodes played on Tier 1 with the fixed oracle.
- **Blocks.** Block b is episodes 5(b − 1) to 5b − 1 in index order of every one of the five seasons: 25 episodes,
  5 per zone. Blocks 1 to 15 (75 per zone) are queued in order; inside a block the largest earthquakes start first.
- **Stop by money only.** No new box is launched once money spent plus money committed (running boxes to their
  fixed maximum life) reaches $480. The gate uses every complete block at that point and nothing else. No result
  of the gate, or of any comparison of Tier 2 with Tier 1, is computed before the bank has stopped.
- **A block counts only when all 25 of its runs are complete** (the run log reaches the run length:
  `tier2.run_complete`). A block missing a run is left out whole, so expensive large earthquakes cannot drop out on
  their own.
- **Calibration rule.** SBC with the cluster-aware rule: the pooled gap over p 0.3–0.9 within 2 episode-cluster se,
  and each judged decile within 0.03 + 2 se (the five zones judged together). Late p − hit at 0.3 m, 1,439 min by
  the rule V2's fix adopts (T2-9 A; today its G3: below +0.25). Ranking: Kendall τ-b ≥ 0.7 over the nine
  policies. Regret tolerance beside them (T2-4 A).
- **What each size can detect** (`v2_tier2_gate.py`'s `sbc_power` on the released seasons' cluster se, scaled as
  1/√episodes; to be recomputed on the rebuilt seasons):

| Episodes per zone | 40 | 50 | 60 | 75 |
|---|---:|---:|---:|---:|
| Pooled SBC gap se | 0.014 | 0.013 | 0.012 | 0.010 |
| A calibrated oracle passes the cluster-aware rule | 0.94 | 0.95 | 0.95 | 0.95 |
| Power to fail a pooled miss of 0.03 (the tolerance) | 0.55 | 0.65 | 0.73 | 0.82 |
| Power to fail a pooled miss of 0.02 | 0.28 | 0.34 | 0.40 | 0.48 |
| Smallest pooled miss failed with 80 % power | 0.040 | 0.036 | 0.033 | 0.029 |
| Late p − hit se (0.3 m, 1,439 min, pooled) | 0.049 | 0.044 | 0.040 | 0.036 |
| Ranking: P(τ ≥ 0.7) from sampling alone | ≥ 0.997 | ≥ 0.997 | ≥ 0.997 | ≥ 0.997 |
| Regret tolerance (one cluster se of the Bayes action's cost) | 2.2 | 1.9 | 1.8 | 1.6 |

  (V2's strict rule, every decile within ±0.03, would pass a calibrated oracle with probability 0.15–0.44 at
  these sizes; it is not the gate's rule. τ: at 25 per zone the split-sample probability was already 0.997.)

### Amendment 2, 2026-12-26, before any Tier-2 gate result

Written before the bank's first episode ran; no Tier-2 gate data exist.

- **Calibration rule: V2's, as V2 fixes it before its final runs** (`docs/v3/PLAN.md`, "Decided 2026-12-26"):
  every judged decile's gap within max(0.03, 3 × its episode-cluster se), the five zones judged together, a decile
  judged when it has at least 200 pairs (as on V2's seismic desk). It replaces the first amendment's cluster-aware
  rule, so that Tier 2 is judged as V2 is. The pooled gap over p 0.3–0.9 with its cluster se is reported beside it,
  not gated. Late p − hit, τ and the regret tolerance are as above.
- **What the rule can detect** (`v2_tier2_gate.py`'s `v2rule_power`, the released seasons' cluster se scaled as
  1/√episodes, deciles treated as independent; to be recomputed on the final seasons at the size reached):

| Episodes per zone | 40 | 50 | 60 | 75 |
|---|---:|---:|---:|---:|
| A calibrated oracle passes | 0.98 | 0.98 | 0.98 | 0.98 |
| Tolerance in the deciles 0.4–0.7 | 0.087–0.093 | 0.078–0.083 | 0.071–0.076 | 0.063–0.068 |
| Power to fail a miss of 0.03 in every decile of p 0.3–0.9 | 0.20 | 0.26 | 0.33 | 0.42 |
| Power to fail a miss of 0.05 there | 0.65 | 0.78 | 0.87 | 0.95 |
| Smallest such miss failed with 80 % power | 0.057 | 0.051 | 0.047 | 0.042 |

  At these sizes the rule is weaker than the first amendment's pooled test (80 % power at a miss of 0.029–0.040),
  because each decile is judged on its own; hence the pooled gap is reported with its se.
- **Labels.** The gate uses the first 75 episodes of each final season as the gauge-only oracle labels them (V2
  labels 500 per season that way first); the labels with the seismic term come later and are not this gate's.
- **The final seasons' episode lists** are pinned by file name and SHA-256 (in the bucket and the private notes, not
  here: they are the unreleased seasons' hidden truths). The runner refuses any other list.
- **Blocks are opened by money only.** A box starts a task only up to the highest open block. A block is opened
  when the projected cost of every open block (from the runs finished so far; before any, from the scheduling
  estimate `est_core_h`) fits under $480 together with what is spent and committed; never on any result. Every box
  has a fixed maximum life, and spent plus every live box to its maximum life at the $1.60 maximum price stays at
  or below $500 whatever happens to the controller.
- **An interrupted run starts again from zero** (a restart from a checkpoint changes the time steps: "Fixes and
  tests on one box"), so no result depends on interruptions.
- At most 25 boxes at once (maintainer), and more than 10 only after the first block has finished cleanly.
- *Added 2026-12-26 20:30 UTC, the bank running, no episode finished:* a box also starts a task only within `window`
  blocks of the lowest unfinished block (`ctl/maxblock`'s `window`, 1 at first, so at most two blocks are open at
  the start), which caps how many episodes run at once. The window is widened only to keep the boxes busy and never
  past the highest block the money opens; no result is read to set it. Packing (threads per box) does not change a
  result.

### Amendment 3, 2026-12-26 evening, before any Tier-2 gate result

Written with the bank running and no episode finished. V2's rule is now written down (`docs/v2/oracle.md`, G2, on
the branch of V2's noise fix): every judged decile within max(0.03, 3 × its cluster se) **per season**, the se from
2,000 seeded episode resamples (as `sbc_cluster`), a decile judged when it has at least 200 pairs. Amendment 2 had its
form and its se but judged the five zones as one table, which V2 does not. So that Tier 2 is judged as V2 is:

- **Tier 2's calibration check is V2's G2 as the maintainer fixes it before V2's final seasons are built**, each
  zone's Tier-2 episodes standing for that zone's season. Today that is: in every zone, every judged decile within
  max(0.03, 3 × cluster se). If V2's pending proposal is adopted instead, it is: the five zones' table within
  max(0.03, 3 × cluster se), and every zone's within max(0.03, 4 × cluster se). Either way the five zones' table
  and the pooled 0.3–0.9 gap with its se are reported. This replaces amendment 2's calibration rule; nothing else
  changes.
- **What each reading can detect** (`v2_tier2_gate.py`'s `v2rule_modes_power`: Monte Carlo, normal decile gaps,
  the released seasons' cluster se scaled as 1/√episodes, deciles independent; per zone / pooled / proposal; to be
  recomputed at the size reached):

| Episodes per zone | 40 | 50 | 60 | 75 |
|---|---|---|---|---|
| A calibrated oracle passes | 0.89 / 0.98 / 0.98 | 0.89 / 0.98 / 0.98 | 0.89 / 0.98 / 0.98 | 0.89 / 0.98 / 0.98 |
| Fails a miss of 0.03 in every decile of p 0.3–0.9, all zones | 0.22 / 0.20 / 0.21 | 0.25 / 0.26 / 0.27 | 0.28 / 0.33 / 0.33 | 0.33 / 0.42 / 0.43 |
| Fails a miss of 0.05 there, all zones | 0.45 / 0.65 / 0.65 | 0.53 / 0.78 / 0.78 | 0.61 / 0.87 / 0.88 | 0.72 / 0.95 / 0.95 |
| Fails a miss of 0.05 there, one zone only | 0.19 / 0.04 / 0.04 | 0.22 / 0.04 / 0.05 | 0.24 / 0.05 / 0.06 | 0.29 / 0.05 / 0.07 |
| Fails a miss of 0.10 there, one zone only | 0.55 / 0.11 / 0.19 | 0.65 / 0.14 / 0.26 | 0.73 / 0.17 / 0.34 | 0.80 / 0.22 / 0.45 |

  Per zone, at these sizes, a calibrated oracle fails about 11 % of the time (V2's five seasons: 10.5–12.7 %), and
  the tolerance in the deciles 0.4–0.7 is 0.10–0.33 by zone. The pooled readings fail it about 2 % of the time and
  see a miss shared by the zones better, but a miss in one zone much worse: the trade V2's proposal describes.

**Which reading applies (recorded 2026-12-28, before any Tier-2 gate result).** The maintainer adopted V2's proposal
on 2026-12-26, before any final season was built or scored (`docs/v2/oracle.md`, "G2, the rule in force",
`v2-sbc-3`). Amendment 3 therefore resolves to its third reading, with no new choice:

- (a) the five zones' Tier-2 episodes joined into one table, with its own episode-cluster bootstrap (2,000 seeded
  episode resamples), have every judged decile within max(0.03, 3 × cluster se); and
- (b) each zone's table has every judged decile within max(0.03, 4 × cluster se).

A decile is judged when it has at least 200 pairs, as in V2; a judged decile without a se fails, as in V2. The
coordinator's note of 2026-12-26 (each decile within max(0.03, 3 × its cluster se), per season) described the rule
before this adoption. The check will use V2's own `sbc` / `sbc-pool` arithmetic (`scripts/v2_season_report.py`), not
a copy. Note: the power model above weights the pooled table by inverse variance. V2's part (a) pools pairs, so the
power figures are approximate.

What the rule can detect at the size the bank reached is below ("The bank's result"). The model and seed are the
same as in the table above, with 200,000 draws.

## The 2′ bank (decision T2-1 C, 2026-12-24)

Only the gate's episodes, one season per zone, at 2′, with the savings that do not touch the scored gauges
(`BANK_2M`, `case --bank`; "What a Tier-2 episode is"):

- level 2 at 2′ (the resolution at which GeoClaw reproduces the 4′ leapfrog at the DARTs, "Pilot results");
- (the cost runs only, `BANK_2M_1M`: the 16 unscored gauges at 1′ in ±0.25° boxes; undone by T2-12 B);
- each episode's own run length (24–36 h) instead of 36 h;
- zone points read at their gauge's node, at no cost (T2-7 B);
- SWE only (T2-10 A);
- AMRClaw built with a longer free list (`tier2.AMR_LFDIM_PATCH`), which the `run` stage requires.

Per episode the bank keeps case.json, the series at every receiver (series.npz, 2–9 MB), the cost and the logs,
no frames. The dtopo is not stored (corrected 2026-12-27; an earlier draft said it was): the `case` stage rebuilds it
from the catalogue row that case.json names, and case.json records its grid shape and largest uplift and subsidence
to check the rebuild against.

### Measured cost (2026-12-25)

Sixteen bank runs (`case --bank`, Clawpack 5.15.0, SWE, 4 OpenMP threads each, eight at a time on one
c7i.16xlarge: Kuril-Kamchatka on `tsunamisim-v2-season-12`, the other zones on `tsunamisim-v2-season-13`). They
span the gate's magnitudes: eight `m2r2` episodes from Mw 7.51 to 9.26, and in each other zone's season one episode
at Mw 7.80 and one at 8.39–8.42. Core-hours are wall time × 4 threads of the run's last attempt. Run directories are
on the boxes under `/opt/tsunamisim/t2/repo/runs/v2/tier2/pilot/b_*` (series, case, cost, run log); the m2r2 runs'
`compare.json` against the Tier-1 store too (the store of the other zones was not on season-13).

| Run | Season, index | Mw | Run length h | Result | Wall h | Core-h |
|---|---|---|---|---|---|---|
| b_i22 | m2r2 22 | 7.51 | 33.6 | complete | 1.95 | 7.80 |
| b_i3 | m2r2 3 | 7.66 | 33.2 | complete | 4.89 | 19.56 |
| b_i30 | m2r2 30 | 7.78 | 32.8 | complete | 9.25 | 37.00 |
| b_ca140 | m3ca1 140 | 7.80 | 27.8 | complete | 2.81 | 11.26 |
| b_al192 | m3al1 192 | 7.80 | 31.4 | complete | 5.35 | 21.41 |
| b_pc5 | m3pc1 5 | 7.80 | 35.0 | complete | 6.44 | 25.76 |
| b_jt115 | m3jt1 115 | 7.80 | 34.2 | complete | 7.17 | 28.67 |
| b_pc188 | m3pc1 188 | 8.41 | 36.0 | complete | 17.79 | 71.14 |
| b_i5 | m2r2 5 | 8.94 | 32.8 | complete | 16.98 | 67.92 |
| b_i65 | m2r2 65 | 9.26 | 32.2 | complete | 16.71 | 66.82 |
| b_i2 | m2r2 2 | 8.00 | 34.1 | stopped at 20.4 h (free list) | 6.23 | 24.90 to the stop |
| b_i0 | m2r2 0 | 8.28 | 32.9 | stopped at 12.7 h (free list) | 2.58 | 10.30 to the stop |
| b_i69 | m2r2 69 | 8.41 | 32.7 | stopped at 17.1 h (free list) | 4.77 | 19.07 to the stop |
| b_al18 | m3al1 18 | 8.39 | 31.1 | stopped at 13.8 h (free list) | 3.64 | 14.55 to the stop |
| b_ca37 | m3ca1 37 | 8.40 | 27.3 | stopped at 15.5 h (free list) | 4.03 | 16.13 to the stop |
| b_jt122 | m3jt1 122 | 8.42 | 34.3 | stopped at 13.9 h (free list) | 3.44 | 13.78 to the stop |

- **Level 2 (2′) is 82–90 % of the CPU.** Cost grows late in a run, as the area above 1 mm spreads: b_pc188
  reached 40 % of its simulated time in about 15 % of its wall time and half of it in about a quarter.
- **Same magnitude, different cost.** The four Mw 7.80 episodes of four zones cost 11.3–28.7 core-hours, and
  Kuril-Kamchatka's 7.66 and 7.78 cost 19.6 and 37.0: the source's place and the ocean area it lights decide as
  much as Mw.
- **Load.** Eight runs of 4 threads fill the 32 cores. Runs that went on after the others ended (b_i30 after its
  restart, b_pc188's last hours, b_i5 and b_i65) ran on a lighter box, so their figures are likely low by an
  amount not measured.
- **The AMRClaw free list (open; fix before the bank).** Six of the nine runs at Mw ≥ 8.0 stopped with "free list
  full with 5000 items": AMRClaw's free-list size `lfdim` in `amr_module.f90` is a compile-time constant, and the
  stop exits with status 0. The `run` stage now compares the run log's last simulated time with the run length
  (`tier2.run_complete`) and fails the run otherwise; `report` and `project` use only complete runs. The fix is a
  build with a larger `lfdim` (an array size; the numerics are unchanged), pinned as a patch with its hashes like
  the 5.14.0 fix. Built 2026-12-26: `lfdim` 200,000 (`data/v2/tier2/amrclaw-5.15.0-lfdim.patch`, hashes in
  `tier2.AMR_LFDIM_PATCH`), with the same gfortran (13.3.0) as the stock build; `run` refuses a tree whose `lfdim`
  is smaller and records the value and the file's hash. Its test (b_i2 and b_i0 again in full, and a same-build
  rerun of b_i22 to compare with the stock build's series) was started 2026-12-26 on one box; no result yet.
- **Restarts (open; fix before the bank).** Ubuntu's unattended upgrades with `needrestart` restarted the runs'
  systemd units, and every run restarted from zero: season-13 at 02:41 (all eight runs, 0.9 h each lost),
  season-12 at 06:12 (four runs, 5.1 h each) and compute at 06:42 (the SGN run, 4.5 h). The table counts only the
  last attempt. A bank box needs the upgrade timers off (or the units excluded from `needrestart`) while it runs.
  The test box of 2026-12-26 runs with `apt-daily`, `apt-daily-upgrade` and `unattended-upgrades` stopped.

**The savings leave the scored stations unchanged** (b_i3 against the pilot's e3 at 2′, the same episode with all
62 gauges at 15″ and 36 h): DART peaks 1.000 [0.999, 1.000] (101), scored gauges 1.001 [0.985, 1.009] (45); CPU
19.4 against 23.5 hours (−17 %, both savings together). The 16 unscored gauges, read at their 1′ node, keep 0.60
[0.28, 0.97] (11) of their 15″ peak (decision T2-12).

**2′ against 4′** (peak |η| over 24 h at the DARTs, and the first wave's peak (arrival to arrival + 40 min),
GeoClaw over Tier-1 linear, median; stopped runs within their record):

| m2r2 episode | Mw | Pilot 4′: peak | first wave | Bank 2′: peak (DARTs) | first wave |
|---|---|---|---|---|---|
| 22 | 7.51 | — | — | 0.90 (18) | 0.90 |
| 3 | 7.66 | 0.77 | 0.77 | 0.99 (64) | 1.00 |
| 30 | 7.78 | — | — | 1.02 (39) | 1.02 |
| 2 | 8.00 | 0.80 | 0.95 | 0.95 (77; first 20 h) | 1.02 |
| 0 | 8.28 | 0.89 | 0.96 | 1.01 (72; first 13 h) | 1.01 |
| 69 | 8.41 | — | — | 0.96 (98; first 17 h) | 0.99 |
| 5 | 8.94 | 0.67 | 0.93 | 0.75 (130) | 0.98 |
| 65 | 9.26 | — | — | 0.95 (130) | 0.99 |

- At 2′ the first wave matches Tier 1 at every magnitude (0.98–1.02 from Mw 7.66 up): the 4′ pilot's far-field
  deficit is gone.
- The 24-h peak still falls short where it comes after the first wave. Splitting the DARTs by whether the 24-h
  peak ratio equals the first-wave ratio: b_i5 (Mw 8.94) 0.97 at the 38 DARTs whose peak is the first wave and
  0.61 at the other 92 (their first wave 0.98); b_i65 0.98 (80) and 0.83 (50). This is the late energy that
  Tier 1 keeps and GeoClaw does not, seen at the coast in "Zone points", here in the open ocean for the largest
  sources. Which of the two is closer to the real ocean was not tested; the model-error term carries it either way
  (T2-11).
- At the scored tide gauges the complete 2′ runs give 0.82–0.98 at the median (sd of ln ratio 1.3–2.5), and the
  zone points, now read at their gauge's 15″ node (T2-7 B), 0.96–1.13 (they gave 0.56 read at the store's cell).

**SGN at 2′** (b_i3 with SGN, `b_i3_sgn2`, 8 OpenMP threads × 4 MPI ranks, which fills the box: every rank runs 8
threads, the server ranks for PETSc's solves; stopped, not complete). In 15.25 h on 32 cores (488 core-hours) it
simulated 37.0 of 119.5 ks (10.3 of 33.2 h), and its rate was falling: 1.13–1.18 simulated ks per wall hour at
the end. A complete episode would cost at least 1,580 core-hours (its average rate so far) and about 2,800 (its
last rate): 80–140 times the SWE run's 19.6. Within the 10.3 h, SGN over SWE: DART peak 0.91 [0.70, 1.03] (76),
first wave 0.905; scored gauges 0.975 [0.76, 1.03] (19), first wave 0.93; no scored gauge changed warning band
(19; SWE peaks 5 cm at the median). An earlier attempt with 1 thread × 16 ranks ran GeoClaw's hyperbolic part on
one core and was stopped.

### Fixes and tests on one box (2026-12-26)

One c7i.16xlarge on demand (season-12), 01:45–15:29 UTC, 13.7 box-hours, $39.26; the upgrade timers stopped, and no
run restarted. A driver ran everything without the laptop and stopped the box.

**The free list.** With `lfdim` 200,000 the two runs that had stopped with "free list full" complete: m2r2
episode 2 (Mw 8.00; stopped at 20.4 h before) to 34.1 h in 54.6 core-hours, and episode 0 (Mw 8.28; stopped at
12.7 h) to 32.9 h in 72.5 core-hours, 8 threads each with the box full. On two runs far from the limit the new
build is bit-identical to the stock build: episodes 22 and 3 again (the cost runs' configuration, 4 threads), every
one of the 239 receivers over the whole record (largest difference 0 m). On episodes 0 and 2, compared row by row
with the gauge files the stopped runs wrote (stock build, 4 threads), the new runs (8 threads) are identical on every
row: all 239 receivers of episode 0 (the stopped run's rows end between 9.5 and 12.7 h) and 212 of episode 2's (rows end
between 16.3 and 20.0 h). On the other 27 receivers of episode 2 the level-2 step times move by about 0.1 s from 19.99 h,
0.44 h before the stopped run's end; values at equal times are identical. That last shift comes from the build or the
thread count; it was not tested further. The differences first reported from the collected series (from 9.6 h and
16.3 h, at most 7.9 mm and 2.5 mm) are explained: a run that stops on an error never writes its buffered gauge rows, and
the collector holds a receiver's last value for 30 s after its last row; every differing sample of episode 0 (77) lies
in that hold, and of episode 2's 519, 104 lie in it and 415 after the 19.99 h shift. The stock build run again on
episode 0 at 8 threads, to 37,800 s (49.7 min with the box shared), equals the lfdim run on every row of every receiver
to 37,700 s (the last step to 37,800 s differs by construction) and the stopped run on every row it wrote.

**Thread packing with the box full** (identical copies started together; box-minutes per copy = the round's wall
time over the number of copies):

| Window | 32 × 1 thread | 16 × 2 | 8 × 4 | 4 × 8 |
|---|---:|---:|---:|---:|
| m2r2 episode 65 (Mw 9.26), 0–2.5 h | 0.99 | 0.95 | 0.98 | 1.02 |
| m2r2 episode 2 (Mw 8.00), 20–20.5 h, restarted from a checkpoint | – | 2.62 | 2.62 | 2.68 |

Throughput hardly depends on the split (within 4 %), so the bank runs 4 threads per episode, and 8 for those it
expects to cost 40 core-hours or more (shorter wall time for the same cost). Every copy's gauge output was
bit-identical across 1, 2, 4 and 8 threads in both windows: the solver's results do not depend on the thread count.

**Hyperthreads** (season-12 again, 20:06–20:27 UTC, the first window, 4 threads per copy): 8 copies (32 threads, one
per core) took 486 s, 16 copies (64 threads, both hyperthreads of every core) 758 s, so the box does 1.28 times the
work with all 64 threads, each run taking 1.56 times as long. The copies' gauge output was identical to the 8-thread
round's and to the first packing round's. This window is the cheapest part of a run (0.7 GB per copy); later, larger
grids may gain less. Boxes launched from now on run 64 threads (`worker --cores 64`), and claim a task only if its
expected wall time × 1.3 fits their remaining life (`HT_WALL`).

**Restarts.** The restarted copies' values equal the continuous run's wherever their output times coincide, but
after a restart the time steps differ (the step sequence restarts from the checkpoint's state), so 71 of 239
gauges have no common output time in the half hour. A restart is therefore not bit-identical to an uninterrupted
run; the bank restarts an interrupted episode from zero.

**Savings that keep the scored stations** (each against a reference run of the same episode under the same load;
the criteria were fixed before any candidate ran: receivers whose reference peak is at least 1 cm; P1 the peak ratio
within 1 % at the 95th percentile and 3 % everywhere; P2 rms(difference) / rms(reference) at most 3 % at the median
and 10 % at the 95th percentile; P3 no scored gauge changes band (0.3 / 1 / 3 m); both episodes must pass):

| Candidate | Episode | P1: p95, max of \|ratio − 1\| | P2: median, p95 | P3 | CPU |
|---|---|---|---|---|---:|
| CFL 0.9 (from 0.75) | 22 | 10.9 %, 13.6 % | 10.3 %, 23.9 % | 0 changes | × 0.89 |
| | 3 | 4.9 %, 18.8 % | 6.3 %, 15.2 % | 0 changes | × 0.87 |
| max1d 120 (from 60) | 22 | 2.6 %, 4.3 % | 5.2 %, 14.1 % | 0 changes | × 0.94 |
| | 3 | 0.3 %, 5.0 % | 2.6 %, 7.1 % | 0 changes | × 0.91 |
| refine level 2 above 2 mm (from 1 mm) | 22 | 100 %, 100 % | 51.7 %, 100 % | 0 changes | × 0.26 |
| | 3 | 43.3 %, 66.4 % | 35.0 %, 85.5 % | 0 changes | × 0.35 |

None passes, so none is used. (max1d only changes how grids are split into patches; that it moves the series by
several per cent was not traced further.)

### The spot bank (2026-12-26)

`scripts/v2_tier2_bank.py` (standard library only, so a fresh box runs it with the system Python) keeps a work queue
in the transfer bucket under the bank's prefix, which the spot boxes' own instance profile may read, write and list
(decision T2-14 B). Nothing in it is deleted. A box claims attempt k of an episode by creating `claim/<task>.a<k>`
only if it is absent (S3's conditional write), so exactly one box wins; it rewrites a heartbeat every 2 minutes; it
gives the attempt back (`rel/…`) on a spot interruption notice, at the end of its life, or when the run fails (twice
and the episode is given up); an attempt whose heartbeat is 15 minutes old is free again (a box that vanished without
notice). Results (`case.json`, `cost.json`, `series.npz` and the logs) are stored with Content-MD5, so S3 refuses a
damaged upload, and only then is `done/<task>` created, with every file's SHA-256. An interrupted episode starts
again from zero.

Each box: one-time spot request, maximum price $1.60/h, the compute AMI, shutdown behaviour terminate, its 200 GB
volume deleted on termination, IMDSv2, tags `tsunamisim-t2-spot-N`. Its user data schedules `shutdown -h +LIFE`
first (the maximum life, whatever else happens), fetches the runtime the queue pins (the solver and its Clawpack
tree, the venv, the topography, the five catalogues, the code at a commit; every archive and the executable checked
against their SHA-256), and starts the worker as a unit whose exit shuts the box down. The worker claims episodes in
the queue's order while cores are free, the episode's block is open, and its expected wall time (from
`est_core_h`, with a margin) fits the box's remaining life; it exits when nothing it may take is left. A control
object can close all claims (the money stop), open the next block, or extend a box's life within the $500 bound. The
logs name tasks, attempts, timings and states only.

**End-to-end test** (four boxes, 22 box-minutes, $0.44; five released-season episodes, one per zone, the first 2 h
of each):

- Box 1 had a 40-minute life: no episode fitted it with the margin, so it shut itself down at once.
- Box 2 fetched and checked the runtime in 11 s and claimed all five. Three finished and were stored. The
  Kuril-Kamchatka episode failed twice within seconds and was given up: its catalogue was a symbolic link in the
  runtime archive (fixed: the five catalogues now ship as files, SHA-256 pinned). A simulated spot notice (a
  control object, handled exactly as IMDS's notice) made the box give back the running Aleutians episode and shut
  down; the instance terminated and its volume was deleted.
- Box 3 claimed the given-back episode as attempt 2, finished and stored it, found nothing left and terminated.
- Box 4 (with the fixed catalogues) ran the Kuril-Kamchatka episode: its series are identical, array for array, to
  the same case run on season-12.
- Every stored file matched the SHA-256 in its done record; no box, volume or spot request was left.

**The bank** (queue `q1`, code 8157eeb0, the five final lists pinned): 375 episodes, the first 75 of each final
season, in 15 blocks of 25 (5 per zone, in list order; within a block the costliest first). Launched 19:44 UTC on
2026-12-26: 10 boxes in us-west-2b, 24 h maximum life each, blocks 1–3 open; by 19:47 all 25 episodes of block 1 and
20 of block 2 were running.

Progress to 2026-12-27 16:45 UTC (costs only; no Tier-2 result has been read):

- 152 episodes done, none failed. Blocks 2 and 3 complete; blocks 4–9 opened one by one, each only when the
  projected cost of every open block fitted under $480 with what was spent.
- One spot interruption (06:10 UTC, the price flat at $1.15): the box gave back an episode 10.4 h in, and another
  box claimed it 4 s later as attempt 2, from zero (about 2.6 box-hours lost).
- Boxes launched from 00:55 UTC run 64 threads. The $500 bound, counting every live box to its maximum life at
  $1.60, holds the bank to about 10 boxes with lives up to 24 h, so the maintainer's 25 were not used.
- A controller fault: from 10:00 to 13:56 UTC the laptop controller replaced exiting boxes with boxes whose lives
  (16–20 h, what the bound left) fitted none of the remaining episodes, so 42 boxes started and exited at once (7.5
  box-hours, $8.84, no work). The money checks held throughout. The controller now launches only when a waiting
  episode fits the new box's life, and stops if a box it launched exits within 20 minutes.
- **Projection after two blocks** (16:42 UTC; spend so far per scheduling-estimate core-hour, the running episodes
  credited as none, half or all done, the $8.84 left out): 10, 12 or 14 blocks under $480, i.e. 50, 60 or 70
  episodes per zone. Every zone is above 40, so the bank continues.

### Projection of the gate bank

`v2_tier2_pilot.py project` on the complete runs: core-hours against Mw from the m2r2 runs (log-linear, constant
outside 7.51–9.26), each other zone scaled by the geometric mean of its own runs over that curve, summed over the
first n episodes of each zone's season. Cross-check by magnitude bin: of the gate's 1,000 episodes 56 % are below
Mw 7.9 (mean of the seven complete runs there: 21.6 core-hours), 38 % are 7.9–8.7 (one complete run, 71.1) and
6 % are 8.7 and above (two, 67.4 on average). Dollars at $2.86 per box-hour on demand (32 cores); spot prices of
c7i.16xlarge in us-west-2 over 2026-12-18 to 25 were $0.97–1.58 per hour (zone means $1.01 in 2b to $1.55 in 2d).

| Method (200 per zone, 1,000 episodes) | Core-h per episode | Box-hours | On demand | Spot |
|---|---|---|---|---|
| `project`: m2r2's curve, other zones scaled (m3jt1 0.77, m3ca1 0.30, m3al1 0.57, m3pc1 0.98) | 25.0 | 780 | $2,230 | $790–1,210 |
| one log-linear fit over the ten complete runs (ln core-h = −4.96 + 1.03 Mw; residual sd 0.48) | 30.6 | 957 | $2,740 | $970–1,480 |
| magnitude bins (56 % at 21.6, 38 % at 71.1, 6 % at 67.4 core-hours) | 43.1 | 1,347 | $3,850 | $1,360–2,090 |

- The three differ in the Mw 7.9–8.7 bin, 38 % of the episodes, with one complete run (b_pc188, 71.1). The curve
  interpolates m2r2's 37 core-hours at Mw 7.78 to 68 at 8.94; the bins use b_pc188. The six stopped runs at Mw
  8.0–8.4, scaled up by b_pc188's cost against simulated time, come to roughly 50–95 core-hours each, which
  supports the bins. All three are likely low by the load effect above.
- Smaller banks, `project` method (the other two are 1.23 and 1.73 times as much): 50 per zone $545, 75 $828,
  100 $1,094, 160 $1,766 on demand.
- On the ten boxes this task may use, the 200-per-zone bank takes 80–135 hours of wall time (3.3–5.6 days).

**The bank was not built.** The projection for 200 per zone is 2.2 to 3.9 times the $1,000 limit, and $1,000 buys
about 50–90 episodes per zone on demand. Decision T2-8.

### What survives V2's gauge-noise change

V2's gauge noise after the origin will be drawn from the oracle's own model, and the five release seasons rebuilt
as new versions. Tier 2 has two kinds of pieces:

- *Unchanged (noise-free physics).* The GeoClaw runs and their series: a run depends on the catalogue row (the
  source), the topography and the receivers, not on the season's noise. The Clawpack 5.15.0 pin and checks, the
  bank configuration, the gauge placement (`gauges_fine.json`, `gauges_1m.json`), the cost measurements and the
  projection method, the zone-point and resolution findings, the gate's design (policies, checks, τ rule), and the
  model-error term's design (it is fitted on noise-free pairs and combined with the oracle as a versioned input).
- *To redo on the new seasons.* The Tier-1 gate rows (`play-t1`: the policies and the oracle read noisy gauge
  records), the power analysis's inputs (episode-cluster se of the calibration checks, the regret sd), and the
  episode lists: if the rebuilt seasons draw the same catalogue rows, the lists and every bank run carry over; if
  not, the bank's episodes are the new seasons' first n. Tier-2 observation files (the nonlinear signal plus the
  world model and noise) were never built, so nothing built from noisy gauge files is lost.

## After the bank: what is computed and how it is read (fixed 2026-12-29, before any of it is computed)

Written with 274 of the bank's 275 runs stored and the last one running. No Tier-2 run has been compared with Tier 1,
no approximate oracle exists, and no Tier-2 observation file or label exists. The order is the coordinator's
(2026-12-29): the twin comparison and the Cascadia check, then the approximate oracle's fit, the Tier-2 observation
files, the labels and the play, then the gate. The bank's rule holds until the bank has stopped: none of these is
computed before.

### The twin comparison (a report, not a gate)

- **Pairs.** Every complete bank run (blocks 1–11: the first 55 episodes of each final season, 275) against its
  Tier-1 twin: the same catalogue row's linear series from the zone's 4′ store (`m3/season/stores/`, SHA-256 checked
  against the catalogue manifest's `greens_sha256`), by `kinematic.station_series` as the season generator calls it
  (instantaneous), at all 239 receivers.
- **Measures.** `tier2.pair_metrics` on 60-s samples over 0–24 h, a pair counted when the linear peak is at least
  1 cm: the first-wave ratio (Tier 2 over Tier 1, peak |η| from the linear arrival to 40 min after), the 24-h peak ratio
  and the arrival shift. DARTs are compared on the dynamic part (Tier 2 minus the run's seafloor uplift at the DART,
  from its dtopo rebuilt from `case.json`; Tier 1 with `dynamic=True`). Each measure is reported **raw and with the
  8-min low-pass** of the G4 diagnosis (FFT, every component under 8 min removed, the mean kept, both series over
  0–24 h), side by side.
- **Groups.** For each receiver kind (DART, gauge, zone point): all pairs; by zone; by Mw (< 7.9, 7.9–8.7, ≥ 8.7);
  by distance from the hypocentre (≤ 1,500 km, > 1,500 km). The group statistic is the median ratio; a group is read
  when it has at least 20 pairs and is reported otherwise.
- **Reading** (the thresholds of the G4 Tier-1 check, `docs/v3/towns.md`): median ≥ 0.90 no loss; 0.80–0.90 possible
  loss; < 0.80 loss; > 1.25 Tier 2 higher.
- **What follows** (as amended below, the same day). A loss on the **filtered first-wave** ratio in any read group, of
  any kind, stops the work: it is reported to the coordinator and the maintainer decides before anything else runs.
  Raw-only losses, possible losses, Tier 2 higher and the 24-h peak ratios are reported and the work goes on. (The
  pilot's coast is a warning: at the scored gauges the complete 2′ runs gave 24-h peak medians of 0.82–0.98 with a
  large spread, from 15″ cells against the store's 4′ cells.)
- **Amended 2026-12-29 (coordinator), before any twin result exists.** Only **DART** groups stop the work: a loss in
  the open ocean means the runner is wrong. A gauge or zone-point group whose filtered first-wave median is below 0.80
  is reported to the coordinator and in the write-up, and the work goes on. The reason: at the coast GeoClaw's 15″
  cells stand against the store's 4′ cells, which can give such a median without any fault (the pilot's 24-h peak
  medians at the scored gauges, 0.82–0.98, were known before this rule), and the approximate oracle fits the
  amplitude difference there.

### The Cascadia check

Neither this page nor `docs/v3/PLAN.md` defines it; this reading was fixed on 2026-12-29. The bank run `b03-m3ca2-010`
completed in 3.6 min with 1 receiver above 1 cm and 17 above 1 mm. Its Tier-1 twin's counts above 1 cm and 1 mm over
24 h are reported, with the ratios at every receiver above 1 cm in either tier.
- Tier 1 has at most 3 receivers above 1 cm: **consistent** (the uplift lies mostly under land or very shallow water).
- Tier 1 has more than 3 receivers above 1 cm where Tier 2 has none: the run is **suspect** and is reported to the
  coordinator; it stays in the bank unless the maintainer decides otherwise.

### The approximate oracle (`v2-tier2-approx-0`)

- **Code.** V2's oracle `v2-oracle-0.9.3` unchanged (`integrated.run_episode`, `v2-noisefix` 9b7d5e9d), gauge-only,
  with the settings of V2's gauge-only relabel. Two inputs change: the discrepancy classes (DART, gauge) and the site
  term's sd. Each input set records the oracle version and the discrepancy file it combines with (`v2-disc-3`, its
  SHA-256); a mismatch is refused.
- **Terms**, fitted on the twin pairs of the training folds (noise-free series, raw, the measures above):
  - *DART* (dynamic part, linear first-wave peak ≥ 1 cm): a0 and s0, the mean and sd of the ln first-wave ratio; a1
    and s1, the same for the ln ratio of the rms over [arrival + 70 min, arrival + 6 h] (the class's t2); m and s, the
    mean and sd of the arrival shift (min). Combined as a factor on the whole perturbed series: mu_a × e^a0,
    mu_a1 × e^a1, c0 → e^a0 √(c0² + mu_a² s0²), c1 → e^a1 √(c1² + mu_a1² s1²), mu_tau + m, s_tau → √(s_tau² + s²).
    The per-block c carries what is a per-station factor in the pairs: an approximation, nearly exact for the first
    wave (one or two blocks).
  - *Gauges and zone points.* Amplitude through the site term, which a zone gauge's record and its zone's outcomes
    share: for each zone-episode with Tier-1 H2 and Z both ≥ 0.1 m (`catalogue.truth_record` on the noise-free zone
    series, the zone's ETA from `catalogue.zone_etas`), u = ½ [ln(H2₂/H2₁) + ln(Z₂/Z₁)]; μ and s its mean and sd.
    Combined: the site term's sd 0.38 → √(0.38² + s²) (its ±8 sd truncation follows), and the gauge class's mean as a
    factor e^μ on the whole perturbed series (mu_a, mu_a1, c0, c1, e0, e1, kappa0 and kappa1 each × e^μ, which is exact).
    The shift from the gauge pairs (linear peak ≥ 1 cm): mu_tau + m, s_tau → √(s_tau² + s²). `coops:9462620` is left
    out (dry in GeoClaw; its linear series is kept in the Tier-2 files).
  - Nothing else changes: no term per zone, per Mw or per distance (55 episodes per zone are too few), and the
    residual and timing terms keep the world's values apart from the gauge factor.
- **Folds.** Fold f is the episodes with index ≡ f (mod 5): 11 per zone, 55 in all. Fold f is labelled with the terms
  fitted on the other four folds (220 episodes), so no episode's label uses its own pair. Five input sets, each pinned
  by SHA-256.
- **A change from the design.** The design above fits the term "with the same fitting code the discrepancy model
  uses" (type-II maximum likelihood with the oracle's filter). At this size that fit would cost tens of box-hours,
  more than the money left, so the term is fitted by the moments above. They fix the same parameters' means and sds
  on the quantities they act on. The residual and timing-shape terms are not refitted, which is a stated limitation.
- The terms are fitted after the twin comparison and before any Tier-2 label exists. They are reported, and they are
  not changed after any gate number is seen.

### The Tier-2 observation files

Built by V2's rebuild job, where the seasons' generator and seeds are (the coordinator's decision of 2026-12-29;
this job never reads a seed). Each episode is generated again with the true row's linear series replaced by its GeoClaw
series on the store's 1-min lattice (sample 0 the seafloor uplift at the receiver, as the store's t = 0; the last
value held past the run's end; `coops:9462620`'s linear series kept). Every random stream is unchanged (site terms,
noise, outages and gaps, the DART emulator, the discrepancy's random variates); the discrepancy's wave-dependent
parts follow the new series. Checks before use: three controls with the linear series put back must reproduce the
original episodes byte for byte; on the Tier-2 files the drawn variates' hashes equal the originals', the file set,
stations, times and gaps are the same, and samples before either wave can arrive are identical.

### The gate's evaluation

- **Episodes.** The 275 (11 complete blocks, 55 per zone; if the last run fails, block 11 is left out whole and the
  gate uses 250, as the bank's rule says). Tier 1: the original episodes with V2's
  `v2-oracle-0.9.3` gauge-only labels. Tier 2: the Tier-2 files with the approximate oracle's labels, scored against
  the Tier-2 truth.
- **Play.** The nine policies on both tiers (`v2_tier2_gate.py`'s play; R from each tier's own oracle's Bayes action,
  as V2's leaderboard).
- **The bars are the ones fixed above**, unchanged:
  - Ranking: Kendall τ-b ≥ 0.7 between the two tiers' ρ of the nine policies.
  - Calibration (amendment 3, its third reading): (a) the five zones' Tier-2 pairs as one table, every judged decile
    within max(0.03, 3 × cluster se); (b) every zone's table within max(0.03, 4 × cluster se); a decile judged at
    ≥ 200 pairs, a judged decile without a se failing; V2's `sbc` / `sbc-pool` arithmetic
    (`scripts/v2_season_report.py`).
  - Late p − hit at 0.3 m, 1,439 min, gauge zones: below +0.25, V2's G3 (T2-9 A), with each zone's Tier-2 episodes
    standing for its season as amendment 3 does for the SBC; the pooled value is reported.
  - Reported beside them: the regret tolerance (T2-4 A), the pooled 0.3–0.9 gap with its se, each zone's table.
- **What a failure means.** The gate passes only if all of the above pass. If any fails, the work stops and goes to
  the coordinator; the maintainer decides. No term is refitted and no episode relabelled after a gate number is seen.
  The failed check stays on record, and V3's known gaps state the result either way.
- **Compute.** Labels and play run on spot boxes with the job's role, inside the $500: five episodes are measured
  first, then the rest is projected, and nothing is launched if spent plus committed plus projected would pass $490.
  The laptop is the fallback, never at the same time as its other jobs. The rebuild job's cost of building the Tier-2 files counts in the
  same $500 ledger (coordinator, 2026-12-29).

**The gate's power at 55 episodes per zone** (`v2_tier2_gate.py`'s functions, the released seasons' cluster se scaled
as 1/√episodes, deciles independent, 200,000 draws for the calibration readings):

| | 55 per zone |
|---|---|
| A calibrated oracle passes the calibration rule (a and b) | 0.976 |
| Fails a miss of 0.03 / 0.05 / 0.10 in every decile of p 0.3–0.9, all zones | 0.30 / 0.83 / 1.00 |
| Fails such a miss in one zone only | 0.03 / 0.06 / 0.30 |
| Smallest miss in every decile, all zones, failed with 80 % power (pooled table) | about 0.049 |
| Pooled 0.3–0.9 gap se (reported) | 0.012 |
| Late p − hit se, pooled; power to see +0.10 at 2 se | 0.042; 0.66 |
| Ranking: P(τ ≥ 0.7) from sampling alone (split samples at 25 per zone) | ≥ 0.997 |
| Regret tolerance (released seasons' sd 30.7) | about 1.9 |

So the gate sees a miscalibration that all zones share once it reaches about 0.05. It will almost never see one
confined to a single zone unless it is about 0.10 or more. The write-up states plainly that a pass at 55 per zone says
little about any single zone (power 0.06 against a miss of 0.05 in one zone).

## The bank's result

### Why the work stopped, and the confirmation it waits on (fixed 2026-12-30, before the confirmation is run)

The bank ended on 2026-12-29 with all 275 runs complete. The twin comparison above read **loss** in one DART group,
the far DARTs (> 1,500 km from the hypocentre): filtered first-wave median **0.692** over 9,849 pairs. The stop rule
(a DART group stops the work) halted the work there, and the result went to the maintainer. A check made after that reading (post hoc) traced it to the
filter: the 8-min FFT low-pass treats the 24-h series as periodic, the far DARTs' Tier-1 series still stand at a median
13 % of their peak at 24 h, and the jump where the series wraps rings at t = 0 above the arrival rule's 5 % of the peak.
In 61 % of the far pairs the filtered Tier-1 "arrival" fell in the first 30 minutes, hours before any wave, and the
first-wave window held that ringing. With the filtered window put at the raw linear arrival instead, the far-DART
median is **0.997** (post hoc).

The maintainer chose to go on (option A, 2026-12-30) once a second filter, independent of the FFT and unable to ring,
confirms that corrected reading. It is fixed here before it is run, and it is run once.

- **The filter.** A finite, zero-phase smoother: Hann weights w_k = ½ (1 + cos(πk / 8)) for k = −8 … 8 minutes (15
  non-zero taps), normalised to sum 1, applied by direct convolution to the 60-s series over 0–24 h, each series
  extended past both ends by its own end value. No FFT and no wrap: a smoothed sample depends only on the samples
  within 8 minutes of it, so a series that is flat before its wave stays flat until 8 minutes before the wave. Its
  gain is 0 at an 8-min period, at most 0.027 (−31 dB) at any shorter period, 0.50 at 16 min, 0.85 at 32 min and 0.96
  at 60 min.
- **The same group and measure as pre-registered.** DART pairs more than 1,500 km from the hypocentre, every bank
  episode against its Tier-1 twin; the dynamic part of both series (each minus its value at the origin); both smoothed
  as above; `tier2.pair_metrics` on the smoothed pair: counted when the smoothed linear peak is at least 1 cm, the
  first-wave ratio the peak |η| of Tier 2 over Tier 1 from the smoothed linear series' arrival (its first sample at
  5 % of its peak) to 40 minutes after. The group statistic is the median, read at ≥ 20 pairs with the readings of the
  twin comparison (≥ 0.90 no loss, 0.80–0.90 possible loss, < 0.80 loss, > 1.25 Tier 2 higher).
- **Agreement** with the post hoc 0.997 needs all three:
  1. the smoother does not ring where the FFT did: fewer than 5 % of the counted far pairs have their smoothed linear
     arrival more than 60 minutes before the raw linear arrival;
  2. the far-DART median reads no loss (≥ 0.90);
  3. it lies within 0.05 of 0.997 (0.947–1.047).
- **What follows.** Agreement: the work goes on to the approximate oracle's fit as planned above. Anything else: the
  work stops and goes to the coordinator. Either way the full twin result is written below; 0.692 stays on record as
  the pre-registered reading that failed and stopped the work, and every corrected reading is labelled post hoc. The
  other groups (all DARTs, by zone, Mw and distance; gauges and zone points) are reported under the smoother too; they
  change nothing.

### The bank (ended 2026-12-29)

- **Runs.** 275 of 275 complete (blocks 1–11, the first 55 episodes of each final season), no failures; one spot
  reclaim was given back and run again. Every stored file matches the SHA-256 in its done record. Run lengths
  26.7–36.0 h. The last box ended at 08:08Z on 2026-12-29; no instance, volume or spot request of the job remains.
- **The series.** 60-s samples from the origin; the last sample is undefined in 18,346 of the 65,725
  receiver-episodes and no interior sample is (the Tier-2 files hold the last defined value). `coops:9462620` reads zero
  over 0–24 h in 274 of 275 runs (its 15″ cell is dry in GeoClaw; its linear series is kept, as fixed above). 911
  other receiver-episodes read zero over 0–24 h, where the wave stays under GeoClaw's 1 mm refinement tolerance.
- **Cost.** The bank $461.57 (spot box time and $0.25 of storage); the zone stores' download about $0.95 (estimated);
  the Tier-2 observation files $2.45 (0.86 box-hours on demand).

### The twin comparison: the pre-registered reading

275 episodes, 65,450 pairs. Medians of Tier 2 over Tier 1; L loss, P possible loss, H Tier 2 higher, blank no loss.
The groups by zone use the season tags. Arrival shift: Tier 2's arrival minus Tier 1's, raw series.

**DARTs (dynamic part)** (pre-registered filter)

| Group | Pairs (filtered first wave) | First wave, raw | First wave, filtered | 24-h peak, raw | 24-h peak, filtered | Arrival shift (min) |
|---|---|---|---|---|---|---|
| all | 13,465 | 0.997 | 0.957 | 0.964 | 0.989 | +0 |
| m2r3 | 2,824 | 1.000 | 0.971 | 0.942 | 0.991 | +0 |
| m3jt2 | 3,370 | 0.998 | 0.944 | 0.955 | 0.984 | +0 |
| m3ca2 | 2,527 | 0.995 | 0.975 | 0.986 | 0.992 | +0 |
| m3al2 | 3,125 | 0.995 | 0.955 | 0.949 | 0.987 | +0 |
| m3pc2 | 1,619 | 1.004 | 0.911 | 0.980 | 0.990 | +1 |
| Mw < 7.9 | 3,738 | 0.986 | 0.976 | 0.968 | 0.988 | +0 |
| Mw 7.9–8.7 | 8,434 | 1.003 | 0.914 | 0.969 | 0.991 | +0 |
| Mw ≥ 8.7 | 1,293 | 0.987 | 0.923 | 0.901 | 0.977 | +0 |
| ≤ 1,500 km | 3,616 | 0.992 | 0.992 | 0.987 | 0.996 | +0 |
| > 1,500 km | 9,849 | 1.000 | 0.692 L | 0.944 | 0.981 | +0 |

**Tide gauges** (pre-registered filter)

| Group | Pairs (filtered first wave) | First wave, raw | First wave, filtered | 24-h peak, raw | 24-h peak, filtered | Arrival shift (min) |
|---|---|---|---|---|---|---|
| all | 12,568 | 1.286 H | 0.315 L | 0.924 | 0.948 | +3 |
| m2r3 | 2,941 | 1.348 H | 0.272 L | 0.914 | 0.942 | +3 |
| m3jt2 | 2,963 | 1.411 H | 0.256 L | 1.006 | 1.026 | +3 |
| m3ca2 | 1,904 | 1.173 | 0.406 L | 0.873 P | 0.886 P | +3 |
| m3al2 | 2,524 | 1.283 H | 0.263 L | 0.868 P | 0.914 | +3 |
| m3pc2 | 2,236 | 1.195 | 0.445 L | 0.940 | 0.964 | +4 |
| Mw < 7.9 | 6,229 | 1.330 H | 0.141 L | 0.865 P | 0.889 P | +3 |
| Mw 7.9–8.7 | 5,729 | 1.259 H | 0.519 L | 0.970 | 0.985 | +3 |
| Mw ≥ 8.7 | 610 | 1.238 | 0.538 L | 0.944 | 0.999 | +3 |
| ≤ 1,500 km | 1,244 | 1.132 | 0.308 L | 0.783 L | 0.778 L | +2 |
| > 1,500 km | 11,324 | 1.302 H | 0.316 L | 0.939 | 0.963 | +3 |

**Zone points** (pre-registered filter)

| Group | Pairs (filtered first wave) | First wave, raw | First wave, filtered | 24-h peak, raw | 24-h peak, filtered | Arrival shift (min) |
|---|---|---|---|---|---|---|
| all | 9,223 | 1.365 H | 0.349 L | 1.008 | 1.044 | +4 |
| m2r3 | 2,201 | 1.407 H | 0.285 L | 0.989 | 1.025 | +3 |
| m3jt2 | 2,210 | 1.454 H | 0.313 L | 1.104 | 1.137 | +4 |
| m3ca2 | 1,303 | 1.272 H | 0.482 L | 0.987 | 1.014 | +4 |
| m3al2 | 1,820 | 1.373 H | 0.285 L | 0.941 | 0.980 | +4 |
| m3pc2 | 1,689 | 1.273 H | 0.447 L | 1.026 | 1.056 | +4 |
| Mw < 7.9 | 4,530 | 1.420 H | 0.153 L | 0.953 | 1.004 | +4 |
| Mw 7.9–8.7 | 4,233 | 1.339 H | 0.554 L | 1.064 | 1.081 | +4 |
| Mw ≥ 8.7 | 460 | 1.282 H | 0.579 L | 0.995 | 1.049 | +3 |
| ≤ 1,500 km | 719 | 1.297 H | 0.346 L | 0.940 | 0.936 | +3 |
| > 1,500 km | 8,504 | 1.371 H | 0.349 L | 1.015 | 1.052 | +4 |

- **The reading.** The far-DART filtered first wave, **0.692, reads loss**: under the amended stop rule this stopped
  the work on 2026-12-29, and it stays on record as the pre-registered reading that failed. Every other DART group and
  measure reads no loss.
- **Reported, not stopping** (the amendment): the filtered first wave reads loss in all 22 gauge and zone-point groups.
  The raw first wave reads Tier 2 higher in most of them (1.13–1.45). The 24-h peak reads loss at the gauges within
  1,500 km (0.78 raw) and possible loss at the m3ca2 and m3al2 gauges and for Mw < 7.9 (0.87 raw). At the coast
  Tier 2's arrival is 2–4 minutes later.

### Post hoc: the filter's edge ringing (2026-12-29, after the reading)

The cause is set out above ("Why the work stopped"). In numbers:

| | Far DARTs | Near DARTs | Gauges | Zone points |
|---|---|---|---|---|
| Pairs (raw first wave counted) | 11,149 | 3,737 | 12,909 | 9,481 |
| Filtered Tier-1 arrival > 60 min before the raw arrival | 6,756 (61 %) | 499 | 9,245 (72 %) | 6,893 (73 %) |
| Filtered first wave where that arrival is early / not early | 0.216 / 0.998 | 0.160 / 0.995 | | |
| Filtered first wave, window at the raw linear arrival (p10–p90) | 0.997 (0.92–1.06) | 0.997 (0.97–1.02) | 1.24 (0.49–2.88) | 1.33 (0.56–3.00) |

The far DARTs' Tier-1 series stand at a median 13 % of their peak at 24 h; the ringing at t = 0 is a median 6.4 % of
the peak in Tier 1 and 1.7 % in Tier 2, against the arrival rule's 5 %.

### The confirmation with the second filter (run once on 2026-12-30, as fixed above in ea9f7020)

The Hann smoother on the same pairs, every pair counted when its smoothed linear peak is at least 1 cm:

| Group | DART pairs | DART first wave | DART 24-h peak | Gauge pairs | Gauge first wave | Gauge 24-h peak | Zone pairs | Zone first wave | Zone 24-h peak |
|---|---|---|---|---|---|---|---|---|---|
| all | 10,045 | 1.002 | 0.999 | 10,315 | 1.155 | 0.936 | 7,418 | 1.215 | 1.045 |
| m2r3 | 1,942 | 1.004 | 1.001 | 2,365 | 1.178 | 0.931 | 1,729 | 1.227 | 1.015 |
| m3jt2 | 2,280 | 1.002 | 0.998 | 2,448 | 1.239 | 1.013 | 1,793 | 1.272 H | 1.135 |
| m3ca2 | 2,103 | 1.000 | 0.997 | 1,611 | 1.085 | 0.864 P | 1,066 | 1.171 | 1.004 |
| m3al2 | 2,520 | 1.001 | 0.998 | 2,049 | 1.136 | 0.903 | 1,417 | 1.203 | 1.018 |
| m3pc2 | 1,200 | 1.000 | 0.996 | 1,842 | 1.105 | 0.947 | 1,413 | 1.174 | 1.032 |
| Mw < 7.9 | 1,785 | 0.999 | 0.999 | 4,441 | 1.157 | 0.822 P | 3,074 | 1.222 | 0.945 |
| Mw 7.9–8.7 | 6,977 | 1.002 | 0.999 | 5,280 | 1.155 | 0.992 | 3,894 | 1.216 | 1.090 |
| Mw ≥ 8.7 | 1,283 | 1.002 | 0.996 | 594 | 1.133 | 1.020 | 450 | 1.169 | 1.079 |
| ≤ 1,500 km | 3,240 | 1.001 | 1.000 | 1,180 | 1.035 | 0.765 L | 687 | 1.155 | 0.911 |
| > 1,500 km | 6,805 | 1.002 | 0.997 | 9,135 | 1.166 | 0.957 | 6,731 | 1.222 | 1.056 |

- **Far DARTs: 1.002 over 6,805 pairs, no loss; no smoothed arrival more than 60 minutes early (0 of 6,805);
  within 0.05 of 0.997. All three agreement conditions hold: the post hoc reading is confirmed and the work goes on
  (option A).** Across all groups the smoothed arrival is early in 0 of 10,045 DART pairs, 5 of 10,555 gauge pairs
  and 4 of 7,504 zone-point pairs.
- The smoother finds no first-wave loss anywhere: DARTs 0.999–1.004, gauges and zone points 1.04–1.27 (Tier 2
  higher at the coast, as the 15″ cells against the store's 4′ cells lead one to expect). Its 24-h peak agrees with the
  raw one: loss at the gauges within 1,500 km (0.765), possible loss at the m3ca2 gauges and for Mw < 7.9.

### The Cascadia check (as fixed above)

`b03-m3ca2-010`: Tier 1 has 1 receiver above 1 cm (5.5 cm) and 52 above 1 mm over 24 h; Tier 2 has the same receiver
above 1 cm (6.3 cm, ratio 1.14) and 18 above 1 mm. At most 3 receivers above 1 cm in Tier 1: **consistent**. The
fewer receivers above 1 mm in Tier 2 are GeoClaw's 1 mm refinement tolerance.

### The approximate oracle's terms: the fit as pre-registered (2026-12-30)

`fit.py` by moments on the twin pairs of all 275 episodes (the folds' terms differ little; each fold's are fitted on
the other four):

| Term | Moments (all 275) | Robust (median, MAD-sd), for comparison only |
|---|---|---|
| DART ln first-wave ratio: a0, s0 | −0.022, 0.146 | −0.003, 0.054 |
| DART ln late-rms ratio (arrival + 70 min to + 6 h): a1, s1 | −0.583, 0.476 | −0.467, 0.383 |
| DART arrival shift (min): m, s | −0.26, 3.46 | 0.0, 1.48 |
| Gauge arrival shift (min): m, s | **+6.56, 51.4** | **+3.0, 4.45** |
| Zone site term u: μ, s | −0.084, 0.772 | −0.056, 0.694 |

How far the two wave models differ, in the terms that moved: GeoClaw's late DART energy is about **56 %** of Tier 1's
(e^a1; with the terms of all 275, the class's late mean mu_a1 0.98 → 0.55 and c1 0.215 → 0.286, e1 and kappa1
about halved), and the site term's
sd grows from **0.38 to 0.86** (s 0.77 added), with the gauge class's amplitude factor e^μ = 0.92. The DART first wave
moves little (e^a0 = 0.98, c0 0.116 → 0.182) and its timing hardly at all (s_tau 0 → 3.3 min).

### The gauge shift term: decision A (post hoc) and its check (fixed 2026-12-30, before the check is run)

The moment fit's gauge shift, m +6.56 and s 51.4 min, would make the gauge class's mu_tau 11.8 and s_tau 53.6. The
class cuts its shift at ±12 min (`tau_cap`), so the oracle's gauge timing would be nearly flat over 0 to +24 min and
would leave out the shifts below 0 that the world (its own shift, 5 ± 4.4 min, plus GeoClaw's) gives about one time
in ten. The shifts' median is +3 min and their robust sd 4.45 min, but 15 % lie more than 3 robust sds out (1st
percentile −51 min, 99th +159 min). The shift is the difference of the two series' arrival picks (first sample at 5 %
of the peak), and a change in a gauge's peak or early wiggles can move a pick by hours; that is an inference from the
distribution, which the check below tests.

**Decision A (coordinator, 2026-12-30): post hoc, chosen after seeing the fit and before any prior, label or gate
number.** The gauge shift term is fitted by median and MAD-sd: m +3.0, s 4.45, so mu_tau 8.0 and s_tau 6.3 (support
−4 to +20 min). Every other term stays exactly as pre-registered by moments, including where moments run wide. The
Tier-2 gate stays as written and is not adjusted for this choice; if it fails, it fails. A holds only if this check
passes; if it fails or is inconclusive, the work stops and the numbers go to the coordinator.

- **Pairs.** The fit's gauge pairs: every bank episode, every gauge but `coops:9462620`, the noise-free series over
  0–24 h, the linear peak at least 1 cm and both picks defined (12,856). *Outliers*: pick shift more than 3 × 4.448 min
  from +3 (≤ −11 or ≥ +17 min); *control*: the rest.
- **A second measure of the shift, without the pick.** Both series smoothed with the Hann smoother fixed above (so
  the sub-8-min content where 15″ and 4′ cells differ most does not drive it). The window: Tier-1 minutes
  [k1 − 20, k1 + 100] (k1 the Tier-1 pick; cut at 0). Tier 2 extended before 0 by its value at 0 and past its end
  by its last value. For each lag L from −120 to +120 min in whole minutes, r(L) = Σ x1(t) x2(t + L) /
  √(Σ x1(t)² Σ x2(t + L)²) over the window; the shift is the L with the largest r. The lag is **usable** when that r
  is at least 0.6 and |L| < 120.
- **Criterion** (the coordinator's): (1) the control agrees: the median of (lag − pick shift) over the control pairs
  with a usable lag is within 2 min of 0; (2) at least 90 % of the outliers with a usable lag have their lag inside
  A's support (−4 to +20 min); (3) the share of outliers with no usable lag is reported, and above one third the check
  is **inconclusive**. A goes on only if (1) and (2) hold and the check is not inconclusive.

**The check's result (run once, 2026-12-30): it fails, and it is inconclusive. A does not go on; the work stopped and
went to the coordinator.**

| | Control (pick shift within 3 robust sds) | Outliers |
|---|---|---|
| Pairs | 10,928 | 1,928 |
| With a usable lag (r ≥ 0.6, \|L\| < 120) | 9,427 | 1,112 (no usable lag: **42 %**, above one third) |
| Median lag − pick shift (min) | **−1.0** (within 2: holds) | +10 |
| Usable lags inside −4 to +20 min | | **289, 26 %** (90 % needed) |
| Lag, 5th / 25th / 50th / 75th / 95th percentile (min) | −5 / −1 / 0 / 2 / 73 | −68 / −1 / +25 / +37 / +83 |
| Median r | 0.84 | 0.64 |

Descriptive, post hoc (no choice follows from it): the outlying pairs are mostly gauges where GeoClaw's wave is much
smaller than Tier 1's (median peak ratio 0.30, against 1.01 in the control), so the two waveforms differ and neither
the pick nor the correlation lag is a clean time shift there. Even in the control the lag agrees with the pick within
2 minutes in only 40 % of the usable pairs (84 % within 10); where r ≥ 0.9 (3,823 control pairs) the lag's median is 0
and 98 % fall inside −4 to +20. Among the 194 outliers with r ≥ 0.9 the lag's median is +6 min, 57 % fall inside
−4 to +20, and 1 % agree with their pick within 2 minutes.

### Decision C: every term as pre-registered (coordinator, 2026-12-30, before any prior or label)

A is withdrawn because its check failed, and every term, the gauge shift included, stays as the moment fit gave it.
The only ground for leaving the pre-registered fit was that the outlying shifts were pick artifacts with small true
shifts; the check did not show that (26 % of usable lags inside the support against the 90 % required, 42 % without a
usable lag), so there is no basis for a narrower term. The outliers are mostly gauges where GeoClaw's wave is much
smaller than Tier 1's (median peak ratio 0.30), which is a real difference between the two wave models. Wide gauge
timing costs the approximate oracle some information; it does not make it falsely sure.

**A risk named before any label.** With s_tau about 50–54 min the gauge class's shift is cut at ±12 min around
round(mu_tau), so the approximate oracle's gauge timing is nearly flat over 0 to +24 min (folds 0 and 2) or −1 to
+23 min (folds 1, 3 and 4). That support leaves out shifts below it, which the world gives roughly 7–9 % of the time
(a rough estimate: the world's own shift, 5 ± 4.4 min, plus GeoClaw's, median +3 min and robust sd 4.45 min, treated
as normal). If the gate fails, this is a candidate cause to report, not a licence to refit. The gate stays as written;
a failure stops the work and goes to the coordinator.

**The five input sets, pinned before any prior is built** (`fit.py` on the twin pairs of the other four folds; base
`v2-disc-3`, SHA-256 `67be74ac…b4eb0`; oracle `v2-oracle-0.9.3`, code e4d2659f):

| Fold (index mod 5) | Discrepancy file version | SHA-256 | Site-term sd | Gauge mu_tau, s_tau (min); support |
|---|---|---|---|---|
| 0 | `v2-disc-3+v2-tier2-approx-0-f0` | `d53aa0c64335050bed931d1dc716c79b2de80626de7e24daaeee7bd04afef7e8` | 0.875 | 11.8, 53.6; 0 to +24 |
| 1 | `v2-disc-3+v2-tier2-approx-0-f1` | `209be995bff2ffa6c3b6bf562dcd1b6667da5b7c027dba25f27dd4376e20cd53` | 0.851 | 11.3, 50.0; −1 to +23 |
| 2 | `v2-disc-3+v2-tier2-approx-0-f2` | `0f818f363542024724c4291b3a9be3268e3b7016474a5e250519ebb07ac57ee8` | 0.862 | 11.8, 53.5; 0 to +24 |
| 3 | `v2-disc-3+v2-tier2-approx-0-f3` | `cbcf45b127d3c4b89b3ec728a788f57b6e7032f904da8e1c508e174ea2b24726` | 0.861 | 11.4, 50.3; −1 to +23 |
| 4 | `v2-disc-3+v2-tier2-approx-0-f4` | `e32e0a2f6efea15a5ef66fdaf0833641037072c388f6ee76ef996a778af01357` | 0.855 | 11.4, 50.5; −1 to +23 |

Each fold's zone prior is built from its own file and site-term sd (`zoneint.build_prior`, M = 32 draws per row and
zone, as V2's), with a publicly derived seed in place of the catalogue's; the oracle's draws are seeded publicly too
(coordinator, 2026-12-30: independent seeds, matched seeds would cost more than the money left). The labels read the
Tier-2 files built with the corrected DART release model (`dartsim-4`), not the first build.

### The labels' run (fixed 2026-12-30, before any prior or label)

- **Code.** Commit e4d2659f for the priors, the labels and the play (`zoneint`, `integrated.run_episode` as V2's
  relabel calls it, `v2_tier2_gate.play_episode`).
- **DART files.** Both tiers' DART files come from `v2-noisefix` 63dbac86. That commit carries d8d1b00a's release
  model (the emulator's own episodes passed to `build_samples`) and the per-row check. Between e4d2659f and 63dbac86
  only three files change: `tsunamisim_core/dart.py` (`build_samples`, run only when a file is made),
  `tsunamisim_v2/dartsim.py` and the season generator. The session and the oracle read each sample's release time
  from the file, and the code that reads it (`data.py`, `dart.residual`, `oracle.py`, `integrated.py`) is the same
  at both commits. So e4d2659f labels and plays the rebuilt files unchanged.
- **Tier 1.** The 104 Tier-1 episodes whose DART files changed (m2r3 19, m3jt2 19, m3ca2 27, m3al2 24, m3pc2 15)
  get new gauge-only `v2-oracle-0.9.3` labels from the rebuild job, which holds the seasons' seeds and priors. The
  other 171 keep their labels. Tier 1 is played, and the gate read, only once all 104 are in (coordinator,
  2026-12-30). The label box plays Tier 2 only.
- **Seeds**, as `int.from_bytes(sha256(tag)[:8], "big") & (2**63 − 1)` on public tags:
  - zone prior: `v2-tier2-approx-0/zone-prior/<season>`, the same for the five folds of a season;
  - oracle draws: `v2-tier2-approx-0/oracle-int/<season>/<index>`.
  No season or catalogue seed is read, printed or stored. Each prior's `meta.json` records its tag.
- **Per episode**, as the season generator's `oracle_tables`, with two inputs changed:
  - the discrepancy file is fold (index mod 5)'s file (its SHA-256 and base checked);
  - the site-term sd is that file's, in the catalogue's `zone_int` meta;
  - the prior is the fold's, checked to carry the same gauge class and sd.
  Each result's meta records the fold, the file's SHA-256 and the code commit.
- **Runtime.** A pinned CPython 3.11.9 with numpy 2.4.6 and scipy 1.17.1 (the versions every local check has run
  on), from the archives in the table below. The box checks the versions before it starts.
- **Box.** One c7a.16xlarge spot box (64 cores, no SMT), with the job's role and the bank's limits (one-time, at most
  $1.60/h, a life timer, volumes deleted with it). It runs 60 workers, the type and worker count of the Tier-1
  relabel whose per-episode times plan the run.
- **Measuring.** One episode per zone, the one whose Tier-1 time is nearest that zone's median. The five run in the
  first wave, which fills all 60 workers (the rest are the longest episodes), so the five are timed under the load
  the rest will run at. Then nothing new starts until the projection is read:
  - the ratio of the five times to their Tier-1 times: the larger of the median ratio and the ratio of the sums;
  - applied to every unlabelled episode's Tier-1 time, longest first onto the least-loaded worker, + 0.75 h;
  - cost at the box's price, and all-in = spent so far + that.
  The run goes on only if all-in stays within $490 and the run ends inside the box's life. A failed measuring
  episode stops the run and is reported.

### The first two label boxes (2026-12-30)

- **spot-80** (c7a.16xlarge, us-west-2b; $1.16) built the 25 priors (90 to 125 s each), then failed at the
  measuring wave: `concurrent.futures`' `max_tasks_per_child` cannot be used with fork. The job now uses
  `multiprocessing.Pool(maxtasksperchild=1)` with fork, tested locally before the next box.
- **spot-81** (c7a.16xlarge, us-west-2b, launched 20:42Z; $3.02) built the priors again by 21:32Z and copied all 150
  prior files to the bucket with their SHA-256. A later box fetches them, checked, instead of rebuilding.
- **Why spot-81 was slow.** Two causes, both seen on the box:
  - *BLAS threads (a bug).* The job set `OMP_NUM_THREADS=1` inside each worker, after the parent had loaded numpy.
    A forked worker keeps the parent's OpenBLAS thread pool, so each of the 60 workers ran 64 BLAS threads. Measured
    on the box: 64 threads in a parent and its forked child without the pin, 1 with it. Load was 104 on 64 cores.
  - *Memory.* The approximate oracle's workers hold more than the Tier-1 relabel's did: 14.6 GB shared plus up to
    3.42 GB private each (median 1.61 GB), against 123 GB. Available memory fell below 2 GB at 22:55Z.
- **The stop.** At 22:55:22Z available memory was 0.75 GB, under the coordinator's 2 GB stop line. The job was
  frozen at 22:56Z, every worker's stage read (py-spy), logs and snapshots copied to the bucket with SHA-256 and
  checked, and the box terminated at 23:00:19Z. No worker was killed and no episode failed.
- **What it measured** (Tier-2 seconds over the same episode's Tier-1 seconds):
  - finished: m3pc2-006, 4,313 s against 3,016 s, so 1.43;
  - unfinished at the freeze (5,042 s each, lower bounds): m2r3-029 2.12 or more, m3ca2-023 1.35, m3al2-022 1.13,
    m3jt2-004 1.11; the five measuring episodes' total over total is 1.35 or more;
  - time to the start of the stage each worker was in, against Tier 1's time to the same stage (37 episodes, an
    estimate, not a bound): median 2.07, quartiles 1.83 and 2.30, range 0.74 to 3.89.
- **Correction.** The coordinator was told, at 3,943 s (22:38Z), that the 2,375 s measuring episode (m2r3-029) was
  already past 1.66 "and the others are no faster". Only the first part was measured, and only for that one
  episode; it was not true across the measuring episodes. m3pc2-006 finished at 22:44Z, at 1.43.
- **Rows or work?** Against Tier 1 at the same stage of the same episodes (37 episodes), the rows entering the stage
  are the same (median 1.00, quartiles 1.00 and 1.09) and the rows kept after it barely more (median 1.08,
  quartiles 1.02 and 1.28). But the stations' time for that stage is a median 2.2 times Tier 1's, and 3.5 times in
  the later stages where the rows are within 10 %. In m3pc2-006's own stage log:
  - the wider site-term sd (0.85 against 0.38) adds work per row: twice the pseudo-rows at 30 min, up to 40 % more
    direct quadrature points later, and nearly three times the widened intervals at the end;
  - but stages with the same work also ran slower: at 15 min, 11 % fewer refined rows in 1.95 times the time; at
    480 min, the same direct points (770 against 771) in 1.46 times the time. That part is the box (the BLAS threads,
    memory), or Tier 1's box being faster. These logs do not split the two.

### The resume box (coordinator, 2026-12-30, after the maintainer raised Tier 2's limit to $530)

- **Budget.** All-in at most $530 (the maintainer, 2026-12-30, was $500), with the last $10 kept in reserve. So the
  run goes on only while its projected all-in at the high end is at most $520. All 275 episodes stay.
- **Box.** One m7a.16xlarge spot box (64 cores of the same AMD EPYC generation as c7a, 256 GB), under the same role,
  at most $1.60/h: spot-82, launched 2026-12-30 23:16Z in us-west-2b with a 29 h life, so the all-in cannot pass
  $525.51 even at $1.60/h. It found one BLAS thread, fetched and checked the 150 prior files and the one label, and
  started the measuring wave on 56 workers at 23:24Z.
- **One BLAS thread.** `scripts/v2_tier2_label.py` (the job, now in the repo) sets the BLAS variables before
  anything loads numpy. The box checks that numpy's OpenBLAS runs one thread before it starts, and every label
  records its worker's count. `tests/test_v2_tier2_label.py` checks the order in the file and the count in a forked
  child of a fresh interpreter.
- **Memory.** The workers are fitted so that 15 % of memory stays free with every worker at spot-81's measured peak
  (3.42 GB private, 14.6 GB shared): 56 on spot-82's 246.4 GB. A new episode starts only while that much stays
  free. The box stops below 2 GB free.
- **Resume.** The priors and every finished label are fetched from the bucket and checked against their SHA-256.
  Each new label is copied to the bucket as it ends, with its SHA-256, and from there to the laptop.
- **Recheck.** m3pc2-006 (labelled on spot-81 with 64 BLAS threads) is labelled again with one thread into
  `labels_recheck/`, and the two SHA-256 are compared. Equal means the pin did not change that label. If they
  differ, it is reported before any gate number is read, and the spot-81 label stays where it is. The priors were
  also built with 64 BLAS threads. They are used as fetched and not rechecked.
- **The measuring wave.** Per season, the episodes nearest the 10th and 90th percentile Tier-1 times as well as the
  pre-registered median one (15, from 1,770 s to 11,820 s). They start first, with the longest of the rest, on every
  worker; workers that free up take the next episodes longest first. The projection is made once five have ended,
  the 2,375 s one (m2r3-029) among them:
  - the ratio is total Tier-2 seconds over total Tier-1 seconds of the measuring episodes, not a mean of ratios. An
    unfinished one counts its elapsed time or the finished ones' ratio times its Tier-1 time, whichever is larger;
  - the high end is the 95th percentile of that ratio over bootstrap resamples of the measuring episodes. It is
    never below the point, nor below any unfinished one's lower bound;
  - each ratio is applied to every unlabelled episode's Tier-1 time: the running ones keep their lanes for what they
    have left, the rest go longest first onto the least-loaded lane, + 0.75 h. That box cost at $1.60/h (the high
    end) is added to the all-in spent before the box.
  The run goes on only if the high end's all-in is at most $520 and it ends at least an hour inside the box's life.
  Otherwise the box saves, stops and is reported. The projection is made again at every later episode's end, with
  every finished episode, and the same rule applies.
- **The measuring wave's own guard.** If no projection has been made 4 h after boot, the box stops: at most $6.51 at
  $1.60/h with storage and its IPv4 address.

### The resume box's run (spot-82, ended 2026-12-31 11:21Z)

- **The decision.** At 00:50Z, 1.4 h into the measuring wave, six measuring episodes had ended, m2r3-029 among them.
  Their ratios were 1.22, 1.40, 1.66, 1.69, 2.11 and 2.18, and nine were still running (lower bounds 0.44 to 1.70).
  Total over total was 1.66 and the high end 1.95. The high end's all-in was $499.52, against the $520 line, and its
  end 13.0 h after boot, against a 29 h life. So the run went on. No later projection stopped it.
- **Labels.** 274 labels were made on the box, plus the one from spot-81, so 275 of 275. None failed. In the bucket:
  275 timing records and 275 labels, each matching its record's SHA-256. No episode is missing or doubled, and every
  episode id matches the plan. The 274 records report one BLAS thread each; spot-81's m3pc2-006 has no count (it ran
  before the pin).
- **The recheck of m3pc2-006** (one BLAS thread on spot-82, against 64 on spot-81). The files are not byte-identical
  (spot-81's is 279,970 bytes, the recheck's 279,962). Every array is identical except `p_se`, which differs in 15 of its 198,306 cells, by
  at most 7.4e-17, where the values are at most 1.2e-16. In `meta_json` only timing fields differ (144 entries, all
  of them `seconds`, a stage's or a station's `s`, `comcat_s`, `stations_s`, or the zone engine's `*_s`). The
  spot-81 label stays in place, as fixed before the run.
- **Ratio, measured.** Over all 275 episodes, timed on spot-82 (274 labels and the recheck), the total is 600.0
  process-hours against Tier 1's 343.1, so 1.75. By season: m2r3 1.67, m3jt2 2.13, m3ca2 1.85, m3al2 1.39,
  m3pc2 1.66. Per episode: median 1.59, quartiles 1.30 and 2.02, 5th and 95th percentiles 1.00 and 3.31, range 0.81
  to 5.85. The measuring wave's 1.66 and high end 1.95 bracket it.
- **Memory.** The planning figure was spot-81's peak of 3.42 GB a worker. A spot-82 worker reached 10.57 GB, three
  times that. Available memory never fell below 98.3 GB (40 % of 246.4 GB), so the 15 % held, through the margin and
  the start rule rather than through the figure.
- **Play and evidence.** Tier 2 was played on the box from 11:20:31Z: 275 rows, one per episode, 55 a season, no
  error. Its evidence files (each season's calibration table, its bins and the late p − hit terms) were uploaded by
  11:21:07Z. They were checked for presence only: no gate number has been read. Tier 1 is played on the laptop once
  all 104 relabelled twins are in.
- **Cost.** spot-82 ran 12.13 h for $17.17. All-in $495.50 by the ledger, with the twins' relabel still at its $5
  cap.
- **The role.** No Tier-2 box remains under `tsunamisim-t2-spot`; the rebuild job's boxes run under their own role.
  The role and its instance profile were deleted on 2026-12-31.

### Tier 1's inputs and the gate's reading (fixed 2027-01-01, before the Tier-1 play and any gate number)

All 104 relabelled twins are in (coordinator, 2027-01-01). Nothing below changes a bar; it records the inputs and the
details the evaluation above leaves to the code.

- **The relabels.** Two deliveries under the bucket's `t1relabel/`: `part65` (65 twins) and `part39` (39; its
  `moved.json` SHA-256 starts `7b3ea49a`). All 208 files (a label and its meta per twin) match their manifests'
  SHA-256, and `part39`'s manifests cover both parts with the same hashes. No twin is in both parts. Together they are
  104 distinct twins (m2r3 19, m3jt2 19, m3ca2 27, m3al2 24, m3pc2 15), and per season exactly the twins that Tier 1's
  manifest marks as not valid for the dartsim-4 files. Every index matches, every label is `v2-oracle-0.9.3` from code
  e4d2659f, and no label's meta holds a seed.
- **Tier 1's other files.** The laptop's unpacked Tier-1 tree is byte-identical to the bucket's `t1.tar` (24,085 of
  24,085 files; the stream's SHA-256 `70f5869a5ca7b90e8d6efb2222bb1f7bcbe9db6413492980afe506e1b69da0c9`). The
  relabels replace the 104 old labels and metas, and each of the 550 files in place is checked against its manifest.
- **How far the relabels move** (checked here against the labels they replace): `p` is identical in 91 of 104. Of the
  13 that differ, one m2r3 twin moves by up to 0.514 (410 cells by more than 0.01), and the other 12 by at most 0.00094.
  The relabelled values are used for all 104.
- **Where Tier 1 is played.** On the laptop, the fallback the evaluation names, because no box is to be launched
  (coordinator, 2027-01-01). The play is the label box's: `v2_tier2_gate.play_episode` at code e4d2659f (the
  laptop's copy matches the pinned archive file for file). The versions are the same as the box's (CPython 3.11.9,
  numpy 2.4.6, scipy 1.17.1), but the platform differs: macOS on arm64 here, Linux on x86_64 for Tier 2. One BLAS
  thread per process, and a travel-time cache per season, cleared after it. Tier 1's evidence files are made as the
  job makes them for a tier it plays. They are context, reported beside the gate and not judged.
- **The readings**, with code e4d2659f's own functions:
  - Ranking: ρ of each of the nine policies over all 275 episodes by `rho_rank`, R0 first, and Kendall τ-b between
    the tiers by `kendall_tau`. Pass at τ-b ≥ 0.7.
  - SBC: `sbc_pool` over the five Tier-2 evidence files, concatenated in the order m2r3, m3jt2, m3ca2, m3al2, m3pc2
    (its bootstrap: 2,000 draws, seed 0). The gate needs both parts: (a) the pooled table within max(0.03, 3 se) and
    (b) each zone's table within max(0.03, 4 se). A decile is judged at 200 pairs or more. The pooled 0.3–0.9 gap and
    its se, and each zone's table, are reported.
  - Late p − hit: `pool_p_hit`'s `gauge_unweighted` at 0.3 m and 1,439 min, the mean per episode with its episode se.
    That is the sum over the zones whose gauge has data, as in V2's G3. Each zone's mean must be below +0.25; the
    pooled mean and se are reported.
  - Regret tolerance (T2-4 A), reported: the Bayes action's mean realised cost C, Tier 2 minus Tier 1 over the same
    275 episodes, against one episode se of Tier 1's (its sd over √275).
  - The gate passes only if τ-b, both SBC parts and late p − hit in every zone pass. A failure stops the work and goes
    to the coordinator, with no refit, no relabel and no rerun with changed settings.

### The gate's result (2027-01-01): it fails, and the work stops

Computed once, as fixed above (commit ba1f1bb9, before the play). **The gate fails.** Ranking passes, and both
calibration checks fail: the SBC in both parts and in every zone, and late p − hit in three of five zones. So the
work has stopped and gone to the coordinator for the maintainer. No term is refitted, no episode relabelled and
nothing rerun.

- **Tier 1's play.** On the laptop: 275 rows, none failed, 91 s on 12 processes. Each tier's Bayes action has regret
  0 on every episode, as a replay should.
- **Inputs.** The Tier-2 rows and evidence files as the label box uploaded them. The evidence covers exactly the
  planned 55 episodes a season, with matching ids and indices. SHA-256 prefixes: `rows_t2.json` `0fb097a03e4a1156`;
  `sbc.json` m2r3 `054c367d5098aef3`, m3jt2 `4e1193306c24df6d`, m3ca2 `1c7f9ec5b6ee4fbf`, m3al2 `2ea1cfde8acf4e6b`,
  m3pc2 `e4bf2d95cdc48b9e`.

| Check (bar) | Result | |
|---|---|---|
| Ranking: Kendall τ-b of the nine policies' ρ, Tier 1 against Tier 2 (≥ 0.7) | 0.889 | pass |
| SBC (a): the five zones' table, each judged decile within max(0.03, 3 se) | 9 of 10 deciles outside | **fail** |
| SBC (b): each zone's table within max(0.03, 4 se) | fails in all five zones | **fail** |
| Late p − hit, 0.3 m, 1,439 min, gauge zones (below +0.25 in each zone) | m2r3 +0.438 ± 0.118, m3jt2 +0.510 ± 0.151, m3ca2 +0.156 ± 0.071, m3al2 +0.216 ± 0.095, m3pc2 +0.482 ± 0.167 | **fail** (3 of 5) |
| Reported: late p − hit pooled | +0.361 ± 0.056 (z 6.4) | |
| Reported: the pooled 0.3–0.9 gap | −0.253 ± 0.017 | |
| Reported: regret tolerance (T2-4 A), Bayes action's mean realised cost | Tier 2 15.56 against Tier 1 4.07: +11.49, against a tolerance of 0.78 | outside |

- **ρ by tier** (Tier 1 / Tier 2): R0 1 / 1, R1 21.58 / 5.53, R2 1.190 / 0.973, R2lo 1.552 / 1.028, R2hi
  0.997 / 0.991, R3 0.806 / 0.947, R3nd 0.880 / 0.964, `bayes` 0 / 0, `bayes15` 0.071 / 0.065.
- **SBC (a), the five zones' table** (493,350 pairs; gap = frequency − mean p, its cluster se, the limit):

| Decile of p | 0–0.1 | 0.1–0.2 | 0.2–0.3 | 0.3–0.4 | 0.4–0.5 | 0.5–0.6 | 0.6–0.7 | 0.7–0.8 | 0.8–0.9 | 0.9–1 |
|---|---|---|---|---|---|---|---|---|---|---|
| Pairs | 398,102 | 31,355 | 16,396 | 10,095 | 7,312 | 5,981 | 5,319 | 4,331 | 4,459 | 10,000 |
| Gap | −0.006 | −0.063 | −0.107 | −0.160 | −0.211 | −0.262 | −0.332 | −0.341 | −0.344 | −0.240 |
| Cluster se | 0.001 | 0.006 | 0.009 | 0.012 | 0.014 | 0.024 | 0.026 | 0.031 | 0.037 | 0.028 |
| Limit | 0.030 | 0.030 | 0.030 | 0.037 | 0.041 | 0.071 | 0.079 | 0.093 | 0.112 | 0.084 |
| | pass | fail | fail | fail | fail | fail | fail | fail | fail | fail |

- **SBC (b), each zone** (98,670 pairs a zone; the deciles that fail; the 0.3–0.9 gap ± se): m2r3 8 deciles
  (0.1–0.2 and 0.3–1), −0.263 ± 0.025; m3jt2 8 (0.2–1), −0.234 ± 0.036; m3ca2 7 (0.1–0.2 and 0.4–1),
  −0.257 ± 0.041; m3al2 9 (0.1–1), −0.284 ± 0.036; m3pc2 5 (0.1–0.3 and 0.6–0.9), −0.203 ± 0.052.
- **What the numbers show.** The failure has one sign throughout. In every judged decile above 0.1, the outcome
  happens less often on Tier 2 than the approximate oracle says, by 0.06 to 0.34, and late p − hit is positive in
  every zone. So the approximate oracle puts too much probability on exceedance in Tier 2's world. This is a
  description, not a diagnosis.
- **Context, not judged** (Tier 1's evidence, fixed above as context; the exact oracle on the same 275 episodes):
  - late p − hit pooled −0.018 ± 0.031; by zone −0.067, +0.119, −0.063, +0.016 and −0.095;
  - the pooled 0.3–0.9 gap −0.026 ± 0.014;
  - SBC (b) passes in all five zones;
  - SBC (a) misses in one decile, 0.4–0.5: −0.079 against a limit of 0.068.
  So on Tier 1 the same episodes come out nearly calibrated. The miss is Tier 2's and the approximate oracle's.
- **Candidate cause, named before any label** ("Decision C"). The gauge class's shift is capped at ±12 min, so its
  support leaves out shifts below it. That is reported here as a candidate, not tested, and it licenses no refit.
  Whether it, the moment fit's amplitude terms, or something else explains a miss of this size and sign would need a
  diagnosis. Whether to run one is the maintainer's decision.
- **Power.** The gate's size is 55 episodes per zone. A pass there would have said little about any single zone:
  power 0.06 against a miss of 0.05 in one zone. This failure is different: the miss is large, in every zone and
  pooled, several se beyond its limits.
- **Cost.** No box and no paid run for this step (the Tier-1 play and the gate ran on the laptop). Tier 2 stands at
  $495.50 of $530, with the twins' relabel still at its $5 cap.

### The maintainer's decision (2027-01-01)

- V3 ships without Tier 2. The failed gate is published as a known limit in V3's docs.
- The cause is looked for without holding up the release.
- The gate result stays on record as it is above. Nothing found later turns it into a pass.

### The diagnosis: hypotheses and predictions (written 2027-01-01, before any diagnostic number)

The diagnosis is read-only: it uses files already on the laptop or in the bucket, with no box, no paid run and no
relabel. Only the gate's own tables above have been seen. Every cut below is new, and its prediction is written before
it is computed. Each hypothesis is judged as ruled out, supported (weakly or strongly) or open.

- **(a) A plain bug or mismatch** between what the approximate oracle reads and what Tier 2's truth is. Checks:
  - the units, sign and datum of the Tier-2 gauge records against the GeoClaw series they were built from;
  - a clock offset, seen as Tier-2 samples before the wave that differ from Tier 1's, or an arrival shifted by a
    constant;
  - the station and zone-point mapping, i.e. whether each zone's truth matches its own receiver's series best;
  - the truth window;
  - Tier 2's `truth.json` against `truth_record` recomputed from the same GeoClaw series;
  - at a gauge zone, the truth's H2 against the observation record the oracle reads at that gauge.

  *Prediction if it is the cause:* discrete mismatches (whole stations, zones or episodes, or a constant offset), with
  the miss concentrated where they occur. The ratio of Tier 2's truth to Tier 1's would then differ from the ratio of
  the series themselves. *If not:* every check agrees to rounding.
  A bug in code that V3's labels or tasks also use would be reported to the coordinator at once.
- **(b) Amplitude.** Tier 2's outcomes at the zones (H2 for 0.3 m, Z for 1 m and 3 m) are lower than Tier 1's by
  more than the fitted gauge factor e^μ with its sd allows. One mechanism is visible in the fit's code before any
  number: it kept a zone-episode only if Tier 2's H2 and Z were both above zero, so zone-episodes where GeoClaw reads
  nothing were left out of μ. That biases μ upward. *Prediction if it is the cause:*
  - among zone-episodes that reach a threshold on Tier 1, fewer reach it on Tier 2 than the fitted term predicts;
  - the fit's filter dropped a material share;
  - the miss is largest where Tier 2 over Tier 1 is lowest (by zone, magnitude and lead time);
  - the miss is already present at the first check minutes, before any gauge data, because the prior carries the
    factor.
- **(c) The ±12-min cap on the gauge timing shift.** *Prediction if it is the cause:*
  - no miss at the check minutes before the zone gauges' first arrivals, and a miss that appears and grows after them;
  - per episode, late p − hit rises with the share of gauge pairs whose Tier-2 shift lies outside the support.
- **(d) The model-error term's spread and its per-block approximation.** *Prediction if it is the cause:* a spread
  that is too narrow makes the posterior overconfident. The miss then grows as data arrive, and in an S shape: events
  more frequent than p at low p, less frequent at high p. An error from the per-block approximation would follow the
  DART data, so it would be larger where DARTs carry the forecast and would appear after DART arrivals.
- **(e) When the miss appears.** The SBC gap by check minute (5 to 720 min), on the Tier-2 labels and truth, with
  Tier 1's gap on the same episodes beside it:
  - a miss already present at 5–15 min points to the prior's level, (a) or (b);
  - a miss that is absent early and grows with arrivals points to the likelihood, (c) or (d).

### The diagnosis's results (2027-01-01, read-only)

**Inputs**, each checked against its pin:
- Tier 2's labels: 275 of 275 match their timing records.
- The Tier-2 season files (`r2.tar`): SHA-256 matches the plan's pin, `f92ac12e…`.
- The catalogues (`cat5u.tar`): `513a4eb1…`.
- The twin series and the fit's inputs already on the laptop.

No box, no paid run and no relabel.

**In short.** The miss is not a plain bug, and it is not in the prior. It appears as Tier-2 data arrive. After that,
the approximate oracle settles on too large an earthquake, and every zone's forecast follows it. The amplitude term
adds a little; the timing cap does not explain it. The root cause inside the likelihood is not yet isolated.

**(a) A bug or mismatch: none found.**
- The fit is reproduced exactly from the series: μ −0.0842, s 0.7717, n 1,333, as in `terms.json`.
- At each zone's truth gauge, the record the oracle reads agrees with the truth on both tiers. For zones with
  Z ≥ 0.3 m, the record's peak over Z has a median of 1.092 on Tier 2 (q10 0.95, q90 1.79, 1,749 zones) and 1.111 on
  Tier 1 (q10 0.96, q90 1.70, 1,629 zones). So there is no unit, sign, datum or mapping error between truth and
  evidence.
- Tier 2's truth follows its series. Tier 2 over Tier 1 in `truth.json` correlates 0.89 (ln H2) with Tier 2 over Tier 1
  in the noise-free series. The median difference is −0.05 for H2 and −0.09 for Z, and the spread comes from the
  world's wave-dependent model error (its block timing follows the new arrivals: T changed at 19,977 of 23,413
  stations). A mapping error would break that correlation.
- One zone-episode of 12,650 has a Tier-2 H2 of zero where its series reaches 5 cm.
- The build's own checks, summed over the 275 episodes:
  - no gauge differs before the wave, and gauge masks, noise models and discrepancy variates are all the same;
  - 94 of 6,401 DART files differ before the wave. 79 of them differ only in release timing; 15 (in 14 episodes)
    differ in value. These 15 are not examined further: too few to explain a miss in every zone.
- So nothing points to a bug in code that V3's labels or tasks use. Tier 1's exact oracle on the same episodes is
  nearly calibrated (the gate's context above).

**(e) When the miss appears: after data, not in the prior.** The calibration gap over p 0.3–0.9, all thresholds
pooled, by check minute (Tier 2 / Tier 1):

| Minute | 5 | 10 | 15 | 20 | 30 | 45 | 60 | 120 | 360 | 720 | 1,439 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Tier 2 | +0.038 | −0.025 | −0.089 | −0.193 | −0.235 | −0.312 | −0.307 | −0.303 | −0.306 | −0.344 | −0.336 |
| Tier 1 | +0.001 | −0.055 | −0.075 | −0.054 | −0.029 | −0.017 | −0.010 | −0.018 | −0.006 | −0.006 | +0.002 |

- The summed excess of p over hits per episode grows from +1.7 at 5 min (Tier 1 +1.1; unscored zones count in both)
  to +7.2 at 45–60 min (Tier 1 about 0), and is still +1.5 at 1,439 min.
- The excess is there in zones long before their own gauge's wave arrives. At more than 60 min before the zone's
  ETA, p − hit at 0.3 m is +0.056 per zone on Tier 2 against +0.003 on Tier 1.
- So the miss comes from how the source is inferred, not from a zone's own record.

**Source inference (a cut added during the diagnosis, not written beforehand).** The labels record the posterior's
top catalogue row by minute. The oracle prunes rows at 50 nats, so by 240 min one row carries the posterior on both
tiers.

| Minute | 20 | 30 | 45 | 60 | 120 | 360 | 720 | 1,439 |
|---|---|---|---|---|---|---|---|---|
| Top row is the true row, Tier 1 | 0.53 | 0.74 | 0.88 | 0.91 | 0.97 | 1.00 | 1.00 | 1.00 |
| Top row is the true row, Tier 2 | 0.38 | 0.55 | 0.51 | 0.51 | 0.49 | 0.40 | 0.35 | 0.34 |
| Tier 2: mean Mw of the top row − true Mw | +0.05 | +0.06 | — | +0.11 | +0.11 | +0.11 | +0.11 | +0.10 |
| Tier 2: share of wrong top rows that are larger | 0.56 | 0.62 | — | 0.82 | 0.87 | 0.86 | 0.83 | 0.78 |

- On Tier 1 the source is found and kept. On Tier 2 the share of episodes with the right top row peaks near 30 min
  and then falls as more data arrive.
- 171 of 275 episodes have the true row on top at some minute and then lose it. The losses fall at 20 to 1,439 min,
  most often at 45 min.
- The wrong rows are mostly larger, by +0.16 to +0.23 Mw on average from 60 min on, and lie a median 28–35 km away.
- At the stage where the true row is lost, DARTs make up 33 % of the stations the stage adds, against 23 % over all
  stages. That is weak evidence that DART data take part; gauges are involved too.

**(b) Amplitude: a small part, supported weakly.**
- The fit's filter dropped 14 of 1,347 zone-episodes (1 %), so the truncation seen in its code is negligible.
- The fitted u is left-skewed (skewness −0.68). The normal with the same moments puts too much weight on large
  factors: q99 1.71 against 1.29 empirical, and a mean factor of 1.24 against 1.19.
- Given Tier 1's truth, the fitted term predicts Tier 2's hits 5–10 % too often:

  | Threshold | Tier 1 hits | Tier 2 hits | Predicted by the term |
  |---|---|---|---|
  | 0.3 m | 1,128 | 1,359 | 1,429 |
  | 1 m | 391 | 487 | 541 |
  | 3 m | 70 | 120 | 127 |

  By zone, the overprediction is largest in m2r3 and m3pc2, and by lead time at 1–3 h.
- That is far smaller than the gate's miss, and a prior-level error would have shown at 5 min, where the gap is
  +0.04.

**(c) The ±12-min cap: not the main cause.**
- Per episode, the expected share of gauge pairs whose shift lies outside the support has a median of 0.19 (q10 0.15,
  q90 0.31). That is more than the 7–9 % estimated before the labels.
- Its rank correlation with the episode's late p − hit excess (Tier 2 − Tier 1) is −0.11: episodes with more
  out-of-support shifts have less excess, not more.
- With a wrong top row at 1,439 min it is +0.12, and with the top row's Mw error also +0.12. So it is at most a weak
  contributor to the source error, and not the cause of the calibration miss.

**(d) The model-error term: the leading candidate, supported.**
- The likelihood over source rows is far more confident than Tier 2's data justify. It prunes to one row by 240 min,
  and that row is wrong in 60–66 % of episodes and is biased large.
- That is what a model-error term too narrow for the real GeoClaw-against-linear differences would do. The fit changed
  only the amplitude and arrival terms; the residual and timing-shape terms keep Tier 1's values (the limitation
  stated in "The approximate oracle").
- The reliability is one-sided, not S-shaped. This was visible in the gate's table before the prediction was written.
  So the error is a bias toward larger sources rather than a symmetric overconfidence.
- The per-block approximation cannot be separated from the rest with these files.
- The variational zone draws' known bias (V2: about +0.16 late at 0.3 m with a site sd of 0.38) may grow with Tier 2's
  site sd of 0.85–0.88. That was not tested, and the Monte Carlo se of p is the same on both tiers (median 0.031 in
  the band).

**What a fix would need** (estimates, not measured):
1. *Find which data pull the source up.* Recompute, on the laptop, each station's log-likelihood for the true row
   against the chosen row, in about ten Tier-2 episodes, with the oracle's own code. About a day's work; $0.
2. *Refit the model-error terms the design named.* That is the residual and timing shape, by type-II maximum
   likelihood with the oracle's filter; or a likelihood tempering fixed on held-out folds. Also replace the normal
   amplitude factor with the empirical distribution.
   - The design put the maximum-likelihood fit at tens of box-hours: about $20–60 on spot.
   - A relabel of the 275 costs about $18–25, from spot-82's measured 12.1 h for $17 at ratio 1.75.
   - Then a new gate, pre-registered before it is read. This gate's failure stays on record.
3. *Total:* about 3–5 working days and $40–90. Tier 2 has $34.50 left under its $530, so a fix needs the maintainer's
   approval.

## Licences and pins

| Item | Licence | Pin |
|---|---|---|
| Clawpack 5.15.0 (GeoClaw, AMRClaw, Riemann, ClawUtil): the bank's solver | BSD-3-Clause | release tarball SHA-256 `2e5badab…`, 10,675,290 bytes (`tier2.GEOCLAW`); `topo_module.f90` `d2e67977…` (`tier2.GEOCLAW_BUILDS`) |
| Clawpack 5.14.0: the pilot's solver | BSD-3-Clause | release tarball SHA-256 `ecf9297c…` (`tier2.GEOCLAW_514`) |
| xarray 2026.12.0, pandas 3.1.2, python-dateutil 4.0.0, tzdata 2026.6 (Python packages 5.15.0's data writer imports; box venv only) | Apache-2.0; BSD-3-Clause; BSD-3-Clause; Apache-2.0 | PyPI wheel names and SHA-256 in `tier2.GEOCLAW_PY_DEPS` |
| Our fix to GeoClaw's `topo_module.f90` | BSD-3-Clause (as GeoClaw) | `data/v2/tier2/geoclaw-5.14.0-topo0save.patch`; file hashes before and after in `tier2.GEOCLAW_PATCH` |
| Our change to AMRClaw 5.15.0's `amr_module.f90` (free list `lfdim` 5,000 to 200,000) | BSD-3-Clause (as AMRClaw) | `data/v2/tier2/amrclaw-5.15.0-lfdim.patch`; file hashes before and after in `tier2.AMR_LFDIM_PATCH` |
| libgfortran5 and libgomp1 14.2.0-4ubuntu2~24.04.2 (Ubuntu packages; the solver links them at run time; copied into the spot boxes' runtime archive, which stays in the private bucket) | GPL-3.0 with the GCC Runtime Library Exception | the archive's SHA-256 in the queue's `tasks.json` |
| PETSc 3.24.6 (with MPICH 4.3.2, downloaded by its configure) | BSD-2-Clause; MPICH permissive | release tarball SHA-256 `d6ad1465…` (`tier2.PETSC`) |
| CPython 3.11.9, python-build-standalone 20240726 `install_only` build for x86_64 Linux (the Tier-2 labels' box only; in the private bucket) | PSF-2.0 (CPython); the build's bundled libraries under their own licences, listed in the archive | `cpython-3.11.9+20240726-x86_64-unknown-linux-gnu-install_only.tar.gz` SHA-256 `f6e955dc9ddfcad74e77abe6f439dac48ebca14b101ed7c85a5bf3206ed2c53d`, as the release's SHA256SUMS |
| numpy 2.4.6 and scipy 1.17.1, cp311 manylinux_2_28 x86_64 wheels (the same box) | BSD-3-Clause; the wheels bundle OpenBLAS (BSD-3-Clause) and libgfortran (GPL-3.0 with the GCC Runtime Library Exception) | SHA-256 `89cd4683…86e93` and `43af8d1f…92de4`, as PyPI lists them |
| py-spy 0.4.1, manylinux x86_64 wheel (run once on spot-81 to read the frozen workers' stages; not part of any result) | MIT | `py_spy-0.4.1-py2.py3-none-manylinux_2_5_x86_64.manylinux1_x86_64.whl` SHA-256 `6a80ec05eb8a6883863a367c6a4d4f2d57de68466f7956b6367d4edd5c61bb29`, as PyPI lists it |
| ETOPO 2022 15″ patches | public domain (NOAA NCEI, doi:10.25921/fd45-gt74) | per patch in `data/v2/tier2/gauges_fine.json` |
| USGS finite-fault models | public domain | existing pins (`data/v2/m1/prospective/ffm_sources.json`) |

Clawpack and PETSc run as separate programs; nothing of them is vendored. The Python packages run only in the box's
own venv, through Clawpack's writer.

## Decisions

**Decided 2026-12-24** (the maintainer, on the pilot's results; `docs/v3/PLAN.md`, "Decided 2026-12-24"):

- **T2-1 C.** Only the gate's episodes, one season per zone, at 2′, with the savings that do not touch scored
  gauges; measure the cost before the bank grows; build it if the projection is at most $1,000 (about 350
  box-hours), else report.
- **T2-2 B.** Refit the site term from the paired runs, as what remains after the resolved coastal response.
- **T2-3 A for the gate, C as a report.** Interface sources only in the gate; an outer-rise stress set on Tier 2
  reported apart.
- **T2-4 A.** Regret tolerance: one episode-cluster se of the exact oracle's Tier-1 regret, reported beside the gate.
- **T2-5 B.** SGN for near-field and outer-rise episodes only.
- **T2-6 B.** Clawpack 5.15.0 (done: "GeoClaw fix").
- **T2-7 B.** Zone points placed and refined like tide gauges (done: "Zone points").
- The gate needs both Kendall τ ≥ 0.7 over at least 8 policies and the approximate oracle passing V2's
  release-gate calibration checks; it runs only on V2's fixed oracle (branch `v2-noisefix`).
- Flow depth on land moves to V3.1 (`docs/v3/flowdepth.md`); no flow-depth work in V3.

**Decided 2026-12-25** (the maintainer; `docs/v3/PLAN.md`, "V2 Tier 2 bank"):

- **T2-8: at most $500, everything included**, on spot capacity, in blocks balanced over the five zones, up to 75
  per zone; the size and the calibration rule fixed again before any gate result ("The gate", "Amended").
- **T2-9 A.** V2's rules as its fix sets them (late p − hit: the fix's rule); SBC by the cluster-aware rule as the
  amendment fixes it.
- **T2-10 A.** No dispersion runs; the partial SGN run's effect is stated as a limitation.
- **T2-11 A.** The model-error term's amplitude factor per station class and time since arrival (early, late).
- **T2-12 B.** The unscored gauges refined and read at 15″ like the scored ones.

The options as they were put (2026-12-25):

- **T2-8. The gate bank's size and cost.** The 200-per-zone bank projects to $2,230–3,850 on demand, above the
  $1,000 limit (T2-1 C), so it was not built. Whatever the choice, two fixes come first: the AMRClaw free list and
  the upgrade timers ("Measured cost"). A: build the 200 per zone as pre-registered, on spot capacity provided by
  the maintainer ($790–2,090 at last week's spot prices; GeoClaw's checkpoints bound what an interruption loses)
  or on demand. B: build what $1,000 buys on demand (about 50–90 per zone) and judge calibration with the
  cluster-aware SBC rule; at that size it has 80 % power only against a miss of the full tolerance (0.03), and V2's
  present rule would pass a calibrated oracle with probability 0.23–0.55. C: first cut the cost per episode by refining
  level 2 at a tolerance above 1 mm away from the scored stations, accepted only if paired runs against `BANK_2M`
  leave DART and scored-gauge peaks within 1 %; about 20 box-hours to test, savings unknown. Recommendation: A on
  spot. It keeps the pre-registered gate and its power; spot changes only the price.
- **T2-9. The gate's calibration criteria.** V2 gives late p − hit no pass/fail rule, and its SBC rule may change
  with the oracle fix. A: take V2's rules as the fix sets them, and for late p − hit the rule the fix adopts.
  B: fix them here now: the cluster-aware SBC rule ("The gate") and late p − hit within 2 se of 0 at 0.3 m and 1 m,
  1,439 min. C: as B, but late p − hit judged against the exact oracle's on Tier 1 for the same episodes (Tier 2
  adds no gap). Recommendation: A, with C if V2's fix leaves a late gap on Tier 1.
- **T2-10. SGN's scope.** T2-5 B puts SGN on near-field and outer-rise episodes. Every gate episode is near-field
  for its own zone's gauges, and at 2′ SGN costs 80–140 times SWE (1,600–2,800 core-hours an episode), so T2-5 B
  over the gate bank would cost $140,000–250,000. A: SWE everywhere in V2's Tier 2, and state the measured effect
  (one Mw 7.66 episode: DART peaks −9 %, scored gauges −2.5 %, no band change) as a limitation. B: SWE for the gate
  bank; SGN on a small paired sample (four near-field episodes and four outer-rise sources, the first 12 h,
  an estimated 600–1,000 core-hours each: $430–720 on demand), which fits dispersion as a factor of the model-error term
  and is the outer-rise stress set (T2-3 C). C: SGN on every near-field episode as T2-5 B says (not affordable).
  Recommendation: B.
- **T2-11. The model-error term's time dependence.** The nonlinear-over-linear ratio at the coast falls from about
  1.4 in the first 40 min to about 0.6 later ("Zone points"), and at the DARTs of the largest sources the
  24-h peak after the first wave is 0.61–0.83 of Tier 1's ("Measured cost"). A: an amplitude factor per station class and time
  since arrival (early, late), fitted as T2-2 B. B: per class only (the design as written). C: a factor that
  is a smooth function of time since arrival. Recommendation: A (the smallest form that carries the measured
  difference).
- **T2-12. The unscored gauges at 1′.** Agents observe these 16 gauges; at their 1′ node they keep 0.60 of the
  15″ peak. A: keep 1′ as decided (their Tier-2 observations then carry a resolution error the scored gauges do
  not). B: return them to 15″ in ±0.75° and ±0.15° boxes (less than the 17 % both savings save together).
  C: keep 1′ and scale their series by a per-gauge factor fitted on paired runs. Recommendation: B (what agents
  observe stays as realistic as what is scored, for a few per cent).

**Decided 2026-12-26** (the maintainer):

- **T2-13 A.** The bank runs the first 75 episodes of each of the five final seasons, from seed-free lists V2's work
  wrote to the bucket, each pinned by name and SHA-256 (not in this repository: they are hidden truths).
- **T2-14 B.** A separate instance profile, `tsunamisim-t2-spot`, for the spot boxes only: get and put on the bank's
  prefix of the transfer bucket, list on that prefix, and the SSM core policy. To be deleted when the bank is done.
- Up to 25 spot boxes at once; the money limits unchanged ($480 to stop launching, $500 at most).

The options as they were put (2026-12-26):

- **T2-13. Which earthquakes the bank runs.** The rebuilt seasons have fresh seeds, so their episodes are new
  earthquakes, known only once each season is generated. A: wait for the five rebuilt seasons and run their first
  episodes (the amendment as written; V2's work exports seed-free episode lists: index, catalogue row, Mw,
  hypocentre). B: gate on the released seasons' earthquakes, with their gauge files rebuilt under the fixed noise
  model under the released seeds (their truths are public, which does not matter to reference policies, but this
  needs V2's generator run for the Tier-2 gate alone). Recommendation: A.
- **T2-14. Box access to the bucket.** The boxes' role (the SSM quick-setup role) has no S3 permission and the bucket
  has no policy, so a box can upload only through presigned URLs, which expire with the laptop's sign-in (a few
  hours). The bank cannot then run on its own as T2-8 requires. A: the maintainer adds a narrow policy to the role
  (put and get on the bucket's `tier2/bank1/` prefix, list on that prefix). B: a separate instance profile with
  that policy for the spot boxes only. C: no change; the bank runs only while the laptop's sign-in lasts, with
  boxes keeping results on disk until fetched. Recommendation: B (nothing else gains access).
