# V2 Tier 2: nonlinear truth with an approximate oracle (M4)

PLAN M4: the truth comes from a nonlinear, GeoClaw-class solver on nested grids down to the scored gauges, and the
reference is an approximate oracle (the Tier-1 linear posterior with a model-error term calibrated on paired linear
and nonlinear runs). Decision 9 moved the nested gauge grids here from M1. Flow depth on land
(`docs/v3/flowdepth.md`), which was to reuse these runs with town grids added, moved to V3.1 (2026-12-24), and
the behaviour track it fed is dropped from V3; in V3 the runs serve only this gate.

| Item | State (2026-12-26) |
|---|---|
| Code | `src/tsunamisim_v2/tier2.py` (numpy only: source as dtopo, topo readers and writers, gauge placement, gauge reading, pairing metrics, cost projection); `scripts/v2_tier2_pilot.py` (the runs' stages); `scripts/v2_tier2_gate.py` (the gate's policies, their Tier-1 rows, the power analysis); `tests/test_v2_tier2.py` |
| Solver | Clawpack 5.15.0 (GeoClaw, BSD-3-Clause), which has the moving-seafloor fix upstream (decision T2-6 B; "GeoClaw fix"), SWE and SGN Boussinesq (`bouss`, with PETSc 3.24.6, BSD-2-Clause). The pilot ran 5.14.0 with our patch |
| Pilot | done 2026-12-24: cost over the stop rule; the 4′ configuration under-resolves the far field ("Pilot results") |
| The 2′ bank | configuration fixed (decisions of 2026-12-24 and T2-12 B); cost measured on 16 runs, 10 complete; capped at $500 all-in (T2-8, 2026-12-25); the free-list fix built and under test; not started: its episodes come from the rebuilt seasons, which do not exist yet (T2-13), and the boxes cannot write to the bucket on their own (T2-14) |
| Gate | fixed 2026-12-25 and amended 2026-12-26 before any gate result (up to 75 per zone, blocks, stop by money; "The gate"); not run: it needs V2's oracle fix (branch `v2-noisefix`) |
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

## The 2′ bank (decision T2-1 C, 2026-12-24)

Only the gate's episodes, one season per zone, at 2′, with the savings that do not touch the scored gauges
(`BANK_2M`, `case --bank`; "What a Tier-2 episode is"):

- level 2 at 2′ (the resolution at which GeoClaw reproduces the 4′ leapfrog at the DARTs, "Pilot results");
- (the cost runs only, `BANK_2M_1M`: the 16 unscored gauges at 1′ in ±0.25° boxes; undone by T2-12 B);
- each episode's own run length (24–36 h) instead of 36 h;
- zone points read at their gauge's node, at no cost (T2-7 B);
- SWE only (T2-10 A);
- AMRClaw built with a longer free list (`tier2.AMR_LFDIM_PATCH`), which the `run` stage requires.

Per episode the bank keeps the dtopo, case.json, the series at every receiver (series.npz, 2–9 MB) and the
cost, no frames.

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

## Tier-2 observation files

The bank's episodes rebuilt on the nonlinear waves (`v2_generate_season.py tier2`, `tier2_build`). The season
generator is not changed; only its input is swapped. Each episode is rebuilt by `build_episode` exactly as its
season built it, with every random stream the same. The one change is that the true source's waves come from a
substitution file instead of the linear store.

- **The hook.** `SubstStore` stands in for the store: `series_sparse` of the episode's own source returns the
  file's rows (`X_dart`, `X_gauge`, `X_zone` on the store's 1-min lattice, 0–36 h, in the store's row order). That
  one call feeds the gauge and DART records, the discrepancy draws made on those series, and the zone series the
  truth is computed from. A wave of any other source, and any other use of the Green's functions, raises. So
  nothing in the episode can read the linear store unnoticed.
- **Substitution files** (built by the bank, one per episode): the GeoClaw sea surface resampled on the lattice.
  Sample 0 at every receiver is the run's own final uplift there (the store's convention: t = 0 is the uplifted
  surface, and the DART emulator subtracts it). Past the run's end the last value is held, which is the store's own
  rule past its end. A receiver GeoClaw leaves dry keeps its linear series and is flagged (`linear_kept_<kind>`).
- **The control.** A substitution file holding the store's own linear series must reproduce the season's files
  byte for byte: every visible file, the hidden discrepancy and noise files, and the manifest row (apart from the
  generator version label and the oracle entry; the build writes no oracle tables). `tier2_compare` checks this.
- **What stays the same.** The source, site term, real day and origin, magnitude stream, outages and gaps, the
  DART noise, the DART seismic trigger draw, and the discrepancy's random variates.
- **What follows the wave.** First, the discrepancy's wave-dependent parts: the arrival T, the tau support, the
  block sds and the residual envelope. Second, the DART emulator's triggering, and with it the release times of
  samples recorded before the trigger: a pre-wave sample keeps its time, height and mode, but it is released with
  the new trigger's burst. Third, the gauge noise realisation from the first sample at which the two waves
  differ. The gauge noise after the origin is an exact lattice draw from the oracle's model with the wave in its
  conditional mean. The rejection sampler uses a number of uniforms that depends on that mean. So the stream and
  the law are the same, but from that sample on the drawn values are not.
- **Pairing.** A Tier-2 episode is paired with its Tier-1 episode in every draw. The one exception is the gauge
  noise values after the waves diverge: they come from the same law but are not the same draws. Reusing the Tier-1
  deviations would break the exact lattice law, so the builder doesn't. Paired Tier-1/Tier-2 comparisons have to
  allow for that extra variance.
- **The truth** follows the waves only where the season computes it from them. That holds for a zone-int
  catalogue, which includes the five final seasons, and for continuous mode. A plain catalogue's truth is its row's
  stored outcomes, so `tier2_build` refuses such a season.
- **The r1 build** (the bank's 275 episodes, 55 from each final season, at cf9ab882):
  - All 275 controls are byte-identical.
  - Against the original episodes, every episode keeps the same source, real day, event row, dropped lists,
    comcat versions and bulletins, gauge noise models, DART seismic triggers, discrepancy variates and residual
    seeds.
  - Of the 16,014 gauge records, none differs in its mask or in any sample before its wave diverges.
  - Of the 6,401 DART records, 94 differ before their wave diverges (with a 3-minute margin). Every one of those
    differences is in the event-mode schedule: which samples exist, whether a sample is 1-min or 15-min, and when it
    is released. The schedule follows a trigger or episode that follows the wave, because the 1-min back-fill
    starts at the clock hour before a trigger, so it can reach up to 2 hours back.
  - Heights differ only in records where the sample modes also differ (at most 1 cm, a 1-min value against a
    15-min one).
  - In 6 of the 94, the first trigger is the same in both tiers, and a later episode moved instead. In one of
    them, a 1-min sample that both tiers have is released live in one tier and only at a later trigger in the
    other, although the two waves agree for about 2 hours after it. The release model works out the episodes from
    the rows, so its split appears to look ahead. This is the same code in Tier 1.
- **Tests:** `test_tier2_build_control_is_byte_identical_and_new_waves_change_only_the_records` and
  `test_tier2_subst_store_refuses_another_source_and_bad_files`. Both run on the toy season, which is a plain
  catalogue (so the guard is lifted there).

## DART files

The final seasons' DART files are rebuilt alone, with the dartsim-4 release fix (commits 9f7425a8, 0d93dbb3,
ffc9a356 and d8d1b00a).
Every other file, and every random draw, stays the season's own (`v2_generate_season.py dart-rebuild`,
`dart_rebuild`).

- **The fix.** The release model used to work out the event-mode episodes from the finished record, so later rows
  could change what came out earlier. A re-trigger's back-filled 1-min samples that touched the episode before it
  read as one run, so the back-fill came out live, up to 2 hours before the trigger that made the buoy send it. A
  gap in the record made the rest of an episode a run of its own: it was held back to the next trigger, or withheld
  to the end of the window as a "retrieved block" unless a later re-trigger touched it. dartsim-4 hands the emulator's
  own episodes to the release model and infers nothing from the record (d8d1b00a): a 1-min sample comes out at the
  later of its time and its episode's trigger, plus the latency, and a 15-s sample at its time plus the latency.
- **The trigger.** trigger_utc is announced with the first event-mode sample that comes out: per episode the
  earliest of max(sample time, trigger) over its event-mode samples (the trigger itself, or the first sample after
  a gap that swallowed the back-fill and the burst), together with the 15-s group starts, the first at or after the
  origin. trigger_basis says "15-s burst" when a 15-s sample is at that time.
- **One code path.** Step 3b of `build_episode` is `episode_darts`. The rebuild runs it alone for each built episode,
  from the episode's own draws. Each DART's discrepancy draw and emulator seed are the station's own, so they don't
  depend on the gauges. The rebuild refuses an episode unless its real day, its DART discrepancy draws (against the
  disc file), its DARTs left out and its set of DART files are the built episode's own.
- **What it writes.** Under a new directory:
  - root/events/<id>/dart/<station>.json;
  - dartmeta/<id>.json, each station's emulator episodes, which the check reads;
  - manifest.d/<id>.json, the built row with only its DART files' sha256 replaced, plus a `dart_rebuild` entry with
    the old ones. A season assembled from these rows can't pass a hash check with the old DART files.
- **The control.** With the season's own emulator (dartsim-3, before the fix), the rebuild must give the season's
  DART files byte for byte, and rows that differ only in `dart_rebuild` (`dart_compare`).
- **The check** (`dart_check`, `dart_explain`), on every DART file, changed or not:
  - every 1-min sample at max(its time, the trigger of the episode covering it, the earliest if several) plus the
    latency, every 15-s sample at its time plus the latency, every 15-min sample at its batch's end plus the latency
    (`release_bad`), and no 1-min sample outside every episode (`outside_episodes`);
  - trigger_utc as the episodes set it, read back from the file (`trigger_bad`). Where a 1-min back-fill minute may
    be hidden behind the 15-min sample at its timestamp, the trigger with that minute is accepted and counted
    (`trigger_hidden_backfill`). trigger_basis says "15-s burst" exactly when a 15-s sample is at trigger_utc;
  - every changed sample keeps its height and mode (only the release moved; counted later or earlier, and among
    the earlier ones those the old model withheld to the end of the window, `withheld_before`, or released only with
    a later trigger, `held_to_later_trigger`), or is the 15-min / 1-min swap the new release order makes at its
    timestamp (the sample released first is kept, the finer on a tie);
  - every other field, the set of timestamps and the rows beyond the DART hashes unchanged.

  The stored emulator episodes keep their triggers in whole seconds. A trigger less than 0.5 s after a 15-s sample
  time is stored on it, while its burst starts 15 s later, so for a trigger on the 15-s grid the check also tries the
  later burst start, keeps the variant with the fewest misses (the stored times on a tie) and counts it
  (`known_trigger_plus15`). Changed triggers are counted by their old basis and listed.
- **Tier 2** runs the same rebuild on its build directory, with its substitution files (`--built`, `--subst`).
- **Tests:** `test_dart_rebuild_control_reproduces_the_dart_files_and_only_the_dart_rows` and
  `test_dart_explain_passes_every_release_of_the_emulator_episodes_and_explains_each_change` (200 random records with
  gaps and later waves) and `test_dart_explain_catches_a_release_a_row_or_a_trigger_off_the_episodes`; the release
  itself: `test_release_never_depends_on_a_later_wave_whatever_the_gaps` (tests/test_v2_dartsim.py).

## Licences and pins

| Item | Licence | Pin |
|---|---|---|
| Clawpack 5.15.0 (GeoClaw, AMRClaw, Riemann, ClawUtil): the bank's solver | BSD-3-Clause | release tarball SHA-256 `2e5badab…`, 10,675,290 bytes (`tier2.GEOCLAW`); `topo_module.f90` `d2e67977…` (`tier2.GEOCLAW_BUILDS`) |
| Clawpack 5.14.0: the pilot's solver | BSD-3-Clause | release tarball SHA-256 `ecf9297c…` (`tier2.GEOCLAW_514`) |
| xarray 2026.12.0, pandas 3.1.2, python-dateutil 4.0.0, tzdata 2026.6 (Python packages 5.15.0's data writer imports; box venv only) | Apache-2.0; BSD-3-Clause; BSD-3-Clause; Apache-2.0 | PyPI wheel names and SHA-256 in `tier2.GEOCLAW_PY_DEPS` |
| Our fix to GeoClaw's `topo_module.f90` | BSD-3-Clause (as GeoClaw) | `data/v2/tier2/geoclaw-5.14.0-topo0save.patch`; file hashes before and after in `tier2.GEOCLAW_PATCH` |
| Our change to AMRClaw 5.15.0's `amr_module.f90` (free list `lfdim` 5,000 to 200,000) | BSD-3-Clause (as AMRClaw) | `data/v2/tier2/amrclaw-5.15.0-lfdim.patch`; file hashes before and after in `tier2.AMR_LFDIM_PATCH` |
| PETSc 3.24.6 (with MPICH 4.3.2, downloaded by its configure) | BSD-2-Clause; MPICH permissive | release tarball SHA-256 `d6ad1465…` (`tier2.PETSC`) |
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

**Open**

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
