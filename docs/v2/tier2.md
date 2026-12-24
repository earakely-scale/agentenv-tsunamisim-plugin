# V2 Tier 2: nonlinear truth with an approximate oracle (M4)

PLAN M4: the truth comes from a nonlinear, GeoClaw-class solver on nested grids down to the scored gauges, and the
reference is an approximate oracle (the Tier-1 linear posterior with a model-error term calibrated on paired linear
and nonlinear runs). Decision 9 moved the nested gauge grids here from M1. V3's flow depth on land
(`docs/v3/flowdepth.md`) reuses the same runs, with town grids added.

| Item | State (2026-12-24) |
|---|---|
| Code | `src/tsunamisim_v2/tier2.py` (numpy only: source as dtopo, topo writers, gauge placement, gauge reading, pairing metrics, cost projection); `scripts/v2_tier2_pilot.py` (the pilot's stages); `tests/test_v2_tier2.py` |
| Solver | GeoClaw 5.14.0 (Clawpack, BSD-3-Clause) with a two-line fix to its moving-seafloor code (below, "GeoClaw fix"), SWE and SGN Boussinesq (`bouss`, with PETSc 3.24.6, BSD-2-Clause) |
| Pilot | see "Pilot" (protocol fixed before the first measurement) and "Pilot results" |
| Bank, model-error term, gate | not started: the pilot's cost is over the stop rule ("Pilot results"); they wait for the maintainer's decision T2-1 |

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
- **Dispersion.** SGN Boussinesq (GeoClaw `bouss`, Bonneton et al. 2011 form, α = 1.153) for outer-rise and
  near-field sources (roadmap), on levels 1–2 where deeper than 10 m.
- **Refinement.** Level 1 20′; level 2 4′ (Tier 1's grid) wherever |η| > 1 mm, and forced over the rupture
  (±1°) until rupture end + 10 min; level 3 1′ within ±0.75° of each tide gauge; level 4 15″ within ±0.15°. Ratios
  5, 4, 4 in space and variable in time. Topography: Tier 1's 4′ grid (ETOPO 2022 means, as GeoClaw nodes, padded
  by one edge-replicated row/column) under 15″ ETOPO 2022 patches of ±1° around every tide gauge (NOAA CoastWatch
  ERDDAP `ETOPO_2022_v1_15s`, public domain; each patch's request URL and SHA-256 in
  `data/v2/tier2/gauges_fine.json`).
- **Stations.** All 239 receivers of the Tier-1 store are GeoClaw gauges (every 10 s, then resampled on the
  minute lattice; DARTs also at 15 s). DARTs and zone points stay at their positions. Each tide gauge is read at
  the nearest 15″ node that is ocean-connected within its patch and at least 5 m deep (Tier 1 reads the nearest
  ocean-connected 4′ cell, often kilometres offshore). All 62 gauges place; the largest offset is 3.1 km
  (ioc:zihu); five reef or lagoon gauges sit at 55–140 m (Kwajalein, Malakal, Rarotonga, Lifou, Wake: 15″ ETOPO
  does not resolve their harbours). A coarse cell that is dry at a gauge (before its region refines) reads as sea
  level 0, not land.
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

The fix (`data/v2/tier2/geoclaw-5.14.0-topo0save.patch`) loops over the dtopo's entries and ORs over them;
`topo_module.f90` SHA-256 `09e95317…` before, `926a6f22…` after. The pilot's `run` stage hashes the file in
the Clawpack tree the executable was built from (`T2_TREE`, `T2_TREE_BOUSS`) and refuses the unpatched one; each
run's cost.json records both hashes and the executable's. How the wrong marking displaces the uplift was not traced
further. Every run made before the fix (kept on the boxes as `bug_*`) has wrong amplitudes; their timings are kept
as measurements of that build. Upstream fixed the same lines the same way in GeoClaw pull request #742 (merged 2026-10-08), which is in
Clawpack 5.15.0 (released 2026-12-13; its GeoClaw commit `8d69d2fa` has the fixed loop). The pilot stays on
5.14.0 with the patch, as installed and measured; moving to 5.15.0 is decision T2-6.

## Pilot results

(Filled from `runs/v2/tier2/pilot/report.json` when the runs finish.)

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

## Bank (design; waits for the cost check)

Roadmap size 5,000 scenarios; per zone, the season's episodes first (so the gate's episodes exist on both tiers).
Per episode: the dtopo, case.json, the gauge series at every receiver (series.npz, ~3 MB), the cost, no
frames. Six runs per box at 5 threads; the nine season boxes plus the compute box.

## The gate (design)

Both reported, neither loosened:

1. **Ranking.** Kendall τ between Tier-1 and Tier-2 leaderboards over at least 8 policies, same episodes; the
   roadmap's exit criterion is τ ≥ 0.7.
2. **The approximate oracle's calibration on Tier 2**, as V2's release gate: SBC deciles within ±0.03 (cluster
   se) and the late p − hit gap, against Tier-2 truth.
3. **Regret tolerance.** The approximate oracle's regret on Tier 2 within the stated tolerance of the exact
   oracle's on Tier 1 (tolerance: maintainer decision T2-4).

## Licences and pins

| Item | Licence | Pin |
|---|---|---|
| Clawpack 5.14.0 (GeoClaw, AMRClaw, Riemann, ClawUtil) | BSD-3-Clause | release tarball SHA-256 `ecf9297c…` (`tier2.GEOCLAW`) |
| Our fix to GeoClaw's `topo_module.f90` | BSD-3-Clause (as GeoClaw) | `data/v2/tier2/geoclaw-5.14.0-topo0save.patch`; file hashes before and after in `tier2.GEOCLAW_PATCH` |
| PETSc 3.24.6 (with MPICH 4.3.2, downloaded by its configure) | BSD-2-Clause; MPICH permissive | release tarball SHA-256 `d6ad1465…` (`tier2.PETSC`) |
| ETOPO 2022 15″ patches | public domain (NOAA NCEI, doi:10.25921/fd45-gt74) | per patch in `data/v2/tier2/gauges_fine.json` |
| USGS finite-fault models | public domain | existing pins (`data/v2/m1/prospective/ffm_sources.json`) |

Clawpack and PETSc run as separate programs; nothing of them is vendored.

## Decisions (open)

See the report of this stream; each listed with options and a recommendation.
