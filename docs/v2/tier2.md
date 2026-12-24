# V2 Tier 2: nonlinear truth with an approximate oracle (M4)

PLAN M4: the truth comes from a nonlinear, GeoClaw-class solver on nested grids down to the scored gauges, and the
reference is an approximate oracle (the Tier-1 linear posterior with a model-error term calibrated on paired linear
and nonlinear runs). Decision 9 moved the nested gauge grids here from M1. V3's flow depth on land
(`docs/v3/flowdepth.md`) reuses the same runs, with town grids added.

| Item | State (2026-12-24) |
|---|---|
| Code | `src/tsunamisim_v2/tier2.py` (numpy only: source as dtopo, topo writers, gauge placement, gauge reading, pairing metrics, cost projection); `scripts/v2_tier2_pilot.py` (the pilot's stages); `tests/test_v2_tier2.py` |
| Solver | GeoClaw 5.14.0 (Clawpack, BSD-3-Clause) with a two-line fix to its moving-seafloor code (below, "GeoClaw fix"), SWE and SGN Boussinesq (`bouss`, with PETSc 3.24.6, BSD-2-Clause) |
| Pilot | done 2026-12-24: cost over the stop rule; the 4′ configuration under-resolves the far field ("Pilot results") |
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

- **T2-1. Cost and configuration.** A: accept 2′ at its measured cost (one episode, 24 core-h) and size the bank
  to the gate's needs. B: keep 2′ in the open ocean and cut elsewhere (15″ only at the gauges a zone scores,
  1′ boxes smaller, spot capacity). C: a much smaller bank (only the gate's episodes, one season per zone).
  Recommendation: C first, with B's cuts that do not touch scored stations, then grow it.
- **T2-2. Site term on Tier 2.** The 15″ gauges move the read point. A: keep σ = 0.38 unchanged. B: refit the
  site term as what remains after the resolved coastal response, from the paired runs. C: drop it for gauges
  read at 15″. Recommendation: B.
- **T2-3. Outer-rise sources.** Not in the Tier-1 prior. A: interface sources only on both tiers (outer rise as
  a dispersion check). B: add outer-rise units to both catalogues. C: a separate out-of-prior stress set on
  Tier 2. Recommendation: A for the gate, C as a report.
- **T2-4. Regret tolerance.** A: within one cluster se of the exact oracle's Tier-1 regret. B: within 10 %
  relative. C: a fixed absolute value. Recommendation: A.
- **T2-5. SGN scope.** A: every episode. B: near-field and outer-rise episodes only (roadmap). C: none, with
  dispersion inside the model-error term. Recommendation: B, after measuring a complete SGN episode at 2′.
- **T2-6. GeoClaw version.** A: 5.14.0 with our patch (what was measured). B: Clawpack 5.15.0, which has the same
  fix upstream; re-run the 36-s uplift check and one episode. Recommendation: B before any bank.
- **T2-7. Zone points.** A: read at the store's 4′ cell (the current default), accepting that 2′ and the
  nonlinear coast change what that cell sees. B: place and refine them like tide gauges (15″). C: define zone
  outcomes on Tier 2 from the gauge where one exists, and from B otherwise. Recommendation: B (realism; adds
  cost).
