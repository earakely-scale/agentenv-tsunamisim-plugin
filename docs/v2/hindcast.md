# V2 hindcast against the M1 physics gate

Four rounds so far:

- **Round 4 (2026-12-18)**, below. M1 split into M1a (the solver from published, tsunami-constrained
  sources, gated) and M1b (source scatter of raw USGS and few-DART inversions, reported), decision 10. M1a is
  recorded as failed. The solver is frozen, and the two fixes are to be tested prospectively (decision 16). The
  protocol is in `docs/v2/m1-prospective.md`. The M1a test is deferred until enough sources exist; the runs of
  2026-12-19 (Sand Point, informational, and a check of M1b's source error) are in its section 9.
- **Round 3 (2026-12-18)**, further down. Timing diagnosis, a first-wave inversion with per-DART shifts, a richer slip
  basis, the Tier-1 gauge bar (κ ≤ 2.0, decision 9) and the bathymetry hash fix. Still fails, on DART amplitudes.
- **Round 2 (2026-12-18)**, further down. This is the gate as redefined by the lead (`docs/v2/PLAN.md`, "Decisions
  2026-12-18"). Slip is re-inverted from a few DARTs on each event's USGS fault, then checked on the held-out DARTs
  and on tide gauges with leave-one-event-out site factors. It covers 15 events.
- **First slice (2026-12-17)**, further down. Raw USGS sources, ten events, the gate as first worded.

A receiver audit (2026-12-20, next section) checked every round for stations read on water cut off from the ocean.
No M1 statistic used one.

## Receiver audit (2026-12-20): stations on cut-off water

M1 reads every station at the nearest wet cell within 12 cells (`LinearSWE.locate`, depth ≥ 10 m). The M2 work
found that this rule can pick a wet cell cut off from the ocean, which no tsunami reaches. Its fix (commit 4828977,
`greens.locate_ocean`) takes the nearest *ocean-connected* wet cell instead. The ocean is the face-connected
component of the solver's wet mask that holds the deepest open-edge cell of the largest edge-touching component.

`scripts/v2_m1_receiver_audit.py` reimplements that rule and applies it to every station of every M1 run: the
first slice, rounds 2–4, M1a, M1b, the prospective runs and the point-source runs. That is 186 runs on the box
(13,676 placements) and the 31 first-slice runs (2,380). As checks, every recorded cell is reproduced by
`LinearSWE.locate` (no mismatches), and every run's grid hash matches the grid file. A station moves exactly when
its M1 cell is not ocean-connected.

| Grid | Station | M1 cell → ocean cell | Pond (cells) | Offset from the station, M1 → new (km) | Runs |
|---|---|---|---:|---|---:|
| 4′ | ioc:petr (Petropavlovsk) | (1725, 728) → (1724, 732) | 3 | 5.9 → 13.5 | 107 + 16 first slice |
| 4′ | coops:9459881 (King Cove) | (1755, 1315) → (1755, 1317) | 1 | 3.4 → 10.6 | 167 + 20 |
| 8′ (first slice) | coops:9462620 (Unalaska) | (868, 627) → (870, 625) | 1 | 16.2 → 21.2 | 10 |
| 2′ | ioc:petr | (3450, 1458) → (3447, 1459) | 15 | 2.2 → 11.1 | 8 + 1 |
| 2′ | ioc:bitu (Bitung) | (1903, 456) → (1902, 454) | 1 | 3.2 → 5.1 | 12 + 1 |
| 2′ | ioc:mala (Malakal) | (2079, 733) → (2078, 734) | 22 | 1.3 → 6.2 | 14 + 1 |
| 2′ | coops:9457292 Kodiak, 9461380 Adak, 9462620 Unalaska | one cell each, 4–6 km | 1 | 1.5–2.8 → 2.9–4.0 | 14 + 1 |

The 2′ rows are the same on both 2′ grids (`pacific_2m`, `pacific_2m_r3`).

Seven DARTs also move: 41420, 41424, 41425, 42407, 42408, 42409 and 44402, plus 41421 at 8′. They lie in the
grid's Atlantic water north of Puerto Rico, which the closed Central American isthmus separates from the Pacific
(140,725 cells at 4′). The new rule finds no ocean cell within 12 cells of them, so it would place them outside the
grid.

**None of these stations entered an M1 statistic.**

- **Gauges.** Every M1 gauge statistic uses only ok comparisons with observed H2 ≥ 0.3 m. That covers the gate's
  and M1a's Aida K and κ, the LOEO site-factor fits, σ_site (one-way 0.56, decision 9; two-way 0.38, decision 11),
  the residual export and the prospective gauge pairs. Observed H2 does not depend on the model cell. The highest
  observed H2 at a moved gauge in any M1 event is 0.264 m (Bitung, Tohoku); Malakal's is 0.127 m and Petropavlovsk's
  0.108 m. King Cove, Kodiak, Adak and Unalaska are not the scored gauge of any zone in any M1 event. So no affected
  pair was counted, and none was left out that a correct cell would have let in.
- **The defect itself.** Petropavlovsk in Kamchatka 2025 shows it: the 4′ and 2′ ponds take the source's own
  uplift and give model H2 0.010–0.119 m against 0.061 m observed. That is below the floor, so it is in no
  statistic.
- **DARTs.** Every moved DART has status "model signal < 1 mm" in every run, so no DART statistic used it: not
  M1b's cleaned first-wave peaks, the point-source target, the prospective rule, nor the residual export's DARTs and
  arrivals. Under the new rule they would be outside the grid, which also leaves them out.
- **The statistic files.** None carries a moved gauge with observed H2 ≥ 0.3 m or a moved DART: `gate*.json`,
  `gate_gauges_pacific_2m_sf0.985.json`, `m1a*.json`, `m1b.json`, the prospective and point-source results,
  `residuals_m1a.npz` (`e5b009b5b713…`) and its summary. The provisional site-factor tables on main (4′ and 8′) have
  no factor for any moved gauge. Petropavlovsk, Bitung and Malakal fall back to the global factor, which is fitted
  from other gauges' pairs.

No M1 number changes, and no rerun is needed. One related difference: M2's receivers also place a DART that lies
just west of the grid's western edge (56001) inside the grid, where M1 counts it outside. That is a separate
convention, not a cut-off cell, and M1 never used such a DART.

Outputs: `data/v2/m1/receiver_audit.json` (the box's runs; SHA-256 `f775b1c2f180…`) and
`data/v2/m1/receiver_audit_first_slice.json` (the first slice; `9127585b1216…`).

```sh
python -I scripts/v2_m1_receiver_audit.py                         # box: every run under runs/v2
python -I scripts/v2_m1_receiver_audit.py --roots runs/v2/hindcast \
    --out data/v2/m1/receiver_audit_first_slice.json              # local first-slice runs
```

## Round 4 (2026-12-18): M1a from published sources, M1b source scatter

**Verdict: M1a fails on one criterion, the share of DART first-wave peaks within 20%: 30 of 56 (54%) against
2/3** (38 of 56 would pass, so 8 more are needed). The other five criteria pass. Four events, 4′ grid, run on the
box on 2026-12-18 (finished 23:59Z). The diagnosis (below, after M1b) finds that no solver upgrade closes the gap
(Kajiura filter, horizontal term, rupture timing, 2′ grid, dispersion: −5 to +3 DARTs). Most misses come from how
the gate's metric reads the observed records; the rest come from low signal and the Iquique source.

| Criterion | Bar | Result | |
|---|---|---|---|
| Events with a published tsunami-constrained source | ≥ 4 | 4 | pass |
| DART first-wave peaks within 20% (all roles pooled) | ≥ 2/3 | 30 of 56 (54%) | **fail**: 8 short |
| DART first-wave median ratio | 0.8–1.25 | 0.93 | pass |
| Far-field (> 1500 km) arrivals within 3% | ≥ 80% | 41 of 41 (100%), median −0.1% | pass |
| Gauge Aida K, LOEO site factors | 0.8–1.25 | 0.97 (58 pairs) | pass |
| Gauge Aida κ, LOEO site factors | ≤ 2.0 | 1.75 | pass |

By role (pooled over events):

| DARTs | n | Median | Within 20% | Within 50% | Bias exp(mean ln r) | σ_ln |
|---|---:|---:|---:|---:|---:|---:|
| All | 56 | 0.93 | 30 (54%) | 51 (91%) | 0.87 | 0.43 |
| In-sample (used by the source's authors) | 12 | 0.96 | 9 (75%) | 12 | 0.92 | 0.18 |
| Held-out (not used by them) | 37 | 0.96 | 17 (46%) | 33 (89%) | 0.89 | 0.47 |
| Unknown (Iquique) | 7 | 0.81 | 4 (57%) | 6 | 0.68 | 0.44 |

By source:

| Source | DARTs in-sample / held-out / unknown | Median | Within 20% | σ_ln | Far field ≤ 3% | Gauges | K (LOEO) | κ (LOEO) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Kamchatka, Goldberg et al. 2026 | 4 / 16 / 0 | 1.08 | 8/20 | 0.34 | 15/15 | 20 | 1.19 | 1.49 |
| Iquique, Zhou et al. 2019 | 0 / 0 / 7 | 0.81 | 4/7 | 0.44 | 2/2 | 6 | 1.75 | 1.56 |
| Tohoku, Satake et al. 2013 | 4 / 20 / 0 | 0.92 | 14/24 | 0.49 | 19/19 | 18 | 0.82 | 1.60 |
| Maule, Lorito et al. 2011 | 4 / 1 / 0 | 0.97 | 4/5 | 0.19 | 5/5 | 14 | 0.70 | 1.83 |

- **The solver reproduces the DARTs the sources were fitted to** (in-sample: 9 of 12 within 20%, σ_ln 0.18,
  median 0.96) and is unbiased on the held-out ones (median 0.96). What fails is the scatter on held-out DARTs:
  σ_ln 0.47, 17 of 37 within 20%. With the bias removed (one-way split by event) almost all of it is DART to DART:
  σ within events 0.42 (all roles), between events 0.10.
- **Sources with an explicit licence only** (Kamchatka and Iquique; informational, not a gate line since the
  maintainer's decision): median 0.93, 12 of 27 within 20%, far field 17 of 17.
- **Sensitivity runs (not gated).** Goldberg et al.'s DART-only Kamchatka model: median 1.31, 5 of 20 within 20%:
  the joint model is the better one, as the paper says. Satake without the horizontal term: median 0.68, 7 of 24
  within 20%, against 0.92 and 14 of 24 with it: the term matters for Tohoku, as Satake et al. found.
- Without site factors the gauges give K 2.35 and κ 2.04 (the 4′ grid underpredicts the coast by about 2.3×); the
  leave-one-event-out factors fitted over these four events bring K to 0.97 and κ to 1.75.

### The lead's decisions on round 4 (2026-12-18; PLAN decision 16)

1. **Round 4's M1a is recorded as failed as written** (30 of 56 within 20%). The cleaned-record figure (37 of 56,
   one short of 38) is reported beside it, labelled post hoc. Nothing is relabelled a pass.
2. **The solver is frozen for Tier 1:** `v2-linear-0.2` on the 4′ grid, no Kajiura filter, no horizontal-motion
   term, no dispersion, instantaneous sources. This is what the M2 Green's functions already use. Ladder steps (a),
   (b), (d) and (e) are not adopted. Kinematic timing (step c) is noted as a candidate realism feature for the
   synthetic prior: a time-shifted sum of unit-source Green's functions, which is cheap. It is not adopted now.
3. **Two fixes are adopted for future use and tested prospectively, against the existing bars:**
   - (i) the cleaned-record first-wave metric (`published.fw_peak_clean`), the M1 metric from now on;
   - (ii) rule 3 of the diagnosis: match the source authors' forward model. Use their rupture timing if the file
     gives it, and their horizontal term if they used it. Add no filter or dispersion unless they did.

   Rule (ii) says how a published source is fed to the frozen solver in a hindcast. It does not change the Tier-1
   solver. The protocol is `docs/v2/m1-prospective.md`.
4. **Iquique (Zhou et al. 2019) stays**, reported in its own "unknown station list" group. The prospective search
   looked for an Iquique source with an open station list and found none (SRCMOD holds only teleseismic models, by
   Hayes and by Wei; Zenodo holds only Zhou et al.'s).

### M1b: source scatter (reported, not gated)

Held-out first-wave peaks of round 3's runs, the same DARTs for both lines (round 3's inversion DARTs left out of
both). "Other" is Pisco, Samoa, Sand Point and Rat Islands (USGS mean rake more than 30° from 90°, fixed before the
numbers); compared with round 3's grouping, Simeonof moves to the megathrust events.

| Line | Events | n | Median | Bias exp(mean ln r) | σ_ln total | σ between events | σ within an event | Within 20% | Within 50% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw USGS | all (15) | 80 | 0.93 | 0.74 | 0.86 | 1.12 | 0.51 | 26 (32%) | 48 (60%) |
| Raw USGS | megathrust (11) | 70 | 1.00 | 0.87 | 0.65 | 0.58 | 0.41 | 24 (34%) | 44 (63%) |
| Raw USGS | other (4) | 10 | 0.28 | 0.25 | 1.30 | 0.84 | 1.04 | 2 (20%) | 4 (40%) |
| Round-3 inversion | all (15) | 81 | 0.83 | 0.62 | 0.79 | 0.81 | 0.60 | 30 (37%) | 60 (74%) |
| Round-3 inversion | megathrust (11) | 70 | 0.87 | 0.72 | 0.62 | 0.30 | 0.52 | 30 (43%) | 56 (80%) |
| Round-3 inversion | other (4) | 11 | 0.36 | 0.26 | 1.13 | 0.90 | 1.04 | 0 (0%) | 4 (36%) |

- **Megathrust events, raw USGS:** unbiased in the median (1.00; the mean of ln r gives 0.87), with an event-wide
  amplitude error of σ 0.58 (exp 1.79) and DART-to-DART scatter of σ 0.41. Per-event factors range from 0.34
  (Santa Cruz) and 0.41–0.44 (Chignik, Kuril) to 1.79 (Kamchatka) and 2.68 (Simeonof).
- **Megathrust events, round-3 inversion:** the few-DART fit removes about half of the event-wide error (σ between
  0.30) but leaves a low bias (0.72) and more DART-to-DART scatter (0.52).
- **Other events:** raw USGS underpredicts by a factor of about 4 (bias 0.25), and the inversion does not fix it.
  These are not megathrust ruptures; the prior (megathrust slip on a slab) does not cover them.

**Proposed source-error model for the synthetic prior (decision 10).** The DART-to-DART part of M1b's scatter is
about as large as M1a's held-out scatter with published sources (σ within events 0.47), so most of it is not the
early source estimate's error but propagation and site detail common to every source; the Tier-1 truth gets that
part from its own physics (and, at gauges, from σ_site, decision 11). Counting it again would repeat decision 11's
double-counting. So the proposal is an event-wide log-normal amplitude factor per source product, for megathrust
events:

| Product the agent sees | Median factor (bias) | σ_ln, event-wide | Extra DART-to-DART σ beyond M1a's 0.47 |
|---|---:|---:|---:|
| USGS-like finite fault (`magstream`) | 0.87 (mean of ln r; median ratio 1.00) | 0.58 | 0 (0.41 < 0.47) |
| 2–3-DART inversion | 0.72 | 0.30 | 0.22 (√(0.52² − 0.47²)) |

Non-megathrust events are outside the Tier-1 prior; if they are added later, their factor is about 0.25 with σ
about 0.9 between events (four events, so a rough number).

#### M1b on the cleaned first-wave metric (post hoc, calibration only)

The lead asked for this on 2026-12-18. It uses the same runs and DARTs, scored with the metric of decision 16 (i)
(`published.fw_peak_clean`) in place of the gate's. It is written to `m1b.json` as `diag_clean_obs_post_hoc` and
`m1b.md`. The original lines in the same run reproduce the table above exactly.

| Line, cleaned metric | Events | n | Median | Bias exp(mean ln r) | σ_ln total | σ between events | σ within an event | Within 20% | Within 50% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw USGS | all (15) | 80 | 0.83 | 0.75 | 0.73 | 0.99 | 0.43 | 27 (34%) | 57 (71%) |
| Raw USGS | megathrust (11) | 70 | 0.84 | 0.81 | 0.62 | 0.47 | 0.45 | 23 (33%) | 50 (71%) |
| Raw USGS | other (4) | 10 | 0.76 | 0.44 | 1.15 | 1.50 | 0.12 | 4 (40%) | 7 (70%) |
| Round-3 inversion | all (15) | 81 | 0.81 | 0.69 | 0.58 | 0.72 | 0.42 | 37 (46%) | 68 (84%) |
| Round-3 inversion | megathrust (11) | 70 | 0.82 | 0.75 | 0.49 | 0.22 | 0.44 | 36 (51%) | 64 (91%) |
| Round-3 inversion | other (4) | 11 | 0.45 | 0.42 | 0.82 | 1.31 | 0.22 | 1 (9%) | 4 (36%) |

- **Megathrust events.** The cleaned records lower the medians. Raw USGS goes from 1.00 to 0.84 and the inversion
  from 0.87 to 0.82. The event-wide error also shrinks: σ between events is 0.47 for raw USGS (was 0.58) and 0.22
  for the inversion (was 0.30). The DART-to-DART scatter stays at about 0.45.
- **M1a's held-out DARTs on the same metric** (37 DARTs, 3 events, from the residual export below): median 0.92,
  σ_ln 0.20, all of it within events (σ between 0.00), 27 within 20% (73%). The gate's metric gave σ 0.47.
- **What this means for the source-error model.** On the gate's metric, M1a's own held-out scatter (0.47) was as
  large as M1b's DART-to-DART scatter, so the proposal above gives a USGS-like source no extra DART-to-DART term. On
  the cleaned metric, M1a's held-out scatter falls to 0.20 and M1b's stays at 0.45. The early source estimate then
  carries its own DART-to-DART error beyond propagation and site: √(0.45² − 0.20²) = 0.40 for raw USGS and 0.39 for
  the inversion, besides the event-wide factor (0.81 with σ 0.47 for raw USGS; 0.75 with σ 0.22 for the
  inversion).
- This is post hoc, and M1a's held-out set covers 3 events only. It is calibration data for the prior, not a
  decision. The proposal above stays as written until the lead chooses.

#### Prospective check of this calibration (2026-12-19)

The raw-USGS megathrust numbers above were checked on 24 fresh events, under bands committed before the run
(`docs/v2/m1-prospective.md`, sections 8.2 and 9).

- **By the rule, the calibration is revised:** the median ratio was 0.51 against a band of 0.72–1.20; σ_ln was
  0.44, inside its band.
- **The evidence is thin.** Only 3 megathrust events had at least 2 usable DARTs, which leaves 1 held-out DART each,
  and two of those 3 DARTs are at noise level. Most fresh Mw 7.5–8 events did not put distant DARTs into event mode.
- **The revised (pooled) numbers are practically M1b's:** 73 DARTs, 14 events, median 0.83, σ_ln 0.62, σ between
  0.44, σ within 0.45, 32% within 20%.

#### Point-source forecasts from the W-phase (post hoc, calibration only)

The coordinator asked for this on 2026-12-19, as a like-for-like real target for the oracle's check (b) of decision
15 (`scripts/v2_final_error.py check`, on main). Check (b) scores a point-source forecast built from a released
W-phase solution; M1b scored USGS finite faults, so its numbers are not that target. `scripts/v2_m1ps.py` builds the
same kind of forecast for M1b's 11 megathrust events and scores it on the real DART records with the cleaned
first-wave metric. It is not a gate.

**The forecast** follows check (b)'s `median_rupture`:

- Mw and centroid: the final USGS W-phase moment tensor (Mww) in ComCat (`data/v2/m1/pointsource/wphase.json`). For
  2006–2011 these are Duputel et al.'s (2012) reprocessed W-phase solutions.
- Size: the Allen & Hayes (2017) interface median, as pinned in the prior: log10 L = −2.90 + 0.63 Mw and
  log10 W = −1.91 + 0.48 Mw (km), with W fixed at 195 km above Mw 8.75.
- Uniform slip carrying the W-phase moment, rigidity 4e10 Pa.
- Okada vertical uplift only, no filter, instantaneous; the 4′ grid and the frozen solver (decision 16), as M1b's
  raw USGS line.

**Where it departs from the request as worded, to follow check (b).** The request said to use the W-phase's
strike, dip and rake. Check (b) does not: it lays the rupture on the zone's Slab2 fault basis (pure thrust, rake
90°, rows 5–60 km deep), centred on the unit source nearest the centroid. M1b's zones have no basis, so two stand-ins
were run:

- **Slab-like (primary).** The plane of the USGS finite fault's dominant segment (USGS builds interface faults from
  Slab2), rake 90°, centred where that plane is nearest the W-phase centroid.
- **W-phase plane (sensitivity, the request as worded).** The W-phase's shallower nodal plane and its rake, centred
  on the W-phase centroid.
- Both keep the rupture between 5 and 60 km depth, as the basis does: the width is cut to fit and the centre moved
  along dip. The rupture is a straight rectangle; the basis follows the trench's curve.

**Results** (ratio = forecast / observed, M1's convention; observed / forecast is its inverse, with the same σ). The
USGS finite fault is scored on the same DARTs for comparison; on M1b's set it reproduces M1b's rows exactly.

| Forecast | DARTs | n (events) | Median | σ_ln | σ between | σ within | Within 20% |
|---|---|---:|---:|---:|---:|---:|---:|
| **Point source, slab-like** | **M1b's set** | **70 (11)** | **0.63** | **0.60** | **0.47** | **0.47** | **24%** |
| Point source, slab-like | M1b's set, SNR ≥ 10 | 31 (6) | 0.47 | 0.48 | 0.73 | 0.32 | 3% |
| Point source, slab-like | all usable | 97 (11) | 0.75 | 0.61 | 0.46 | 0.47 | 26% |
| Point source, slab-like | all usable, SNR ≥ 10 | 47 (8) | 0.58 | 0.59 | 0.79 | 0.35 | 11% |
| USGS finite fault | M1b's set | 70 (11) | 0.84 | 0.62 | 0.47 | 0.45 | 33% |
| USGS finite fault | M1b's set, SNR ≥ 10 | 31 (6) | 0.95 | 0.63 | 0.93 | 0.30 | 39% |
| USGS finite fault | all usable | 97 (11) | 0.84 | 0.59 | 0.45 | 0.43 | 34% |
| USGS finite fault | all usable, SNR ≥ 10 | 47 (8) | 0.94 | 0.59 | 0.83 | 0.29 | 38% |
| Point source, W-phase plane | M1b's set | 70 (11) | 0.79 | 0.67 | 0.49 | 0.49 | 24% |
| Point source, W-phase plane | M1b's set, SNR ≥ 10 | 31 (6) | 0.50 | 0.69 | 0.77 | 0.37 | 13% |
| Point source, W-phase plane | all usable | 97 (11) | 0.82 | 0.64 | 0.44 | 0.48 | 28% |
| Point source, W-phase plane | all usable, SNR ≥ 10 | 47 (8) | 0.58 | 0.67 | 0.74 | 0.40 | 21% |

M1b's set is its held-out DARTs, with round 3's inversion DARTs left out. "All usable" is every DART the hindcast
metric marks usable; check (b) uses all DARTs, so it is the closer match. Scored on the same (event, DART) pairs
(96 and 69), the numbers move by at most 0.04.

Per event (all usable DARTs, median ratio):

| Event | DARTs | Slab-like | W-phase plane | USGS finite fault |
|---|---:|---:|---:|---:|
| Kuril 2006 | 11 | 0.90 | 0.98 | 0.82 |
| Maule 2010 | 5 | 0.48 | 0.49 | 0.66 |
| Tohoku 2011 | 23 | 0.37 | 0.43 | 0.92 |
| Haida Gwaii 2012 | 8 | 0.92 | 0.59 | 0.73 |
| Santa Cruz 2013 | 5 | 0.81 | 0.58 | 0.29 |
| Iquique 2014 | 7 | 1.59 | 1.20 | 0.77 |
| Illapel 2015 | 6 | 0.89 | 0.84 | 0.74 |
| Simeonof 2020 | 2 | 2.14 | 2.03 | 1.83 |
| Chignik 2021 | 5 | 0.97 | 0.92 | 0.85 |
| Kamchatka 2025 | 20 | 0.63 | 1.36 | 1.61 |
| Kamchatka 2025 (M7.8) | 5 | 1.38 | 1.38 | 0.82 |

**Reading.**

- **The spread is about the same as the finite fault's.** On M1b's set the point source has σ_ln 0.60 (between
  events 0.47, within an event 0.47), against 0.62 (0.47, 0.45) for the USGS finite fault. On real records, the
  finite fault's extra detail does not narrow the first-wave scatter at DARTs.
- **The point source runs low.** The median is 0.63 on M1b's set and 0.75 on all usable DARTs (observed / forecast
  1.60 and 1.34), against 0.84 for the finite fault. The two events with the most DARTs drive it: Tohoku (23 DARTs,
  0.37) and Kamchatka 2025 (20 DARTs, 0.63). A likely cause is that uniform slip over the median rupture, with its
  top no shallower than 5 km, misses slip concentrated near the trench. The SNR ≥ 10 rows are lower still
  (0.47–0.58), so noisy records do not cause the bias.
- **The plane matters for single events.** The W-phase plane raises the median to 0.79–0.82 and σ_ln to 0.64–0.67.
  Most of the change is Kamchatka 2025 (0.63 → 1.36): the W-phase plane dips 18° with a deeper centroid, while the
  finite fault's dominant segment dips 6.5°.
- **For check (b):** the real-data target for a point-source forecast is a median of about 0.75–0.82 (all usable
  DARTs; 0.63–0.79 on M1b's set) and σ_ln about 0.6–0.67, with σ between events and σ within an event both about
  0.44–0.49. Use the slab-like line where the synthetic forecast sits on the basis. These numbers include
  propagation, site and record noise, so they are the target for the synthetic world with the station discrepancy
  and noise.
- **Caveats.** 11 events, two of which hold 44% of the DARTs. The 5–60 km window and the straight rectangle stand
  in for the basis. Post hoc; calibration data, not a decision.

Reproduce: `scripts/v2_m1ps.py wphase --dir <ComCat files>`, then `run` (22 runs; 3 workers on the box, 6,730 s
wall) and `score`. Results are in `data/v2/m1/pointsource/results.json`; the runs are in `runs/v2/m1ps/`.

What the gate computes (fixed before any result; `scripts/v2_m1a.py gate`):

- **DART first-wave peak** per usable DART: window [onset − 5, onset + 35] min around the model onset, placed by
  the per-DART shift L (|L| ≤ 5 min, `inversion.best_shift`); both series de-meaned over the minutes where both
  are observed; ratio max|model| / max|observed|. A DART counts when the hindcast metric marks it usable and the
  shifted window is at least 80% observed.
- **Roles:** in-sample (the source's authors used it), held-out (they did not), unknown (Iquique: the paper that
  lists the stations is not open; reported on their own, never as held-out). The gate pools all roles.
- **Far field:** arrivals beyond 1500 km within 3%, at least 80%.
- **Gauges:** leave-one-event-out site factors fitted over the M1a events' own gauge pairs (four events, so each
  gauge's factor comes from at most three other events); K and κ as in round 3.
- **Also reported:** the sources with an explicit licence alone (Kamchatka and Iquique: two events, so below the
  4-event bar), and the sensitivity runs (Kamchatka DART-only, Satake without the horizontal term).

M1b (`scripts/v2_m1a.py m1b`) uses round 3's runs: raw USGS (`pacific_4m_sf0.985`) and the round-3 final line
(`pacific_4m_sf0.985_inv_fw_r3b`), on the same held-out DARTs (round 3's inversion DARTs are left out of both).
It reports the first-wave median, bias exp(mean ln r), σ_ln, a one-way split by event (σ between events, σ within
an event) and the shares within 20% and 50%, for all events, megathrust events and others. Megathrust means the
USGS model's slip-weighted mean rake is within 30° of 90° (fixed before any result); by that rule Simeonof counts
as megathrust, unlike round 3's "five non-megathrust events".

### Diagnosis of the DART failure, and the solver-upgrade ladder

The bar and the gate's metric are unchanged throughout: everything in this section is diagnosis. The diagnostic
numbers sit beside the gate's in `m1a*.json` (`diag_clean_obs`, `diag_snr_ge_10`) and never feed the verdict.

**Summary.** No solver upgrade closes the gap: the best step on the gate's metric is kinematic rupture timing,
+3 DARTs (33 of 55, still 4 short), and it does not hold up on cleaned records. The other steps: Kajiura filter
0, horizontal term −3, 2′ grid −5, dispersion correction 0 alone and −5 on top of (c). The 26 misses at baseline
come from four causes:

- **14: the observed record.** A one-minute spike, or a residual tide or drift, inside the 40-minute window.
  These DARTs are within 20% once the record is despiked and measured from its pre-arrival baseline.
- **6: low signal.** The first wave is less than 10 times the record's noise σ.
- **2: Iquique's two nearest DARTs.** The source is low at every DART (point 2).
- **4: model or source misses on clean records.** Kamchatka's 21418 and 52402, south of the source, and Tohoku's
  51425 and 46411, 6800–7500 km out.

On cleaned records the held-out σ_ln is 0.20 (from 0.47) and the share is 37 of 56, one short of 38. What remains
there is the Iquique source (0.50–0.77 at all seven DARTs, median 0.70) and Kamchatka's azimuthal pattern, part of
which is rupture directivity. The bar asks for σ_ln of about 0.2 with no bias, which is the in-sample level (0.18
on the gate's metric, 0.15 on cleaned records).

**1. Where the misses are.** The gate line's held-out log-ratios, broken down:

| Held-out DARTs | n | Median | Bias | σ_ln | Within 20% |
|---|---:|---:|---:|---:|---:|
| Kamchatka | 16 | 1.06 | 1.00 | 0.37 | 6 |
| Tohoku | 20 | 0.94 | 0.80 | 0.54 | 10 |
| Maule | 1 | 1.06 | — | — | 1 |
| 1500–3000 km | 9 | 0.99 | 0.95 | 0.17 | 7 |
| 3000–6000 km | 16 | 1.10 | 1.00 | 0.45 | 5 |
| 6000–9000 km | 12 | 0.81 | 0.73 | 0.60 | 5 |
| Azimuth 45–90° (NE–E) | 20 | 1.06 | 1.04 | 0.37 | 10 |
| Azimuth 135–180° (SE–S) | 6 | 0.80 | 0.60 | 0.78 | 3 |
| Azimuth 180–225° (S–SW) | 5 | 0.67 | 0.72 | 0.17 | 1 |
| First wave < 10 × the record's noise σ | 12 | 1.25 | 0.93 | 0.74 | 1 |
| First wave ≥ 10 × noise σ | 25 | 0.93 | 0.87 | 0.29 | 16 (64%) |

- **The scatter grows with distance and with falling signal.** σ_ln is 0.17 at 1500–3000 km and 0.45–0.60 beyond.
  Over all 56 DARTs it is 0.76 where the first wave is under 5 noise σ, 0.45 at 5–10, 0.21 at 10–20 and 0.29 above
  20. Among held-out DARTs, ln r correlates with the window's cross-correlation (r = 0.67) and hardly with distance
  (−0.08).
- **Kamchatka has an azimuthal pattern.** The NE Pacific DARTs (azimuth 66–80°, 4400–5600 km) come out 1.2–1.7 on
  the gate's metric; the southern ones (190–228°) come out 0.54–0.77. The in-sample 21419 (azimuth 202°, 0.71) looks
  the same on the gate's metric, but it is 0.98 on its cleaned record. On cleaned records the NE group falls to
  1.0–1.1, except 46404 (1.59; a drifting record, first wave 6 noise σ). The southern held-out DARTs stay low
  (0.57–0.84). That is the direction the rupture ran: Goldberg et al.'s rupture times run about 400 km SW from the
  hypocentre in 180 s (point 3c).
- **Tohoku's two worst held-out DARTs are record artefacts, not model misses.** 46402 (ratio 0.32) has a
  one-minute spike of −0.29 m in the window, while the first wave matches (0.114 m observed, 0.118 m modelled).
  55023 (ratio 0.13) is noise: the first wave is 1.4 noise σ and the correlation is −0.67.

**2. The observed records.** The gate's metric de-means each record over the window and takes its largest
excursion. So a single-sample spike, or a residual tide or drift across the 40 minutes, changes the "observed
peak". A diagnostic variant (`published.fw_peak_clean`; not the gate) cleans the record first:

- it removes single-sample spikes, meaning samples more than 5 robust σ from the median of their ±2-minute
  neighbourhood;
- it takes the observed baseline as a line fitted to the hour before the shifted window (the model is zero there).

The window and the shift are the same as the gate's.

| DARTs | Gate metric: within 20% | σ_ln | Cleaned records: within 20% | σ_ln | Median |
|---|---:|---:|---:|---:|---:|
| All | 30/56 (54%) | 0.43 | 37/56 (66%) | 0.24 | 0.91 |
| In-sample | 9/12 | 0.18 | 10/12 | 0.15 | 0.96 |
| Held-out | 17/37 (46%) | 0.47 | 27/37 (73%) | 0.20 | 0.92 |
| Unknown (Iquique) | 4/7 | 0.44 | 0/7 | 0.26 | 0.70 |

- **Cleaning moves DARTs both ways:** 14 into the band and 7 out of it. The 7 that leave are four Iquique DARTs,
  Kamchatka 46408 (1.21) and 51425 (0.65), and Maule 51426 (0.75).
- **It removes most of the held-out scatter:** σ_ln 0.47 → 0.20. By source:
  - Tohoku: 22 of 24 within 20% (σ_ln 0.11). Satake et al.'s static source on our 4′ grid matches the held-out
    DARTs about as well as the in-sample ones.
  - Kamchatka: 12 of 20 (σ_ln 0.25).
  - Maule: 3 of 5.
  - Iquique: low at every DART once its records are cleaned (0.50–0.77, bias 0.61). This includes the nearest one,
    32401 at 296 km (0.58, first wave 56 noise σ). That points to the source, not to propagation. Zhou et al.'s
    station list and forward model are in the paywalled paper, so we cannot check which of these DARTs they fitted.
- **With the first wave at least 10 noise σ** (the gate's metric, no cleaning): 25 of 38 within 20% over all
  roles, and 16 of 25 held-out. Below 10 noise σ: 1 of 12 held-out.

**3. The solver-upgrade ladder,** cheapest first. Steps (a) to (c) are cumulative; (d) is the baseline on the 2′
grid; (e) is the dispersion correction on top of (c). The last five rows start from the baseline (single steps,
Kajiura with dispersion, and the 2′ grid with dispersion).
All runs are on the box; steps (a) to (c) and (e) use the same 4′ grid as the baseline.

| Step | All: within 20% | Median | σ_ln | Held-out: within 20% | Median | σ_ln | Cleaned, all: within 20% | Cleaned, held-out | Cleaned σ_ln | Far field ≤ 3% | K | κ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (round 4) | 30/56 (54%) | 0.93 | 0.43 | 17/37 | 0.96 | 0.47 | 37/56 | 27/37 | 0.24 | 41/41 | 0.97 | 1.75 |
| (a) Kajiura filter | 30/55 (55%) | 0.91 | 0.43 | 17/36 | 0.92 | 0.49 | 33/55 | 24/36 | 0.23 | 41/41 | 0.97 | 1.73 |
| (b) (a) + horizontal term on every slip source | 27/55 (49%) | 0.92 | 0.44 | 16/36 | 0.94 | 0.48 | 31/55 | 23/36 | 0.25 | 42/42 | 0.97 | 1.73 |
| (c) (b) + kinematic rupture | 33/55 (60%) | 0.91 | 0.38 | 20/36 | 0.91 | 0.41 | 34/55 | 26/36 | 0.24 | 42/43 | 0.96 | 1.70 |
| (d) 2′ grid (078da236), baseline sources | 25/55 (45%) | 0.94 | 0.37 | 14/36 | 1.02 | 0.38 | 32/55 | 22/36 | 0.27 | 39/39 | 0.96 | 1.75 |
| (e) (c) + far-field dispersion correction | 28/55 (51%) | 0.87 | 0.38 | 18/36 | 0.88 | 0.39 | 29/55 | 21/36 | 0.23 | 42/43 | 0.96 | 1.70 |
| Horizontal term only | 28/56 (50%) | 0.94 | 0.43 | 15/37 | 0.96 | 0.47 | 34/56 | 25/37 | 0.25 | 42/42 | 0.97 | 1.75 |
| Kinematic rupture only | 31/55 (56%) | 0.91 | 0.41 | 18/36 | 0.93 | 0.44 | 35/55 | 27/36 | 0.23 | 41/42 | 0.96 | 1.69 |
| Dispersion correction only | 30/55 (55%) | 0.84 | 0.36 | 18/36 | 0.83 | 0.38 | 25/55 | 17/36 | 0.22 | 41/41 | 0.97 | 1.75 |
| Kajiura + dispersion | 29/55 (53%) | 0.82 | 0.37 | 19/36 | 0.82 | 0.40 | 25/55 | 17/36 | 0.21 | 41/41 | 0.97 | 1.73 |
| 2′ grid + dispersion correction | 30/55 (55%) | 0.85 | 0.31 | 20/36 | 0.83 | 0.31 | 25/55 | 17/36 | 0.22 | 39/39 | 0.96 | 1.75 |

By source (within 20%: gate metric / cleaned records; median on the gate metric):

| Step | Kamchatka (20) | Tohoku (24) | Iquique (7) | Maule (5) |
|---|---|---|---|---|
| Baseline | 8 / 12, 1.08 | 14 / 22, 0.92 | 4 / 0, 0.81 | 4 / 3, 0.97 |
| (a) Kajiura | 9 / 13, 1.03 | 13 / 17 of 23, 0.90 | unchanged | 4 / 3, 0.97 |
| (b) + horizontal | 6 / 11, 1.11 | 13 / 17 of 23, 0.90 | unchanged | 4 / 3, 1.02 |
| (c) + kinematic | 9 / 14, 1.16 | 16 / 17 of 23, 0.85 | unchanged | 4 / 3, 1.02 |
| (d) 2′ grid | 6 / 9, 1.09 | 13 / 19 of 23, 0.94 | 2 / 1, 0.76 | 4 / 3, 0.95 |
| (e) (c) + dispersion | 12 / 17, 1.06 | 9 / 9 of 23, 0.78 | 3 / 0, 0.76 | 4 / 3, 1.00 |
| Horizontal only | 6 / 9, 1.17 | unchanged | unchanged | 4 / 3, 1.03 |
| Kinematic only | 8 / 15, 1.12 | 15 / 17 of 23, 0.88 | unchanged | 4 / 3, 0.97 |
| Dispersion only | 13 / 13, 0.99 | 10 / 9 of 23, 0.78 | 3 / 0, 0.76 | 4 / 3, 0.95 |
| 2′ grid + dispersion | 13 / 14, 0.98 | 10 / 7 of 23, 0.73 | 3 / 1, 0.79 | 4 / 3, 0.96 |

"Unchanged" means the step does not touch that source:

- Iquique is an initial sea surface, so the Kajiura filter, the horizontal term and rupture timing do not apply.
- Satake et al. already use the horizontal term, so "horizontal only" leaves Tohoku unchanged.
- Lorito et al. give no rupture times, so the kinematic step leaves Maule static.

Tohoku's n drops to 23 in some steps because one DART (21416) falls just below the gate's 80% window coverage
(80.5% → 78%) when its model onset moves a minute.

What each step does:

- **(a) Kajiura filter** (`kajiura.py`): 1/cosh(kh) applied to the Okada field, with depth levels interpolated in
  log depth. It applies to slip sources only.
  - On the gate: neutral (30 of 55).
  - On the sources: it trims Tohoku's initial peak from 17.7 to 13.4 m (the trench spike is about 21 km wide,
    over about 7 km of water) and Kamchatka's from 3.51 to 3.43 m.
  - On cleaned records it costs Tohoku 4 DARTs.
  - Satake et al. did not filter, so filtering their slip departs from the model they inverted with.
- **(b) Horizontal term on every slip source** (Tanioka & Satake 1996; Kamchatka and Maule, since Satake already
  has it): −3. It raises Kamchatka's ratios by about 8% (its initial peak from 3.51 to 3.95 m) and Maule's by about
  5% (4.61 to 4.88 m). Neither author used the term, and the result is worse on both metrics.
- **(c) Kinematic rupture** (`hindcast.KinematicSource`, linear slip ramps; the solver adds each step's uplift
  increment): +3 on the gate (33 of 55; held-out 20 of 36, σ_ln 0.41); alone, on the baseline, +1 (31 of 55).
  - **Kamchatka** uses the FSP's own rupture times and rise times (2–58 s, median 26 s). The rupture runs about
    400 km SW from the hypocentre in 180 s, and the slip lasts until 275 s. Directivity raises Kamchatka's southern
    DARTs by 8–23% on cleaned records (21418: 0.71 → 0.84; 52402: 0.78 → 0.87; 51425: 0.65 → 0.80), and its
    cleaned count goes from 12 to 15 of 20.
  - **Tohoku** is an approximation from the paper: a 2 km/s front from the hypocentre, with each subfault's slip
    spread evenly over 150 s, because SRCMOD's file has only the summed slip of the five 30-s windows. It lowers
    Tohoku's far-field ratios by about 4%. On the gate's metric that brings two over-predicted DARTs into the band
    (46403: 1.26 → 0.90; 46409: 1.28 → 0.97) and pushes two others out (46404: 0.87 → 0.77; 21401: 0.81 → 0.79).
    On cleaned records those two were not high (0.92 and 0.81), so the cut costs 4 DARTs (21 → 17 of the same
    23).
  - So the +3 is not robust: on cleaned records step (c) gives 34 of 55, against the baseline's 37 of 56.
- **(d) 2′ grid** (`pacific_2m_r3.npz`, 078da236; dt 5 s, 17,280 steps; baseline sources): −5 on the gate (25 of
  55; held-out 14 of 36, median 1.02, σ_ln 0.38) and −5 on cleaned records (32 of 55, σ_ln 0.27).
  - The finer grid has less numerical dispersion, so the leading waves at far DARTs come out higher. On cleaned
    records they rise by about 8% at Tohoku (the narrowest source), 4% at Kamchatka, 3% at Iquique and 1% at
    Maule. At 4′ the scheme's numerical dispersion stands in for part of the physical dispersion that a long-wave
    model lacks; so the 4′ grid's good Tohoku numbers are partly a cancellation.
  - A few DARTs change a lot. Tohoku's 51407 off Hawaii goes from 0.99 to 1.92 on its cleaned record, presumably
    because of the island chain near the station, which 2′ resolves better (not checked).
  - The in-sample DARTs hardly move (9 of 12 on both grids; σ_ln 0.16 at 2′, 0.18 at 4′).
  - With the dispersion correction (now for the 2′ scheme's own numerical dispersion), the 2′ runs give 30 of 55
    and the lowest gate σ_ln of the ladder (0.31). But they get there by trading sources again: Kamchatka 13 of 20,
    Tohoku 10 of 23 (median 0.73).
- **(e) Far-field dispersion** (`published.dispersion_delay`, `apply_delay`). It is a frequency-dependent delay
  applied to the model's DART series. The delay is the physical dispersion minus the 4′ scheme's own numerical
  dispersion, both from the exact relations (Newton for the physical one; bisection on the 2-D C-grid relation for
  the numerical one). It is integrated along the great circle, over deep water only (h ≥ 1000 m: on shelves and
  under land the grid relation does not apply).
  - It lowers the first-wave peaks by about 10% (median 0.93 → 0.84 alone) and σ_ln from 0.43 to 0.36. The share
    stays at 30 of 55 alone and drops to 28 of 55 on top of (c).
  - It brings Kamchatka into the band (8 → 13 of 20; its far DARTs were high) and moves Tohoku out of it (14 → 10;
    on cleaned records 22 → 9).
  - Satake et al. inverted with linear long waves, which do not disperse. So their slip already absorbs whatever
    dispersion did to the in-sample DARTs, and adding dispersion on our side only counts it twice.
  - Elastic loading and seawater compressibility (Watada et al. 2014; Allgeyer & Cummins 2014) mainly slow the far
    field by about 1%. The speed factor 0.985 already takes that up (far-field arrivals 41 of 41 within 3%, median
    −0.1%). Their effect on the leading wave's amplitude is a small phase change, below this check's 10%.

**4. What explains the gap.**

- **The gate's record processing is the largest single cause:** 14 of the 26 baseline misses are within 20% on the
  cleaned record. These include Tohoku's 46402, where the spike takes the ratio from 0.83 (cleaned) to 0.32.
- **Low signal accounts for 6 more:** at under 10 noise σ, the 20% test measures the noise.
- **On cleaned records, what is left** is the Iquique source (0 of 7 within 20%, median 0.70) and Kamchatka's
  southern DARTs, part of which the authors' own rupture timing restores.
- **Solver upgrades shift the median by a few percent each way** (Kajiura −2%, timing −2 to −4% at Tohoku,
  2′ grid +1 to +8%, dispersion −10%) without lowering the cleaned scatter: held-out σ_ln stays at 0.18–0.20 on
  the 4′ grid, and is 0.25 on the 2′.
- **The grid is not the limit.** The 2′ grid scores below the 4′ one (25 against 30 on the gate's metric, 32
  against 37 cleaned). Its leading waves are higher where the 4′ scheme's numerical dispersion had stood in for
  physical dispersion.

Seen after the results, so only a hypothesis: "use the rupture timing the source file gives, and nothing the file
does not give" (Kamchatka kinematic, the other three as in the baseline) would score 30 of 56 on the gate's metric
and 40 of 56 (71%) on cleaned records. Any such rule chosen now would have to be tested on events the gate has not
seen.

**5. Recommendation** (for the lead; nothing here changes the gate):

1. **M1a stands as failed** on the DART share (30 of 56), with the gap explained above. No solver step closes it.
2. **Don't adopt (a), (b) or (e) for published sources.** Each makes our forward model differ from the one the
   source was inverted with, and none helps on both metrics.
3. **A rule for future published sources: match the authors' forward model.** That means rupture timing where the
   file has it, the horizontal term where the authors used it, and no Kajiura filter or dispersion unless they used
   them. If the lead adopts it, fix it before any new event is scored.
4. **Fix the record processing in the first-wave metric.** Despike, and take the baseline from the pre-arrival hour.
   It is the largest single cause, and the defect is in how we read the observations, not in the physics. But it
   changes the gate's metric after seeing the results, so it is the maintainer's decision. On its own it gives
   37 of 56 (one short). With the rule in item 3 the cleaned figure is 40 of 56 (Tohoku stays static, since its
   file has no rupture times), but that combination was found after the results.
5. **Iquique:** decide whether to keep Zhou et al. 2019. Its station list is not open, and it is 30% low at every
   DART on cleaned records. Or look for a second Iquique source with an open station list.

The lead's answers are decision 16, above.

### Station residuals of the M1a runs (calibration export, not a gate)

The lead asked for this on 2026-12-18. The oracle agent will use it to calibrate the synthetic world's
station-discrepancy term: amplitude, temporal correlation and arrival-time shift. The command is
`scripts/v2_m1a.py residuals`. It reads the round-4 baseline runs (`pacific_4m_sf0.985_pub`) and writes two files:

- the series, to `runs/v2/m1/residuals_m1a.npz` (git-ignored; 1,389,273 bytes, SHA-256 `e5b009b5b713…` on the
  box);
- a summary, to `data/v2/m1/residuals_m1a_summary.json` (committed, 92 KB; schema
  `tsunamisim-v2-m1a-residuals/1`; SHA-256 `007220edaa0f…`).

Each series carries its sample interval, window, baseline kind, time shift, noise σ and SNR.

**Definitions.** Residual = model − observed, on a cleaned observed record (`published.clean_window`). Cleaning
removes spikes as in metric (i). The baseline is a straight line fitted to the hour before the window when at
least 20 minutes of it are observed; otherwise it is the median of the window's first 10 observed samples. The
"shifted" variants move the observed series by the station's shift before differencing. Correlation times come
from the residual's autocorrelation (`published.acf_times`, gaps skipped pairwise): the e-folding time is the
first lag below 1/e, and the zero crossing is the first lag at or below 0, both interpolated linearly.

- **DARTs:** the 37 held-out DARTs of M1a that the gate counted, on 1-min samples.
  - Window: the metric's window [t_m0 − 10, t_m0 + 120] min, with the first-wave window [t_m0 − 5, t_m0 + 35]
    summarised on its own.
  - Shift: the arrival cross-correlation lag (± 20 min) where it is resolved, otherwise the first-wave shift.
  - SNR: the cleaned first-wave peak over the record's noise σ before the origin (the σ that
    `metrics.dart_observed_series` returns). For gauges, the noise σ comes from the despiked day before the origin.
- **Gauges:** the 58 pairs of the M1a gauge criterion (observed H2 ≥ 0.3 m).
  - Each gauge stays on its own sampling: 48 at 60 s, 6 at 120 s, 1 at 180 s, 1 at 300 s and 2 at 360 s. The
    1-min model is interpolated to the gauge's times and multiplied by the gauge's leave-one-event-out site factor.
  - Window: the truth window [T_onset, T_onset + 12 h], clipped to the 24-h run. The pre-window baseline uses
    60 minutes' worth of samples.
  - Shift: the cross-correlation lag over the first 120 min, within ± 20 min.
  - Two gauges are below 80% coverage: `coops:1770000` at 0.70 and `ioc:call` at 0.00. One gauge has no e-folding
    time.
- **Arrivals:** the 41 far-field (> 1500 km) DART arrival errors of M1a, all roles. Each is given as model −
  observed in seconds (−60 × lag) and as a percentage of the observed travel time.

| Quantity (median, p25–p75) | DARTs, 2-h window | DARTs, first wave | Gauges |
|---|---:|---:|---:|
| n | 37 | 37 | 57 |
| e-folding time, min | 1.56 (0.87–4.06) | 1.82 (1.31–4.22) | 3.61 (2.82–5.99) |
| e-folding time after the shift, min | 1.44 (0.87–2.91) | 2.30 (1.42–4.38) | 3.62 (2.67–6.03) |
| first zero crossing, min | 4.85 (1.63–10.76) | 4.55 (1.94–7.46) | 5.27 (4.33–11.24) |
| first zero crossing after the shift, min | 4.85 (1.64–14.83) | — | 5.38 (4.18–11.72) |
| SNR | 19.9 (8.7–29.1), first wave | | 29.7 (19.5–47.8) |
| rms residual / rms observed | 0.85 (0.67–1.09) | | 1.26 (1.11–1.54) |
| same, after the shift | 0.84 (0.62–1.05) | | 1.25 (1.10–1.50) |

Far-field arrivals (n = 41): model − observed median −14.6 s, mean +11.7 s, standard deviation 143.6 s. As a share
of travel time: median −0.10%, standard deviation 0.68%.

- **Correlation times are short.** At DARTs the residual decorrelates in about 1.5–2.3 min (e-folding) and
  crosses zero at about 4.5–4.9 min. At gauges the figures are 3.6 min and 5.3 min; part of that comes from
  coarser sampling, since a 2–6-min interval sets a floor. Shifting barely changes the gauge numbers, so the
  gauge residual is not mainly a timing error.
- **Size.** At DARTs the residual's rms is 0.85 of the observed rms. At gauges it is larger than the signal
  (1.26), even after site factors: the 4′ grid does not resolve harbour response wave by wave.
- **Arrival times.** Far-field arrival residuals scatter by about 2.4 min (σ 144 s), or 0.7% of travel time, with
  almost no bias.

### Sources (step 1)

The search covered SRCMOD (all models for our 15 events), the USGS ScienceBase data releases, Zenodo and NOAA
NCTR. Pages were fetched with the build User-Agent and no login. A source counts as tsunami-constrained when its
authors inverted DART and/or gauge waveforms for it. Choice by availability and licence, and within a paper the
model the authors prefer, fixed before any run.

| Event | Source (model) | Data the authors inverted | Licence | In-sample DARTs |
|---|---|---|---|---|
| 2025 Kamchatka Mw 8.8 | Goldberg et al. 2026 (SRL 98, 250–259), joint teleseismic + DART model | 64 body + 65 surface waves, 4 DARTs | CC0-1.0 (USGS data release 10.5066/P1TCNVVL) | 21414, 21415, 21416, 21419 (`dart_waves.json`) |
| 2014 Iquique Mw 8.2 | Zhou et al. 2019 (JGR 124, 6737–6750), adjoint-state inversion of the initial sea surface, TRI start | tsunami waveforms (DARTs and gauges; station list in the paywalled paper) | CC-BY-4.0 (Zenodo 2833419) | unknown |
| 2011 Tohoku Mw 9.0 | Satake et al. 2013 (BSSA 103, 1473–1492), final 55-subfault model (SRCMOD s2011TOHOKU03SATA) | 53 tsunami waveforms (4 DARTs, ocean-bottom pressure, GPS buoys, gauges) | none stated; redistributed at the maintainer's decision of 2026-12-18 | 21418, 21401, 21419, 21413 (Table 1) |
| 2010 Maule Mw 8.8 | Lorito et al. 2011 (Nat. Geosci. 4, 173–177), average model (SRCMOD s2010MAULEC01LORI) | 15 gauges + 4 DARTs, jointly with InSAR, GPS, land-level changes | none stated; redistributed at the maintainer's decision of 2026-12-18 | 32412, 51406, 51426, 54401 (Suppl. Table S2) |

All five are pinned in `data/v2/hindcast/published_sources.json` (URL, citation, licence or terms, SHA-256 of
every file). The files a run reads are in the repository under `data/v2/published/` (1.68 MB, Iquique's 1.37 MB
included; decision D4, a self-contained bundle). `fetch` re-downloads from the source URLs only to re-verify the
pins; the release archives and Iquique's two alternative results are pinned for that check but not bundled. Also
pinned, as sensitivity runs only: Goldberg et al.'s DART-only Kamchatka model (same release), and Satake et al. with
the horizontal-motion term off.

SHA-256 of the files the runs read (all others are in the manifest):

| File | Bytes | SHA-256 |
|---|---|---|
| `Teleseismic_and_DART_Model/us6000qw60.fsp` (Kamchatka) | 49,179 | `5d66eb62ee88ab7c588073bc2f234d98f3a48940b06c93ba696263b7fdc6737e` |
| `DART_Only_Model/us6000qw60.fsp` (Kamchatka, sensitivity) | 49,169 | `cc166918222038756cb11e73e53ae5ee3fd132b8a2945f6882b91d296a214348` |
| `src_TRIstart.txt` (Iquique) | 1,370,506 | `ed9501353d4b…` |
| `s2011TOHOKU03SATA.fsp` (Tohoku) | 24,386 | `cf4867166ee7…` |
| `s2010MAULEC01LORI.fsp` (Maule) | 172,456 | `7505e8476535…` |

Not found as machine-readable, tsunami-constrained models: Kuril 2006/2007 (Fujii & Satake 2008), Illapel 2015,
Maule (Fujii & Satake 2013), Samoa 2009, Chignik 2021, Simeonof 2020, Haida Gwaii 2012. The Kamchatka records on
Zenodo are geodetic or seismic only. NOAA NCTR's unit-source inversions are public domain but are themselves
3-DART inversions, so they belong with M1b, not M1a.

#### SRCMOD's terms, and the maintainer's decision

SRCMOD does not state a licence or redistribution terms. Its "About" page (archived) says:

> USAGE : Each user of the data and meta-data of the SRCMOD-database should verify that the given data are
> appropriate and accurate enough for the particular application/study. [...] If you find this database of
> earthquake rupture models useful and you utilize it somehow for research or educational purposes, We would be
> more than grateful if you acknowledge this website appropriately. Please cite the following paper: Mai, P.M. and
> Thingbaijam, K.K.S. (2014). SRCMOD: An online database of finite-fault rupture models. Seismological Research
> Letters, 85(6), pp.1348-1357.
>
> DISCLAIMER : While some models have been extracted from publications, most of the data were kindly sent to us in
> electronic format by the authors. [...]

Both model pages say "Data source : Downloaded from publicly accessible website." So the files are public and the
site asks for a citation, but nothing grants redistribution. **Maintainer's decision (2026-12-18): they are
bundled**, because the project ships all public data it uses, so anyone can rerun the task exactly. Their manifest
entries carry the licence "no explicit licence; redistributed at the maintainer's decision of 2026-12-18"
(`licence_explicit: false`), SRCMOD's terms quoted (`terms_text`), the citations of the paper and of SRCMOD, the URLs
and the SHA-256s.

### Parsing and checks (step 2)

`ffm.parse_fsp` now reads SRCMOD files as well as USGS ones: SRCMOD gives the top-centre of each subfault (moved
half a width down dip to the centre), multi-space column headers, and often one rake in the header (`Mech: RAKE`)
instead of a column. The Iquique source is an initial sea surface on a 0.5′ grid (`published.read_eta_grid`),
interpolated bilinearly onto the run grid. `scripts/v2_m1a.py check` writes `runs/v2/m1/m1a_sources.json`.

| Source | Subfaults | Max slip | Moment (rigidity) | Paper / file | 4′ initial surface max / min | Okada at 0.02° max / min |
|---|---|---|---|---|---|---|
| Kamchatka, joint | 465 | 20.8 m | 1.90e22 N m (40 GPa), Mw 8.79 | 2.18e22, Mw 8.83 (header, layered rigidity) | 3.51 / −1.73 m | 3.52 / −1.73 m |
| Kamchatka, DART-only (sens.) | 465 | 25.7 m | 1.91e22 N m (40 GPa) | 2.19e22, Mw 8.83 (header) | 4.84 / −3.09 m | 4.90 / −3.10 m |
| Iquique, TRI start | sea surface | — | — | grid 1.23 / −1.03 m | 1.21 / −0.97 m | — |
| Tohoku, Satake | 55 | 69.1 m | 4.17e22 N m (40 GPa), Mw 9.01 | 4.2e22, Mw 9.0, max slip 69 m | 17.7 / −7.1 m (with the horizontal term) | — |
| Tohoku, Satake, vertical only (sens.) | 55 | 69.1 m | same | uplift > 10 m above subfault 0F | 10.2 / −10.3 m | 10.4 / −10.6 m |
| Maule, Lorito | 200 | 18.8 m | 1.55e22 N m (30 GPa), Mw 8.73 | Mw 8.8, max slip 18.8 m; SRCMOD page 1.78e22 | 4.61 / −1.21 m | 4.62 / −1.21 m |

- **Moments match where the paper states them at a given rigidity:** Satake 4.17e22 against 4.2e22 at 40 GPa. The
  Kamchatka header moment uses the FSP's layered rigidity (higher at depth), so 40 GPa gives 13% less; the slips,
  which are what Okada uses, are the file's. Lorito's 1.55e22 at the paper's 30 GPa is 13% below the SRCMOD page's
  1.78e22 (Mw 8.73 against 8.8); the slips match Supplementary Table S1 exactly.
- **Peak uplift:** Satake's paper states only "> 10 m" (vertical, above the trench-side subfault 0F): we get
  10.4 m. The −10.6 m minimum sits just seaward of the surface-breaking trace, where Okada's uplift jumps by about
  slip × sin(dip); it is not a broad subsidence (the paper's offshore subsidence elsewhere is about 1.5–2 m). The
  other papers do not state a peak.
- **The 4′ grid keeps the peaks** (within 1–2% of the 0.02° Okada field), except the Tohoku trench step.
- **Satake's own forward model is the same kind as ours:** linear long waves on a 2′ grid for the DARTs, Okada plus
  the Tanioka–Satake horizontal term, no Kajiura filter, rise time 30 s, five 30-s windows behind a 2 km/s rupture
  front. So for Tohoku the differences from the paper are the grid (4′ against 2′) and the rupture timing.
- **Source widths and dispersion:** the widths of the half-maximum region of each initial surface (minor axis) are
  Kamchatka 76 km, Iquique 39 km, Maule 52 km, Tohoku 21 km with the horizontal term (a narrow spike near the
  trench) and 57 km without. Glimsdal et al.'s (2013, NHESS 13, 1507–1526) dispersion number τ = 6 h² ℓ / L³
  (h = 4 km, ℓ = 1000 km) is then about 10 for the Tohoku spike, 1.6 for Iquique, 0.7 for Maule, 0.5 for Tohoku
  without the horizontal term and 0.2 for Kamchatka: the narrower the source, the sooner a non-dispersive model
  overpredicts the leading wave. The ladder's dispersion check (step e, in the diagnosis above) bears this out for
  Tohoku, the narrowest source: it lowers Tohoku's ratios the most. But Satake et al. inverted with a non-dispersive
  model, and with the correction Tohoku moves out of the band, not into it.

#### Two problems in the SRCMOD files

- **Satake 03SATA: the two shallow columns are placed 12.5 km off.** The file says "top-center", but the two
  25-km-wide columns next to the trench (rows 0* and 1*) are listed at their centres: read as top-centres, their
  corners are 12.5 km down dip of the paper's Table 2 and their tops sit at 1.74 and 5.22 km instead of 0 and
  3.5 km. Read as centres (`fsp_fix: {"centre_rows_dz_km": 25.0}` in the manifest entry), all 55 corners match
  Table 2 within 3 km (median 0.4 km), and the tops are 0, 3.5, 7, 15.6 and 26 km as in the paper. Satake's rupture
  has five 30-s time windows; we use the summed slip at once (the far field does not resolve 2.5 minutes of rupture;
  near-field timing may).
- **Lorito 01LORI has one rake (111.2°), where the paper has three block rakes** (106.3°, 112.7°, 116.5°,
  Supplementary Table S1). The difference in the vertical uplift is small (the rake changes the dip-slip component
  by at most cos(5°) − 1, under 0.5%, and adds a strike-slip component of up to sin(5°) ≈ 9% of the slip, which
  barely moves the sea floor up or down). Positions match Table S1 to 15 m and depths and slips exactly.

### Compute and reproduce (round 4)

Box (c7i.16xlarge), code at 6a74daf: six 4′ runs (four M1a sources, two sensitivity variants), 6 workers × 10
threads, `--block-rows 8`.

```sh
python -I scripts/v2_m1a.py fetch                  # optional: re-verifies the bundled files against their sources
python -I scripts/v2_m1a.py check                  # moments, peaks -> runs/v2/m1/m1a_sources.json
python -I scripts/v2_m1a.py run --workers 6 --threads 10 --block-rows 8
python -I scripts/v2_m1a.py gate                   # -> runs/v2/m1/m1a.json, m1a.md
python -I scripts/v2_m1a.py m1b                    # needs round 3's runs and selection.json -> m1b.json, m1b.md
python -I scripts/v2_m1a.py residuals              # -> runs/v2/m1/residuals_m1a.npz, data/v2/m1/residuals_m1a_summary.json
```

The diagnosis (code at 525202b). The 4′ ladder ran as five jobs at once, 3 workers × 4 threads each; each run took
1637–1685 s for 8640 steps. Runs that a switch does not change share the baseline's directory: for example
Iquique in every step, and Tohoku under `--horizontal-all`. The 2′ baseline ran as 4 workers × 4 threads,
alongside another job on the box: 4080–4192 s per run for 17,280 steps. The gates read the runs:

```sh
python -I scripts/v2_m1a.py run --kajiura --sources <Kamchatka>,<Tohoku>,<Maule>      # (a)
python -I scripts/v2_m1a.py run --kajiura --horizontal-all --sources <Kamchatka>,<Maule>   # (b)
python -I scripts/v2_m1a.py run --kajiura --horizontal-all --kinematic --sources <Kamchatka>,<Tohoku>   # (c)
python -I scripts/v2_m1a.py run --grid raw/v2/grids/pacific_2m_r3.npz --workers 4 --threads 4   # (d)
python -I scripts/v2_m1a.py gate --kajiura                                  # -> m1a_pacific_4m_kj_sf0.985_pub.json
python -I scripts/v2_m1a.py gate --kajiura --horizontal-all --kinematic     # (c)
python -I scripts/v2_m1a.py gate --kajiura --horizontal-all --kinematic --dispersion   # (e)
python -I scripts/v2_m1a.py gate --grid raw/v2/grids/pacific_2m_r3.npz      # (d)
python -I scripts/v2_m1a.py gate --dispersion                             # baseline + dispersion -> m1a_disp.json
python -I scripts/v2_m1a.py gate --m1-dir <elsewhere>                      # baseline with the diagnostics, without
                                                                           # overwriting the round-4 m1a.json
```

Every gate output carries the gate's metric, plus the cleaned-record and SNR ≥ 10 diagnostics, under `lines.m1a`.
The verdict is computed from the gate's metric only.

## Round 3 (2026-12-18): timing, first-wave inversion, richer basis, Tier-1 gauge bar

**Verdict: the gate still does not pass.** With the Tier-1 gauge bar, four of six criteria pass. The two DART
amplitude criteria fail.

Final line: first-wave inversion with per-DART shifts (step 1) on the step-2 basis (split top band, two rake
components per patch). β = 0.1 and 4′ throughout.

| Criterion | Threshold | Result | |
|---|---|---|---|
| Events | ≥ 15 | 15 | pass (at the threshold; no V1 event left to add) |
| Held-out DART peaks within 20% | ≥ 2/3 | 26 of 82 (32%) | **fail**: 29 more would be needed |
| Held-out DART median peak ratio | 0.8–1.25 | 0.67 | **fail**: 16% below the band |
| Far-field (> 1500 km) held-out arrivals within 3% | ≥ 80% | 45 of 46 (98%), median −0.4% | pass |
| Gauge Aida K, LOEO site factors | 0.8–1.25 | 0.99 (82 pairs) | pass (near 1 by construction) |
| Gauge Aida κ, LOEO site factors | ≤ 2.0 (Tier-1 bar, decision 9) | 1.98 | pass, with almost no margin |

- **Timing was part of the problem.** Removing it fixes the inversion's own fits, but the held-out DARTs improve
  only from 0.55 to 0.67 (step 1: 0.64).
- **The gate's 2-hour peak window is a large part of what remains.** Over the first wave alone, the final line's
  held-out median is 0.82 (34 of 82 within 20%), and the raw USGS sources' is 0.93. The observed maximum within two
  hours is often a later wave that the 4′ linear model underpredicts.
- **The 2/3-within-20% criterion fails on scatter under every variant tried**, including first-wave peaks.

### Step 1a: lag diagnosis (`scripts/v2_m1.py lags`)

The hypothesis to test: least squares shrinks amplitudes when the modelled and observed waves are a few minutes apart.
For every usable DART of the raw-USGS runs, `lags` records:

- the metric's lag (cross-correlation over the arrival window, ±20 min);
- the first-wave lag L (window [onset − 5, onset + 35] min, integer |L| ≤ 5 min, `inversion.best_shift`);
- the peak ratio over the first wave, at lag 0 and with the lag removed;
- the "LS-scaled" peak ratio: the peak that a one-parameter least-squares fit of the model to the observation would
  give (c × max|m| / max|o| with c = ⟨m, o⟩ / ⟨m, m⟩), over the round-2 window at lag 0, and over the first wave at
  lag 0 and at L.

Raw-USGS runs, medians:

| DARTs | n | \|lag\| (metric) | \|lag\| ≥ 2 min | Corr. first wave, lag 0 → L | LS-scaled peak: 70-min window, lag 0 | first wave, lag 0 | first wave, at L | Peak ratio: gate window (2 h) | first wave | first wave, at L |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| Inversion | 35 | 2.3 min | 57% | 0.57 → 0.78 | 0.41 | 0.52 | 0.79 | 0.72 | 0.79 | 0.81 |
| Held out | 81 | 1.4 min | 42% | 0.53 → 0.82 | 0.40 | 0.53 | 0.80 | 0.71 | 0.93 | 0.94 |

What this shows:

1. **The hypothesis holds for the inversion.** Typical offsets are 1–3 min, and they cost a least-squares fit a lot.
   A one-parameter fit of the raw-USGS model gives 0.41 of the observed peak over the round-2 window. Over the first
   wave it gives 0.52, and once the lag is removed, 0.80. That is the shrinkage that held the round-2 inversion low.
2. **It does not explain the gate's peak ratios.** Peak ratios hardly depend on the lag (0.93 to 0.94 on the
   held-out first waves), because a peak is a peak wherever it falls in the window.
3. **The 2-hour gate window does.** Over the first wave the raw USGS sources are nearly unbiased on the held-out
   DARTs (median 0.93). Over the gate's window (onset − 10 to onset + 120 min) the median drops to 0.71, because the
   observed maximum is often a later wave (reflections, shelf and edge waves) that the 4′ linear model
   underpredicts. Even over the first wave, though, only 35% of held-out peaks are within 20%: the scatter, not the
   bias, is what the 2/3 criterion fails on.

### Step 1b: first-wave inversion with per-DART shifts

Rules, fixed and committed (f31788a) before any held-out comparison:

- the same inversion DARTs, patches (3 bands × 10 columns), smoothing (β = 0.1) and NNLS as round 2;
- window: the first wave, [onset − 5, onset + 35] min, onset from the raw-USGS model;
- each inversion DART's observed window is taken at t + L, where L is the integer lag, |L| ≤ 5 min, that maximises
  the correlation of its observed first wave with the raw-USGS model there (ties to the smaller |L|). The shifts are
  fixed before the NNLS. 4 of the 34 shifts sit at the ±5 min bound (Pisco 32401, Simeonof 46409, Chignik 46402,
  Kamchatka M7.8 21416).

| Line | VR on inversion DARTs (median) | Held-out within 20% | Median ratio | Far-field arrivals ≤ 3% | K (LOEO) | κ (LOEO) |
|---|---:|---:|---:|---:|---:|---:|
| Round 2 (70-min window, no shift) | 0.65 | 22/82 (27%) | 0.55 | 52/52 | 0.99 | 1.90 |
| Round 3 step 1 (first wave, shifted) | 0.78 (first-wave window) | 24/81 (30%) | 0.64 | 46/49 (94%) | 1.00 | 1.92 |
| Raw USGS (secondary) | – | 16/81 (20%) | 0.71 | 43/45 | 0.99 | 1.90 |

The VRs are over different windows (a 40-min window is easier to fit than a 70-min one), so they are not directly
comparable. The fits to the inversion DARTs improve a lot (Kuril 0.55 → 0.94, Pisco 0.41 → 0.96, Simeonof 0.30 →
0.89), and the held-out median rises from 0.55 to 0.64 (Tohoku 0.52 → 0.71, Haida Gwaii 0.77 → 0.90). It stays below
0.8, so step 2 was run. Over the first wave alone the held-out median of this line is 0.75 (27 of 81 within 20%).

### Step 2: split top band and two rake components (basis r3b)

Rules, fixed and committed (32cb2f8) before its results:

- the shallowest third of the fault (by area) is split into two bands of equal area: band edges at area quantiles
  1/6, 1/3 and 2/3, so 4 bands × 10 columns = 40 patches per event (all 15 events have 40);
- each patch has two slip components, at its USGS mean rake − 45° and + 45°, both ≥ 0, so the rake can move by
  up to ± 45° patch by patch;
- each component is smoothed on its own with the same Laplacian and the same rule for λ (β = 0.1);
- the step-1 window and shifts (the shifts depend only on the raw-USGS model, so they are the same).

This needs 1200 new Green's-function runs (8383 s on the box). The inversion DARTs are now fit closely (median VR
0.89; Maule 0.99, Kuril 0.95, Tohoku 0.89 with 21418 at 0.81). The held-out DARTs improve only a little:

| Line | VR on inversion DARTs (median) | Held-out within 20% | Median ratio | First-wave median (within 20%) | Far-field ≤ 3% | K | κ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Step 1: first wave, shifted | 0.78 | 24/81 (30%) | 0.64 | 0.75 (27/81) | 46/49 | 1.00 | 1.92 |
| Step 2: + split band, rake components | 0.89 | 26/82 (32%) | 0.67 | 0.82 (34/82) | 45/46 | 0.99 | 1.98 |

Per event (final line):

| Event | Mw inv / USGS | VR | Held-out | Median | Within 20% | Far-field ≤ 3% |
|---|---|---:|---:|---:|---:|---:|
| Kuril Islands | 8.32 / 8.31 | 0.95 | 8 | 0.27 | 0 | 3/3 |
| Pisco | 8.36 / 8.10 | 0.98 | 2 | 0.24 | 0 | – |
| Samoa | 7.83 / 7.98 | 0.30 | 7 | 0.17 | 0 | 1/1 |
| Maule | 8.89 / 8.82 | 0.99 | 3 | 0.92 | 2 | 1/1 |
| Tohoku | 9.11 / 9.03 | 0.89 | 21 | 0.69 | 8 | 19/19 |
| Haida Gwaii | 8.13 / 7.86 | 0.88 | 5 | 0.81 | 2 | 1/1 |
| Santa Cruz Is. | 8.13 / 7.91 | 0.94 | 3 | 0.74 | 1 | 1/1 |
| Iquique | 8.25 / 8.05 | 0.72 | 4 | 0.40 | 1 | – |
| Illapel | 8.34 / 8.23 | 0.95 | 3 | 0.66 | 0 | 3/3 |
| Simeonof | 7.99 / 7.82 | 0.91 | 1 | 0.33 | 0 | – |
| Chignik | 8.16 / 8.12 | 0.74 | 3 | 0.70 | 1 | – |
| Sand Point | 7.89 / 7.16 | 0.57 | 1 | 0.17 | 0 | – |
| Kamchatka | 8.81 / 8.91 | 0.89 | 17 | 0.89 | 11 | 15/16 |
| Kamchatka M7.8 | 7.79 / 7.72 | 0.85 | 3 | 0.62 | 0 | 1/1 |
| Rat Islands | 7.26 / 7.34 | 0.21 | 0 | – | – | – |
| **Pooled** | | **0.89** | **82** | **0.67** | **26 (32%)** | **45/46** |

The Kuril case shows the window effect most clearly: the inversion fits all three of its DARTs' first waves at
0.94–1.04, yet the forward run's gate-window peak at 46402 is 0.22 of the observed one, and its 8 held-out DARTs
have a median of 0.27. The observed records there reach their maximum after the first wave, within the 2-hour window.

### Gauges under the Tier-1 bar (decision 9)

The gauge criterion is now K ∈ [0.8, 1.25] and κ ≤ 2.0 (decision 9). Every line passes it, with little margin
on κ: round 2 1.90, step 1 1.92, final line 1.98, raw USGS 1.90.

The per-event site term for the Tier-1 truth (`sitefactor.site_term_spread`) is estimated from the same 82 gate
pairs: 73 pairs at the 23 gauges seen in at least 2 events, 50 degrees of freedom. The estimator is the pooled
within-gauge variance of log(O/M), which removes the n/(n − 1) inflation of the LOEO residuals.

| Line | σ_site (one-way) | exp(σ) | Raw LOEO residual σ | Two-way gauge-event σ | Event-effect std |
|---|---:|---:|---:|---:|---:|
| Round 2 inverted | 0.530 | 1.70 | 0.648 | 0.342 | 0.50 |
| Step 1 | 0.548 | 1.73 | 0.644 | 0.363 | 0.45 |
| Final line | 0.561 | 1.75 | 0.667 | 0.381 | 0.42 |
| Raw USGS | 0.575 | 1.78 | 0.634 | 0.381 | 0.55 |

The standard error of σ_site is about σ/√(2 × 50) ≈ 0.06. The two-way fit adds an event effect shared by all of an
event's gauges, mostly the source's amplitude error. It leaves σ ≈ 0.36–0.38 for the part specific to a gauge and
event. `docs/v2/PLAN.md` (decision 9) records σ_site = 0.56 and puts the two-way value up for review.

### Non-megathrust events as their own line (proposal, not applied)

Samoa (normal fault, mean rake −69°), Sand Point (161°), Rat Islands (−15°), Pisco and Simeonof as their own line,
on the final sources:

| Subset | Events | Held-out within 20% | Median | Far-field ≤ 3% | K | κ |
|---|---:|---:|---:|---:|---:|---:|
| All | 15 | 26/82 (32%) | 0.67 | 45/46 | 0.99 | 1.98 |
| Without the five (factors refitted) | 10 | 26/70 (37%) | 0.74 | 44/45 | 1.01 | 1.88 |
| The five | 5 | 0/12 | 0.17 | 1/1 | 1.33 | 2.06 |

Excluding them would leave 10 events, failing the event count. It would also not rescue the DART criteria (37%
within 20%, median 0.74). So excluding them is not proposed as a way to pass. If the lead wants a megathrust-only
DART criterion, these are the numbers.

### What remains, and the choices for the lead

- **The DART peak window (a decision for the lead).** The gate compares maxima over [onset − 10, onset + 120] min.
  Over the first wave, [onset − 5, onset + 35] min, the medians are in band: 0.82 for the final line and 0.93 for raw
  USGS. The within-20% shares still fail there (41% and 35%), so changing the window alone would not pass the gate.
  The first wave is what SIFT-style forecasts compare and what this solver models best. The later waves within two
  hours depend on reflections and shelf response that a 4′ linear model underpredicts.
- **Scatter.** Under every variant tried, a held-out DART peak is within 20% about a third of the time. Shrinking
  that probably needs what the 4′ linear model leaves out: dispersion at far-field DARTs (Kuril), the near-source
  rupture's timing (kinematic TRUP), and finer bathymetry near DARTs on shelves or slopes.
- **Non-megathrust events** do not decide the result (above).
- **The κ margin is thin** (1.98 against 2.0). A change in the sources or the set of gauges could tip it either
  way.

### Bathymetry: the 2′ grid hash mismatch

The box's 2′ grid (`96cac26…`) and the Mac's (`26ce47…`) had identical elevation arrays (same CRC and sha256 of
`z.npy`); only the `meta` member differed. `meta` stored the sha256 of each downloaded netCDF file, and ERDDAP writes
the request time into every file's `history` attribute. The Mac's 2′ grid reused the files of the 4′ download (the
same lattice), while the box downloaded them again. `v2_build_bathy.py` now stores a hash of each band's decoded
data instead, and prints `z_sha256`. Rebuilt on both machines, the grids are byte-identical: 4′ `52e9d682…`,
2′ `078da236…` (macOS, Python 3.11.9, numpy 2.4.6, zlib 1.2.12; Ubuntu 24.04, Python 3.12.3, numpy 2.4.6, zlib 1.3).
The remaining dependencies are numpy's `.npy` header and zlib's deflate output; `z_sha256` identifies the data if
either ever changes. Grids built before this change have the same `z` and give the same runs.

### Event count

The only V1 events not yet tried were the 2014 Iquique M7.7 aftershock and the 2026 Tonga intermediate-depth event.
Tonga has no USGS finite-fault model with an `.fsp` file. The Iquique aftershock's model is pinned
(`usc000p27i`), but its raw run has no usable DART: the nearest, 32401, peaks at 4.7 cm against a floor of 4.8 cm
(3 × its noise), and the others are below the floor, too sparse in the window, or outside the model's reach. So the
count stays at exactly 15, and no V1 event is left to add. Clearing the threshold with margin needs DART and gauge
records for new events in `data/v1` (outside V2's remit), or a lower bar from the lead.

### Compute (round 3, box)

| Step | Runs | Wall time |
|---|---:|---:|
| Forward runs, step 1 (16 workers × 4 threads) | 15 | 731 s |
| Raw-USGS run, 2014 Iquique aftershock (16 threads) | 1 | 1577 s |
| Green's functions, basis r3b (12 workers × 4 threads) | 1200 | 8383 s |
| Forward runs, step 2 (15 workers × 4 threads) | 15 | 734 s |
| Grid rebuilds (4′ and 2′, from cached downloads) | 2 | about 2 min |

Reproduce:

```bash
python scripts/v2_m1.py lags                                             # step 1a, raw and round-2 lines
python scripts/v2_m1.py invert --fw --suffix _fw                         # step 1b
python scripts/v2_m1.py forward --suffix _fw --workers 16 --threads 4 --block-rows 8
python scripts/v2_m1.py gate --suffix _fw && python scripts/v2_m1.py lags --suffix _fw
python scripts/v2_m1.py greens --basis r3b --workers 12 --threads 4 --block-rows 8   # step 2
python scripts/v2_m1.py invert --fw --basis r3b --suffix _fw_r3b
python scripts/v2_m1.py forward --suffix _fw_r3b --workers 15 --threads 4 --block-rows 8
python scripts/v2_m1.py gate --suffix _fw_r3b && python scripts/v2_m1.py lags --suffix _fw_r3b
```

## Round 2 (2026-12-18): tsunami-inverted sources, held-out DARTs, LOEO gauge site factors

**Verdict: the gate does not pass.** Three of its six criteria pass and three fail.

| Criterion | Threshold | Result | |
|---|---|---|---|
| Events | ≥ 15 | 15 | pass (at the threshold) |
| Held-out DART peaks within 20% | ≥ 2/3 | 22 of 82 (27%) | **fail**: 33 more would be needed |
| Held-out DART median peak ratio | 0.8–1.25 | 0.55 | **fail**: 31% below the band |
| Far-field (> 1500 km) held-out arrivals within 3% | ≥ 80% | 52 of 52, median error −0.1% | pass |
| Gauge Aida K, LOEO site factors | 0.8–1.25 | 0.99 at 4′, 0.96 at 2′ (82 pairs) | pass, but see the note on K below |
| Gauge Aida κ, LOEO site factors | ≤ 1.6 | 1.90 at 4′, 1.91 at 2′ | **fail**: 19% above, 37% above in log terms |

- **Arrivals pass.** Every far-field held-out arrival is within 3%, so the speed factor of 0.985 holds on 15 events.
- **DART amplitudes fail, and the inversion does not help.** The inverted sources come out low on the held-out DARTs
  (median 0.55). The raw USGS models on the same held-out DARTs have a higher median (0.71) but fewer peaks
  within 20% (16 of 81), and also fail. The inversion is not limited by its smoothing: cutting β by 100× changes its fit very little (below).
- **Gauges fail on κ.** With each gauge's site factor taken from the other events, the scatter is κ = 1.90.
  The decision's fallback, a 2′ grid for the gauges, does not fix it: κ is 1.91 at 2′.

### Method

**Sources: tsunami-data slip on the USGS fault** (`src/tsunamisim_v2/inversion.py`).

- **Patches.** The event's USGS subfaults are grouped into 3 depth bands of equal fault area × 10 along-strike columns
  of equal length. The strike axis is the area-weighted axial mean of the subfault strikes. A patch is a non-empty
  band × column cell, so an event has at most 30 patches; the 15 events have 28–30. A patch's rake is the
  slip-weighted circular mean of its USGS rakes. Every subfault of a patch slips by the patch's slip in that rake.
- **Green's functions.** One solver run per patch with 1 m of slip, sampled every minute at every DART of the event.
  The runs use the 4′ grid, speed factor 0.985, instantaneous uplift and the same source box as the hindcast. A run
  lasts until the last inversion window ends plus 10 min, rounded up to 30 min.
- **Inversion DARTs.** The DARTs that pass the hindcast's usable-signal test in the raw-USGS run are sorted by the raw
  model's onset. The earliest ones whose inversion window (onset − 10 min to onset + 60 min) is at least 80% observed
  are used: 3 when the event has 6 or more usable DARTs, 2 when it has 3–5, 1 when it has 2. At least one DART is
  always held out.
- **Solve.** NNLS (Lawson & Hanson) on the stacked windows plus a smoothing block:
  min over s ≥ 0 of Σ_k w_k² ‖G̃_k s − d̃_k‖² + λ² ‖L s‖².
  - Each DART's window is de-meaned over its observed minutes (a free offset), and weighted by
    w_k = 1 / (peak_k √n_k), so every inversion DART counts the same.
  - L is the patch-graph Laplacian, each row divided by its diagonal. It puts zero-slip ghosts beyond the two
    along-strike ends and below the deepest band; the up-dip edge is free.
  - λ² = β × the mean squared column norm of the weighted data matrix, with β = 0.1 for every event. β was fixed
    before any held-out comparison.
- **Forward run.** The inverted slip is run for 24 h and sampled at every DART and gauge, exactly like a hindcast.
  Its uplift is Σ_p s_p × the patch's unit-slip uplift. Linearity is checked: at every DART, over the
  Green's-function run length, the forward series equals Σ_p s_p G_p. The largest relative difference over the 15
  events is 6.8e-15.

**DART gate.** The hindcast's own metrics (`metrics.py`) on the forward run, at the held-out DARTs only. A held-out
DART is one not used in the inversion that passes the usable-signal test in the run being scored. That test's window
follows the model's onset, so the held-out set can differ by one DART between the inverted and raw lines (Samoa 7 vs
6, Rat Islands 0 vs 1). Peak ratio is taken in the first-wave window, and arrival by cross-correlation. Far field
means more than 1500 km from the epicentre.

One QC rule was added to the usable-signal test in this round. A DART window whose 1-min residual is dominated by
noise is not usable: its roughness (rms of the 1-min differences over the window's standard deviation) must be at most
1.2. White noise gives √2 and a 6-min sine gives 1.0. On the first slice's ten events this removes only Chignik 46403
(1.42) and Haida Gwaii 46413 (1.46); the next highest is 0.97.

**Gauge gate** (`src/tsunamisim_v2/sitefactor.py`). Every gauge zone with an ok comparison gives a pair (observed H2,
modelled H2). A gauge's site factor for event e is the geometric mean of O/M over its pairs in the other events with
observed H2 ≥ 0.3 m. If the gauge has no such pair, the factor comes from its region (the V1 zone's country), given
at least 3 such pairs in the other events, else from all of them. Aida K and κ are then computed over the gate pairs
(observed H2 ≥ 0.3 m), with the factor-corrected model. Nothing from an event enters its own factors. Of the 82 gate
pairs, 73 take a gauge factor, 1 a region factor and 8 the global factor.

**Note on K.** With per-gauge leave-one-out factors, K is close to 1 by construction. For a gauge with n pairs and
log ratios x_e, the corrected residuals are x_e − mean of the others = n/(n − 1) × (x_e − mean), which sum to zero.
Only the region and global fallbacks move K away from 1. So K tests little here, and κ is the real test: it is the
event-to-event spread of each gauge's O/M, inflated by n/(n − 1). 13 of the 32 gate gauges have exactly 2 pairs, so
their residuals are doubled. For comparison only (not a valid test), an in-sample per-gauge factor gives κ = 1.51.

### Event set

The first slice's ten events and the lead's 17 candidates all have a pinned USGS finite-fault model
(`data/v2/hindcast/ffm_sources.json`). An event is kept if its raw-USGS run has at least 2 usable DARTs. 15 are kept:
nine from the first slice (all but Kermadec) and six candidates.

| Event | Mw | USGS product | Usable DARTs | Inversion DARTs (distance, raw-model onset) | Held out | GF run |
|---|---:|---|---:|---|---:|---:|
| 2006-11-15 Kuril Islands | 8.3 | usp000exfn | 11 | 46413 (2328 km, 157 min), 46408 (2732 km, 187 min), 46402 (3122 km, 217 min) | 8 | 300 min |
| 2007-08-15 Pisco | 8.0 | usp000fjta | 4 | 32401 (873 km, 63 min), 32411 (2562 km, 233 min) | 2 | 330 min |
| 2009-09-29 Samoa | 8.1 | usp000h1ys | 9 | 51426 (934 km, 61 min), 51425 (804 km, 62 min), 54401 (1950 km, 132 min) | 6 | 210 min |
| 2010-02-27 Maule | 8.8 | usp000h7rf | 5 | 32412 (2413 km, 190 min), 51406 (6085 km, 530 min) | 3 | 600 min |
| 2011-03-11 Tohoku | 9.1 | usp000hvnu | 24 | 21418 (552 km, 28 min), 21401 (987 km, 54 min), 21413 (1242 km, 76 min) | 21 | 150 min |
| 2012-10-28 Haida Gwaii | 7.8 | usp000juhz | 8 | 46419 (480 km, 37 min), 46404 (808 km, 71 min), 46410 (915 km, 73 min) | 5 | 150 min |
| 2013-02-06 Santa Cruz Is. | 8.0 | usc000f1s0 | 5 | 52406 (612 km, 41 min), 55012 (901 km, 72 min) | 3 | 150 min |
| 2014-04-01 Iquique | 8.2 | usc000nzvd | 7 | 32401 (296 km, 16 min), 32402 (858 km, 56 min), 32412 (1649 km, 126 min) | 4 | 210 min |
| 2015-09-16 Illapel | 8.3 | us20003k7a | 6 | 32402 (582 km, 34 min), 32401 (1231 km, 87 min), 32412 (2112 km, 168 min) | 3 | 240 min |
| 2020-07-22 Simeonof | 7.8 | us7000asvb | 2 | 46409 (638 km, 47 min) | 1 | 120 min |
| 2021-07-29 Chignik | 8.2 | ak0219neiszm_2 | 5 | 46414 (393 km, 16 min), 46402 (633 km, 40 min) | 3 | 120 min |
| 2025-07-16 Sand Point | 7.3 | us7000qd1y_1 | 2 | 46414 (529 km, 14 min) | 1 | 90 min |
| 2025-07-29 Kamchatka | 8.8 | us6000qw60_1 | 20 | 21416 (534 km, 27 min), 21419 (961 km, 37 min), 21415 (849 km, 61 min) | 17 | 150 min |
| 2025-09-18 Kamchatka M7.8 | 7.8 | us7000qx2g_1 | 5 | 21416 (588 km, 38 min), 21415 (838 km, 66 min) | 3 | 150 min |
| 2026-11-30 Rat Islands | 7.4 | us6000uee5_1 | 3 | 21415 (413 km, 24 min), 46402 (1299 km, 72 min) | 1 | 150 min |

"Held out" counts the DARTs usable in the raw run; the gate's own count is in the results table.

Excluded for fewer than 2 usable DARTs in the raw run: Ecuador 2016 (1), Kaikoura 2016 (0), New Ireland 2016 (1),
Loyalty Islands 2021 (0), Kermadec 2021 (1), Michoacán 2022 (1), Mindanao 2023 (1), Kamchatka foreshock 2025 (1),
Davao 2025 (1), Aomori 2025 (1), Sanriku 2026 (0), Sarangani 2026 (0). With 15 events kept, the event count sits
exactly at the gate's threshold. Losing one event, for example to a QC change, would fail that criterion too.

### Results: inverted sources (the gate line)

Mw uses μ = 40 GPa for both the inversion and the USGS slip summed on the same patches. VR is the variance reduction
over the inversion windows. The fit column is the forward run's peak ratio at each inversion DART.

| Event | Mw inv / USGS | VR | Inversion DARTs (fit) | Held-out DARTs | Median ratio | Within 20% | Far-field arrivals ≤ 3% | Gauges | K | κ |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Kuril Islands | 8.35 / 8.31 | 0.55 | 46402 (0.24), 46408 (0.62), 46413 (0.69) | 8 | 0.27 | 0 | 4/4 | 3 | 1.51 | 1.05 |
| Pisco | 8.04 / 8.10 | 0.41 | 32401 (0.79), 32411 (0.05) | 2 | 0.16 | 0 | 1/1 | 1 | 1.76 | – |
| Samoa | 7.52 / 7.98 | 0.10 | 51425 (0.53), 51426 (0.16), 54401 (0.13) | 7 | 0.11 | 0 | – | 5 | 3.60 | 1.79 |
| Maule | 8.89 / 8.82 | 0.90 | 32412 (0.88), 51406 (0.89) | 3 | 0.82 | 3 | 3/3 | 14 | 0.62 | 1.72 |
| Tohoku | 8.99 / 9.03 | 0.65 | 21401 (0.66), 21413 (0.96), 21418 (0.32) | 21 | 0.52 | 3 | 19/19 | 18 | 0.76 | 1.69 |
| Haida Gwaii | 8.05 / 7.86 | 0.59 | 46404 (0.63), 46410 (0.51), 46419 (0.66) | 5 | 0.77 | 2 | 2/2 | 4 | 0.82 | 2.23 |
| Santa Cruz Is. | 8.03 / 7.91 | 0.72 | 52406 (0.77), 55012 (0.78) | 3 | 0.58 | 0 | 2/2 | 2 | 0.87 | 1.24 |
| Iquique | 7.97 / 8.05 | 0.82 | 32401 (0.66), 32402 (0.91), 32412 (0.83) | 4 | 0.30 | 1 | 1/1 | 6 | 1.07 | 1.42 |
| Illapel | 8.19 / 8.23 | 0.80 | 32401 (0.67), 32402 (0.82), 32412 (0.87) | 3 | 0.54 | 0 | 3/3 | 9 | 1.56 | 1.31 |
| Simeonof | 7.75 / 7.82 | 0.30 | 46409 (0.17) | 1 | 0.22 | 0 | – | – | – | – |
| Chignik | 8.15 / 8.12 | 0.78 | 46402 (0.77), 46414 (1.07) | 3 | 0.64 | 1 | – | – | – | – |
| Sand Point | 7.94 / 7.16 | 0.78 | 46414 (0.36) | 2 | 0.32 | 0 | – | – | – | – |
| Kamchatka | 8.73 / 8.91 | 0.77 | 21415 (0.95), 21416 (1.08), 21419 (0.71) | 17 | 0.82 | 10 | 16/16 | 20 | 0.96 | 1.52 |
| Kamchatka M7.8 | 7.58 / 7.72 | 0.60 | 21415 (0.91), 21416 (0.87) | 3 | 0.82 | 2 | 1/1 | – | – | – |
| Rat Islands | 6.94 / 7.34 | 0.03 | 21415 (0.11), 46402 (–) | 0 | – | – | – | – | – | – |
| **Pooled** | | | | **82** | **0.55** | **22 (27%)** | **52/52** | **82** | **0.99** | **1.90** |

Per-event K and κ are over that event's gate pairs, with the same LOEO factors. Without site factors the pooled
inverted line has K = 3.33 and κ = 2.26. Near field (≤ 1500 km), 7 of 11 held-out arrivals are within 3% (median
−0.5%).

### Results: raw USGS sources on the same DARTs (secondary line)

| Event | Held-out DARTs | Median ratio | Within 20% | Far-field arrivals ≤ 3% | K (LOEO) | κ (LOEO) |
|---|---:|---:|---:|---:|---:|---:|
| Kuril Islands | 8 | 0.35 | 0 | 2/2 | 1.55 | 1.20 |
| Pisco | 2 | 0.13 | 0 | 2/2 | 3.48 | – |
| Samoa | 6 | 0.30 | 0 | – | 1.13 | 1.62 |
| Maule | 3 | 0.78 | 0 | 3/3 | 0.98 | 1.53 |
| Tohoku | 21 | 0.92 | 11 | 20/20 | 0.69 | 1.73 |
| Haida Gwaii | 5 | 0.67 | 0 | 1/1 | 1.68 | 2.11 |
| Santa Cruz Is. | 3 | 0.29 | 0 | – | 2.57 | 1.06 |
| Iquique | 4 | 0.31 | 1 | 1/1 | 1.94 | 1.93 |
| Illapel | 3 | 0.54 | 1 | 2/2 | 1.33 | 1.74 |
| Simeonof | 1 | 0.78 | 0 | – | – | – |
| Chignik | 3 | 0.85 | 2 | – | – | – |
| Sand Point | 1 | 0.02 | 0 | – | – | – |
| Kamchatka | 17 | 1.72 | 1 | 11/13 | 0.69 | 1.51 |
| Kamchatka M7.8 | 3 | 0.63 | 0 | 1/1 | – | – |
| Rat Islands | 1 | 0.01 | 0 | – | – | – |
| **Pooled** | **81** | **0.71** | **16 (20%)** | **43/45** | **0.99** | **1.90** |

Without site factors the raw line has K = 2.41 and κ = 2.10. Near field, 2 of 7 arrivals are within 3% (median
−3.6%). The inversion moves individual events a lot: Kamchatka goes from 1.72 to 0.82 (1 to 10 within 20%), Tohoku
from 0.92 to 0.52 (11 to 3), Santa Cruz from 0.29 to 0.58. Pooled, it lowers the median and raises the within-20%
count only slightly.

### Gauges on a 2′ grid (decision 2–3c)

κ failed at 4′, so the inverted slips of the ten events with gate gauges were rerun on the 2′ Pacific grid
(`forward-hi`, same slip, uplift recomputed on the finer grid) and the gauge criteria recomputed from those runs.
The DART criteria are unchanged (they stay on the 4′ runs).

| Event | Gauges | K (LOEO), 4′ | κ (LOEO), 4′ | K (LOEO), 2′ | κ (LOEO), 2′ |
|---|---:|---:|---:|---:|---:|
| Kuril Islands | 3 | 1.51 | 1.05 | 1.43 | 1.04 |
| Pisco | 1 | 1.76 | – | 1.08 | – |
| Samoa | 5 | 3.60 | 1.79 | 3.83 | 2.05 |
| Maule | 14 | 0.62 | 1.72 | 0.62 | 1.79 |
| Tohoku | 18 | 0.76 | 1.69 | 0.76 | 1.56 |
| Haida Gwaii | 4 | 0.82 | 2.23 | 0.87 | 1.41 |
| Santa Cruz Is. | 2 | 0.87 | 1.24 | 1.16 | 1.22 |
| Iquique | 6 | 1.07 | 1.42 | 0.95 | 1.38 |
| Illapel | 9 | 1.56 | 1.31 | 1.51 | 1.47 |
| Kamchatka | 20 | 0.96 | 1.52 | 0.86 | 1.67 |
| **Pooled** | **82** | **0.99** | **1.90** | **0.96** | **1.91** |

The finer grid removes a third of the raw amplitude bias: without site factors, K goes from 3.33 to 2.23. But the
event-to-event scatter that the site factors cannot absorb stays the same (κ 1.90 to 1.91). Some events improve
(Haida Gwaii, Tohoku) and others get worse (Samoa, Kamchatka, Illapel). So at 2′ the gauge criterion still fails by
the same margin.

### Smoothing sensitivity (not the gate)

The gate uses β = 0.1, fixed in advance. To check whether smoothing explains the poor fits, the inversion was rerun
with β = 0.01 and β = 0.001, everything else equal.

| β | Held-out within 20% | Median ratio | Far-field arrivals ≤ 3% | K (LOEO) | κ (LOEO) |
|---|---:|---:|---:|---:|---:|
| 0.1 (gate) | 22/82 (27%) | 0.55 | 52/52 | 0.99 | 1.90 |
| 0.01 | 23/82 (28%) | 0.55 | 50/51 | 0.98 | 1.91 |
| 0.001 | 24/83 (29%) | 0.57 | 50/51 | 0.99 | 2.01 |

Less smoothing barely improves the fit to the inversion DARTs. From β = 0.1 to 0.001 the median VR rises by 0.007
and the largest rise is 0.09 (Simeonof, 0.30 to 0.39; next Haida Gwaii, 0.59 to 0.67). Meanwhile the slip gets
much rougher: the Laplacian roughness grows up to 50× and the peak slip up to 8× (Simeonof 2.4 m to 19.8 m, Haida
Gwaii 6.4 m to 41.8 m). The gate fails at every β by about the same margins. So smoothing is not why it fails, and
β = 0.1 is a reasonable fixed choice.

### Why it fails: likely causes, with the evidence

1. **The forward model and basis cannot fit the inversion DARTs closely, so slip is poorly placed.** The median VR
   is 0.65 and several inversion DARTs are fit at a third of their peak or less (Kuril 46402 0.24, Tohoku 21418 0.32,
   Simeonof 46409 0.17). Smoothing is not the limit: cutting β by 100× raises no event's VR by more than 0.1. What
   remains is the model itself: fixed USGS geometry and rake, 30 patches, instantaneous uplift, a 4′ grid and
   non-dispersive linear long waves. A least-squares fit to a waveform it matches with correlation r shrinks the
   amplitude by about r, so poorly matched DARTs are fit low.
2. **Fitting 2–3 near DARTs does not fix the far field.** Where the fit is good, the held-out far-field DARTs can
   still come out low. Tohoku is the clearest case: the inversion matches 21413 at 0.96 with nearly the USGS moment
   (Mw 8.99 vs 9.03), yet its 21 held-out DARTs have a median of 0.52, against 0.92 for the raw USGS slip. Its slip
   sits where the near DARTs want it, which is not where the far-field amplitude comes from (shallow trench slip,
   which the 4′ grid and the broad top band also blur).
3. **Some events are outside what the USGS fault and rake can represent.** Samoa's model has only the normal fault
   (mean rake −69°) of what was a normal–thrust doublet, and its VR is 0.10. Rat Islands (rake −15°) and Sand Point
   (rake 161°) are mostly strike-slip: their VR is 0.03, and their inversion has a moment too large for the catalogue
   (Sand Point Mw 7.94 against 7.3). Pisco's 32411 is fit at 0.05 (correlation 0.11). These four events and Simeonof
   give 12 of the 82 held-out DARTs, none within 20%. Without them the share is still only 22 of 70 (31%).
4. **Gauge κ is the event-to-event scatter of each gauge's O/M.** A 4′ grid read at the nearest wet cell gives a
   gauge's response that changes from event to event with the wave's direction and period. A single site factor per
   gauge cannot absorb that, and the leave-one-out rule doubles the residual for the 13 gauges seen in only 2 events.

### What would most improve each failing part

- **DART amplitudes.** In order of likely payoff:
  1. Fit only the first wave (about the first half-cycle to full cycle, as SIFT does) or allow each inversion DART a
     small time shift, so that timing error at 2–5 h travel times stops shrinking the amplitude.
  2. Give each patch two rake components (rake ± 45°) and split the top band, so shallow trench slip and
     non-thrust events can be represented.
  3. Use more inversion DARTs when an event has them (for example 3 at 4–5 usable), and drop events whose USGS
     mechanism is not a megathrust from the DART criteria, or treat them separately.
  4. Add dispersion for the far field (Kuril) and a finer near-source grid (Tohoku 21418).
- **Gauges.** A gauge-specific transfer function (nested grids down to tens of metres at a few key gauges) or more
  events per gauge, so that a factor rests on more than one other event. The 2′ result above shows that grid
  resolution alone does not reduce the scatter.
- **Event count.** More Pacific events with a USGS FFM and 2 usable DARTs, to get clear of the threshold.

### Compute

All runs were on the EC2 c7i.16xlarge box (64 vCPU), with row blocking (`block_rows = 8`).

| Step | Runs | Wall time |
|---|---:|---:|
| Raw-USGS hindcasts, 4′, 27 events (9 workers × 7 threads) | 27 | 2732 s |
| Green's functions, 4′ (16 workers × 4 threads) | 450 | 3249 s |
| Forward runs of the inverted sources, 4′ (16 workers × 4 threads) | 15 | 786 s |
| Smoothing sensitivity, β = 0.01 and 0.001, 4′ (15 workers × 2 threads each, beside the 2′ runs) | 30 | 1651 s + 1659 s |
| Gauge runs of the inverted sources, 2′ (10 workers × 3 threads, 17 280 steps each) | 10 | 5792 s |

### Reproduce

```bash
python scripts/v2_fetch_ffm.py --m1                      # pins, data/v2/hindcast/ffm_sources.json
python scripts/v2_m1.py raw --workers 9 --threads 7 --block-rows 8
python scripts/v2_m1.py metrics
python scripts/v2_m1.py select                           # runs/v2/m1/selection.json
python scripts/v2_m1.py greens --workers 16 --threads 4 --block-rows 8
python scripts/v2_m1.py invert                           # beta 0.1; --beta X --suffix _bX for the sensitivity
python scripts/v2_m1.py forward --workers 16 --threads 4 --block-rows 8
python scripts/v2_m1.py gate                             # runs/v2/m1/gate.md, gate.json
python scripts/v2_m1.py forward-hi --gauge-grid raw/v2/grids/pacific_2m.npz --workers 10 --threads 6 --block-rows 8
python scripts/v2_m1.py gate --gauge-grid raw/v2/grids/pacific_2m.npz
```

`python scripts/v2_m1.py all` runs the 4′ chain in order. The results are deterministic for a given machine and
thread count. The 2′ grid built on the box had a different file hash from the Mac's build (`96cac26…` against
`26ce47…`); the elevation arrays are identical, and the cause (download timestamps in the grid's metadata) is fixed
in round 3 (`docs/v2/solver.md`, Bathymetry).

## First slice (2026-12-17): raw USGS sources, ten events

Ten V1 events with DART data were run with the V2 linear solver (`docs/v2/solver.md`). Each run started from the
event's preferred USGS finite-fault model, and its output was compared with V1's DART and tide-gauge records.

**Verdict: the gate does not pass.**

- **Far-field arrivals pass.** At a speed factor of 0.985, 42 of 44 DART arrivals beyond 1500 km fall within 3%
  (median error 0.0%).
- **DART amplitudes fail.** Only 27% of DART peaks are within 20%.
- **Tide gauges fail.** Pooled Aida K is 2.2 and κ is 2.1.
- **Likely causes.** For amplitudes, mainly the source models. For gauges, mainly the grid and coast.
- **Resolution.** Refining the grid (8′ to 4′ for all events, 4′ to 2′ for Tohoku) changes almost nothing at the
  DARTs. At the gauges it moves Tohoku's K from 1.78 to 1.16, but κ stays above 1.6. The evidence is below.

### What was run

| Event | Mw | USGS product | Subfaults |
|---|---:|---|---:|
| 2010-02-27 Maule | 8.8 | usp000h7rf | 236 |
| 2011-03-11 Tohoku | 9.1 | usp000hvnu | 325 |
| 2012-10-28 Haida Gwaii | 7.8 | usp000juhz | 180 |
| 2013-02-06 Santa Cruz Is. | 8.0 | usc000f1s0 | 260 |
| 2014-04-01 Iquique | 8.2 | usc000nzvd | 400 |
| 2015-09-16 Illapel | 8.3 | us20003k7a | 450 |
| 2020-07-22 Simeonof | 7.8 | us7000asvb | 345 |
| 2021-03-04 Kermadec | 8.1 | us7000dflf_1 | 456 |
| 2021-07-29 Chignik | 8.2 | ak0219neiszm_2 | 294 |
| 2025-07-29 Kamchatka | 8.8 | us6000qw60_1 | 465 |

The sources are pinned by SHA-256 in `data/v2/hindcast/ffm_sources.json`. They are public domain (U.S. Government
work).

Every run:

- covers 24 h on the Pacific domain, with the wall at 10 m depth, Coriolis on, an instantaneous source, and no
  horizontal-motion term;
- samples the event's V1 DARTs and the gauges of its observed V1 zones every minute.

| Tag | Grid | dt | Speed factor | Wall time per event (Apple M4 Pro, 8 threads) |
|---|---|---:|---:|---|
| `pacific_4m_c2` | 8′ (4′ grid, 2 × 2 block mean) | 20 s | 1.0 | 21–33 s |
| `pacific_4m` | 4′ | 10 s | 1.0 | 76–96 s alone; 136–146 s with two runs at once |
| `pacific_4m_sf0.985` | 4′ | 10 s | 0.985 | 102–200 s, sharing the machine |
| `pacific_2m_sf0.985` | 2′ (Tohoku only) | 5 s | 0.985 | 1782 s, sharing the machine |

Commands (outputs go to `runs/v2/hindcast/<tag>/<event>/`: `series.npz`, `run.json`, `metrics.json`):

```bash
.venv/bin/python -I scripts/v2_hindcast.py all --threads 8 [--coarsen 2] [--speed-factor 0.985] [--grid raw/v2/grids/pacific_2m.npz]
.venv/bin/python -I scripts/v2_hindcast.py metrics --tag pacific_4m_sf0.985     # per-event table with each DART's ratio
```

### Metrics

All metrics are defined in `src/tsunamisim_v2/metrics.py`; its docstring gives every constant.

#### DART

- **Observed signal.** V1's own residual: a pre-origin tide fit, with spikes removed. It is averaged into 1-min bins.
- **Exclusions.**
  - The seismic coda is masked (distance / 3.5 km/s + 10 min).
  - The pre-arrival mean is removed.
  - Indian Ocean DARTs are excluded, because the model domain does not cover them.
  - A DART counts only if its observed peak is at least max(2 cm, 3σ of the pre-origin noise), and the window is at
    least 80% covered.
- **Peak ratio.** Modelled over observed peak |η| in the first-wave window. The window runs from 10 min before the
  modelled onset to 120 min after it. Onset is the first minute with |η| ≥ 10% of the 24-h maximum.
- **Arrival error.** −lag / observed travel time. The lag is the cross-correlation lag of the first 70 minutes
  (limit ±20 min).
  - A lag counts only if the correlation is ≥ 0.6. "Arrivals" below counts the DARTs that pass.
  - The sign: negative means the model is early.

#### Gauges

- **Truth.** Each V1 truth zone with an observed gauge contributes H2: the largest trough-to-crest swing (V1's
  zig-zag, 0.02 m) in the 12 h after V1's onset.
- **Model.** The same quantity in the modelled series at the gauge's nearest wet cell.
- **Gate set.** Zones with observed H2 ≥ 0.3 m.
- **Exclusions.** Censored zones, and zones whose observed swing ends after the run. No gate gauge stayed flat in
  the model (`n_model_flat` = 0 in every event).
- **Aida.** log K is the mean of ln(O/M), and log κ is its standard deviation.

### Results

#### 4′ grid, speed factor 0.985 (recommended setting)

| Event | DARTs | Peak ratio median | Within 20% | Arrivals | Arrival err % median | Within 3% | Gauges | Aida K | κ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Maule | 5 | 0.71 | 0 | 5 | +0.1 | 5 | 14 | 2.32 | 1.59 |
| Tohoku | 24 | 0.93 | 13 | 24 | 0.0 | 24 | 18 | 1.58 | 1.60 |
| Haida Gwaii | 9 | 0.54 | 0 | 1 | +0.7 | 1 | 4 | 4.55 | 1.50 |
| Santa Cruz | 5 | 0.29 | 0 | 1 | −1.8 | 1 | 2 | 5.64 | 1.14 |
| Iquique | 7 | 0.47 | 2 | 3 | +1.8 | 3 | 6 | 5.62 | 2.33 |
| Illapel | 6 | 0.81 | 3 | 5 | +1.1 | 4 | 9 | 2.97 | 1.89 |
| Simeonof | 2 | 0.67 | 0 | 1 | −25.5 | 0 | 0 | – | – |
| Kermadec | 1 | 0.38 | 0 | 0 | – | 0 | 0 | – | – |
| Chignik | 6 | 0.91 | 4 | 5 | −10.6 | 0 | 0 | – | – |
| Kamchatka | 20 | 1.76 | 1 | 17 | −1.9 | 11 | 20 | 1.60 | 1.90 |
| **Pooled** | 85 | 0.78 | 23 (27%) | 62 | −0.2 | 49 (79%) | 73 | 2.24 | 2.06 |

Arrival error by distance: DARTs under 1500 km have a median of −4.1% (n = 18). DARTs at 1500 km or more have a
median of 0.0% (n = 44), and 42 of those 44 are within 3%.

#### 4′ grid, speed factor 1.0

| Event | DARTs | Peak ratio median | Within 20% | Arrivals | Arrival err % median | Within 3% | Gauges | K | κ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Maule | 5 | 0.70 | 0 | 5 | −1.4 | 5 | 14 | 2.33 | 1.59 |
| Tohoku | 24 | 0.88 | 12 | 24 | −1.6 | 22 | 18 | 1.58 | 1.61 |
| Haida Gwaii | 9 | 0.61 | 1 | 2 | −1.9 | 2 | 4 | 4.60 | 1.52 |
| Santa Cruz | 5 | 0.29 | 0 | 1 | −3.4 | 0 | 2 | 5.75 | 1.14 |
| Iquique | 7 | 0.46 | 2 | 4 | −0.3 | 4 | 6 | 5.61 | 2.32 |
| Illapel | 6 | 0.83 | 3 | 6 | −0.7 | 5 | 9 | 2.98 | 1.89 |
| Simeonof | 2 | 0.65 | 0 | 1 | −27.0 | 0 | 0 | – | – |
| Kermadec | 1 | 0.37 | 0 | 0 | – | 0 | 0 | – | – |
| Chignik | 6 | 0.90 | 4 | 5 | −12.3 | 0 | 0 | – | – |
| Kamchatka | 20 | 1.75 | 1 | 17 | −2.8 | 9 | 20 | 1.59 | 1.91 |
| **Pooled** | 85 | 0.83 | 23 (27%) | 65 | −1.7 | 47 (72%) | 73 | 2.25 | 2.06 |

Far field (1500 km or more): median −1.5%, with 42 of 46 within 3%.

#### 8′ grid, speed factor 1.0

| Event | DARTs | Peak ratio median | Within 20% | Arrivals | Arrival err % median | Within 3% | Gauges | K | κ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Maule | 5 | 0.68 | 1 | 5 | −1.0 | 5 | 14 | 2.35 | 1.55 |
| Tohoku | 24 | 0.86 | 13 | 24 | −1.7 | 21 | 18 | 1.78 | 1.72 |
| Haida Gwaii | 9 | 0.51 | 3 | 2 | −0.4 | 2 | 4 | 7.73 | 1.51 |
| Santa Cruz | 5 | 0.30 | 0 | 1 | −1.9 | 1 | 2 | 4.55 | 1.14 |
| Iquique | 7 | 0.45 | 1 | 2 | +0.8 | 2 | 6 | 6.70 | 2.67 |
| Illapel | 6 | 0.76 | 2 | 2 | −3.0 | 1 | 9 | 3.71 | 1.58 |
| Simeonof | 2 | 0.65 | 0 | 1 | −29.0 | 0 | 0 | – | – |
| Kermadec | 1 | 0.34 | 0 | 0 | – | 0 | 0 | – | – |
| Chignik | 6 | 0.92 | 4 | 5 | −12.2 | 0 | 0 | – | – |
| Kamchatka | 20 | 1.73 | 2 | 17 | −2.8 | 9 | 20 | 2.04 | 1.84 |
| **Pooled** | 85 | 0.81 | 26 (31%) | 59 | −2.0 | 41 (69%) | 73 | 2.65 | 2.09 |

Each DART's ratio and lag is in `runs/v2/hindcast/<tag>/<event>/metrics.json`, and
`scripts/v2_hindcast.py metrics --tag <tag>` prints them.

#### 2′ grid (Tohoku only), speed factor 0.985

The run took 1782 s (17,280 steps of 5 s) while the machine was busy with other jobs. Idle, it should take about
8× the 4′ time, roughly 11 minutes.

| Grid | DARTs | Peak ratio median | Within 20% | Arrivals | Arrival err % median | Within 3% | Gauges | Aida K | κ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8′ (sf 1.0) | 24 | 0.86 | 13 | 24 | −1.7 | 21 | 18 | 1.78 | 1.72 |
| 4′ | 24 | 0.93 | 13 | 24 | 0.0 | 24 | 18 | 1.58 | 1.60 |
| 2′ | 24 | 0.92 | 14 | 24 | 0.0 | 24 | 18 | **1.16** | 1.75 |

**DARTs have converged.** Every DART's peak ratio at 2′ is within 0.2 of its 4′ value, and the same DARTs stay
low (21418, 46410 and the 52xxx group). That confirms the DART misfit is not a resolution problem.

**Gauges keep moving.**

- **K converges toward 1.** It goes from 1.78 to 1.58 to 1.16 as the grid refines. At 2′ the gauge cells are
  shallower (Hilo: 123 m at 4′, 35 m at 2′), so the modelled heights grow.
- **κ gets worse (1.75).** Gauges now miss in both directions:
  - Hokkaido-E is modelled at 4.1 m against 1.8 m observed, and Kahului at 2.8 m against 2.0 m.
  - Galápagos is read from a 939 m deep cell at 2′ (21 m at 4′), because the nearest wet cell changed.
- **Conclusion.** Reading each gauge at "the nearest wet cell" is too crude. The gauge criterion needs nested grids,
  with each gauge read at its true position and depth.

### Gate check (4′, speed factor 0.985)

| Criterion (`PLAN.md`, M1) | Result | Pass? |
|---|---|---|
| DART arrivals within 3% of travel time | 79% of resolved arrivals; far field 95% (median 0.0%); near field (< 1500 km) median −4.1% | Far field yes; overall no (target: 80% of all) |
| DART peaks within 20% | 27% (pooled median ratio 0.78; event medians 0.29–1.76) | No |
| Gauges with observed H2 ≥ 0.3 m: K in [0.8, 1.25], κ ≤ 1.6 | Pooled K 2.24, κ 2.06 (73 gauge-events). Best event: Tohoku, K 1.58, κ 1.60; at 2′ K 1.16 but κ 1.75 | No |
| At least 15 events | 10 | No |

### Why it fails: likely causes, with the evidence

#### 1. DART amplitudes: the source models dominate

- **The deformation is USGS's own.** Our Okada field matches the vertical deformation USGS publishes with each
  model to 0.7–3.3% RMS (`docs/v2/solver.md`). What the solver propagates is what USGS inverted.
- **Errors are coherent within each event.** Path or grid errors would vary from station to station. Here every
  DART of an event is biased the same way:
  - Santa Cruz: all 5 DARTs between 0.23 and 0.45;
  - Maule: 0.61–0.78;
  - Kamchatka: 17 of 20 above 1.2, with an interquartile range of 1.33–2.15.

  A wrong source amplitude produces exactly this pattern.
- **Resolution barely changes it.** From 8′ to 4′ the median ratio moves by at most 0.07 (Illapel) on every event
  except Haida Gwaii, the smallest source, where it goes from 0.51 to 0.61.
- **The same solver fits Tohoku.** Its median is 0.93 over 24 DARTs. The 17 north and east Pacific DARTs beyond
  900 km (21xxx, 46xxx, 51xxx) have a median of 0.98, and 12 of them are within 20%. The exceptions are informative:
  - 21418 (552 km, ratio 0.55) is the classic signature of a source without Tohoku's 50 m of near-trench slip.
  - The DARTs to the south-west and south (52402, 52403, 52405, 52406 and 55023: ratios 0.48–0.60) are also low.
    That points to missing shallow slip along strike, or to ridge waveguides that 4′ smooths.
- **Small and moderate events come out low.** Santa Cruz 0.29, Kermadec 0.38, Iquique 0.47 and Haida Gwaii 0.54 are
  all from teleseismic models with smooth slip and little shallow slip. Non-dispersive physics should over-predict
  small sources, not under-predict them. The 2025 Kamchatka model over-predicts by about 1.8×.
- **Test to settle it.** Rerun 3–5 events with published tsunami-constrained sources and keep the solver fixed.
  Examples: Satake et al. 2013 (Tohoku), Lay et al. 2013 and Fine et al. 2015 (Haida Gwaii), Heidarzadeh et al.
  2016 (Illapel). The plan asks the lead to allow this (`PLAN.md`, open question 3).

#### 2. Near-field arrivals on wide shelves (Chignik, Simeonof): source position

- **The model is early at every Chignik DART.** The model runs 6–11 min ahead at all five resolved DARTs, from 393 to
  1367 km. Four of them correlate at 0.89–0.95, and the fifth (46410) at 0.63. The 8′ and 4′ grids agree (−12.2% vs −12.3%), so shelf resolution is not the
  cause.
- **Our onsets agree with V1's travel-time engine.** V1's travel-time engine, run from the epicentre, gives about the
  same onsets as the model. For example, 46408 at 72 min (model) vs 71 min (V1 engine), while the observed arrival is
  81 min.
- **The source sits on the shelf.** 68% of the initial |η| volume lies in water under 200 m deep (Simeonof: 55%;
  Tohoku: 4%). At 100 m the wave speed is 31 m/s, so a source 15 km too far seaward arrives about 8 min early.
- **Conclusion.** Near-field timing on shelves tests the source position, not the solver. A gate that wants it needs
  sources located with geodetic or tsunami data, or should exclude shelf-dominated sources from the arrival criterion.

#### 3. Far-field arrivals: the speed factor fixes them

- **At speed factor 1.0** the far field runs early by 1.5% (median), the rigid-Earth bias noted in
  `docs/v2/solver.md`.
- **At 0.985** (V1's correction; Watada et al. 2014) the median is 0.0%, and 42 of 44 DARTs are within 3%.
- **Recommendation.** Make 0.985 the V2 default.

#### 4. Gauges: the coast, not the source

- **Setup.** At 4′ each gauge is read at the nearest wet cell, typically 15–300 m deep (more than 1000 m at some
  steep islands) and 1–9 km from the gauge. The coast is
  a reflecting wall at 10 m depth.
- **Pooled K of 2.2 mixes two errors.** One is the source bias seen at the DARTs. The other is the missing coastal
  amplification.
- **Separating them.** Dividing out the source bias (gauge K × that event's median DART ratio) leaves a coastal
  factor of 1.5–2.8, the same for every event:
  - Tohoku 1.5, Maule 1.6, Santa Cruz 1.6, Illapel 2.4, Haida Gwaii 2.5, Iquique 2.6, Kamchatka 2.8.
- **Resolution helps but does not fix it.** Going from 8′ to 4′ lowers pooled K from 2.65 to 2.25. For Tohoku, 2′
  brings K to 1.16, but κ rises to 1.75 (above).
- **What would fix it.** Nested grids of 1′ down to 15″ around the scored gauges, with each gauge read in its real
  depth. A fitted correction factor would be tuning, so we have not added one.

#### 5. Other limits

- **Tsunami size.** Several events have few DARTs above the 2 cm, 3σ floor (Kermadec 1, Simeonof 2).
- **Gauge coverage.** Four events have no gauge zones with observed H2 ≥ 0.3 m.
- **Event count.** The gate needs 15 events or more, with a wider spread.

### Determinism

- **Re-runs matched.** All ten 8′ runs and the 4′ Maule run were run again later, under different machine load. All
  15 re-run `series.npz` files matched the originals byte for byte (SHA-256).
- **Threads.** The test suite checks that 1 and 3 threads give identical bytes.
- **Hashes across platforms.** Hashes are platform-specific (`docs/v2/solver.md`). The Linux runs should pin their
  own.

### What would pass the gate, in order of cost

1. **Speed factor 0.985 as the default.** Available now as `--speed-factor 0.985`. Make it the default when the
   solver version is frozen for the Green's functions.
2. **Tsunami-constrained published sources** for the gate events, next to USGS. This separates solver error from
   source error. No compute to speak of.
3. **Five or more events** (candidates in `PLAN.md`, M1).
4. **Nested 1′ to 15″ gauge grids.** Needed for the gauge criterion. On the Linux box: a few hours per event set.
5. **Optional extras.** Kinematic rupture (FSP `TRUP`), a Kajiura filter, and a dispersive correction for Mw < 8.
   Each is a few hundred lines. They matter mostly in the near field and for small sources, and are not the cause
   of the event-wide DART biases above.
