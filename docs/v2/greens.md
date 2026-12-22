# V2 Green's functions: Kuril-Kamchatka (M2) and the M3 zones

One linear run per unit source of the fault basis (`docs/v2/faults.md`), sampled every minute at every DART, gauge and
V1 zone point. The solver is linear, so the wave of any slip vector s is Σ_j s_j G_j(t). Code:
`src/tsunamisim_v2/greens.py`; runner: `scripts/v2_build_greens.py`; committed outputs: `data/v2/greens/`.

## Status

The lead adopted the 14-row basis (`kuril_kamchatka_r14`) for Tier 1 on 2026-12-19. The 8′ 7-row products are dry-run
material.

| Store | Units | Where | State | Superposition (1 %) | Projection as written (every DART within 5 %) | Projection restated (decision 17) |
|---|---|---|---|---|---|---|
| `kuril_kamchatka_pacific_4m_c2_36h` (8′, 7 rows, dry run) | 602 | local, 6,790 s with 8 workers | **complete**, packed | **pass**: max error 6.0e-8 over 217 receivers | **fail**: 2006 31/61 (median 0.990, worst 0.64); 2025 36/105 (median 0.907, worst 0.59) | **fail**: 2006 74 % within 10 %; 2025 median 0.907, 51 % within 10 % |
| `kuril_kamchatka_r14_pacific_4m_36h` (4′, 14 rows, **adopted**) | 1,204 | box, 04:11Z on 2026-12-19 to 04:58Z on 2026-12-20; receiver patch 06:11Z on 2026-12-20 to 05:39Z on 2026-12-21 | **complete**, packed, **patched** (the three cut-off receivers, option A) and **pruned** to 239 receivers (DART 56001 at the open edge): pack `64a139dd…`, integrity check passes (results below) | **pass**: max error 6.5e-8 over 238 of 239 receivers (below 1 mm: the Indian Ocean DART 56003); the three moved receivers alone 2.4e-8. Before the patch: 237 of 240 | **fail**: 2006 46/86 (median 1.009, worst 1.12); 2025 101/127 (median 0.985, worst 0.77) | **pass**: 2006 median 1.009, 85/86 (98.8 %) within 10 %; 2025 median 0.985, 120/127 (94.5 %) within 10 % |

### Receivers cut off from the ocean, and the receiver patch (2026-12-20)

**The defect.** The receivers were read at the nearest wet cell, M1's rule (`LinearSWE.locate`). A wet cell is any
cell at least 10 m deep (the solver's wall depth), and the scheme moves water only through faces shared by two wet
cells. So a wet cell can sit in water that the grid cuts off from the ocean, and no tsunami ever reaches it. After the
4′ chain finished, three of its receivers turned out to be such cells:

| Grid | Receiver | Old cell | Its water body | New cell | Offset from the position | Shift | New depth |
|---|---|---|---|---|---|---|---|
| 4′ | `ioc:petr` (Petropavlovsk) | (1725, 728), 5.9 km | 3 cells: a remnant of Avacha Bay | (1724, 732) | 13.5 km | 19.3 km | 14.8 m |
| 4′ | `zone:RU-KAMCHATKA` | (1725, 728), 5.9 km | the same 3 cells | (1724, 732) | 13.5 km | 19.3 km | 14.8 m |
| 4′ | `coops:9459881` (King Cove) | (1755, 1315), 3.4 km | 1 cell | (1755, 1317) | 10.6 km | 8.5 km | 54.6 m |
| 8′ | `coops:9462620` (Unalaska) | (868, 627), 16.2 km | 1 cell | (870, 625) | 21.2 km | 34.4 km | 305.6 m |

RU-KAMCHATKA's truth gauge is `ioc:petr`, so the 4′ catalogue's RU-KAMCHATKA column had zero amplitudes: P(H ≥ 0.3 m)
was 0.0001, against 0.426 at 8′. King Cove is no zone's truth gauge. The prior gate uses Hawaii and DART sites only,
so it was not affected. No other receiver at either resolution moves, DARTs included.

**The rule now** (`greens.build_receivers`, the lead's decision of 2026-12-20). Every receiver, at every resolution,
is read at the nearest *ocean-connected* wet cell within 12 cells (`greens.locate_ocean`). The ocean-connected cells
(`greens.ocean_mask`) come from a flood fill of the solver's own wet mask, at its wall depth, through cell faces. The
fill starts from a deep cell on the open edge (`greens.ocean_seed`): the deepest edge cell of the largest wet component
that reaches the edge. It is the largest component, not the deepest edge cell. The grid's eastern edge (65° W) cuts the
Atlantic north of Puerto Rico, 8.1 km deep at 4′, deeper than any edge cell of the Pacific component (7.1 km, the Java
Trench on the western edge). The grid's closed Central American isthmus keeps that water apart from the Pacific. At 4′
the ocean holds 3,967,155 of the 4,148,240 wet cells.

- A receiver that the rule moves carries a `moved` record: its old cell, depth and offset, the size of the water body
  it sat in, the shift, and a note. The note says that the enclosed water's own response, such as Avacha Bay's
  resonance, is not represented: the site factor f_g and the residual ε carry the amplitude difference.
- None of the four gauges has its own site factor, and their regions have none (RUSSIA has fewer than 3 pairs), so
  all four take the global factor and the site tables need no change.
- The receivers file records the rule, the seed and the cell counts under `placement`.
- The tests (`tests/test_v2_greens.py`) cover:
  - a synthetic pond and a walled-off deeper basin;
  - Petropavlovsk on a 41 × 41 crop of the 4′ grid (`data/v2/greens/avacha_bay_crop_pacific_4m.npz`, 7 kB);
  - with the 4′ grid present, that the committed files at 4′ and 8′ are exactly what the rule builds.

  The Petropavlovsk test and the 4′ file test fail on the old receivers file.
- M1's 4′ hindcasts used the same nearest-wet-cell rule. Their readings at Petropavlovsk and King Cove (if those
  gauges were scored) came from the same cut-off cells.

**The patch (option A, the lead's decision).** All 1,204 units are run again on the full grid for the full 36 h, with
the same settings, sampled only at the three moved receivers. Their rows in the pack are then replaced. Regional runs
with radiating edges (option B, about 3 h) were not adopted. They would lose the waves that leave the region and come
back, which biases the zone truth's late quantities (T_end, late maxima) that scoring uses for cancellation timing.
`scripts/v2_build_greens.py`:

1. `patch-units` runs every unit at the moved receivers (`raw/v2/greens/<tag>/patch/units/`). In the same worker pool
   it runs:
   - the three direct runs on the new receivers file;
   - one unit, `CHECK_UNIT` = row 0, column 66 (unit 924, the composite block's centre off southern Kamchatka),
     sampled at every receiver.

   These run first.
2. `patch-pack` replaces the moved rows. The check unit must agree with the patched pack at every receiver within
   10⁻⁶ of the receiver's peak, or nothing is written. The old pack is kept as `greens_superseded_<sha12>.npz`. The
   manifest gets a `patch` block with:
   - the moves;
   - the patch units' hash;
   - the check;
   - the timing;
   - under `superseded`, the old pack's sha256 and the old receivers file's hash.
3. `gate` reads the unit series from the patched pack (the unit files hold the old receivers). It adds the
   superposition check at the moved receivers alone.
4. Then the prior gate runs again, and the catalogue reruns its outcomes and report on the patched store. The ETA rows
   do not depend on the store, so they are reused.
5. After the chain, with the receivers file of the open-edge margin (239 receivers), `prune verify gate` deletes 56001's
   column from the patched store and the direct runs, re-records the receivers file in the manifest and checks the
   store. The prior gate and the catalogue's outcomes and report then run once more on the pruned store.

**Smoke test, local, 16′ for 0.5 h on the 7-row basis.** Three receivers were given fake old cells. After
`patch-units` and `patch-pack`, the patched pack was array-for-array identical to a pack built from scratch on the new
receivers. The check unit agreed at 202 of 202 receivers exactly.

**Result at 4′ (box, 2026-12-20 to 21).** The patch and the prune both pass their checks. The three receivers are
valid again, and the manifest no longer marks any row invalid.

1. **`patch-units`**:
   - 1,208 jobs: the 1,204 units, the three direct runs and the check unit;
   - 16 workers × 4 threads, 84,386 s wall from 06:11Z on 2026-12-20 (the whole patch step, with `patch-pack` and
     the gate, took 84,499 s and ended at 05:39Z on 2026-12-21);
   - 69.9 s of box time per job; a unit's median wall time was 1,117 s.

   That is no faster per job than the first build's 14 × 4 workers (71.7 s per unit): the box is memory-bound.
2. **`patch-pack`** took 71.4 s.
   - **The check passes exactly.** The check unit agrees with the patched pack at all 240 receivers, with a largest
     difference of 0 at the moved receivers and 0 at the others. The tolerance was 10⁻⁶ of each receiver's peak.
   - **The moved receivers get a signal.** That unit's peaks there: King Cove 0.53 mm; Petropavlovsk and
     RU-KAMCHATKA 3.25 mm. All three read zero before.
   - **The pack:** `06956289…` → `5a658849…` (1,882,227,334 bytes). The old one is kept as
     `greens_superseded_06956289882b.npz`.
3. **`gate`** read the unit series from the patched pack.
   - Superposition: pass, max error 6.5e-8 over 238 of 240 receivers (below 1 mm: 56001 and 56003).
   - The moved receivers alone: 3 of 3, max error 2.4e-8.
   - The projection results are unchanged, field for field: 2006 46/86 within 5 % (median 1.009, worst 1.12);
     2025 101/127 (median 0.985, worst 0.77). So the verdicts stand: fail as written, pass as restated.
4. **The prior gate and the catalogue** ran on the patched store.
   - The prior predictive file is byte-identical to the committed one (`docs/v2/prior.md`).
   - In the catalogue, only RU-KAMCHATKA's column changed (`docs/v2/catalogue.md`).

   The chain ended at 05:44Z.
5. **`prune verify gate`**, 61 s:
   - **Prune.** `dart:56001:719:0` was deleted from the pack and from the three direct runs. The pack went
     `5a658849…` → `64a139dd…` (1,875,071,242 bytes); the old one is kept as `greens_superseded_5a6588491006.npz`.
   - **Manifest.** It re-records the receivers file: sha256 `2aa883d7…`, hash `5b650577…`.
   - **`verify` passes every check:** the pack's sha256, the receivers file's sha256 and hash, the ids, the shapes,
     finite values, the time axis, and the three direct runs.
   - **Gate on the pruned store:** superposition max error 6.5e-8 over 238 of 239 receivers. The moved receivers
     still pass. The projection is unchanged.

   The prior gate and the catalogue then ran once more, at 05:52Z and 05:55Z:
   - the predictive file is byte-identical again;
   - the catalogue's results are unchanged: no zone reads a DART, and the prune leaves the pack's gauge and zone
     arrays as they were (same size and CRC-32 in both packs).

On the box, the outputs after the patch and before the prune are kept in `raw/v2/greens/<tag>/post_patch/`. The
pre-patch outputs are in `pre_patch/`.

### Grid extent and the open-edge margin (2026-12-20)

**The rule** (`greens.place`, the lead's decision of 2026-12-20). Two more conditions, at every resolution:

- **Inside the grid's extent.** A position is placed only if it lies inside the grid's cell-face extent
  (`greens.in_extent`): latitude in [lat0 − d/2, lat0 + (ny − ½) d), longitude, wrapped to within 180° of lon0, in
  [lon0 − d/2, lon0 + (nx − ½) d). Nothing outside is placed, on any side. M1's `LinearSWE.locate` differs in two
  ways. It searches up to 12 cells past the northern, southern and eastern edges. And it wraps longitudes before
  rounding, so it sends a point in the western half of the edge column 360° away. The old west-edge clause
  (`_locate_dart`) and its note are gone.
- **Two cells from every open edge.** A position whose cell lies on an open (radiating) edge row or column, or on the
  row or column next to it, goes under `outside` with the reason "on or next to the radiating boundary" (and its
  cell). An edge cell's value is set by the absorbing condition, not by the ocean a real instrument sees. A synthetic
  truth there would be an artefact of where the domain is cut, and the verifier should not score forecasts against
  it.

Every `outside` entry now carries its reason ("Atlantic basin", "outside the grid's extent", "no ocean-connected cell
within 12 cells", "on or next to the radiating boundary"). The receivers file counts them under `outside_reasons`.

**The one receiver it removes: DART 56001**, at both grids. It lies at 110.028° E. The grid's western edge face is at
110.000° E, and the edge column's centre is at 110.033° E at 4′ and 110.067° E at 8′. So 56001 is inside the extent,
in the edge column: cell (719, 0) at 4′ and (359, 0) at 8′. It is now listed under `outside`.

| Grid | Before | After | DART cells |
|---|---|---|---|
| 4′ | 240 | 239 | 132 → 131 |
| 8′ | 220 | 219 | 112 → 111 |

- No other receiver at either grid is within 2 cells of an edge or outside the extent. Every other receiver keeps its
  id, cell, depth and offset.
- M1 never used 56001. It stays a station of the real-day pool. `oracle.dart_receiver` finds no row for it, so it
  simply leaves episodes.
- Its signal from this zone was small: 0.35 mm in the 4′ superposition composite, below the gate's 1 mm floor.
- The Atlantic DARTs north of Puerto Rico (41420, 41424, 41425, 42407, 42408, 42409, 44402, and 41421) stay under
  "Atlantic basin", before any placement. The ocean rule alone would also find no ocean cell within 12 cells for any
  of their positions.

**The stores.**

- The 8′ store was pruned locally (`v2_build_greens.py prune verify --coarsen 2`):
  - pack `42f918a1…` → `76e1b510…`, the old pack kept as `greens_superseded_42f918a11821.npz`;
  - the three direct runs pruned;
  - the manifest re-records the receivers file's sha256 and hash, and its `integrity` block passes.

  Its unpatched Unalaska row stays marked invalid. The 8′ dry-run catalogues and check (b) were built on the
  unpruned store and are not rebuilt.
- The 4′ store was pruned after the patch chain, on 2026-12-21 (step 5 of the result above): pack `5a658849…` →
  `64a139dd…`, integrity check passes.
- **Smoke test, local, 16′ for 0.5 h.** The pruned pack was array-for-array identical to a pack built from scratch on
  the pruned receivers file. The pruned direct run was identical to a fresh direct run.

### Decision 17: the projection gate, restated after the fail

- **As written, the gate failed** on every basis tried (table below). The numbers stay on record.
- **Restated** (PLAN decision 17, the lead's decision of 2026-12-19). For each event, on the adopted basis:
  - the median ratio of projected to direct DART peaks within 2 %;
  - at least 90 % of the DARTs within 10 %.
- **The recorded cause** is the source models' own planes against Slab2. The 2006 plane reaches 1.7 km depth, against
  a trench at 7.5–11 km, and the 2025 moment sits 4 km shallower than Slab2 (moment-weighted).
- **Not adopted:** moving the models onto Slab2 before projecting. It would change the target.

The gate JSON keeps `pass` (as written) and adds `pass_restated` and a `restated` block per event
(`greens.projection_restated`). The restated reading of the 7-row 8′ store:

| Event | Median ratio | Within 10 % | 5–95 % of ratios | Restated |
|---|---|---|---|---|
| 2006 | 0.990 | 45 / 61 (74 %) | 0.84–1.07 | fail |
| 2025 | 0.907 | 54 / 105 (51 %) | 0.76–1.06 | fail |

**The 8′ store.**

- `raw/v2/greens/kuril_kamchatka_pacific_4m_c2_36h/greens.npz`: 869 MB, sha256 `42f918a1…`. It holds 602 units ×
  220 receivers (112 DART cells, 62 gauges, 46 zone points) × 2,161 minutes.
- The manifest is `data/v2/greens/kuril_kamchatka_pacific_4m_c2_36h_manifest.json`, the gate
  `…_gate.json`.
- The direct runs took 77 s each.
- The projected moments are Mw 8.34 (2006) and 8.88 (2025), with μ = 40 GPa.

**The 14-row basis at 8′, on the same receivers.** These are runs of the projected field, compared with the store's
direct runs:

| Event | Within 5 % | Within 10 % | Median | Worst | 5–95 % of ratios |
|---|---|---|---|---|---|
| 2006 | 42 / 61 | 60 / 61 | 1.002 | 0.89 | 0.93–1.06 |
| 2025 | 98 / 105 | 104 / 105 | 0.996 | 0.89 | 0.95–1.03 |

The real-day DARTs off Oregon (46451, 46452) are the 7-row basis's worst for 2025, at 0.59 and 0.69. On 14 rows both
fall within 5 %.

### The projection gate on the 7-row basis: a preview at 8′

The solver is linear, so a run of the projected initial surface Σ s_j u_j equals the superposition of the unit runs
(the superposition gate checks exactly this). Running it directly gives the projection gate's answer without the
unit store. At 8′, 24 h, with the pre-registered projection and check:

| Basis (rows × columns, sources) | Uplift residual 2006 / 2025 | 2006: DARTs within 5 % (median, worst ratio) | 2025: DARTs within 5 % (median, worst) |
|---|---|---|---|
| 7 × 86, 602 (the zone's basis) | 0.34 / 0.37 | 29 / 59 (0.990, 0.64) | 36 / 100 (0.906, 0.71) |
| 10 × 86, 860 | 0.19 / 0.16 | 34 / 59 (1.003, 0.86) | 80 / 100 (0.996, 0.84) |
| **14 × 86, 1,204 (`kuril_kamchatka_r14`)** | 0.15 / 0.12 | **40 / 59** (1.002, 0.89) | **93 / 100** (0.996, 0.89) |
| 21 × 86, 1,806 | 0.15 / 0.09 | 43 / 59 (1.003, 0.89) | 93 / 100 (0.993, 0.93) |
| 14 × 173, 2,422 (12.5 × 12.5 km) | 0.13 / 0.11 | 42 / 59 (1.008, 0.90) | 91 / 100 (0.994, 0.92) |

On the 14-row basis, 90 % of the ratios lie in [0.93, 1.06] (2006) and [0.95, 1.03] (2025).

**Diagnosis.**

- *Rake.* Not the cause. Setting every subfault's rake to 90° leaves the uplift residual unchanged (0.33 and 0.37).
- *The fit itself.* Not the cause either:
  - least squares without the sign constraint: 31 / 59 and 39 / 100 DARTs within 5 %;
  - NNLS on fields smoothed over about 22 km: medians 1.007 and 0.997, but the worst ratios grow to 1.66 and 1.49
    (38 / 59 and 47 / 100).
- *Down-dip resolution.* This is the cause. The models' subfaults are 20 × 10 km, and the 2025 model lies on average
  4 km shallower than Slab2 (moment-weighted; 10 % of its moment more than 9.5 km shallower). A 25-km row cannot
  place uplift and subsidence sharply enough. For 2025 the projection keeps 82 % of the target's negative volume
  (−55 vs −68 km³), and far-field peaks come out about 10 % low.
- *Along-strike resolution.* Halving the columns as well adds nothing.

**What is left.** At 14 rows and beyond, the remaining misses are 5–11 % at a few DARTs. For 2006 most lie near the
2-cm floor, at 46402, 46410 and 46414. They come from the models' own planes: 2006 is one 16° plane whose top
reaches 1.7 km, while Slab2 ends at the trench at 7.5–11 km. No basis on Slab2 can reproduce that. The gate as fixed
(every DART within 5 %) therefore fails on every basis tried. Decision 17 restates it (above). At 8′ the 14-row basis
meets the restated reading for both events.

The 4′ box run uses `kuril_kamchatka_r14`. It gives the official gate numbers at 4′. Its rows are exact halves of the
7-row rows, so the sum of a row pair stands in for a 7-row unit. Two half rectangles, each with its own dip, follow
the slab more closely than one: their summed uplift differs from the 7-row rectangle's by 2 % in L2 (median; p90 4 %,
max 5 %, at 4′).

## Method

- **Unit run.** 1 m of thrust slip on one unit source, its Okada uplift on the M1 source box (wet cells within 3° of
  the source), the V2 linear solver (`v2-linear-0.2`: 4′ grid, speed factor 0.985, Coriolis, 10 m wall, Courant 0.8),
  36 h, sampled every 60 s.
- **Receivers** (`data/v2/greens/receivers_<grid>.json`), read at the nearest ocean-connected wet cell within
  12 cells (since 2026-12-20; M1's rule was the nearest wet cell; see "Receivers cut off from the ocean" above):
  - every DART station over V1's event files, one receiver per distinct cell (126 at 4′; stations moved between
    deployments);
  - the 62 gauges of `zones.json` and `gauges_extra.json`;
  - the 46 V1 zone points.

  - the real-day pool's DARTs that no V1 event file places (`data/v2/greens/extra_darts.json`: 21346–21348,
    46451, 46452).

  That is 239 receivers at 4′ (131 DART cells) and 219 at 8′ (111), after the open-edge margin removed 56001 (see
  "Grid extent and the open-edge margin" above). The 41 Atlantic-basin and 9 Indian Ocean DARTs lie outside the
  Pacific grid.
- **Storage.** Each unit is written on its own, atomically, with its settings (greens and solver versions, config,
  basis, grid and receiver hashes). A unit whose file holds the same settings is skipped, so a stopped run resumes
  where it stopped. `pack` stacks the units into `raw/v2/greens/<tag>/greens.npz`: float32 arrays
  G_dart, G_gauge and G_zone of shape (602, receivers, 2161), deflate-compressed. The committed manifest
  `data/v2/greens/<tag>_manifest.json` holds every hash.
- **Superposition** in `GreensStore.series_sparse` adds s_j G_j in float64, in a fixed order, without BLAS, so the
  result does not depend on the machine's thread count.

### Forward runs, not reciprocity

On the box, one 4′ 36-h unit run costs 1.6–3.2 min of box time at 40 vCPUs: 32 min of wall time for 10 runs at once
while the M1 agent held about 44 vCPUs. That is close to the bandwidth-bound figure in `docs/v2/solver.md` (49 s per
24-h run at 64 vCPUs and 16 × 4 threads).

- **Forward, one run per unit source.**
  - 7-row basis: 602 runs, 16–32 h.
  - 14-row basis (needed for the projection gate): 1,204 runs, 32–64 h.
  - Both need the box's auto-stop moved ahead (at most 24 h at a time).
- **Reciprocity, one adjoint run per receiver.**
  - 240 runs, 6–13 h, whatever the basis, plus a projection of every adjoint field on the unit uplifts.
  - But the leapfrog scheme with Coriolis and radiating edges has no exact discrete adjoint yet. One would have to
    be built, for example by extracting the step's sparse matrix by stencil colouring and running its transpose, and
    checked against forward runs.

M2 uses forward runs: no new solver code, restartable unit by unit. The adjoint is the better choice from M3 on, and
already here if the basis gets finer:

- six zones (about 3,600 sources at 7 rows, 7,200 at 14) need the same 240 adjoint runs;
- forward runs would take about 190–380 h for them.

The local 8′ forward units are the reference to check an adjoint against (reciprocity at every receiver).

### Run length: 36 h, not 24 h

V1's truth window for a zone is [T_onset, T_onset + 12 h] with T_onset = ETA − 30 min. From Kuril-Kamchatka sources
the V1 ETAs reach about 22 h at the Peru and Chile zones, so their windows end near 34 h. With 24-h series those zones'
truth would be cut, and V1 would count them as lost or censored. The first 24 h of a 36-h run are the same as a 24-h
run, and episodes are still scored only to origin + 24 h.

## Gates

Both were fixed before any result.

1. **Superposition.** Unit sources of columns 60–71 and rows 0–4 (a 300 × 125 km block off southern Kamchatka), with
   slips drawn log-normal (median 5 m, σ_ln 0.6, PCG64 seed 20261219). A direct run of that composite must match
   Σ s_j G_j within 1 % of each receiver's peak, at every receiver with a direct peak ≥ 1 mm.
2. **Projection.** The USGS finite-fault models of 2006 Kuril (`usp000exfn`) and 2025 Kamchatka (`us6000qw60_1`),
   pinned in `data/v2/hindcast/ffm_sources.json`, are projected on the basis. The projection is a non-negative
   least-squares fit of the unit uplifts to the model's own initial sea surface over the wet cells. At every DART
   whose direct window peak is ≥ 2 cm, the projected run's peak in M1's DART window must be within 5 % of the direct
   run's. The window is the first 24 h, [onset − 10, onset + 120] min, with the onset at 10 % of the maximum.

## Box run

The chain runs in its own clone `/opt/tsunamisim/m2b`, shipped as a git bundle over SSM.

1. It started at 03:33Z on 2026-12-19.
2. It was stopped at 04:09Z to add the six real-day-pool DARTs to the receivers. The 10 units it had finished were
   kept in `stale_rec234/`.
3. It restarted at 04:11Z.
4. The auto-stop was moved from 10:44Z on 2026-12-19 to 04:11Z on 2026-12-20, 24 h ahead, the most allowed at a
   time. At 06:25Z on 2026-12-19 it was moved again, to 06:15Z on 2026-12-20. Neither time had the M1 agent set a
   later one.
5. The lead moved the auto-stop to 13:59Z on 2026-12-20, which covers the run.
6. At 06:55Z on 2026-12-19 two files were placed in the box checkout, uncommitted there:
   - `scripts/v2_prior.py`, with the cleaned V1-record DART metric;
   - `src/tsunamisim_v2/published.py`, from main.

   Their SHA-256 values match commit 36f422d. The prior step is a new process started after the Green's functions,
   so it reads them. The running Green's-function process does not.
7. `/opt/tsunamisim/m2b-ship`, the bundle staging directory, was removed. `/opt/tsunamisim/wt-m2b` no longer existed.
8. **Restart with 14 workers at 07:27Z on 2026-12-19.** The M1 agent's 3-h run ended at about 07:26Z, leaving one
   scoring process. The chain was stopped (only its own session) with 130 units done. Unfinished `*.tmp` unit files
   were removed, and it was restarted with 14 workers × 4 threads (56 vCPUs). Before the restart, two more files went
   into the box checkout, uncommitted there, with SHA-256 values matching commit 36f422d:
   - `src/tsunamisim_v2/greens.py`;
   - `scripts/v2_build_greens.py`.

   With these, the 4′ gate JSON carries the decision-17 restated reading. The units already done are reused, since
   a unit's file is written only when complete.

**Measured rate.** A 4′ 36-h unit took 32 min with 10 running at once, which is 3.2 min of box time per unit. The M1
agent's runs held about 44 of the 64 vCPUs at the same time, so these 10 workers got about 2.2 cores each instead of
4. At that rate the 1,204 units of `kuril_kamchatka_r14` need about 64 h, and about 32 h with the box to themselves
(40 vCPUs). The 602 units of the 7-row basis need half of that. The composite's 120 units run first, so the
superposition gate can be checked after about 6.4 h.

Later the M1 load fell to about one core, and the first 100 units took 134 min: 80 s of box time per unit, at
10 workers × 4 threads (33 vCPUs busy). At that rate the remaining 1,104 units end about 07:00Z on 2026-12-20,
24.5 h after this measurement. The direct runs, pack, gates, prior gate and 4′ catalogue then add an estimated 1–2 h.

From 06:25Z the M1 run's load came back, and only 30 units finished by 07:26Z. After the restart at 14 × 4, the first
14 units took 16.5 min together, 71 s of box time per unit. Another agent's fit process held one core. At that rate
the remaining 1,060 units would end about 04:30Z on 2026-12-20.

Measured over a longer span, from 07:45Z to 10:43Z, 126 units finished: 85 s of box time per unit (14 workers × 4
threads, load average 51 on 64 vCPUs). At that rate the remaining 934 units end about 08:40Z on 2026-12-20. The rest
of the chain should finish before the auto-stop, which the lead moved to 19:59Z on 2026-12-20.

The commands:

```
cd /opt/tsunamisim/m2b
/opt/tsunamisim/venv/bin/python -I scripts/v2_m2_run.py links      # raw/v2/grids, raw/v2/ffm -> the shared checkout
setsid nohup /opt/tsunamisim/venv/bin/python -I scripts/v2_m2_run.py greens prior catalogue \
    --basis kuril_kamchatka_r14 > runs/v2/m2/run.log 2>&1 < /dev/null &
```

- `greens` runs units, direct, pack and gate (10 workers × 4 threads, 8-row blocks) on the committed receivers file:
  132 DARTs, 62 gauges and 46 zone points at 4′.
- `prior` and `catalogue` run with 36 single-thread workers.
- `setsid` matters: SSM kills the process group of a command when the command times out.
- Rerun the same command after any stop, and it continues where it stopped.

## M3 zones

The M3 stores use the same solver (v2-linear-0.2), grid (4′, `pacific_4m`), run length (36 h), sampling (60 s) and
receivers as Kuril-Kamchatka. There are 239 receivers since DART 56001 was dropped, receivers file sha256
`2aa883d7…`. The bases are in `docs/v2/faults.md`, "M3 zones".

**Superposition gate (fixed before any M3 result).** It is the same as Kuril-Kamchatka's, applied to the basis's 12
central columns: columns (n_cols − 12) // 2 to that + 11, in the top round(5 × n_rows / 7) rows, with slips drawn the
same way (log-normal, median 5 m, σ_ln 0.6, seed 20261219). A basis with 12 columns or fewer uses all of them. No
finite-fault model is pinned for these zones, so only the superposition gate applies; there is no projection gate.

| Store | Units | Composite (cols, rows) | Boxes |
|---|---|---|---|
| `japan_trench_r18_pacific_4m_36h` | 468 | 7–18, 0–12 | box 3 |
| `cascadia_r20_pacific_4m_36h` | 720 | 12–23, 0–13 | box 3 (cols 0–26, direct run), box 2 (cols 27–35) |
| `cascadia_north_r18_pacific_4m_36h` | 216 | 0–11, 0–12 | box 5 (direct run), after its Peru-Chile half; packed store moved to box 3 |
| `aleutians_r12_pacific_4m_36h` | 1,092 | 39–50, 0–8 | box 2 |
| `aleutians_kodiak_pws_r30_pacific_4m_36h` | 810 | 7–18, 0–20 | box 3 (cols 0–20, direct run), box 2 (cols 21–26) |
| `tonga_kermadec_r14_pacific_4m_36h` | 1,414 | 44–55, 0–9 | box 1 |
| `peru_chile_r14_pacific_4m_36h` | 2,800 | 94–105, 0–9 | box 4 (cols 0–99, direct run), box 5 (cols 100–199) |

**Results.** Each store's manifest and gate are in `data/v2/greens/<tag>_manifest.json` and `<tag>_gate.json`. The
pack itself, `raw/v2/greens/<tag>/greens.npz`, stays on the box. Each manifest also carries a `verify` integrity block:
pack and receivers checksums, ids, shapes, finite values and the direct run.

| Store | Units done (box, wall time) | Superposition (1 %) | Integrity | Pack sha256 |
|---|---|---|---|---|
| `japan_trench_r18_pacific_4m_36h` | 07:05Z to 16:05Z on 2026-12-20 (box 3, 9.0 h; 69 s of box time per unit) | **pass**: max error 6.1e-8 over 238 of 239 receivers | pass | `b59c0fc6…` (718 MB) |
| `cascadia_r20_pacific_4m_36h` | box 3: cols 0–26, 04:17Z to 14:39Z on 2026-12-21 (10.4 h, 69 s per unit); box 2: cols 27–35, 08:48Z to 12:25Z (3.6 h, 72 s per unit); merged on box 3 at 12:35Z | **pass**: max error 6.8e-8 over 239 of 239 receivers | pass | `1b21e6d1…` (1,127 MB) |
| `cascadia_north_r18_pacific_4m_36h` | 11:29Z to 15:54Z on 2026-12-21 (box 5, 4.4 h; 73 s of box time per unit); the packed store moved to box 3 at 15:57Z | **pass**: max error 5.6e-8 over 239 of 239 receivers | pass (on box 5, and again on box 3 after the move) | `5d675e59…` (337 MB) |
| `aleutians_r12_pacific_4m_36h` | 07:11Z on 2026-12-20 to 05:09Z on 2026-12-21 (box 2, 22.0 h; 72 s of box time per unit) | **pass**: max error 7.8e-8 over 238 of 239 receivers | pass | `1e081044…` (1,750 MB) |
| `aleutians_kodiak_pws_r30_pacific_4m_36h` | box 3: cols 0–20, 16:06Z on 2026-12-20 to 04:17Z (12.2 h, 70 s per unit); box 2: cols 21–26, 05:11Z to 08:48Z on 2026-12-21 (3.6 h, 72 s per unit); merged on box 3 at 08:57Z | **pass**: max error 5.5e-8 over 238 of 239 receivers | pass | `8494fcbe…` (1,280 MB) |
| `tonga_kermadec_r14_pacific_4m_36h` | 07:11Z on 2026-12-20 to 11:13Z on 2026-12-21 (box 1, 28.0 h; 71 s of box time per unit) | **pass**: max error 5.6e-8 over 238 of 239 receivers | pass | `4e67d9c8…` (2,113 MB) |
| `peru_chile_r14_pacific_4m_36h` | box 4: cols 0–99, 07:11Z on 2026-12-20 to 10:52Z on 2026-12-21 (27.7 h, 71 s per unit); box 5: cols 100–199, to 11:27Z (28.3 h, 73 s per unit); merged on box 4 at 11:29Z | **pass**: max error 5.3e-8 over 238 of 239 receivers | pass | `6888a2d4…` (3,519 MB) |

**Zone stores of two bases (2026-12-21, box 3).** The Aleutians and Cascadia are each made of two bases
(`docs/v2/prior.md`, "How the stores combine into zones"). `scripts/v2_m3_zone_store.py --zone <zone>` stacks the
parts' packs into one zone store, in along-strike order. No unit runs again.

- It checks each part's pack against its manifest's sha256, and checks that the parts share the same receiver ids
  and times.
- It concatenates the DART, gauge and zone arrays along the unit axis.
- It reads the result back and compares it with the parts row by row.
- The zone's manifest, `data/v2/greens/<zone>_zone_pacific_4m_36h_manifest.json`, names the zone basis file and its
  sha256, each part's tag, unit offset, pack sha256 and integrity result, and the checks.
- Each part passed its own superposition and integrity gates (above).

`aleutians_r12` was copied from box 2 to box 3 through the bucket for this. The sha256 matched its manifest, and the
object was deleted.

| Zone store | Parts (unit offset) | Units | Wall time | Checks | Pack sha256 |
|---|---|---|---|---|---|
| `aleutians_zone_pacific_4m_36h` | `aleutians_r12` (0), `aleutians_kodiak_pws_r30` (1,092) | 1,902 | 93 s | parts' sha256, receivers and times, read-back: pass | `c904f09e…` (3,031 MB) |
| `cascadia_zone_pacific_4m_36h` | `cascadia_r20` (0), `cascadia_north_r18` (720) | 936 | 52 s | parts' sha256, receivers and times, read-back: pass | `19c4d319…` (1,464 MB) |

**Box run.**

- Five c7i.16xlarge boxes, each running 14 workers × 4 threads. The direct composite runs beside the units at
  1 × 4. A 4′ 36-h unit takes about 72 s of box time.
- Each box runs a fresh public clone at `0e65382` in `/opt/tsunamisim/m3/repo`, with this branch's M3 files placed
  over it and checked by sha256. It reads the 4′ grid from the shared checkout (sha256 `cfc8cc44…`).
- A zone split between two boxes is merged on the box with the direct run, through a temporary private S3 bucket.
  Pack and gate then run on that box.
- Cascadia was cut to 36 columns (720 units) on 2026-12-20, before any of its units ran (`docs/v2/faults.md`, "Cascadia
  north"). Its composite moved by the same rule, from columns 15–26 to 12–23. The Cascadia north store was packed on
  box 5, then moved whole (units, direct run, pack, manifest and gate) through the bucket to box 3. The season
  generator finds both Cascadia stores there. Its pack sha256 matched the manifest after the move, and `verify`
  passed again on box 3.
- Where the packs are (each under `/opt/tsunamisim/m3/repo/raw/v2/greens/`): Japan Trench, Kodiak–PWS, Cascadia and
  Cascadia north on box 3; Aleutians on box 2; Tonga-Kermadec on box 1; Peru-Chile on box 4.
- The units started with a provisional copy of the 239-receiver file. Its receivers (id, cell) are the same as the
  committed file's. Unit files carry the receivers hash, which depends only on (id, j, i), so they stay valid. The
  committed file was put on every box at 07:30Z on 2026-12-20, before any pack, so each manifest records its sha256.
