# V2 Green's functions: Kuril-Kamchatka unit sources (M2)

One linear run per unit source of the fault basis (`docs/v2/faults.md`), sampled every minute at every DART, gauge and
V1 zone point. The solver is linear, so the wave of any slip vector s is Σ_j s_j G_j(t). Code:
`src/tsunamisim_v2/greens.py`; runner: `scripts/v2_build_greens.py`; committed outputs: `data/v2/greens/`.

## Status

The lead adopted the 14-row basis (`kuril_kamchatka_r14`) for Tier 1 on 2026-12-19. The 8′ 7-row products are dry-run
material.

| Store | Units | Where | State | Superposition (1 %) | Projection as written (every DART within 5 %) | Projection restated (decision 17) |
|---|---|---|---|---|---|---|
| `kuril_kamchatka_pacific_4m_c2_36h` (8′, 7 rows, dry run) | 602 | local, 6,790 s with 8 workers | **complete**, packed | **pass**: max error 6.0e-8 over 217 receivers | **fail**: 2006 31/61 (median 0.990, worst 0.64); 2025 36/105 (median 0.907, worst 0.59) | **fail**: 2006 74 % within 10 %; 2025 median 0.907, 51 % within 10 % |
| `kuril_kamchatka_r14_pacific_4m_36h` (4′, 14 rows, **adopted**) | 1,204 | box, from 04:11Z on 2026-12-19 | running: 270 of 1,204 units at 10:43Z, 14 workers since 07:27Z; units done about 08:40Z on 2026-12-20 | pending (its 120 units run first) | <!-- R14P --> pending; the 8′ runs below predict 2006 42/61 and 2025 98/105, so a fail | pending; the 8′ runs below predict a pass |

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
- **Receivers** (`data/v2/greens/receivers_<grid>.json`), read at the nearest wet cell within 12 cells as in M1:
  - every DART station over V1's event files, one receiver per distinct cell (126 at 4′; stations moved between
    deployments);
  - the 62 gauges of `zones.json` and `gauges_extra.json`;
  - the 46 V1 zone points.

  - the real-day pool's DARTs that no V1 event file places (`data/v2/greens/extra_darts.json`: 21346–21348,
    46451, 46452).

  That is 240 receivers at 4′ (132 DART cells) and 220 at 8′ (112). The 41 Atlantic-basin and 9 Indian Ocean DARTs
  lie outside the Pacific grid. 56001 lies 0.6 km west of the grid's western edge (4′). The grid's index wraps
  longitudes, so such a point would land 360° away. Points within the 12-cell search radius west of the edge
  therefore go to the nearest wet cell inside, which for 56001 is the open edge column, noted in the receiver.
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
