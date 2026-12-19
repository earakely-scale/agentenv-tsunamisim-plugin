# V2 Green's functions: Kuril-Kamchatka unit sources (M2)

One linear run per unit source of the fault basis (`docs/v2/faults.md`), sampled every minute at every DART, gauge and
V1 zone point. The solver is linear, so the wave of any slip vector s is Σ_j s_j G_j(t). Code:
`src/tsunamisim_v2/greens.py`; runner: `scripts/v2_build_greens.py`; committed outputs: `data/v2/greens/`.

## Status

<!-- RESULTS -->

## Method

- **Unit run.** 1 m of thrust slip on one unit source, its Okada uplift on the M1 source box (wet cells within 3° of
  the source), the V2 linear solver (`v2-linear-0.2`: 4′ grid, speed factor 0.985, Coriolis, 10 m wall, Courant 0.8),
  36 h, sampled every 60 s.
- **Receivers** (`data/v2/greens/receivers_<grid>.json`), read at the nearest wet cell within 12 cells as in M1:
  - every DART station over V1's event files, one receiver per distinct cell (126 at 4′; stations moved between
    deployments);
  - the 62 gauges of `zones.json` and `gauges_extra.json`;
  - the 46 V1 zone points.

  234 receivers at 4′ and 214 at 8′. The 51 Atlantic and Indian Ocean DARTs lie outside the Pacific grid.
- **Storage.** Each unit is written on its own, atomically, with its settings (greens and solver versions, config,
  basis, grid and receiver hashes). A unit whose file holds the same settings is skipped, so a stopped run resumes
  where it stopped. `pack` stacks the units into `raw/v2/greens/<tag>/greens.npz`: float32 arrays
  G_dart, G_gauge and G_zone of shape (602, receivers, 2161), deflate-compressed. The committed manifest
  `data/v2/greens/<tag>_manifest.json` holds every hash.
- **Superposition** in `GreensStore.series_sparse` adds s_j G_j in float64, in a fixed order, without BLAS, so the
  result does not depend on the machine's thread count.

### Forward runs, not reciprocity

The cost is set by the solver's speed on the box (`docs/v2/solver.md`). With 16 runs × 4 threads and 8-row blocks, a
24-h 4′ run costs about 49 s of box time (64 vCPUs; the solver is limited by memory bandwidth). A 36-h run costs
about 74 s. The M1 Green's-function runs were only a few hours long, so their timings do not carry over.

- **Forward: 602 runs.** That is 12.3 h of box time on all 64 vCPUs. At the 40 vCPUs allowed it takes between 12 h
  (bandwidth-bound) and 20 h (linear in vCPUs), **most likely about 15 h**. That is more than the box's 12-h shutdown
  timer, so the run needs one extension (`sudo shutdown -c && sudo shutdown -h +720`) at launch and a second about
  11 h later.
- **Reciprocity: one adjoint run per receiver, 234 runs.** That is about 6 h (5–8 h), plus a projection of every
  adjoint field on the unit uplifts at each output minute. But the leapfrog scheme with Coriolis and radiating edges
  has no exact discrete adjoint yet. One would have to be built, for example by extracting the step's sparse matrix
  by stencil colouring and running its transpose, and checked against forward runs.

M2 uses forward runs: no new solver code, restartable by unit, about 9 h more box time. The adjoint pays off at M3.
Its fields can be projected on every zone's unit sources at once, so one adjoint set (the same 234 receivers, about
6 h) replaces all of M3's forward runs: about 3,600 sources, roughly 90 h. The local 8′ forward units are the
reference to check it against (reciprocity at every receiver).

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

The SSO session behind the box helper expired at 22:47Z on 2026-12-18. The job is ready and restartable:

```
git clone /opt/tsunamisim/repo /opt/tsunamisim/wt-m2b      # then fetch the M2 branch from a git bundle
cd /opt/tsunamisim/wt-m2b
nohup /opt/tsunamisim/venv/bin/python -I scripts/v2_m2_run.py links greens prior catalogue > runs/v2/m2/run.log 2>&1 &
```

- `links` points `raw/v2/grids` and `raw/v2/ffm` at the shared checkout's copies; nothing is downloaded.
- `greens` runs receivers, units, direct, pack and gate with 10 workers × 4 threads, about 15 h. Extend the
  shutdown timer at launch and again about 11 h later.
- `prior` and `catalogue` run with 36 single-thread workers.

Rerun the same command after any stop and it continues where it stopped.
