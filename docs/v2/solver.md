# V2 linear long-wave solver and seafloor source

`tsunamisim_v2` holds V2's physics. This first slice covers the hindcast gate (`docs/v2/PLAN.md`, milestone M1).
It uses numpy only (scipy is not needed) and float64 throughout. It is deterministic: the same inputs give the same
bytes, whatever the thread count. It is separate from V1: no V1 module imports it, and V1's session, tools and
scorer are unchanged.

| Module | What |
|---|---|
| `okada.py` | Okada (1985) static surface displacement of a rectangular dislocation, and its placement on a lat/lon grid |
| `ffm.py` | Parser for USGS finite-fault products (`complete_inversion.fsp`), summed Okada deformation, reader for USGS's own `surface_deformation.disp` |
| `swe.py` | Linear shallow-water equations on a sphere (`Grid`, `LinearSWE`, `Station`) |
| `hindcast.py` | Puts a V1 event's finite-fault source on the solver and samples its DARTs and gauges |
| `metrics.py` | Modelled vs observed: DART peak ratio and arrival error, Aida K and kappa at tide-gauge zones |
| `inversion.py` | M1: patches on a USGS fault, smoothed NNLS slip inversion from DART windows (`docs/v2/hindcast.md`) |
| `sitefactor.py` | M1: tide-gauge site factors fitted leave-one-event-out, Aida on the held-out events |
| `published.py` | M1a/M1b: published tsunami-constrained sources (manifest, FSP or sea-surface grid), first-wave peaks, log-ratio statistics |

| Script | What |
|---|---|
| `scripts/v2_build_bathy.py` | Fetches an ETOPO 2022 subset and builds a grid at `--res` arc-minutes (`raw/v2/grids/`) |
| `scripts/v2_fetch_ffm.py` | Fetches the USGS finite-fault products and pins their SHA-256 in `data/v2/hindcast/ffm_sources.json` |
| `scripts/v2_hindcast.py` | `run` (one event), `metrics`, `check-ffm`, `all` |
| `scripts/v2_m1.py` | The M1 gate: raw-USGS runs, event selection, patch Green's functions (`--basis`), inversions (`--fw`), forward runs, gate, lag diagnosis (`lags`) |
| `scripts/v2_m1a.py` | M1a (gated solver test from published sources: `fetch`, `check`, `run`, `gate`) and M1b (source scatter: `m1b`) |

Commands (macOS or Linux, Python 3.11 with numpy; the bathymetry build also needs netCDF4):

```bash
.venv/bin/python -I scripts/v2_build_bathy.py --res 4 --sub 2           # about 85 MB from ERDDAP; grid sha256 52e9d682…
.venv/bin/python -I scripts/v2_fetch_ffm.py [--m1]                       # verifies against the pins when present
.venv/bin/python -I scripts/v2_hindcast.py all --threads 8               # 4' grid, all ten events, then metrics
.venv/bin/python -I scripts/v2_hindcast.py all --coarsen 2 --threads 8   # the same on an 8' grid (block mean)
```

## Bathymetry

The source is NOAA NCEI ETOPO 2022 v1, 15 arc-second, surface elevation, from the same CoastWatch ERDDAP mirror that
V1 uses. It is public domain (doi:10.25921/fd45-gt74).

- **Domain.** 110°E to 65°W, 62°S to 65°N. It holds every V1 zone, the Pacific DARTs, and the open boundaries.
- **Cells.** Each model cell is the mean elevation of `sub` × `sub` ETOPO cells sampled evenly inside it (stride
  4·res/sub cells). The sample pattern is centred to within 7.5″. Land and sea are averaged together, and the solver
  decides what is wet.
- **4′ grid** (`--res 4 --sub 2`, a 2′ lattice). 1905 × 2775 cells, 4.17 M of them below sea level, 15.4 MB,
  sha256 `52e9d6824b72f36428a57caf0d51ef620d06f9ea52746160e398939ea71d734d`; elevation array (`z_sha256`)
  `4388b2f3c43cacb5d9083692ceda7de511d4feb3a43aed206c64129e871590f7`. The download is 16 netCDF files, about 81 MB in
  all.
- **2′ grid** (`--res 2 --sub 1`). The same lattice with no averaging. 3810 × 5550 cells, sha256
  `078da236030b92c4d7420d8fac40b6292457764513147931736e700ebf370adb`, `z_sha256`
  `7f583284e042871ae9abd1f84e2c356246d65eb73c56ba4fb18dbdd8e0fb2311`.
- **Reproducibility.** Both grids rebuild byte-identically on macOS (Python 3.11.9, numpy 2.4.6, zlib 1.2.12) and
  Ubuntu 24.04 (Python 3.12.3, numpy 2.4.6, zlib 1.3). The grid's `meta` stores a sha256 of each band's decoded data,
  not of the netCDF file: ERDDAP writes the request time into each file's `history` attribute, so two downloads of
  the same data differ in bytes. Until 2026-12-18 the `meta` held the file hashes, which is why the box's 2′ grid
  (`96cac26…`, re-downloaded) and the Mac's (`26ce47…`) differed although their elevation arrays are identical;
  the 4′ grid of that build is `cfc8cc44…`, with the same `z` as today's. The container's other inputs are the
  `.npy` format (numpy) and zlib's deflate output: if a different numpy or zlib ever changes the file hash,
  `z_sha256` still identifies the data.
- **Coarser grids.** `--coarsen k` block-averages the 4′ grid when it is loaded (k = 2 gives 8′).
- **Wall depth.** A cell is wet if its mean depth is at least `h_wall` = 10 m. Shallower cells are land.

## Equations and numerics

The unknowns are the volume fluxes P (east) and Q (north) in m²/s and the surface elevation η. h is the still-water
depth, R = 6371 km, φ is latitude and λ is longitude:

    ∂η/∂t + [∂P/∂λ + ∂(Q cos φ)/∂φ] / (R cos φ) = 0
    ∂P/∂t + g h ∂η/∂λ / (R cos φ) − f Q = 0
    ∂Q/∂t + g h ∂η/∂φ / R + f P = 0,          f = 2Ω sin φ

- **Grid.** An Arakawa C grid: η at cell centres, P on east/west faces, Q on north/south faces. A face's depth is the
  mean of its two cells, and a face next to a land cell carries no flux.
- **Time stepping.** Explicit leapfrog: η at whole steps, fluxes at half steps. This is the linear spherical scheme of
  COMCOT and TUNAMI-N1. The prognostic north flux is Q cos φ_face, so continuity is in exact flux form.
- **Coriolis.** Four-point averages of the other flux, applied P first (with the old Q) and then Q (with the new P).
- **Time step.** The largest step that divides 60 s and satisfies dt ≤ 0.8 / (c √(1/dx² + 1/dy²)) over every wet
  cell, with c = √(g h). That is 10 s at 4′, 20 s at 8′ and 5 s at 2′ (the CFL limits are 13.4, 26.8 and 6.7 s).
- **Coast.** A vertical reflecting wall at the 10 m depth contour: no inundation and no run-up.
- **Open edges.** The domain edges use the outgoing characteristic P = ±√(g h) η, COMCOT's radiation condition. It
  absorbs normal incidence exactly and reflects a fraction (1 − cos a)/(1 + cos a) at incidence angle a.
- **Wave speed.** `speed_factor` replaces g with g·sf². The default is 0.985 since 2026-12-18 (solver version
  `v2-linear-0.2`; `docs/v2/PLAN.md`, decision 2–3): V1's correction for elastic loading, seawater compressibility
  and self-gravitation (Watada et al. 2014). 1.0 is pure long-wave theory, as in the first slice's runs.
- **Source.** The initial condition is the Okada vertical seafloor displacement from all subfaults. It is computed on
  the wet cells within 3° of the fault, is instantaneous at the origin time, and has no Kajiura filter. As an option
  (`--horizontal`), the uplift from horizontal motion of the sloping seafloor (Tanioka & Satake 1996) is added.
- **Stations.** Each station is read at the nearest wet cell within 12 cells, sampled every 60 s for 24 h. `run.json`
  records each station's cell, its depth and its offset in km.
- **Threads.** The three phases of a step (P, Q, η) run in row strips on a thread pool. numpy releases the GIL in
  element-wise loops, and the result is bit-identical to one thread (tested).
- **Row blocking.** `block_rows` (`--block-rows`) walks each strip in blocks of that many rows, phase by phase, so a
  block's arrays stay in the core's cache across a phase's element-wise passes. The arithmetic per element is
  unchanged, so the bytes are identical (tested). On the c7i.16xlarge box with 9 runs of 7 threads at once, a 4′
  step took 120 ms without blocking and 53 ms with 8-row blocks; 16 runs × 4 threads × 8 rows gave 5.7 ms per step
  in aggregate, about 49 s of box time per 24-h 4′ run.
- **Speed.** On an Apple M4 Pro with 8 threads, a 24-h run takes:
  - 76–96 s at 4′ when the machine is otherwise idle (about 9 ms per step), with 1.5–2 GB resident;
  - 20–30 s at 8′;
  - 30 min at 2′ while the machine was running other jobs (idle, the work is 8× the 4′ run).

  The solver is limited by memory bandwidth. On the EC2 c7i.16xlarge (64 vCPU) without row blocking, nine 24-h 4′
  runs at once took 900–920 s each, about 102 s of box time per run.

## Okada and the finite-fault convention

- **Okada formulas.** `okada85` implements equations (25)–(30) of Okada (1985) with Chinnery's notation, the paper's
  singularity rules, and the separate branch for a vertical fault (cos δ = 0). It reproduces Table 2, case 2 of the
  paper (x = 2, y = 3, d = 4, δ = 70°, L = 3, W = 2) to all four printed figures, for all nine displacements
  (strike-slip, dip-slip and tensile; ux, uy, uz). Tested.
- **Placement.** `subfault_displacement` places a subfault from its centre on a local tangent plane (equirectangular
  about the mid-latitude). The fault dips to the right of strike, and the rake follows Aki & Richards. Tests: a
  thrust lifts its trench side and moves it seaward, and a rotation leaves the field unchanged.
- **USGS geometry.** USGS FSP files state "coordinates are given for center of each subfault". Strike and dip come
  per segment, and Dx and Dz come from the segment header or else the `Invs` line. The parser checks that the row
  count equals (LEN/Dx)·(WID/Dz).
- **Check against USGS.** `v2_hindcast.py check-ffm` compares this code's Okada field with the vertical deformation
  USGS publishes with each model (`surface_deformation.disp`). The RMS difference is 0.7–3.3% of the peak (table
  below).

| Event | Subfaults (segments) | USGS max \|uz\| at its points (m) | this code (m) | RMS diff / max |
|---|---:|---:|---:|---:|
| 2010 Maule | 236 (5) | 2.95 | 3.05 | 1.4% |
| 2011 Tohoku | 325 (3) | 5.28 | 5.32 | 1.1% |
| 2012 Haida Gwaii | 180 (1) | 0.32 | 0.50 | 3.2% |
| 2013 Santa Cruz | 260 (1) | 0.56 | 0.55 | 0.7% |
| 2014 Iquique | 400 (5) | 1.19 | 1.09 | 1.0% |
| 2015 Illapel | 450 (1) | 0.63 | 0.77 | 2.1% |
| 2020 Simeonof | 345 (1) | 0.66 | 0.65 | 1.2% |
| 2021 Kermadec | 456 (1) | 0.76 | 0.77 | 1.8% |
| 2021 Chignik | 294 (1) | 0.96 | 0.94 | 2.0% |
| 2025 Kamchatka | 465 (3) | 8.11 | 7.36 | 3.3% |

The remaining differences are largest at single points next to shallow fault edges. That is where USGS's grid
(20 × 20 to 100 × 100 points) and rounding in its published centre depths matter most. Placing subfaults by their
top centre instead would shift the field by half a subfault width.

## Known errors and limits

These are deliberate simplifications. Each one biases the hindcast in a known direction.

1. **No dispersion.** Long-wave theory propagates short waves too fast and does not spread them. The effect grows
   with distance and with smaller sources. Small events (Mw ≲ 8, source size under about 4× the depth) arrive too
   compact and too high at distant DARTs. Their leading-wave timing errs by minutes over thousands of km.
2. **No nonlinearity, no friction, no inundation.** The coast is a reflecting wall at 10 m depth. Harbour gauges sit
   in 2–10 m of water behind breakwaters, so their amplitudes need shoaling and resonance the model cannot produce.
   At 4′ a gauge is read at the nearest wet cell, typically 20–300 m deep and 4–12 km away. Expect modelled gauge
   heights to be low (Aida K > 1) and scattered. The fix is nested 1′ and finer grids around the gauges; a
   Green's-law factor fitted afterwards would be tuning.
3. **Rigid Earth.** At speed factor 1.0, far-field arrivals are 1–2% early (Watada et al. 2014). The hindcast DARTs
   show it: the median arrival error is about −1.7% on Tohoku. The default speed factor 0.985 removes most of it
   (table in `docs/v2/hindcast.md`).
4. **Instantaneous source.** The rupture's 1–3 minutes (per-subfault `TRUP` in the FSP) are ignored, so near-field
   arrivals are early by up to the rupture time. No Kajiura filter is applied: features under about 3× the water
   depth reach the surface unsmoothed, which slightly overstates very short wavelengths. The horizontal-motion term
   is off by default.
5. **Grid.** At 4′ (7.4 km) a 20 km wave has under 3 cells per wavelength. The leapfrog scheme then has strong
   numerical dispersion, slowing and spreading the short components. Islands under about 10 km wide vanish, and
   shelves are smoothed.
6. **Domain.** The domain is the Pacific only. Indian Ocean DARTs are excluded from the metrics, and waves that leave
   through the open edges never return.
7. **Source models.** USGS finite-fault models are inverted from teleseismic (and some geodetic) data. They are not
   tsunami models: they smooth slip and under-resolve the shallowest slip (Tohoku's 50 m near the trench is absent).
   A tsunami hindcast with them tests the solver and the source together.

## Determinism

`series.npz` and `run.json` carry no wall-clock field. JSON keys are sorted, and the zip entries have a fixed date.
The solver's per-element arithmetic does not depend on the thread split, and the tests check that 1 and 3 threads
give identical bytes. Bytes are reproducible on the same platform and numpy build. Across CPU architectures,
float64 results can differ in the last bits (fused multiply-add, vector widths), so the Linux reference runs should
pin their own hashes.
