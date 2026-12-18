# Forecast engine v1 ("SIFT-lite")

`tsunamisim_core.forecast` is the environment's only forecast engine. The `forecast` tool, the session's ETAs, the
R3 reference and `travel_times.json` all use it. It is deterministic and uses only numpy, scipy and the standard
library. It has three parts:

1. **Travel times.** A multi-source Dijkstra over a 0.25° global ocean grid.
2. **Amplitude.** A scaling-law source, spherical spreading with strike directivity, Green's-law coastal
   amplification and per-zone site factors, giving lognormal exceedance probabilities. It can be rescaled by DART
   observations.
3. **Calibration.** A ridge fit of a global log scale, a magnitude slope and per-zone site factors, using
   dev-event truth only (fitted by `scripts/calibrate_forecast.py` on 2026-12-16; re-fitted on 2026-12-17 on the 9
   dev events of the re-split; section 4).

All tunable numbers live in `data/v1/forecast_params.json`. The defaults are in `DEFAULT_PARAMS` in
`forecast.py`, which this file mirrors.

This is not NOAA's SIFT. SIFT inverts DART records onto a pre-computed library of unit-source propagation runs.
That open unit-source library is a later milestone.

## Files

| Path | What |
|---|---|
| `data/v1/bathy/global_0p25.npz` | Global elevation grid, int16 m (negative = ocean), 720 × 1440 cell centres from (-89.875, -179.875) every 0.25°. Row 0 is the southernmost row. 1.68 MB. |
| `data/v1/forecast_params.json` | Every tunable parameter, including the calibration block fitted on the 9 dev events (section 4). |
| `data/v1/events/<id>/travel_times.json` | ETAs for zones, gauges and DARTs from the final epicentre, written by `scripts/build_travel_times.py`. |
| `data/v1/manifest.d/forecast.json` | Manifest rows for the files above. |
| `scripts/build_bathy.py` | Downloads and builds the grid. A rebuild is byte-identical. |
| `scripts/calibrate_forecast.py` | Fits the calibration block on dev events only, prints the dev, leave-one-event-out and eval checks, and writes `forecast_params.json` (section 4). |
| `scripts/build_travel_times.py` | Writes `travel_times.json` and refreshes the manifest rows (`--manifest-only` refreshes only the bathymetry and params rows). |
| `raw/forecast/` | Raw ETOPO 2022 downloads (git-ignored, about 99 MB; the ETOPO1 downloads, about 50 MB, if `--source etopo1` was run). |
| `raw/ttt_cache/<tag>/` | Disk cache of travel-time fields (git-ignored, 4 MB each). |

## 1. Bathymetry

- **Source (since 2026-12-17).** NOAA NCEI **ETOPO 2022 v1**, the 15 arc-second global relief model (surface
  elevation, cell-centred, heights relative to EGM2008). It is fetched from NOAA CoastWatch's ERDDAP mirror
  (`coastwatch.pfeg.noaa.gov/erddap/griddap/ETOPO_2022_v1_15s`, variable `z`). NCEI's own servers failed during
  the build: the THREDDS server (`www.ngdc.noaa.gov/thredds`) returned HTTP 503 on 2026-12-16 and timed out on
  2026-12-17, and the HTTP download directory returned 404 on 2026-12-17.
- **Licence.** Public domain (U.S. Government work). Cite NOAA National Centers for Environmental Information
  (2022), ETOPO 2022 15 Arc-Second Global Relief Model, doi:10.25921/fd45-gt74.
- **Previous source.** NOAA NGDC ETOPO1 (1 arc-minute, ice surface, grid-registered; ERDDAP
  `upwell.pfeg.noaa.gov/erddap/griddap/etopo180`; Amante & Eakins 2009, doi:10.7289/V5C8276M). It was used until
  2026-12-16 and stays available as `build_bathy.py --source etopo1`, which still rebuilds the old grid byte for
  byte (sha256 `83f7c425…`).
- **Method.**
  1. Take every 12th ETOPO 2022 cell (3′ spacing), starting at cell 6, so the 5 × 5 sub-samples of each 0.25° cell
     sit symmetrically about its centre (7.5″ off). That is 3600 × 7200 values, downloaded in six latitude bands
     (16.5 MB each). For ETOPO1: every 3rd node from node 1.
  2. Aggregate 5 × 5 sub-samples into each 0.25° cell.
  3. A cell is ocean if at least half its sub-samples are below 0 m. An ocean cell stores the mean of its ocean
     sub-samples (at most −1 m). A land cell stores the mean of its land sub-samples (at least 0 m).
  4. The result is 683,724 ocean cells (65.9% of cells), with depths down to 9,679 m (ETOPO1: 684,907 cells,
     66.1%, down to 9,888 m).
- **Change from ETOPO1.** 950 cells changed from land to ocean and 2,133 from ocean to land. On cells that are
  ocean in both grids the median depth change is −4 m (5th to 95th percentile −174 to +137 m), a median relative
  change of 1.2%. Over the 828 zone ETAs of the 18 original events the median shift is −0.3 min (5th to 95th
  percentile −2.5 to +1.0 min; extremes −5.4 and +2.8 min). The travel-time cache tags change on their own, because
  they include the grid's content hash.
- **Known coarseness.** Islands narrower than about 15 km vanish, and larger islands shrink to whole cells. The
  Big Island of Hawaii, for example, is about 8 cells. Harbour gauges sit on land cells, which is why ETAs and
  offshore depths are read over a neighbourhood (below).

## 2. Travel times

`travel_time_field(lat, lon, mw=None, params=None)` returns a float32 (720, 1440) array of seconds after the
origin, with `inf` on land and in unreachable basins.

- **Graph.** Ocean cells are the nodes. With `neighbours = 16` (the default) the edges are the 8 king moves plus
  the 8 knight moves; `neighbours = 8` gives king moves only.
  - A diagonal edge needs at least one of its two orthogonal cells to be ocean, so waves cannot leak through land
    corners.
  - A knight edge needs both cells it crosses to be ocean.
  - Edge time = great-circle length between the cell centres × ½ (1/c_a + 1/c_b), with
    c = `speed_factor` · sqrt(9.81 · max(depth, `h_min_m` = 20 m)).
  - The graph has about 10.8 M directed edges and takes 0.5 s to build. It is built once per process and uses
    about 130 MB resident; the build peaks at about 350 MB of process memory.
- **Why 16 neighbours.** On a uniform ocean the 8-neighbour metric overestimates great-circle travel times by up
  to 8%, depending on direction. The 16-neighbour metric errs by under 3% (tested in
  `test_travel_time_metric_on_uniform_ocean`). The brief asked for 8-neighbour edges; 16 is a deliberate
  accuracy upgrade. Switch back with `travel_time.neighbours = 8`.
- **`speed_factor = 0.985`.** Long-wave theory on a rigid Earth predicts far-field arrivals about 1–2% early,
  because it ignores elastic loading, seawater compressibility and self-gravitation (Watada, Kusumoto & Satake
  2014, JGR 119:4287). Set it to 1.0 for pure shallow-water speeds.
- **Seeds.** Every ocean cell within `seed_radius_over_l` · L of the epicentre starts at t = 0, with
  L = 10^(0.5·Mw − 1.8) km and a default radius of L/2. With no Mw, or no ocean cell in that radius, the seed is
  the nearest ocean cell.
- **Cache.** The key is (round(lat, 1), round(lon, 1), round(mw, 1)), and the field is computed for the rounded
  values. Fields are kept in memory (up to 16) and on disk under `raw/ttt_cache/<tag>/`. The tag hashes the grid
  content, edge set, speeds, seeding and length law. Fields are float32 on both paths, so cached and fresh fields
  are bit-identical (tested). Set `TSUNAMISIM_CACHE_DIR` to move the cache.
- **Speed.** One field takes about 0.14 s, or about 0.65 s cold with the graph build. The target was 5 s.
- **`eta_at(field, lat, lon)`.** The minimum of the field over ocean cells within `eta_radius_deg` = 0.6° of
  arc of the point. Returns `None` if there are none (for example inland).
- **Other entry points.** `travel_times(source, points)` and its alias `etas(...)`, which is the session's ETA
  hook, return `{id: eta_utc}`.

### Checks against observed arrivals

All checks use Kamchatka, 2025-07-29: origin 23:24:52Z, epicentre (52.49, 160.24), Mw 8.8.

Observed onsets were read by eye from the CO-OPS 1-minute residuals: Honolulu 05:40Z, Kahului 05:48Z, Hilo
06:00Z, Crescent City a small rise at 06:32Z with the clear arrival at 07:26Z, and DART 21416 23:52Z. These
readings are research notes, not shipped data. The earliest observed Hawaii maxima were 05:48–06:23Z.

| Point | v1 ETA (16-nb, L/2 seeds, 0.985) | Observed onset | v1 − observed |
|---|---|---|---|
| DART 21416 (48.0, 163.3) | 23:46:12Z | ~23:52Z | −6 min |
| Honolulu (21.31, −157.87) | 05:11:31Z | ~05:40Z | −28 min |
| Kahului (20.90, −156.47) | 05:21:19Z | ~05:48Z | −27 min |
| Hilo (19.73, −155.06) | 05:38:24Z | ~06:00Z | −22 min |
| Crescent City (41.75, −124.20) | 06:45:08Z | 06:32Z (small) / 07:26Z | +13 / −41 min |
| Pago Pago (−14.28, −170.69) | 08:58:26Z | n/a | |

(ETOPO 2022 grid. On the ETOPO1 grid these were 0 to 1 min later: 23:46:13Z, 05:12:14Z, 05:22:11Z, 05:39:03Z,
06:45:32Z and 08:58:54Z.)

The ETAs run early, which is the safe side, since truth windows start at ETA − 30 min. Most of the bias comes from
seeding a full L/2 = 199 km circle: the real uplift reached the trench about 120 km SE of the epicentre, not 199
km. The 0.6° minimum adds more, as does the 0.25° grid shrinking islands.

For comparison:

- **Point source** (`seed_radius_over_l = 0`): Hawaii is 11–17 min early and DART 21416 is 11 min late.
- **8 neighbours with L/2 seeds**: Hawaii is 11–20 min early, but only because the 8-neighbour metric error
  happens to cancel the seeding error.

Sanity checks on other events:

- **Maule 2010:** Hilo 14.5 h (observed about 14.5 h), Hachinohe 22.3 h (about 22 h).
- **Tohoku 2011:** Hilo 7.6 h (about 7.5 h), Crescent City 9.4 h (about 9.5–10 h).

## 3. Amplitude

`forecast(source, points, dart_obs=None, params=None, details=False)`

- **`source`.** `{origin_utc, lat, lon, depth_km, mag, strike, dip, rake}`. Strike, dip, rake and depth may be
  None.
- **`points`.** `[{id, lat, lon, kind}]`, where kind is `"zone"` (the default when missing), `"gauge"` or
  `"dart"`.
- **Returns.** `{id: {eta_utc, median_m, median_z_m, sigma_ln, p03, p1, p3}}`.
  - `median_m` is the H2 (half-swing) median and sets `p03`.
  - `median_z_m` = `median_m` · exp(`zh_log_ratio`) is the crest median and sets `p1` and `p3`. This matches the
    contract's hazard matching: Y₁ = H2, Y₂ = Y₃ = Z.
  - With `details=True` a `_meta` entry carries the source terms and the DART scaling.
- **`params`.** None (the shipped file over the defaults), a path, or a partial dict merged over the shipped file.

### Physics, with every number in `forecast_params.json`

1. **Source size and slip.**
   - M0 = 10^(1.5·Mw + 9.1) N·m.
   - L = 10^(0.5·Mw − 1.8) km.
   - W = min(L/2, 150 km).
   - Mean slip D = M0 / (μ L W), with μ = 4×10¹⁰ Pa.
2. **Mechanism and uplift.** u0 = c_mech · taper(depth) · D.
   - c_mech = c_ss + (c_dip − c_ss) · s, with c_thrust = 0.3, c_normal = 0.2 and c_ss = 0.05.
   - s = max sin²(rake) over **both** nodal planes. The auxiliary plane is computed, so the result does not
     depend on which plane ComCat lists first.
   - Reverse or normal sense comes from the sign of the rake.
   - With no rake, the source is treated as a thrust (conservative).
   - The depth taper is piecewise linear through (0, 1), (60 km, 1), (100 km, 0.05), (200 km, 0.01).
3. **Deep-water wave.**
   - a(R) = `split` · u0 · sqrt(R0 / (R0 + X)) · d(az).
   - `split` = 0.5 is the outgoing half of the initial hump. R0 = L/2.
   - X = 6371 km · sin(R / 6371 km) is spherical spreading, which refocuses waves beyond 90°. Past 90°, X is
     floored at 2000 km so it stays finite near the antipode.
   - R is the great-circle distance from the epicentre.
   - **Directivity.** d = 1 − g·cos(2(az − strike)), with g = 0.6·(1 − W/L)·s. The strike is that of the
     shallower-dipping plane, and az is the initial bearing to the point. With an unknown strike, d = 1.
4. **Coast.** Zones and gauges are multiplied by
   (h_off / 10 m)^0.25 · exp(`log_scale_coast` + `site_log[id]`).
   - h_off is the median depth of ocean cells 0.35–0.65° of arc from the point. If there are none, it is the
     nearest ocean cell within 2°. It is clipped to [10, 6000] m.
   - DARTs get the deep-water value only.
   - Every point is multiplied by exp(`log_scale_source`).
5. **Uncertainty.** Probabilities come from a lognormal with σ = `sigma_ln`, or `sigma_ln_dart` when DART scaling
   applied (defaults 0.9 and 0.6; both 0.495 as calibrated). P(Y ≥ θ) = ½·erfc((ln θ − ln median) / (σ√2)).

### DART scaling

`dart_obs` may come in two forms:

- The engine's own form: `[{station, lat, lon, eta_utc, max_abs_resid_m, minutes_after_eta}]`.
- The session's form: `{station: {lat, lon, eta_utc, t_utc: [...], residual_m: [...]}}`. Here max |residual|
  is taken over samples from the ETA to ETA + `dart_window_h` (2 h), after dropping samples more than
  `dart_spike_m` (3 m) from an 11-sample running median (transmission glitches), and minutes_after_eta = (last such
  sample − ETA) / 60. This is the same quantity as the calibration's DART rows (section 4).

A DART is used if it has at least `dart_min_minutes_after_eta` (15 min) of data after its ETA and its uncalibrated
deep-water prediction is at least `dart_min_pred_m` (0.05 m):

- s = exp(median of ln(observed / predicted)) over the used DARTs (`dart_aggregate` = "median"; "mean" gives the
  geometric mean), clipped to [0.1, 10]. The prediction includes `log_scale_source` and the magnitude term, so s
  replaces both.
- Every median is multiplied by s, and σ becomes `sigma_ln_dart`.
- With no usable DART the forecast is unscaled and σ stays `sigma_ln`.

Why these rules (2026-12-16, dev events only). Replaying the session's DART observations on the dev events with the
earlier rule (all samples after the ETA, no despiking, every DART, geometric mean) showed transmission glitches
entering s (51407: 30.4 m for Haida Gwaii, 32413: 20.7 m for Iquique; s reached 4.4 for Haida Gwaii at origin +
6 h), and later noise and tide-fit drift inflating the maximum. On dev, DARTs far from the source read 0.009–0.02 m
of noise over 2 h, so a DART whose predicted signal is a few millimetres reports noise / signal, not a source bias.
With the calibration fixed, R3's dev skill was 0.642 under the earlier rule and 0.728 under these rules. One rule at
a time: no window 0.704, no despike 0.728, no 0.05 m minimum 0.739, geometric mean 0.722. The 0.05 m minimum costs
0.011 on dev, all of it on Haida Gwaii. (These skills are on the truth, calibration and session of 2026-12-16; they
were not re-run after the 2026-12-17 fixes.) It stays because it matches the calibration's DART rows and guards events
smaller than any dev event (the smallest is Mw 7.8). The previous behaviour is
`{"dart_window_h": null, "dart_spike_m": null, "dart_min_pred_m": 0, "dart_aggregate": "mean"}`.

**Re-check on the new dev set (2026-12-17, scoring v1b; not changed).** The rules above were chosen on the dev set of
2026-12-16. Two of its events, Maule and Illapel, are eval since the re-split (`docs/data-events.md` section 4). The
check was re-run on the 9 new dev events only, with the new calibration (section 4) held fixed and one rule changed at
a time, on truth v1b-1 and the calibration fitted on it (not re-run for truth v1b-2, which moves the shipped row to
0.489). R3's pooled dev S (dev ΣC(idle) = 80.24, one threat event):

| Variant | dev S | ΣC | false-alarm cost, null events |
|---|---:|---:|---:|
| shipped rules | 0.488 | 41.09 | 4.56 |
| no 2 h window | 0.497 | 40.38 | 6.40 |
| no despike | 0.488 | 41.09 | 4.56 |
| no 0.05 m minimum | 0.544 | 36.57 | 3.72 |
| geometric mean | 0.528 | 37.90 | 2.64 |
| previous behaviour (all four) | 0.618 | 30.65 | 3.01 |

On the new dev set the shipped rules no longer give R3 its best skill. Most of the difference is on two events:
Iquique 2014 (C 17.41 shipped against 12.40 previous) and Haida Gwaii 2012 (9.00 against 5.44). With Maule also in
dev (10 events) the order is the same: shipped 0.702, previous 0.752. The rules are unchanged, because a change
alters the agent's `forecast` tool and needs a decision. If they are re-selected on dev, refit the calibration
afterwards: its DART rows use `dart_window_h` and `dart_min_pred_m`.

### Kamchatka 2025 check (uncalibrated defaults)

| Point | A: origin only | B: + Mww mechanism (198.5/18.1/51.4) | C: A + DART 21416 = 0.85 m | D: B + DART | Observed H2 |
|---|---|---|---|---|---|
| Hilo | 1.10 m | 1.44 m | 1.45 m | 1.99 m | 1.51 m |
| Kahului | 0.93 m | 1.21 m | 1.22 m | 1.68 m | 1.74 m |
| Honolulu | 0.98 m | 1.27 m | 1.29 m | 1.76 m | max residual ≈ 0.35 m (sheltered south shore; needs a site factor) |
| Pago Pago | 0.99 m | 0.99 m | 1.30 m | 1.38 m | 0.95 m |
| Crescent City | 0.62 m | 0.65 m | 0.81 m | 0.90 m | n/a |
| DART 21416 (deep) | 0.65 m | 0.61 m | 0.85 m (scaled) | 0.85 m | 0.85 m crest |

The DART scale factor s is 1.31 in case C and 1.39 in case D.

For other events, the uncalibrated medians are roughly right for Maule 2010 and Kamchatka 2025. They are about 2–3
times too high at Hawaii for Tohoku 2011, whose L = 562 km is longer than the real slip patch. The calibration
below exists to correct biases like these.

## 4. Calibration

`calibrate(rows, dart_rows=None, params=None, write=True, path=None)` writes `data/v1/forecast_params.json`.
`scripts/calibrate_forecast.py` builds the rows and calls it:

```bash
.venv/bin/python scripts/calibrate_forecast.py             # fit on dev, print the checks, write forecast_params.json
.venv/bin/python scripts/calibrate_forecast.py --dry-run   # fit and print only (--json out.json for everything)
.venv/bin/python scripts/build_travel_times.py --manifest-only   # refresh the manifest row of forecast_params.json
```

- **Split.** Only `split == "dev"` events enter the fit (the script asserts it). Eval and showcase events are
  printed as a check afterwards and never fitted on.
- **Source.** The FINAL solution: events.json epicentre, depth and `mw_final`, plus strike, dip and rake of the last
  moment tensor in `comcat_versions.json`. The predicted median comes from `uncalibrated_params()`, which resets
  everything `calibrate` fits (scales, site factors, slope, Z/H2 ratio and both σ), so refitting is idempotent.
- **Zone rows.** `{event_id, zone_id, mw, observed_H2, observed_Z, predicted_median}` for each zone truth.json marks
  observed and not censored. Censored zones (H2 and Z are lower bounds only) are skipped: none on the current dev
  set (before the re-split: 2 Maule, 1 Illapel). Decision D1 is built in: y uses H2 (the 0.3 m advisory), and `zh_log_ratio` carries the ratio of Z (used
  for the 1 m and 3 m warnings) to H2.
- **DART rows.** For each DART of a dev event: observed_m = max |residual| over [ETA, ETA + `dart_window_h`] using
  `dart.residual` (the agent's de-tided residual, tide fitted before the origin; spikes dropped), with only samples
  released by origin + 24 h. Two blocks retrieved later (41420 for Maule, 46403 for Chignik) read 1.2–1.6 m and
  were never visible in real time. A row needs at least 30 event-mode (1-min or 15-s) samples in the window and an
  uncalibrated deep-water prediction of at least 0.05 m (the run-time rule). predicted_m = the uncalibrated
  deep-water amplitude.

**Model.** y = ln max(H2, f) − ln max(pred, f) = b + s_zone + e.

- f = `obs_floor_m` = 0.05 m.
- The fit is ridge least squares: λ = `ridge_lambda` = 1 on the zone terms, with b unpenalised. This shrinks zones
  seen in few events toward 0.
- σ = the residual RMS with n − trace(hat) degrees of freedom, clipped to [0.4, 1.5]. `sigma_ln_dart` becomes
  min(0.6, σ).
- `zh_log_ratio` = the mean ln(Z / H2).
- Optional `dart_rows` (`[{event_id, station, observed_m, predicted_m}]`, with uncalibrated deep-water
  predictions) set `log_scale_source`, and `log_scale_coast` takes the remainder of b. Without DART rows the whole
  bias is assigned to the coast, so DART scaling never double-counts a source bias it has measured itself.
- **Optional magnitude slope.** If every row also carries `mw` (the magnitude used for the prediction), the fit
  adds β·(Mw − 8.0), ridge-shrunk with λ = `mw_slope_lambda` = 4, and stores β as `mw_slope`. It is applied with
  the source term, so DART scaling cancels it. The preliminary truth below is why this term exists:
  overprediction grows with magnitude.
- Rows are sorted first, so the fit does not depend on row order (tested). `predicted_median` must come from
  `uncalibrated_params()`; otherwise the calibration compounds.
- `tests/test_forecast.py::test_calibration_script_reproduces_shipped_params` refits from the shipped data and
  requires the shipped block exactly. When dev truth or DART files change, re-run the script and the manifest
  refresh.

### Fit shipped on 2026-12-17 (9 dev events, after the re-split; refit on truth v1b-2)

The block was fitted on 2026-12-17 on the 9 dev events of the re-split (`docs/data-events.md` section 4), on the
ETOPO 2022 grid, and refit the same day on truth v1b-2 (the IOC unit check and the tide QC, `docs/data-sealevel.md`).
`scripts/calibrate_forecast.py --dry-run` reproduces it exactly, and a test checks that it does.

Truth v1b-2 removed four dev zone rows (SV-ACAJUTLA in Haida Gwaii 2012, Iquique 2014, the Iquique aftershock and
Simeonof 2020, whose sensor did not record the tide) and lowered PW-MALAKAL's Kuril 2006 reading (0.057 → 0.027 m, the
right sensor). Against the block fitted on truth v1b-1: global b −0.6890 → −0.6925, `log_scale_coast` −0.4140 →
−0.4175 (`log_scale_source` −0.2751, unchanged: the DART rows did not change), `mw_slope` −0.9442 → −0.9290,
`zh_log_ratio` +0.2087 → +0.2022, σ 0.4980 → 0.4954, LOEO RMS 0.5196 → 0.5168, LOEO mean log score −0.082 → −0.0825.
The site factor of SV-ACAJUTLA drops from +0.59 to +0.46 and PW-MALAKAL's from −0.65 to −0.66; no other zone moves by
more than 0.005.

Inputs:

- 296 zone rows over 44 zones. CO-TUMACO and MX-GUERRERO have no dev rows and keep the global scale.
- No censored zones skipped.
- 56 DART rows: Kuril 13, Haida Gwaii 5, Santa Cruz 7, Iquique 9, Iquique aftershock 3, Simeonof 6, Kermadec 2,
  Chignik 11.
- The dev events span Mw 7.7 to 8.3.

The block it replaces was fitted on the 7 dev events of the earlier split (Maule, Haida Gwaii, Iquique, Illapel,
Simeonof, Kermadec, Chignik), on the ETOPO1 grid and truth v1a-1. The two fits use different events, so their spreads
do not compare like for like: the new dev set has no event above Mw 8.3, and its residuals are smaller. Refitting the
old 7 events on the ETOPO 2022 grid and truth v1b-1 gives nearly the old block: coast −0.2582, slope −0.5969,
σ 0.5792.

| | Before: 7 dev events | After: 9 dev events (shipped) |
|---|---|---|
| zone rows / zones / DART rows | 246 / 44 / 44 | 296 / 44 / 56 |
| Mw range of the fit | 7.8–8.8 | 7.7–8.3 |
| global b (`fitted.global_log_scale`) | −0.646 (×0.52 at Mw 8.0) | −0.693 (×0.50 at Mw 8.0) |
| `log_scale_source` | −0.392 | −0.275 |
| `log_scale_coast` | −0.254 | −0.417 |
| `mw_slope` | −0.598 (×0.62 at Mw 8.8) | −0.929 (×0.48 at Mw 8.8, ×1.75 at Mw 7.4) |
| `zh_log_ratio` | +0.166 (Z ≈ 1.18 × H2) | +0.202 (Z ≈ 1.22 × H2) |
| `sigma_ln` = `sigma_ln_dart` | 0.579 (208.3 dof) | 0.495 (257.6 dof) |
| `site_log` | −0.79 to +1.06 | −0.66 to +0.95 |
| uncalibrated residual, mean (sd), RMS | −0.72 (0.81), 1.09 | −0.66 (0.71), 0.97 |
| in-sample residual, mean (sd), RMS | −0.04 (0.51), 0.51 | −0.03 (0.45), 0.45 |
| LOEO residual, mean, RMS | −0.03, 0.61 | −0.04, 0.52 |
| LOEO mean log score (H2 ≥ 0.3 m, Z ≥ 1 m) | −0.153 | −0.0825 |

**Site factors.**

- Lowest: PW-MALAKAL −0.66, MH-MAJURO −0.63, KI-TARAWA −0.54, FM-POHNPEI −0.53, KI-KIRITIMATI −0.48.
- Highest: PE-CALLAO +0.95, CL-TALCAHUANO +0.89, HI-KAHULUI +0.80, JP-HOKKAIDO-E +0.53, CL-IQUIQUE +0.53
  (SV-ACAJUTLA +0.46, +0.59 before the truth v1b-2 refit).
- Hawaii: Honolulu −0.17, Nawiliwili −0.11, Kawaihae +0.06, Hilo +0.30, Kahului +0.80.
- Change from the old 7-event block (computed on truth v1b-1): median 0.11, largest 0.48. The largest changes are
  CL-VALPARAISO +0.26 → −0.22, AS-PAGOPAGO +0.49 → +0.08 and GU-APRA −0.79 → −0.46. Maule and Samoa 2009 gave those
  zones their largest dev readings, and both are eval now.

**Residuals.** The residual is ln(observed H2 / median), with f = 0.05 m. LOEO refits without the event and scores it:

| Event | Mw | n | uncalibrated mean (sd) | in-sample mean (sd) | LOEO mean (sd) |
|---|---|---|---|---|---|
| 2006-11-15-kuril | 8.3 | 8 | −0.53 (0.85) | +0.46 (0.46) | +0.55 (0.52) |
| 2012-10-28-haida-gwaii | 7.8 | 39 | −0.19 (0.69) | +0.25 (0.45) | +0.29 (0.51) |
| 2013-02-06-santa-cruz | 8.0 | 35 | −0.56 (0.69) | +0.10 (0.47) | +0.11 (0.53) |
| 2014-04-01-iquique | 8.2 | 39 | −0.94 (0.91) | −0.03 (0.58) | −0.06 (0.66) |
| 2014-04-03-iquique-aftershock | 7.7 | 37 | −0.51 (0.57) | −0.05 (0.24) | −0.07 (0.27) |
| 2016-11-13-kaikoura | 7.8 | 31 | −0.41 (0.45) | −0.02 (0.31) | −0.02 (0.34) |
| 2020-07-22-simeonof | 7.8 | 35 | −0.57 (0.41) | −0.17 (0.32) | −0.20 (0.37) |
| 2021-03-04-kermadec | 8.1 | 38 | −0.85 (0.72) | −0.10 (0.40) | −0.12 (0.47) |
| 2021-07-29-chignik | 8.2 | 34 | −1.26 (0.46) | −0.36 (0.39) | −0.48 (0.44) |
| all dev | | 296 | −0.66 (0.71), RMS 0.97 | −0.03 (0.45), RMS 0.45 | −0.04, RMS 0.52 |

**LOEO variants.** RMS, then the mean log score of the binary outcomes H2 ≥ 0.3 m and Z ≥ 1 m (higher is better):

- shipped: 0.517 / −0.0825
- without the magnitude slope: 0.554 / −0.0815
- global scale and slope only, no site factors: 0.656 / −0.0877

DART rows do not change these numbers. The shipped variant (slope and DART rows) is the one specified before; it was
not changed after the eval check below.

**Exceedances.** The engine still forecasts fewer exceedances than dev observed:

- LOEO: H2 ≥ 0.3 m expected 10.0 against 15 observed; Z ≥ 1 m expected 0.46 against 1 observed (CL-IQUIQUE in Iquique
  2014).
- In-sample: 9.5 against 15, and 0.56 against 1.

σ = 0.495 is the in-sample spread at the final solution over Mw 7.7 to 8.3. It is smaller than the LOEO spread
(0.52), than the old σ (0.579, fitted with Maule and Illapel) and than the run-time error.

**R3 on dev (dev-only check; 2026-12-17, scoring v1b, truth v1b-2).** Pooled dev S, with dev ΣC(idle) = 80.24, 54% of
it from Iquique:

- `runs/refs-v1b2`, in-sample: 0.489 (0.488 in `runs/refs-v1b`, truth v1b-1).
- Refit on 8 dev events, R3 run on the 9th (LOEO): 0.407 (0.406 on truth v1b-1).
- R5 on the same events: 0.139.

These numbers do not compare with the earlier dev S of 0.733, which was on other events. Under scoring v1c-1 (the
decision D2 costs and R3's per-minute Bayes rule; `runs/refs-v1c`), in-sample dev S is 0.312 on ΣC(idle) = 1.26 de,
96% of it from Iquique; the LOEO run was not repeated.

**Eval check (report only, not fitted on).** Mean (sd) of ln(observed H2 / median) at the final solution, for every
event outside dev:

| Event | split | Mw | n | uncalibrated | calibrated |
|---|---|---|---|---|---|
| 2007-08-15-pisco | eval | 8.0 | 8 | −0.51 (0.96) | +0.21 (0.56) |
| 2009-09-29-samoa | eval | 8.1 | 31 | +0.08 (0.84) | +0.74 (0.66) |
| 2010-02-27-maule | eval | 8.8 | 26 | −0.98 (0.86) | +0.45 (0.62) |
| 2011-03-11-tohoku | showcase | 9.1 | 30 | −1.26 (0.78) | +0.42 (0.53) |
| 2015-09-16-illapel | eval | 8.3 | 32 | −0.44 (0.98) | +0.45 (0.70) |
| 2016-04-16-ecuador | eval | 7.8 | 39 | −0.71 (0.45) | −0.26 (0.39) |
| 2016-12-17-new-ireland | eval | 7.9 | 31 | +0.09 (0.17) | +0.09 (0.17) |
| 2021-02-10-loyalty | eval | 7.7 | 31 | −0.61 (0.51) | −0.17 (0.35) |
| 2022-09-19-michoacan | eval | 7.6 | 42 | −0.01 (0.43) | +0.14 (0.34) |
| 2023-12-02-mindanao | eval | 7.6 | 38 | −0.47 (0.55) | −0.17 (0.41) |
| 2025-07-16-sand-point | eval | 7.3 | 44 | +0.17 (0.36) | +0.17 (0.36) |
| 2025-07-20-kamchatka-foreshock | eval | 7.4 | 45 | −0.11 (0.40) | −0.05 (0.35) |
| 2025-07-29-kamchatka | eval | 8.8 | 45 | −1.00 (0.95) | +0.44 (0.73) |
| 2025-09-18-kamchatka-m78 | eval | 7.8 | 41 | −0.48 (0.52) | −0.03 (0.34) |
| 2025-10-10-davao | eval | 7.4 | 35 | −0.09 (0.43) | +0.00 (0.34) |
| 2025-12-08-aomori | eval | 7.6 | 38 | −0.47 (0.42) | −0.24 (0.42) |
| 2026-03-24-tonga-deep | eval | 7.5 | 34 | +0.08 (0.14) | +0.08 (0.14) |
| 2026-04-20-sanriku | eval | 7.4 | 38 | −0.22 (0.34) | −0.15 (0.32) |
| 2026-06-07-sarangani | eval | 7.8 | 41 | −0.57 (0.58) | −0.07 (0.43) |
| 2026-11-30-rat-islands | eval | 7.4 | 43 | +0.17 (0.33) | +0.17 (0.33) |

Four events do not change: Sand Point (strike-slip), New Ireland 2016, Tonga (234 km deep) and Rat Islands
(strike-slip). Every median there is below the 0.05 m floor both before and after calibration, and the positive means
are gauge noise above the floor.

The events above Mw 8 outside dev have calibrated means of +0.42 to +0.74. At the final solution, before DART
scaling, their median is therefore 1.5 to 2.1 times below the observed H2. The magnitude slope, fitted on Mw 7.7 to
8.3, is extrapolated there.

The same fit with Maule 2010 added to dev (the alternative split, `docs/data-events.md` section 4) gives slope −0.66.
Its means are then Kamchatka +0.19, Tohoku +0.09, Illapel +0.33 and Samoa +0.70. (This comparison and the R3 table
below are on truth v1b-1 and the 400-call cap; they were not re-run for truth v1b-2.)

R3 barely changes between the two calibrations. Once DARTs have seen the wave, DART scaling replaces the source term
and the slope. R3's C under the shipped and the alternative calibration:

| Event | shipped | alternative |
|---|---:|---:|
| Kamchatka | 73.2 | 67.4 |
| Maule | 25.2 | 25.5 |
| Tohoku | 10.9 | 10.9 |
| Illapel | 19.8 | 23.1 |

Nothing was changed after this check.

**ETA seeding (task check, dev only; not changed; 2026-12-16, on that day's truth and dev set, which included Maule
and Illapel).** On dev zones with H2 ≥ 0.15 m and T_z after the window start (n = 76), T_z − ETA has a median of
26.7 min (p10 10.2, p90 111.4; 3% negative) with `seed_radius_over_l` = 0.5, the engine's default, which this check
left unchanged. Other values give 23.2 min at 0.35 (3% negative), 20.7 min at 0.25 (7% negative) and 14.6
min at 0 (32% negative, 18% more than 10 min late). T_z is the first 0.1 m crossing, which comes after the onset, so
most of the lag is not ETA error. A smaller radius gains at most 6 min, makes more ETAs late, and would need truth.json
rebuilt (truth windows start at ETA − 30 min). The radius stays at 0.5.

### Uncalibrated engine vs preliminary truth

This is a check only, with no tuning. The events are all eval events, and the numbers come from
`truth_prelim.json`, which the truth builder produced with provisional ETAs, using all zones observed for each
event. The table gives the mean and spread of ln(observed H2 / predicted median):

| Event | Mw | n zones | mean | sd |
|---|---|---|---|---|
| 2025-07-29 Kamchatka | 8.8 | 44 | −1.02 | 0.91 |
| 2025-09-18 Kamchatka | 7.8 | 37 | −0.53 | 0.49 |
| 2025-07-20 Kamchatka foreshock | 7.4 | 41 | −0.10 | 0.37 |
| 2025-07-16 Sand Point | 7.3 | 44 | +0.16 | 0.33 |
| 2026-11-30 Rat Islands | 7.4 | 7 | +0.08 | 0.15 |

The worst Kamchatka overpredictions are at small islands and atolls (Majuro, Tarawa, Palau, Guam, Pohnpei,
Rarotonga), sheltered harbours (Honolulu, Nawiliwili) and RU-KAMCHATKA, where the observed H2 is 0.06 m against
a 2.4 m prediction. That last value is worth checking in truth. Green's law with a deep annulus depth does not
represent the low amplification at small steep islands; per-zone site factors absorb it.

For every one of the 44 Kamchatka zones, the engine's ETA is 19–190 min before the observed T_z (the first
|r| ≥ 0.1 m), so the truth window (ETA − 30 min) always contains T_z.

## Parameter reference (`forecast_params.json`)

| Block | Key | Default | Meaning |
|---|---|---|---|
| travel_time | neighbours | 16 | 8 or 16 (adds knight moves) |
| | h_min_m | 20 | minimum depth in the speed law |
| | speed_factor | 0.985 | multiplies sqrt(gh) |
| | seed_radius_over_l | 0.5 | seed radius as a fraction of L |
| | eta_radius_deg | 0.6 | neighbourhood for `eta_at` |
| source | mu_pa, l_a, l_b, w_max_km | 4e10, 0.5, −1.8, 150 | scaling laws |
| | c_thrust, c_normal, c_strike_slip | 0.3, 0.2, 0.05 | uplift / slip |
| | depth_taper_km | (0,1) (60,1) (100,0.05) (200,0.01) | uplift taper with hypocentre depth |
| | default_depth_km | 20 | if depth is missing |
| propagation | split, r0_over_l | 0.5, 0.5 | outgoing share; R0 = 0.5 L |
| | spherical, antipode_floor_km | true, 2000 | spherical spreading |
| | directivity_gmax | 0.6 | directivity gain scale |
| coast | h_coast_m, green_exponent | 10, 0.25 | Green's law |
| | h_off_annulus_deg, h_off_fallback_deg, h_off_clip_m | [0.35, 0.65], 2, [10, 6000] | offshore depth |
| uncertainty | sigma_ln, sigma_ln_dart | 0.9, 0.6 (shipped: 0.495, 0.495) | lognormal σ |
| | dart_min_minutes_after_eta, dart_scale_clip, min_amp_m | 15, [0.1, 10], 0.001 | DART rule, median floor |
| | dart_window_h, dart_spike_m, dart_min_pred_m, dart_aggregate | 2, 3, 0.05, "median" | DART observation and selection rules |
| calibration | log_scale_source, log_scale_coast, zh_log_ratio, site_log | 0, 0, 0, {} (shipped: −0.275, −0.417, 0.202, 44 zones) | fitted by `calibrate` |
| | mw_slope, mw_ref, mw_slope_lambda | 0, 8.0, 4 (shipped slope −0.929) | optional magnitude-dependent bias (source side) |
| | ridge_lambda, obs_floor_m, sigma_clip | 1, 0.05, [0.4, 1.5] | fit settings |

## Limitations (v1)

- **No propagation physics beyond travel times.** There is no shoaling or refraction along the path, no
  resonance, and no edge waves. Amplitudes use great-circle distance, not path length, so paths that wrap around
  continents (for example Pacific sources reaching the Caribbean) are overpredicted.
- **The source is a circle centred on the epicentre.** Ruptures are often unilateral; Kamchatka 2025 ran about
  400 km SW. Using the centroid helps if the session passes it.
- **Site factors carry the local physics.** Without calibration, sheltered harbours such as Honolulu (south
  shore) are overpredicted by about 3 times, and small islands and atolls by 5–10 times. The site factors come
  from 9 dev events (1 to 9 rows per zone, ridge-shrunk), so they are rough.
- **Calibrated at the final solution only.** The fit uses each dev event's final epicentre, magnitude and
  mechanism. Early solutions (magnitude underestimates, no mechanism) add error that σ = 0.495 does not include.
- **The magnitude slope is fitted on Mw 7.7–8.3 only.** Since the 2026-12-17 re-split, dev has no event above
  Mw 8.3 and none below 7.7. The slope of −0.929 is therefore an extrapolation on both sides: ×0.48 at Mw 8.8 and
  ×0.36 at Mw 9.1, against ×1.75 at Mw 7.4 and ×1.92 at Mw 7.3, all relative to Mw 8.0. At the final solution, the
  report-only eval check shows the Mw 8.1–9.1 events outside dev forecast 1.5 to 2.1 times too low before DART
  scaling (section 4). The slope sits on the source side, so DART scaling cancels it once DARTs have seen the wave.
  σ = 0.495 comes from moderate events only.
- **ETAs run early by about 5–30 min** (see the table above; the seed-radius check in section 4).
- **Calibration and the re-split.** The block was refit on 2026-12-17 on the 9 dev events of the re-split, on
  the ETOPO 2022 grid and truth v1b-2 (section 4). `test_calibration_script_reproduces_shipped_params` requires the
  shipped block exactly. Maule and Illapel, which the previous block was fitted on, are eval events now. The DART
  run-time rules chosen with them on 2026-12-16 are unchanged; see section 3 for their re-check on the new dev set.
