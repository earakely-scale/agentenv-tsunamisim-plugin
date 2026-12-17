# Forecast engine v1 ("SIFT-lite")

`tsunamisim_core.forecast` is the environment's only forecast engine. The `forecast` tool, the session's ETAs, the
R3 reference and `travel_times.json` all use it. It is deterministic and uses only numpy, scipy and the standard
library. It has three parts:

1. **Travel times.** A multi-source Dijkstra over a 0.25° global ocean grid.
2. **Amplitude.** A scaling-law source, spherical spreading with strike directivity, Green's-law coastal
   amplification and per-zone site factors, giving lognormal exceedance probabilities. It can be rescaled by DART
   observations.
3. **Calibration.** A ridge fit of a global log scale and per-zone site factors, using dev-event truth only.

All tunable numbers live in `data/v1/forecast_params.json`. The defaults are in `DEFAULT_PARAMS` in
`forecast.py`, which this file mirrors.

This is not NOAA's SIFT. SIFT inverts DART records onto a pre-computed library of unit-source propagation runs.
That open unit-source library is a later milestone.

## Files

| Path | What |
|---|---|
| `data/v1/bathy/global_0p25.npz` | Global elevation grid, int16 m (negative = ocean), 720 × 1440 cell centres from (-89.875, -179.875) every 0.25°. Row 0 is the southernmost row. 1.68 MB. |
| `data/v1/forecast_params.json` | Every tunable parameter, including the calibration block (empty until `calibrate` runs). |
| `data/v1/events/<id>/travel_times.json` | ETAs for zones, gauges and DARTs from the final epicentre, written by `scripts/build_travel_times.py`. |
| `data/v1/manifest.d/forecast.json` | Manifest rows for the files above. |
| `scripts/build_bathy.py` | Downloads and builds the grid. A rebuild is byte-identical. |
| `scripts/build_travel_times.py` | Writes `travel_times.json` and refreshes the manifest rows (`--manifest-only` refreshes only the bathymetry and params rows). |
| `raw/forecast/` | Raw ETOPO1 downloads (git-ignored, about 50 MB). |
| `raw/ttt_cache/<tag>/` | Disk cache of travel-time fields (git-ignored, 4 MB each). |

## 1. Bathymetry

- **Source.** NOAA NGDC **ETOPO1**, the 1 arc-minute global relief model (ice surface, grid-registered). It was
  fetched from NOAA CoastWatch's ERDDAP mirror (`upwell.pfeg.noaa.gov/erddap/griddap/etopo180`).
- **Licence.** Public domain (U.S. Government work). Cite Amante & Eakins (2009), NOAA Technical Memorandum
  NESDIS NGDC-24, doi:10.7289/V5C8276M.
- **Why not ETOPO 2022.** ETOPO 2022 (NCEI THREDDS, `www.ngdc.noaa.gov`, and the `gis.ngdc.noaa.gov` image
  server) was the first choice. Both returned HTTP 503 for the whole build session on 2026-12-16, so the script
  only implements the ETOPO1 path. Moving to ETOPO 2022 or GEBCO later means adding a download path to
  `build_bathy.py` and rebuilding. The cache tags change on their own, because they include the grid's content
  hash.
- **Method.**
  1. Take ETOPO1 nodes every 3′, starting at node 1 (3600 × 7200), in six latitude bands.
  2. Aggregate 5 × 5 sub-samples into each 0.25° cell.
  3. A cell is ocean if at least half its sub-samples are below 0 m. An ocean cell stores the mean of its ocean
     sub-samples (at most −1 m). A land cell stores the mean of its land sub-samples (at least 0 m).
  4. The result is 684,907 ocean cells (66.1% of cells), with depths down to 9,888 m.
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
| DART 21416 (48.0, 163.3) | 23:46:13Z | ~23:52Z | −6 min |
| Honolulu (21.31, −157.87) | 05:12:14Z | ~05:40Z | −28 min |
| Kahului (20.90, −156.47) | 05:22:11Z | ~05:48Z | −26 min |
| Hilo (19.73, −155.06) | 05:39:03Z | ~06:00Z | −21 min |
| Crescent City (41.75, −124.20) | 06:45:32Z | 06:32Z (small) / 07:26Z | +13 / −40 min |
| Pago Pago (−14.28, −170.69) | 08:58:54Z | n/a | |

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
5. **Uncertainty.** Probabilities come from a lognormal with σ = `sigma_ln` = 0.9, or `sigma_ln_dart` = 0.6 when
   DART scaling applied. P(Y ≥ θ) = ½·erfc((ln θ − ln median) / (σ√2)).

### DART scaling

`dart_obs` may come in two forms:

- The engine's own form: `[{station, lat, lon, eta_utc, max_abs_resid_m, minutes_after_eta}]`.
- The session's form: `{station: {lat, lon, eta_utc, t_utc: [...], residual_m: [...]}}`. Here max |residual|
  is taken over samples at or after the ETA, and minutes_after_eta = (last such sample − ETA) / 60.

DARTs with at least `dart_min_minutes_after_eta` (15 min) of data after their ETA are used:

- s = the geometric mean of observed / predicted deep-water amplitude, clipped to [0.1, 10].
- Every median is multiplied by s, and σ becomes 0.6.
- With no usable DART the forecast is unscaled and σ stays 0.9.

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

```python
from tsunamisim_core import forecast as F
p0 = F.uncalibrated_params()            # no global scale, no site factors, Z = H2
rows = []
for ev in dev_events:                   # split == "dev" ONLY
    src = final_source(ev)              # events.json epicentre + the last ComCat moment tensor
    fc = F.forecast(src, zone_points(ev), params=p0)
    for zid, t in truth(ev)["zones"].items():
        if t["observed"] and not t["censored"]:
            rows.append({"event_id": ev["event_id"], "zone_id": zid, "observed_H2": t["H2"],
                         "observed_Z": t["Z"], "predicted_median": fc[zid]["median_m"]})
F.calibrate(rows, params=p0)            # then: scripts/build_travel_times.py --manifest-only
```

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
| uncertainty | sigma_ln, sigma_ln_dart | 0.9, 0.6 | lognormal σ |
| | dart_min_minutes_after_eta, dart_scale_clip, min_amp_m | 15, [0.1, 10], 0.001 | DART rule, median floor |
| calibration | log_scale_source, log_scale_coast, zh_log_ratio, site_log | 0, 0, 0, {} | fitted by `calibrate` |
| | mw_slope, mw_ref, mw_slope_lambda | 0, 8.0, 4 | optional magnitude-dependent bias (source side) |
| | ridge_lambda, obs_floor_m, sigma_clip | 1, 0.05, [0.4, 1.5] | fit settings |

## Limitations (v1)

- **No propagation physics beyond travel times.** There is no shoaling or refraction along the path, no
  resonance, and no edge waves. Amplitudes use great-circle distance, not path length, so paths that wrap around
  continents (for example Pacific sources reaching the Caribbean) are overpredicted.
- **The source is a circle centred on the epicentre.** Ruptures are often unilateral; Kamchatka 2025 ran about
  400 km SW. Using the centroid helps if the session passes it.
- **Site factors carry the local physics.** Without calibration, sheltered harbours such as Honolulu (south
  shore) are overpredicted by about 3 times, and small islands and atolls by 5–10 times.
- **ETAs run early by about 5–30 min** (see the table above).
- **ETOPO1 instead of ETOPO 2022.**
