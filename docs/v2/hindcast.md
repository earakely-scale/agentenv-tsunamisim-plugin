# V2 hindcast: first results against the M1 physics gate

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

## What was run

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

## Metrics

All metrics are defined in `src/tsunamisim_v2/metrics.py`; its docstring gives every constant.

### DART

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

### Gauges

- **Truth.** Each V1 truth zone with an observed gauge contributes H2: the largest trough-to-crest swing (V1's
  zig-zag, 0.02 m) in the 12 h after V1's onset.
- **Model.** The same quantity in the modelled series at the gauge's nearest wet cell.
- **Gate set.** Zones with observed H2 ≥ 0.3 m.
- **Exclusions.** Censored zones, and zones whose observed swing ends after the run. No gate gauge stayed flat in
  the model (`n_model_flat` = 0 in every event).
- **Aida.** log K is the mean of ln(O/M), and log κ is its standard deviation.

## Results

### 4′ grid, speed factor 0.985 (recommended setting)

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

### 4′ grid, speed factor 1.0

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

### 8′ grid, speed factor 1.0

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

### 2′ grid (Tohoku only), speed factor 0.985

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

## Gate check (4′, speed factor 0.985)

| Criterion (`PLAN.md`, M1) | Result | Pass? |
|---|---|---|
| DART arrivals within 3% of travel time | 79% of resolved arrivals; far field 95% (median 0.0%); near field (< 1500 km) median −4.1% | Far field yes; overall no (target: 80% of all) |
| DART peaks within 20% | 27% (pooled median ratio 0.78; event medians 0.29–1.76) | No |
| Gauges with observed H2 ≥ 0.3 m: K in [0.8, 1.25], κ ≤ 1.6 | Pooled K 2.24, κ 2.06 (73 gauge-events). Best event: Tohoku, K 1.58, κ 1.60; at 2′ K 1.16 but κ 1.75 | No |
| At least 15 events | 10 | No |

## Why it fails: likely causes, with the evidence

### 1. DART amplitudes: the source models dominate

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

### 2. Near-field arrivals on wide shelves (Chignik, Simeonof): source position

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

### 3. Far-field arrivals: the speed factor fixes them

- **At speed factor 1.0** the far field runs early by 1.5% (median), the rigid-Earth bias noted in
  `docs/v2/solver.md`.
- **At 0.985** (V1's correction; Watada et al. 2014) the median is 0.0%, and 42 of 44 DARTs are within 3%.
- **Recommendation.** Make 0.985 the V2 default.

### 4. Gauges: the coast, not the source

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

### 5. Other limits

- **Tsunami size.** Several events have few DARTs above the 2 cm, 3σ floor (Kermadec 1, Simeonof 2).
- **Gauge coverage.** Four events have no gauge zones with observed H2 ≥ 0.3 m.
- **Event count.** The gate needs 15 events or more, with a wider spread.

## Determinism

- **Re-runs matched.** All ten 8′ runs and the 4′ Maule run were run again later, under different machine load. All
  15 re-run `series.npz` files matched the originals byte for byte (SHA-256).
- **Threads.** The test suite checks that 1 and 3 threads give identical bytes.
- **Hashes across platforms.** Hashes are platform-specific (`docs/v2/solver.md`). The Linux runs should pin their
  own.

## What would pass the gate, in order of cost

1. **Speed factor 0.985 as the default.** Available now as `--speed-factor 0.985`. Make it the default when the
   solver version is frozen for the Green's functions.
2. **Tsunami-constrained published sources** for the gate events, next to USGS. This separates solver error from
   source error. No compute to speak of.
3. **Five or more events** (candidates in `PLAN.md`, M1).
4. **Nested 1′ to 15″ gauge grids.** Needed for the gauge criterion. On the Linux box: a few hours per event set.
5. **Optional extras.** Kinematic rupture (FSP `TRUP`), a Kajiura filter, and a dispersive correction for Mw < 8.
   Each is a few hundred lines. They matter mostly in the near field and for small sources, and are not the cause
   of the event-wide DART biases above.
