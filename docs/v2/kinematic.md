# V2 kinematic rupture timing (off by default; not adopted for M2)

PLAN decision 16 lists kinematic rupture timing in the synthetic prior as a candidate feature. The oracle agent found
a realism gap that it could explain. In the synthetic world, a forecast from the released solution scatters against
the truth from DART to DART within an event by 0.20–0.24 (σ_ln). Real USGS-source forecasts, on M1b's cleaned metric,
scatter by 0.45. Instantaneous sources have no directivity. In M1, kinematic timing was the one ladder step that
helped: Kamchatka's ~400 km rupture to the SW raised the southern DARTs by 8–23 % (`docs/v2/hindcast.md`, step (c)).

| Item | State |
|---|---|
| Code | `src/tsunamisim_v2/kinematic.py`, with one entry point `kinematic.station_series` |
| Used by | the catalogue's outcomes (`catalogue.outcomes`, `scripts/v2_build_catalogue.py`), and the season generator's station signals (gauges, zone points, DARTs, continuous truth: `scripts/v2_generate_season.py`) |
| Default | **off.** `data/v2/prior/kuril_kamchatka.json` is unchanged, so every caller gets the instantaneous wave byte for byte (checked on the toy season and on the first 40 rows of the n20000 catalogue) |
| Proposed parameters | `data/v2/prior/kuril_kamchatka_kinematic.json` (sha256 `68ddf9c0…`): the default plus a `kinematic` block |
| Evidence | DRY RUN, on the 8′ store (602 units). Not a gate. Compared with the real point-source target in "Against the real point-source target" |
| Decision | **not adopted for M2** (lead, 2026-12-19). The function stays in the code, off by default. It is a candidate for V3's near-field desk, where rupture duration matters for arrival times |

## Method

The Green's functions are instantaneous: unit j's uplift appears at the origin, and the wave is
x(t) = Σ_j s_j G_j(t). In a real rupture, unit j starts slipping at t_j and slips over a rise time T_r. The solver is
linear and time-invariant, so

    x(t) = Σ_j s_j (G_j ∗ h_j)(t),    h_j = a unit-area boxcar slip rate on [t_j, t_j + T_r].

This needs no new solver runs.

- **Onsets.** t_j is the rupture front's travel time from the hypocentre to unit j's centre, along the straight
  on-fault path (along strike, down dip). The front moves at v_r where the fault is deeper than 15 km and at the
  slower v_shallow above it, with the depth along the path taken as linear between its ends.
- **Exact on the 1-min grid.** The delay and the boxcar become weights on a few whole-minute lags. These are exact
  for the linear interpolant of each G_j (`lag_weights`, from the hat function's integral). The wave is then a sum
  of ordinary superpositions, one per lag, added in increasing lag order. Everything is elementwise numpy in a
  fixed order, so it is deterministic.
- **DARTs.** A bottom-pressure sensor rides the seafloor, so the DART signal is the time-shifted *dynamic* part
  (each unit's offset removed before the shift; `dynamic=True`). The generator adds the instantaneous offset back
  at the origin sample, where the DART emulator expects it and removes it.
- **Sub-stores.** The onsets use basis indices. A dry-run sub-store is read through `unit_rows`.
- **Cost.** Median 2 distinct lags per scenario (p90 4, max 20). The station series take 2.5× as long as
  instantaneous ones (200 prior scenarios at the 8′ gauge and zone rows: 0.87 s against 0.35 s).
- **Tests** (`tests/test_v2_kinematic.py`, 8 tests):
  - v_r → ∞ reproduces the instantaneous result exactly;
  - a shifted unit is exactly the time-shifted Green's function, and a fractional delay is its linear interpolant;
  - the lag weights sum to 1 with the boxcar's mean delay;
  - the onsets follow the rupture front, slower in the shallow row;
  - the entry point equals the array form;
  - dynamic series and sub-store rows behave as described above;
  - draws are off by default and reproducible;
  - the generator times the truth only from a variant, and leaves the source and site terms unchanged.

## Proposed parameters (`kuril_kamchatka_kinematic.json`)

Drawn per event from their own stream, PCG64([seed, index, 2]). The source draw (stream [seed, index]) and the site
terms (stream 1) are unchanged.

| Parameter | Draw | Source |
|---|---|---|
| v_r, below 15 km | U[1.5, 2.5] km/s | Finite-fault inversions of Mw ≥ 7 megathrust events assume or resolve this range (Ye, Lay, Kanamori & Rivera 2016, JGR 121, 826–844; they fix 2.0–3.0 km/s where the data cannot resolve it) |
| v_shallow, 5–15 km | U[1.0, 1.5] km/s, not above v_r | Slower rupture in the near-trench domain A (Lay et al. 2012, JGR 117, B04311), as in tsunami earthquakes (Kanamori 1972; Polet & Kanamori 2000, GJI 142, 684–702) |
| T_r (every unit) | 2.03e-9 M0^(1/3) s (M0 in dyne cm), times a log-normal factor with σ_ln 0.3 | Somerville et al. 1999, SRL 70, 59–80; Melgar & Hayes 2017, GRL 44, 9691–9698, find the self-similar form holds for M7–M9 finite faults. σ_ln is provisional |

- **Median rise times:** 4.7 s at Mw 8.0, 8.4 s at Mw 8.5 and 14.9 s at Mw 9.0. All are short against the 60-s
  sampling, so the onsets carry the effect.
- **Check against the two USGS finite faults** (FSP headers):
  - 2025 Kamchatka: avVr 1.92 km/s, avTr 27.1 s.
  - 2006 Kuril: avVr 2.01 km/s, avTr 7.5 s.
  - Both speeds sit inside the range. The 2025 rise time is 2.3× the scaling's median for Mw 8.8 (11.9 s), at
    +2.8 σ_ln. The rise-time law may be short for the largest events, but at this sampling the rise time hardly
    matters.

**To switch it on, do both of these** (otherwise the oracle's catalogue and the world disagree):

- catalogue: `v2_build_catalogue.py --params data/v2/prior/kuril_kamchatka_kinematic.json`. It gets its own tag,
  suffix `_pkinematic`.
- generator: `v2_generate_season.py generate --prior-params kuril_kamchatka_kinematic`. This is recorded and hashed
  in `season.json`, and each manifest row gets `scenario.kinematics`.

**Limitation:** the generator's catalogue mode (tests only, today) does not time the station signals. If Tier 1
moves to catalogue truth (the open truth-mode decision, PLAN decision 15), the generator must first re-draw each
row's timing from the catalogue's seed and index, as `v2_build_catalogue.py` does.

## Evidence (DRY RUN, 8′ store, not a gate)

### 1. The released-solution forecast against synthetic truth

`scripts/v2_final_error.py check --zone kuril_kamchatka` on the 8′ store, run once as written and once with
`--truth-params kuril_kamchatka_kinematic`. The setup:

- 300 prior draws; 256 events used (44 had no W-phase solution). Mw median 7.81, maximum 9.27.
- Every DART whose true peak is 1 cm or more.
- M1's cleaned first-wave metric.
- The forecasts stay instantaneous in both runs; only the truth changes.
- Outputs: `data/v2/prior/kinematic_check_8m_{instantaneous,kinematic}.json`.

σ_ln of ln(forecast / truth), all DARTs:

| Forecast | World | Instantaneous truth: total / between / within | Kinematic truth: total / between / within |
|---|---|---|---|
| released, with error layer | no discrepancy | 0.431 / 0.396 / **0.200** | 0.433 / 0.393 / **0.211** |
| released, with error layer | discrepancy | 0.448 / 0.397 / **0.235** | 0.449 / 0.394 / **0.242** |
| released, with error layer | discrepancy + noise | 0.475 / 0.391 / 0.296 | 0.474 / 0.386 / 0.301 |
| released, no error layer | no discrepancy | 0.394 / 0.362 / 0.194 | 0.393 / 0.356 / 0.206 |
| released, no error layer | discrepancy | 0.412 / 0.362 / 0.230 | 0.410 / 0.356 / 0.238 |
| true point source | no discrepancy | 0.335 / 0.286 / 0.193 | 0.333 / 0.279 / 0.205 |
| true point source | discrepancy | 0.355 / 0.286 / 0.229 | 0.352 / 0.281 / 0.236 |

- **Targets** (M1b, raw USGS megathrust, cleaned): within-event 0.45 with discrepancy, and 0.403 for source error
  alone.
- **At SNR ≥ 10** (released, with layer, discrepancy): within-event 0.242 instantaneous, 0.260 kinematic.
- **Result:** kinematic truth adds 0.01–0.02 to the within-event spread, far short of the gap.

### 2. Why the effect is small: what the timing alone does

`scripts/v2_kinematic_directivity.py` → `data/v2/prior/kinematic_directivity_8m.json`. It uses the same 300 prior
draws, timed by the variant. The quantity is the within-event σ_ln of ln(kinematic / instantaneous) true first-wave
peak, over the DARTs at 1 cm or more.

| Mw band | Events | Median duration (90 % of moment started) | Within-event σ_ln from the timing | Median ratio |
|---|---|---|---|---|
| all | 300 | 47 s | 0.085 | 1.00 |
| < 8 | 203 | 37 s | 0.078 | 0.99 |
| 8–8.5 | 75 | 72 s | 0.091 | 1.00 |
| ≥ 8.5 | 22 | 137 s | 0.121 | 1.03 |

- **Most prior events are small.** Two-thirds are below Mw 8, and their ruptures finish within about one 60-s
  sample.
- **The added spread combines in quadrature:** √(0.200² + 0.085²) = 0.217, close to the 0.211 measured above.

### 3. Sanity check: the two published events

Each finite-fault model's slip, as the projection gate fitted it on the 8′ basis, is timed from the USGS hypocentre
with the model's own avVr and avTr. It is compared with the same slip released at once, over the DARTs whose
instantaneous peak is 1 cm or more.

| Event | 90 % moment duration | DARTs | Median kinematic / instantaneous | σ_ln |
|---|---|---|---|---|
| 2025-07-29 Kamchatka (Mw 8.8) | 199 s | 54 | 1.05 | 0.18 |
| 2006-11-15 Kuril (Mw 8.3) | 91 s | 34 | 1.08 | 0.10 |

**2025 Kamchatka.** The 2025 rupture ran SW, and the pattern matches M1's +8–23 % at the southern DARTs in sign and
size:

| Group | DARTs | Kinematic / instantaneous |
|---|---|---|
| Japan trench | 21346–21348 | +9 to +10 % |
| Japan trench | 21401 | +11 % |
| Japan trench | 21413 | +12 % |
| Japan trench | 21418 | +11 % |
| Western Pacific | 52401, 52402, 52406 | +25 to +32 % |
| Western Pacific | 51426 | +32 % |
| Offshore, east and south-east of the source | 21414–21416 | −17 to −22 % |
| Chile and Peru | 32401–32413 | −18 to −33 % |
| Chile | 34420 | −32 % |

M1 used the authors' own slip-time history. This check uses the projected slip with a uniform front.

## Against the real point-source target (2026-12-19)

The coordinator passed on the real-world target. The M1 agent ran point-source forecasts (`scripts/v2_m1ps.py`,
`docs/v2/hindcast.md`, point-source section) on M1b's 11 megathrust events, built the way check (b) builds its
forecast:

- W-phase Mww and centroid;
- an Allen & Hayes median rectangle on a slab-like plane (rake 90°, 5–60 km);
- uniform slip;
- the frozen 4′ solver;
- cleaned first-wave peaks.

On all usable DARTs (97 DARTs, 11 events), the closest match to check (b):

| | Median | σ_ln | Between | Within |
|---|---|---|---|---|
| Point source (target) | 0.75 | 0.61 | 0.46 | 0.47 |
| USGS finite fault, same DARTs | 0.84 | 0.59 | 0.45 | 0.43 |

The gap to explain is the within-event σ, with the station discrepancy and noise on.

### Kinematic truth, discrepancy and noise on

The check as committed: 300 draws, 256 events, all DARTs, the released solution with its error layer.

| | Median | σ_ln | Between | Within |
|---|---|---|---|---|
| Instantaneous truth | 0.715 | 0.475 | 0.391 | 0.296 |
| Kinematic truth | 0.715 | 0.474 | 0.386 | 0.301 |
| Real point source | 0.75 | 0.61 | 0.46 | 0.47 |

- **Within-event:** kinematic timing closes 0.005 of the 0.174 gap, **3 % in σ (2 % in variance)**.
- **Between-event:** it moves 0.005 the wrong way.
- **Median:** unchanged.
- **With 1,000 draws** (867 events) and the Mw weighting below, the result is the same: 0.289 → 0.293, 2 % of the
  gap.

### Other candidates in the prior

`scripts/v2_prior_sensitivity.py` → `data/v2/prior/sensitivity_8m.json` (DRY RUN; deterministic, rerun
byte-identical).

- **What it varies:** the same check with the truth drawn from variants of the zone's prior. The forecasts are
  unchanged.
- **Size:** 1,000 draws, 867 events: 604 below Mw 8, 186 at Mw 8–8.5 and 77 at Mw ≥ 8.5.
- **Where the variants live:** under `raw/v2/sensitivity/`, never as a zone's prior. The default prior is unchanged.
- **The Mw match.** The real within-event σ is a pooled variance. Tohoku (23 DARTs) and Kamchatka 2025 (20) carry
  most of its weight, and the real events are larger than the prior's (median Mw 7.8). So each synthetic Mw band's
  within-event variance is weighted by the real events' DARTs − 1 in that band (from M1's `results.json` and the
  W-phase Mww): 16 below Mw 8, 25 at 8–8.5 and 45 at ≥ 8.5.

The variants:

| Name | Change to the truth |
|---|---|
| kinematic | the proposed timing |
| rough | slip coefficient of variation α 1.25 (default 0.75) and correlation lengths 0.2 of the rupture's extent (default 0.4) |
| very_rough | α 2.0, correlation 0.1 |
| updip3 / updip6 | slip times 1 + A exp(−(d − d_top)/10 km), A = 3 or 6, d_top the basis's shallowest unit centre, then rescaled to the same moment. This is the new optional `slip.depth_weight`; no zone's params file has it |

Discrepancy and noise on, released solution with its layer. Each share is the part of the gap to 0.47 that the
variant closes on the Mw-matched within-event σ, in σ and in variance.

| Truth variant | Within, all | Within, Mw-matched | Share of gap (σ / var) | Within, Mw ≥ 8.5 | Between | Median |
|---|---|---|---|---|---|---|
| default | 0.296 | 0.289 | – | 0.276 | 0.391 | 0.711 |
| kinematic | 0.299 | 0.293 | 2 % / 2 % | 0.282 | 0.387 | 0.707 |
| rough | 0.312 | 0.310 | 12 % / 9 % | 0.307 | 0.380 | 0.645 |
| very_rough | 0.328 | 0.337 | 27 % / 22 % | 0.349 | 0.386 | 0.577 |
| updip3 | 0.304 | 0.308 | 10 % / 8 % | 0.313 | 0.387 | 0.709 |
| updip6 | 0.311 | 0.321 | 17 % / 14 % | 0.335 | 0.384 | 0.700 |
| updip3 + kinematic | 0.308 | 0.315 | 14 % / 11 % | 0.325 | 0.380 | 0.707 |
| rough + kinematic | 0.312 | 0.312 | 13 % / 10 % | 0.313 | 0.379 | 0.647 |
| updip3 + rough + kinematic | 0.324 | 0.336 | 26 % / 22 % | 0.354 | 0.379 | 0.648 |
| updip3 + very_rough + kinematic | 0.342 | 0.365 | 42 % / 36 % | 0.395 | 0.381 | 0.585 |

The same variants at SNR ≥ 10. The real values are within 0.35 and median 0.58, on 47 DARTs in 8 events. Each share
is of the SNR ≥ 10 within-event gap.

| Truth variant | Within | Share of gap | Median |
|---|---|---|---|
| default | 0.240 | – | 0.744 |
| kinematic | 0.253 | 12 % | 0.733 |
| rough | 0.272 | 29 % | 0.646 |
| very_rough | 0.308 | 62 % | 0.551 |
| updip3 | 0.268 | 25 % | 0.738 |
| updip6 | 0.285 | 41 % | 0.718 |
| updip3 + kinematic | 0.280 | 36 % | 0.723 |
| rough + kinematic | 0.282 | 38 % | 0.644 |
| updip3 + rough + kinematic | 0.309 | 63 % | 0.645 |
| updip3 + very_rough + kinematic | 0.338 | 89 % | 0.553 |

### Evidence from the zone's two finite faults

Does the prior make slip as shallow and as concentrated as real events? Each USGS FSP subfault's moment goes to its
nearest 8′ unit source in 3-D. The result is compared with 400 prior draws at the FSP's own Mw. P is the prior's
probability of a value at least as extreme as the finite fault's.

| Measure | 2006 Kuril, Mw 8.31: finite fault | Prior median (P) | updip3 median (P) | 2025 Kamchatka, Mw 8.91: finite fault | Prior median (P) | updip3 median (P) |
|---|---|---|---|---|---|---|
| Moment share, two shallowest rows (centres 10.6 and 13.4 km) | 0.65 | 0.23 (0.02) | 0.36 (0.07) | 0.38 | 0.28 (0.16) | 0.44 (0.71) |
| Moment-weighted depth | 16.0 km | 26.1 km (0.05) | 21.9 km (0.11) | 19.1 km | 26.4 km (0.035) | 21.4 km (0.22) |
| Area holding half the moment | 7,600 km² | 8,970 km² (0.38) | 8,090 km² (0.45) | 15,200 km² | 27,700 km² (0.11) | 23,500 km² (0.17) |
| Peak unit slip | 9.6 m | 7.6 m (0.34) | 8.5 m (0.43) | 39.6 m | 20.6 m (0.085) | 24.8 m (0.16) |

- **Both FSPs put 77–80 % of their moment above 20 km.** The prior's rows above 20 km hold about 40 % on average.
- **Its slip has no up-dip preference.** It is a stationary log-normal field with a taper at the bottom edge only.
- **The 2006 FSP plane is shallower than Slab2's trench** (1.7 km against 7.5–11 km), so its shallow share is high
  partly by construction.
- **2025 is concentrated:** its peak slip and half-moment area sit in the prior's 9–11 % tails. 2006 is typical.
- **Only two events.** This is evidence of direction, not a fit.

### Reading for the lead

1. **Kinematic timing alone closes 2–3 % of the within-event gap** (0.296 → 0.301; Mw-matched 0.289 → 0.293). It
   does not move the between-event σ or the median.
2. **Shallow slip concentration is the best-supported prior candidate.**
   - Both finite faults put their moment 7–10 km shallower than the prior's median (P 0.035–0.05).
   - An up-dip weight (A = 3, 10 km scale) brings the prior to about the finite faults' level.
   - It closes 10 % of the gap alone, and 14 % with kinematic timing, without moving the median (0.71).
   - At SNR ≥ 10 the same pair closes 36 %.
3. **Slip roughness also adds spread, but it biases the median away from the target.**
   - Moderate roughness closes 12 %, and the median drops to 0.645. The very rough variant closes 27 %, and the
     median drops to 0.58; the real all-DART median is 0.75.
   - Only 2025's concentration supports more roughness.
   - The real SNR ≥ 10 median is 0.58, which rough variants match better, so the evidence is mixed.
4. **Together, the plausible combination closes about a quarter of the gap** (updip3 + rough + kinematic: 26 % in
   σ, 22 % in variance; 63 % at SNR ≥ 10).
   - Even the extreme combination stops at 0.365 (42 %).
   - **The prior is not the main cause of the all-DART gap.**
5. **Candidates outside the prior, with the evidence above:**
   - **Record noise at low SNR.**
     - Real within-event σ falls from 0.47 on all usable DARTs to 0.35 at SNR ≥ 10. Records below SNR 10 add
       about √(0.47² − 0.35²) ≈ 0.31.
     - In the synthetic world it falls from 0.296 to 0.240, so low-SNR records add only ≈ 0.17. Its noise is white,
       at M1a's DART noise levels.
     - Real DART records at low SNR carry more than white noise (tidal residue, seismic signal, 15-min sampling).
       The world's record model may be too clean there.
     - At SNR ≥ 10 the prior candidates close most of the gap; on all DARTs they do not.
     - The real SNR ≥ 10 set is small (47 DARTs, 8 events).
   - **The between-event gap is a separate question.** Real σ between is 0.46 (0.79 at SNR ≥ 10); synthetic is
     0.38–0.39 under every variant.
     - The synthetic forecast sits on the truth's own fault basis and takes only the released Mw and centroid.
     - On real events the choice of plane moves single events by up to 2× (Kamchatka 2025: 0.63 slab-like, 1.36
       W-phase plane).
     - So forecast-geometry error, which the check does not model, is a candidate for the between-event part.
   - **Basis resolution:** untested here. The 8′ basis has 25-km rows, and the adopted 14-row basis halves them.
     The 4′ store is on the box.
6. **Kinematic timing remains cheap and physically right for the largest events, but it is not the answer to the
   gap.** The default stays off, and no default prior is changed.

## Decisions and check (b) with two fixes (2026-12-19)

**The lead's decisions**

- **Kinematic timing:** not adopted for M2. It stays in the code, off by default, as a candidate for V3's near-field
  desk.
- **Up-dip slip weight:** adopted on condition of calibration on more than two events. The calibration on the 67
  shallow-thrust USGS finite faults came out null (`docs/v2/prior.md`, "Depth of slip"), so the default prior has no
  depth weight. The r14 params `v2-prior-kk-0.2` draw exactly what v0.1 draws.
- **Two fixes to check (b),** made before judging the remaining gap.

### The two fixes

Both fixes are opt-in flags of `scripts/v2_final_error.py check`. Its existing worlds and forecasts are byte-identical
(checked on n = 4 against the previous code).

**(a) Real records (`--realdays-root`).** The white noise at M1a's levels is replaced by DART records built the way
the season generator builds them (decision 4):

- a block of the real-day pool and an origin minute in it;
- the station's real 15-min record;
- `dartsim.emulate`: the AR(2) 1-min noise, the seismic trigger, event mode and V1's release;
- the discrepancy on the dynamic part.

Each record is scored exactly as M1 scores a real one:

- `metrics.dart_compare` decides usability, under the truth and under the forecast;
- `published.fw_peak_clean` runs on `metrics.dart_observed_series`;
- SNR ≥ 10 means the first-wave observed peak is at least 10 × the pre-origin noise.

The season generator has always built its episodes' DARTs this way, so this fix brings the check into line with the
episodes. It does not change the episodes.

**(b) Forecast geometry (`--plane-forecast`).** The forecast is M1's W-phase-plane rectangle (`v2_m1ps.rectangle`):

- the Allen & Hayes median rectangle at the released W-phase centroid (with the layer);
- the shallower nodal plane, with that plane's rake;
- 5–60 km depth, uniform slip.

It is run directly by the solver on the store's grid and settings (24 h), not projected on the truth's basis. There
were 865 direct runs, 53–75 s each, 6 workers: 3.1 h of wall time on the laptop. The runs are cached in
`raw/v2/check_plane/`.

**The run.** Output: `data/v2/magstream/check_variants_8m.json`. It is a DRY RUN on the 8′ 7-row store (the 4′ store is
on the box): 1,000 draws, 867 events, the default prior. It is deterministic: a rerun is byte-identical.

### Results

Each forecast is compared with its own real target, on all usable DARTs:

- the basis plane (`released_with_layer`) against M1's slab-like line;
- the W-phase plane against M1's W-phase-plane line.

| Forecast | Record world | DARTs | Events | Median | σ_ln | Between | Within | Within, Mw-matched |
|---|---|---|---|---|---|---|---|---|
| Basis plane | white noise (before) | 32,605 | 867 | 0.711 | 0.481 | 0.391 | 0.297 | 0.289 |
| Basis plane | **real records** | 4,396 | 806 | 0.834 | 0.550 | 0.411 | **0.374** | 0.355 |
| *Real, slab-like (target)* | | 97 | 11 | 0.75 | 0.61 | 0.46 | 0.47 | – |
| W-phase plane | white noise | 32,605 | 867 | 0.823 | 0.515 | 0.409 | 0.312 | 0.308 |
| W-phase plane | **real records** | 4,407 | 805 | 0.967 | 0.568 | **0.431** | **0.374** | 0.359 |
| *Real, W-phase plane (target)* | | 97 | 11 | 0.82 | 0.64 | 0.44 | 0.48 | – |

At SNR ≥ 10:

| Forecast | Record world | DARTs | Events | Median | σ_ln | Between | Within |
|---|---|---|---|---|---|---|---|
| Basis plane | real records | 1,572 | 495 | 0.752 | 0.481 | 0.388 | 0.255 |
| *Real, slab-like* | | 47 | 8 | 0.58 | 0.59 | 0.79 | 0.35 |
| W-phase plane | real records | 1,579 | 495 | 0.921 | 0.515 | 0.409 | 0.285 |
| *Real, W-phase plane* | | 47 | 8 | 0.58 | 0.67 | 0.74 | 0.40 |

**Reading**

- **Real records are the larger fix.**
  - On the basis plane, within-event σ rises from 0.297 to 0.374. That closes **46 % of the gap** to the real 0.465
    in σ (40 % in variance); Mw-matched it is 0.289 → 0.355, 37 %.
  - Total σ rises from 0.481 to 0.550, against the real 0.61.
  - White noise at M1a's levels understated the low-SNR records. With real records the within-event σ is 0.50 below
    Mw 8 and 0.28–0.34 above it.
  - The real-record world also changes which DARTs count. It keeps only records usable as M1 requires: event-mode
    coverage, a peak of at least max(2 cm, 3σ), and roughness. That leaves 5.5 DARTs per event, against M1's 8.8 on
    its larger events.
- **Forecast geometry closes most of the between-event gap.**
  - The W-phase plane's between-event σ is 0.431, against the real 0.44. The basis plane's is 0.411, against 0.46.
  - It also raises the median ratio by 0.13 (0.834 → 0.967); on real events it rises by 0.08 (0.75 → 0.82).
- **Median ratio** (forecast / record) is now 0.08–0.15 above the real one in both geometries. The synthetic forecast
  under-predicts the first wave less than real point-source forecasts do. Before the fixes it was 0.04 below.
- **What remains is within-event spread.**
  - Both geometries give 0.374 against 0.465–0.483: √(0.465² − 0.374²) ≈ 0.28 in quadrature (0.30 Mw-matched).
  - **Correction (2026-12-20): the gap is not significant.** An earlier version of this page took the real
    σ_within's standard error from its 86 degrees of freedom under normality (about 0.035) and called the gap
    2.5–3 standard errors. Resampling events gives a jackknife SE of about 0.09: two of the 11 events (2006 Kuril,
    2021 Chignik) carry 56–60 % of the real within-event sum of squares. A bootstrap over events puts the gap at
    0.10, 95 % CI −0.10 to 0.29 (basis plane), and 0.12, −0.07 to 0.29 (W-phase plane), in the current world
    (v2-disc-2). Both include zero (`docs/v2/oracle.md`, "Check (b)'s within-event DART gap";
    `data/v2/magstream/check_b_gap.json`).
  - At SNR ≥ 10 the synthetic within-event σ is 0.26–0.29, against a real 0.35–0.40. The real between-event σ there
    (0.74–0.79 from 8 events) is too uncertain to use.

### Known limit: a somewhat easier synthetic world for DART-based forecasts

After both fixes, synthetic DART records scatter around a released-solution forecast by σ_within ≈ 0.37 within an
event (0.36 Mw-matched), against 0.47–0.48 on real events. The between-event spread is about matched: 0.41–0.43
against 0.44–0.46. The episodes have the real-record world already, because the generator builds its DARTs that way.

**Likely effect.** An event's synthetic DARTs agree with each other more than real DARTs do. As a result:

- a DART-based correction of a forecast (scaling, or an inversion) and the oracle's posterior with DART data will
  look somewhat better in the synthetic world than on real events;
- the regret headroom of DART-heavy strategies is somewhat overstated;
- tide-gauge evidence is somewhat undervalued by comparison.

The size of the effect is the within-event gap above: about 0.28 in quadrature on a 0.47 real spread. That gap is
not significant over 11 events (95 % CI of the quadrature term 0 to about 0.53), so the limit may be smaller than
this or absent. The typical real event is matched (median within-event sd 0.24–0.28 real against 0.25–0.27
synthetic); the real excess comes from two events with an sd of 0.8 or more, which only 0.7 % of synthetic events
reach. No term was added for it (the maintainer's rule, 2026-12-20).

**Not modelled, candidates for the rest of the gap**

- **Source complexity beyond the prior.**
  - Roughness, an up-dip weight and kinematic timing add at most 0.02–0.08 to the within-event σ (sensitivity
    tables above).
  - The up-dip weight is calibrated null.
- **Propagation error beyond M1a's level.** M1a's 0.20 enters through the station discrepancy. Real dispersion and
  bathymetry error may be larger on some paths.
- **Basis and grid resolution.** To be checked: the same check on the 4′ r14 store, on the box.

The real target itself comes from 11 events.

## Reading (first measurement)

- **The feature works:** on 2025 Kamchatka it reproduces the directivity M1 measured.
- **It does not close the realism gap under the proposed prior.** Within-event spread goes from 0.200 to 0.211
  without the discrepancy, and from 0.235 to 0.242 with it, against 0.40–0.45.
- **The timing's spread grows with magnitude,** from 0.078 below Mw 8 to 0.121 at Mw ≥ 8.5. Even an event of 2025's
  size adds only 0.18 in quadrature (√(0.20² + 0.18²) ≈ 0.27).
- **Most of the missing within-event spread must come from somewhere else.** The timing is a real but small part.
- **For the lead:**
  - switching it on costs little (2.5× on the station series, a new catalogue tag) and makes the largest events
    more realistic;
  - it does not by itself answer the oracle agent's gap;
  - the default stays off until the lead decides.
