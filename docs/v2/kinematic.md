# V2 kinematic rupture timing (candidate feature, off by default)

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
| Evidence | DRY RUN, on the 8′ store (602 units). Not a gate |
| Decision | the lead's |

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

## Reading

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
