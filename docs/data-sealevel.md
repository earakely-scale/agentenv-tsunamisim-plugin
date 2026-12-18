# Sea-level data, zones and truth (V1)

This note covers `data/v1/zones.json`, `data/v1/gauges_extra.json`, the per-event gauge files
`data/v1/events/<event_id>/gauges/*.json`, the truth files `truth_prelim.json` / `truth.json`, and the code that makes
them: `scripts/fetch_sealevel.py`, `scripts/build_truth.py`, `src/tsunamisim_core/tides.py` and
`src/tsunamisim_core/truth.py`. It follows `docs/CONTRACT-v1.md` sections 2 to 4.

## Sources and licences

| Source | Used for | Licence |
|---|---|---|
| NOAA CO-OPS data API (`api.tidesandcurrents.noaa.gov/api/prod/datagetter`): `one_minute_water_level`, `water_level` (6-min fallback), `predictions` (interval 1, else 6) | Hawaii, American Samoa, Guam zones; NTWC-area and remote observation gauges | US Government work, public domain |
| NOAA CO-OPS metadata API (`mdapi/prod/webapi/stations.json`) | station names and coordinates | public domain |
| IOC Sea Level Station Monitoring Facility (`ioc-sealevelmonitoring.org/service.php`), `query=data` and `query=stationlist` | international zones | CC BY-NC 4.0, doi:10.14284/482 (`nc: true` in the manifest) |

Every file written here has a row in `data/v1/manifest.d/sealevel.json`. Gauge files from IOC carry `"nc": true`;
the truth files are marked `nc: true` too because they are derived in part from IOC data.

`zones.json` and `gauges_extra.json` are TsunamiSimEnv's own zone and gauge definitions (Apache-2.0). The station
identifiers, names and positions in them are factual metadata taken from the NOAA CO-OPS station list (public domain)
and the IOC SLSMF station list (DOI 10.14284/482), not IOC sea-level data, so these files are not `nc`; their manifest
rows attribute the metadata to both sources.

## Zones (`zones.json`)

One gauge per zone. (The v1-alpha `population = 1.0` weight is gone: since decision D2 each zone carries its exposures
`E1`–`E3` and costs `M_de`, `A_de_per_hour`, written by `scripts/derive_weights.py --write-zones`; `fetch_sealevel.py
select` writes the zone list without them.) Hawaii (region `hawaii`): Hilo, Kawaihae, Kahului,
Honolulu, Nawiliwili (CO-OPS). US territories (region `intl`): Pago Pago and Apra Harbor (CO-OPS). International
(region `intl`): IOC SLSMF stations on PTWC's coasts, picked for 1-minute data that cover many of the 18 original
events. The 11 events added on 2026-12-17 reuse this file unchanged (`select` was not re-run), so zones and gauge
assignments are the same for all 29 events.
`country` is the upper-case key for PTWC's threat messages; `ptwc_coast` is the coast name as PTWC writes it in its
2025 PTWS messages (Micronesia's states are separate coasts there: the Pohnpei zone has `ptwc_coast = "POHNPEI"`).

`scripts/fetch_sealevel.py` holds the candidate list (`ZONE_CANDIDATES`, primary gauge first, alternates after) and
`select` writes the file. An alternate replaces the primary only if it was fetched for every event and covers more of
the events; in V1 only primaries were fetched for the full event list, so each zone uses its primary.

Changes from the brief, and why:

- Taiwan has no zone: the IOC Taiwan stations (`thua`, `tche`, ...) publish hourly values (rate 60), which cannot
  resolve a tsunami. Left as a gap.
- No Peru-south, Chile-Arica, Yap, Chatham, Ryukyu, Ogasawara, Luzon or Commander zones: dropped to keep the IOC
  stations at 39 (brief: 25 to 40) and the download inside the time budget.
- Primary swaps after checking the 2025 data: Kuril Islands uses Kurilsk (`kuri`, Iturup) because `seve2` returned
  no data; Tonga uses `nkfa` (`nkfa2` empty); Colombia uses Tumaco (`tumc2`, `buve2` empty); Mexico-Guerrero uses
  Zihuatanejo (`zihu`, `acap2` empty); Kermadec uses Raoul Island Boat Cove (`rbct`) because the first choice
  `rfrt` has datum jumps and heavy noise in several events (a false H2 of 0.48 m in the 2026 Rat Islands event).

## Observation gauges (`gauges_extra.json`)

NTWC-area and remote gauges the agent can read but which are never scored (`"scored": false`): Crescent City,
Arena Cove, Port San Luis, Neah Bay, Sitka, Seward, Kodiak, Sand Point, King Cove, Unalaska, Nikolski, Atka, Adak
(all CO-OPS), and the remote CO-OPS gauges Midway, Wake and Kwajalein. Shemya is not in the CO-OPS water-level
station list and is missing. The truth processor still runs on these gauges (key `extra_gauges` in the truth files)
as a check; nothing scores them.

## Gauge files

Format: contract section 3. Window: origin - 24 h to origin + 36 h on a regular grid (the contract asks for at least +24 h; the extra 12 h give far-field zones, ETA up to about origin + 24 h, a full truth window).

- CO-OPS: 1-minute water level (`datum=MSL`, metric, GMT), fetched in 3-day chunks from origin - 7 d to origin + 2 d.
  If the 1-minute product has no data at all, or none in a chunk that overlaps the event window, the 6-minute
  `water_level` product is fetched too and used when it covers the event window better (`dt_s = 360`,
  `sensor = "6-min"`). `tide_agent` is CO-OPS's official prediction (1-minute interval; a cubic spline through the
  6-minute prediction if the 1-minute one is unavailable). `latency_s = 300`.
- IOC: one request per gauge and event, origin - 7 d to origin + 2 d (a few 2025 events were first fetched with
  origin - 15 d; the extra days are ignored by the agent fit). One sensor per station and event: the first of rad,
  prs, flt, bub, pwl, ra2, pr2, wls, aqu, ras, ecs, bwl, enc that has at least 50 % coverage of the event window (else
  the best covered). Units `M` and `F` are accepted (`F` is used by the JMA stations; their fitted M2 amplitudes, e.g.
  Naha 0.58 m, Hanasaki 0.29 m, show the values are metres); `V` and the battery channel `bat` are rejected. Unit
  check (2026-12-17): the IOC station list gives units for one sensor per station only; any other sensor (units
  unknown) is used only if it records the station's tide at the right scale. Its tide amplitude
  (`TideModel.amplitude_rms`, the same fit as `tide_agent`) must lie within a factor 2 (`SCALE_TOL`) of the station's
  tide scale: the median over the 29 events of the largest tide amplitude among the station's candidate sensors.
  Reason: Malakal's `rad` in 2006 and 2007 reads 3.1 and 3.0 x the station's tide (a different gain; its 2010 readings
  are right), so its truth was about 3 x too large (red team finding B); the sensors kept on the 29 events lie within
  0.81 to 1.19 x. The check changes 4 gauge files and no other: PW-MALAKAL 2006 Kuril and 2007 Pisco (`rad` -> `prs`,
  listed sensor), EC-GALAPAGOS 2025 Kamchatka M7.8 (`prs`, 0.001 x, a dead channel -> `ras`, 1.0 x) and CR-QUEPOS 2021
  Chignik (`prs`, 0.03 x, its only sensor -> no gauge file; the zone was already unobserved, 88 % complete). Malakal
  `rad` in 2010 Maule (1.1 x) passes and is kept. Resampled to 60 s by nearest sample within 30 s (stations whose
  native step is longer keep their native step as `dt_s`); NaN where there is none. `latency_s` is the station's
  median `lastupdate - lasttime` from the station list, rounded to the minute (300 s if unknown).
- `tide_agent` for IOC: harmonic fit on `[origin - 7 d, origin - 1 h]` only (information-feasible), robust (3 sigma
  clipping), Rayleigh factor 0.45 (see below). The method string is stored as `tide_agent_method`.

Values are rounded to the millimetre; NaN is stored as `null`.

## Tides (`tsunamisim_core.tides`)

Constituents M2, S2, N2, K1, O1, P1, K2, Q1, M4, MS4 with astronomical arguments from Doodson numbers and nodal
corrections f, u (IHO/Schureman formulae at the window centre). Least squares on `[1, f cos(V+u), f sin(V+u)]`.
Constituents the window cannot resolve are dropped by the Rayleigh criterion `|f_i - f_j| * span >= R`. With a
7-day window the strict criterion (R = 1) keeps only M2, K1 and M4; we use R = 0.45, which keeps M2, S2, K1, O1, M4
and MS4, and infer N2, P1, K2 and Q1 from M2, K1, S2 and O1 with equilibrium amplitude ratios and equal phase lag.
Out-of-sample check (42 IOC stations, Sand Point 2025, fit on 7 days, predict the next 2 days): median RMS error
0.048 m with R = 0.45, 0.052 m with R = 0.5, 0.20 m with R = 1.0 on 7 days, 0.066 m with R = 1.0 on 15 days.

## Truth (`tsunamisim_core.truth`, `scripts/build_truth.py`)

Contract section 4, with these implementation choices (all in the module docstring):

- Truth tide: CO-OPS prediction for CO-OPS gauges; for IOC a robust fit (iteratively drop |resid| > 3 sigma) on the
  whole downloaded window (post-event data allowed). The fitted constituents are saved under `tide_models` in the
  truth file so truth can be recomputed from the repository alone.
- Despike: Hampel filter on the residual, 11-sample centred window, threshold max(0.15 m, 6 x MAD) where MAD is the
  median absolute deviation from the window median within the same window. Run before the mean removal (it is
  offset-invariant, so the flags are the same) so spikes do not bias the mean. Every flag is logged in
  `despike_log[gauge]` with time, residual, raw reading, window median and threshold.
- Extrema for H2: zig-zag turning points with 0.02 m hysteresis, so a one-sample wiggle on a monotone limb does not
  split a swing in two.
- T_end(0.3) is the time of the extremum that completes the last swing with half-swing >= 0.3 m, plus 60 min; T_end(1)
  and T_end(3) are the last sample with residual >= 1 m / 3 m, plus 60 min.
- Censoring: a gauge whose record is >= 90 % complete up to its last valid sample and then stops before
  T_onset + 5.4 h is `censored`, with `censor_value` = max(H2, Z) read before the loss and `t_lost`. If that value
  is below 0.3 m nothing is scoreable and the zone is not observed.
- Completeness: missing runs of up to 6 min (`GAP_TOL_S = 360`) count as covered for the 90 % observed rule; the
  lost-gauge check above and the offset QC's "good before the offset" check use the plain valid-sample fraction.

- QC (additions to the contract, on in `build_truth.py`, off by default in `zone_truth`, so `zone_truth` with
  default arguments is contract-exact; `TRUTH_VERSION` "v1b-2", stored as `truth_version` in every truth file):
  - Offset: if the 2-hour running median of the residual leaves zero inside the window by more than both 0.35 m and
    0.6 x H2, the gauge has a datum jump or a failing, clipped or destroyed sensor. The start of the offset is
    located (largest jump between the medians of the hour before and the hour after, then the first sample from
    which the record stays beyond a fifth of the jump for 30 min, less 3 samples). If the record before that point
    is >= 90 % complete, has H2 >= 0.3 m and the offset starts before T_onset + 5.4 h, the gauge is treated as lost
    there: `censored`, `censor_value` = max(H2, Z) before the offset, `qc_censor` says so. Otherwise the zone is not
    observed (`qc_reject` says why). `qc_offset` is always reported. Calibration: real tsunamis stay below both limits
    (2025 Kamchatka: at most 0.25 m; 2011 Tohoku at Hanasaki 0.50 m against H2 = 1.84 m, Coquimbo 0.91 m against
    1.98 m), while the Raoul Island `rfrt` records with datum jumps reach 1.0 to 1.7 m against H2 below 0.5 m and the
    destroyed Ofunato gauge in 2011 reaches 3.2 m.
  - Frozen gauge (Q7a, `truth.frozen_plateau`, `QC_FROZEN_TOL_M = 0.01` in `build_truth.py`): when the offset rule
    fires but the record before the offset is too gappy for the censor above, the gauge counts as failed during the
    wave if all of these hold: (1) its raw reading ends in a plateau, constant within 1 cm, lasting at least 2 h and
    beginning between T_onset and T_onset + 0.9 x 6 h; (2) at least half the plateau samples are valid; (3) the
    residual at the plateau's first sample is at least 0.35 m; (4) the last valid sample before the plateau is at most
    10 min earlier, has the same sign and at least half that residual (so the gauge climbed into the plateau rather
    than jumping to it). The zone is then `censored` at the plateau's first sample: `t_lost` is that time,
    `censor_value` = max(H2, Z) of the record up to and including that sample (a lower bound), and `qc_censor` says
    so. A datum jump, a fill value or a freeze after T_onset + 5.4 h does not qualify, and the zone stays rejected.
    Across the 29 events this fires once: 2011 Tohoku JP-SANRIKU (Ofunato), frozen at raw 3.786 m from 06:13Z (the
    record approached it from 3.767 m at 06:12Z), censored with `censor_value` 3.353 m (H2 1.865 m, Z 3.353 m), so
    the 0.3, 1 and 3 m thresholds are all scored up to the loss.
  - Noise band (Q7b, `truth.threshold_scored`, `NOISE_BAND_K = 3`): a threshold k is not scored for a zone when
    |Y_zk − θ_k| < 3 x `qc_hf_sigma` (Y = H2 for 0.3 m, Z for 1 m and 3 m), because the gauge's own sample-to-sample
    noise could put the reading on either side. Stored per zone as `threshold_scored` {"0.3", "1", "3": bool} with
    `noise_band_m` = 3 x `qc_hf_sigma`; `scoring.truth_arrays` drops unscored thresholds (no miss, no false alarm;
    `SCORING_VERSION` "v1b-1"). A missing `qc_hf_sigma` leaves every threshold scored. 22 observed zone-thresholds are
    unscored, all at 0.3 m except one: 15 on the 18 original events (2010 Maule CK-RAROTONGA 0.328 m and EC-GALAPAGOS
    0.313; 2011 Tohoku HI-KAWAIHAE at 1 m, Z 0.995; 2014 Iquique CL-COQUIMBO 0.239 and PE-CALLAO 0.251; 2021 Chignik
    CL-RAPANUI 0.191; 2025 Sand Point CL-RAPANUI 0.263, MX-GUERRERO 0.152 and SV-ACAJUTLA 0.132; 2025 Kamchatka
    JP-SANRIKU 0.271; 2025 Kamchatka M7.8 MX-GUERRERO 0.126; 2026 Sarangani CL-IQUIQUE 0.161, PE-CALLAO 0.196 and
    MX-GUERRERO 0.246; 2026 Rat Islands CL-RAPANUI 0.297) and 7 on the added events (2006 Kuril HI-KAWAIHAE 0.297;
    2007 Pisco HI-KAHULUI 0.286; 2009 Samoa CL-COQUIMBO 0.294, CL-RAPANUI 0.293 and PE-CALLAO 0.283; 2014 Iquique
    aftershock CL-COQUIMBO 0.230; 2023 Mindanao CL-IQUIQUE 0.221). 2012 Haida Gwaii HI-HILO and 2026 Sarangani
    PH-MINDANAO stay scored. No event's stratum depends on an unscored threshold, so `scoring.stratum` is unchanged.
  - Spiky record: more than 16 despiked samples inside the 12-hour window marks the record unreliable (not observed).
    Real tsunami records here have at most 16 (Nuku Hiva, 2011 Tohoku); the next count up is the 2014 Quepos record
    (17), whose largest "swing" is a -1.53 m to +0.12 m jump within one minute. The threshold is a narrow margin.
  - Pre-event control window (`build_truth.py` only, `CONTROL_OFFSET_S` = 13 h, `CONTROL_FRAC` = 0.5): for an observed
    zone with H2 >= 0.3 m, the same `zone_truth` call (same tide, despiker and QC) runs with origin and ETA both at
    origin - 13 h, i.e. on the no-tsunami window origin - 13 h to origin - 1 h, and its H2 is stored as
    `qc_control_H2`. If that control reading is observed with H2 >= 0.5 x the event H2, the gauge's reading is
    instrument behaviour, not a tsunami: the zone is not observed (`qc_reject`, not censored). All 104 zone-events
    with H2 >= 0.3 m (29 events) have a control reading; three fail: 2021 Kermadec CL-VALPARAISO (H2 0.403 m, control
    0.400 m), 2016 Kaikoura EC-GALAPAGOS (0.395 m, control 0.290 m) and the 2014 Iquique aftershock CL-IQUIQUE (0.728
    m, control 0.440 m; the control window still holds the ringing of the 1 April mainshock's tsunami, so this
    rejection is conservative).
  - Tide check (truth v1b-2; `QC_TIDE_FRAC = 0.5`, `QC_TIDE_MIN_EVENTS = 5` in `build_truth.py`): a working gauge
    records the tide. For every record with a harmonic truth tide (the IOC gauges), `qc_tide_ratio` is the fitted
    tide's amplitude (`TideModel.amplitude_rms`, sqrt(ΣA²/2)) over the same gauge's median amplitude over every event
    with a fitted record (at least 5; `build_truth.py` fits all 29 events first, also with `--events`, so the
    reference never depends on the subset). An observed record with `qc_tide_ratio` < 0.5 is not observed
    (`qc_reject` "gauge does not record the tide: ...", not censored). The 817 observed records with a fitted tide lie
    within 0.75 to 1.29 (lowest 2026 Sarangani RU-KAMCHATKA 0.746, highest 2010 Maule PE-CALLAO 1.292); the dead
    records lie at 0.00 to 0.43, so 0.5 sits in the gap (the same factor 2 as the IOC unit check). The rule rejects
    four records, all of SV-ACAJUTLA's listed `rad` sensor: 2012 Haida Gwaii (0.38, H2 0.185 m: a drift that runs
    against the tide, r = -0.54 against Acajutla's 2013 tide model), 2014 Iquique (0.03, H2 0.000: flat within 6 cm),
    the 2014 Iquique aftershock (0.03, H2 0.000) and 2020 Simeonof (0.00, H2 0.062: stuck at 8.904 m with hourly
    dips). Four more records below 0.5 were already rejected by the offset rule (2011 Tohoku PH-MINDANAO 0.00, 2022
    Michoacan SV-ACAJUTLA 0.07 and VU-EFATE 0.43, 2021 Loyalty SV-ACAJUTLA 0.24) and keep that reason. CO-OPS zones use
    CO-OPS's official prediction and are not checked. Reason: a stuck sensor's residual is the negative of the tide,
    so its H2 measures the tide, not the sea; the rule needs no per-gauge value. No threshold reached 0.3 m on these
    records, no stratum changes, and the frozen-gauge censor (Tohoku JP-SANRIKU, 3.353 m) and the noise band are
    unchanged.

  `qc_pre_sigma` (robust spread of the de-tided residual in the 24 h before the origin) is reported but not used;
  `qc_hf_sigma` (sample-to-sample noise) sets the noise band above.

`truth_prelim.json` uses a provisional ETA = origin + great-circle distance / 200 m/s. When the forecast engine's
`travel_times.json` exists, `python scripts/build_truth.py --eta-json auto` writes `truth.json` with the engine ETAs.
Extra keys beyond the contract: `eta`, `T_onset`, `mean_removed`, `max_swing`, `n_despiked`, `dt_s`, `qc_offset`,
`n_despiked_window`, `qc_pre_sigma`, `qc_hf_sigma`, `noise_band_m`, `threshold_scored` (and `qc_tide_ratio`,
`qc_control_H2`, `qc_reject`, `qc_censor`, `censor_value`, `t_lost`, `reason` when relevant) per zone, and
`truth_version`,
`extra_gauges`, `despike_log`, `tide_models` at the top level.

## Rebuild

```
.venv/bin/python scripts/fetch_sealevel.py stations   # refresh station lists (optional)
.venv/bin/python scripts/fetch_sealevel.py fetch      # raw downloads -> raw/sealevel/ (cached)
.venv/bin/python scripts/fetch_sealevel.py select     # zones.json, gauges_extra.json
.venv/bin/python scripts/fetch_sealevel.py build      # gauge files + manifest rows
.venv/bin/python scripts/build_truth.py               # truth_prelim.json
.venv/bin/python scripts/build_truth.py --eta-json auto   # truth.json once travel_times.json exist
```

Adding events without changing the zones: `fetch --events <ids>` and `build --events <ids>` only (not `select`),
then `build_truth.py --events <ids>` with and without `--eta-json auto`. This is how the 11 events of 2026-12-17
were added.

## Checks and gaps

### Reference checks (QC on; the same values in truth_prelim.json and truth.json)

| Check | Expected | Got |
|---|---|---|
| 2025 Kamchatka, Kahului H2 | 1.743 m (trough -1.95 m 06:09Z, crest +1.53 m 06:26Z) | 1.743 m (-1.957 m 06:09Z, +1.529 m 06:26Z) |
| 2025 Kamchatka, Hilo H2 | 1.511 m | 1.500 m |
| 2025 Kamchatka, Pago Pago H2 | 0.95 m | 0.953 m |
| 2025 Kamchatka, Crescent City H2 (extra gauge) | 1.13 m (2.26 m swing 12:54-13:05Z) | 1.13 m (+0.92 m 12:54Z, -1.34 m 13:05Z) |
| 2026 Rat Islands, Adak spike at 03:33Z | flagged | flagged (raw -1.127 m MSL against neighbours 0.466 / 0.542 m; window median 0.031 m, threshold 0.354 m) |

All five are asserted in `tests/test_truth.py` (33 tests, `.venv/bin/python -m pytest tests/test_truth.py -q`).

### Per event (`truth.json`: engine ETAs, QC on, missing runs up to 6 min counted as covered)

"Zones with a record" counts zones whose gauge has a file for the event (truth records other than "no gauge data for
this event"); 46 zones in all. "Observed" includes censored zones.

| Event | Zones with a record | Observed | Censored | Observed H2 >= 0.3 m | Max H2 (zone) | Unobserved at 80-89 % complete | QC rejected |
|---|---|---|---|---|---|---|---|
| 2006-11-15-kuril | 8 | 8 | 0 | 3 | 0.802 (HI-KAHULUI) | 0 | - |
| 2007-08-15-pisco | 8 | 8 | 0 | 1 | 0.338 (HI-HILO) | 0 | - |
| 2009-09-29-samoa | 33 | 31 | 0 | 5 | 2.030 (AS-PAGOPAGO) | 0 | CL-ANTOFAGASTA |
| 2010-02-27-maule | 30 | 28 | 2 | 18 | 1.905 (CL-VALPARAISO) | 0 | - |
| 2011-03-11-tohoku | 34 | 31 | 1 | 24 | 1.985 (HI-KAHULUI) | 2 | PH-MINDANAO |
| 2012-10-28-haida-gwaii | 41 | 39 | 0 | 4 | 0.762 (HI-KAHULUI) | 0 | CR-QUEPOS, SV-ACAJUTLA (tide) |
| 2013-02-06-santa-cruz | 38 | 35 | 0 | 2 | 0.448 (NC-LOYALTY) | 0 | CR-QUEPOS |
| 2014-04-01-iquique | 42 | 39 | 0 | 6 | 2.084 (CL-IQUIQUE) | 0 | CR-QUEPOS, SV-ACAJUTLA (tide) |
| 2014-04-03-iquique-aftershock | 42 | 37 | 0 | 0 | 0.230 (CL-COQUIMBO) | 0 | JP-HOKKAIDO-E, CL-IQUIQUE (control window), CR-QUEPOS, SV-ACAJUTLA (tide) |
| 2015-09-16-illapel | 41 | 33 | 1 | 10 | 3.425 (CL-COQUIMBO) | 8 | - |
| 2016-04-16-ecuador | 41 | 39 | 0 | 0 | 0.229 (EC-LIBERTAD) | 0 | KI-TARAWA |
| 2016-11-13-kaikoura | 41 | 31 | 0 | 0 | 0.181 (CL-IQUIQUE) | 6 | EC-GALAPAGOS (control window) |
| 2016-12-17-new-ireland | 40 | 31 | 0 | 0 | 0.092 (HI-KAHULUI) | 2 | - |
| 2020-07-22-simeonof | 42 | 35 | 0 | 0 | 0.108 (CL-TALCAHUANO) | 4 | CO-TUMACO, SV-ACAJUTLA (tide) |
| 2021-02-10-loyalty | 40 | 31 | 0 | 0 | 0.195 (NC-LOYALTY) | 5 | CO-TUMACO, SV-ACAJUTLA |
| 2021-03-04-kermadec | 43 | 38 | 0 | 0 | 0.218 (PF-MARQUESAS) | 0 | CL-VALPARAISO (control window), CO-TUMACO, FM-POHNPEI |
| 2021-07-29-chignik | 41 | 34 | 0 | 0 | 0.191 (CL-RAPANUI) | 1 | CL-COQUIMBO, CO-TUMACO, SV-ACAJUTLA, FM-POHNPEI |
| 2022-09-19-michoacan | 44 | 42 | 0 | 2 | 0.813 (MX-MANZANILLO) | 0 | VU-EFATE, SV-ACAJUTLA |
| 2023-12-02-mindanao | 41 | 38 | 0 | 0 | 0.221 (CL-IQUIQUE) | 0 | PF-MARQUESAS |
| 2025-07-16-sand-point | 46 | 44 | 0 | 0 | 0.263 (CL-RAPANUI) | 0 | - |
| 2025-07-20-kamchatka-foreshock | 46 | 45 | 0 | 0 | 0.118 (PE-CALLAO) | 0 | - |
| 2025-07-29-kamchatka | 46 | 45 | 0 | 25 | 1.743 (HI-KAHULUI) | 0 | - |
| 2025-09-18-kamchatka-m78 | 42 | 41 | 0 | 0 | 0.275 (HI-KAHULUI) | 0 | - |
| 2025-10-10-davao | 44 | 36 | 1 | 0 | 0.114 (PH-MINDANAO) | 2 | - |
| 2025-12-08-aomori | 43 | 38 | 0 | 0 | 0.156 (JP-SANRIKU) | 2 | NZ-KERMADEC |
| 2026-03-24-tonga-deep | 40 | 34 | 0 | 0 | 0.082 (JP-KII) | 2 | - |
| 2026-04-20-sanriku | 43 | 38 | 0 | 0 | 0.167 (JP-SANRIKU) | 2 | - |
| 2026-06-07-sarangani | 46 | 41 | 0 | 1 | 0.621 (PH-MINDANAO) | 4 | - |
| 2026-11-30-rat-islands | 46 | 43 | 0 | 0 | 0.297 (CL-RAPANUI) | 0 | - |

Over the 29 events: 1582 gauge files (935 IOC, 647 CO-OPS), 1132 zone-events with a record, 1013 observed (5 of them
censored). The 18 original events alone: 1033 gauge files, 756 zone-events with a record, 682 observed (5 censored;
2011 Tohoku JP-SANRIKU became censored under the frozen-gauge rule). Truth v1b-2 (2026-12-17) changed five zone-events
from v1b-1: the four SV-ACAJUTLA records the tide check rejects, and 2021 Chignik CR-QUEPOS, which lost its gauge file
under the IOC unit check (it was already unobserved, 88 % complete); PW-MALAKAL 2006 and 2007 (now `prs`: H2 0.057 ->
0.027 m and 0.048 -> 0.031 m) and 2025 Kamchatka M7.8 EC-GALAPAGOS (now `ras`: H2 0.054 -> 0.144 m) stay observed
with new values. Of the 2025-2026 events only Kamchatka 2025 (25
zones with H2 >= 0.3 m) and Sarangani 2026 (PH-MINDANAO, 0.621 m) have a scoreable wave above 0.3 m; the other eight
are near-null events whose truth is "no zone reaches 0.3 m". Of the 11 events added on 2026-12-17, 2009 Samoa is a
threat event (AS-PAGOPAGO H2 2.030 m, Z 2.164 m), 2006 Kuril, 2007 Pisco, 2013 Santa Cruz and 2022 Michoacan are
advisory events, and the other six are null. The split of all 29 events is in `docs/data-events.md` section 4.

### Gaps and known issues

- Taiwan: no zone (IOC Taiwan stations are hourly). Shemya: not in the CO-OPS station list, no extra gauge.
- Zones dropped to stay at 39 IOC stations: Peru-south, Chile-Arica, Yap, Chatham, Ryukyu, Ogasawara, Luzon,
  Commander Islands.
- Coverage of old events is thinner: 30 zones with a record for 2010 Maule, 34 for 2011 Tohoku (many IOC stations had no
  1-minute data then). JP-BOSO has no data for 2011 Tohoku.
- Missing runs of up to 6 min count as covered for the 90 % completeness rule (routine 5-minute gaps in IOC/GOES
  transmissions; `GAP_TOL_S = 360` in `build_truth.py`). With that, 40 zone-events (27 on the 18 original events)
  are still unobserved at 80-89 % completeness.
- 2011 Tohoku JP-SANRIKU (Ofunato): the gauge pegged at about +3.2 m above its pre-event level as the first wave
  arrived (06:08-06:12Z) and never recovered. Between T_onset and the step the record is only 56 % complete
  (transmission gaps), so the offset QC alone would reject the zone. Since truth v1b-1 the frozen-gauge rule censors
  it at 06:13Z with `censor_value` 3.353 m (no hand-made value). The real wave there was larger; the lower bound is
  what the gauge read before it froze.
- The 2006 and 2007 events have records for 8 zones only (the 7 CO-OPS zones and PW-MALAKAL): the IOC stations used
  for the other zones returned no data for those dates. Both are kept because their Hawaii records are advisory-level
  (2006 Kuril: Kahului 0.802 m, Hilo 0.477, Nawiliwili 0.436; 2007 Pisco: Hilo 0.338) and PTWC issued a Hawaii
  advisory for both; their international zones are unobserved and unscored.
- Candidates that were fetched and then not added (raw downloads stay cached under `raw/`): 2007-01-13 Kuril M8.1
  and 2007-04-01 Solomon Islands M8.1 (8 zones with a record each and a null result, no record near the source);
  2017-09-08 Chiapas M8.2, whose CL-TALCAHUANO record jumps from 4.90 m to 6.25 m between 17:54Z and 17:56Z, stays
  there 10 min and then stops (a box glitch 4 h after the ETA; Chile's other gauges read at most 0.2 m). None of the
  QC rules catches it (offset 0.09 m, 2 despiked samples, control H2 0.068 m), and it would make Chiapas a false
  threat event (Z 1.278 m). A rule for such boxes, or a reviewed exclusion, would let Chiapas be added.
- Flat-lined records (fixed in truth v1b-2): 2014 Iquique and 2014 Iquique aftershock SV-ACAJUTLA (raw constant
  within 1 cm for 2.6 h and 3.8 h of the 6-hour window, H2 0.000 m) passed as observed in v1b-1, as did 2025
  Kamchatka M7.8 EC-GALAPAGOS (a dead `prs` channel, H2 0.054). The tide check now rejects the two Acajutla records
  (and the dead Acajutla records of 2012 Haida Gwaii and 2020 Simeonof), and the IOC unit check replaces Baltra's dead
  `prs` with its live `ras`. A raw-variation threshold within the window was tried first and rejected: the dead 2014
  Acajutla record moves 0.050 m in 6 h, live Papeete 0.053 m. The rejected candidate 2017 Chiapas SB-HONIARA (6 h
  flat) is not in the data and was not re-checked.
- SV-ACAJUTLA: its listed `rad` sensor is dead in 2012, 2014 and 2020, while its unlisted `prs` sensor records the
  tide on those dates. The unit check only screens unlisted sensors, so these zones are now unobserved rather than
  read from `prs`; a tide check on listed sensors too would recover them but changes the sensor choice on many other
  gauge files (not done).
- The truth QC constants (for example `QC_MAX_FLAGS = 16`, the offset and control-window limits) were set on
  2026-12-16 while looking at events that the 2026-12-17 re-split put in eval (Maule 2010, Illapel 2015, Kamchatka
  2025). They are verifier QC, applied the same way to every event and never to an agent's products, but they were not
  chosen blind to the eval set.
- Censored by the offset QC (gauge clipped or failed after reading the wave): 2010 Maule CL-TALCAHUANO (1.805 m,
  lost 08:28Z, the Talcahuano gauge was destroyed), 2010 Maule PF-MARQUESAS (2.291 m, Nuku Hiva clipping at about
  +2.2 m), 2015 Illapel PF-MARQUESAS (1.096 m, lost 10:42Z, then stuck at about +1.1 m).
- 2021 Kermadec CL-VALPARAISO H2 0.403 m came from a +0.75 m box (the max swing runs 18:50Z to 18:59Z on 5 March)
  that the despiker (11-sample window) does not catch. The same box is in the record 5.6 h before the earthquake, so
  the control window (control H2 0.400 m) rejects the zone and 2021 Kermadec is a null event (no observed zone with
  H2 >= 0.3 m; largest PF-MARQUESAS 0.218 m).
- CR-QUEPOS is a spiky station: 2012 Haida Gwaii is rejected by the offset QC at exactly 0.35 m and 2014 Iquique by
  the spiky-record QC (17 flags, a false H2 of 0.826 m otherwise).
- CL-RAPANUI (Easter Island) has high-frequency noise: H2 0.19-0.30 m in null events (Chignik 0.191, Sand Point
  0.263, Rat Islands 0.297). This is below 0.3 m, so no false exceedance, but close. A 3-point mean before H2 would cut it to about
  0.13 m but also lowers real peaks (Kahului 1.743 -> 1.691 m, Hilo 1.500 -> 1.423 m), so it is not applied. Since
  truth v1b-1 the noise band leaves CL-RAPANUI's 0.3 m threshold unscored in Chignik, Sand Point, Rat Islands and
  2009 Samoa.
- Latency: present-day station latencies (station list) are applied to all events, including 2006-2016.
