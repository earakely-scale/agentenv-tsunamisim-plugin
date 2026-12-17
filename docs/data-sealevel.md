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

## Zones (`zones.json`)

One gauge per zone, `population = 1.0` everywhere (v1-alpha). Hawaii (region `hawaii`): Hilo, Kawaihae, Kahului,
Honolulu, Nawiliwili (CO-OPS). US territories (region `intl`): Pago Pago and Apra Harbor (CO-OPS). International
(region `intl`): IOC SLSMF stations on PTWC's coasts, picked for 1-minute data that cover many of the 18 events.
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
  origin - 15 d; the extra days are ignored by the agent fit). One sensor per station and event: the first of
  rad, prs, flt, bub, pwl, ra2, pr2, wls, aqu, ras, ecs, bwl, enc that has at least 50 % coverage of the event window
  (else the best covered). Units `M` and `F` are accepted (`F` is used by the JMA stations; their fitted M2
  amplitudes, e.g. Naha 0.58 m, Hanasaki 0.29 m, show the values are metres); `V` and the battery channel `bat` are
  rejected. Resampled to 60 s by nearest sample within 30 s (stations whose native step is longer keep their native
  step as `dt_s`); NaN where there is none. `latency_s` is the station's median `lastupdate - lasttime` from the
  station list, rounded to the minute (300 s if unknown).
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
  default arguments is contract-exact):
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
  - Spiky record: more than 16 despiked samples inside the 12-hour window marks the record unreliable (not observed).
    Real tsunami records here have at most 16 (Nuku Hiva, 2011 Tohoku); the next count up is the 2014 Quepos record
    (17), whose largest "swing" is a -1.53 m to +0.12 m jump within one minute. The threshold is a narrow margin.
  - Pre-event control window (`build_truth.py` only, `CONTROL_OFFSET_S` = 13 h, `CONTROL_FRAC` = 0.5): for an observed
    zone with H2 >= 0.3 m, the same `zone_truth` call (same tide, despiker and QC) runs with origin and ETA both at
    origin - 13 h, i.e. on the no-tsunami window origin - 13 h to origin - 1 h, and its H2 is stored as
    `qc_control_H2`. If that control reading is observed with H2 >= 0.5 x the event H2, the gauge's reading is
    instrument behaviour, not a tsunami: the zone is not observed (`qc_reject`, not censored). All 88 zone-events with
    H2 >= 0.3 m have a control reading; only 2021 Kermadec CL-VALPARAISO fails (H2 0.403 m, control 0.400 m).

  Two more QC numbers are reported but not used: `qc_pre_sigma` (robust spread of the de-tided residual in the 24 h
  before the origin) and `qc_hf_sigma` (sample-to-sample noise).

`truth_prelim.json` uses a provisional ETA = origin + great-circle distance / 200 m/s. When the forecast engine's
`travel_times.json` exists, `python scripts/build_truth.py --eta-json auto` writes `truth.json` with the engine ETAs.
Extra keys beyond the contract: `eta`, `T_onset`, `mean_removed`, `max_swing`, `n_despiked`, `dt_s`, `qc_offset`,
`n_despiked_window`, `qc_pre_sigma`, `qc_hf_sigma` (and `qc_control_H2`, `qc_reject`, `qc_censor`, `censor_value`,
`t_lost`, `reason` when relevant) per zone, and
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

## Checks and gaps

### Reference checks (QC on; the same values in truth_prelim.json and truth.json)

| Check | Expected | Got |
|---|---|---|
| 2025 Kamchatka, Kahului H2 | 1.743 m (trough -1.95 m 06:09Z, crest +1.53 m 06:26Z) | 1.743 m (-1.957 m 06:09Z, +1.529 m 06:26Z) |
| 2025 Kamchatka, Hilo H2 | 1.511 m | 1.500 m |
| 2025 Kamchatka, Pago Pago H2 | 0.95 m | 0.953 m |
| 2025 Kamchatka, Crescent City H2 (extra gauge) | 1.13 m (2.26 m swing 12:54-13:05Z) | 1.13 m (+0.92 m 12:54Z, -1.34 m 13:05Z) |
| 2026 Rat Islands, Adak spike at 03:33Z | flagged | flagged (raw -1.127 m MSL against neighbours 0.466 / 0.542 m; window median 0.031 m, threshold 0.354 m) |

All five are asserted in `tests/test_truth.py` (22 tests, `.venv/bin/python -m pytest tests/test_truth.py -q`).

### Per event (`truth.json`: engine ETAs, QC on, missing runs up to 6 min counted as covered)

"Zones with a record" counts zones whose gauge has a file for the event (truth records other than "no gauge data for
this event"); 46 zones in all. "Observed" includes censored zones.

| Event | Zones with a record | Observed | Censored | Observed H2 >= 0.3 m | Max H2 (zone) | Unobserved at 80-89 % complete | QC rejected |
|---|---|---|---|---|---|---|---|
| 2010-02-27-maule | 30 | 28 | 2 | 18 | 1.905 (CL-VALPARAISO) | 0 | - |
| 2011-03-11-tohoku | 34 | 30 | 0 | 23 | 1.985 (HI-KAHULUI) | 2 | JP-SANRIKU, PH-MINDANAO |
| 2012-10-28-haida-gwaii | 41 | 40 | 0 | 4 | 0.762 (HI-KAHULUI) | 0 | CR-QUEPOS |
| 2014-04-01-iquique | 42 | 40 | 0 | 6 | 2.084 (CL-IQUIQUE) | 0 | CR-QUEPOS |
| 2015-09-16-illapel | 41 | 33 | 1 | 10 | 3.425 (CL-COQUIMBO) | 8 | - |
| 2020-07-22-simeonof | 42 | 36 | 0 | 0 | 0.108 (CL-TALCAHUANO) | 4 | CO-TUMACO |
| 2021-03-04-kermadec | 43 | 38 | 0 | 0 | 0.218 (PF-MARQUESAS) | 0 | CL-VALPARAISO (control window), CO-TUMACO, FM-POHNPEI |
| 2021-07-29-chignik | 42 | 34 | 0 | 0 | 0.191 (CL-RAPANUI) | 2 | CL-COQUIMBO, CO-TUMACO, SV-ACAJUTLA, FM-POHNPEI |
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

Over the 18 events: 1034 gauge files (635 IOC, 399 CO-OPS), 757 zone-events with a record, 684 observed (4 of them
censored). Only 2025 Kamchatka (25 zones with H2 >= 0.3 m) and 2026 Sarangani (PH-MINDANAO, 0.621 m) of the eval
events have a scoreable wave above 0.3 m; the other eval events are near-null events whose truth is "no zone reaches
0.3 m".

### Gaps and known issues

- Taiwan: no zone (IOC Taiwan stations are hourly). Shemya: not in the CO-OPS station list, no extra gauge.
- Zones dropped to stay at 39 IOC stations: Peru-south, Chile-Arica, Yap, Chatham, Ryukyu, Ogasawara, Luzon,
  Commander Islands.
- Coverage of old events is thinner: 30 zones with a record for 2010 Maule, 34 for 2011 Tohoku (many IOC stations had no
  1-minute data then). JP-BOSO has no data for 2011 Tohoku.
- Missing runs of up to 6 min count as covered for the 90 % completeness rule (routine 5-minute gaps in IOC/GOES
  transmissions; `GAP_TOL_S = 360` in `build_truth.py`). With that, 28 zone-events are still unobserved at 80-89 %
  completeness.
- 2011 Tohoku JP-SANRIKU (Ofunato): the gauge pegged at about +3.2 m above its pre-event level as the first wave
  arrived (06:08-06:12Z) and never recovered. Between T_onset and the step the record is only 56 % complete
  (transmission gaps), so the offset QC rejects the zone instead of censoring it, although the real wave there was
  several metres. A manual censor (lower bound about 2.5 to 3.35 m) would be defensible; left as is so that no value
  is hand-made.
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
  0.13 m but also lowers real peaks (Kahului 1.743 -> 1.691 m, Hilo 1.500 -> 1.423 m), so it is not applied.
- Latency: present-day station latencies (station list) are applied to all events, including 2010-2015.
