# DART bottom-pressure data (V1)

Built by `scripts/fetch_dart.py`; runtime helpers in `src/tsunamisim_core/dart.py`; tests in `tests/test_dart.py`.
Outputs: `data/v1/events/<event_id>/dart/<station>.json` (674 files, about 28 MB), `data/v1/darts.json` (72 stations,
per-event DART lists with trigger state) and `data/v1/manifest.d/dart.json`. Rebuild with
`python scripts/fetch_dart.py` (raw downloads cached in `raw/dart/`; `--offline` rebuilds from the cache, and two
rebuilds give byte-identical files).

## Sources

| What | URL pattern | Notes |
|---|---|---|
| Yearly archive (2006-2025) | `https://www.ndbc.noaa.gov/data/historical/dart/<st>t<YYYY>.txt.gz` | index at `/data/historical/dart/` (95 numbered stations; NDBC test stations DARTP-DARTU are ignored) |
| Monthly files, current year | `https://www.ndbc.noaa.gov/data/dart/<Mon>/<st><m>2026.txt.gz`, m = 1-9, a (Oct), b (Nov), c (Dec) | the newest month is plain `<st>.txt` (Nov 2026); Dec 2026 is empty |
| Real time (about 45 days) | `https://www.ndbc.noaa.gov/data/realtime2/<st>.dart` (newest row first) | used only for the end of the Rat Islands window (1 Dec 2026); monthly rows win on clashes |
| Station name, owner, current position | `https://www.ndbc.noaa.gov/station_history.php?station=<st>` | |
| Position of each deployment | `https://www.ngdc.noaa.gov/hazard/dart/deployments/<st>/` (NCEI; JSON embedded in the page) | only NDBC-owned stations, only recovered deployments |

Row format: `YY MM DD hh mm ss T HEIGHT`, T = 1 (15-min), 2 (1-min), 3 (15-s), HEIGHT = water-column height in m
(NDBC's estimate from bottom pressure, 670 mm/psia). NDBC
(https://www.ndbc.noaa.gov/dart/dart.shtml) says that in standard mode a DART II sends 24 15-min spot values once
every six hours. In event mode it sends 15-s values for the first few minutes, then 1-min averages, and it returns to
standard mode after 4 h without a new detection. The warning centres can also put a station into event mode by
command, or retrieve 15-s data in one-hour blocks.

NCEI's archive (`dart_bpr` rawdata/processed, 15-s recovered data) is not used: it is what came back with the
recovered instrument, not what the warning centre saw in real time.

## Station positions and selection

- Position at the event: the NCEI deployment whose date range covers the origin (317 files). Otherwise NDBC's current
  position (357 files): NCEI has not archived deployments from mid-2024/2025 onwards, and it has no pages for
  stations NDBC does not own. Each file records `position_source`. A newer deployment can sit a few km from the
  event-time position, which does not matter for a 9,000 km cut or for travel times.
- A DART is kept for an event if its event-time position is within 9,000 km of the epicentre (haversine,
  R = 6371 km) and it has at least one sample in [origin - 3 d, origin) and one in [origin, origin + 24 h].
  `darts.json` lists the in-radius stations dropped for lack of data under `within_radius_without_data`.

## Cleaning (`dart.clean_rows`)

1. Fill values (HEIGHT >= 9999, i.e. 9999.000) are removed. In event mode NDBC fills the 15-min rows with 9999.
2. Exact duplicates (same time, type and height) are removed.
3. Conflicts (same time and type, different height; 384 in all the files read, almost all outside event windows):
   the first row in file order is kept.
4. Shifted duplicate blocks: NDBC's archive repeats some hours of 1-min data with time stamps shifted by +15, +30 or
   +45 s (for example 21416, 2025-07-30 00:00-01:59, every minute repeated at hh:mm:15). Off-grid rows are grouped by
   type, offset and clock hour. A group is dropped when at least 80 % of its rows equal the on-grid row of the same
   or the previous minute (some copies are lagged by one sample). Three event files keep one hour that exists only
   as a shifted copy (time stamps at :15 or :30): 51406 (Maule), 46412 (Tohoku), 52405 (Davao).
5. Within the window, one sample is kept per time stamp: the one released first (ties: the finer mode). So the 15-s
   burst replaces the 1-min values for its few minutes, and 1-min back-fill replaces the 15-min values it duplicates.
6. Spikes are not removed. Real transmission glitches (single samples 9-31 m off, short corrupted blocks) stay in the
   data, as the warning centre saw them. `dart.spike_mask` flags them (deviation from an 11-sample running median
   > max(3 m, 10 MAD); 3 m is above any DART tsunami amplitude on record). `residual()` returns the flag, and the tide
   fit ignores flagged samples.

## Release model (in every file as `release_model`; per-sample `release_utc` is the 4th column)

- `trigger_utc` is the first trigger at or after the origin and within 24 h: the start of a 15-s burst (a 15-s group
  no longer than 30 min), or the first sample of a 1-min event-mode run with no burst (event mode set by command;
  basis `1-min run (no 15-s burst)`). Null if there is none. `event_mode_at_origin` is true when a run triggered
  before the origin (e.g. by a foreshock) was still going at the origin.
- Event-mode samples (1-min and 15-s) at or after their run's trigger are released at **t + latency_s**
  (latency_s = 180 s).
- 1-min samples back-filled for times before the trigger (21416 for Kamchatka: from 22:00, 1.4 h before the origin)
  are released at **trigger + latency_s**.
- Standard 15-min samples go out in six-hour batches: a sample with t in [6k h, 6(k+1) h) UTC is released at
  **6(k+1) h + latency_s** (00:03, 06:03, 12:03 and 18:03 UTC with the default latency).
- Retrieved blocks are not triggers: 15-s groups longer than 30 min (e.g. 23401 for Kamchatka, 21415 for Rat Islands)
  and burst-less 1-min runs covering whole clock hours, hh:00 to hh:59 (e.g. 41420 for Maule, 21414 for Kermadec).
  We do not know when they were retrieved. Blocks that end before the origin are released at their end +
  latency_s. Later blocks are withheld until origin + 24 h + latency_s, i.e. never visible in an episode (15,210
  samples in all).
- The session filters with `dart.visible(samples, now)` (release_utc <= now and t <= now). Nothing visible at a
  given time depends on data released later (tested).

## De-tided residual (`dart.residual(samples, now)`)

residual = height - a tide model fitted only on samples that are visible at `now` and earlier than the origin,
weighted by sample interval, after spikes are removed:

- data span >= 24 h and >= 16 samples: harmonic M2, S2, N2, K1, O1 + mean + linear drift (light ridge, 1e-3, because
  3 days cannot fully separate M2/S2/N2 or K1/O1), two passes dropping samples off by > max(5 cm, 6 MAD).
  Predicting 24 h past a 3-day fit on quiet 2025 data from 21416/21415/21419 (16-19 windows each) gives 2.5-3.2 cm
  RMS and 7-9 cm at worst;
- 12-24 h: reduced harmonic M2, K1 + mean + drift (1 file: 46402 for Sarangani);
- 1-12 h: robust local linear fit on the last 6 h; otherwise the mean.

The fit changes as more pre-origin data becomes visible (e.g. when the 6-hour batch lands, or the back-fill arrives
at the trigger). Each call recomputes it, deterministically.

## Quality flags (`quality` in each file, `quality_flags` in darts.json; computed over the whole window)

- `spikes` (15 files): 43412 (Samoa 2009); 32411, 51406 (Maule); 21416 (Tohoku); 51407 (Haida Gwaii); 21415, 51407,
  52403 (Santa Cruz 2013); 32413 (Iquique); 32413 (Iquique aftershock); 32401 (Illapel); 46403 (Chignik); 21414 (Sand
  Point); 21418 (Kamchatka foreshock); 52402 (Sarangani).
- `noisy_pre_origin`: 21416 (Tohoku), whose 1-min data before and after the origin is corrupted in clusters (about 115
  samples 25-30 m off); pre-origin fit RMS 0.89 m. Also 21415 (Santa Cruz 2013, RMS 0.11 m).
- `post_origin_offset` (median post-origin residual beyond 0.3 m): 21418 (Kamchatka foreshock; a real 2.2 m level
  step during a data gap on 20 July 2025, a few days after a redeployment on 16 July) and 46411 (Sanriku 2026, -0.45 m).

## Checks (Kamchatka 2025-07-29, DART 21416)

- Event mode starts at 23:26:30Z with a 15-s burst that is mostly seismic noise (23:28:30 +0.58 m, 23:28:45 -0.44 m).
- The archive has 1-min rows back-filled from 22:00 (released at 23:29:30), 120 shifted duplicate rows
  (2025-07-30 00:00-01:59 at hh:mm:15), and 9999 fills (7,064 in the year file, including every 15-min row while in
  event mode).
- The tsunami crest is 0.839 m at 23:57Z (trough -0.489 m at 00:05Z), matching the expected ~0.85 m.
- 21419 triggered at 23:28:00 (max 0.24 m). 21415 recorded the tsunami in 15-min data (23:30, about -0.22 m) but
  triggered only at 01:08:15 the next day; its 1-min back-fill starts 00:00.
- Tohoku 2011, 21418: crest 1.88 m at 06:19Z (the published value is ~1.8 m).

## Per event: DARTs with data and triggers

\* = already in event mode at the origin (triggered earlier).

| event | DARTs with data (<= 9000 km) | triggered (first trigger, UTC) | not triggered | in radius, no data |
|---|---|---|---|---|
| 2006-11-15-kuril | 13 | 13: 21414 11-15 11:22, 46413 11-15 11:23, 46408 11-15 11:26, 46403 11-15 11:30, 46402 11-15 11:33, 46410 11-15 16:01, 46409 11-15 16:22, 51407 11-15 16:39, 46412 11-15 18:32, 46419 11-15 18:47, 46411 11-15 19:12, 46405 11-15 19:28, 46404 11-15 20:33 | - | 21413, 52401, 52404, 52402, 52405, 52403, 23401 |
| 2007-08-15-pisco | 15 | 8: 32401 08-15 23:43, 51406 08-16 00:04, 42407 08-16 00:07, 41421 08-16 00:08, 41424 08-16 00:08, 43412 08-16 04:17, 32411 08-16 04:23, 46412 08-16 09:55 | 43413, 41420, 42408, 46411, 46405, 46404, 46419 | 32412, 44402, 44401, 46407 |
| 2009-09-29-samoa | 28 | 19: 51425 09-29 17:52, 51426 09-29 17:52, 54401 09-29 17:56, 55013 09-29 18:02, 55023 09-29 18:04, 55015 09-29 18:07, 52401 09-29 18:10, 52403 09-29 18:13, 21413 09-29 18:15, 51406 09-30 00:53, 46402 09-30 01:47, 46413 09-30 01:53, 21415 09-30 01:53, 46408 09-30 02:01, 46403 09-30 02:02, 46407 09-30 02:16, 46404 09-30 02:32, 46409 09-30 02:53, 43412 09-30 04:47 | 55012, 51407, 21418, 52404, 21416, 46411, 46412, 46419, 46410 | 52406, 52402, 52405, 21414, 21419, 56003, 56001, 43413 |
| 2010-02-27-maule | 12 | 10: 32412 02-27 06:44, 32411 02-27 06:55, 42407 02-27 07:00, 51406 02-27 07:01, 41421 02-27 07:03, 41424 02-27 07:08, 44401 02-27 07:12, 51426 02-27 07:12, 43412 02-27 15:37, 54401 02-27 18:52 | 41420, 44402 | 32401, 32413, 43413, 42409 |
| 2011-03-11-tohoku | 26 | 26: 21418 03-11 05:48, 21401 03-11 05:49, 21413 03-11 05:50, 21419 03-11 05:51, 21416 03-11 05:54, 21415 03-11 05:56, 52405 03-11 05:58, 21414 03-11 05:59, 52402 03-11 05:59, 52403 03-11 06:02, 46408 03-11 06:02, 46402 03-11 06:04, 51407 03-11 06:04, 46403 03-11 06:07, 46409 03-11 06:09, 46410 03-11 06:10, 55023 03-11 06:12, 55012 03-11 06:12, 51425 03-11 06:14, 56001 03-11 06:16, 46411 03-11 06:17, 56003 03-11 06:19, 52406 03-11 12:24, 46404 03-11 14:32, 46407 03-11 14:38, 46412 03-11 15:37 | - | 52404, 52401, 46413, 23401, 23227, 46419, 23228, 55016, 51426 |
| 2012-10-28-haida-gwaii | 31 | 11: 46419 10-28 03:06, 46404 10-28 03:07, 46407 10-28 03:09, 46410 10-28 03:09, 46409 10-28 03:09, 46403 10-28 03:11, 46411 10-28 03:11, 46402 10-28 03:13, 46413 10-28 03:17, 51407 10-28 03:23, 46408 10-28 03:26 | 46412, 21415, 21416, 43412, 44402, 21402, 21419, 41424, 43413, 41420, 44401, 21413, 32411, 51406, 42407, 52401, 52402, 51425, 52404, 52406 | 21414, 42409, 21401, 21418, 41421, 32066, 32413 |
| 2013-02-06-santa-cruz | 24 | 9: 55012 02-06 01:16, 52406 02-06 01:16, 55023 02-06 01:23, 51425 02-06 01:29, 52402 02-06 01:38, 55013 02-06 01:56, 52403 02-06 05:01, 52401 02-06 05:31, 51407 02-06 07:33 | 55015, 21413, 56003, 56001, 21419, 21402, 21415, 46408, 46402, 51406, 46409, 23401, 46410, 46411, 46407 | 51426, 55042, 52405, 52404, 53046, 21418, 21348, 21347, 21346, 21401, 21416, 21414, 46413, 46403, 23227 |
| 2014-04-01-iquique | 13 | 12: 32401 04-01 23:47, 32402 04-01 23:50, 32412 04-01 23:54, 32413 04-01 23:59, 42407 04-02 00:09, 41424 04-02 00:15, 41420 04-02 00:16, 32411 04-02 04:31, 43413 04-02 05:46, 43412 04-02 07:31, 46412 04-02 11:31, 46411 04-02 11:37 | 41421 | 32066, 32067, 44402, 44401 |
| 2014-04-03-iquique-aftershock | 13 | 4: 32402 04-03 02:50, 32412 04-03 02:50, 32413 04-03 02:55, 32401 04-04 01:40 | 32411, 42407, 43413, 41420, 41421, 43412, 41424, 46412, 46411 | 32066, 32067, 44402, 44401 |
| 2015-09-16-illapel | 13 | 8: 32402 09-16 22:56, 32401 09-16 23:00, 41421 09-16 23:30, 44401 09-16 23:36, 32412 09-17 01:52, 32411 09-17 03:52, 43413 09-17 05:47, 43412 09-17 07:09 | 32489, 42407, 41420, 41424, 44402 | 34420, 32403, 32413, 32066, 32067, 42409, 46412 |
| 2016-04-16-ecuador | 20 | 5: 32411 04-17 00:04, 32413 04-17 00:05, 32401 04-17 00:10, 32402 04-17 00:12, 43413 04-17 00:14 | 32067, 32489, 42407, 42409, 41421, 43412, 41424, 44402, 46412, 46411, 46404, 46419, 46410, 51407, 46409 | 32412, 32403, 41420, 32404, 34420, 44401, 46451, 46452, 46407 |
| 2016-11-13-kaikoura | 13 | 9: 55015 11-13 11:09, 51426 11-13 11:13, 55012 11-13 11:17, 51425 11-13 11:21, 55023 11-13 11:22, 56003 11-13 11:35, 56001 11-13 11:36, 52402 11-13 11:42, 52405 11-13 11:42 | 52406, 52403, 52401, 51407 | 55042, 54401, 52404, 34420 |
| 2016-12-17-new-ireland | 28 | 7: 55012 12-17 10:54, 55023 12-17 10:56, 52406 12-17 10:57, 51425 12-17 11:07, 52402 12-17 11:11, 52403 12-17 11:11, 51426 12-17 11:12 | 52401, 52405, 56003, 55015, 56001, 21402, 21416, 51407, 21415, 21414, 46413, 46408, 23227, 46402, 23220, 23218, 23219, 23223, 46403, 46409, 46410 | 52404, 55042, 54401, 21418, 21348, 21347, 21346, 21419, 23217, 23401 |
| 2020-07-22-simeonof | 31 | 13: 46414 07-22 06:14, 46402 07-22 06:15, 46408 07-22 06:17, 46409 07-22 06:18, 46415 07-22 06:18, 46416 07-22 06:20, 21414 07-22 06:20, 46404 07-22 06:23, 21416 07-22 06:24, 46411 07-22 06:25, 21419 07-22 06:27, 46413 07-22 06:28, 21418 07-22 06:34 | 46419, 46407, 51407, 21413, 21420, 43412, 52402, 42409, 44402, 44403, 43413, 52406, 41420, 32411, 41421, 42407, 55012, 55023 | 46403, 46410, 21415, 52401, 52404, 51425, 52405, 52403, 41425 |
| 2021-02-10-loyalty | 15 | 4: 51425 02-10 13:31, 55023 02-10 13:31, 55015 02-10 13:48, 56003 02-10 13:58 | 55012, 52406, 52402, 52401, 51407, 52404, 21420, 21419, 21416, 21414, 46402 | 55042, 52403, 52405, 21413, 56001, 21418, 46413, 21415, 46408, 46403 |
| 2021-03-04-kermadec | 14 | 3: 51425 03-05 00:02, 52406 03-05 00:31, 51407 03-05 02:17 | 55015, 55012, 55023, 52402, 52401, 56003, 52404, 21420, 21419, 21414, 21416 | 55042, 52403, 52405, 21413, 56001, 21418, 46413, 46408, 21415 |
| 2021-07-29-chignik | 32 | 20: 46414 07-29 06:17, 46409 07-29 06:17, 46402 07-29 06:18, 46408 07-29 06:20, 46415 07-29 06:20, 46413 07-29 06:21, 46416 07-29 06:23, 46419 07-29 06:24, 21414 07-29 06:24, 46404 07-29 06:25, 21415 07-29 06:25, 46407 07-29 06:26, 21416 07-29 06:29, 21419 07-29 06:32, 51407 07-29 06:32, 21418 07-29 06:37, 44403 07-29 06:51, 41420 07-29 06:55, 42407 07-29 06:59, 44402 07-29 23:59 | 46403, 46410, 52401, 21420, 43412, 42409, 52402, 52404, 51425, 52406, 32411, 55012 | 46411, 21413, 43413, 52405, 52403, 41421 |
| 2022-09-19-michoacan | 28 | 2: 43412 09-19 18:08, 44402 09-19 18:30 | 42409, 32413, 46407, 41420, 41425, 41421, 46419, 46416, 46415, 32401, 46410, 46409, 51407, 32403, 46414, 32402, 46403, 46402, 32404, 34420, 46408, 46413, 21414, 21415, 51425, 21416 | 43413, 32411, 32069, 32068, 46411, 46404, 44403 |
| 2023-12-02-mindanao | 27 | 3: 52405 12-02 14:39, 52403 12-02 14:46, 52401 12-02 14:51 | 52404, 21420, 56003, 21413, 55023, 21418, 23220, 23223, 23401, 23227, 55012, 52406, 21419, 21416, 21415, 21414, 23228, 46413, 46408, 46402, 51407, 46403, 46414, 46409 | 52402, 56001, 23461, 23218, 23226, 51425, 55015 |
| 2025-07-16-sand-point | 31 | 7: 46402 07-16 20:39, 46414 07-16 20:40, 46409 07-16 20:40, 46408 07-16 20:41, 46413 07-16 20:43, 21414 07-16 20:46, 46403 07-16 21:51 | 46410, 46415, 46416, 21415, 46419, 46404, 21416, 46407, 46411, 21419, 52402, 43412, 42409, 44402, 44403, 43413, 51425, 52405, 41425, 41420, 41421, 55012, 42407, 55023 | 51407, 21418, 21413, 52401, 21420, 52406, 52403, 32411 |
| 2025-07-20-kamchatka-foreshock | 33 | 3: 21419 07-20 06:55, 46414 07-20 11:22, 46409 07-20 11:22 | 21416*, 21415, 21414, 21418, 46413, 46408, 46402, 46403, 46410, 46415, 46416, 52402, 46419, 46404, 52405, 46407, 46411, 23223, 51425, 23461, 55023, 55012, 23218, 23401, 23228, 56003, 44402, 44403, 43412, 42409 | 21413, 21420, 52401, 51407, 52403, 52406, 23220, 23227, 23226 |
| 2025-07-29-kamchatka | 35 | 26: 21416 07-29 23:26, 21419 07-29 23:28, 21414 07-29 23:31, 21413 07-29 23:31, 21418 07-29 23:32, 46413 07-29 23:32, 46408 07-29 23:33, 46402 07-29 23:36, 46414 07-29 23:39, 21420 07-29 23:39, 46409 07-29 23:40, 52402 07-29 23:43, 46415 07-29 23:43, 52405 07-29 23:45, 46411 07-29 23:49, 51425 07-29 23:55, 55023 07-29 23:57, 23218 07-30 00:06, 21415 07-30 01:08, 46416 07-30 05:44, 46419 07-30 06:19, 46404 07-30 06:30, 46407 07-30 06:36, 55012 07-30 08:17, 43412 07-30 11:10, 56003 07-30 11:28 | 46403, 46410, 23223, 23461, 23401, 23226, 23228, 44402, 44403 | 52401, 51407, 52403, 52406, 23220, 23227 |
| 2025-09-18-kamchatka-m78 | 32 | 7: 21416 09-18 19:00, 21415 09-18 19:01, 21419 09-18 19:02, 21414 09-18 19:04, 46413 09-18 19:06, 21413 09-18 19:09, 52402 09-18 19:18 | 46403, 46414, 46409, 21420, 46410, 46415, 46416, 46419, 52405, 46407, 46411, 52403, 52406, 23223, 51425, 23461, 55023, 55012, 23401, 23228, 56003, 44402, 44403, 43412, 42409 | 21418, 46408, 46402, 52401, 46404, 51407, 23220, 23218, 23227, 23226 |
| 2025-10-10-davao | 22 | 2: 52405 10-10 01:53, 52403 10-10 02:19 | 21420, 56003, 52402, 23461, 21413, 55023, 23223, 23401, 55012, 52406, 21419, 21416, 21415, 51425, 21414, 23228, 55015, 46413, 46403, 46414 | 52401, 21418, 23220, 23227, 23218, 23226, 46408, 46402, 51407 |
| 2025-12-08-aomori | 29 | 6: 21416 12-08 14:16 (1-min, no burst), 21419 12-08 14:19, 21413 12-08 14:20, 21415 12-08 14:27, 21414 12-08 14:27, 46413 12-08 14:30 | 21420, 52405, 52402, 52403, 46403, 46414, 46409, 46410, 23223, 52406, 23461, 51407, 46416, 55023, 23401, 55012, 46419, 56003, 46404, 46407, 51425, 46411, 23228 | 21418, 52401, 46408, 46402, 46415, 23220, 23218, 23227, 23226 |
| 2026-03-24-tonga-deep | 25 | 1: 51425 03-24 04:42 | 52406, 55012, 55023, 55015, 51407, 52402, 52403, 21413, 52405, 56003, 46413, 21420, 21419, 21416, 21415, 46411, 46407, 46414, 46404, 46409, 46416, 46419, 43413, 32413 | - |
| 2026-04-20-sanriku | 27 | 3: 21413 04-20 07:58, 21420 04-20 08:04, 21419 04-20 08:14 | 21416, 21415, 52405, 52402, 46413, 52403, 46414, 46409, 52406, 23223, 23461, 23220, 51407, 55023, 46416, 23401, 55012, 46419, 56003, 46404, 51425, 46407, 46411, 23226 | - |
| 2026-06-07-sarangani | 17 | 4: 52405 06-07 23:42, 21420 06-07 23:50, 52402 06-07 23:51, 55023 06-07 23:57 | 56003, 21413, 55012, 52406, 21419, 21416, 21415, 51425, 55015, 46413, 46402, 51407, 46403 | 23461, 23220, 23401, 23223, 21414, 46408 |
| 2026-11-30-rat-islands | 27 | 4: 46402 11-30 03:14, 46414 11-30 03:16, 46409 11-30 03:30, 46408 11-30 03:35 (1-min, no burst) | 21415, 46403, 46410, 21418, 46415, 46416, 46419, 46404, 52401, 46407, 51407, 21420, 46411, 52402, 52404, 52405, 52406, 55012, 55023, 42409, 44403, 23223, 23220 | 46413, 43413 |

## Gaps

- 32025, 46482, 46483, 54010, 55010 have yearly files but no NDBC station page and no NCEI deployment page (both
  return 404), so there is no position for them. They are left out of every event. 46482 and 46483 came up with the
  events added on 2026-12-17.
- Many in-radius stations had no data in a window (listed per event in `darts.json`). Most are gaps in the
  transmitted data.
- Retrieval times for retrieved blocks are unknown, so after-origin blocks are withheld (conservative).
- Event-time positions for 2024-2026 deployments are NDBC's current positions (see above).
- Foreign-owned stations are distributed openly by NDBC, but no licence is stated; their manifest rows and files say
  so. Of the 72 stations, 46 are NDBC's, 24 belong to other agencies (Australian Bureau of Meteorology: 55012, 55013,
  55015, 55023, 56001, 56003; India NIOT: 23218, 23220, 23223, 23226; India INCOIS: 23219, 23227, 23228; Thailand
  NDWC: 23401, 23461; Chile SHOA: 32401, 32402; Russia FERHRI: 21401, 21402; Colombia DIMAR: 32489; Ecuador INOCAR:
  32067; and 32403, 32404, 34420 off Chile, whose NDBC pages name the owner "Cooperative Effort DART® 4G") and two
  (46405, 51406) have no owner on their NDBC page. That is 138 of the 674 event files. Owner and station names are
  stored as text: NDBC writes accented names as HTML entities (`Direcci&#243;n General Mar&#237;tima`), which
  `parse_ndbc_station` unescapes since 2026-12-17 (`Dirección General Marítima`).

## Licence

NOAA NDBC and NCEI data are U.S. Government works (public domain). Stations owned by other agencies are marked in
each file (`owner`, `licence`). Nothing here is IOC data; `nc` is false everywhere.
