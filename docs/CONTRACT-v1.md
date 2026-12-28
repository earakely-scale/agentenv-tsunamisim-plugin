# TsunamiSimEnv V1 contract

The agent is the Pacific Tsunami Warning Center (PTWC) duty scientist. Real data for a real earthquake arrives on its
real timeline on a frozen virtual clock. The agent issues tsunami threat levels per forecast zone, and every product it
issues is stamped EXERCISE. The verifier scores those levels, per zone and per minute, against what real tide gauges
recorded. This file is the single source of truth for data formats, the clock, the tools and the scoring. Code must
follow it; change it only deliberately. Where this file and the code disagree, one of them has a bug.

This is the V1 contract as built. It started as the v1-alpha draft; every place where the build departed from the draft
is marked **(as built)** with a one-line reason, and the marked text is binding. Implementation notes live in
`docs/desk-v1.md` (session, tools, scoring, references, logs), `docs/data-events.md`, `docs/data-sealevel.md`,
`docs/data-dart.md`, `docs/forecast-v1.md` and `docs/collector.md`.

## 0. Ground rules

- Python 3.11, numpy/scipy only in `tsunamisim_core` (no pandas at runtime). Standard library `urllib` for fetching.
- Every time is UTC. JSON stores ISO-8601 strings ending in `Z`; code works in epoch seconds (float).
- Everything any task uses ships in the repo under `data/v1/` (no fetch at run time). Every data file has a manifest
  row `{path, sha256, bytes, source, source_url, licence, nc}`, with `nc: true` for non-commercial files: IOC sea level
  (CC BY-NC 4.0, DOI 10.14284/482) and files derived from it. Build scripts write raw downloads under `raw/`
  (git-ignored).
- **(as built)** The manifest rows live in `data/v1/manifest.d/<pipeline>.json` (`events`, `sealevel`, `dart`,
  `forecast`, and `meta` for `events.json` itself), not in one `manifest.json`. Reason: each build pipeline rewrites
  only its own rows. Every file under `data/v1/` has exactly one row with its current sha256 (tested). The truth
  files are `nc: true` because they derive in part from IOC data.
- One code path: the session, tools, truth, forecast, scoring and references live in `tsunamisim_core` and nothing
  re-implements them.
- Determinism: same inputs, same outputs, bit for bit. No randomness without an explicit seed.
- Information feasibility: nothing the agent sees may depend on data released after the current virtual time. In
  particular the tide prediction shown to the agent for a gauge is fitted on data before the earthquake only, and no
  product PTWC itself released is shown, nor any bulletin sentence reporting one (section 3).
- **(as built)** No internet for the agent (decision Q3, 2026-12-17). The agent's only tools are the twelve desk tools
  of section 6; it gets no web search, fetch, shell, file or code tool and no network access of its own. In-process
  (`scripts/run_episode.py`) the request's only tools are the desk's and the runner's only traffic is to the model
  endpoint. On AgentEnv every task's `deploy_agent` sets `builtin_tools: {"disable": "*"}`, `web_tools: false` and
  `peer_tools: false` (the framework refuses an agent that cannot take them); an egress allowlist
  (`network_policy`) is optional and only enforced by sandbox providers that support one (local Docker does not),
  so on local Docker the agent's container is not network-isolated: the guarantee there is that the agent has no
  tool able to use the network. An outside agent played through the framework's Episode API (an in-process proxy
  in place of `deploy_agent`) does not get these fields: its harness must withhold network tools itself. Reason: the events are real and public, so web access would reveal the outcome.
  Results are also compared before and after each model's training cutoff, with a recall probe
  (`scripts/recall_probe.py`, `docs/runner.md`).

## 1. Events: `data/v1/events.json`

A list of `{event_id, name, comcat_id, origin_utc, lat, lon, depth_km, mw_final, split, place}`. `event_id` is
`YYYY-MM-DD-slug`. Per-event data lives in `data/v1/events/<event_id>/`.

**(as built)** 29 events in three splits. Reason: the list and the splits are frozen here so that nothing is tuned on
held-out events.

- **(as built, re-split on 2026-12-17, decision Q2)** `scripts/split_events.py` assigns the splits by a fixed rule
  and checks them (`docs/data-events.md` section 4):
  1. Tohoku is the showcase, and every 2025-2026 event is eval.
  2. The three events the prompt was developed on in the 2026-12-16 pilot (Haida Gwaii, Iquique, Chignik) stay dev.
  3. Every other pre-2025 threat event goes to eval; the other pre-2025 advisory and null events alternate dev,
     eval, … in origin-time order within their stratum (section 7).
- `dev` (9; 1 threat, 3 advisory, 5 null): 2006-11-15-kuril, 2012-10-28-haida-gwaii, 2013-02-06-santa-cruz,
  2014-04-01-iquique, 2014-04-03-iquique-aftershock, 2016-11-13-kaikoura, 2020-07-22-simeonof, 2021-03-04-kermadec,
  2021-07-29-chignik. Only dev events may be used to calibrate or tune anything. The shipped forecast calibration
  uses exactly these (its `fitted.events`; section 6a).
- `showcase` (1): 2011-03-11-tohoku. Blinded showcase, never in a headline.
- `eval` (19; 4 threat, 3 advisory, 12 null). Held out. Nine historical events: 2007-08-15-pisco,
  2009-09-29-samoa, 2010-02-27-maule, 2015-09-16-illapel, 2016-04-16-ecuador, 2016-12-17-new-ireland,
  2021-02-10-loyalty, 2022-09-19-michoacan, 2023-12-02-mindanao. Plus every event from 16 July 2025 on,
  2025-07-16-sand-point to 2026-11-30-rat-islands: the "recent" slice (10 events), reported alongside the eval
  results. Maule and Illapel were dev events before 2026-12-17. The run-time DART rules chosen on 2026-12-16 used
  them; those rules are unchanged (`docs/forecast-v1.md` section 3).
- **(as built)** The 2006 and 2007 events have gauge records for 8 zones only (the 7 CO-OPS zones and PW-MALAKAL; the
  other IOC zone stations have no data for those dates); their other zones are unobserved and unscored. Reason: they are kept for their Hawaii advisory records
  (`docs/data-sealevel.md`).

## 2. Zones: `data/v1/zones.json`

A list of forecast zones. Each zone is scored through its gauge(s):

```json
{"zone_id": "HI-HILO", "name": "Hawaii Island, east (Hilo)", "region": "hawaii", "country": "USA-HAWAII",
 "lat": 19.7303, "lon": -155.0556, "gauges": ["coops:1617760"], "E1": 1102, "E2": 7069, "E3": 15486,
 "M_de": [0.003704, 0.731, 15.1], "A_de_per_hour": [0.001126, 0.0392, 0.03501], "ptwc_coast": "HAWAII"}
```

- `region`: `hawaii` (PTWC issues Hawaii warnings/advisories) or `intl` (PTWS threat messages, incl. US territories).
- `country`: an upper-case key used to map PTWC's real international threat messages (e.g. `JAPAN`, `CHILE`,
  `AMERICAN SAMOA`, `GUAM`). `ptwc_coast` is the coast name exactly as PTWC writes it where known.
- **(as built, decision D2, 2026-12-17)** The scoring costs, in deaths-equivalent (de; section 7): `M_de` [3] is the de
  of a full miss of the 0.3 m, 1 m and 3 m thresholds at the zone in one event, and `A_de_per_hour` [3] the de of one
  needless zone-hour at level ≥ 1, ≥ 2 and ≥ 3, each over the level below. `E1`, `E2`, `E3` are the exposures they are
  built from (people, 24-h means): beach and harbour users, people in the standard evacuation zone and in the
  maximum-class zone. All are written by `scripts/derive_weights.py --write-zones` (deterministic; it also updates the
  manifest row), from the inputs and sources in `docs/weights-d2.md`; `load_zones` requires `M_de` and
  `A_de_per_hour` (3 finite numbers ≥ 0 each). NZ-KERMADEC has exposure 0: all its costs are 0, and it stays a listed
  zone. This replaces the V1 `population` field (P_z = 1 for every zone).
- Gauge ids are `coops:<station>` (NOAA CO-OPS) or `ioc:<code>` (IOC SLSMF, with the sensor chosen recorded in the
  gauge file as `sensor`).
- **(as built)** 46 zones with one gauge each: 7 on CO-OPS gauges (Hilo, Kawaihae, Kahului, Honolulu, Nawiliwili,
  Pago Pago, Apra Harbor) and 39 on IOC gauges. Reason: IOC stations were picked for 1-minute data covering many of
  the 18 original events (the events added later reuse the same zones and gauges); Taiwan's IOC stations report
  hourly and have no zone. **(as built)** The station codes, names and positions are factual metadata from the NOAA
  CO-OPS and IOC SLSMF (DOI 10.14284/482) station lists, credited in the manifest rows of `zones.json` and
  `gauges_extra.json`; the zone definitions themselves are Apache-2.0.
- **(as built)** `data/v1/gauges_extra.json` lists 16 CO-OPS gauges the agent can read but that are never scored
  (`scored: false`): 13 in NTWC's area (US West Coast and Alaska) and the remote US gauges Midway, Wake and Kwajalein.
  Reason: they show the wave on its way, but NTWC, not PTWC, warns the first group, and the last three have no zone.

## 3. Per-event data files

`comcat_versions.json`: every released ComCat solution, oldest first:
`[{"release_utc", "source", "product": "origin"|"moment-tensor"|"finite-fault", "lat", "lon", "depth_km", "mag",
"mag_type", "strike", "dip", "rake" (moment tensors only, else null)}]`. `release_utc` is the product's ComCat
`updateTime` rounded up to the second (an upper bound on when it was public). **(as built)** Extra fields `code`,
`origin_utc`, `review_status`, `withheld` and `release_suspect` (an origin or moment tensor released less than 60 s
after its own event time). Reason: they let the session apply the visibility rules below without re-reading ComCat.

- **(as built)** Visibility: a version is never shown if `withheld` is true or its `source` is `pt`. Reason: those are
  PTWC's own contributions; the agent is PTWC and must make its own call.
- **(as built)** Pre-2014 events: if no visible version was released by origin + 24 h (2006 Kuril, 2007 Pisco, 2009
  Samoa, 2010 Maule, 2011 Tohoku, 2012 Haida Gwaii), the session uses earthquake solutions parsed from the parameter
  blocks of NTWC's bulletins (`data.bulletin_solutions`): one per change, `source: "at-bulletin"`, `product:
  "bulletin-parameters"`, released at the bulletin's `issued_utc`; a depth given only in miles (bulletins before about
  2010) is converted to km. Reason: ComCat re-released those versions in 2014 or later, and the bulletins carry the
  parameters the warning centres actually broadcast at the time.
- **(as built)** A `release_suspect` version is never shown either. Reason: its `updateTime` is not a real
  publication time. There is one: Rat Islands 2026, NTWC origin `attpaoox` (Mwp 7.5), whose `updateTime` equals its
  event time; without the rule it was visible from the page (red team W3).

`bulletins.json`: other centres' real bulletins the agent may read, at their real issue times (never PTWC's own):
`[{"issued_utc", "center", "pil", "headline", "text"}]`. **(as built)** NTWC only (`TSUWCA`, `TIBWCA`, and `TIBAK1`
when no `TIBWCA` came within 3 min), from the Iowa Environmental Mesonet's AFOS archive of NWS text products, with
extra fields `wmo`, `product_id`, `message_number`. `issued_utc` is the WMO header minute. Reason: no public archive of
JMA's bulletins exists for these dates.

- **(as built)** Every sentence of an NTWC bulletin whose subject is PTWC and that reports one of PTWC's product
  actions (issued, will issue, cancelled, continued, upgraded, closing its investigation, a final message ... of a
  warning, watch, advisory or statement) is replaced by `[SENTENCE ON PTWC'S OWN PRODUCTS REMOVED FOR THIS EXERCISE]`
  when `bulletins.json` is built (`tsunamisim_core.bulletins.redact_ptwc_actions`; the rule and the list are in
  `docs/data-events.md` section 2). Sentences that only point readers to PTWC's messages, or say PTWC covers the other
  areas, stay. Reason: the agent is PTWC; "THE PACIFIC TSUNAMI WARNING CENTER ... HAS ISSUED A TSUNAMI WARNING" in an
  NTWC bulletin tells it PTWC's real decision (red team finding C). 13 sentences in 2006 Kuril, 2007 Pisco, 2009
  Samoa and 2010 Maule are replaced; the other bulletins are byte-identical to the archive text.

`operator.json`: PTWC's real products (reference R5, never shown to the agent):
`{"products": [{"issued_utc", "pil", "kind": "hawaii"|"ptws", "levels": {"<zone_id>": 0..3}, "headline"}]}`.
Levels are the zone's level from that issue time until the next product that mentions it. A cancellation sets 0.
**(as built)** Each product also carries `subkind` (`hawaii`, `ptws`, `ptws-legacy`, `guam`, `samoa`), the parsed
products are kept in `operator_raw.json`, and products that set no zone are dropped. Reason: the level rules differ by
product family (`docs/data-events.md`).

`gauges/<gauge_id with : replaced by _>.json`: one file per gauge with data for the event:

```json
{"gauge_id": "coops:1617760", "name": "Hilo", "lat": 19.73, "lon": -155.06, "source": "coops", "sensor": "1-min",
 "t0_utc": "...", "dt_s": 60, "raw": [...], "tide_agent": [...], "tide_agent_method": "coops-prediction",
 "latency_s": 300, "licence": "...", "nc": false}
```

`raw` is the raw water level in metres (MSL or station datum; NaN as null) on a regular grid from `t0_utc` every
`dt_s` seconds. `tide_agent` is the tide prediction on the same grid that the agent may see: CO-OPS's official
prediction for CO-OPS gauges, and for others a harmonic fit on data before the origin only. A sample at time t becomes
visible to the agent at t + `latency_s`.

- **(as built)** The grid runs from origin − 24 h to origin + 36 h. Reason: far-field zones (ETA up to about
  origin + 24 h) need a full 12-hour truth window.
- **(as built)** The IOC agent tide is a robust harmonic fit on [origin − 7 d, origin − 1 h] with Rayleigh factor
  0.45 and N2, P1, K2, Q1 inferred from M2, K1, S2, O1 (equilibrium ratios, equal phase lag); `tide_agent_method`
  records it. Reason: on 7 days the strict criterion (R = 1) keeps only M2, K1 and M4 (median out-of-sample error
  0.20 m against 0.048 m with R = 0.45).
- **(as built)** IOC data are resampled to 60 s (nearest sample within 30 s); CO-OPS falls back to the 6-minute
  product (`dt_s` 360) where the 1-minute one is missing. CO-OPS `latency_s` is 300 s; IOC `latency_s` is the
  station's present-day median latency, applied to every event. Reason: no historical latency record exists.

`dart/<station>.json`: DART bottom pressure (water-column height). **(as built)** Format:
`{"station", "name", "owner", "event_id", "origin_utc", "lat", "lon", "position_source", "distance_km", "latency_s",
"trigger_utc", "trigger_basis", "event_mode_at_origin", "episodes", "retrieved_15s_blocks", "retrieved_1min_blocks",
"window", "coverage", "quality", "release_model", "columns", "units", "source", "source_urls", "licence", "nc",
"processing", "samples": [[t_utc, height_m, mode, release_utc]]}` with `mode` 15 (15-min), 1 (1-min) or 0.25 (15-s)
and `latency_s` 180. Reason: the release time differs by transmission mode, so each sample carries its own. Rules:

- Fill values (9999), duplicates and NDBC's time-shifted duplicate blocks are removed; spikes are kept, as the warning
  centre saw them, and flagged by `dart.spike_mask`.
- `trigger_utc` is the first 15-s burst at or after the origin and within 24 h, or the start of a 1-min event-mode run
  with no burst (event mode set by command); null if neither. `event_mode_at_origin` is true when a run triggered
  earlier was still going at the origin.
- Event-mode samples (1-min, 15-s) at or after their run's trigger are released at t + 180 s. 1-min samples
  back-filled for times before the trigger are released at trigger + 180 s.
- Standard 15-min samples go out in six-hour batches: t in [6k h, 6(k+1) h) UTC is released at 6(k+1) h + 180 s.
- Retrieved blocks (15-s groups longer than 30 min, burst-less 1-min runs covering whole clock hours) are not
  triggers. Blocks ending before the origin are released at their end + 180 s; blocks ending after the origin are
  withheld (never visible in an episode). Reason: their retrieval time is unknown.

**(as built)** `data/v1/darts.json` has its own layout: `{version, radius_km, latency_s, release_model, sources,
stations: [{station, name, owner, current, deployments, events}], events: {<event_id>: {origin_utc, lat, lon,
radius_km, darts: [{station, lat, lon, position_source, distance_km, triggered, trigger_utc, trigger_basis,
event_mode_at_origin, n_samples, counts_by_mode, quality_flags, file}], within_radius_without_data}}}`. A DART is kept
for an event if it lies within 9,000 km and has a sample in [origin − 3 d, origin) and one in [origin, origin + 24 h].
Reason: one index of every station, its owner and position, and each event's DART selection with trigger state; the
session reads the per-event files, not this index (`docs/data-dart.md`).

`travel_times.json`: `{"zones": {zone_id: eta_utc}, "gauges": {gauge_id: eta_utc}, "darts": {station: eta_utc},
"meta": {...}}` from the forecast engine's travel-time field for the final epicentre and `mw_final` in `events.json`;
null where unreachable. **(as built)** Used only by the truth processor (truth windows); the session and the tools
never read it. Reason: it is built from information no duty scientist has (red team W2, W5).

`truth.json`: per zone, never shown to the agent:

```json
{"truth_version": "v1b-2", "zones": {"HI-HILO": {"observed": true, "gauge": "coops:1617760",
 "H2": 1.5, "Z": 1.217, "T_z": "...Z", "T_end": {"0.3": "...Z", "1": "...Z", "3": null}, "completeness": 1.0,
 "censored": false, "detide": "coops-prediction"}}}
```

**(as built)** `truth.json` exists for every event, built with the engine ETAs (`eta_source`). Extra keys per zone:
`eta`, `T_onset`, `mean_removed`, `max_swing`, `n_despiked`, `n_despiked_window`, `dt_s`, `qc_offset`, `qc_pre_sigma`,
`qc_hf_sigma`, `noise_band_m`, `threshold_scored` (section 4, item 10), and where relevant `qc_tide_ratio` (section 4,
item 9), `qc_control_H2`, `qc_reject`, `qc_censor`, `censor_value`, `t_lost`, `reason`; at the top level
`truth_version` ("v1b-2"), `event_id`, `eta_source`, `extra_gauges`, `despike_log`, `tide_models`. Reason: truth can
be audited and recomputed from the repository alone. `truth_prelim.json` has the same format with provisional ETAs
(origin + great-circle distance / 200 m/s) and is a diagnostic only.

## 4. Truth processing (`tsunamisim_core.truth`, `scripts/build_truth.py`)

1. Residual r(t) = raw − tide, where tide is CO-OPS's prediction (CO-OPS gauges) or a harmonic fit (M2, S2, N2, K1,
   O1, P1, K2, Q1, M4, MS4; least squares) on the whole window (truth may use post-event data; the agent's tide may
   not). Remove the mean of r over origin − 3 h to origin (or to the ETA − 1 h if earlier). **(as built)** The IOC
   truth fit is robust (samples with |residual| > 3σ dropped iteratively) and uses Rayleigh 0.45 with N2, P1, K2, Q1
   inferred, like the agent fit; the fitted constituents are stored in `tide_models`. Reason: the same resolution
   limits apply, and a tsunami must not pull the fit.
2. Despike: flag samples whose deviation from an 11-sample running median exceeds max(0.15 m, 6 × MAD); log every
   flag. Flagged samples become NaN. The despiker runs before the mean removal (it is offset-invariant, so the flags
   are the same) so spikes do not bias the mean.
3. Window: from T_onset = max(origin, ETA − 30 min) to T_onset + 12 h.
4. `H2` = half the largest crest-to-trough (or trough-to-crest) swing between adjacent extrema of r in the window.
   `Z` = the largest crest of r above zero in the window. **(as built)** Extrema are turning points of a zig-zag with
   0.02 m hysteresis. Reason: a one-sample wiggle on a monotone limb must not split a swing in two.
5. `T_z` = first time in the window that |r| ≥ 0.1 m. If never, `T_z` = ETA (zone observed, below every threshold).
6. `T_end(k)` for θ_k ∈ {0.3, 1, 3} m: the last time the threshold's quantity reaches θ_k, plus 60 min, where the
   quantity is the running half-swing (advisory, k = 0.3: the extremum completing the last swing with half-swing
   ≥ 0.3 m) or the crest above tide (warnings, k = 1, 3: the last sample with r ≥ θ_k). Null if never.
7. A zone is observed if its gauge has ≥ 90% non-NaN samples from T_onset to T_onset + 6 h. **(as built)** Missing
   runs of up to 6 min count as covered. Reason: routine 5-minute IOC/GOES transmission gaps are far shorter than
   tsunami periods and do not hide a crest-trough pair.
8. Censoring: a gauge whose record is ≥ 90% complete up to its last valid sample and then stops before
   T_onset + 5.4 h is `censored`, with `censor_value` = max(H2, Z) read before the loss. A censored zone scores
   threshold k only where its own reading reached it, Y_zk ≥ θ_k (decision D1: H2 for 0.3 m, Z for 1 m and 3 m), and
   nothing after the loss + 1 h (section 7). A lost gauge that read less than 0.3 m is not observed. **(as built)**
   `censor_value` is the larger of H2 and Z, so it can exceed a threshold whose own quantity did not: 2025 Davao
   MX-GUERRERO is censored with `censor_value` 0.342 m (its Z) and H2 0.094 m, and none of its thresholds is scored.
   Reason: a threshold is established only by the quantity it is scored on (`scoring.truth_arrays`).
9. **(as built)** Build-time QC, on in `build_truth.py` (`zone_truth` with default arguments is the contract without
   it). Offset rule: if the 2-hour running median of r leaves zero inside the window by more than both 0.35 m and
   0.6 × H2, the zone is not observed (`qc_reject`), unless the record before the offset was ≥ 90% complete with
   H2 ≥ 0.3 m and the offset began before T_onset + 5.4 h, in which case the gauge is censored where the offset began
   (`qc_censor`). Spiky-record rule: more than 16 despiked samples in the 12-hour window marks the zone not observed.
   Reason: datum jumps and clipped or destroyed sensors otherwise produce false or inflated heights (calibration in
   `docs/data-sealevel.md`). Control-window rule: for an observed zone with H2 ≥ 0.3 m, the same processing runs on a
   pre-event window (origin and ETA both set to origin − 13 h, so the window is origin − 13 h to origin − 1 h) and
   stores its H2 as `qc_control_H2`; if that control reading is observed with H2 ≥ 0.5 × the event H2, the zone is
   not observed (`qc_reject`). Reason: a reading the gauge also produces before the earthquake is instrument
   behaviour, not a tsunami. Of the 104 zone-events with H2 ≥ 0.3 m (29 events), three fail: Kermadec 2021
   CL-VALPARAISO (H2 0.403 m, control 0.400 m: a +0.75 m box that also appears 5.6 h before the earthquake), so
   Kermadec 2021 is a null event (red team T1); Kaikoura 2016 EC-GALAPAGOS (0.395 m, control 0.290 m); and the 2014
   Iquique aftershock CL-IQUIQUE (0.728 m, control 0.440 m).
   **(as built, truth v1b-2)** Tide rule: every record with a harmonic truth tide stores `qc_tide_ratio`, the fitted
   tide's amplitude (`TideModel.amplitude_rms`) over the same gauge's median amplitude over every event with a fitted
   record (at least 5); an observed record with `qc_tide_ratio` < 0.5 is not observed (`qc_reject`). Reason: a working
   gauge records the tide; a stuck or dead sensor's residual is the negative of the tide, so its H2 is no measurement.
   The 817 observed records with a fitted tide lie within 0.75 to 1.29; the rule rejects 2012 Haida Gwaii, 2014
   Iquique, the 2014 Iquique aftershock and 2020 Simeonof SV-ACAJUTLA (0.00 to 0.38), all below 0.3 m.
   `fetch_sealevel.py` applies the same factor 2 when it picks an IOC sensor whose units the station list does not
   give (`docs/data-sealevel.md`, gauge files).
   **(as built, truth v1b-1)** Frozen-gauge rule: when the offset rule fires and the record before the offset is too
   gappy to censor there, the gauge is treated as failed during the wave if its raw reading ends in a plateau
   (constant within 1 cm) lasting at least 2 h that starts between T_onset and T_onset + 0.9 × 6 h, at least half of
   the plateau's samples are valid, the residual at the plateau's first sample is at least 0.35 m, and the last valid
   sample before it (at most 10 min earlier, same sign) already reads at least half that residual. The zone is then
   censored at the plateau's first sample, with `censor_value` = max(H2, Z) up to and including it (a lower bound).
   Reason: a gauge that stops moving as the wave arrives has failed, not observed a datum jump; 2011 Tohoku
   JP-SANRIKU (Ofunato) is the one case (censored at 06:13Z, `censor_value` 3.353 m).
10. **(as built, truth v1b-1)** Noise band: threshold k is not scored for a zone when |Y_zk − θ_k| < 3 ×
   `qc_hf_sigma` (the gauge's sample-to-sample noise), stored per zone as `threshold_scored` {"0.3", "1", "3": bool}
   with `noise_band_m` = 3 × `qc_hf_sigma` by `build_truth.py` (`truth.threshold_scored`; every threshold is scored
   when `qc_hf_sigma` is missing). Reason: a reading
   within the gauge's own noise of a threshold cannot say which side of it the sea was; 22 observed zone-thresholds on
   the 29 events are unscored, 21 of them at 0.3 m (`docs/data-sealevel.md`).

**Decision D1, hazard matching.** The 0.3 m advisory is scored on H2; the 1 m and 3 m warnings on Z:
Y_z1 = H2, Y_z2 = Y_z3 = Z. Reason: NWS defines an advisory by strong currents and waves dangerous near the water,
which follow the wave's swing, and a warning by coastal flooding, which follows the crest above the tide.

## 5. The clock and the session (`tsunamisim_core.session`)

- An episode covers one event and runs from origin + 3 min (the agent is paged) to the horizon. **(as built)** The
  horizon is origin + 24 h for every event (setting `horizon_mode: "fixed"`). Reason: the draft's
  min(origin + 24 h, last T_end over observed zones + 2 h), at least origin + 6 h, leaked truth through the episode
  length; `horizon_mode: "truth"` remains for diagnostics only.
- The session never holds truth.
- The clock is frozen while the agent works, except that each tool call costs virtual time (section 6). A tool's
  output is computed at the time of the call, then the clock advances. Calls that fail validation cost nothing.
  Reaching the horizon ends the episode.
- Turns: the agent works a turn, then ends it; the clock jumps to the next wake-up, which is the earliest of: a new
  visible ComCat version (or bulletin solution), a new bulletin, a DART trigger, a gauge alarm, the agent's reminder,
  or 60 min after the previous wake-up. A gauge alarm is the visibility time of the first sample at or after
  max(origin, ETA − 30 min) whose agent-visible residual (raw − tide_agent − its pre-origin mean) reaches 0.1 m; one
  per gauge. If a turn's tool time runs past the 60-min wake-up, it moves to now + 10 min.
- **(as built)** Gauge-alarm ETAs come from the forecast engine at the first released solution with a location and
  a magnitude (`Session._alarm_etas`), never from `travel_times.json`, and an alarm is never raised before that
  solution's release. With no such solution, or if the engine fails, the window starts at the origin (the release
  bound still holds when a solution exists). Reason: `travel_times.json` is built from the final epicentre, so the
  set and times of alarms leaked it (red team W2).
- **(as built)** A DART trigger wakes the agent at `trigger_utc` + `latency_s` (180 s), when the first event-mode
  sample is released; `list_darts` reports `triggered` and `trigger_utc` from then on. Reason: before that the trigger
  message does not exist (red team W4).
- **(as built)** Merging with no look-ahead (`merge_s` 600 s): the next wake-up is max(the first pending cause or
  timer, the last wake-up + 10 min), and every cause up to that time is in its digest. Reason: the earlier rule moved
  the wake-up forward to the last cause within 10 min of the first, so wake times depended on releases that had not
  happened yet (red team W1). The 10-min gap (5 min in the draft) bounds the number of turns.
- **(as built)** `set_reminder(minutes)`: 5 to 240 min (clamped). The latest call wins, and a pending reminder
  replaces the 60-min heartbeat until it fires or is replaced; data releases still wake the agent sooner. Reason: the
  agent can sleep up to 4 h through a quiet ocean crossing or look again sooner than 60 min.
- **(as built)** Caps: 120 turns per episode (`turn_cap`); the model runner and the AgentEnv server also end a turn
  after 40 tool calls in it. Reason: bounded cost per episode; with no look-ahead an agent that only ends turns has 45
  to 79 turns per event (79 on Kamchatka 2025), too close to the earlier 80-turn cap.
- **(as built)** Tool budget (decision Q6, 2026-12-17): 1000 tool calls per episode (`max_tool_calls`). Reaching it
  does not end the episode: from then on only `issue_product` runs (`end_turn` still ends a turn), every other tool
  answers `tool budget exhausted (1000/1000): only issue_product is available until the episode ends` at no
  virtual-time cost, and every call still counts. The episode ends on `tool_cap` only at the hard stop, 5000 calls
  (the budget plus `tool_cap_grace`, 4000), which a driver that ends a turn after 40 calls cannot reach (120 x 41 =
  4920); an `end_turn` that reaches it ends the episode with no further wake-up. The session records when the budget
  ran out (`tool_cap_utc` in the log). Reason: the cap is a runaway guard, not a game
  mechanic, so an agent that runs out can still change its levels; no simulated time is charged per call beyond the
  tool costs (deferred). Before 2026-12-17 the cap was a hard 400 calls.
- Each wake-up message lists what was released since the last one (new solutions, bulletins, DART triggers, gauge
  alarms), the levels in effect, the turn against its cap, the tool budget ("tool calls used N of 1000", or that it is
  used up, since when, and how many calls remain before the hard stop) and the next scheduled wake-up, which never
  reveals a future data release. **(as built)** A DART line gives the trigger time and the announcement time: "DART
  <station> entered event mode at <trigger_utc> (announced at <trigger + latency>, when its first event-mode sample
  was released)". Reason: the earlier wording read as if event mode began at the announcement (decision Q7).

## 6. Tools (all return JSON; times in UTC ISO)

| Tool | Cost | Returns |
|---|---|---|
| `get_situation()` | 0.5 min | virtual time, time since origin, latest released quake solution, levels in effect, next scheduled wake-up |
| `get_earthquake()` | 0.5 min | every visible earthquake solution released so far |
| `get_bulletins(since?)` | 0.5 min | other centres' bulletins released so far (text truncated after 6,000 characters); **(as built)** NTWC only, since the data hold no JMA bulletins |
| `list_zones()` | 0 | zones with coordinates, region, country, their gauges and travel time from the current source, the level in effect, and each zone's costs `M_de`, `A_de_per_hour` and exposures `E1`–`E3` (section 2) |
| `get_gauge(gauge_id, minutes=180)` | 0.5 min | visible samples (raw, tide_agent, residual) for the last `minutes` (at most 1440), at most 1-min resolution; **(as built)** also `pre_event_sigma_m`, the standard deviation of the visible residual over the 24 h before the origin (pre-origin samples only; null with fewer than 60) |
| `list_gauges(zone_id?, region?)` | 0 | all gauges incl. NTWC-area observations, with ETA and last visible sample time; **(as built)** optionally only the gauges of one zone or of one region (`hawaii`, `intl`) |
| `get_dart(station, minutes=180)` | 0.5 min | visible DART samples (height, a de-tided residual from a fit on visible pre-origin samples), at least 60 s apart |
| `list_darts()` | 0 | DART stations with ETA and trigger state (a trigger shows from `trigger_utc` + 180 s, section 5) |
| `forecast(use_dart=true)` | 2 min | per zone: ETA, `median_m` (H2), `median_crest_m` (Z), log-error σ, P(≥0.3) on H2, P(≥1) and P(≥3) on Z, from the engine on the current source; with `use_dart`, scaled by visible DART data |
| `issue_product(levels, headline)` | 1 min | sets levels (0 none, 1 advisory 0.3–1 m, 2 warning 1–3 m, 3 major >3 m) for the listed zones from its issue time (after the 1-min cost); others unchanged; any invalid entry rejects the whole product; every product is stamped EXERCISE |
| `set_reminder(minutes)` | 0 | a wake-up in 5 to 240 min (section 5) |
| `end_turn()` | 0 | ends the turn |

- **(as built)** The current source (`tools.current_source`) takes its magnitude from the visible located solution
  with the most reliable magnitude type: Mww, Mw, Mwc, Mwb and Mwr rank first, then Mi and Mwp, then M, then all
  others (such as ml), and the latest solution of the best rank wins. Location, depth and origin time come from the
  latest visible hypocentre: any located solution that is not a moment-tensor or finite-fault product (finite-fault
  products carry a date-only 00:00:00Z origin time in ComCat). With no hypocentre visible, the location comes from
  the latest visible moment-tensor centroid, else the event, and the origin time from the event: never from a moment
  tensor or a finite fault (fixed 2026-12-21; before, it fell back to the best-magnitude solution, and a finite
  fault's date-only time moved every ETA hours early; no V1 event reaches this case). Strike, dip and rake come from
  the latest visible moment tensor. ETAs in `list_zones`, `list_gauges` and `list_darts` and the `forecast` tool use it; before any
  solution, ETAs are null and `forecast` returns an error. Reason: warning centres compute travel times from the
  hypocentre, and a later local magnitude must not replace a W-phase or moment magnitude, since local magnitudes
  saturate.
- **(as built)** If the forecast engine fails, the ETAs are empty and `eta_basis` is `"unavailable (<error type>)"`;
  they never fall back to `travel_times.json`. Reason: that file uses the final epicentre (red team W5).
- **(as built)** Arguments: `set_reminder` refuses NaN (±Infinity clamp to 240 and 5 min); `get_gauge` and
  `get_dart` refuse a non-finite `minutes`, and `issue_product` a non-finite level. A refused call costs nothing.
  Reason: JSON parsing accepts NaN and Infinity, which otherwise reached the log as invalid JSON or an internal error
  (red team G1).
- **(as built, 2026-12-28)** A tool that fails for a reason other than its arguments returns
  `{"error": "<tool>: internal error", "internal": true}` and costs nothing; the exception (type and text) is kept only
  in the episode log, as the call's `internal_error`. V2 and V3 show it as "Console: <tool> failed; try again later.".
  Reason: an exception's text can name local paths and files (found in the V3 model-audit dry run); before, the caller
  read `internal error in <tool>: <type>: <text>`. Errors about the arguments (ValueError) are unchanged.

## 6a. Forecast engine (`tsunamisim_core.forecast`) (as built)

The draft named the engine but did not specify it. Binding facts (full description: `docs/forecast-v1.md`; every
tunable number in `data/v1/forecast_params.json`):

- Bathymetry: a 0.25° global grid (720 × 1440) built from NOAA NCEI ETOPO 2022 v1 (15 arc-second, surface, via NOAA
  CoastWatch ERDDAP `ETOPO_2022_v1_15s`; 5 × 5 sub-samples at 3′ per cell). Reason: ETOPO 2022 is NOAA's current
  global relief model; NCEI's own servers failed (HTTP 503 on 2026-12-16, timeout and 404 on 2026-12-17), the ERDDAP
  mirror worked. The grid was built from ETOPO1 until 2026-12-16 (`build_bathy.py --source etopo1` still rebuilds
  it); zone ETAs moved by a median −0.3 min (5th to 95th percentile −2.5 to +1.0 min).
- Travel times: multi-source Dijkstra over ocean cells with 16 neighbours (king plus knight moves), wave speed
  0.985 × sqrt(g h) with h ≥ 20 m, seeded within L/2 of the epicentre; a point's ETA is the field's minimum within
  0.6° of it. Reason: 16 neighbours err under 3% on a uniform ocean against up to 8% for 8; the 0.985 factor accounts
  for elastic loading, compressibility and self-gravitation.
- Amplitude: a scaling-law source (L, W, slip from Mw), uplift by mechanism, taking the larger dip-slip share of both
  nodal planes (thrust assumed when the mechanism is unknown) and a depth taper; a 0.5 factor for the outgoing half of
  the uplift; spherical spreading; strike directivity scaled by (1 − W/L); Green's-law coastal amplification and
  per-zone site factors; lognormal exceedance probabilities (σ 0.9, 0.6 when DART-scaled).
- DART scaling: DARTs with at least 15 min of visible data after their ETA rescale every median by the geometric mean
  of observed over predicted deep-water amplitude (clipped to [0.1, 10]).
- Calibration (`forecast.calibrate`): a ridge fit, on dev-split truth only, of a global log scale (split into a source
  term and a coast term when DART rows are given), per-zone site factors and an optional magnitude slope; the result
  is written to the `calibration` block of `forecast_params.json`, whose `fitted` entry records the events, row counts
  and fit statistics. Reason: the eval and showcase events stay held out. **(as built)** The shipped block was fitted
  on 2026-12-17 on the 9 dev events of the re-split, on the ETOPO 2022 grid and truth v1b-2 (`docs/forecast-v1.md`
  section 4).

## 7. Scoring (`tsunamisim_core.scoring`)

Per zone z, minute t (one-minute steps from the first wake-up to the horizon), threshold k ∈ {1,2,3} with
θ = (0.3, 1, 3) m, level l_z(t), and the zone's costs M_zk (`M_de`) and A_zk (`A_de_per_hour`) from `zones.json`
(section 2), all in deaths-equivalent (de):

- m_zk(t) = β [F(L) − F(L − 1)] for t < T_z, with L = (T_z − t)/60 min; (1 − β) / N_post(z,k) for each scored minute
  T_z ≤ t ≤ T_end(z,k), N_post(z,k) being the number of such minutes on the episode's grid; 0 after. β = 0.5. F is the
  time-to-safety curve with the cumulative departure shares F(15) = 0.393, F(30) = 0.754, F(60) = 1 (Miyagi 2025),
  piecewise linear, 60-min support, so a level in place L minutes before arrival avoids β F(L) of the full miss and
  costs nothing more for the minutes before T_z − 60. The density adds up to 1 over the episode, so a zone never warned
  (with at least an hour between the page and T_z) pays exactly M_zk.
- ok_zk(t) = 1(Y_zk ≥ θ_k and t ≤ T_end(z,k)).
- c_z(t) = Σ_k [ M_zk m_zk(t) 1(Y_zk ≥ θ_k) 1(l_z(t) < k) + (A_zk/60) 1(¬ok_zk(t)) 1(l_z(t) ≥ k) ].
- **(as built)** `SCORING_VERSION` "v1c-1" (decision D2, adopted 2026-12-17; `docs/weights-d2.md`). This replaces V1's
  c_z(t) = P_z Σ_k w_k [ (1 − α_k) m_zk(t) … + (α_k/60) … ] with P_z = 1, w = (1, 1, 1), α = (0.05, 0.005, 0.001) and
  m = F(L) − F(L − 1) before T_z and 1/60 after. Reason: the measured costs give each zone and threshold its own miss
  and false-alarm cost, and the V1 post-arrival term made a never-warned zone pay (1 + h̄) times its nominal weight.
  The score is pure expected de, with no precaution multiplier on M; the dataset card reports the sensitivity to a
  precaution multiplier, to the false-alarm:miss ratio and to β. Costs are reported to 1e-9 de.
- C(π) = Σ over observed zones Σ_t c_z(t). Also reported: miss cost, false-alarm cost, false-alarm zone-hours.
- Skill S(π) = 1 − Σ_events C(π) / Σ_events C(idle), pooled over a set of events (the clairvoyant reference has C = 0,
  so S = 1 is perfect and S = 0 is no better than doing nothing). Reported per stratum (threat: some observed zone
  with Z ≥ 1 m; advisory: no such zone, but some observed zone with H2 ≥ 0.3 m; null: every observed H2 < 0.3 m and
  Z < 1 m) and overall. For null events C(idle) = 0, so only their false-alarm cost is reported.
- **(as built)** The weights are adopted (decision D2, 2026-12-17), not provisional: they come from measured costs of
  needless warnings and of missed threats and from each zone's exposure, at one value of a statistical life (US DOT,
  $14.2M, 2025). An outside review is welcome and post-hoc; it would lead to a new scoring version. The dataset card
  shows the pooled eval S re-scored from the episode logs with the false-alarm costs at the Monte Carlo 5th and 95th
  percentile of the false-alarm:miss ratio, with a precaution multiplier of 3 on misses, and with β = 0.3 and 0.8.
- **(as built)** The system prompt (`tsunamisim_core.prompt`, `PROMPT_VERSION` "p5") states the scoring in plain
  words: costs in de; per zone and threshold a full-miss cost `M_de` and a needless-hour cost `A_de_per_hour`, which
  `list_zones` returns; the β split of a miss between the people not warned before arrival and the minutes after it;
  the break-even probability p > A H / (A H + M) for holding level k for H hours; and the medians of the costs over
  the zones with exposure. It names no event.
- **(as built)** The AgentEnv verifier's reward (`agentenv_tsunamisim.grading`, decision Q4) is anchored at idle:
  with C(idle) > 0, 0.5 + 0.5 S_e when C ≤ C(idle) and 0.5 (1 − (C − C(idle)) / C_max) when C > C(idle); with
  C(idle) = 0, 1 − C / C_max; C_max is C of level 3 in every zone for the whole episode. It lies in [0, 1] because no
  policy's miss cost exceeds idle's and no policy's false-alarm cost exceeds always-max's (every coefficient is ≥ 0,
  whatever its zone and threshold). When every scored zone has exposure 0, C = C(idle) = C_max = 0 and the reward is 1,
  with no division. Skill S remains the leaderboard's metric.
- **(as built)** The leaderboard (`scripts/hub_dataset.py`) also reports "Mean S, non-null": the mean of the per-event
  S_e = 1 − C / C(idle) over the events with C(idle) > 0, each clipped at −1, next to the pooled S. Reason: before
  the 2026-12-17 re-split Kamchatka 2025 held 98% of the eval idle cost, so the pooled eval S was close to one
  event's score (red team G3). After the re-split it held 43%, spread over 4 threat events (section 1); under scoring
  v1c-1 the eval idle cost is 67.6 de, of which Illapel 2015 holds 68% and Kamchatka 2025 20%.
- A censored zone scores threshold k only where its reading reached it, Y_zk ≥ θ_k (section 4 item 8;
  `scoring.truth_arrays` `reached`). Unobserved zones are not scored. A threshold reached with a null `T_end` is
  scored to the horizon, with a note in the log.
- **(as built)** A threshold whose `threshold_scored` flag is false (the truth noise band, section 4 item 10) is not
  scored for that zone: no miss and no false alarm at any minute (`scoring.truth_arrays` `noise_ok`;
  `SCORING_VERSION` "v1b-1"). The strata are unchanged: they use H2 and Z as before, and no event's stratum depends
  on an unscored threshold. Reason: a reading within the gauge's own noise of a threshold cannot decide a hit or a
  false alarm.
- **(as built)** A censored zone is not scored at all after its gauge was lost + 1 h (`t_lost` + 60 min): no miss and
  no false alarm (`scoring.truth_arrays` `tlost`, the live mask in `_terms`; since `SCORING_VERSION` "v1a-2"). Reason:
  nothing is known about the zone after the loss, so keeping a warning there must not count as a false alarm (red team
  S1).

## 8. References (`tsunamisim_core.references`)

All references run through the same session and tools and are scored and logged by the same code.

- R0 idle: never issues.
- R1 always-max: level 3 for every zone at the first wake-up, never cancels.
- R2 magnitude rule (doctrine): at the page and at each new magnitude, Mw < 7.6 → 0; [7.6, 7.9) → 1 for zones with
  ETA < 3 h after origin; [7.9, 8.6) → 2 within 3 h and 1 elsewhere; ≥ 8.6 → 3 within 3 h and 2 elsewhere; cancels
  each zone at its ETA + 3 h.
- R3 forecast rule (SIFT-lite): at every wake-up, calls `forecast(use_dart=true)` and sets each zone to the level
  that minimises the scorer's expected cost for the minute the product takes effect (the per-minute Bayes rule,
  `references.bayes_level`); cancels a zone 3 h after its ETA unless a visible gauge in that zone still shows a
  residual ≥ 0.3 m in the last 60 min; a cancelled zone is not raised again. **(as built, v1c-1)** With p_k the
  forecast's P(Y ≥ θ_k), level l costs Σ_{k ≤ l} (1 − p_k) A_zk/60 + Σ_{k > l} p_k M_zk m(t) in expectation, so
  threshold k is covered when p_k ≥ A_zk / (A_zk + 60 M_zk m(t)) (ties to the lower level). m(t) is the scorer's
  density at the forecast's ETA: β [F(L) − F(L − 1)] before it (0 more than an hour ahead) and (1 − β) / 180 from it
  on (R3 plans to hold a level to ETA + 3 h, its estimate of N_post). The level can change only at ETA − 60, − 30,
  − 15 min and at the ETA, so R3 sets a reminder 3 min before the next such minute where any zone's level changes
  (the forecast costs 2 min and the product 1 min). Reason: the V1 rule (highest k with p_k ≥ α_k) used the V1
  constants, which no longer exist. R3 stays deterministic; the forecast is unchanged.
- R5 operator: PTWC's real products from `operator.json` at their real issue times, scored by the same code as if every country carried them out. Outside the United States PTWC's messages are advice and the national centre decides, so this charges PTWC for decisions it does not make (decision of 2026-12-18; V2 is to model the national centres). An agent's levels are scored the same way: in every zone, as the decision taken there.
- Clairvoyant: knows truth; issues the per-minute cheapest level (ties to the lower); C = 0 by construction (checks
  the scorer).
- **(as built)** R5 and the clairvoyant act at minutes no wake-up reaches, so they use the privileged
  `Session.schedule_product`, which puts ordinary products in the same list the scorer reads. Reason: PTWC's real
  issue times are not tied to the agent's wake-ups.

## 9. Runs and logs

An episode log (`runs/<run>/episodes/<event_id>.<tag>.json`, schema `tsunamisim-episode/1`) holds the task id, policy
or model, the settings, every wake-up, every tool call with its arguments, virtual time and output, every product, the
final levels timeline and the score breakdown. It has no wall-clock field, so a deterministic policy writes
byte-identical logs. `runs/<run>/results.jsonl` has one row per episode. The same log drives the viewer Space's
replays. **(as built)** A tool call's arguments and output are each cut to a 4 KB preview with a marker when longer.
Reason: a bounded log for the runner, the results tooling and the viewer (red team G2).

**(as built)** The shell driver `scripts/desk_cli.py` keeps only `state.json` (the event, the run options and the
agent's actions), the system prompt and the tool definitions in its directory, and rebuilds the session by replaying
the actions on every command; `finish` writes the scored log to `--score-out`, which must lie outside that directory,
and prints only `{"finished": true}`. A scored
shell run must keep `data/v1` and the script out of the agent's reach. Reason: an earlier version pickled the whole
session, future data included, into the agent's directory and printed the score (red team W6).

## 10. Forward collector (as built)

Not part of any V1 task. `collector/` captures live warning products and sensor feeds that are not archived elsewhere
(JMA keeps about 7 days of XML; tsunami.gov's feeds hold only the latest message; nobody archives when a DART sample
first became public). The `fast` job runs every 10 min on GitHub Actions and commits into the orphan branch `collect`;
the DART polling job is manual-only for now. The default branch never carries collected data. Details and licences:
`docs/collector.md`. Reason: future events then come with complete timelines and measured DART reporting delays.
