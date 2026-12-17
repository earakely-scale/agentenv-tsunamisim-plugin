# TsunamiSimEnv V1 contract (v1-alpha)

The agent is the Pacific Tsunami Warning Center (PTWC) duty scientist. Real data for a real earthquake arrives on its
real timeline on a frozen virtual clock. The agent issues tsunami threat levels per forecast zone. The verifier scores
those levels, per zone and per minute, against what real tide gauges recorded. This file is the single source of truth
for data formats, the clock, the tools and the scoring. Code must follow it; change it only deliberately.

## 0. Ground rules

- Python 3.11, numpy/scipy only in `tsunamisim_core` (no pandas at runtime). Standard library `urllib` for fetching.
- Every time is UTC. JSON stores ISO-8601 strings ending in `Z`; code works in epoch seconds (float).
- Everything any task uses ships in the repo under `data/v1/` (no fetch at run time). Every data file gets a row in
  `data/v1/manifest.json`: `{path, sha256, bytes, source, source_url, licence, nc}` (`nc: true` for non-commercial,
  i.e. IOC sea level, CC BY-NC 4.0, DOI 10.14284/482). Build scripts write raw downloads under `raw/` (git-ignored).
- One code path: the session, tools, truth, forecast, scoring and references live in `tsunamisim_core` and nothing
  re-implements them.
- Determinism: same inputs, same outputs, bit for bit. No randomness without an explicit seed.
- Information feasibility: nothing the agent sees may depend on data released after the current virtual time. In
  particular the tide prediction shown to the agent for a gauge is fitted on data before the earthquake only.

## 1. Events: `data/v1/events.json`

A list of `{event_id, name, comcat_id, origin_utc, lat, lon, depth_km, mw_final, split, place}`. `split` is `dev`,
`showcase` (Tohoku: blinded showcase, never in a headline) or `eval` (held out: after 16 July 2025). `event_id` is
`YYYY-MM-DD-slug`. Per-event data lives in `data/v1/events/<event_id>/`.

## 2. Zones: `data/v1/zones.json`

A list of forecast zones. Each zone is scored through its gauge(s):

```json
{"zone_id": "HI-HILO", "name": "Hawaii Island, east (Hilo)", "region": "hawaii", "country": "USA-HAWAII",
 "lat": 19.73, "lon": -155.06, "gauges": ["coops:1617760"], "population": 1.0, "ptwc_coast": "HAWAII"}
```

- `region`: `hawaii` (PTWC issues Hawaii warnings/advisories) or `intl` (PTWS threat messages, incl. US territories).
- `country`: an upper-case key used to map PTWC's real international threat messages (e.g. `JAPAN`, `CHILE`,
  `AMERICAN SAMOA`, `GUAM`). `ptwc_coast` is the coast name exactly as PTWC writes it where known.
- `population` is the exposure weight P_z. In v1-alpha it is 1.0 for every zone (equal weights; exposure lands later).
- Gauge ids are `coops:<station>` (NOAA CO-OPS) or `ioc:<code>` (IOC SLSMF, with the sensor chosen, e.g.
  `ioc:hilo` with `sensor` recorded in the gauge file).
- Gauges in NTWC's area (US West Coast, Alaska, Canada) may be listed in `data/v1/gauges_extra.json` as observations
  the agent can read, but they are not PTWC zones and are not scored.

## 3. Per-event data files

`comcat_versions.json` — every released ComCat solution, oldest first:
`[{"release_utc", "source", "product": "origin"|"moment-tensor"|"finite-fault", "lat", "lon", "depth_km", "mag",
"mag_type", "strike", "dip", "rake" (moment tensors only, else null)}]`. `release_utc` is the product's ComCat
`updateTime` (an upper bound on when it was public).

`bulletins.json` — other centres' real bulletins the agent may read, at their real issue times (NTWC, JMA when
available; never PTWC's own): `[{"issued_utc", "center", "pil", "headline", "text"}]`.

`operator.json` — PTWC's real products (reference R5, never shown to the agent):
`{"products": [{"issued_utc", "pil", "kind": "hawaii"|"ptws", "levels": {"<zone_id>": 0..3}, "headline"}]}`.
Levels are the zone's level from that issue time until the next product that mentions it. A cancellation sets 0.

`gauges/<gauge_id with : replaced by _>.json` — one file per gauge with data for the event:
```json
{"gauge_id": "coops:1617760", "name": "Hilo", "lat": 19.73, "lon": -155.06, "source": "coops", "sensor": "1-min",
 "t0_utc": "...", "dt_s": 60, "raw": [...], "tide_agent": [...], "latency_s": 300, "licence": "...", "nc": false}
```
`raw` is the raw water level in metres (MSL or station datum; NaN as null) on a regular grid from `t0_utc` every
`dt_s` seconds, covering at least origin − 24 h to origin + 24 h. `tide_agent` is the tide prediction on the same grid
that the agent may see: CO-OPS's official prediction for CO-OPS gauges, and for others a harmonic fit on data before
the origin only. A sample at time t becomes visible to the agent at t + `latency_s`.

`dart/<station>.json` — DART bottom pressure (water-column height):
`{"station", "lat", "lon", "samples": [[t_utc, height_m, mode]], "latency_s", "trigger_utc"}` with `mode` 15 (15-min),
1 (1-min) or 0.25 (15-s). Duplicates and fill values (9999) removed; `trigger_utc` is event-mode start or null.

`travel_times.json` — `{"zones": {zone_id: eta_utc}, "gauges": {gauge_id: eta_utc}, "darts": {station: eta_utc}}`,
from the forecast engine's travel-time field for the final epicentre (used by the truth processor and the tools).

`truth.json` — per zone, never shown to the agent:
```json
{"truth_version": "v1a-1", "zones": {"HI-HILO": {"observed": true, "gauge": "coops:1617760",
 "H2": 1.511, "Z": 1.27, "T_z": "...Z", "T_end": {"0.3": "...Z", "1": "...Z", "3": null}, "completeness": 0.99,
 "censored": false, "detide": "coops-prediction"}}}
```

## 4. Truth processing (`tsunamisim_core.truth`)

1. Residual r(t) = raw − tide, where tide is CO-OPS's prediction (CO-OPS gauges) or a harmonic fit (M2, S2, N2, K1,
   O1, P1, K2, Q1, M4, MS4; least squares) on the whole window (truth may use post-event data; the agent's tide may
   not). Remove the mean of r over origin − 3 h to origin (or to the ETA − 1 h if earlier).
2. Despike: flag samples whose deviation from a 11-sample running median exceeds max(0.15 m, 6 × MAD); log every
   flag. Flagged samples become NaN.
3. Window: from T_onset = max(origin, ETA − 30 min) to T_onset + 12 h.
4. `H2` = half the largest crest-to-trough (or trough-to-crest) swing between adjacent extrema of r in the window.
   `Z` = the largest crest of r above zero in the window.
5. `T_z` = first time in the window that |r| ≥ 0.1 m. If never, `T_z` = ETA (zone observed, below every threshold).
6. `T_end(k)` for θ_k ∈ {0.3, 1, 3} m: the last time the threshold's quantity reaches θ_k, plus 60 min, where the
   quantity is the running half-swing (advisory, k = 0.3) or the crest above tide (warnings, k = 1, 3). Null if never.
7. A zone is observed if its gauge has ≥ 90% non-NaN samples from T_onset to T_onset + 6 h. A gauge lost after reading
   at least x marks the zone `censored` with only thresholds ≤ x scored.

Hazard matching: the 0.3 m advisory is scored on H2; the 1 m and 3 m warnings on Z.
Y_z1 = H2, Y_z2 = Y_z3 = Z.

## 5. The clock and the session (`tsunamisim_core.session`)

- An episode covers one event and runs from origin + 3 min (the agent is paged) to the horizon
  min(origin + 24 h, last T_end over observed zones + 2 h, origin + 24 h), at least origin + 6 h.
- The clock is frozen while the agent works, except that each tool call costs virtual time (section 6).
- Turns: the agent works a turn, then ends it; the clock jumps to the next wake-up, which is the earliest of: a new
  ComCat version, a new bulletin, a DART trigger, the first time a gauge's agent-visible residual (raw − tide_agent)
  reaches 0.1 m, the agent's reminder, or 60 min after the previous wake-up. Wake-ups closer than 5 min merge.
  At most 80 turns per episode.
- Each wake-up message lists what was released since the last one (new magnitudes, bulletins, triggers, gauge alarms).

## 6. Tools (all return JSON; times in UTC ISO)

| Tool | Cost | Returns |
|---|---|---|
| `get_situation()` | 0.5 min | virtual time, time since origin, latest released quake solution, levels in effect, next scheduled wake-up |
| `get_earthquake()` | 0.5 min | every ComCat solution released so far |
| `get_bulletins(since?)` | 0.5 min | other centres' bulletins released so far |
| `list_zones()` | 0 | zones with coordinates, region, country, their gauges and travel time from the current source |
| `get_gauge(gauge_id, minutes=180)` | 0.5 min | visible samples (raw, tide_agent, residual) for the last `minutes`, at most 1-min resolution |
| `list_gauges()` | 0 | all gauges incl. NTWC-area observations, with ETA and last visible sample time |
| `get_dart(station, minutes=180)` | 0.5 min | visible DART samples (height, a de-tided residual from a pre-event fit) |
| `list_darts()` | 0 | DART stations with ETA and trigger state |
| `forecast(use_dart=true)` | 2 min | per zone: ETA, median amplitude (m), log-error σ, and band probabilities P(≥0.3), P(≥1), P(≥3) from the engine on the latest released source; with `use_dart`, scaled by visible DART data |
| `issue_product(levels, headline)` | 1 min | sets levels (0 none, 1 advisory 0.3–1 m, 2 warning 1–3 m, 3 major >3 m) for the listed zones from now; others unchanged; validated; every product is stamped EXERCISE |
| `set_reminder(minutes)` | 0 | the latest-sooner wake-up (5 to 240 min) |
| `end_turn()` | 0 | ends the turn |

## 7. Scoring (`tsunamisim_core.scoring`)

Per zone z, minute t (one-minute steps from the first wake-up to the horizon), threshold k ∈ {1,2,3} with
θ = (0.3, 1, 3) m, w = (1, 1, 1), α = (0.05, 0.005, 0.001), level l_z(t):

- m_zk(t) = f(T_z − t) for t < T_z; 1/60 for T_z ≤ t ≤ T_end(z,k); 0 after. f is the time-to-safety density with the
  cumulative departure shares F(15) = 0.393, F(30) = 0.754, F(60) = 1 (Miyagi 2025), piecewise linear, 60-min support,
  so a warning with lead time L protects F(L) of the zone and costs nothing more for the minutes before T_z − 60.
- ok_zk(t) = 1(Y_zk ≥ θ_k and t ≤ T_end(z,k)).
- c_z(t) = P_z Σ_k w_k [ (1 − α_k) m_zk(t) 1(Y_zk ≥ θ_k) 1(l_z(t) < k) + (α_k/60) 1(¬ok_zk(t)) 1(l_z(t) ≥ k) ].
- C(π) = Σ over observed zones Σ_t c_z(t). Also reported: miss cost, false-alarm cost, false-alarm zone-hours.
- Skill S(π) = 1 − Σ_events C(π) / Σ_events C(idle), pooled over a set of events (the clairvoyant reference has C = 0,
  so S = 1 is perfect and S = 0 is no better than doing nothing). Reported per stratum (threat: some zone ≥ 1 m;
  advisory: max 0.3–1 m; null: all < 0.3 m) and overall. For null events C(idle) = 0, so only FA cost is reported.
- Censored zones score only thresholds at or below the censoring value. Unobserved zones are not scored.

## 8. References (`tsunamisim_core.references`)

- R0 idle: never issues.
- R1 always-max: level 3 for every zone at the first wake-up, never cancels.
- R2 magnitude rule (doctrine): at each new magnitude, Mw < 7.6 → 0; 7.6–7.8 → 1 for zones with ETA < 3 h; 7.9–8.5 →
  2 within 3 h of ETA and 1 elsewhere; ≥ 8.6 → 3 within 3 h and 2 elsewhere; cancels at ETA + 3 h.
- R3 forecast rule (SIFT-lite): at every wake-up, calls `forecast(use_dart=true)` and sets each zone to the highest
  k with P(Y ≥ θ_k) ≥ α_k (the α-exceedance rule); cancels a zone 3 h after its ETA unless a visible gauge in that
  zone still shows a residual ≥ 0.3 m in the last 60 min.
- R5 operator: PTWC's real products from `operator.json`, scored by the same code.
- Clairvoyant: knows truth; C = 0 by construction (used to check the scorer).

## 9. Runs and logs

An episode log (`runs/<run>/episodes/<event_id>.<tag>.json`) holds the task id, policy or model, every wake-up, every
tool call with its arguments, virtual time and output, every product, the final levels timeline and the score
breakdown. The same log drives the viewer Space's replays.
