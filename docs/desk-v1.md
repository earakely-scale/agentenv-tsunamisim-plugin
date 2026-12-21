# The PTWC desk, V1: session, tools, scoring, references, logs

This is how `tsunamisim_core` implements contract sections 5 to 9 (`docs/CONTRACT-v1.md`), with every choice the
contract leaves open written down. Code: `session.py`, `tools.py`, `products.py`, `scoring.py`, `references.py`,
`logs.py`, `prompt.py`, `data.py`, `paths.py`; drivers: `scripts/run_episode.py`, `scripts/desk_cli.py`,
`scripts/score_run.py`.

## Clock

- The agent is paged at origin + 3 min (turn 1). The horizon is origin + 24 h for every event (setting
  `horizon_mode: "fixed"`, the default), so the episode length reveals nothing about the hazard. The diagnostic
  setting `horizon_mode: "truth"` restores the draft rule, min(origin + 24 h, last T_end over observed zones + 2 h),
  at least origin + 6 h (origin + 6 h with no threshold reached, origin + 24 h with no `truth.json`); it leaks truth
  through the episode length and is never used for scored runs. `horizon_source` in the log says which rule applied.
  The session never holds truth (a test checks the pickled session).
- The clock is frozen while the agent works. Tool costs: `get_situation`, `get_earthquake`, `get_bulletins`,
  `get_gauge`, `get_dart` 30 s; `forecast` 120 s; `issue_product` 60 s; `list_zones`, `list_gauges`, `list_darts`,
  `set_reminder`, `end_turn` free. A tool's output is computed at the time of the call, then the clock advances.
  Calls that fail validation cost nothing.
- A product takes effect when it is issued, which is after its 1-min cost (`issued_utc` = the clock after the call).
- Reaching the horizon during a turn ends the episode; later calls return an error.

## Wake-ups

Causes, computed once per session (deterministic):

| cause | time |
|---|---|
| ComCat version | `release_utc` (versions with `withheld: true` or `source: "pt"`, PTWC's own, and `release_suspect` versions are never released); for pre-2014 events, the NTWC bulletin solutions (below) at their `issued_utc` |
| bulletin | `issued_utc` |
| DART trigger | `trigger_utc` + `latency_s` (180 s), when the first event-mode sample is released |
| gauge alarm | visibility time (t + latency) of the first sample whose agent-visible residual has \|r\| >= 0.1 m, and never before the release of the solution its ETA comes from (below) |
| reminder | `set_reminder` time |
| scheduled | 60 min after the previous wake-up |

- Gauge alarm residual: raw - tide_agent - offset, where offset is the mean of raw - tide_agent over origin - 3 h to
  origin using samples visible at the page time (the median over the 24 h before origin if fewer than 30). Only
  samples at or after max(origin, ETA - 30 min) count (the truth window's T_onset), so pre-arrival noise does not
  raise an alarm. One alarm per gauge.
- Alarm ETAs (`Session._alarm_etas`): the engine's `etas` for every gauge with data, at the first released solution
  that has a location and a magnitude, with no mechanism; never `travel_times.json`, which uses the final epicentre.
  An alarm becomes a cause at max(its sample's visibility time, that solution's release time). With no such solution
  the window starts at the origin; if the engine fails it also starts at the origin, but the release bound stays.
- A reminder (5 to 240 min, clamped) replaces the 60-min heartbeat until it fires or is replaced; data causes still
  wake the agent sooner. The latest `set_reminder` call wins.
- If a turn's tool time runs past the heartbeat, the heartbeat moves to now + 10 min.
- Merging (`merge_s` = 600), with no look-ahead (`Session._next_wake`): the next wake-up is max(the earliest pending
  cause or timer, the last wake-up + 10 min); every cause released by then is in that wake-up's reasons and digest. A
  later release never moves a wake-up. An agent that only ends turns has 45 to 79 turns per event (79 on Kamchatka
  2025; 1,003 over the 18 events).
- Each wake-up digest lists everything released since the previous wake-up (including what was released during the
  previous turn's tool time): new solutions, bulletins (headline), DART triggers, gauge alarms, then the levels in
  effect, the turn number against the cap, the tool budget ("tool calls used N of 1000", or "tool budget exhausted
  (1000/1000 calls used, at <time>): only issue_product runs now (end_turn still ends a turn), and the episode ends
  after K more calls of any kind"), and the next scheduled wake-up. The scheduled time shown never reveals future
  data releases. A DART trigger reads "DART <station> entered event mode at <trigger_utc> (announced at
  <announced_utc>, when its first event-mode sample was released)": the trigger time and the wake-up time
  (trigger + 180 s latency); `released.dart_triggers` carries both.
- Caps: 120 turns (`DEFAULTS["max_turns"]`; `turn_cap`); the runner and the AgentEnv server also end a model's turn
  after 40 tool calls in it.
- Tool budget (`DEFAULTS["max_tool_calls"]` 1000, `DEFAULTS["tool_cap_grace"]` 4000; `tools.call_tool`): once the
  1000th call is recorded, `Session.tool_cap_t` is set (logged as `tool_cap_utc`) and that call's output gets a
  `notice`. From then on only `issue_product` and `end_turn` run; every other tool answers "tool budget exhausted
  (1000/1000): only issue_product is available until the episode ends (end_turn still ends the turn); the episode
  ends after K more calls", costs no virtual time, and is recorded and counted. At 5000 calls the session ends the
  episode (`tool_cap`); an `end_turn` that is the 5000th call ends it without a further wake-up. The runner and the
  AgentEnv server end a turn after 40 calls, so a model makes at most 120 x 41 = 4920 calls and never reaches the hard
  stop; it bounds drivers with no per-turn cap. The levels in effect
  then persist to the horizon, as on any end. Before 2026-12-17 (prompt p3) the cap was a hard 400 calls.

## Visibility

- Gauge sample at t: visible from t + `latency_s`. `get_gauge` returns at most 1-min resolution (whole-minute samples).
- DART sample: visible from its release time (the 4th column written by `dart.py`; t + `latency_s` if absent).
  `get_dart` thins to at least 60 s between samples. The de-tided residual is `dart.residual`: a tide fit on the
  visible pre-origin samples only (it can improve as later pre-event six-hour batches are released).
- ComCat by `release_utc`, bulletins by `issued_utc`. A `release_suspect` version (released less than 60 s after its
  own event time, so not a real publication time) is never visible; the one such row is Rat Islands 2026's first NTWC
  origin, whose first visible solution is then USGS's at origin + 11.8 min.
- DART trigger state (`list_darts` `triggered`, `trigger_utc`) shows from `trigger_utc` + `latency_s`.
- Pre-2013 events (2006 Kuril, 2007 Pisco, 2009 Samoa, 2010 Maule, 2011 Tohoku, 2012 Haida Gwaii): ComCat
  re-released every version in 2014 or later, so no version is visible by origin + 24 h. The session then uses
  `data.bulletin_solutions`: the earthquake parameters in NTWC's bulletins, one solution per change, `source:
  "at-bulletin"`, released at the bulletin's issue time (`comcat_source: "ntwc-bulletins"`). The first one is visible
  at origin + 16.8 min (Kuril 2006), 14.1 min (Pisco), 13.8 min (Samoa), 14.8 min (Maule), 11.6 min (Tohoku) and
  2.9 min (Haida Gwaii).

## Tools

OpenAI function definitions are in `tools.TOOL_SPECS`. Notes:

- The "current source" (`tools.current_source`): the magnitude of the released located solution with the most
  reliable magnitude type (rank 3: Mww, Mw, Mwc, Mwb, Mwr; rank 2: Mi, Mwp; rank 1: M; rank 0: anything else, such as
  ml; the latest release of the best rank wins, so a later ml never replaces an Mww); location, depth and origin time
  from the latest released hypocentre, i.e. the latest located solution that is not a `moment-tensor` or
  `finite-fault` product (finite-fault products carry a date-only 00:00:00Z origin time in ComCat); with no
  hypocentre released, the location of the latest moment-tensor centroid (else the event's) and the event's origin
  time, never a moment tensor's or a finite fault's; strike/dip/rake
  from the latest released moment tensor. ETAs in `list_zones`, `list_gauges`, `list_darts` come from the engine
  (`forecast.etas`) on the current source, cached per source; if the engine fails they are empty and `eta_basis` is
  `unavailable (<error type>)`, never `travel_times.json`. Before any solution, ETAs are null and `forecast` returns
  an error.
- `get_gauge` also returns `pre_event_sigma_m`: the standard deviation of the visible residual over the 24 h before
  the origin (pre-origin, already visible samples only; null with fewer than 60), the gauge's noise level.
  `list_gauges` takes optional `zone_id` and `region` (`hawaii` or `intl`) filters.
- `forecast(use_dart)` calls `forecast.forecast(source, zone points, dart_obs, params)`. `dart_obs` is
  `{station: {lat, lon, eta_utc, t_utc, residual_m}}` with the visible residuals recorded at or after each DART's ETA.
  The output gives `median_m` (half-swing, the advisory measure) and `median_crest_m` (crest, the warning measure).
- `issue_product(levels, headline)`: levels is `{zone_id: 0..3}`; any unknown zone, non-integer, non-finite or
  out-of-range level, empty list or empty headline rejects the whole product. Headlines are stamped
  `EXERCISE EXERCISE EXERCISE`.
- Non-finite numbers: `set_reminder` refuses NaN (±Infinity clamp to 240 and 5 min); `get_gauge` and `get_dart`
  refuse a NaN or infinite `minutes`. Refused calls cost nothing.
- `get_bulletins` returns NTWC's bulletins (the data hold no JMA bulletins) and truncates a bulletin's text after 6000
  characters with a marker.

## Scoring (contract section 7)

- Minutes t = t_start + 60 i while t < horizon; each stands for [t, t + 60). Levels at minute t are those in effect
  at t (a product counts from its issue time).
- Costs are in deaths-equivalent (de) from the zone's `M_de` [3] and `A_de_per_hour` [3] in `zones.json` (decision
  D2; `SCORING_VERSION` "v1c-1"): a miss of threshold k costs M_zk m_zk(t) per minute, a false alarm A_zk / 60.
  `score_levels`, `zone_minute_cost` and `clairvoyant_levels` take the zones (or a mapping zone_id -> zone) as
  `costs`; there is no default.
- m_zk(t) before T_z is β [F(L) - F(L - 1)] with L = (T_z - t)/60 and β = 0.5: the time-to-safety density integrated
  over the minute, so a level in place L minutes before T_z avoids exactly β F(L) of the full miss on a minute grid.
  From T_z to T_end(z,k) each scored minute carries (1 - β) / N_post(z,k), N_post the number of those minutes on the
  grid, so a zone never warned pays exactly M_zk. Lead minutes before the page are lost (not charged).
- If Y_zk >= θ_k but T_end is null (inconsistent truth) T_end is taken as the horizon and a note is logged.
- A censored zone scores only thresholds its reading established (Y_zk >= θ_k), and nothing after its gauge was lost
  + 1 h (`t_lost` + 60 min): no miss and no false alarm (since `SCORING_VERSION` "v1a-2"); unobserved zones are not
  scored.
- A threshold whose truth flag `threshold_scored` is false (the truth v1b-1 noise band: |Y_zk − θ_k| < 3 ×
  `qc_hf_sigma`) is not scored for that zone: no miss and no false alarm (`truth_arrays` `noise_ok`; `SCORING_VERSION`
  "v1b-1"). Truth files without the flag score every threshold.
- False-alarm zone-hours: zone-minutes with any false-alarm term, / 60.
- `score_products` also returns C_idle (the same grid with every level 0), S_event and the stratum (threat: an
  observed zone with Z >= 1 m; advisory: max H2 0.3-1 m; null). `scoring.skill(rows)` pools S over events, overall and
  per stratum; null events (C_idle = 0) contribute their false-alarm cost only. The leaderboard
  (`scripts/hub_dataset.py`) adds "Mean S, non-null": the mean of S_event over events with C_idle > 0, each clipped
  at -1, because one event can dominate the pool (under v1c-1 Illapel 2015 holds 68% of the eval idle cost).
- The clairvoyant level is the per-minute cheapest level (ties to the lower); it reaches C = 0 whenever truth is
  monotone in k (k = 3 reached implies k = 2 implies k = 1, with nested T_end).

## References

All run through the same Session and `tools.call_tool`, and are scored and logged by the same code.

- R0 idle; R1 level 3 everywhere at the first wake-up.
- R2: tiers Mw < 7.6 -> 0, [7.6, 7.9) -> 1 within 3 h, [7.9, 8.6) -> 2 within 3 h else 1, >= 8.6 -> 3 within 3 h
  else 2, where "within 3 h" is an ETA (current source) less than 3 h after origin. It re-evaluates at the page and at
  each new solution, cancels each zone at ETA + 3 h, and sets a reminder for the next cancellation.
- R3: `forecast(use_dart=true)` at every wake-up; level = `bayes_level(p, M_de, A_de_per_hour, m)`, the argmin over
  l of sum_{k <= l} (1 - p_k) A_k / 60 + sum_{k > l} p_k M_k m (ties to the lower), evaluated for the minute the
  product takes effect (now + 1 min) with m = `miss_density(t, eta)`: β [F(L) - F(L - 1)] before the forecast's ETA
  and (1 - β) / 180 after it (R3_POST_MIN, its planned hold to ETA + 3 h). Threshold k is covered when
  p_k >= A_k / (A_k + 60 M_k m). It sets a reminder 3 min before the next of ETA - 60, - 30, - 15 and ETA where any
  zone's level changes, and for ETA + 3 h. After a zone's ETA + 3 h it is cancelled unless one of its gauges shows
  |residual| >= 0.3 m in the last 60 min (checked with `get_gauge`); a cancelled zone is not raised again. Products
  only list zones whose level changes.
- R5 and the clairvoyant act at times no wake-up reaches (PTWC's real issue times; exact minutes), so they use the
  privileged `Session.schedule_product`, which puts ordinary products (`by: operator` / `clairvoyant`) in the same
  product list. R5 drops zone ids that are not in `zones.json` (logged as notes).

## Episode logs (`runs/<run>/episodes/<event_id>.<tag>.json`)

`schema: tsunamisim-episode/1`: task id, event, policy, model, tag, settings, t_start/horizon/end, end reason,
`tool_cap_utc` (when the tool budget ran out, or null), zones,
`turns` (each wake-up with its reasons, released items, digest, every tool call with args, virtual time, cost and
output, and for models the assistant text), `products`, `levels_timeline` (per zone change points), `score`, and for
models `usage` and `error`. Tool arguments and outputs over 4 KB each become `{"_truncated": "[truncated: N bytes;
first K shown]", "preview": ...}`. No wall-clock fields, so a deterministic policy writes byte-identical logs.
`results.jsonl` has one row per episode (with wall time).

## Drivers

```bash
# references (any of R0 R1 R2 R3 R5 clairvoyant) over a split or a list of events
.venv/bin/python scripts/run_episode.py --policy R3 --split dev --run refs
# a model on an OpenAI-compatible endpoint (key from $TSUNAMI_API_KEY or AWS SSM; never printed)
.venv/bin/python scripts/run_episode.py --model <name> --base-url https://<gateway>/v1 --ssm-param <param> \
    --aws-profile <p> --aws-region us-west-2 --reasoning-effort high --events 2021-03-04-kermadec --run m1 --parallel 4
# re-score a run and print the table per policy/model
.venv/bin/python scripts/score_run.py runs/refs
# a shell-driven agent, one command at a time (nothing it prints reveals truth or a score)
.venv/bin/python scripts/desk_cli.py start --event 2021-03-04-kermadec --dir /tmp/ep
.venv/bin/python scripts/desk_cli.py tool forecast '{"use_dart": true}' --dir /tmp/ep
.venv/bin/python scripts/desk_cli.py end-turn --dir /tmp/ep
.venv/bin/python scripts/desk_cli.py finish --dir /tmp/ep --score-out /tmp/harness/episode.json
```

Model context policy and harness: see docs/runner.md (system prompt plus the last 6 turns in full; tool outputs older
than 2 turns and over 600 characters replaced by a pointer; older turns reduced to their digest and products;
Anthropic cache marks; retries with backoff; key redaction; resume). A reply with no tool call ends the turn.

Shell driver: `desk_cli.py` never pickles the session. `--dir` holds `state.json` (the event, the run options and the
agent's actions so far), the system prompt and the tool definitions, and every command rebuilds the session by
replaying the actions (deterministic). `finish` needs `--score-out` outside `--dir`, writes the scored log there (and
a `.result.json` row beside it) and prints only `{"finished": true}`. A scored shell run must keep `data/v1` (it holds
`truth.json`) and the script out of the agent's reach, and the harness, not the agent, chooses the event and the
directory (red team W6; the script's docstring).

## Test fixture

`tests/fixtures/make_fixture.py` writes a made-up event (`2099-01-01-synthetic`, labelled SYNTHETIC everywhere) to
`tests/fixtures/data/v1`: 3 zones (ZA reaches 1 m, ZB 0.3 m, ZC unobserved), 2 gauges, 1 DART with release times,
ComCat versions (one `pt`, one withheld), 2 bulletins, an operator file, truth and travel times;
`tests/fixtures/stub_forecast.py` is a stub engine with the real signature.
