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
| ComCat version | `release_utc` (versions with `withheld: true` or `source: "pt"`, PTWC's own, are never released); for pre-2014 events, the NTWC bulletin solutions (below) at their `issued_utc` |
| bulletin | `issued_utc` |
| DART trigger | `trigger_utc` |
| gauge alarm | visibility time (t + latency) of the first sample whose agent-visible residual has \|r\| >= 0.1 m |
| reminder | `set_reminder` time |
| scheduled | 60 min after the previous wake-up |

- Gauge alarm residual: raw - tide_agent - offset, where offset is the mean of raw - tide_agent over origin - 3 h to
  origin using samples visible at the page time (the median over the 24 h before origin if fewer than 30). Only
  samples at or after max(origin, ETA - 30 min) count (the truth window's T_onset; ETA from `travel_times.json`,
  origin if absent), so pre-arrival noise does not raise an alarm. One alarm per gauge.
- A reminder (5 to 240 min, clamped) replaces the 60-min heartbeat until it fires or is replaced; data causes still
  wake the agent sooner. The latest `set_reminder` call wins.
- If a turn's tool time runs past the heartbeat, the heartbeat moves to now + 10 min.
- Merging (`merge_s` = 600): the next wake-up is the earliest pending cause or timer; every cause within 10 min after
  it is merged in and the agent wakes at the last of them. Wake-ups are also at least 10 min apart. With 10 min an
  agent that only ends turns wakes at most 58 times on any event (Kamchatka 2025); with 5 min it was 75.
- Each wake-up digest lists everything released since the previous wake-up (including what was released during the
  previous turn's tool time): new solutions, bulletins (headline), DART triggers, gauge alarms, then the levels in
  effect and the next scheduled wake-up. The scheduled time shown never reveals future data releases.
- Caps: 80 turns and 400 tool calls per episode (the session ends the episode: `turn_cap`, `tool_cap`); the runner
  also ends a model's turn after 40 tool calls in it.

## Visibility

- Gauge sample at t: visible from t + `latency_s`. `get_gauge` returns at most 1-min resolution (whole-minute samples).
- DART sample: visible from its release time (the 4th column written by `dart.py`; t + `latency_s` if absent).
  `get_dart` thins to at least 60 s between samples. The de-tided residual is `dart.residual`: a tide fit on the
  visible pre-origin samples only (it can improve as later pre-event six-hour batches are released).
- ComCat by `release_utc`, bulletins by `issued_utc`.
- Pre-2014 events (2010 Maule, 2011 Tohoku, 2012 Haida Gwaii): ComCat re-released every version in 2014 or later, so
  no version is visible by origin + 24 h. The session then uses `data.bulletin_solutions`: the earthquake parameters
  in NTWC's bulletins, one solution per change, `source: "at-bulletin"`, released at the bulletin's issue time
  (`comcat_source: "ntwc-bulletins"`). The first one is visible at origin + 14.8 min (Maule), 11.6 min (Tohoku) and
  2.9 min (Haida Gwaii).

## Tools

OpenAI function definitions are in `tools.TOOL_SPECS`. Notes:

- The "current source" (`tools.current_source`) is the latest released solution that has a magnitude, with
  location, depth and origin time from the latest released hypocentre (an origin or bulletin solution, not a
  moment-tensor centroid) and strike/dip/rake from the latest released moment tensor. ETAs in `list_zones`, `list_gauges`, `list_darts` come from the engine (`forecast.etas`) on
  the current source, cached per source; if the engine fails they fall back to `travel_times.json` (`eta_basis` says
  which). Before any solution, ETAs are null and `forecast` returns an error.
- `forecast(use_dart)` calls `forecast.forecast(source, zone points, dart_obs, params)`. `dart_obs` is
  `{station: {lat, lon, eta_utc, t_utc, residual_m}}` with the visible residuals recorded at or after each DART's ETA.
  The output gives `median_m` (half-swing, the advisory measure) and `median_crest_m` (crest, the warning measure).
- `issue_product(levels, headline)`: levels is `{zone_id: 0..3}`; any unknown zone, non-integer or out-of-range level,
  empty list or empty headline rejects the whole product. Headlines are stamped `EXERCISE EXERCISE EXERCISE`.
- `get_bulletins` truncates a bulletin's text after 6000 characters with a marker.

## Scoring (contract section 7)

- Minutes t = t_start + 60 i while t < horizon; each stands for [t, t + 60). Levels at minute t are those in effect
  at t (a product counts from its issue time).
- m_zk(t) before T_z is F(L) - F(L - 1) with L = (T_z - t)/60: the time-to-safety density integrated over the minute,
  so a warning in place L minutes before T_z protects exactly F(L) on a minute grid. Lead minutes before the page are
  lost (not charged).
- If Y_zk >= θ_k but T_end is null (inconsistent truth) T_end is taken as the horizon and a note is logged.
- A censored zone scores only thresholds its reading established (Y_zk >= θ_k); unobserved zones are not scored.
- False-alarm zone-hours: zone-minutes with any false-alarm term, / 60.
- `score_products` also returns C_idle (the same grid with every level 0), S_event and the stratum (threat: an
  observed zone with Z >= 1 m; advisory: max H2 0.3-1 m; null). `scoring.skill(rows)` pools S over events, overall and
  per stratum; null events (C_idle = 0) contribute their false-alarm cost only.
- The clairvoyant level is the per-minute cheapest level (ties to the lower); it reaches C = 0 whenever truth is
  monotone in k (k = 3 reached implies k = 2 implies k = 1, with nested T_end).

## References

All run through the same Session and `tools.call_tool`, and are scored and logged by the same code.

- R0 idle; R1 level 3 everywhere at the first wake-up.
- R2: tiers Mw < 7.6 -> 0, [7.6, 7.9) -> 1 within 3 h, [7.9, 8.6) -> 2 within 3 h else 1, >= 8.6 -> 3 within 3 h
  else 2, where "within 3 h" is an ETA (current source) less than 3 h after origin. It re-evaluates at the page and at
  each new solution, cancels each zone at ETA + 3 h, and sets a reminder for the next cancellation.
- R3: `forecast(use_dart=true)` at every wake-up; level = highest k with p_k >= α_k (0.05, 0.005, 0.001). After a
  zone's ETA + 3 h it is cancelled unless one of its gauges shows |residual| >= 0.3 m in the last 60 min (checked with
  `get_gauge`); a cancelled zone is not raised again. Products only list zones whose level changes.
- R5 and the clairvoyant act at times no wake-up reaches (PTWC's real issue times; exact minutes), so they use the
  privileged `Session.schedule_product`, which puts ordinary products (`by: operator` / `clairvoyant`) in the same
  product list. R5 drops zone ids that are not in `zones.json` (logged as notes).

## Episode logs (`runs/<run>/episodes/<event_id>.<tag>.json`)

`schema: tsunamisim-episode/1`: task id, event, policy, model, tag, settings, t_start/horizon/end, end reason, zones,
`turns` (each wake-up with its reasons, released items, digest, every tool call with args, virtual time, cost and
output, and for models the assistant text), `products`, `levels_timeline` (per zone change points), `score`, and for
models `usage` and `error`. Tool outputs over 4 KB become `{"_truncated": "[truncated: N bytes; first K shown]",
"preview": ...}`. No wall-clock fields, so a deterministic policy writes byte-identical logs. `results.jsonl` has one
row per episode (with wall time).

## Drivers

```bash
# references (any of R0 R1 R2 R3 R5 clairvoyant) over a split or a list of events
.venv/bin/python scripts/run_episode.py --policy R3 --split dev --run refs
# a model on an OpenAI-compatible endpoint (key from $TSUNAMI_API_KEY or AWS SSM; never printed)
.venv/bin/python scripts/run_episode.py --model <name> --base-url https://<gateway>/v1 --ssm-param <param> \
    --aws-profile <p> --aws-region us-west-2 --reasoning-effort high --events 2021-03-04-kermadec --run m1 --parallel 4
# re-score a run and print the table per policy/model
.venv/bin/python scripts/score_run.py runs/refs
# a shell-driven agent, one command at a time (nothing before `finish` prints truth or scores)
.venv/bin/python scripts/desk_cli.py start --event 2021-03-04-kermadec --dir /tmp/ep
.venv/bin/python scripts/desk_cli.py tool forecast '{"use_dart": true}' --dir /tmp/ep
.venv/bin/python scripts/desk_cli.py end-turn --dir /tmp/ep
.venv/bin/python scripts/desk_cli.py finish --dir /tmp/ep
```

Model context policy: the system prompt plus the full messages of the last 6 turns; each older turn is reduced to its
wake-up digest and an assistant line listing the products issued in it. A reply with no tool call ends the turn.
API errors are retried with exponential backoff (2^n s, at most 60 s); a failed episode is still logged and scored
with the levels it had set (`error` in the log).

## Test fixture

`tests/fixtures/make_fixture.py` writes a made-up event (`2099-01-01-synthetic`, labelled SYNTHETIC everywhere) to
`tests/fixtures/data/v1`: 3 zones (ZA reaches 1 m, ZB 0.3 m, ZC unobserved), 2 gauges, 1 DART with release times,
ComCat versions (one `pt`, one withheld), 2 bulletins, an operator file, truth and travel times;
`tests/fixtures/stub_forecast.py` is a stub engine with the real signature.
