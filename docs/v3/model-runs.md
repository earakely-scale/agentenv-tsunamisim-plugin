# Model rounds for release 0.3.0

How the release's model results are produced. Nothing here has been run. The config is `hub/v3/model_rounds.json`, the
script `scripts/v3_model_round.py`, its tests `tests/test_v3_model_round.py`; the runner's budget stop is tested in
`tests/test_runner.py`.

## The design

The release round, approved by the maintainer on 2026-12-30: Claude Opus 5.6 (`anthropic/claude-opus-5-6`) and GPT-6.1
Terra (`gpt-6.1-terra`), reasoning effort high, one run per model and episode, played by `runner-4` (below, "The
context policy").

- **Paired.** Every model plays the same episode, one after the other, before the next episode starts. Stopping early
  therefore still leaves complete pairs. An episode that some model did not finish is in no comparison.
- **$300 in total, as a hard cap, with 15 % held back.** An episode starts only if every model still to play it fits
  at 1.5 times that model's dearest episode so far (before the first: `tokens_seen`, Opus 5.6's dearest audit episode
  and an estimate for Terra; $20.38 and $15.50). A simulated episode's first attempt must fit inside $255; a real
  event and a rerun may use the held-back $45. So simulated episodes are cut before any real event.
- **The watchdog.** Each episode's cost is read after every turn from the tokens the endpoint reports. Within $1.50 of
  the $300 the episode gets SIGTERM: it stops at its next model call and the round ends. Past $40 for one episode it
  gets SIGUSR1, the runner's budget stop: the agent is not called again, the day runs out with the products it issued,
  and the episode is finished and scored as it stood (the log's `harness.budget_stop` says at which turn and model
  call; `docs/runner.md`, Outputs). The budget stop did not change the runner's version (then `runner-3`; the
  coordinator's decision, 2026-12-30): it changes a log only when it fires, and then says so.
- **What the cap cannot see.** An endpoint does not report the tokens of failed requests, and a single turn can cost
  more than the $1.50 margin. Set a spending limit of $300 on the key as well: that is the real guarantee.
- **The ledger.** `runs/rounds/r1/ledger.jsonl` holds one line when an attempt starts (at its reserve) and one when it
  ends (at its cost from the tokens). A crash keeps its reserve as spent. `run` again goes on where it stopped and never
  plays a finished episode twice.

## What an agent has on each track

- **Simulated tasks** (world v3s1, prompt p7-v3s1, presentation v3-present-3, desk v3-desk-6): V2's tools on the
  simulated day (gauges, DARTs, bulletins, the forecast), plus the seismic desk: the seismograms (W and P bands) and
  its tools for P picks, Mwp, a W-phase inversion and predicted arrivals. The awareness probe is asked after play, never
  during it.
- **Real events** (world v1, prompt p5): V1's desk, the same as every earlier release's real-event track. The real
  day's tide gauges and DART buoys at the times their data became available, ComCat's earthquake solutions as they were
  released (PTWC's own withheld), NTWC's bulletins with every sentence reporting a PTWC product taken out, the travel
  times and the forecast tool. **No seismograms and no seismic desk.** PTWC had its own seismic analysis on the day; the
  agent has only the solutions others published. No awareness probe: the prompt says the event is real.

## The context policy (`runner-4`)

The round is played by `runner-4` (adopted 2026-12-31, before any of the round is played). It trims the context when
turn 1, 4, 7, ... starts and appends the turns in between in full (`docs/runner.md`, Context policy); `runner-3`
trimmed it before every turn. A trim gives what it gave before: the system prompt, one summary line per turn older
than the last 6, and the last 6 turns in full except that long tool outputs from before the last 2 turns become a
stub. The prompts' note on the context (older turns or pages are kept only as their wake-up or page message, the
products issued and the last note; long outputs from earlier ones are dropped) stays true, so neither prompt changes
(p7-v3s1, p5).

- **What the model sees.** Every turn is shown at least as fully as under `runner-3`: the same context at turns 1,
  4, 7, ..., and more of the recent turns' outputs at the two turns in between. The output of a product the desk
  accepted is never cleared (`runner-3` would have stubbed one longer than 600 characters; no product output in the
  audit logs is longer than 464). No new wording, and the same session gives the same requests
  (`tests/test_runner_trim.py`).
- **Why.** Under `runner-3` the trim moved by one turn before every turn (one more turn summarised, one more turn's
  long outputs stubbed), so everything after the summaries, the last 6 turns, was written to the prompt cache again
  at every turn: about 2.05M cache-write tokens per audit episode against 5.39M read. Between two trims `runner-4`'s
  prompt only grows, so the cache reads all of it but the new messages.
- **What it saves: a prediction.** The four Opus 5.6 audit episodes on V3 rebuilt offline under each policy, request
  by request from their own tool outputs. Tokens are counted with o200k plus a term for digits, fitted per log;
  fitted on one log, it predicts the other three within 2.4 % in prompt tokens and 4.3 % in cache writes. Means per
  episode at Opus 5.6's prices, without the awareness probe:

  | Trim | Cost | Change | Largest prompt |
  |---|---:|---:|---:|
  | before every turn (`runner-3`) | $12.96 | | 115K |
  | every 2 turns | $10.81 | −17 % | |
  | every 3 turns (`runner-4`) | $10.04 | −23 % | 152K |
  | every 4 turns | $9.92 | −23 % | 168K |
  | every 6 turns | $9.97 | −23 % | |
  | every 8 turns | $10.26 | −21 % | |
  | never (the whole day in full) | $26.45 | +104 % | 1.05M |

  Over other fits and token counts every 3 turns saves 22.2-23.3 % and every 4 turns 22.1-25.3 %. On the real track
  (29 V1-era Opus 5.5 logs rebuilt the same way) every 3 turns saves 21.3 % and every 4 turns 23.6 %. GPT-6.1 Terra
  caches prefixes itself and misses some: a miss share of 0.088 fits its 29 V1-era logs (their cached total within
  0.4 %). With those misses every 3 turns saves about 6 % of Terra's input cost, every 4 turns about 3 %, and every 6
  turns costs 8 % more; its output, about a sixth of its cost, does not change.
- **The bar it misses.** The coordinator's rule of thumb asked a change like this to save at least 25 %. Every 3
  turns saves about 23 %, so it misses the bar. It was adopted anyway (the coordinator's decision, 2026-12-31): it
  takes the 50-task eval set on Opus 5.6 from about $499 to about $387 ("The held-out eval set"), clear of the
  maintainer's $500 limit. Every 3 turns rather than 4: nearly the same saving on Opus, a better one on Terra, and
  less extra history in the prompt (a largest prompt of 152K against 168K).
- **The audit episodes ran on the older policy.** The four audit episodes were played by `runner-2`, which trimmed
  before every turn as `runner-3` did (6 turns kept, 2 in full). Every cost below that comes from them, and the real
  track's from V1-era runs, is a prediction for `runner-4` until the smoke pairs measure it (The smoke check, steps 1
  and 6).

## What it costs

Prices read 2026-12-30, USD per million tokens (input, cached, cache write, output): Claude Opus 5.6 $4 / $0.20 / $5 /
$20 (Anthropic's list); GPT-6.1 Terra $1 / $0.05 / $1.25 / $5 (OpenAI's, requests up to 272k input tokens; its longest
V2 prompt was under 100k). Check them on the day.

| Per episode | Claude Opus 5.6 | GPT-6.1 Terra | Basis |
|---|---:|---:|---|
| Simulated, mean | $13.10 (plan $10.15) | $7.66-9.93 (plan $8.36) | Opus: the 4 audit episodes on V3 (Kuril-Kamchatka, desk-4, with the probe; $12.65-13.59; `runner-2`). Terra: those tokens times the two models' token ratios on V2 (simulated, n 7) or on the real track (n 67), $8.80 in the middle. Plan: times `runner-4`'s predicted saving, 0.775 for Opus and 0.95 for Terra |
| Simulated, 90th percentile | about $21 (`runner-4` about $16) | about $12.6 (about $12.0) | V2's spread for each model (90th percentile 1.60 and 1.27 times the mean) |
| Real eval event, mean (19 events) | $3.05 (plan $3.83) | $2.13 (plan $2.22) | V1-era runs (`claude-v1c*`, `terra-v1c*`, 3 runs each, prompt p5) at today's prices. Plan: times 1.6 for Opus (how 5.6 spends against 5.5 is not measured on this track; Opus 5.6 on V3 spent 1.6-1.8 times Opus 5.5 on V2, desk included) and 1.1 for Terra, then `runner-4`'s predicted saving on the real track, 0.787 for Opus and 0.95 for Terra |
| Real eval event, 90th percentile | $9.69 (max $14.45, Kamchatka 2025) | $4.67 (max $5.93) | the same runs, before the factors |

The 19 eval events cost $57.88 (Opus) and $40.42 (Terra) at the V1-era tokens; with the plan's factors $72.8 and
$42.2 (before the saving: $92.6 and $44.5). The dev smoke event (Haida Gwaii 2012) cost $3.57 and $2.78.

**What fits.** $255 less the real events (the dev smoke event and the 19 eval events, $105 at the V1-era tokens, $121
with the factors) leaves $134: 7 simulated pairs at $18.51 a pair, the smoke's included (5 before the saving), which
is what `plan` expects. The start rule keeps fewer: a pair starts only if both models' reserves (1.5 times each
model's dearest episode so far, any track) fit under $255, and Opus's dearest real event (Kamchatka 2025, about $18
with the factors) makes its reserve about $27, Terra's stays $15.50 (`tokens_seen`). At the plan's costs the round
then stops after 5 simulated pairs, the smoke's and one per other region, the quiet pair the first to go (3 before
the saving); 7 if Opus 5.6 spends like Opus 5.5 on the real track. `tokens_seen` stays the `runner-2` audit
episode's, so the reserves err high until the round has measured its own episodes. The useful size for the
simulated comparison does not fit: a 95 % interval of ±0.10 on the difference of the two models' mean scores needs 15,
27 or 45 main-set pairs (a paired standard deviation of 0.18, as V2's six pairs, 0.25 or 0.33), $330-990 for the
simulated pairs alone and $380-1,140 with the 15 %. The round is not stretched to reach it.

**What the round can say.** On 5 main-set pairs (t, 4 degrees of freedom) a model's mean score is known to ±0.20 (a
standard deviation of 0.16, V2's Opus) to ±0.31 (0.25), and the difference of the two to ±0.22 (0.18) to ±0.41 (0.33);
on 4 pairs ±0.25-0.40 and ±0.29-0.52; on 6 ±0.17-0.26 and ±0.19-0.35; on 7 ±0.15-0.23 and ±0.17-0.31. V2's difference, 0.14, would not be resolved.
The real track is one run per model on 19 events whose cost sits in four of them (below); V1-era runs give the spread
of one run: on PTWC's seven zones Opus 5.5 cost 2.31-2.93 de over three runs and Terra 4.66-5.42, on all 46 zones
pooled eval S 0.48-0.55 and −0.03 to 0.10. Read a difference against that spread, event by event.

## The order of episodes

The order decides what is left when the money runs out. The config's order:

1. **The smoke pairs.** Haida Gwaii 2012 (dev; PTWC warned Hawaii) and the first `m2r3` main-set task. `run --go
   --max-pairs 2` plays these and stops. A smoke pair counts if nothing changes after it; if something does, `exclude`
   takes it out (its cost stays spent).
2. **The 19 eval real events**, in `data/v1/events.json` order. The maintainer reserved them for the comparison with
   PTWC's real warnings (2026-12-30, `docs/v3/PLAN.md`): no prompt or setting is chosen on them.
3. **One main-set task per region**, in this order: `m3pc2`, `m3jt2`, `m3ca2`, `m3al2` (`m2r3`'s is the smoke's).
4. **The quiet pair**: one quiet task (`m2r3`), played by both models. It fits at the V1-era costs, not at the plan's
   factors.
5. **A second pass**, one main-set task per region in the same order, as the budget allows (`plan` expects none of
   it).

So the real events come first after the smoke, then the simulated regions, then the quiet pair.

**Which task a pick takes** (decided 2027-01-02, with the final selection):
- **The held-out seasons** (`m3pc2`, `m3al2`). A pick takes the next tasks of the eval set, in the eval set's list
  order. Those tasks are scored on their eval key (`evalkey-1`), the mean of 8 labels. `run --go` stops before an
  eval-set task whose key is not in its season folder, so none is scored on label A by mistake.
- **The training seasons** (`m2r3`, `m3jt2`, `m3ca2`). A pick takes the next tasks of the set in the season's index
  order (the generator's, fixed before any label), with no stratum filter, so each region's tasks are drawn like a
  sample of its main set. They are scored on label A.
- The episodes are fixed by the selection, the eval set and this order alone, before any model runs.

**The list is fixed before any play.** Once the selection is made, `plan --out <hidden>/round_tasks.json` writes the
task list and prints its SHA-256 (`episodes_sha256`: track, season and episode in play order, never a task's set).
That value goes into the config's `episodes_sha256` and is committed before the smoke. `run --go` refuses any other
list. If money allows more pairs, they come from the same list in its order: nobody picks a task after seeing a
result. The list itself is published with the results.
- **Committed 2027-01-02, before the smoke pairs:**
  `4007a45d4d8bd44036debfff7cc0b78e545148db52705cd33f5f04f898401503`.
- The list has 31 episodes: the dev smoke event, 19 eval real events and 11 simulated tasks (10 main and 1 quiet).
- `plan` on it: `missing: []`, real events fit, and about $251 of the $255 is expected, with 7 of the 11 simulated
  pairs at the config's per-episode costs.

**Only selected tasks.** The round plays tasks of the final task selection (`v3-tasksel-2`, see "The main score"
below) and never a dropped one.
- A pick takes main-set tasks unless it says `"set": "quiet"`. That task is scored in the quiet row only, never in the
  headline.
- **Pinned files.** The config pins the selection's SHA-256 (`selection`) and the eval set's (`eval_set`). `plan` and
  `run` take them with `--selection` and `--eval-set` and refuse other files. They also refuse a simulated pick
  without a selection or on a season it does not hold, and a held-out pick without the eval set.
- **Each task is checked.** Every task drawn must have its pick's set in the selection. An eval-set task listed as
  dropped, or as the other set, stops `plan`, and so would any other task drawn against the rule.
- `plan` prints how many tasks of each kind each model plays (`tasks_per_model`) and the expected cost (`expected`).
  The order of a season comes from the selection's task indices, so `plan` needs no season folder.
- The set never reaches the runner: the command passes none, so the prompt, the desk and the run's logs do not carry
  it. The ledger records the selection's SHA-256, and `run` refuses a ledger started with another selection.

## Failures, fixed before the round

| Class | What | What happens |
|---|---|---|
| The model's (scored) | Every episode that ends at the horizon or at one of the session's caps (turn cap, tool cap) with no error, whatever the agent did: replies with no tool call, refusals, invalid tool arguments, the per-turn cap. The budget stop (`finished: episode cap`). | Kept and scored. Never rerun. |
| Infrastructure (rerun once) | The endpoint fails after the runner's own retries (APIError); the process is interrupted; the runner crashes or writes no result row; a tool answer in the log is an internal error (the tool failed inside the desk; the agent was shown a generic error). A crash with no end line counts here too. | The round stops for a person to look. `run` again plays that model's episode once more as attempt 2, after moving attempt 1's log to `runs/rounds/r1/failed/<episode>.<tag>.a1.json` (with its side file). Its cost stays spent and its ledger lines stay. A second infrastructure failure takes the pair out of every comparison. |
| Void | An infrastructure failure before any token (a wrong key or address). | No cost; the round stops; fix it and run again. |
| Not a result | A finished episode with another prompt version. | The round stops; the pair is out. |
| Round cap | The watchdog stopped an episode near $300. | `stopped: round cap`; the round ends. |

## Before the round

- The joined gate and the brute-force check have passed, every task is labelled, the task selection is made
  (release checklist, step 1), and the coordinator has given the go after the maintainer has seen the plan.
- The picked episodes' season roots and seismic fields are on the laptop (from the transfer bucket), with the desk's
  secret file, ga-wphase's Green's-function database and the interpreter that has ga-wphase.
- The prices in the config are checked against the providers' pages on the day; the key has a $300 spending limit.
- `plan` prints `missing: []`, `expected.real_fits: true` and `episodes_sha256_committed: true`.

## The smoke check

After `run --go --max-pairs 2`, before the rest:

1. `status`: two complete pairs; the ledger's costs against the endpoint's own reported cost (`usage.cost_usd`),
   and the logs' cache reads and writes against `runner-4`'s prediction ("The context policy").
2. `score-logs --season <seasons>/m2r3 --runs runs/m2r3-<tag> --tag <tag> --selection <hidden>/selection_v2.json` for
   both tags: the logs are taken (world v3s1, p7-v3s1, v3-present-3, v3-desk-6, `runner-4`, the side file) with no
   warning, and the task is in the main row.
3. The real track: both runner rows of Haida Gwaii have C and S; `scripts/v3_ptwc_warnings.py --runs runs/refs-v1c
   runs/v3real-<tag> ... --split dev --markdown` gives its row.
4. The dataset and the Space on a scratch copy of `hub/v3/release.json` whose `m2r3` model runs and real track include
   the smoke runs: `hub_seasons.py check-config`, `hub_dataset.py ... --allow-placeholders`, `hub_space.py`; the
   replays match their logs (`hub_space_v2.log_issues` clean) and show nothing hidden.
5. A person reads both models' transcripts of the smoke pairs for the stop rules below.
6. `plan` again: its `expected` block now uses the smoke pairs' measured costs (`basis`) for the 19 events and the
   simulated pairs. That projection goes to the coordinator, and the 19 events start only after the reply.

## Commands

The key stays in its file on the laptop. It is read by `$(cat ...)` inside the one command that calls the models,
set in that command's environment only, and taken by run_episode.py from there (it redacts it from every error). It
is never on a box, in a log, in the ledger or in the repo; the round script only checks that it is set.

```bash
KEY=<key file outside the repo>
SEL="--selection <hidden>/selection_v2.json --eval-set <hidden>/evalsel_r2.json --seasons <seasons>"
DESK="--desk-secret-file <secret> --wphase-gf <prem_ocean_z.h5> --wphase-python <ga-wphase venv>/bin/python"
URL=https://<endpoint>/v1
.venv/bin/python scripts/v3_model_round.py plan $SEL                                     # episodes, costs, what is missing
.venv/bin/python scripts/v3_model_round.py run $SEL --base-url $URL $DESK                 # prints the commands, no model
TSUNAMI_API_KEY="$(cat $KEY)" .venv/bin/python scripts/v3_model_round.py run $SEL --base-url $URL $DESK \
    --go --max-pairs 2                                                                    # the smoke pairs, then check
TSUNAMI_API_KEY="$(cat $KEY)" .venv/bin/python scripts/v3_model_round.py run $SEL --base-url $URL $DESK --go
.venv/bin/python scripts/v3_model_round.py status                                        # spending, pairs, model_runs, real_runs
.venv/bin/python scripts/v3_model_round.py exclude $SEL --episode <id> --reason "<why>"
for S in <each season in status>; do for T in claude-opus-5-6 gpt-6.1-terra; do
  .venv/bin/python scripts/v2_season_report.py score-logs --season <seasons>/$S --runs runs/$S-$T --tag $T \
      --selection <hidden>/selection_v2.json; done; done
.venv/bin/python scripts/v3_ptwc_warnings.py --runs runs/refs-v1c runs/v3real-claude-opus-5-6 runs/v3real-gpt-6.1-terra \
    --out runs/rounds/r1/ptwc_warnings.json --markdown
```

`status` prints the `model_runs` lines for `hub/v3/release.json` (seasons with a complete pair) and the `real_runs` to
add to its real track.

**How the results are shown.** With about five simulated pairs, public pages do not rank the two models on simulated
tasks: they show each task's score for both, each model's mean with its 95 % interval, and say that the sample is too
small to separate them. The real track is shown event by event, beside PTWC's real warnings.

A second round is a copy of the config with another `round` name and later picks; its money is a new decision.

## PTWC's real warnings

The release's human reference: what the Pacific Tsunami Warning Center really issued on the real events (R5, its real
products at their real issue times, `operator.json`), scored like a player. It is named "PTWC's real warnings"; it is
not a human score. There is no human score on simulated tasks and no human player in V3.

**The definition** (fixed 2026-12-30, before the release round). Reading `ptwc-us7-1`, `scripts/v3_ptwc_warnings.py`:

- **Zones:** the seven zones PTWC warns directly, the US states and territories in its area: HI-HILO, HI-KAWAIHAE,
  HI-KAHULUI, HI-HONOLULU, HI-NAWILIWILI, GU-APRA and AS-PAGOPAGO. Elsewhere PTWC's products are advice to national
  centres, which decide for themselves, so R5 scored on all 46 zones overstates its cost.
- **Scoring:** v1c-1 with the current `zones.json` weights and truth, each log's products scored again on those seven
  zones only.
- **Headline:** the 19 eval events. Dev and the showcase are reported apart.
- **Per event**, for R5, each model, R0 (idle) and R3 (the forecast rule): the cost, its misses and its false alarms
  (de), the first warning time (minutes after the origin of the first product that puts one of the seven zones at
  warning or above; the first advisory too) and the highest level issued there.

**State beside it:**

- It is scored in hindsight against the gauges: the truth is what the gauges recorded, which PTWC could not know when
  it warned.
- Kamchatka 2025 is 91 % of the eval idle cost on these zones (5.76 of 6.31 de); Maule 2010 and Kamchatka 2025 are
  97 % of R5's cost.
- PTWC warned with the data and the public-safety policy of the day, and it warns by state or territory, not by
  harbour: one warning for Hawaii covers all five Hawaii zones.
- The cost of a needless warning hour is the evacuation cost of decision D2 (`docs/weights-d2.md`), an estimate; R5's
  cost is nearly all false alarms, so it moves with that estimate.
- The models may remember these events from their training data.
- It covers no simulated task and is not on the 0-1 scale.

**In the Space.** With `real_track.ptwc` in `hub/v3/release.json`, every real-event replay of an event with an R5 log
carries PTWC's levels at the seven zones and the 7-zone numbers above, from the same logs the replays show
(`scripts/hub_space_v2.py`, `ptwc_overlay`). The viewer draws PTWC's level as a thin strip above the player's band
when one of the seven zones is selected, and puts a small table under the score: the player, PTWC's real warnings
and idle, with cost, misses, false alarms, first alert, first warning and highest level. Its note says PTWC had its
own seismic analysis and acted at the time, without hindsight, and that this is a comparison, not a human score
(`tests/test_v3_ptwc_warnings.py`).

**Defined after a look.** The coordinator had looked at the V1-era runs before this definition was written: on the
seven zones, eval cost R5 24.65 de (1.85 misses, 22.80 false alarms), Claude Opus 5.5 2.3-2.9, GPT-6.1 Terra 4.7-5.4,
idle 6.31.

**Recomputed independently.** The script above scores each log's products again with the scorer, rather than summing
the logs' stored `per_zone` costs as the coordinator's check did. On `runs/refs-v1c` and the six V1-era model runs the
two agree to 1e-9 de (the weights have not changed since), eval:

| Player (eval, 19 events) | Cost (de) | Misses | False alarms |
|---|---:|---:|---:|
| R0 (idle) | 6.307 | 6.307 | 0.000 |
| R3 (forecast rule) | 6.075 | 3.502 | 2.574 |
| R5, PTWC's real warnings | 24.649 | 1.847 | 22.802 |
| Claude Opus 5.5, 3 runs | 2.934 / 2.907 / 2.314 | 2.035 / 2.114 / 1.462 | 0.899 / 0.793 / 0.852 |
| GPT-6.1 Terra, 3 runs | 5.415 / 4.661 / 5.031 | 1.067 / 1.159 / 0.979 | 4.347 / 3.502 / 4.052 |

Per event (V1-era; 11 of the 19 events have no level and no cost on these zones from any player: Ecuador 2016, New
Ireland 2016, Loyalty 2021, Mindanao 2023, Sand Point 2025, the Kamchatka foreshock 2025, Davao 2025, Aomori 2025,
Tonga 2026, Sanriku 2026, Rat Islands 2026). Cost in de (misses / false alarms), the first warning in minutes after
the origin, the highest level; the models' three runs as ranges:

| Event | Idle | R3 | R5 | Claude Opus 5.5 | GPT-6.1 Terra |
|---|---:|---|---|---|---|
| Pisco 2007 | 0.004 | 0.004, none | 0.044 (0.004 / 0.040), advisory at 39 | 0.002-0.003, advisory | 0.004-0.006, advisory |
| Samoa 2009 | 0.501 | 0.469, major warning at 74 | 0.268 (0.133 / 0.135), warning at 16 | 0.145-0.168, major warning at 14.5 | 0.177-0.214, major warning at 14-15 |
| Maule 2010 | 0.024 | 2.298, major warning at 776 | 15.196 (0.006 / 15.189), warning at 251 | 0.687-0.805, warning at 790 | 1.231-1.511, warning at 652-745 |
| Illapel 2015 | 0.017 | 0.012, advisory | 0.357 (0.002 / 0.355), advisory at 150 | 0.024-0.039, warning at 926-930 | 0.284-0.349, warning at 904-907 |
| Michoacán 2022 | 0.000 | 0.000, none | 0.000, none | 0.000, none | 0.002-0.006, advisory |
| Kamchatka 2025 | 5.762 | 3.292, major warning at 297 | 8.779 (1.702 / 7.077), warning at 78 | 1.369-2.023, warning at 67-239 | 2.931-3.409, major warning at 38-55 |
| Kamchatka M7.8 2025 | 0.000 | 0.000, none | 0.000, none | 0.000-0.002, none or advisory | 0.007-0.008, advisory |
| Sarangani 2026 | 0.000 | 0.000, none | 0.006 (0.000 / 0.006), advisory at 13 | 0.000, none | 0.000, none |

The release round replaces the model rows with Claude Opus 5.6 and GPT-6.1 Terra, one run each; R0, R3 and R5 stay.

## The held-out eval set (proposed 2026-12-30, before any candidate is looked at)

Maintainer's direction (2026-12-30): a held-out eval set of about 50 tasks, checked far more closely than the rest,
costing at most $500 to run once on one model. This section is the rule and the limits, written and pushed before any
candidate is looked at and before any compute or model spending; a change to it is committed before candidates are
looked at, and none after. No model result is used anywhere in it.

**Disclosure.** Before this was written, one gate play row of `m3al2` (index 1103) was opened to read the rows' field
names; it is a dropped task. It is left out of every pool below.

**The set.** The 19 held-out real earthquakes (the eval split) and 31 simulated tasks of the two held-out regions:
`m3al2` (Aleutians) 14 main-set tasks and 2 quiet ones, `m3pc2` (Peru–Chile) 14 main-set tasks and 1 quiet one. Two
results, side by side and never averaged: the 0-1 score on the simulated part (main-set mean with its interval; the
quiet tasks in their own row), and the real track's cost per event with PTWC's real warnings beside it.

**What it costs.** One run of the 50 tasks on one model at the plan's per-episode costs ("What it costs" above):
Claude Opus 5.6 about $387 (31 × $10.15 + 19 × $3.83; $499 at `runner-2`'s costs), GPT-6.1 Terra about $301 ($317).
These are predictions for `runner-4` until the smoke pairs measure them.

**The pool** of a season: its tasks with index 500–1499 (step 1's joined labels, the gate's sample) in the release
selection (`v3_select_tasks.py`): its main set (R_idle ≥ 0.7) for the main picks, its quiet draw for the quiet picks.
`m3al2` 1103 is excluded. If a season's pool has fewer than 42 main tasks, it extends to the season's other labelled
main tasks in index order.

**The selection rule** (`v3-evalsel-1`), per season, from the hidden truth and the final label only:

- Features of each pool task: the truth's Mw; along-strike position (the epicentre's longitude for `m3al2`, latitude
  for `m3pc2`); hypocentre depth; lead time (minutes from the origin to the earliest arrival T_z over the zones whose
  truth level is advisory or above); reach (the number of such zones); and R_idle. Each feature is split into
  quartiles within the season's main pool: 24 (feature, quartile) cells.
- Order: the pool ranked by SHA-256 of `<seed>|eval|<season>|<episode id>`, lowest first; the seed is fixed and recorded
  (hidden) before the rule is run.
- Main picks, 14 per season, greedily: the next pick is the task that covers the most cells not yet covered (ties: the
  ranking). Once every cell is covered, the next pick is the task farthest from the chosen ones (the largest minimum
  distance over the six features as pool quantiles; ties: the ranking).
- Near-duplicates: a task is skipped if a chosen one has |ΔMw| ≤ 0.1, an epicentre within 50 km and the same set of
  zones at warning or above (at advisory or above when neither has a warning zone).
- Quiet picks: the season's quiet tasks in the release draw's order.
- List order: each season's picks in the order chosen (main, then quiet). The release model round takes its
  held-out-region simulated tasks from this list in that order; its smoke task stays a training task (`m2r3`).

**The checks**, on every simulated pick in list order. A pick that fails any check is replaced by the next task under
the same rule (the greedy step again without it), and each replacement is logged with the check, the numbers and the
reason. If more than a third of the tasks checked in a season fail checks 1–4, the checks stop and go to the
coordinator: the limits or the labels may be wrong, and replacements would skew the set further.

1. **Release and leak checks.** Every check the release build runs on the task passes: the public view and its
   private-key scan, the `files.json` hashes of its gauge, DART (`dartsim-4`) and seismic files, the desk's own
   checks, and the leak tests on what the agent sees. Every zone gauge, DART and seismic record the task lists is
   present and complete; no stand-in data.
2. **The label is stable.** Label B is a second label with a new seed and four times the draws: a new seed for the
   label's own draws (withheld; its hash is below) and four times the draw budgets (`COND_BUDGET`, `M_HIGH`,
   `TAIL_DRAWS` 256 → 1,024), everything else equal. It is not a fully independent label (see "Label B's seed and
   the picks" below for the draws it shares with A). Against B, label A (the release's) must have:
   - R_idle within 5 % of B's;
   - the Bayes action's expected cost within max(15 % of B's, 0.02 × R_idle);
   - the same Bayes level on at least 98 % of the zone-minutes where either label's Bayes level is above none, and
     never two or more levels apart;
   - R3's regret within max(10 % of B's, 0.02 × R_idle);
   - the same set with a margin: a main task has R_idle ≥ 0.75 under both, a quiet task R_idle < 0.65 under both;
   - the truth's row kept at every stage, and both labels complete.
   Basis: under 0.8 the Bayes action's expected cost moved about 10 % per episode between two seeds at the same draw
   budget (`docs/v2/oracle.md`, "Monte Carlo noise of the zone tables"); B at four times the draws has about half
   A's noise, except in the draws it shares with A, which this check cannot see.
3. **Not a near-tie.** For five fixed policies (R2; R3; the Bayes action 10 minutes late; one level lower where it is
   above none; one level higher where it is below a major warning), the 0-1 score under label A and under label B
   differ by at most 0.05.
4. **The references replay end to end.** R0 and R3 played through `run_episode.py --world v3s1` (the desk on, no
   model) and scored by `score-logs` on label A give the play row's R and score to 1e-9 (R0's R is R_idle); the
   Bayes policy's play row has R = 0 and score 1 to 1e-9; no internal error; `log_issues` empty; the Space builds
   both replays with no difference from their logs. A difference here on any task stops the checks (a pipeline
   fault, not a task's).

   **Amended on 2027-01-01, after all 31 picks had failed the wording above.** The wording above is kept as it was.
   Two of its parts were written wrong, and neither describes a property of a task. The checks stopped, and the
   coordinator approved this amendment before any more check results were read.
   - **The Bayes row.** Play rows' R covers every label minute. So the Bayes policy's R equals the cut (the idle
     regret before the session's first page, where every reference holds no product), not 0. The criterion is now
     |R − cut| ≤ 1e-9 and |score − 1| ≤ 1e-9.
   - **Log issues.** `log_issues` and `version_issues` check the versions and the presentation that a model's log
     records. The scripted references call the session's tools directly, so their logs never record them. The
     criterion is now in two parts:
     - Both lists are empty on the probe's log of each of the 31 picks. Check 5 plays the probe through the model
       runner, as a model would be played.
     - R0's and R3's logs show only the known 6 and 5 issues and nothing else: the world, prompt, present, desk
       and harness versions are missing, and no presentation is recorded.

   The rest of check 4 is unchanged.
5. **A read-through of what the agent would see.** A fixed probe script played through the session (every list and
   get tool, and the desk's requests, at minutes 2, 3, 5, 10, 20, 30, 60, 120, 240, 720 and 1,439) gives the
   presented text, read against a written checklist: times and clock consistent; solutions, bulletins, DART
   triggers, gauge and seismic records plausible for the hidden source and consistent with each other (no trigger
   before the wave can arrive, P arrivals in distance order); nothing hidden, no future data, no mention of a
   simulation. It is done by Claude (an AI agent) and recorded as an AI read-through, not human review.

   **Notes added on 2027-01-01, before the probe's full run.**
   - Minute 2 comes before the session's first page, so the probe's first sweep is at minute 3.
   - The probe asks for seismograms from the stations that have data, nearest first, and from one station per pick
     that has none, to check that the message reads naturally.
   - The desk's tools must work. If predicted_arrivals or wphase answers "unavailable" because of the check box's
     setup, the pick fails, because the model round uses these same tools.

   **Notes added on 2027-01-01, after the probe's first full run.** The coordinator approved them before the probe
   ran again.
   - **The last sweep is at minute 1,380.** The probe sweeps at the first page at or after each listed minute. No
     page comes at or after minute 1,439, because the session ends there, so the first run's last sweep never ran.
     The last sweep is now at the first page at or after minute 1,380, or at the session's last page if none comes.
     The probe runs again on the final 31 picks.
   - **Early DART triggers fail the check.** "No trigger before the wave can arrive" is tested on the truth and the
     DART files, not only on what the probe saw. A trigger counts as early when its detection comes before the
     earliest iasp91 P wave from the true hypocentre could reach the buoy. The detection is the trigger time plus
     30 s, because the 15-s burst starts two samples before the detecting one. Two picks failed
     ("Replacements after check 5" below).
   - **These are observations, not failures.**
     - W-phase aborts ("Only N channels with possibly acceptable fits") when it is given a moment tensor's centroid
       and centroid time instead of the hypocentre and origin time. The tool asks for the hypocentre.
     - Moment tensors' centroid times lag the origin by up to several minutes at the largest magnitudes. This is the
       magnitude stream's fitted lag (`docs/v2/realworld.md`).
     - Gauges near a large rupture read its land-level step at the origin, up to 59 s before the shown origin. The
       world's sources are instantaneous, and the tsunami data keep the internal clock (`seismic_likelihood.md`,
       "Clocks").

**What the set is not.** The stability and near-tie checks keep tasks whose labels are clear, so the set is not a
random sample of the main set; its scores are reported as the eval set's, beside the main-set headline, never in
place of it.

### The release selection's seeds, withheld (drawn 2027-01-01, before the selection runs)

- **The rule is as decided.** It is `v3-tasksel-1` ("The order at release" above), run by `scripts/v3_select_tasks.py`
  at `d8d1b00a`, which is the same file as at this commit.
  - The main set is R_idle ≥ 0.7, so tasks where doing nothing scores above 0.3 are dropped.
  - Quiet tasks are added back from the dropped ones, 5 % of the final count.
  - It runs once, after the full gate passes (`seismic_likelihood.md`, "The full gate on all 2,000 episodes per
    season"), with no second seed and no model result.
  - The seasons are given in the order `m2r3`, `m3jt2`, `m3ca2`, `m3al2`, `m3pc2` (the label checks' order). The
    order only breaks ties in the split of the quiet quota between seasons.
- **Two seeds were drawn** at 12:31 UTC on 2027-01-01, from the system's random source (160 bits each). That was
  before any number of the full gate was seen and before the selection ran. The SHA-256 of each seed's decimal
  string:
  - the quiet draw (`--seed`): `43d5e309da211747f88b9a4d3167f74cfeee1572a96c77b6e143485f7cd65819`;
  - the eval-set order (`v3-evalsel-1`, "The held-out eval set" above):
    `cfb515da877dd6c0b90b93242220f3305119bb973e8f4651937a2cbe7347f577`.
- **Both seeds are withheld.** The task lists are public. With the quiet draw's seed, anyone could rank those tasks
  by the draw and pick out the likely quiet ones; the eval-set order's seed would do the same for the eval picks.
  Both seeds are kept in the hidden selection file and in the private bucket. The hashes show they were not changed
  afterwards: a seed shown later can be checked against them.

### Label B's seed and the picks, committed before the checks run (2027-01-01)

- **The picks.** `v3-evalsel-1` ran once, at 13:54 UTC, on the frozen selection, before any check ran. It picked 14
  main and 2 quiet tasks in `m3al2` and 14 main and 1 quiet in `m3pc2`, and covered all 24 feature cells in both
  seasons. The pick file is hidden; its SHA-256 is `e2c6f71b2dab3acb918790b8aa2cb9826e84917363631a46d6cb1ceb979149ad`.
  A replacement runs the rule again without the failed tasks and writes a new file. Each one is logged with the
  check the failed task did not pass.
- **Label B's seed** was drawn at 13:30 UTC from the system's random source (160 bits), before the picks were made.
  The SHA-256 of its decimal string is `193c9704acd296b4f315f19e34c8939c2081a81c9047b9dd54d47d607e3a0323`. It is
  withheld like the other two and kept in the hidden files and the private bucket.
- **The draws B shares with A** (corrected on 2027-01-02; see "Phase 1" below). B's new seed covers only the
  label's own draws, so its conditional draws and tail draws are new. Two kinds of draw come from the catalogue's
  stream instead, which does not depend on the label's seed:
  - every row's packed prior draws, which are the same in both labels;
  - the topped-up prior draws of a row that holds at least 1 % of the posterior (`W_HIGH`). B tops such a row up to
    1,024 draws and A to 256, on the same stream. This first said that B's first 256 minus the packed count are A's.
    They are not: the two labels' top-up draws share their site factors and the first value of each chain, but their
    shifts and the rest of their chains differ, because the stream lays them out by the draw count.

  The result reports how many picks have topped-up rows in each label (the label's `topups` count).
- **Memory first.** Before the full run, label B is made for the heaviest pick alone (the most label-A draws), to
  measure its peak memory and time. The worker count and the finish time follow from that.
- **Throwaway secret.** The replays (check 4) and the probe (check 5) use a desk secret made on the check box for
  these checks only. It is not the release's, and it goes with the box.

### Replacements after check 5 (2027-01-01, committed before any check ran on the replacements)

- **Two picks failed check 5.** Both are `m3al2` main tasks. In each, a DART buoy enters event mode before any wave
  could reach it (the early-trigger note in check 5). The cause is the DART emulator's timing of seismic triggers
  ("Some DART buoys enter event mode before any wave could reach them" in `known-gaps.md`).
- **The screen.** Every pick was screened for early triggers from the truth and the DART files alone. That covered
  all 31 first picks and every candidate replacement, before any other check and before label B.
  - Only the two failed among the first picks.
  - The rule was run again without them, and its next two `m3al2` main tasks failed the same screen.
  - Run again without all four, it gave two tasks that pass.
  - Run with no exclusion, the rule reproduces the first pick file byte for byte.
- **Rejected, by check and reason.** Identities are hidden.

  | Task | Check | Reason |
  |---|---|---|
  | `m3al2` main pick 12 | 5 | 1 of its 13 DART triggers is early |
  | `m3al2` main pick 13 | 5 | 2 of its 26 DART triggers are early |
  | `m3al2` main, first replacement candidate | 5 (screen) | 1 of its 15 DART triggers is early |
  | `m3al2` main, second replacement candidate | 5 (screen) | 1 of its 20 DART triggers is early |

  Over the four tasks, the five early triggers come 9 to 93 s before the earliest P wave, at buoys 1,700 to 6,400 km
  from the epicentre.
- **The final picks.** 29 first picks are kept, and 2 new `m3al2` main tasks take list positions 12 and 14. No other
  pick changed. The hidden pick file's SHA-256 is
  `755474dcfc0f953cd8cccb2db34487a75bd9a88f24d57bdddbc9d42a481180f9`. Both new tasks get all five checks. The quick
  checks and the probe run again on all 31, and label B runs once, on the final 31.
- **The side effect.** The eval set leaves out a fault that 7.4 % of `m3al2` episodes and 2.1 % of `m3pc2` episodes
  have. The main set keeps such tasks.

### The checks on the final 31 (2027-01-01)

- **The quick checks** (check 1, check 4 and check 5's automatic part) ran once on the final picks, 15:39 to 15:52 UTC,
  with the code at `80d94ecd`. A duplicate start had run two copies of the chain for about three minutes. Both were
  stopped, their outputs were deleted, and the chain ran once from clean. All pass.
  - **Leak tests:** 67 passed and 8 skipped. With ObsPy and the agentenv packages installed, 89 passed and 1 was
    skipped: a test that needs M2 season data, which the check box does not hold.
  - **Check 1:** both scratch builds pass. The scans for season, selection and eval seeds, the bucket name and paths
    find nothing, and the exact label scan has no hit. The file check has no failure (1,430 and 1,176 files listed).
    R3 scored from the unpacked seasons equals the published values, with a largest difference of 0.0.
  - **Check 4** (as amended): all 16 and 15 picks pass. The largest differences are 2e-13 in R and 1e-16 in score.
    Every R0 and R3 log shows only the known 6 and 5 issues. The Space builds all 62 replays with no difference from
    their logs.
  - **Check 5, automatic part:** the 31 probe logs have no error, no log or version issue, no plot notice and no
    banned word. P arrivals are in distance order (206 checked), and no timestamp is later than the clock shown. No
    DART trigger comes before the earliest P wave: 391 triggers were seen, and the smallest margin is 24.6 s. Every
    pick's last sweep is at or after minute 1,380 (minutes 1,383 to 1,393).
  - **Observations** (as in the notes above):
    - W-phase answered 164 of 212 calls. 10 calls came too early (minute 30 or before), and 38 aborted, 35 of them on
      a moment tensor's centroid. Two picks never got a solution, as in the first run.
    - 35 of 1,534 gauge alarms came before any tsunami could arrive.
- **The read-through of the two new picks** (by Claude, an AI agent; not human review). Both are `m3al2` main tasks,
  true Mw 8.0 and 8.3.
  - The clock is consistent.
  - The solutions shown are 0 to 42 km from the truth. One task's first solution comes at minute 23.9 and is the US
    one only, with no PTWC-type origin in that episode, as in two kept `m3pc2` tasks. The other's first solution
    comes at minute 7.5.
  - DART triggers all come after the P wave could arrive, by at least 135 s and 58 s.
  - The P picks are 2.2 s late and 5.9 s early against the true P.
  - Magnitudes:
    - the first task: Mwp 8.06 and W-phase 8.1 against a true 8.0;
    - the second: Mwp 8.55, and W-phase 7.9 and then 8.2 against a true 8.3.
  - W-phase answered all 13 calls. No gauge alarm comes before a wave could arrive, and the pages read normally.
  - Nothing hidden and no future data were seen.
- **Label B's memory test**, on the heaviest pick (the most label-A draws, unchanged by the replacements), alone in
  one process:
  - 6,934 s of labelling against label A's 3,863 s: 1.80 times as long for 4.03 times the draws;
  - a peak of 7.57 GiB, of which 4.12 GiB are the inputs, which forked workers share.
- **Label B** ran once on the final 31, 16:12 to 18:40 UTC, all 31 picks at once (16 and 15 workers) on a 32-core,
  256 GiB box. Memory stayed between 20 and 29 % of the RAM, and both seasons finished with no error. Over the 31,
  B took 1.88 times label A's time (40.5 h against 21.6 h).
  - **The same label twice.** The heaviest pick's label from the full run equals the memory test's: all 11 arrays
    are identical, and the metadata differ only in timing fields.
  - **Shared draws.** All 31 picks have topped-up rows in both labels, so every pick shares some draws with A: 29
    have one such row, one has two and one has 19.
- **Checks 2 and 3 fail in both seasons.** The results as written:

  | Season | Picks | Check 2 passed | Check 3 passed | Faults |
  |---|---|---|---|---|
  | `m3pc2` | 15 | 0 | 10 | 0 |
  | `m3al2` | 16 | 0 | 13 | 0 |

  - Check 2, the picks failing each part:

    | Part | `m3pc2` | `m3al2` |
    |---|---|---|
    | The same Bayes level (≥ 98 %, never two apart) | 15 | 15 |
    | R_idle within 5 % | 3 | 7 |
    | The Bayes action's expected cost | 1 | 4 |
    | R3's regret | 2 | 5 |
    | The set with a margin | 0 | 2 |
    | The truth's row; both complete | 0 | 0 |

  - The Bayes levels agree on 85.2 to 96.0 % of the zone-minutes in `m3pc2` and 85.2 to 100 % in `m3al2`. Levels two
    or more apart occur in 10 of 15 and 14 of 16 picks. The level part is the only failure of 11 `m3pc2` picks and 8
    `m3al2` picks. The one pick that passes it, an `m3al2` quiet task with R_idle 0.005, fails on the expected cost.
  - Check 3, the policies whose scores differ by more than 0.05: in `m3pc2` (5 picks fail) the late Bayes action on
    4 picks, and R3, one level lower and one level higher on 1 each; in `m3al2` (3 picks fail) R3 and one level lower
    on 3 each, and the late Bayes action on 1.
  - **The stop.** More than a third of `m3pc2`'s checked tasks failed check 2, so the checks stopped and went to the
    coordinator, as the rule says. `m3al2`'s checks 2 and 3 then ran as written, and their result is recorded the
    same way. No amendment, replacement or relabel has been made; the maintainer decides what follows.
- **Diagnostics made after the failure.** They are read-only, from the outputs above, and are not criteria: they
  change no result.
  - **R_idle, A over B,** by R_idle band (A's):

    | R_idle | Picks | Range | Median | sd of the log |
    |---|---|---|---|---|
    | below 2 | 10 | 0.900 to 1.967 | 1.002 | 0.241 |
    | 2 to 10 | 6 | 0.929 to 1.140 | 1.058 | 0.072 |
    | above 10 | 15 | 0.843 to 1.053 | 1.005 | 0.049 |

  - **Each label's Bayes action scored under the other:**

    | | Mean | Worst | Below 0.95 |
    |---|---|---|---|
    | A's under B, all 31 | 0.956 | 0.535 | 7 |
    | B's under A, all 31 | 0.945 | 0.546 | 9 |
    | A's under B, `m3al2` / `m3pc2` | 0.936 / 0.977 | 0.535 / 0.887 | 5 / 2 |
    | B's under A, `m3al2` / `m3pc2` | 0.934 / 0.956 | 0.546 / 0.764 | 6 / 3 |

  - **Score under A minus score under B,** check 3's policies, all 31:

    | Policy | Mean | sd | Largest |diff| |
    |---|---|---|---|
    | R2 | −0.0003 | 0.0025 | 0.013 |
    | R3 | −0.025 | 0.097 | 0.477 |
    | The Bayes action 10 minutes late | −0.001 | 0.068 | 0.299 |
    | One level lower | −0.023 | 0.095 | 0.456 |
    | One level higher | −0.005 | 0.022 | 0.121 |

    No mean is more than a third of its sd from zero. Within a season, `m3al2`'s late Bayes action scores higher
    under A on 12 of 16 picks (mean +0.021), and `m3pc2`'s one-level-higher policy scores lower under A on 8 of the
    9 picks where it differs (mean −0.010).
  - **What the level disagreements cost.** Over the 31 picks, 14,000 of the 194,604 zone-minutes where either label
    is above none disagree (92.8 % agree). A disagreement's cost c is the extra expected cost of taking the other
    label's level, under whichever label makes it larger, as a share of the pick's R_idle. Agreement when
    disagreements costing at most c are counted as agreeing:

    | c at most | 0 | 1e-7 | 1e-6 | 1e-5 | 1e-4 | 1e-3 | 1e-2 | 3e-2 | 1e-1 |
    |---|---|---|---|---|---|---|---|---|---|
    | Agreement | 92.81 % | 94.62 % | 96.17 % | 97.88 % | 99.11 % | 99.76 % | 99.98 % | 99.99 % | 100 % |

    Quantiles of c over the disagreements: median 1.4e-6, 75 % 1.5e-5, 90 % 1.6e-4, 99 % 3.5e-3, 99.9 % 0.036, and
    the largest 0.060. The disagreements above 1e-3 hold 82 % of their total cost, and those above 1e-2 hold 40 %.
    Summed over a pick, the cost reaches 1.10 times R_idle, on the pick whose R_idle is 0.97 under A and 0.49 under B.
  - **Monte Carlo noise.** The labels store the Monte Carlo standard error of p, but none for the cost tables. Over
    2.02 million cells, z = (p_A − p_B) / √(se_A² + se_B²) has sd 0.90, which is below 1 as the shared draws would
    make it. 0.62 % of the cells are beyond 3 (0.27 % for a normal), 2.4e-5 are beyond 5, and the largest is 5.8. So
    p's differences look like sampling noise, with somewhat heavy tails. The cost tables set R_idle, the Bayes action
    and the levels, and they store no standard error, so these outputs cannot tell their differences from a fault.
    The clearest case is a pick with R_idle 33.5 under A and 39.8 under B. The other 14 picks with R_idle above 10 are
    within 5.3 %.
  - **The kept tasks.** All 3,780 use labels of A's size. Those with low R_idle, and label A's oracle hours:

    | Season | Kept | R_idle below 2 | Hours | R_idle below 5 | Hours |
    |---|---|---|---|---|---|
    | `m2r3` | 833 | 228 | 107.9 | 368 | 182.3 |
    | `m3jt2` | 1,119 | 230 | 92.2 | 449 | 188.7 |
    | `m3ca2` | 321 | 86 | 44.9 | 133 | 72.5 |
    | `m3al2` | 361 | 96 | 60.1 | 156 | 103.3 |
    | `m3pc2` | 1,146 | 292 | 134.9 | 461 | 218.6 |
    | All | 3,780 | 932 | 440.0 | 1,567 | 765.5 |

    The quiet tasks (189) are all below 2. On the 28 main picks, by R_idle band:

    | R_idle | Picks | Cross-label Bayes score, mean | Worst | Check 3's mean |A − B| | Largest |
    |---|---|---|---|---|---|
    | below 2 | 7 | 0.852 | 0.535 | 0.083 | 0.477 |
    | 2 to 5 | 4 | 0.942 | 0.871 | 0.013 | 0.060 |
    | 5 to 10 | 2 | 0.974 | 0.968 | 0.013 | 0.072 |
    | above 10 | 15 | 0.988 | 0.948 | 0.007 | 0.121 |

    Most of an A − B difference is A's, because B has about a quarter of A's variance in the draws they do not share.
    On these few picks, a label of A's size likely moves a task's score by several hundredths below R_idle 2, by much
    more on some tasks, and by about a hundredth above 5.
- **Cost:** about $13.20 of the step's $20. The box ran on demand from 12:28 to 18:54 UTC: 3.7 h with 32 cores and
  64 GiB ($6.09), then 2.7 h resized to 256 GiB ($6.59), and its disk ($0.52). It is stopped, not terminated; the
  kept disk costs about $1.94 a day.

### Phase 1: noise or a fault (written on 2027-01-01, after label B's failure, before any phase-1 run)

The maintainer decided to fix the answer keys after label B's failure, in three phases. The failed checks stay on
record as written above. Phase 1 asks whether the A − B differences are Monte Carlo noise or a fault. Phases 2 and 3
start only after the coordinator has read phase 1's result.

**What the code shows** (label code `d8d1b00a`, read before any phase-1 run):
- **A correction: the top-up draws are correlated, not shared.** "Label B's seed and the picks" above says B's first
  256 minus the packed count top-up draws are A's. They are not. `zoneint.prior_series` draws the site factors
  first, then the shifts from the same stream, and lays each block chain out minute by minute across all the draws.
  So with 992 top-up draws instead of 224, B's first 224 draws have A's site factors and the same first value of
  each chain, but different shifts and different chains after that. A label at B's budgets on the same top-up streams
  would share all of B's top-up draws exactly: the same count on the same stream. The packed draws (32 per row and
  zone) are the catalogue's and are exactly shared by every label.
- **No other difference between A and B** was found in the label path, besides the seed and the budgets:
  - the same code (`d8d1b00a`, 178 files, checked on the box);
  - the same inputs (checked against `season.json` as the label does);
  - none of the 31 label-A tables is a refined one;
  - the tail sample and the conditional draws are seeded from the episode seed, which is new in B;
  - the row cap (256 rows per zone) and the smallest conditional set (16 draws) are the same in both.
- **Two effects make a label's numbers depend on its draw count, even with correct code.**
  - R_idle is the idle expected cost minus the sum over zone-minutes of the smallest level's expected cost. Noise
    pulls that minimum down, so it pushes R_idle up, and more so with fewer draws.
  - Self-normalised importance weights have a bias of order one over the draws.
  - The expected cost of a fixed policy (idle, or a fixed level matrix) is linear in the tables and carries only the
    second effect.
- **The labels store a Monte Carlo standard error for p only**, not for the cost tables.

**The runs.**
- **Picks:** the two largest cases from the diagnostics: the `m3pc2` main pick with R_idle 33.5 under A and 39.8
  under B, and the `m3al2` main pick with 0.97 and 0.49. Label A took 3,263 s and 2,020 s on them, and B 6,164 s and
  4,183 s.
- **Arms:** each run is a relabel with a new episode seed (conditional and tail draws).
  - Arm F keeps the top-up draws on the catalogue's streams, as A and B do.
  - Arm V also moves the top-up draws to a stream of their own.
  - The packed draws are the catalogue's in every run.
- **Budgets:** A's (256) or B's (1,024); everything else as the label.

  | Pick | V at A's | F at A's | V at B's | F at B's |
  |---|---|---|---|---|
  | `m3pc2` | 9 | 7 | 0 | 0 |
  | `m3al2` | 8 | 6 | 5 | 4 |

  An `m3pc2` run at B's budgets takes about 6,200 s, which does not fit in phase 1's budget of about $5.
- **Seeds:** every run's seeds are derived from one phase-1 seed, drawn at 23:15 UTC from the system's random source
  (160 bits) and withheld like the others. The SHA-256 of its decimal string is
  `216ad20db8d643059cb6f07f47d5a2c5fbd678be9f124804e84ee56575f8c6ac`.
- **Code:** the runs use a diagnostic wrapper, kept out of the repository, that sets the seeds and budgets and calls
  the label code unchanged.
- **Box:** the 32-core, 256 GiB box, with 16 workers per pick, in one wave of about 75 minutes.

**How the result is read** (fixed now). Three primary quantities per run, over the scored minutes:
- R_idle;
- the idle expected cost;
- the expected cost of A's Bayes levels, a fixed level matrix.

Other quantities are reported without being judged: the Bayes action's expected cost, the expected cost of B's Bayes
levels, R3's expected cost and regret, check 3's five scores, level agreement with A and B, and the top-up counts.
For a set of n runs with mean m and sd s, the 99 % prediction interval is m ± t(0.995, n − 1) · s · √(1 + 1/n).

1. **A and B sit inside the seed-to-seed spread.**
   - A is inside the prediction interval of the V runs at A's budgets, and of the F runs at A's budgets.
   - For `m3al2`, B is inside the intervals of the V and the F runs at B's budgets.
   - For `m3pc2`, which has no run at B's budgets, B is inside m ± t(0.995, n − 1) · s · √(1/4 + 1/n) from the V
     runs at A's budgets. This takes B's sd as half the sd at A's budgets.
2. **The spread shrinks about 2x at 4x the draws** (`m3al2`). The 99 % interval of s(V at A's) / s(V at B's), from
   the F distribution, contains 2.
3. **No shift between the budgets** (`m3al2`).
   - For the idle expected cost and the expected cost of A's Bayes levels, the 99 % Welch interval of m(V at A's)
     − m(V at B's) contains 0.
   - R_idle's shift is reported with its interval. A positive shift is expected from the first effect above, so
     only a negative one beyond its interval counts.
4. **Reported, not judged:**
   - s(F) / s(V) at each budget, the share of the spread that is not from the top-up draws;
   - |A − B| against √(s²(V at A's) + s²(V at B's)).

**Verdict.** The differences are read as sampling noise only if every reading in 1–3 passes for both picks.
Anything else is reported as "a fault, or can't tell", and the work stops for the coordinator. These are 27
readings at 99 %, so pure noise fails at least one of them roughly one time in four. A lone marginal failure is
therefore reported as "can't tell", not as a fault.

**What this cannot see.** No relabel measures the noise of the packed draws, because every label shares them.

### Phase 1's result (2027-01-02)

- **The runs.** All 39 relabels ran from 23:18 to 00:27 UTC with no error, each with a new seed, each with one
  topped-up row, as A and B have.
  - Each took 3,000 to 3,060 s on `m3pc2` at A's budgets. On `m3al2` they took 1,860 to 2,160 s at A's budgets and
    4,030 to 4,070 s at B's.
  - The largest process used 5.6 GiB, and the box kept at least 184 GiB free.
  - A's and B's values, recomputed by the reader, equal checks 2 and 3's exactly.
- **Verdict as fixed: sampling noise.** All 27 readings pass. A and B are ordinary draws of their labels: their
  differences are the size of the labels' own noise.

  | Pick, quantity | A | B | V at A's | F at A's | V at B's | F at B's |
  |---|---|---|---|---|---|---|
  | `m3pc2` R_idle | 33.54 | 39.78 | 37.56 ± 3.90 | 39.40 ± 3.11 | | |
  | `m3pc2` idle expected cost | 40.93 | 47.57 | 45.18 ± 3.92 | 46.95 ± 3.22 | | |
  | `m3pc2` expected cost of A's Bayes levels | 7.39 | 8.71 | 8.29 ± 0.64 | 8.13 ± 0.55 | | |
  | `m3al2` R_idle | 0.971 | 0.494 | 0.619 ± 0.169 | 0.653 ± 0.256 | 0.544 ± 0.085 | 0.707 ± 0.280 |
  | `m3al2` idle expected cost | 6.88 | 5.77 | 6.06 ± 0.59 | 6.11 ± 0.69 | 5.95 ± 0.54 | 6.33 ± 0.86 |
  | `m3al2` expected cost of A's Bayes levels | 5.91 | 5.74 | 5.86 ± 0.28 | 5.78 ± 0.27 | 5.77 ± 0.28 | 5.86 ± 0.35 |

  Mean ± sd over the runs: `m3pc2` V 9 and F 7 at A's budgets; `m3al2` V 8, F 6, V 5 and F 4.
  - **Reading 1:** the largest distance is A's R_idle on `m3al2`, 2.09 sd above the V runs at A's budgets, inside
    its interval. On `m3pc2`, A is 1.0 to 1.9 sd below the runs, and B 0.6 to 0.7 sd above.
  - **Reading 2** (`m3al2`): s(V at A's) / s(V at B's) is 1.98 for R_idle, 1.09 for the idle expected cost and 1.01
    for the expected cost of A's Bayes levels. All three 99 % intervals contain both 1 and 2, so the test cannot tell
    them apart.
  - **Reading 3** (`m3al2`): the mean at A's budgets minus the mean at B's is +0.076 for R_idle, +0.10 for the idle
    expected cost and +0.09 for the expected cost of A's Bayes levels, all inside their 99 % intervals.
- **What the verdict does not settle.** These points are reported, not judged, and the runs are few.
  - **The labels are noisy at A's budgets, not only at low R_idle.** R_idle's sd from seed to seed is 10 % of its
    value on the `m3pc2` pick (R_idle near 38) and 27 % on the `m3al2` pick (near 0.6).
  - **4x the draws did not shrink every spread.** On `m3al2` it halved R_idle's spread but left the two expected
    costs' spreads about the same. One code feature could keep part of the noise from shrinking: a conditional set
    has at most 8 strata of the site factor, whatever its draw count (`K_st = min(8, M // 8)`). This is not tested.
  - **Fixing the top-up draws made `m3al2` noisier.** On the `m3al2` pick, the runs on the catalogue's top-up
    streams (as A and B) spread more than the runs with their own top-up draws: 1.5 times as much for R_idle at A's
    budgets, and 3.3 times at B's. At B's budgets their spread was no smaller than at A's. On `m3pc2` they spread a
    little less (0.8 times). A particular set of top-up draws can leave a label noisier than average. With 4 to 6
    runs an arm, this cannot be told from chance.
  - **Check 3's scores vary** from seed to seed (the V runs), with sd:

    | Policy | `m3pc2`, A's budgets | `m3al2`, A's budgets | `m3al2`, B's budgets |
    |---|---|---|---|
    | R3 | 0.009 | 0.17 | 0.09 |
    | The Bayes action 10 minutes late | 0.017 | 0.14 | 0.21 |
    | One level lower | 0.018 | 0.17 | 0.09 |
    | One level higher | 0.067 | 0 | 0 |

- **For phase 2's planning** (computed after the reading). Pairs of relabels in the same arm and budget were scored
  on phase 2's parts:

  | Pick and runs | Pairs | Each label's Bayes action ≥ 0.95 under the other | All five scores within 0.05 |
  |---|---|---|---|
  | `m3pc2`, V at A's budgets | 72 | 100 % | 36 % (one level higher differs by up to 0.19) |
  | `m3al2`, V at A's budgets | 56 | 9 % | 5 % |
  | `m3al2`, V at B's budgets | 20 | 20 % | 20 % |

- **Cost:** the box ran on demand from 23:15 to 00:29 UTC ($3.02), and its disk is kept ($0.08 an hour). The eval
  checks have used about $16.70 of $35 so far: step 4's $13.21, the disk's hours while stopped, and phase 1. The box
  is stopped, and its timer stops it again 300 minutes after any start.

### Exploratory: averaging labels, and an R_idle cutoff (2027-01-02)

Exploratory numbers for choosing the next plan. Nothing here is a rule or a check, and nothing was run on a box. They
come from labels that already existed: phase 1's 39 relabels, A and B for the 31 picks, and the release selection's
R_idle for every task. The values recomputed on a laptop equal the reader's and checks 2 and 3's exactly. R3 is left
out of the averaging because its levels need the episode's data.

- **How to average.** Take the mean of the labels' stored tables, then compute R_idle, the Bayes levels and the
  scores from that mean.
  - Each stored table is already normalised. Every label also has the same row posterior: it is deterministic, and
    `ess` is identical in all 39 runs. The expected costs are linear in the tables, so the mean of the tables gives
    the mean of the expected costs (checked to 2e-16).
  - Averaging R_idle values, levels or scores instead is wrong: R_idle takes a minimum, so each label's R_idle is
    biased up.
  - Pooling the weighted sums inside conditional sets is not possible from the stored tables. It would only change
    the self-normalisation bias (order 1/M, the same in every label) and the clipping to [0, 1]. Neither shrinks with
    more labels.
- **Averaging K labels with their own top-up draws (V).** sd_K is estimated as half the mean squared difference over
  every pair of disjoint K-run groups. With K = 4 there are only two groups per split, so those sds are rough.

  | sd, V at A's budgets | `m3pc2` K = 1 | K = 2 | K = 4 | `m3al2` K = 1 | K = 2 | K = 4 | `m3al2` V at B's, K = 1 |
  |---|---|---|---|---|---|---|---|
  | R_idle | 3.90 | 2.76 | 1.96 | 0.169 | 0.081 | 0.035 | 0.085 |
  | The Bayes action 10 minutes late | 0.017 | 0.011 | 0.008 | 0.136 | 0.152 | 0.126 | 0.206 |
  | One level lower | 0.018 | 0.012 | 0.009 | 0.171 | 0.080 | 0.031 | 0.088 |
  | One level higher | 0.067 | 0.047 | 0.032 | 0 | 0 | 0 | 0 |
  | A's Bayes levels | 0.013 | 0.009 | 0.006 | 0.227 | 0.237 | 0.193 | 0.333 |
  | B's Bayes levels | 0.003 | 0.003 | 0.002 | 0.198 | 0.088 | 0.025 | 0.089 |

  - **On `m3pc2` (R_idle near 37), every sd shrinks as 1/sqrt(K).** At K = 4 the ratios to K = 1 are 0.46 to 0.51,
    with a jackknife se of 0.01 to 0.10.
  - **On `m3al2` (R_idle near 0.5, so the score's denominator is 1), it depends on the quantity.** R_idle, one level
    lower and B's levels shrink faster than 1/sqrt(K). The late policy and A's levels barely shrink: at K = 2 their
    ratios are 1.12 ± 0.36 and 1.04 ± 0.13.
    - Their regret sits in one zone. It is 0.06 de or less in some runs and 0.24 to 0.76 de in others, depending
      on whether that run drew a rare costly outcome there.
    - With four labels, the mean still sits near that zone's decision threshold.
  - **Four labels at A's budgets beat one at B's on `m3al2`**, for the same number of draws. The 8-strata cap limits
    a single 4x label but not an average.
  - **Runs on the catalogue's top-up streams (F) shrink as well.** At K = 2, R_idle's ratio is 0.70 on `m3pc2` and
    0.50 on `m3al2`. F has too few runs for K = 4.
- **Bias against the grand mean** (every V run, those at B's budgets counted 4 times: 9 A-size labels for `m3pc2`, 28
  for `m3al2`).
  - R_idle's bias is +0.26, +0.14 and +0.05 on `m3pc2` at K = 1, 2 and 4. On `m3al2` it is +0.14, +0.03 and −0.01,
    against a grand-mean R_idle of 0.48.
  - On `m3al2`, scores from one label are about 0.14 too low, and from two labels 0.02 to 0.04 too low. On `m3pc2`
    the bias is under 0.01.
  - The `m3al2` pick's label A put it in the main set (R_idle 0.97). By the grand mean, its R_idle is 0.48, under
    the 0.7 line.
- **Score noise against R_idle** (the 28 main picks' A and B, four of check 3's policies; R2's largest difference is
  0.013). The sd of one label is the RMS difference over sqrt(2), or over sqrt(1.25) if B's variance were a quarter
  of A's. Cross is one label's Bayes action scored under the other.

  | A's R_idle | Picks | sd of one label | 90th percentile of the difference | Largest difference | Cross, mean | Cross, lowest |
  |---|---|---|---|---|---|---|
  | 0.7 to 2 | 7 | 0.11 to 0.14 | 0.28 | 0.48 | 0.85 | 0.535 |
  | 2 to 3 | 1 | 0.018 to 0.023 | 0.038 | 0.043 | 0.89 | 0.871 |
  | 3 to 5 | 3 | 0.015 to 0.019 | 0.033 | 0.060 | 0.96 | 0.936 |
  | 5 to 10 | 2 | 0.019 to 0.024 | 0.035 | 0.072 | 0.97 | 0.968 |
  | 10 or more | 15 | 0.013 to 0.016 | 0.016 | 0.121 | 0.99 | 0.948 |

  - **The evidence between 2 and 10 is thin: 6 picks.** Phase 1's two picks are among the 31, and they were the
    ones whose checks failed worst.
  - Measured in de, the noise is roughly flat from 0.7 to 10. The cross shortfall times R_idle has a median of
    0.10 below 2 and 0.19 from 2 to 10, so the cross shortfall near R_idle x is about 0.19 / x.
  - On that model, the share of kept main tasks whose cross shortfall is over 0.05 is 33 % with the current set,
    15 % with a cutoff of 2, 6 % with 3 and 0 with 5. Above 10, the measured mean shortfall is 0.012.
- **Quiet tasks** score on a denominator of 1, so their noise is in absolute score.
  - 56 % of the 189 quiet tasks have R_idle below 0.05. The one such pick scored identically under A and B.
  - The two picks with R_idle near 0.55 differed by up to 0.059 (one label's sd about 0.02). Their cross was 0.97
    to 1.00.
  - The `m3al2` pick is a main task by A, but its grand-mean R_idle is 0.48. On it, one label's sd was 0.14 to 0.23
    for three of the policies.
- **Tasks kept for each cutoff on main tasks' R_idle.** Each entry gives the main tasks, then the quiet tasks if the
  5 % share is redrawn. Today's quiet counts are 42, 56, 16, 18 and 57 (189).

  | Cutoff | `m2r3` | `m3jt2` | `m3ca2` | `m3al2` | `m3pc2` | Main | Quiet at 5 % |
  |---|---|---|---|---|---|---|---|
  | 0.7 (now) | 791 + 42 | 1,063 + 56 | 305 + 16 | 343 + 18 | 1,089 + 57 | 3,591 | 189 |
  | 2 | 605 + 32 | 889 + 47 | 235 + 12 | 265 + 14 | 854 + 45 | 2,848 | 150 |
  | 3 | 545 + 29 | 800 + 42 | 211 + 11 | 241 + 13 | 780 + 41 | 2,577 | 136 |
  | 5 | 465 + 24 | 670 + 35 | 188 + 10 | 205 + 11 | 685 + 36 | 2,213 | 116 |

- **The eval set.** Of the 31 picks, the main picks with A's R_idle under the cutoff would leave: 7 with a cutoff
  of 2 (3 on `m3pc2`, 4 on `m3al2`), 8 with 3, and 11 with 5. The 3 quiet picks stay.
  - **A key from two halves of four own-top-up labels.** On phase 1's runs, pairs of disjoint four-run means passed
    these limits: each of check 3's Bayes-based scores within t, each half's Bayes action at least x under the
    other.

    | Pick (V at A's budgets, K = 4) | Pairs | t = 0.05, x = 0.95 | t = 0.08, x = 0.93 | t = 0.10, x = 0.90 |
    |---|---|---|---|---|
    | `m3pc2` | 315 | 72 % | 92 % | 97 % |
    | `m3al2` | 35 | 14 % | 34 % | 51 % |

    - On `m3pc2`, the failures are all one level higher. Without it, the 90th percentile of the largest difference
      is 0.022.
    - The `m3pc2` pick has the largest difference (0.12) of the 15 picks above 10.
  - **Cost.** Eight new labels for each pick left is about 141, 136 or 121 CPU-hours with a cutoff of 2, 3 or 5.
    On the stopped box, on demand with 31 workers, that is 5 to 6 hours and $12 to $14. Its disk and zone inputs
    are ready for both seasons. The longest single label is 1.1 hours.
- **Averaging four new labels over the 932 tasks below 2** (743 main, 189 quiet) instead of dropping them.
  - **Compute.** 4 × 440 = 1,760 CPU-hours, about 57 box-hours at 31 workers. On spot, that is about $48 to $52 on
    r7a.8xlarge or $38 to $44 on m7a.8xlarge; on demand it is about $139.
  - **Setup.** Zone inputs for `m2r3`, `m3jt2` and `m3ca2`, not yet built on this code, and about 34 GB of season
    data per box.
  - **Other work.** A label option for own top-up draws, and a redone selection and keys for the tasks that move.
  - **What it would not settle.** Many of those tasks would fall under 0.7 with the better key. On the one
    low-R_idle pick measured, four labels did not steady every policy's score.

### The cut at R_idle 3, and an eval key from eight labels (rule written 2027-01-02, before any run)

The maintainer approved this plan on 2027-01-02 (UTC). It replaces phases 2 and 3, and the relabel of the 932 tasks
below 2 is cancelled. The eval checks may spend $45 in all; about $17.10 of it was spent by 05:00 UTC. This section
is written and pushed before the cut is applied, before any replacement is picked and before any new label runs.

**The main set: `v3-tasksel-2`.**
- It is `v3-tasksel-1`'s frozen selection with one more rule: a main task stays only if its R_idle under label A,
  as the first selection recorded it, is at least 3. Tasks from 0.7 to 3 leave the main set.
- All 189 quiet tasks stay, as drawn. There is no new draw and nothing is added back. Seasons and splits are
  unchanged: `m2r3`, `m3jt2` and `m3ca2` are training seasons, and `m3al2` and `m3pc2` are held out.
- The expected counts are 2,577 main + 189 quiet = 2,766: training 1,556 + 114, held out 1,021 + 75. The quiet
  share becomes 6.8 %. Any other count stops the work.
- **When.** The cutoff was added after label noise was measured (phase 1, and the exploratory numbers above) and
  before any model played a task. Above an R_idle of 3, one label's score sd was about 0.02 or less, and one
  label's Bayes action scored at least 0.96 on average under the other.
- The first selection's file is kept unchanged. The new file names it by version and SHA-256, and states the rule.
  `scripts/v3_select_tasks.py --cut` writes it.
- These are reported again on the final set, from existing data: the calibration tables, the simple policies'
  scores, the threat mix and the early DART trigger counts.

**The eval set's picks under the cut.** The eval set stays at 31 simulated and 19 real tasks.
- 8 main picks have label A's R_idle under 3: 3 in `m3pc2` and 5 in `m3al2`. They leave the list. The other 20 main
  picks and the 3 quiet picks stay where they are.
- **Replacements, in list order.** Each empty position is filled by the greedy step of `v3-evalsel-1`, with
  every task then in the list counted as chosen: the 23 kept picks and the replacements made so far.
  - The step takes the task covering the most cells not yet covered, ties broken by the ranking. When no candidate
    covers a new cell, it takes the task farthest from the chosen ones, ties broken by the ranking.
  - Near-duplicates of a chosen task are skipped.
  - The pool, features, quartile cuts and ranking are the first run's.
  - Candidates are the pool's main tasks with label A's R_idle of at least 3. `m3al2` 1103, the four early-trigger
    rejects and the eight removed picks are excluded.
- **The screen comes first.** Each new pick is screened for early DART triggers, from the truth and the DART files
  alone, before anything else. A pick that fails is excluded and the step runs again from the first empty position.
- **Then the quick checks.** The new picks get check 1, check 4 and check 5's automatic part before any label time
  is spent. A failure is excluded, and the step runs again, as after the screen. Check 5's read-through runs on the
  new picks' probe logs before the keys are read. The key's check below replaces checks 2 and 3.
- Each rejected task is logged with the check and the reason. Identities stay hidden. Only the pick file's SHA-256
  is committed.

**The key: `evalkey-1`.** Each of the 31 simulated picks gets 8 new labels, numbered 0 to 7.
- **Budgets and code.** Each label is made at label A's budgets (`COND_BUDGET`, `M_HIGH`, `TAIL_DRAWS` 256), by label
  code that is unchanged. The label modules are byte-identical to `d8d1b00a`'s, and the box checks them by hash.
- **Each label's own seed.** The zone engine's episode seed is `seed_of("oracle-int-evalkey-1", season, c_j, index)`,
  where `c_j = seed_of("evalkey-1-label", S, season, index, j)`.
- **Each label's own top-up streams.** The top-up draws (`prior_rng` with extra ≥ 1) move to streams of their own,
  `SeedSequence([PRIOR_SEED_TAG, catalogue seed, row, zone, extra, t_j])`, where
  `t_j = seed_of("evalkey-1-topup", S, season, index, j)`.
  - The packed draws (extra 0) stay the catalogue's in every label.
  - So no label shares a top-up draw with another label or with A and B. All labels still share the packed draws,
    whose noise no relabel can measure.
- **The master seed `S`** was drawn at 05:02 UTC from the system's random source (160 bits). It is withheld like the
  other seeds and kept in the hidden files and the private bucket.
  - SHA-256 of its decimal string: `96bb8e3920417023457749f5e59ae6240f1e85c0cbfd936fee8b8bf495ecb28b`.
  - SHA-256 of the hidden seed file: `8d4e7bcb9a00913909905c5158e0a458f509c2cfffa0d78ef6d5f5bab17b2041`.
- **Averaging.** The key is the mean of the 8 labels' stored tables (`a1`, `a2`, `a3`, `apost`, `b`, `p`), computed
  in float64 and stored in float32. Everything else is derived from the mean: R_idle, the Bayes levels, every score
  and the scored minutes.
  - `p_se` is sqrt(Σ se²) / 8.
  - The 8 labels must have the same minutes, zones, origin, horizon and row posterior (`ess`).
  - The key records `label_version: evalkey-1` and the number of labels.
- **Where it lives.** The key is stored as `evalkey/<episode id>.npz` in the season directory. It is published in
  place of label A, as the task's one label, in the eval set and in the held-out main set alike. The member labels
  stay private.

**The check, fixed now.** It runs on all 31 picks. The halves are fixed by label number: H1 is the mean of labels
0–3 and H2 the mean of labels 4–7, averaged as the key is. Scores are `task_score(max(R − cut, 0), R_idle)`, with
each half's own cut and R_idle, over the session's scored minutes.
1. **Check 3's five policies, R3 included, score within 0.10 under H1 and H2.** The policies are R2; R3; and the
   key's Bayes levels 10 minutes late, one level lower where they are above none, and one level higher where they
   are below a major warning. R2's and R3's levels come from one Session run, because they read no label.
2. **Each half's Bayes action scores at least 0.90 under the other half**, both ways.
3. **R_idle agrees.** For a main pick, |R_idle(H1) − R_idle(H2)| ≤ 0.25 × the key's R_idle. For a quiet pick, it is at
   most 0.25 in absolute terms: near 0 a ratio means nothing, and a quiet task's score has a denominator of 1.
4. **The pick keeps its type under the key.** A main pick has R_idle ≥ 0.7 under the key, and a quiet pick has
   R_idle < 0.7.

These are faults, not failures of a pick, and they stop the work:
- a label fails or is incomplete;
- the labels disagree on minutes, zones, origin, horizon or `ess`;
- score-logs or the grader, reading the key, give other numbers than the check.

**Failures.** All 31 must pass.
- A failed pick may be replaced once, by the next task from the replacement step with the failed task excluded. The
  replacement needs the screen, the quick checks, 8 labels and the check, and the projected total must still fit in
  $45.
- The work stops and goes to the coordinator if a replacement does not fit, if a replacement fails, or if more than
  3 picks fail.

**Order and money.**
1. The selection cut and its counts.
2. The replacements, the screen and the quick checks.
3. The box, time and cost for the labels, sent to the coordinator.
4. A test on one pick: two labels, one of them made twice, label A reproduced from the new checkout, the averaging,
   and score-logs and the grader on the key.
5. The full run, started without waiting if the projected total is $40 or less.

The outputs go to the private bucket and are read back. The box is stopped when it is idle.

**Readers.** score-logs (`oracle_path`) and the published dataset (`hub_seasons`, whose `oracle/<id>.npz` the
grader and the Space read) take the key before a refined label and before label A. The eval picks' play rows are
played again on the key. A season whose staged label is a key, but whose play row was played on another label, is
not staged.

**Known gaps to state afterwards.** The label noise left in each R_idle band, how thin the evidence is, and that the
training tasks carry single labels.

### The cut and the eval key: the run (2027-01-02)

Everything below ran on fg1 with the code at `3d80ff11`, except the baseline, which needs `032d9240`.

**The cut** (05:25 UTC, `v3_select_tasks.py --cut`, r7a.8xlarge on demand).
- The counts are as expected:
  - `m2r3` 545 + 42, `m3jt2` 800 + 56, `m3ca2` 211 + 16, `m3al2` 241 + 18 and `m3pc2` 780 + 57;
  - 2,577 main + 189 quiet = 2,766: training 1,556 + 114, held out 1,021 + 75;
  - 1,014 main tasks cut, and a quiet share of 6.83 %.
- The file names the first selection by version and SHA-256 and keeps its seed. The hidden file's SHA-256 is
  `cc934ce7607b3abcc7c73613bffea1e2b74177efe3c06c2dccfa9723b6b748b8`.

**Reported again on the final set**, from existing data (label A):
- **Threat mix.** Main: 2,463 threat, 114 advisory and 0 null, against 3,114, 455 and 22 before the cut. Quiet: 15,
  100 and 74.
- **Early DART triggers.** 204 of the 2,766 tasks have one (198 main, 6 quiet), against 259 of 3,780.
- **Calibration readings** (not gates; gap = frequency − mean probability):

  | Tasks | Minutes 2–3 | Minutes 4–720, pooled | Minutes 4–720, season parts |
  |---|---|---|---|
  | Main + quiet | fail, worst +0.208 | pass, worst +0.016 | all 5 pass |
  | Main | fail, worst +0.228 | pass, worst +0.017 | `m3pc2` fails |

  - `m3pc2`'s failing decile is 0.2–0.3: frequency 0.279 against a mean probability of 0.248, a gap of +0.0315 with
    a cluster se of 0.0072 (the limit is max(0.03, 4 se) = 0.03). Before the cut it was +0.023 and passed.
  - Before the cut the same readings were +0.148 and +0.161 for minutes 2–3, and every season part passed from
    minute 4.
  - **The sign is the expected one.** R_idle depends on what happened, so keeping the tasks with a high R_idle
    selects on the outcome, and hits run above p. The cut selects harder, and the gaps grew.
  - **The gate is elsewhere.** It ran on the 1,000 episodes per season that its rule names, before any selection,
    and passed. The same rule on all 10,000 labelled tasks passes too, as a reading. The main set's reading is not
    called a pass.
- **Simple policies** (pscore-2, from minute 4 as R1; means on the main set, then on the quiet tasks):

  | Policy | `m2r3` | `m3jt2` | `m3ca2` | `m3al2` | `m3pc2` | All main | All quiet |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | R1, level 3 everywhere | 0.048 | 0.063 | 0.066 | 0.068 | 0.031 | 0.051 | 0 |
  | Level 2 everywhere | 0.001 | 0.001 | 0.002 | 0.002 | 0.001 | 0.001 | 0 |
  | Near zones, level 2 | 0.001 | 0.000 | 0 | 0.002 | 0.001 | 0.001 | 0.155 |
  | Near zones, level 3 | 0.091 | 0.041 | 0 | 0.021 | 0.196 | 0.093 | 0.155 |
  | Near zones, level 2, cancelled after 3 h | 0.015 | 0.040 | 0 | 0.008 | 0.075 | 0.039 | 0.178 |
  | R2 | 0.019 | 0.029 | 0.002 | 0.008 | 0.022 | 0.021 | 0.448 |
  | R3 | 0.033 | 0.051 | 0.096 | 0.060 | 0.140 | 0.079 | 0.857 |
  | Bayes, 10 minutes late | 0.909 | 0.817 | 0.925 | 0.937 | 0.883 | 0.877 | 0.898 |
  | Bayes, one level lower | 0.128 | 0.146 | 0.183 | 0.185 | 0.138 | 0.147 | 0.885 |
  | Bayes, one level higher | 0.257 | 0.350 | 0.305 | 0.298 | 0.466 | 0.357 | 0 |

  - R0 scores 0 on every main task, and 0.868 on the quiet tasks.
  - Before the cut, R1 scored 0.036 and near zones at level 3 0.069 on the main set (0.140 on `m3pc2`).
  - On the quiet tasks, the near-zone policies score 0 where they warn (`m2r3`, `m3jt2`, `m3pc2`). In `m3ca2` no zone
    is near, and in `m3al2` few are, so there they score 0.93 and 0.80, close to doing nothing.

**The replacements** (05:32 UTC), by the rule above. Identities are hidden.

| Season | List position | Label A's R_idle, removed pick | New pick's R_idle | How |
|---|---:|---:|---:|---|
| `m3al2` | 1 | 0.734 | 6.183 | covers a new cell |
| `m3al2` | 8 | 0.971 | 3.260 | farthest |
| `m3al2` | 11 | 0.995 | 2,043.752 | farthest |
| `m3al2` | 12 | 1.434 | 16.583 | farthest |
| `m3al2` | 13 | 2.965 | 3.438 | farthest |
| `m3pc2` | 3 | 0.981 | 3.102 | farthest |
| `m3pc2` | 9 | 1.180 | 3.065 | farthest |
| `m3pc2` | 10 | 1.363 | 8.333 | farthest |

- The pools had 118 `m3al2` and 375 `m3pc2` main tasks at or above 3. After the replacements every coverable cell is
  covered (23 in each season), and the lowest main R_idle among the picks is 3.26 in `m3al2` and 3.07 in `m3pc2`.
- **The screen rejected 3 candidates**, all in `m3al2`, each with one early trigger:

  | Position | Triggers | Early trigger: buoy distance, how early, trigger after the origin |
  |---:|---:|---|
  | 12 | 21 | 5,617 km, 9.6 s early, at 495 s |
  | 13 | 23 | 1,825 km, 34.8 s early, at 165 s |
  | 13 | 21 | 1,246 km, 22.7 s early, at 105 s |

- The hidden pick file's SHA-256 is `aa2079bca8f58a8af702146a0f6cb7f1cbf7396b8bffd03ee7c089b15d44d397`.

**The quick checks** (05:35 to 05:50 UTC) on all 31 picks all pass.
- **Leak tests:** 67 passed, 8 skipped.
- **Check 1:** both scratch builds pass. The scans (season, selection, eval-set and eval-key seeds, the bucket name,
  paths) find nothing, and the exact label scan has no hit. The file check has no failure (1,443 and 1,178 files
  listed). R3 scored from the unpacked seasons equals the published values (largest difference 0.0).
- **Check 4:** all 16 and 15 picks pass. The largest differences are 2e-13 in R and 1e-16 in score. The R0 and R3
  logs show the same issue set as the first run's. The Space builds all 62 replays with no fidelity difference; its
  R differs from score-logs' by at most 5e-5, the replay's rounding to 4 decimals.
- **Check 5, automatic part:** 31 probe logs with no error, no log or version issue, no plot notice and no banned
  word. P arrivals are in distance order (208 checked), and no timestamp is later than the clock shown. 422 DART
  triggers, none before the earliest P wave; the smallest margin is 24.6 s. Every pick's last sweep is at the
  horizon (9 to 12 sweeps).
- **Observations.** W-phase answered 169 of 214 calls: 10 came too early (minute 30 or before), 35 aborted. 36 of
  1,564 gauge alarms came before any tsunami could arrive.

**The read-through of the 8 new picks** (by Claude, an AI agent; not human review). Five are `m3al2` main tasks
(true Mw 7.9, 8.1, 8.3, 8.9 and 9.2) and three `m3pc2` main tasks (8.1, 8.1 and 8.2).
- The clocks are consistent. The first solution comes 2.7 to 12.6 minutes after the origin, 3 to 31 km from the
  truth. The US solutions follow, at 9.4 to 22.2 minutes.
- **DART.** All triggers come after the P wave could arrive: the smallest margins are 41 to 256 s. The probe's digest
  flags one trigger at the 222-km buoy of the Mw 8.9 task as faster than 9 km/s. That digest measures DART times
  from the first solution's origin on the seismic clock, while DART data keep the internal clock, whose origin is
  the origin's whole minute (54 s earlier in this episode; `seismic_likelihood.md`, "Clocks"). On the internal
  clock the detection comes 41 s after the earliest P wave, and the screen passed the task.
- **Picks.** Each task's first pick is within 6 s of the true P. Later calls gave onsets 47 s early (the Mw 8.1
  `m3al2` task), 29 s late (an `m3pc2` task) and 133 s late (the Mw 9.2 task), against the P predicted from the
  solution shown at the time.
- **Magnitudes.** Mwp reads 8.1 to 9.0. W-phase ends within 0.2 of the truth on seven tasks and 0.3 low on one
  (7.9 against 8.2). It was too early at minute 20 on two `m3pc2` tasks, and aborted twice on the Mw 9.2 task and
  once on an `m3pc2` task. On the Mw 9.2 task one clipped channel was left out, as designed.
- Gauge alarms before any tsunami could arrive: 0 to 2 per task. Nothing hidden and no future data were seen.

**The one-pick test** (05:35 to 05:48 UTC): the pick with the shortest label A, a quiet `m3pc2` task. Labels 0 and 1
and label A remade, then label 0 again, four labels at once.
- Label 0 made twice has identical tables; the metadata differ only in timing fields.
- Label A remade from the new checkout equals label A, table for table (largest difference 0.0).
- Labels 0, 1 and A all differ (largest table differences 0.19 and 0.15). Their `ess` is identical, and their seeds
  are distinct.
- Each label took 702 to 712 s, against label A's recorded 990 s. Each process's peak was 7.7 GB, most of it the
  inputs it shares with the parent.
- A stand-in key, the mean of labels 0 and 1, was read by score-logs, by play (`label_version` evalkey-1, the Bayes
  action scoring 1) and by the grader. Their R3 scores agree exactly (0.47157), and the key's R_idle (0.5839) equals
  the row's. The key carries no seed.
- The test script's own comparison stopped on a KeyError: it read a `set` field that the pick entries do not carry.
  The same comparison then ran from a copy with that one lookup fixed (the set is the list the pick is in), on the
  same labels; no label was made again.

**The labels** (05:55 to 09:23 UTC, `ek_run2.sh`, an m7a.16xlarge on demand with 62 workers: 36 on `m3al2` and 26
on `m3pc2`, split by label A's hours).
- All 248 labels are complete (16 × 8 and 15 × 8: 128 of 128 and 120 of 120), and there was no fault.
- The run took 3.46 h, against 3.15 h projected, and 195 CPU-hours (113.8 and 81.5), against 177 projected.
- One label took 833 to 4,647 s (means 3,200 s in `m3al2` and 2,444 s in `m3pc2`). A process's peak was 7.4 GB in
  `m3al2` and 9.1 GB in `m3pc2`, most of it shared with the parent. The box used at most about 99 of its 246 GiB.
- Most labels needed 46 top-ups. One `m3al2` pick took 92 and one `m3pc2` pick 874, the same in all 8 of its labels.

**The key and the check** (09:23 to 09:26 UTC). The two seasons ran side by side: the average, the play rows again on
the key, then the check.
- **All 31 picks pass all four parts, and there was no fault.** score-logs and the grader, reading the key, agree with
  the check to within 3e-16.

  | Season | Set | Picks | Largest policy difference | Smallest cross score | Largest R_idle gap | Key's R_idle |
  |---|---|---:|---|---:|---|---|
  | `m3al2` | main | 14 | 0.058 (one level higher) | 0.931 | 9.9 % of the key's | 3.05 to 2,033 |
  | `m3al2` | quiet | 2 | 0.007 (one level lower) | 0.994 | 0.007 | 0.005 and 0.572 |
  | `m3pc2` | main | 14 | 0.043 (10 minutes late) | 0.978 | 5.5 % of the key's | 2.87 to 899 |
  | `m3pc2` | quiet | 1 | 0.013 (10 minutes late) | 0.988 | 0.003 | 0.554 |

  The limits are 0.10, 0.90, and 25 % (main) or 0.25 (quiet); under the key a main pick needs R_idle ≥ 0.7 and a
  quiet pick < 0.7. R3's largest difference is 0.012, and R2's 0.025.
- **Two main picks fall under 3 on the key**, both in `m3pc2`: 2.87 and 2.94 (3.16 and 3.07 under label A). They keep
  their type and stay. The cut reads label A, as its rule says, and part 4 asks for 0.7.
- Four main picks' R_idle moved by more than 10 % from label A to the key: 3.10 to 3.85 and 138.3 to 121.7 in `m3pc2`,
  3.44 to 3.86 in `m3al2`, and the 3.16 to 2.87 above.

**Label A against the key** (a reading, not a gate). A box script (`ek_avsk.py`, written after the check had passed,
kept with the run's inputs in the private bucket) ran the same check with label A in place of H1 and the key in place
of H2. It also set label A's R_idle beside the 8 labels'.
- All 31 would pass. Label A's Bayes action scores at least 0.962 under the key on the main picks and 0.977 on the
  quiet ones. The largest policy differences are 0.078 where the key's R_idle is 3 to 5 (5 picks), 0.069 from 5 to 20
  (9), 0.057 above 20 (12) and 0.049 on the quiet picks. The 2 main picks under 3 are in no band.
- Label A's R_idle is off from the key's by a median of 7.9 %, 1.5 % and 2.8 % in those bands, and at most by 19 %,
  8 % and 14 %. On the quiet picks the largest gap is 0.047. The 8 labels' own standard deviation, relative to the
  key, has medians of 10 %, 2.4 % and 2.0 %.
- Label A lies outside the 8 labels' range on 8 of the 31 picks. If it were a ninth label like the others, about 7
  would be expected (2/9 of 31). It lies more than 2.5 of the 8 labels' standard deviations from their mean on 4
  picks, where about 1.6 would be expected from a normal spread (R_idle 1,906, 86.6, 3.10 and 138.3).
- So nothing shows label A to differ in kind from the new labels. A single label is noisier than the key, by about as
  much as the 8 labels' spread shows, and that is the noise left in every training task's label.

**The near-zone baseline on the final labels** (09:41 to 09:43 UTC, `ek_post.sh`, code at `032d9240`). The 31 keys'
play rows replaced label A's in the season copies, with label A's kept aside.
- The self-check passes on all 2,766 tasks (largest difference 0.0).
- The per-season numbers equal pscore-2's above to 3 decimals, since the key replaces 31 of 2,766 labels. On the main
  set near zones at level 3 scores 0.091, 0.041, 0, 0.021 and 0.196, and 0.093 over all.
- On the quiet tasks it scores 0 on every one of the 155 quiet tasks in `m2r3`, `m3jt2` and `m3pc2`. It scores 0.928
  in `m3ca2` and 0.798 in `m3al2`.
- For the README's release placeholders:
  - training main, 0.053 (se 0.004, 1,556 tasks); held-out main, 0.154 (se 0.008, 1,021 tasks);
  - R0, R1, R2 and R3 on the same tasks: 0, 0.058, 0.022 and 0.051 in training, and 0, 0.040, 0.019 and 0.121 held out.
- On the eval set's 28 main picks near zones scores 0.103 (se 0.040; 0.008 in `m3al2` and 0.197 in `m3pc2`), against
  R3's 0.116, R1's 0.080, R2's 0.015 and R0's 0. On the 3 quiet picks: 0.474, against R3's 0.644 and R0's 0.623.

**Bucket copies** (about 09:50 UTC, `ek_up.sh`). Each was put with if-none-match, read back and compared by SHA-256,
and all were equal.
- **The private tar:** 1,255 files, 131.7 MB, SHA-256 `a78ef681b1d23e57…`. It holds the 248 member labels, the 31
  keys, the 31 key rows, label A's 31 rows set aside, the hidden checks and the logs. It has no seed file and no
  secret.
- **The result tar:** 62 entries, SHA-256 `a60e5c613a438c4c…`.
- `selection_v2.json` sits beside the first selection. The eval-key seed file's bucket copy equals the box's, and the
  laptop's copy was deleted.

**Time and money.** fg1 stopped at 09:53 UTC; its instance type is left at m7a.16xlarge. The eval checks spent
$33.46 of the $45:
- $17.06 by 04:56;
- the r7a.8xlarge from 05:23 to 05:53, $1.21;
- the m7a.16xlarge from 05:54 to 09:53, $14.79;
- the disk, $0.40.

These are on-demand prices in us-west-2. The bucket's requests and storage come to cents.

### A baseline that knows the arrival times (decided 2027-01-02)

The simple-policy scores on the final set (pscore-2, label A) showed one policy without judgement above 0.15: level
3 in the near zones only. It scores 0.196 on `m3pc2`'s main set (0.140 before the cut) and 0.154 over the held-out
main set. The coordinator ruled on 2027-01-02 that it changes neither the selection nor the score, and that it is
published beside R0–R3.

- **The policy (`near3-1`).** Level 3 from R1's first counted minute (the session's first page plus one minute,
  minute 4 with the seismic desk), never cancelled, in every zone whose true first arrival comes within 3 h of the
  origin; level 0 elsewhere. "Near" is R2's, but from the truth instead of the tool's ETA, so an agent that had to
  estimate the arrivals would do a little worse.
- **Where it is computed.** `scripts/v3_near_baseline.py`, under each task's published label (the eval key where
  there is one), scored like every reference (`regret.task_score` over the scored minutes). It also reports R0–R3
  from the play rows on the same tasks. The self-check: the same levels in every zone must give R1's play-row
  score, within 1e-9, wherever the row was played on the label used
  (`tests/test_v2_score_logs.py::test_the_near_zone_baseline_is_r1_in_the_near_zones_and_scores_like_a_reference`).
- **Where it is shown.** The README's results tables (`SCORE_TRAIN_N3`, `SCORE_HELDOUT_N3`, `SCORE_MODELSET_N3`)
  and the per-zone table in `known-gaps.md`. Model results on simulated tasks are shown next to it, on the same
  tasks, so that a score near 0.15 to 0.2 in Peru–Chile is not read as skill.
- The dataset's leaderboard and the Space do not compute it. Their reference rows stay R0–R3 and the Bayes action.

## Scored minutes

A V3 label with the seismic desk starts at minute 2 after the origin (`integrated.SEIS_T_START_S`), a minute before the
first page of any session: a model's v3s1 log, like V1's sessions and every reference, starts at minute 3. Score-logs
(`v2-score-logs-3`) then leaves the label's minute 2 out, for the model and for the references alike:

- **The model.** Its regret, expected cost and Bayes expected cost are taken over the log's own minutes, 3 to 1,439.
  Only minute 2 may be left out: a log whose minutes are the label's from minute 2 on is scored as before, and any
  other difference (another first minute, another horizon, a V2 label's minute 3) is refused as before.
- **The references.** `play` scores each reference over every minute of the label, minute 2 included. A reference holds
  level 0 there, as no session can issue before minute 3, so its regret carries the idle regret of minute 2. Score-logs
  takes that amount off each reference's regret (R0 to R3 and bayes alike), so ρ compares model and references over
  the same minutes. The bayes reference itself is the label's Bayes action from minute 3 on (`play` refused V3 labels
  before: the session's minutes were not the label's).
- **Realised cost (C)** does not depend on the label's minutes: it is the log's products against the truth, and no
  session can issue before minute 3.
- The report says when a log was scored this way, with the number of logs. Since `v2-score-logs-5` that is a note, not
  a warning, when it is exactly this case: a v3s1 log on a v3s1 season (a season with seismograms). Any other cut
  stays a warning, which a release refuses.

**Which logs a season takes** (`v2-score-logs-8`, `world_expect`). Every log of a v3s1 season must carry one exact set
of versions: world v3s1, prompt p7-v3s1, presentation v3-present-3, desk v3-desk-6 and runner log `runner-4`, and
keep every seismic desk answer as the agent received it (in the call row, or the episode's `.shown.json.gz` side
file; `docs/runner.md`, Outputs). Anything else is a warning: a V2-world log, a pilot round of desk-5 or earlier (the
audit rounds were desk-4, played by `runner-2`), another prompt or presentation, a log of an older runner (`runner-3`
included: it trimmed the context before every turn) or without its side file, and a round with more than one desk
version. The release model round must be played by `runner-4`: its logs cannot be completed afterwards. Keeping
the desk's answers adds about 17-24 kB to an audit log of about 880 kB (2-3 %) and a side file of about 75-150 kB of text, about 13-24 kB gzipped (estimated from the logs' own outputs). A v2t1 season takes its own world and prompt, as before, and warns on a v3s1
log. The Space checks the same (`hub_space_v2.log_issues`) and stops on a replay that differs from its log
([`../hub.md`](../hub.md)).

How much minute 2 weighs, on the model audit's two labels (Kuril–Kamchatka, world 6, joined 0.9.3): the idle regret
of minute 2 is 0.0324 in both (three zones where the Bayes action at minute 2 is above level 0), against R0's 6.770 on
the threat episode (0.5 %) and 0.302 on the advisory (10.7 %); the Bayes expected cost of minute 2 is 0.016 in both,
against totals of 2.185 and 0.701. Left in the references and out of the model, it would understate a model's ρ by
that share; on null episodes, where R0 is small, by more. Score-logs removes it exactly, episode by episode.

## The main score

Decided by the maintainer on 2026-12-29: V3's headline and the AgentEnv reward on simulated seasons. The definition,
the selection rule and how to read them are in [`../CONTRACT-v3.md`](../CONTRACT-v3.md), section 6; the public
caveats in [`known-gaps.md`](known-gaps.md), "The main score". In short, per task, once it ends:

    score = clip(1 − R / max(R_idle, 1), 0, 1)        (regret.task_score, SCORE_VERSION v3-score-1)

with R and R_idle over the session's scored minutes (`regret.scored_regret`: the minute-2 cut above applies to both).
The oracle scores 1, idle 0 wherever R_idle ≥ 1. Raw R, ρ, C and the score before the floor at 0 stay as secondary
fields. Wherever results are shown per run (score-logs' table, the leaderboard, the Space's replay and its comparison
table), the value before the floor at 0, 1 − (R − cut) / max(R_idle, 1), stands beside the score, labelled so, and
pooled rows give the count of tasks below 0 (`n_below_0`). It is derived from the stored R and R_idle; the log
format does not change. The headline stays the score with the floor.
The labels and the oracle do not change.

**Where it is computed.** `play` rows carry `score_version`, `minutes_cut`, `R_idle` (the scored minutes') and, per
policy, `score` and `score_raw`. Rows played before v3-score-1 have none: play again. `score-logs`
(`v2-score-logs-4`) adds the same per log and pools the mean (`score.main.mean`, its standard error, the mean before
the clip, the references' means on the same tasks) ahead of ρ. The AgentEnv grade gives the same number for the same
levels (`grading.main_score`; `docs/agentenv.md`, "The grade and the reward").

**The order at release.** The selection comes after the labels and the gates, never before:

1. The final joined labels of every task to be selected.
2. The calibration gates (`sbc --tables joined`, `sbc-pool`) on the episodes they name, before any selection:
   selecting on R_idle first would skew them (below).
3. `play` on each season (the references' rows, with the score).
4. Fix the quiet draw's seed and record it (in the notes and the commit) before running the selection. Then:

   ```bash
   .venv/bin/python -I scripts/v3_select_tasks.py --seasons <S1> <S2> ... --seed <N> \
       --out <hidden>/selection.json --tasks-out <hidden>/tasks
   ```

   It reads each labelled task's R_idle from its final label and nothing else. An episode without a label is left
   out and counted (`n_unlabelled`); on a season with the seismic desk a label without the seismic term is refused.
   Main set: R_idle ≥ 0.7. Quiet tasks: round(K × 5 / 95) for K main tasks, split between the seasons by their main
   counts (largest remainders), drawn within a season by SHA-256 of `<seed>|<season>|<episode id>`, lowest first. A
   season short of dropped tasks gives what it has, and `shortfall` says how many are missing. The file
   (`v3-tasksel-1`) holds the rule, the seed, the counts per season and every task's R_idle and set. It is hidden:
   keep it out of the season root and the bundle.
   Then the cut at R_idle 3 (`v3-tasksel-2`, decided 2027-01-02; "The cut at R_idle 3" above), on that frozen file:

   ```bash
   .venv/bin/python -I scripts/v3_select_tasks.py --cut <hidden>/selection.json \
       --out <hidden>/selection_v2.json --tasks-out <hidden>/tasks_v2
   ```

   A main task stays only if the first file's R_idle is at least 3; quiet tasks stay as drawn. The first file is
   kept; the new one names it by version and SHA-256. It refuses an existing output. The steps below take
   `selection_v2.json` and `tasks_v2`.
5. The task bundles from `<hidden>/tasks/<season>.txt` (main and quiet ids together, in index order, no flag):
   `scripts/desk_tasks.py --data-root <season>/root --events $(cat <hidden>/tasks/<season>.txt) --out <bundle>`.
6. `score-logs ... --selection <hidden>/selection.json` and `report --season S --selection ...`: the headline
   pools the main set, the quiet tasks get their own row (`score.quiet`), and logs of dropped tasks that are not
   quiet, if any, a third (`score.dropped`). Neither of the last two enters the headline. The summary records the
   selection's version and SHA-256. The per-episode `set` is in the scoring files only, as the stratum is.

**What the agent sees.** Nothing carries the flag or says that tasks were selected: not the season root, not the
task files, not a tool's output (`tests/test_v2_score_logs.py::test_no_selection_flag_reaches_what_the_agent_sees_or_the_task_files`).

**Hindsight.** R_idle sums the label over the whole day. The label at minute t uses only what was released by t, but
the sum sees the later minutes too, so selecting on it selects on how the day turned out. On average the dropped tasks
end quieter than the oracle expected early on, and the kept ones more dangerous. Per task the oracle's action still
has the least regret, so no policy can score above it on any mix of tasks. What leans is anything measured on the
main set alone: the oracle's reliability (its early probabilities read low there), and realised costs, C − EC
included. That is why the gates run before the selection.

**What the clip hides.** A policy worse than idle scores 0 however much worse it is: `score_raw` (shown as the value
before the floor at 0) and R show by how much. Every task weighs the same in the mean, unlike ρ, which weighs tasks
by their idle regret.

**Design note: is the score steep? (2027-01-01, report only.)** The model logs that existed then were rescored with
v3-score-1: V2-world runs of two models on 8 main-type tasks (idle score ≤ 0.3) of older seasons, with the V2 world
and prompt, not V3's. Most runs scored above 0, the best single run about 0.5, and several fell below 0 before the
floor. That shows only that the score is not flat at 0 on such tasks. With 8 tasks and an older world it ranks
nothing, and no ranking is claimed from it.

**Uneven regions.** The share of tasks kept differs by zone, so the main set's mix of zones is not the seasons'. The
counts go into known-gaps (`MAIN_SET_COUNTS`) from the selection file.

**V2 numbers, for scale (not V3's).** The coordinator's check on V2's 10,000 public rows (labels from minute 3, so no
cut) kept 5,269 tasks under the 0.7 cutoff. Their mean scores on those tasks: idle 0.01, always-max 0.02, the forecast
rule R3 0.05. V3's will differ (the seismic desk, world 7, new seasons); quote these only as V2's.

## Stop rules

Stop the round and ask the maintainer when: a tool output or prompt is found to hint that a simulated event is not
real; a tool fails for a reason that is not the model's (an infrastructure failure of the desk, before any rerun);
a smoke pair costs more than $60; or the spending after the 19 real events is above $200 (the plan expects
$127-168 by then, both smoke pairs included).
