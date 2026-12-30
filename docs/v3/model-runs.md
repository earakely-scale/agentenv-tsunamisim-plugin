# Model rounds for release 0.3.0

How the release's model results are produced. Nothing here has been run. The config is `hub/v3/model_rounds.json`, the script
`scripts/v3_model_round.py`, its tests `tests/test_v3_model_round.py`.

## The design

- **Paired.** Every model plays the same episodes, one after the other, before the next episode starts. Stopping early
  therefore still leaves complete pairs. An episode that some model did not finish is in no comparison.
- **$100 a round, as a hard cap.** An episode starts only if every model still to play it fits under the cap at 1.5
  times that model's dearest episode so far. While it runs, its cost is read after each turn, and it is stopped when the
  round comes within $1.50 of the cap, or the episode passes $30.
- **What the cap cannot see.** An endpoint does not report the tokens of failed requests, and a single turn can cost
  more than the $1.50 margin. Set a spending limit of $100 on the key as well: that is the real guarantee.
- **One run per model and episode.** A round says how two models did on the same few events. It is not a ranking.

## What a round buys

The last round's five episodes per model on `m2r2`, the prompt then in use, no seismic tools:

| Model | Tokens per episode (prompt, of which cached; output) | At $4 / $0.20 / $5 / $20 per million (input, cached, cache write, output) |
|---|---|---:|
| Claude Opus 5.5 | 5.82 M, 4.75 M; 0.10 M | $8.33 (4.00 to 18.82) |
| GPT-6.1 Terra | 11.27 M, 8.51 M; 0.04 M | $16.33 at Claude's price; its own price is not known here |

This release plays Claude Opus 5.6 instead of 5.5 (the maintainer's choice, 2026-12-28). Its list prices are the same
(read 2026-12-28), and 5.5's token use stands in for it until its first episode. Results for 5.6 are not comparable with
the last release's 5.5 rows: the model, the seasons and the tools all differ.

So $100 buys about three to five pairs, fewer if the seismic tools make episodes longer, which is likely. The reserves for the
first pair are $12.49 for Opus and, at Claude's price, $24.49 for Terra. Episodes took 10 to 45 minutes each.

## The order of episodes

The order decides what is left when the money runs out. The config's order is:

1. `m2r3` threat (train), 2. `m3pc2` threat (held out), 3. `m2r3` advisory, 4. `m3al2` threat (held out), 5. a
`m2r3` quiet task, 6. `m3pc2` advisory (held out).

Threat episodes come early because they carry almost all of idle's regret, so they decide the score and ρ. A held-out
zone comes second, because the last release had no model result on one. This is a stratified pick, not a random sample:
the README and the card must say so, and the references are given on the same episodes.

**Only selected tasks.** The round plays tasks of the task selection (see "The main score" below) and never a dropped
one. A pick takes main-set tasks unless it says `"set": "quiet"`; the fifth pick does, and its task is scored in the
quiet row only, never in the headline. Each pick takes the next tasks of its season, set and stratum, in the season's
index order, that no earlier pick took. The episodes are therefore fixed by the selection and that order alone, before
any model runs and whatever any reference or model scores, and both models play the same ones. `plan` and `run` take
the selection with `--selection` and refuse without it or on a season it does not hold; `plan` prints how many main
and quiet tasks each model plays (`tasks_per_model`). The set never reaches the runner: the command passes none, so
the prompt, the desk and the run's logs do not carry it. The ledger records the selection's SHA-256, and `run` refuses a
ledger started with another selection.

## Before a round

- The seasons are final, their `play` rows exist (the strata are read from them) and they passed their gates.
- The task selection is made (release checklist, step 1): the round picks from it.
- The prompt and the presentation with the seismic tools are final. Put the prompt version in `prompt_version`. A
  finished episode with another version is recorded as failed.
- Both models' prices are in the config, from the providers' price pages on the day. `run` refuses while one is null.
- One smoke episode by the maintainer on a cheap model, with the leak checks read by a person.
- The key is in the environment of the shell that starts the round. The script does not read it.

## Commands

```bash
SEL=<hidden>/selection.json
.venv/bin/python scripts/v3_model_round.py plan --selection $SEL                   # episodes, tasks per model, reserves, what is missing
.venv/bin/python scripts/v3_model_round.py run --selection $SEL --base-url https://<endpoint>/v1   # prints the first commands
.venv/bin/python scripts/v3_model_round.py run --selection $SEL --base-url https://<endpoint>/v1 --go
.venv/bin/python scripts/v3_model_round.py status                                  # spending, pairs, the config's model_runs
for S in <each season in status>; do for T in claude-opus-5-6 gpt-6.1-terra; do
  .venv/bin/python scripts/v2_season_report.py score-logs --season $S --runs runs/$S-$T --tag $T --selection $SEL; done; done
```

`status` prints the `model_runs` lines for `hub/v3/release.json`, listing only seasons with a complete pair. Take a
broken pair's log out of the run folder before the dataset is built (move it to `runs/rounds/<round>/incomplete/`).
A second round is a copy of the config with another `round` name and later picks; its $100 is a new decision.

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

**Which logs a season takes** (`v2-score-logs-6`, `world_expect`). Every log of a v3s1 season must carry one exact set
of versions: world v3s1, prompt p7-v3s1, presentation v3-present-2, desk v3-desk-6 and runner log `runner-3`, and
keep every seismic desk answer as the agent received it (in the call row, or the episode's `.shown.json.gz` side
file; `docs/runner.md`, Outputs). Anything else is a warning: a V2-world log, a pilot round of desk-5 or earlier (the
audit rounds were desk-4, played by `runner-2`), another prompt or presentation, a log of an older runner or without
its side file, and a round with more than one desk version. The release model round must be played by `runner-3`:
its logs cannot be completed afterwards. On the four audit logs this adds about 17-24 kB to a log of about 880 kB
(2-3 %) and a side file of about 75-150 kB of text, about 13-24 kB gzipped (estimated from the logs' own outputs). A v2t1 season takes its own world and prompt, as before, and warns on a v3s1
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
The oracle scores 1, idle 0 wherever R_idle ≥ 1. Raw R, ρ, C and the score before the clip stay as secondary fields.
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

**What the clip hides.** A policy worse than idle scores 0 however much worse it is: `score_raw` and R show by how
much. Every task weighs the same in the mean, unlike ρ, which weighs tasks by their idle regret.

**Uneven regions.** The share of tasks kept differs by zone, so the main set's mix of zones is not the seasons'. The
counts go into known-gaps (`MAIN_SET_COUNTS`) from the selection file.

**V2 numbers, for scale (not V3's).** The coordinator's check on V2's 10,000 public rows (labels from minute 3, so no
cut) kept 5,269 tasks under the 0.7 cutoff. Their mean scores on those tasks: idle 0.01, always-max 0.02, the forecast
rule R3 0.05. V3's will differ (the seismic desk, world 7, new seasons); quote these only as V2's.

## Stop rules

Stop the round and ask the maintainer when: a tool output or prompt is found to hint that the event is not real; a
tool fails for a reason that is not the model's; or the first pair costs more than $40.
