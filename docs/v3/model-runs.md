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

1. `m2r3` threat (train), 2. `m3pc2` threat (held out), 3. `m2r3` advisory, 4. `m3al2` threat (held out), 5. `m2r3`
null, 6. `m3pc2` advisory (held out).

Threat episodes come early because they carry almost all of idle's regret, so they decide ρ. A held-out zone comes second,
because the last release had no model result on one. This is a stratified pick, not a random sample: the README and
the card must say so, and the references are given on the same episodes.

## Before a round

- The seasons are final, their `play` rows exist (the strata are read from them) and they passed their gates.
- The prompt and the presentation with the seismic tools are final. Put the prompt version in `prompt_version`. A
  finished episode with another version is recorded as failed.
- Both models' prices are in the config, from the providers' price pages on the day. `run` refuses while one is null.
- One smoke episode by the maintainer on a cheap model, with the leak checks read by a person.
- The key is in the environment of the shell that starts the round. The script does not read it.

## Commands

```bash
.venv/bin/python scripts/v3_model_round.py plan                                    # episodes, reserves, what is missing
.venv/bin/python scripts/v3_model_round.py run --base-url https://<endpoint>/v1    # prints the first commands, runs nothing
.venv/bin/python scripts/v3_model_round.py run --base-url https://<endpoint>/v1 --go
.venv/bin/python scripts/v3_model_round.py status                                  # spending, pairs, the config's model_runs
for S in <each season in status>; do for T in claude-opus-5-6 gpt-6.1-terra; do
  .venv/bin/python scripts/v2_season_report.py score-logs --season $S --runs runs/$S-$T --tag $T; done; done
```

`status` prints the `model_runs` lines for `hub/v3/release.json`, listing only seasons with a complete pair. Take a
broken pair's log out of the run folder before the dataset is built (move it to `runs/rounds/<round>/incomplete/`).
A second round is a copy of the config with another `round` name and later picks; its $100 is a new decision.

## Stop rules

Stop the round and ask the maintainer when: a tool output or prompt is found to hint that the event is not real; a
tool fails for a reason that is not the model's; or the first pair costs more than $40.
