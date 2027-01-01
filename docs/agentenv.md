# TsunamiSimEnv on AgentEnv

`agentenv_tsunamisim` serves `tsunamisim_core`'s PTWC desk as an AgentEnv environment, the way `agentenv_gridsim`
serves the GridSim desk: one MCP server per episode behind the AgentEnv gateway, a post-turn hook that wakes the agent
between turns on the gateway's frozen virtual clock, and an outcome verifier that reads the grade through a hidden
tool. Code: `src/agentenv_tsunamisim/` (`server.py`, `grading.py`, `desk_tasks.py`, `shadow.py`, `cli.py`,
`artifacts/tsunamisim-hook/hook.py`, `artifacts/tsunamisim-verifier/verify.py`); bundle: `bundles/tsunamisim/`;
scripts: `scripts/desk_tasks.py`, `scripts/desk_e2e.py`; tests: `tests/test_agentenv.py`; image: `Dockerfile`.

## The env (`server.py`)

`TsunamiSimEnv` is an `AgentEnvEnvironment` on agentenv-framework-protocol 0.1.370 and fastmcp 3.4.8 (the image's
pins; the dev venv also runs it on protocol 0.1.721). It listens on port 18765 (`MCP_PORT`), at `/mcp`.

**Agent tools.** The twelve tools of `tsunamisim_core.tools.TOOL_SPECS` with the same names, descriptions and input
schemas, listed in core's order. Every call goes to `tools.call_tool(session, name, args)` with the arguments as sent,
so a malformed call gets core's own error rather than an MCP schema error, and the answer is core's output as compact
JSON (`json.dumps(out, separators=(",", ":"))`), the bytes `scripts/run_episode.py` gives a model.

Two rules come from the runner's model driver rather than the session, because a gateway turn has no other way to end:

- `end_turn` closes the turn and answers `{"ended_turn":true}`. It does **not** advance the clock (core's `end_turn`
  does): the post-turn hook does that after the agent's reply. Later calls in the same turn answer
  `{"error":"the turn has ended; this call was not run"}` and are not run or recorded. An agent that replies without
  calling `end_turn` ends its turn the same way.
- After 40 tool calls in a turn, the turn is closed the same way.

The session's caps (120 turns; the 1000-call tool budget, past which only `issue_product` runs, with a hard stop 200
calls later), tool costs and wake-up rules are core's, unchanged.

**Load.** `urn:tsunamisim:load-event/v1` (`POST /agentenv/ext/load {event_id, settings?}`) creates the `Session`,
paged at origin + 3 min, and answers `{event_id, virtual_time, t_start_utc, horizon_utc, horizon_source, n_zones,
solution_source, turn}`. `settings` are core session settings (unknown keys are refused). An env plays one episode:
a second load is refused; each episode needs a new deploy (the task's `deploy_env` gives one).

**Clock.** `urn:agentenv:clock/v1` `sync_time(env_get_time_url)` reads the gateway's virtual clock and refuses unless
it reads the session's time (within 1 ms). The task arms the clock frozen (rate 0) at the page time. Between turns the
hook advances the gateway clock to the next wake-up, then calls `advance_to`, which refuses unless the gateway clock
reads that time. So at every wake-up the gateway clock equals the session clock. Inside a turn the gateway clock stays
at the wake-up time while core charges each tool call its virtual cost (`costs_s`: 30 s for most reads, 120 s for
`forecast`, 60 s for `issue_product`); the agent reads the desk's time from the tools (`now_utc`), and the gateway's
`get_time` is hidden from it.

**Hidden tools** (meta `agentenv.io/hiddenByDefault`; `on_tool_call` refuses them unless the call's role, as the
gateway stamps it or as the `AgentEnv-Role` header gives it, is `hook`):

| tool | what it does |
|---|---|
| `next_wakeup()` | the desk's next step without taking it: `{at_utc, reasons, end, advance_utc, done, ...}`, a read-only mirror of `Session.end_turn` (`end` is `horizon`, `turn_cap`, or `tool_cap` when that end_turn would be the tool budget's hard stop, when the next step ends the episode) |
| `advance_to(virtual_time, reply?)` | refuses unless `virtual_time` is `advance_utc` and the gateway clock reads it; records the reply as the turn's note, runs core's `end_turn`, reopens the turn and answers `{wake, message, done, end_reason}`, `message` being the wake digest. On an episode that ended inside the turn (tool cap, or tool time reaching the horizon) it takes `next_wakeup`'s `now_utc`, moves nothing and only records the reply |
| `episode()` | the episode log (`tsunamisim-episode/1`, `logs.episode_log`), with the score once the episode is over; policy `agent`, tag `agentenv`, the agent's replies as turn notes |
| `grade()` | refuses until the episode is over; then `grading.grade(session)` |

**Truth isolation.** The session never loads truth (core's guarantee). No agent tool returns truth or a score: the
tests walk every agent-tool output of a full R3 episode for truth and score keys (`H2`, `T_z`, `T_end`, `S_event`,
`C_idle`, `miss`, `fa`, `stratum`, `score`, `per_zone`, ...) and find none; `grade` and `episode` refuse the default
role. `get_data` reports only the event id, turn, time and counts. The verifier reads the grade as the hook role. As in
GridSim, role gating relies on the gateway: an agent able to reach the env's `/step` with its own `AgentEnv-Role: hook`
header could read the grade, so agents must not have network access to the gateway's control surface.

**No internet for the agent** (contract section 0, decision Q3). Every task's `deploy_agent` sets
`builtin_tools: {"disable": "*"}`, `web_tools: false` and `peer_tools: false`. For the framework's default agent
(Claude Code) that means `--tools ""` and `--strict-mcp-config` (no shell, files, web search or fetch; only the MCP
servers the task gives it, i.e. the env) and WebSearch and WebFetch disallowed. `deploy_agent` checks the agent card's
agent-config extension and refuses an agent that cannot take these fields, so no agent the framework deploys runs a
task with tools of its own. This covers agents that `deploy_agent` deploys, not an outside agent played through the
framework's Episode API (as `scripts/desk_e2e.py` plays a scripted policy): there `deploy_agent` is replaced by an
in-process proxy and these three fields are not applied (`agent_env.task.episode.steps`, non-sandboxed path), so
the outside agent's own tools are its harness's to restrict. What this does not do either: it does not isolate the
agent's container from the network. The framework's
`network_policy` (an egress allowlist) does that only on sandbox providers that enforce one; local Docker supports only
`allow_all` or a closed network and refuses an allowlist with hosts, and the agent needs the model endpoint and the
env, so the bundle ships without one. `scripts/desk_tasks.py --egress-allow <model endpoint host> ...` writes
`network_policy: {"mode": "allowlist", "allow_hosts": [...]}` for providers that enforce it (each provider adds its
own tunnel hosts, through which the agent reaches the env; the model endpoint's host must be listed). On local Docker
the guarantee is therefore that the agent has no tool able to reach the network, not that its container cannot; the
harness's own model calls are the only other traffic. Not yet checked with a live model run.

## V2 episodes

A V2 Tier-1 episode (an id `v2-<season>-<hash>`: `tsunamisim_core.prompt.world_of` gives world `v2t1`) is served on a
V2 season's root (`TSUNAMISIM_DATA=<season>/root`, the root `scripts/hub_seasons.py unpack` writes). The agent sees it
exactly as `scripts/run_episode.py` shows a model, through `tsunamisim_v2.present` (contract v2, section 4); the
session, the hook's view, the log and the grade stay in internal time and V1's words.

| | real-event track (V1 event) | V2 episode |
|---|---|---|
| tools listed | core's twelve | the presentation's eleven (`present.TOOL_ORDER`): no `get_bulletins`; `end_turn` offered as `stand_by`; descriptions say how long a request takes |
| a tool's answer | core's output, compact JSON | the presented output (`Presenter.call`): dates moved onto the anchor date, the displayed origin and clock, console words, ids scrubbed |
| ending the turn | `end_turn` answers `{"ended_turn":true}` | `stand_by` answers `{"standing_by":true}`; a call to `end_turn` or `get_bulletins` gets the console's "no request named ..." error |
| a call after the turn closed | `{"error":"the turn has ended; this call was not run"}` | after `stand_by` (or once the episode is over) `present.AFTER_STAND_BY`; past the 40-call limit `present.CAP_ERROR` |
| the next page (`advance_to`'s `message`) | the wake digest | `Presenter.digest`, after `present.NOTE_IMPLICIT_END` when the turn ended with a reply and no `stand_by`, or `present.NOTE_FORCED_END` when it ended at the limit (a blank line between) |
| the task's prompt | p5, the page digest | p6-v2t1 through `Presenter.text`, and the presented first page, without the runner's context note (below) |
| load | `event_id`, `settings` | also `anchor_date` and `next_date`, the run's date and the day after ("The run's date" below); a V1 event refuses them, and a value that is not a date (a placeholder the run's seed did not fill) is refused |
| load's answer | as before | adds `world`, `prompt_version`, `present_version`, `anchor_date` |
| `episode()` | as before | adds `harness` {`driver: agentenv`, `world`, `prompt_version`, `events_sha256`, `max_calls_per_turn`, `present`: the presentation record, with `anchor_date`}, so `scripts/v2_season_report.py score-logs` scores the log as it scores a runner's; a turn that ended without `stand_by` is marked `implicit_end_turn` or `forced_end_turn`, as in a runner's log |
| the task (`desk_tasks.steps`) | env `tsunamisim`, prompt_id `tsunamisim-v1-<event id>` | env `ptwc` (the bundle's), prompt_id `ptwc-<hash>`, the run seed's `<ptwc_date>` and `<ptwc_next_date>` in the first page and the load; the hook finds the one env without its id |

**What the agent's harness shows.** Three things around the server could tell the agent more than the console does;
the V2 tasks set each:

- **The MCP server name.** On the gateway provider the agent's harness names the env's MCP server after the
  gateway's card: a plain MCP server env gets `env` and four random digits, a multi env its declared name. A V2
  bundle holds `envs/ptwc/env.toml`, a multi env named `ptwc` over the registered `tsunamisim` server env, and its
  tasks deploy that, so Claude Code shows the tools as `mcp__ptwc__get_gauge`. `ptwc` is the console the system
  prompt describes; nothing is registered on AgentEnvHub, and a run of the bundle writes the env to the local store.
  The load still names the server inside it (`service: tsunamisim`), which the agent does not see.
- **The prompt_id**: `ptwc-` and 10 hex digits of sha256("ptwc|" + episode id), without "tsunamisim", "v1" or the
  episode id (`desk_tasks.prompt_id`).
- **The run's date.** The harness states its own date (Claude Code's system prompt gives the container's), so the
  event happens on it: the presentation layer's anchor (`Presenter(s, anchor)`, contract v2, section 4) moves every
  date by the whole days that put the displayed origin on the anchor date, keeping the time of day, the origin offset
  and the clock jitter; over the 24-h watch the agent's dates run from the anchor minus 1 day (24 h of gauge data) to
  the anchor plus 2 days (ETAs). The log records the anchor (`harness.present.anchor_date`) beside the offset; the
  session, the gateway clock, the scorer and the log stay in internal time. `scripts/run_episode.py` keeps its
  deterministic 2027-2028 day (no harness date appears there) and takes `--anchor-date` for parity.

  The run passes its date in its seed. The framework fills each `<key>` placeholder, in every step of a task, from
  the run's `metadata["seed"]` (agent_env `Task.run`, and `prompt_agent` again for its prompt), so a V2 task's first
  page holds `<ptwc_date>` where its dates are (`<ptwc_next_date>` for a time past midnight; `desk_tasks.seeded_text`
  refuses any other date), and its load passes `anchor_date: "<ptwc_date>"` and `next_date: "<ptwc_next_date>"`: the
  env renders every later page on the same day, and refuses a `next_date` that is not the day after. A run passes the
  seed with `agent-env task run --context-json <file>`, `agent-env task run-batch --seeds <csv>` or the hub's seed
  values; `scripts/desk_tasks.py --seed-out <file>` writes the file for today (UTC) or `--anchor-date`
  (`desk_tasks.run_seed`). Two runs of one task with different seeds show their own dates and otherwise the same
  pages and outputs.

  **No default date.** The framework has no default seed value, no step that sets one, and `agent-env run` passes no
  seed (`agent_env.bundle.run` builds each run's metadata without one), so a run with no seed would leave
  `<ptwc_date>` in the first page as written, and the agent would read it. The env therefore refuses a load whose
  `anchor_date` is not a date: such a run stops at the load, the second step, before the agent is deployed, and nothing
  reaches the agent. The run's UTC date is the default only for a load that gives no `anchor_date` (the env used
  directly). For `agent-env run`, write the bundle with `scripts/desk_tasks.py --anchor-date <day>` on the day it
  runs: its tasks are then rendered on that day and its load passes it, as before.

What stays visible: the agent's own model date (training cut-off) and anything its harness adds beyond the three
above. The bundle's folder name and the task's file name (`tasks/<episode id>.json`, registered as
`<prefix>-<episode id>`) keep the episode id and "tsunamisim": accepted as they are, since the agent does not see
them (in the live check below the agent's recorded trajectory holds neither).

**The runner's context note is left out.** `scripts/run_episode.py` tells the model, in one sentence of the system
prompt, that it condenses older pages. On AgentEnv the agent's own harness manages its context, so that sentence
would be false there; the V2 task's prompt is the runner's without it, as the V1 task's is.

The env renders the first page when it loads a V2 episode (the task's prompt, which `desk_tasks.steps` renders the
same way, on the same anchor), so the displayed clock starts on the same page in both. Before a load the env lists the tools of its data
root's world (V2 when every event of the root is a V2 episode), so an agent listing tools early sees the right ones.
The gateway's virtual clock stays on internal time; it is hidden from the agent (`get_time` disabled for the default
role).

**Parity** (`tests/test_agentenv_v2.py`): one scripted agent plays the same toy-season episode through run_episode's
`ModelDriver` (a fake model client, `--anchor-date`) and through the env's tools with the hook (the task's load, on
the same anchor). Every page message and every tool output is identical (62 outputs over 7 pages, including names
outside the 11, a call after `stand_by`, a turn ended without `stand_by` and a turn past the 40-call limit), the tool
list and the prompt match (the prompt differs from the runner's only by its context-note sentence), the presentation
record in the env's log equals the runner's, and the sessions record the same calls at the same internal times. No
cue word (simulated, synthetic, exercise, drill, tier 1, season, replay, scoring, the env's name), episode id or date
outside the anchor minus 1 to plus 2 days appears in anything the agent sees; the displayed origin is on the anchor
date at the episode's time of day; over a whole 24-h watch through the env no displayed date falls after the anchor
plus 2 days. The task deploys `ptwc` with a neutral prompt_id, the bundle's env parses as a multi env named `ptwc`
(`agent_env.bundle.parse`), the env's log scores with `score-logs` without warnings, and the Space builder replays it
on its anchor (`matches_log_present`). Without an anchor the presentation's output and record are as before. The
tasks are played as a run executes them: the bundle's task through the framework's seed substitution
(`substitute_seed_in_steps`) on the run's seed. A second run of the same task on another seed (a watch running into
the new year) shows its own dates and the same pages and outputs day for day, its log differing only in the anchor
and the offset; a run with no seed stops at the load.

**Live check (2026-12-22, local only).** The framework's local stack runs a V2 bundle end to end: local stores, the
local gateway and agent sandboxes on Docker, nothing on AgentEnvHub. The smoke bundle was the V2 bundle of one m2r1
episode (Kuril-Kamchatka) written by `desk_tasks.generate`, plus `envs/tsunamisim/env.toml` pointing the server env at
a local image with the season root (`TSUNAMISIM_DATA`), so the registered `tsunamisim` env was left as it is; it was
capped (session `max_turns` 2, `max_tool_calls` 10; the agent's `max_turns` 6, effort low).

- Scripted, through the Episode API with the run's seed, no model ($0), twice (seeds 2026-12-22 and 2027-03-15):
  every page and all 10 tool outputs byte-identical to an in-process env, the first page on the seed's date, the
  agent offered the 11 tools, the four hidden tools and `get_time` refused to it, the hook's two wake-ups and its
  `episode_over` end (turn cap) with the gateway clock advanced, the verifier's grade, the log's `anchor_date` the
  seed's, and the gateway card named `ptwc`.
- No seed (`agent-env task run`, after `agent-env bundle register` into the local store): the run stopped at the load
  (step 2 of 8) with the "not a date" refusal; no agent was deployed.
- A model agent (`agent-env task run --context-json <seed file>`, the framework's default agent Claude Code on
  `anthropic/claude-haiku-5-5` through the LiteLLM proxy): all eight steps ran. The agent's tools were the 11
  `mcp__ptwc__*` (its MCP server `ptwc`, no hidden tool, no `get_time`); the first page and every date it saw were on
  the seed's date (2026-12-22, the run's UTC date; the trajectory does not record the CLI's own date line); the hook
  woke it once and ended the episode at the turn cap; the verifier graded it (0.5, idle: it issued no product before
  the cap). Its recorded trajectory holds no episode id, no "tsunamisim" and no cue word. 10 tool calls, 84k input
  tokens (70k cache reads), 1.3k output: $0.11 at Opus list prices (LiteLLM priced it at $0.003). The key was passed
  by reference (`--litellm-api-key env:...`) and is in no output, log, trajectory or local store file.

The check also found that `.dockerignore` left `src/tsunamisim_v2` out of the build context, so `agent-env tsunamisim
setup` failed since the V2 port; it is fixed, and a test checks every folder the Dockerfile copies is listed.

`scripts/desk_e2e.py` plays the real-event track only (it compares the env's answers with core's own); it refuses a
V2 id.

## The grade and the reward (`grading.py`)

`grade(session)` is `logs.score_session` (contract section 7, decision D1: the 0.3 m advisory on H2, 1 m and 3 m on Z)
plus the reward:

The reward is anchored at idle (decision Q4, 2026-12-17). C_max is C of level 3 in every zone for every scored minute
of the episode, computed by `scoring.score_levels` on the episode's own minute grid.

- **C_idle > 0** (an event where doing nothing costs something), with S_event = 1 - C / C_idle (`reward_basis`
  `anchored_idle`):
  - C ≤ C_idle: reward = 0.5 + 0.5 S_event (idle 0.5, a perfect run 1);
  - C > C_idle: reward = 0.5 (1 - (C - C_idle) / C_max), below 0.5 and falling with the excess cost.
- **Null event** (C_idle = 0: no observed zone reached 0.3 m; S_event is undefined; `reward_basis` `null`):
  reward = 1 - C / C_max. Staying silent scores 1; always-max scores about 0 (R1 on Chignik 2021: 0.000696, its
  products start one minute after the page).

The reward lies in [0, 1] with no clipping: a policy's miss cost is at most idle's (C_idle) and its false-alarm cost
at most always-max's (C_max, which misses nothing), so C ≤ C_idle + C_max. `grading.reward` clamps only rounding
residue (1e-5) and raises on anything larger. Worked numbers (C_idle 10, C_max 100): C 0 gives 1, 5 gives 0.75, 10
gives 0.5, 60 gives 0.25, 110 gives 0. On Haida Gwaii 2012 (an advisory, C_idle 11.83, C_max 52.11) level 3
everywhere from the first minute scores 0.5 C_idle / C_max = 0.113. This rule is this wrapper's choice; the
leaderboard reports skill S (contract section 7).

**A simulated season's episode** (world `v2t1`) is rewarded by the main score instead (`reward_basis` `main_score`,
scoring version `v3-score-1`, decided 2026-12-29; [`CONTRACT-v3.md`](CONTRACT-v3.md) section 6):

    reward = clip(1 − R / max(R_idle, 1), 0, 1)

R is the expected-cost regret of the session's levels against the episode's final label, R_idle idle's, both over
the session's scored minutes (a label with the seismic desk starts at minute 2, the session at minute 3: minute 2 is
left out). The oracle scores 1; idle scores 0 when R_idle ≥ 1. `grading.main_score` computes it with
`tsunamisim_v2.regret.scored_regret`, the code `v2_season_report.py play` and `score-logs` use, so the reward equals
the play row's score for the same levels. The label is `<labels>/<episode id>.npz`, the labels directory being the
env's `labels_dir` or `$TSUNAMISIM_LABELS` (an unpacked season's `oracle/` directory). It sits in the env's container,
beside the season root, and no agent tool reads it. Without it the grade refuses (a ToolError naming
`TSUNAMISIM_LABELS`) rather than fall back to the anchored reward. The grade keeps C, C_idle, C_max, S_event and the
full score as secondary fields, and adds `main_score` {`score_version`, R, R_idle, `minutes_cut`, score, `score_raw`
(before the floor at 0), `label_sha256`}. Real events keep the anchored reward above. Which tasks a season's bundle holds
(the main set and the quiet tasks) is `scripts/v3_select_tasks.py --tasks-out`: plain id lists, no flag
([`v3/model-runs.md`](v3/model-runs.md), "The main score").

The verifier (`tsunamisim-verifier`) returns one weight-1 row, criterion `tsunamisim`, score = reward,
`result` true when the run beats idle (S_event > 0; C = 0 on a null event), metadata = the grade (S_event, C, miss,
fa, C_idle, C_max, fa_zone_hours, stratum, reward, reward_basis and the full score), with the episode log beside it,
and weight-0 rows S_event, C, miss and fa. On a simulated episode (`main_score`) `result` is true when R < R_idle, and
the weight-0 rows R, R_idle and `score_raw` come first. The task aggregates with `weighted_average`, which records
the reward unchanged.

## The hook (`artifacts/tsunamisim-hook/hook.py`)

A framework post-turn hook (`post_turn(turn, params)`; params `env_id`, `role`, both optional). After each agent turn:
`next_wakeup` as the hook role; advance the gateway clock to `advance_utc` (`urn:agentenv:clock/v1` `advance`, only
forward, only when armed); `advance_to(advance_utc, reply)`. It returns `{"message": digest}` (the agent's next user
message, the digest core's runner gives a model at that wake-up) and records `{at, session_turn, reasons}`. When the
desk has nothing left (horizon, turn cap or tool cap) it records `{end: "episode_over", end_reason}` and returns
`{"end": "episode_over"}`; if the episode ended inside the turn, it first hands the reply to `advance_to` at the
desk's own time so the turn keeps its note. After the conversation's last turn (`turn.last`, at
`max_conversation_turns` = 120, the session's turn cap) it runs the desk to its end without waking anyone and returns
None, so every episode is graded whole. Stdlib only.

## Tasks and bundle (`desk_tasks.py`, `bundles/tsunamisim/`)

One task per event, 18 in all (7 dev, 1 showcase, 10 eval), written by `scripts/desk_tasks.py` (or
`agent-env tsunamisim tasks`). The step DAG is GridSim desk's:

1. `deploy_env` `tsunamisim`
2. `apply_server_config`: `urn:tsunamisim:load-event/v1` with `{event_id}`
3. `modify_env_tool_access`: enable `next_wakeup`, `advance_to`, `episode`, `grade` for role `hook`
4. `modify_env_tool_access`: disable the gateway's `get_time` for role `default`
5. `deploy_agent` (the framework's default agent; `--agent <id>` writes `a2a_agent_id`) with
   `builtin_tools: {"disable": "*"}`, `web_tools: false`, `peer_tools: false` (no internet, above), and with
   `--egress-allow HOST ...` a `network_policy` allowlist
6. `sync_env_clock`: the page time, `virtual_seconds_per_real_second` 0, `tolerate_missing_sync_time` false
7. `prompt_agent`: core's system prompt (`prompt.system_prompt(zones, settings)`), the page digest as the prompt (a V2
   episode: p6-v2t1 and its first page through the presentation layer, "V2 episodes" above),
   `max_conversation_turns` 120 (the session's `max_turns`), `model_params {max_tokens: 8192}`, `effort` high,
   `timeout_seconds` 21600, and `post_turn_hooks [{file_artifact_id: tsunamisim-hook, params: {env_id: tsunamisim}}]`
8. `env_outcome_verifier`: `tsunamisim-verifier`, `verifier_id` tsunamisim, `score_aggregator` weighted_average

A V2 episode's task differs in a few places ("V2 episodes" above): every step addresses the bundle's env `ptwc` (the
load still goes to the `tsunamisim` server inside it), the first page and the load carry the run seed's `<ptwc_date>`
and `<ptwc_next_date>` (the load as `anchor_date` and `next_date`), the prompt_id is `ptwc-<hash>`, and the hook has
no params (it finds the one env). Its bundle adds `envs/ptwc/env.toml`.

The task embeds the system prompt and the page digest, so the bundle must be rewritten whenever `prompt.py`, the
session's digest or data/v1 change (`tests/test_agentenv.py::test_bundle_matches_the_generator` fails until it is).
Nothing is registered on a hub.

## Image

`Dockerfile`: python:3.12-slim; pip installs agentenv-framework-protocol 0.1.370, fastmcp 3.4.8, mcp 1.30.0,
pydantic 2.13.5, numpy 2.4.6 and scipy 1.17.1 (numpy and scipy pinned to the dev venv's, so the container's floats
match the in-process shadow); copies data/v1 to `/app/tsunamisim_core/data/v1` (where `paths.data_root` finds the
packaged copy), data/LICENSE, LICENSE and NOTICE, and the three packages (`tsunamisim_core`, `tsunamisim_v2` for the
presentation layer, `agentenv_tsunamisim`); a V2 season's root is added as a volume or a COPY, with `TSUNAMISIM_DATA`
pointing at it, and its labels likewise, with `TSUNAMISIM_LABELS` pointing at them (the grade needs them); runs as uid 1000 `tsunamisim`; exposes 18765;
`CMD python -m agentenv_tsunamisim.server`. Built 2026-12-16 for linux/arm64: 730 MB (342 MB pip layer, 74 MB data).
The image carries data under CC BY-NC 4.0 (IOC gauges and the truth derived from them): publishing it publicly
redistributes that data under those terms.

## Running it

```sh
uv pip install --python .venv/bin/python -e '.[agentenv,dev]' 'agentenv-framework>=0.9.1706'   # post_turn_hooks + clock advance
.venv/bin/python -m pytest tests/test_agentenv.py -q              # in process, no Docker
agent-env tsunamisim setup                                         # Docker: build + register env `tsunamisim` (local stores)
.venv/bin/python scripts/desk_e2e.py --event 2021-03-04-kermadec --policy R3
.venv/bin/python scripts/desk_tasks.py                             # rewrite bundles/tsunamisim
agent-env run bundles/tsunamisim --task 2021-03-04-kermadec        # a model agent: needs a model endpoint
# V2: an image with the season root (TSUNAMISIM_DATA) and labels (TSUNAMISIM_LABELS), the season's tasks, and a run
# with the run's seed
.venv/bin/python scripts/desk_tasks.py --data-root <season>/root --out <bundle>
agent-env bundle register <bundle>                                 # local stores
.venv/bin/python scripts/desk_tasks.py --seed-out seed.json         # today's date (UTC)
agent-env task run --id <bundle>-<episode id> --context-json seed.json
```

`agent-env run ... --dry-run` on the bundle (env registered locally) passes every check but the last: the tasks'
`deploy_agent` uses the framework's default agent, which needs `LITELLM_BASE_URL` or `[model] base_url`. No model run
was made for this wrapper.

`scripts/desk_e2e.py` plays one task through the framework's Episode API with a scripted reference policy (R0 to R3,
no model) and a shadow Session in lockstep, and fails on any byte difference in a tool output or a prompt, a wrong tool
list, a wake-up the hook missed, or a grade or episode log that differs from the shadow's.

## Checks (2026-12-16; engine as of that day, calibration still in progress, so scores are not final)

These checks predate the anchored reward and the tool budget (2026-12-17): their reward column is the old reward
(S_event, recorded clipped to [0, 1]) and Maule's `tool_cap` end was the old 400-call cap. Under the anchored reward
the fixture R3 row would read 0.992144 (0.5 + 0.5 x 0.984288), which `tests/test_agentenv.py` checks.

The numbers below predate the 2026-12-17 fixes (80-turn cap, wake-up merging with look-ahead, gauge alarms gated by
`travel_times.json`, truth before the pre-event control window) and were not re-measured; the tests check parity
with a shadow Session, not these values. On the current truth Kermadec 2021 is a null event, so its reward now
follows the null-event rule.

In process (`tests/test_agentenv.py`, a stand-in gateway with a frozen clock), byte-identical to the shadow Session and
to core's own `run_policy`:

| event | policy | turns | calls | S_event | C | reward | end |
|---|---|---|---|---|---|---|---|
| SYNTHETIC fixture | R3 | 15 | 24 (39 incl. end_turn) | 0.984288 | 0.19 | 0.984288 | horizon |
| 2021-03-04-kermadec | R3 | 42 | 68 (110) | -0.391899 | 12.099083 | -0.391899 | horizon |

Also in process: the hard stop reached inside a turn (fixture, `max_tool_calls` 12, `tool_cap_grace` 3), the
conversation's last turn
running the desk to its end, the 40-call turn cap, role gating, load and clock refusals, the verifier's rows through a
stand-in `/step`, and the null-event reward (Chignik 2021: R0 1.0, R1 0.000696).

End to end on the local gateway (Docker image v2, `scripts/desk_e2e.py`, 0 problems each; every tool output and
prompt byte-identical to the shadow, the hook's wake-ups equal to the shadow's, grade and episode log equal):

| event | split | policy | turns | calls | end | reward (basis) | recorded score | wall |
|---|---|---|---|---|---|---|---|---|
| 2021-03-04-kermadec | dev | R3 | 42 | 68 | horizon | -0.391899 (S_event) | 0.0 (clipped) | 45.2 s |
| 2021-07-29-chignik | dev | R3 | 47 | 54 | horizon | 0.995523 (null) | 0.995523 | 49.7 s |
| 2010-02-27-maule | dev | R3 | 57 | 344 | tool_cap | 0.824216 (S_event) | 0.824216 | 53.0 s |
| 2025-07-29-kamchatka | eval | R2 | 59 | 86 | horizon | 0.084482 (S_event) | 0.084482 | 51.2 s |

These scores come from scripted reference policies (no model) and are plumbing checks, not results; Kermadec R3's C
(12.10) differs from runs/refs-pre (19.33) because the engine has changed since that run.
