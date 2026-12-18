<div align="center">

<h1>TsunamiSimEnv: work the Pacific Tsunami Warning Center desk</h1>

<h3>The duty scientist's desk during a real Pacific tsunami, replayed from archived earthquake solutions, warning-centre bulletins, DART buoys and tide gauges on their real clock, and scored zone by zone, minute by minute, against what the gauges measured</h3>

<a href="https://huggingface.co/datasets/earakely-scale/TsunamiSimEnv-AgentEnv"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-TsunamiSimEnv--AgentEnv-4F46E5?style=for-the-badge&labelColor=1a1a1a" alt="Dataset" height="32"></a>
<a href="https://huggingface.co/spaces/earakely-scale/TsunamiSimEnv-AgentEnv"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Space-Episode%20replays-FFD21E?style=for-the-badge&labelColor=1a1a1a" alt="The viewer Space" height="32"></a>
<a href="https://www.agentenvframework.com"><img src="https://img.shields.io/badge/framework-AgentEnv-6f42c1?style=for-the-badge&labelColor=1a1a1a" alt="AgentEnv Framework" height="32"></a>
<a href="NOTICE"><img src="https://img.shields.io/badge/license-Apache--2.0%20%C2%B7%20data%20per%20source-blue?style=for-the-badge&labelColor=1a1a1a" alt="Licence: code Apache-2.0, data under each source's terms" height="32"></a>
<img src="https://img.shields.io/badge/EXERCISE-not%20a%20warning%20service-b91c1c?style=for-the-badge&labelColor=1a1a1a" alt="Exercise only: not a warning service" height="32">

</div>

---

TsunamiSimEnv is an environment plugin for the [AgentEnv Framework](https://www.agentenvframework.com), Scale AI's
open-source framework for building RL environments. It seats a language-model agent at the desk of the Pacific Tsunami
Warning Center (PTWC) during a real earthquake:

- **The duty scientist's call.** The agent is PTWC's duty scientist, paged 3 minutes after a real earthquake. For each
  of 46 coastal forecast zones around the Pacific it sets a threat level: none, advisory (0.3 to 1 m), warning (1 to
  3 m) or major warning (over 3 m). It can raise, lower or cancel any zone at any time.
- **A real event, replayed.** Each of the 29 events (2006 to 2026) is rebuilt from archived data, and each item appears
  at the minute it was public: USGS ComCat earthquake solutions as they were revised, the National Tsunami Warning
  Center's (NTWC) bulletins, DART bottom-pressure records on their transmission schedule, and tide gauges with each
  station's reporting delay. PTWC's own products and solutions are never shown: the agent has to make PTWC's call.
- **Time moves on its own.** The virtual clock is frozen while the agent works, and every tool call costs virtual
  time. When the agent ends its turn the clock jumps to the next wake-up: a new solution or bulletin, a DART trigger,
  a gauge alarm, a reminder the agent set, or an hour later. Every episode runs to origin + 24 h.
- **Scored against the gauges.** A deterministic verifier scores every zone and minute against what the zone's tide
  gauge recorded. A missed hazard costs what the late warning could no longer protect; a false alarm costs a small
  amount per minute. Skill S is 0 for doing nothing and 1 for a clairvoyant, and PTWC's real products are scored by the
  same code.
- **EXERCISE only.** TsunamiSimEnv is a research simulation, not a warning service. Every product an agent issues is
  stamped `EXERCISE EXERCISE EXERCISE`.

One code path, `tsunamisim_core`, holds the session, the tools, the truth processor, the forecast engine, the scorer and
the reference policies; the runner, the shell CLI and the viewer use it and never re-implement it. The binding spec is
[`docs/CONTRACT-v1.md`](docs/CONTRACT-v1.md).

**Contents:** [Quick start](#quick-start) · [Results](#results) · [The desk](#the-desk) · [Scoring](#scoring) ·
[References](#references) · [Data sources and licences](#data-sources-and-licences) · [Known gaps](#known-gaps) ·
[Repository layout](#repository-layout) · [Development](#development) ·
[Licence and attribution](#licence-and-attribution) · [Roadmap](#roadmap)

## Quick start

Everything runs in process on the data committed under `data/v1/` (Python 3.11); only a model run needs the network,
for its endpoint:

```bash
git clone https://github.com/earakely-scale/agentenv-tsunamisim-plugin
cd agentenv-tsunamisim-plugin
uv venv --python 3.11 .venv
uv pip install -e '.[dev]'
.venv/bin/python -m pytest tests -q --ignore=tests/test_collector.py
```

Run the reference policies on every event and print the skill table (episode logs go to `runs/refs/episodes/`, one
results row per episode to `runs/refs/results.jsonl`):

```bash
for p in R0 R1 R2 R3 R5 clairvoyant; do
  .venv/bin/python scripts/run_episode.py --policy $p --split dev,eval,showcase --run refs
done
.venv/bin/python scripts/score_run.py runs/refs
```

Run a model behind any OpenAI-compatible chat-completions endpoint with tool calling. The key is read from
`TSUNAMI_API_KEY` and is never printed or logged; a local server (`--base-url http://localhost:8000/v1`) needs none:

```bash
export TSUNAMI_API_KEY=...
.venv/bin/python scripts/run_episode.py --model <model> --base-url https://<endpoint>/v1 \
    --split eval --run my-model --parallel 4      # also --reasoning-effort, --temperature, --max-completion-tokens
.venv/bin/python scripts/score_run.py runs/my-model
```

A shell-driven agent (a coding agent, or you) can work one episode one command at a time with `scripts/desk_cli.py`.
`--dir` holds only `state.json` (the event, the run options and the agent's actions so far; every command rebuilds the
session by replaying them), the system prompt and the tool definitions. Nothing it prints reveals truth or a score:
`finish` writes the scored log to `--score-out`, which must lie outside `--dir`, and prints only `{"finished": true}`.
For a scored run the harness picks the event and the directory, and keeps `data/v1` and the script out of the agent's
reach:

```bash
.venv/bin/python scripts/desk_cli.py start --event 2021-03-04-kermadec --dir /tmp/ep   # pages the agent
.venv/bin/python scripts/desk_cli.py prompt --dir /tmp/ep                              # the system prompt
.venv/bin/python scripts/desk_cli.py tool forecast '{"use_dart": true}' --dir /tmp/ep
.venv/bin/python scripts/desk_cli.py tool issue_product \
    '{"levels": {"NZ-KERMADEC": 1}, "headline": "Tsunami advisory for the Kermadec Islands"}' --dir /tmp/ep
.venv/bin/python scripts/desk_cli.py end-turn --dir /tmp/ep                            # the next wake-up
.venv/bin/python scripts/desk_cli.py finish --dir /tmp/ep --score-out /tmp/harness/ep.json  # scored log (harness)
```

Published results are on the [Hugging Face dataset](https://huggingface.co/datasets/earakely-scale/TsunamiSimEnv-AgentEnv),
and the [viewer Space](https://huggingface.co/spaces/earakely-scale/TsunamiSimEnv-AgentEnv) replays episodes from
their logs.

## Results

<!-- RESULTS -->
Every number below comes from episodes in the [dataset](https://huggingface.co/datasets/earakely-scale/TsunamiSimEnv-AgentEnv)
(`runs/`), scored by `tsunamisim_core.scoring` version v1c-1, with the adopted weights (decision D2: costs in
deaths-equivalent, de). The models ran on 2026-12-17 and 2026-12-18 through an OpenAI-compatible endpoint with
`scripts/run_episode.py`, reasoning effort high, prompt version p5, a budget of 1000 tool calls and no internet. Each
model played all 29 events once, then the 19 eval events twice more. The references are `runs/refs-v1c`.

**Held-out events (eval: 19 events, 2007-2026; 4 threat, 3 advisory, 12 null).** S is pooled skill,
1 − ΣC / ΣC(idle): 1 is the clairvoyant, 0 is doing nothing, and below 0 is worse than doing nothing. "Mean S,
non-null" averages per-event S (each clipped at −1) over the 7 events where doing nothing has a cost. The model rows
give the mean of 3 runs, with the range in brackets.

| Player | S (pooled) | Mean S, non-null | False-alarm cost on null events (de) | Recent S (10 events from 2025) |
|---|---:|---:|---:|---:|
| Clairvoyant (knows truth) | 1.000 | 1.000 | 0.00 | 1.000 |
| Claude Opus 5.5, 3 runs | 0.525 (0.484–0.547) | −0.017 (−0.030 to −0.001) | 0.11 (0.03–0.16) | 0.014 (−0.074 to 0.173) |
| GPT-6.1 Terra, 3 runs | 0.058 (−0.026 to 0.104) | −0.620 (−0.666 to −0.541) | 3.00 (2.00–4.43) | −1.334 (−1.695 to −1.106) |
| R0: idle | 0.000 | 0.000 | 0.00 | 0.000 |
| R3: forecast rule (SIFT-lite) | −0.170 | −0.120 | 0.00 | 0.106 |
| R2: magnitude rule | −2.728 | −0.536 | 4.72 | −8.024 |
| R5: PTWC's real products | −3.660 | −0.885 | 19.58 | −12.318 |
| R1: always level 3 | −153.6 | −1.000 | 7224.14 | −462.5 |

**Dev events (9, 2006-2021; the forecast was calibrated on them, so R3 is in-sample) and showcase (Tohoku 2011).**
One run per model.

| Player | Dev S | Dev mean S, non-null | Dev false-alarm cost on null | Tohoku S |
|---|---:|---:|---:|---:|
| Claude Opus 5.5 | 0.460 | −0.006 | 0.00 | 0.793 |
| GPT-6.1 Terra | −1.880 | −0.959 | 0.39 | 0.802 |
| R3 | 0.312 | 0.133 | 0.00 | 0.216 |
| R5 | −15.147 | −1.000 | 4.62 | −0.027 |
| R2 | −23.331 | −0.750 | 10.32 | 0.012 |

How to read this:
- **Claude is the only player other than the clairvoyant above idle on eval, in all three runs.** It gets about
  halfway to the clairvoyant. That is all on the three big threats (S on threat events 0.51–0.58). On the advisory
  events, where doing nothing costs almost nothing, it loses (S advisory about −9), so its mean per-event S is about 0.
- **Terra still warns widely, and with measured costs that no longer pays.** It misses less than Claude (eval misses
  18.5 de against 24.0 de) but pays 45.2 de in false alarms against 8.1 de. On Kamchatka 2025 it paid 13 to 23 de in
  false alarms, against an idle cost of 13.7 de. Under the placeholder weights of the first V1 runs Terra led
  (0.89 against 0.73). The D2 weights make a needless warning hour far more expensive, which reverses the order.
- **Every reference other than the clairvoyant is below idle on eval**, PTWC's real products included (−3.66). Those
  products put many zones at threat level, and each needless zone-hour costs what an evacuation there costs. 39 of
  the 46 zones are outside the United States, and they carry about 90% of every player's false-alarm cost (R5: 276 of
  299 de). Every player's level there is scored as if the country carried it out. For PTWC that overstates the cost:
  there PTWC's message is advice, and the national
  centre decides whether to evacuate.
- **A few events carry the pooled score.** Illapel 2015 holds 68% of the eval idle cost and Kamchatka 2025 20%. Read
  the pooled S together with the mean non-null S and the false-alarm cost on null events. On the 10 events from 2025
  on, with one threat, Claude (0.01, mean of 3 runs) does no better than the forecast rule R3 (0.11).
- **The ranking holds under most of the uncertain weight choices.** Re-scoring the same logs (dataset card, "Weight
  sensitivity"): with false-alarm costs at their 95th percentile every player but the clairvoyant is below idle, and
  Claude still ranks above Terra and every other reference; with a precaution multiplier of 3 on misses, or β at 0.3
  or 0.8, Claude stays first. Only with false-alarm costs at their 5th percentile (× 0.068) does Terra move ahead:
  0.68–0.69 against 0.60–0.65.
  This is only indicative, because agents told of other costs would act differently.
- **Recall cannot be tested on outcomes yet.** Both models' training cutoffs are June 2026. Since then the eval set
  has only one event, Rat Islands 2026-11-30, and nothing happened there. The recall probe (no tools, from memory)
  finds that Claude gives PTWC levels for every event up to December 2025 (level recall 0.59 over the baseline) and
  declines every 2026 event. Terra declines nearly everything. The agent had no internet in any episode.
- **No episode hit a cap.** The most tool calls in one episode was 988 (Terra, Kamchatka 2025, under the budget of
  1000) and the most turns was 92. Two Terra episodes failed on a proxy error and were run again; they are counted
  once, from the second attempt. `docs/runner.md` describes the retry.
<!-- /RESULTS -->

## The desk

### Events

29 real earthquakes in three splits, assigned on 2026-12-17 by the rule in
[`docs/data-events.md`](docs/data-events.md) section 4 (`scripts/split_events.py`):

- **dev** (9) is the only split anything may be calibrated or tuned on.
- **showcase** is 2011 Tohoku, a blinded showcase that never appears in a headline.
- **eval** (19) holds 9 historical events and every event from 16 July 2025 on. Those 10 recent events are also
  reported as their own "recent" slice.

The results above were run on the original 18 events with the earlier split (7 dev, 10 eval), before 11 historical
events were added (³ below), and scored with the V1 placeholder weights, before the measured costs were adopted
([Scoring](#scoring)). The current reference results on all 29 events (`runs/refs-v1c`, truth v1b-2, scoring v1c-1)
are in [`docs/runner.md`](docs/runner.md). The truth columns come from each event's `truth.json`: a zone (of 46) is observed when its gauge
recorded at least 90% of the first 6 hours of its window, which opens 30 min before the expected arrival, and the
record passes the quality checks ([Scoring](#scoring), [Known gaps](#known-gaps)).

| Event | Origin (UTC) | Mw | Split | First solution | Zones observed | Zones with H2 ≥ 0.3 m | Max H2, m (zone) | Max Z, m (zone) | Stratum |
|---|---|---:|---|---|---:|---:|---|---|---|
| Kuril Islands | 2006-11-15 11:14 | 8.3 | dev³ | +16.8 min, NTWC bulletin¹ | 8 | 3 | 0.802 (HI-KAHULUI) | 0.816 (HI-KAHULUI) | advisory |
| Pisco, Peru | 2007-08-15 23:40 | 8.0 | eval³ | +14.1 min, NTWC bulletin¹ | 8 | 1 | 0.338 (HI-HILO) | 0.345 (HI-HILO) | advisory |
| Samoa | 2009-09-29 17:48 | 8.1 | eval³ | +13.8 min, NTWC bulletin¹ | 31 | 5 | 2.030 (AS-PAGOPAGO) | 2.164 (AS-PAGOPAGO) | threat |
| Maule, Chile | 2010-02-27 06:34 | 8.8 | eval | +14.8 min, NTWC bulletin¹ | 28 (2 censored) | 18 | 1.905 (CL-VALPARAISO) | 2.505 (CL-VALPARAISO) | threat |
| Tohoku, Japan | 2011-03-11 05:46 | 9.1 | showcase | +11.6 min, NTWC bulletin¹ | 31 (1 censored) | 24 | 1.985 (HI-KAHULUI) | 3.353 (JP-SANRIKU) | threat |
| Haida Gwaii, Canada | 2012-10-28 03:04 | 7.8 | dev | +2.9 min, NTWC bulletin¹ | 39 | 4 | 0.762 (HI-KAHULUI) | 0.770 (HI-KAHULUI) | advisory |
| Santa Cruz Islands | 2013-02-06 01:12 | 8.0 | dev³ | +10.0 min, NTWC (ComCat) | 35 | 2 | 0.448 (NC-LOYALTY) | 0.315 (VU-EFATE) | advisory |
| Iquique, Chile | 2014-04-01 23:46 | 8.2 | dev | +9.8 min, NTWC (ComCat) | 39 | 6 | 2.084 (CL-IQUIQUE) | 1.827 (CL-IQUIQUE) | threat |
| Iquique M7.7 aftershock | 2014-04-03 02:43 | 7.7 | dev³ | +10.0 min, NTWC (ComCat) | 37 | 0 | 0.230 (CL-COQUIMBO) | 0.494 (JP-SANRIKU) | null |
| Illapel, Chile | 2015-09-16 22:54 | 8.3 | eval | +7.6 min, NTWC (ComCat) | 33 (1 censored) | 10 | 3.425 (CL-COQUIMBO) | 4.614 (CL-COQUIMBO) | threat |
| Muisne, Ecuador | 2016-04-16 23:58 | 7.8 | eval³ | +8.6 min, NTWC (ComCat) | 39 | 0 | 0.229 (EC-LIBERTAD) | 0.286 (EC-LIBERTAD) | null |
| Kaikoura, New Zealand | 2016-11-13 11:02 | 7.8 | dev³ | +11.8 min, NTWC (ComCat) | 31 | 0 | 0.181 (CL-IQUIQUE) | 0.264 (KI-KIRITIMATI) | null |
| New Ireland, Papua New Guinea | 2016-12-17 10:51 | 7.9 | eval³ | +9.9 min, NTWC (ComCat) | 31 | 0 | 0.092 (HI-KAHULUI) | 0.237 (EC-LIBERTAD) | null |
| Simeonof, Alaska | 2020-07-22 06:12 | 7.8 | dev | +7.5 min, NTWC (ComCat) | 35 | 0 | 0.108 (CL-TALCAHUANO) | 0.127 (CL-TALCAHUANO) | null |
| Loyalty Islands | 2021-02-10 13:19 | 7.7 | eval³ | +11.1 min, NTWC (ComCat) | 31 | 0 | 0.195 (NC-LOYALTY) | 0.236 (PF-MARQUESAS) | null |
| Kermadec Islands | 2021-03-04 19:28 | 8.1 | dev | +10.2 min, NTWC (ComCat) | 38 | 0 | 0.218 (PF-MARQUESAS) | 0.234 (EC-LIBERTAD) | null |
| Chignik, Alaska | 2021-07-29 06:15 | 8.2 | dev | +4.2 min, Alaska EQ Center (ComCat) | 34 | 0 | 0.191 (CL-RAPANUI) | 0.221 (CL-RAPANUI) | null |
| Michoacan, Mexico | 2022-09-19 18:05 | 7.6 | eval³ | +6.1 min, NTWC (ComCat) | 42 | 2 | 0.813 (MX-MANZANILLO) | 0.876 (MX-MANZANILLO) | advisory |
| Hinatuan, Mindanao | 2023-12-02 14:37 | 7.6 | eval³ | +9.8 min, NTWC (ComCat) | 38 | 0 | 0.221 (CL-IQUIQUE) | 0.287 (CL-IQUIQUE) | null |
| Sand Point, Alaska | 2025-07-16 20:37 | 7.3 | eval | +5.2 min, NTWC (ComCat) | 44 | 0 | 0.263 (CL-RAPANUI) | 0.201 (MX-GUERRERO) | null |
| Kamchatka foreshock | 2025-07-20 06:49 | 7.4 | eval | +13.7 min, NTWC (ComCat) | 45 | 0 | 0.118 (PE-CALLAO) | 0.165 (CL-TALCAHUANO) | null |
| Kamchatka | 2025-07-29 23:24 | 8.8 | eval | +11.2 min, NTWC (ComCat) | 45 | 25 | 1.743 (HI-KAHULUI) | 1.620 (CL-TALCAHUANO) | threat |
| Kamchatka M7.8 aftershock | 2025-09-18 18:58 | 7.8 | eval | +9.4 min, NTWC (ComCat) | 41 | 0 | 0.275 (HI-KAHULUI) | 0.331 (HI-KAHULUI) | null |
| Davao Oriental | 2025-10-10 01:43 | 7.4 | eval | +12.1 min, USGS (ComCat) | 36 (1 censored) | 0 | 0.114 (PH-MINDANAO) | 0.342 (MX-GUERRERO) | null |
| Off Aomori, Japan | 2025-12-08 14:15 | 7.6 | eval | +15.3 min, NTWC (ComCat) | 38 | 0 | 0.156 (JP-SANRIKU) | 0.216 (CL-IQUIQUE) | null |
| Tonga intermediate-depth | 2026-03-24 04:37 | 7.5 | eval | +9.8 min, USGS (ComCat) | 34 | 0 | 0.082 (JP-KII) | 0.117 (FM-POHNPEI) | null |
| Off Sanriku, Japan | 2026-04-20 07:52 | 7.4 | eval | +19.0 min, USGS (ComCat) | 38 | 0 | 0.167 (JP-SANRIKU) | 0.296 (JP-SANRIKU) | null |
| Sarangani, Mindanao | 2026-06-07 23:37 | 7.8 | eval | +19.3 min, USGS (ComCat) | 41 | 1 | 0.621 (PH-MINDANAO) | 0.667 (PH-MINDANAO) | advisory |
| Rat Islands, Aleutians | 2026-11-30 03:07 | 7.4 | eval | +11.8 min, USGS (ComCat)² | 43 | 0 | 0.297 (CL-RAPANUI) | 0.395 (CL-RAPANUI) | null |

"First solution" is the first earthquake solution the agent can see, in minutes after the origin, and who computed
it. ¹ ComCat re-released every solution of the 2006 to 2012 events in 2014 or later, so for these six the agent
gets the earthquake parameters printed in NTWC's bulletins, released at each bulletin's issue time. ² An earlier NTWC
solution has a ComCat release time equal to the earthquake's own time, which is not a real publication time, so the
session never shows it (see [Known gaps](#known-gaps)). Stratum: **threat** when some observed zone had a crest
Z ≥ 1 m, **advisory** when none did but some zone had H2 ≥ 0.3 m, **null** otherwise. Dev is 1 threat, 3 advisory
and 5 null; eval is 4 threat, 3 advisory and 12 null. In the recent slice of eval, Kamchatka 2025 is the only threat
event and Sarangani 2026 the only advisory event; the other eight are null events, where the right call is to stand
down early. ³ Added on 2026-12-17. The forecast calibration uses every dev event and nothing else. The 2006 and 2007
events have gauge records for 8 zones only (the CO-OPS zones and
Palau), so their other zones are not scored ([`docs/data-events.md`](docs/data-events.md),
[`docs/data-sealevel.md`](docs/data-sealevel.md)).

### Zones

46 forecast zones, each scored through one gauge: the five Hawaii zones (Hilo, Kawaihae, Kahului, Honolulu,
Nawiliwili), where PTWC issues domestic warnings and advisories, plus Pago Pago and Apra Harbor, all on NOAA CO-OPS
gauges; and 39 international zones on IOC Sea Level Station Monitoring Facility gauges, from Kamchatka, the Kurils and
Japan through the Philippines, Indonesia and the South Pacific to Mexico, Central America, Colombia, Ecuador, Peru and
Chile. Their `country` keys map PTWC's real threat messages onto them. Another 16 CO-OPS gauges can be read but are
never scored: 13 on the US West Coast and in Alaska (NTWC's area) and Midway, Wake and Kwajalein. Each zone carries
its exposure (E1 beach and harbour users, E2 people in the standard evacuation zone, E3 in the maximum-class zone) and
the scoring costs built from it (`M_de`, `A_de_per_hour`; [Scoring](#scoring)), which `list_zones` returns. NZ-KERMADEC
has no exposure, so its levels cost nothing.

### Tools

| Tool | Clock cost | What it returns |
|---|---:|---|
| `get_situation()` | 0.5 min | virtual time, minutes since origin, the latest solution, levels in effect, the next scheduled wake-up |
| `get_earthquake()` | 0.5 min | every earthquake solution released so far (origins, moment tensors, finite faults), oldest first |
| `get_bulletins(since?)` | 0.5 min | NTWC's bulletins released so far, with their text (cut after 6,000 characters) |
| `list_zones()` | free | every zone: region, country, coordinates, its gauge and its ETA from the current source |
| `get_gauge(gauge_id, minutes=180)` | 0.5 min | visible tide-gauge samples at up to 1-min resolution: raw level, predicted tide, residual; and the gauge's noise level `pre_event_sigma_m` (σ of the visible residual over the 24 h before the origin) |
| `list_gauges(zone_id?, region?)` | free | every gauge, scored or not, with its zone, ETA and last visible sample; optionally only one zone's or one region's |
| `get_dart(station, minutes=180)` | 0.5 min | visible DART samples: water-column height and a residual de-tided on pre-event data only |
| `list_darts()` | free | DART stations with ETA, trigger (event-mode) state and last visible sample |
| `forecast(use_dart=true)` | 2 min | per zone: ETA, median half-swing and crest, log-error σ, P(≥ 0.3 m), P(≥ 1 m), P(≥ 3 m); optionally scaled by visible DART data |
| `issue_product(levels, headline)` | 1 min | sets the listed zones' levels (0 to 3) from its issue time; other zones keep theirs; stamped EXERCISE |
| `set_reminder(minutes)` | free | a wake-up in 5 to 240 min, replacing the hourly one; new data still wakes the agent sooner |
| `end_turn()` | free | ends the turn; the clock jumps to the next wake-up |

ETAs and forecasts use the current source: the magnitude of the released solution with the most reliable magnitude
type (Mww, Mw, Mwc, Mwb, Mwr over Mi and Mwp over M over the rest, such as ml; the latest of the best rank), at the
latest hypocentre (never a moment-tensor centroid or a finite-fault product), with the latest moment tensor's
mechanism. If the engine fails, ETAs are reported as unavailable. Wake-up causes are a new solution, a new bulletin, a
DART trigger (announced 3 min after the trigger, when its first event-mode sample is released), a gauge alarm, the
agent's reminder, or 60 min after the last wake-up. A gauge alarm is the gauge's visible residual first reaching
0.1 m from 30 min before its expected arrival, with the ETA computed from the first released solution that has a
location and a magnitude, and never raised before that solution's release. The agent wakes at the first pending
cause, but never sooner than 10 min after its last wake-up, and the wake time never depends on a later release. An
episode allows 120 turns and a budget of 1000 tool calls, past which only `issue_product` runs, and every wake-up
message says how many calls are used; the model runner and the AgentEnv server end a turn after 40 calls.

The `forecast` tool is TsunamiSimEnv's own engine ("SIFT-lite", [`docs/forecast-v1.md`](docs/forecast-v1.md)), not
NOAA's SIFT: travel times from a 16-neighbour Dijkstra over a 0.25° ocean grid built from ETOPO 2022; amplitudes from a
scaling-law source with the mechanism of both nodal planes, spherical spreading, directivity, Green's-law shoaling and
per-zone site factors; lognormal probabilities; and optional rescaling by the DARTs that have seen the wave. Its site
factors and scale are calibrated on dev events only.

## Scoring

**Truth.** For each zone, the zone's gauge record is de-tided and despiked, then read in a 12-hour window that opens
30 min before the expected arrival. H2 is half the largest swing between a crest and the next trough (or the reverse),
the measure for the 0.3 m advisory; Z is the highest crest above the predicted tide, the measure for the 1 m and 3 m
warnings (Decision D1). T_z is the first time the water moved by 0.1 m, and T_end for each threshold is the last time
it was reached, plus 60 min. Zones whose gauge has too little data are not scored; a gauge that failed after reading the
wave scores only the thresholds it saw, and nothing from an hour after it failed. A reading of 0.3 m or more is rejected
when the same processing, run on a no-tsunami control window from origin − 13 h to origin − 1 h, finds at least half of
it on the same gauge (this removes Kermadec 2021's only zone above 0.3 m, CL-VALPARAISO, 0.403 m). A threshold whose
reading lies within three times the gauge's sample-to-sample noise of it is not scored for that zone (truth v1b-1,
scoring v1b-1). A record whose fitted tide is less than half the same gauge's usual tide (a stuck or dead sensor) is
not used, and an IOC sensor whose units the station list does not give is used only if it records the station's tide
at the right scale (truth v1b-2).

**Cost.** Costs are in deaths-equivalent (de): one statistical death, with injuries, lost time and disruption
converted to it at one value of a statistical life (US DOT, $14.2M, 2025). Each zone z has, for each threshold k
(0.3, 1, 3 m), the cost M_zk of a full miss and the cost A_zk of one needless hour at level k or above, on top of the
level below (`M_de` and `A_de_per_hour` in `data/v1/zones.json`). They come from measured costs of needless warnings
and of missed threats and from the people exposed in the zone (decision D2, adopted 2026-12-17;
[`docs/weights-d2.md`](docs/weights-d2.md)). Medians over the zones with exposure: M 0.010, 1.8 and 50 de; A 0.0031,
0.098 and 0.14 de per hour; zones differ by orders of magnitude. Every minute t from the page to origin + 24 h, for
every zone z and threshold k:

- if the wave reached the threshold and the zone's level l_z(t) was below k, that is a miss. Half of the full miss
  (β = 0.5) is for the people not warned before the wave arrives: each minute of lead time counts by how many people it
  lets reach safety, 39.3% of a zone in 15 min, 75.4% in 30 min and everyone in 60 min (departure shares from Miyagi,
  2025), so a level in place an hour ahead avoids all of that half, and earlier minutes add nothing. The other half is
  spread evenly over the minutes from the first wave to T_end. A zone never warned pays exactly M_zk.
- if the level was at or above k when the threshold was never reached, or after T_end, that is a false alarm,
  charged A_zk per hour.

The score is pure expected de, with no precaution premium: holding level k for H hours pays when the chance of
reaching threshold k exceeds A H / (A H + M). In symbols, with Y_z1 = H2, Y_z2 = Y_z3 = Z, m_zk(t) = β [F(L) − F(L − 1)]
before T_z (L the lead in minutes) and (1 − β) / N_post(z, k) for each of the N_post scored minutes from T_z to
T_end(z, k):

$$c_z(t) = \sum_k \Big[M_{zk}\,m_{zk}(t)\,\mathbb{1}(Y_{zk}\ge\theta_k)\,\mathbb{1}(l_z(t)<k) + \tfrac{A_{zk}}{60}\,\mathbb{1}(\lnot ok_{zk}(t))\,\mathbb{1}(l_z(t)\ge k)\Big]$$

$$C = \sum_{z\ \text{observed}} \sum_{t} c_z(t), \qquad S = 1 - \frac{\sum_{\text{events}} C}{\sum_{\text{events}} C_{\text{idle}}}$$

where ok_zk(t) means the threshold was reached and t ≤ T_end. Skill S is pooled over a set of events: 0 is no better
than never issuing, 1 is the clairvoyant, and below 0 is worse than doing nothing. It is reported overall and per
stratum. Null events have C_idle = 0, so they add only false-alarm cost to the pool; their false-alarm cost and
false-alarm zone-hours are reported separately. Because one large event can dominate the pool (Illapel 2015 holds
68% of the eval idle cost and Kamchatka 2025 20%; Iquique 2014 holds 96% of the dev idle cost), the leaderboard also
gives the mean per-event S over events with C_idle > 0, each clipped at −1. The dataset card shows how far the ranking
moves when the false-alarm costs sit at the 5th or 95th percentile of their uncertainty, with a precaution multiplier
of 3 on misses, and with β = 0.3 or 0.8.

## References

Every reference runs through the same session and tools as an agent and is scored by the same code.

| Reference | Rule |
|---|---|
| R0 idle | never issues |
| R1 always-max | level 3 for every zone at the first wake-up, never cancels |
| R2 magnitude rule | doctrine by magnitude: Mw < 7.6 none; 7.6 to 7.8 advisory for zones with an ETA within 3 h; 7.9 to 8.5 warning within 3 h, advisory elsewhere; ≥ 8.6 major warning within 3 h, warning elsewhere; re-evaluated at each new magnitude, each zone cancelled 3 h after its ETA |
| R3 forecast rule | `forecast(use_dart=true)` at every wake-up; each zone gets the level with the lowest expected cost for the minute it takes effect, given the forecast's exceedance probabilities and the zone's costs (threshold k covered when P ≥ A / (A + 60 M m(t)), m(t) the scorer's miss density at the forecast's ETA); it wakes just before that level next changes; cancelled 3 h after its ETA unless its gauge still shows 0.3 m in the last hour |
| R5 PTWC | PTWC's real products for the event, from the NWS archive, mapped to the zones at their real issue times and scored as if every country carried them out. Outside the United States PTWC's messages are advice and the national centre decides, so this charges PTWC for decisions it does not make (decision of 2026-12-18; V2 is to model the national centres) |
| Clairvoyant | knows truth and issues the cheapest level every minute; C = 0, which checks the scorer |

## Data sources and licences

| Source | Used for | Terms | Files |
|---|---|---|---|
| USGS ComCat (every solution version, `includesuperseded`) | earthquake solutions as released | U.S. Government work, public domain; USGS asks for credit | `events.json`, `events/*/comcat_versions.json` |
| NWS PTWC and NTWC text products, from the Iowa Environmental Mesonet's AFOS archive (Iowa State University) | NTWC bulletins shown to the agent; PTWC's products for R5 | U.S. Government work, public domain; archive credited to the IEM | `events/*/bulletins.json`, `operator_raw.json`, `operator.json` |
| NOAA CO-OPS water levels, tide predictions and station metadata | the Hawaii, Pago Pago and Guam zones; the unscored gauges | U.S. Government work, public domain | `events/*/gauges/coops_*.json` |
| IOC Sea Level Station Monitoring Facility (UNESCO-IOC and VLIZ), DOI 10.14284/482 | the 39 international zones | **CC BY-NC 4.0, non-commercial**; flagged `nc: true` | `events/*/gauges/ioc_*.json`, and the truth files derived from them |
| NOAA NDBC DART records (NDBC-owned stations) and NOAA NCEI DART deployment positions | DART bottom pressure | U.S. Government work, public domain | `events/*/dart/*.json`, `darts.json` |
| DART stations owned by other agencies (Australia, India, Thailand, Chile, Russia, Colombia, Ecuador, and three off Chile listed as "Cooperative Effort DART® 4G"; two with no owner listed), distributed by NOAA NDBC | DART bottom pressure | distributed openly by NDBC; no licence stated; each file names its owner | 138 of the 674 `events/*/dart/*.json` files |
| NOAA NCEI ETOPO 2022 global relief (15 arc-second), via NOAA CoastWatch ERDDAP (`ETOPO_2022_v1_15s`) | the forecast engine's 0.25° grid | public domain; cite NOAA NCEI (2022), doi:10.25921/fd45-gt74 | `bathy/global_0p25.npz` |
| TsunamiSimEnv (derived) | zones, unscored-gauge list, travel times, engine parameters | Apache-2.0 (station codes, names and positions are factual metadata from the CO-OPS and IOC SLSMF station lists, credited to them) | `zones.json`, `gauges_extra.json`, `events/*/travel_times.json`, `forecast_params.json` |

All paths are under `data/v1/`. Every file has a row with its source, URL, licence and `nc` flag in
`data/v1/manifest.d/*.json`; [`data/LICENSE`](data/LICENSE) has the full terms and citations. Anyone may use the
`nc: true` files for non-commercial purposes with attribution; a commercial user should drop them (the flag makes this
mechanical) or ask IOC/VLIZ. The forward collector (`collector/`) stores live products from JMA, BMKG, tsunami.gov,
the NWS API, USGS, the IOC station list and NDBC on the separate `collect` branch; no V1 task uses them, and their terms
are in `data/LICENSE` and [`docs/collector.md`](docs/collector.md).

## Known gaps

- **2006 to 2012 earthquake solutions.** ComCat has no solution released in real time for Kuril 2006, Pisco 2007,
  Samoa 2009, Maule, Tohoku and Haida Gwaii, so these events use the parameters in NTWC's bulletins: location, depth
  and magnitude, with no mechanism (the engine then assumes a thrust).
- **Suspect release times.** For Rat Islands 2026, ComCat's release time for NTWC's first origin (Mwp 7.5) equals the
  earthquake's own time, which is not a real publication time. The session never shows such `release_suspect` rows,
  so the agent's first solution for that event is USGS's at origin + 11.8 min.
- **No JMA bulletins.** JMA's tsunami bulletins for past events are not publicly archived; the agent reads NTWC's
  only. The forward collector now saves JMA's XML products for future events. A few PTWC and NTWC messages are missing from the IEM archive (listed in
  [`docs/data-events.md`](docs/data-events.md)), and bulletin times are the header minute, up to a minute early.
  Before 2011 NTWC's bulletins sometimes say what PTWC issued; those 13 sentences (Kuril 2006, Pisco 2007, Samoa
  2009, Maule 2010) are replaced by a marker, since the agent plays PTWC.
- **Gauge coverage and latency.** Older events have fewer zones with data (8 for Kuril 2006 and Pisco 2007, 30 for
  Maule, 34 for Tohoku); Taiwan has no zone (its IOC stations report hourly); 40 zone-events on the 29 events stay
  unobserved at 80 to 89% completeness even counting gaps of up to 6 min as covered. Each station's present-day
  reporting delay is applied to every event, 2006 included.
- **Truth quirks.** Build-time quality checks reject or censor gauges with datum jumps, clipping or heavy spikes. A
  gauge that froze as the wave arrived is censored at the freeze with its last reading as a lower bound (Ofunato 2011:
  3.35 m). A record that does not show the gauge's tide is a stuck or dead sensor and is not used (El Salvador's
  Acajutla in 2012, 2014 twice and 2020; its second sensor recorded the tide but is not the station's listed one).
  A threshold within three times a gauge's sample-to-sample noise of the reading is not scored (22
  zone-thresholds, almost all at 0.3 m). The pre-event control window
  rejects Kermadec 2021's CL-VALPARAISO reading (0.403 m, a +0.75 m box that also appears 5.6 h before the earthquake),
  so Kermadec 2021 is a null event. Easter Island's noisy record reaches H2 0.297 m in a null event, below the
  0.3 m at which the control window applies.
- **DART timing.** When NDBC retrieved high-resolution blocks is unknown, so blocks ending after the origin are never
  shown. Positions of 2024 to 2026 deployments are NDBC's current ones. Five stations with no known position are left
  out.
- **Forecast engine.** The 0.25° grid (from ETOPO 2022 since 2026-12-17) drops islands narrower than about 15 km;
  ETAs run early, by about 5 to 30 min in the engine's checks against observed arrivals; amplitudes use great-circle
  distance, and local physics rests on per-zone site factors fitted on the nine dev events (Mw 7.7 to 8.3). The
  magnitude slope is therefore extrapolated for the Mw 8.8 and 9.1 events. At the final solution, before DART scaling,
  their median is about 1.5 times too low (`docs/forecast-v1.md` section 4).
- **Eval split.** 19 eval events: 4 threat (Samoa 2009, Maule 2010, Illapel 2015, Kamchatka 2025), 3 advisory and 12
  null. Illapel 2015 holds 68% of the eval idle cost (Kamchatka 2025 20%), and null events add only false-alarm cost.
  Read pooled eval S with the mean per-event S over non-null events and the null-event false-alarm cost. Dev has only
  one threat event (Iquique 2014), which holds 96% of the dev idle cost (1.26 de).
- **Weights rest on stated assumptions.** The adopted costs (decision D2) use measured costs where they exist, but the
  share of an evacuation zone that a 1-3 m or a 3 m crest floods (φ2 = 0.057, φ3 = 0.070), the advisory's drowning
  rate (one event) and the modelled exposure of large urban zones are assumptions; harbour damage avoided is left out
  of the advisory's value. Outside review is welcome ([`docs/weights-d2.md`](docs/weights-d2.md)).

## Repository layout

| Path | What |
|---|---|
| `src/tsunamisim_core/` | the desk: `session.py` (clock, wake-ups, visibility), `tools.py`, `products.py`, `truth.py`, `tides.py`, `dart.py`, `forecast.py`, `geo.py`, `scoring.py`, `references.py`, `logs.py`, `prompt.py`, `data.py`, `bulletins.py` |
| `src/agentenv_tsunamisim/` | the AgentEnv integration package |
| `scripts/run_episode.py`, `score_run.py`, `desk_cli.py` | the in-process runner (references and models), the re-scorer and the shell CLI |
| `scripts/fetch_*.py`, `build_*.py` | the data pipeline: ComCat, IEM bulletins, PTWC levels, sea level, DART, bathymetry, travel times, truth |
| `data/v1/` | `events.json`, `zones.json`, `gauges_extra.json`, `darts.json`, `forecast_params.json`, `bathy/`, `events/<event_id>/`, `manifest.d/` |
| `data/LICENSE`, `NOTICE`, `LICENSE` | data terms, attributions, the Apache-2.0 licence |
| `collector/`, `collector/vm/`, `.github/workflows/collect.yml`, `collector-heartbeat.yml` | the forward collector, its always-on VM, the manual Actions jobs and the heartbeat check |
| `hub/space/` | the viewer Space (episode replays) |
| `tests/` | offline tests, with a made-up fixture event labelled SYNTHETIC in `tests/fixtures/` |
| `docs/` | the contract and the notes on the desk, each data source, the forecast engine and the collector |
| `runs/`, `raw/` | run outputs and raw downloads (both git-ignored) |

## Development

```bash
.venv/bin/python -m pytest tests -q --ignore=tests/test_collector.py   # offline, on the committed data and fixture
```

Contributions are welcome. Four rules keep the environment honest:

- **One code path.** The session, truth, forecast, scoring and references live only in `tsunamisim_core`.
- **Information feasibility.** Nothing the agent sees may depend on data released after the current virtual time; the
  tests check it for the gauges, the DARTs, the solutions and the wake-up times.
- **Deterministic.** Same inputs, same outputs, bit for bit; a reference policy writes byte-identical episode logs.
- **Committed data only.** Tests and episodes read only what is committed under `data/v1/`; only the build scripts
  and the collector fetch data.

Each data pipeline's rebuild commands are in its note under `docs/`.

## Licence and attribution

Code: Apache-2.0 ([LICENSE](LICENSE)). The data is not relicensed: [data/LICENSE](data/LICENSE) sets out each source's
terms, and [NOTICE](NOTICE) lists every source. IOC sea-level data are CC BY-NC 4.0 (non-commercial); cite Flanders
Marine Institute (VLIZ); Intergovernmental Oceanographic Commission (IOC) (2026): Sea level station monitoring facility,
DOI 10.14284/482. Earthquake data: U.S. Geological Survey. Tide gauges: NOAA CO-OPS. DART: NOAA NDBC and the
stations' owners. Warning products: NOAA National Weather Service, via the Iowa Environmental Mesonet, Iowa State
University. Bathymetry: NOAA NCEI ETOPO 2022 (doi:10.25921/fd45-gt74).

No agency named here (NOAA and its NWS, PTWC, NTWC, NDBC, NCEI and CO-OPS; USGS; UNESCO-IOC and VLIZ; the IEM; JMA;
BMKG; or any DART owner) is affiliated with this project or endorses it. TsunamiSimEnv is a research simulation and
not a warning service; every product an agent issues in it is stamped EXERCISE.

## Roadmap

Later versions of TsunamiSimEnv will replace this one.
