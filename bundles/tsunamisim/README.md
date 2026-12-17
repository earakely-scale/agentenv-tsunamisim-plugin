# TsunamiSimEnv V1 tasks

Each task replays one real tsunami event on the `tsunamisim` env (`agent-env tsunamisim setup` registers it on the gateway provider): the agent is the PTWC duty scientist, paged at origin + 3 min, and issues threat levels per forecast zone until origin + 24 h. The env's twelve desk tools are the agent's; `next_wakeup`, `advance_to`, `episode` and `grade` are hidden by default and answer the `hook` role only, and the gateway's `get_time` is hidden from the agent. The clock is armed frozen at the page time; after each turn the `tsunamisim-hook` post-turn hook moves it to the desk's next wake-up and wakes the agent with the wake digest. `tsunamisim-verifier` reads the grade through the hidden `grade` tool. The score is a reward in [0, 1] anchored at idle: with S_event = 1 - C / C_idle, it is 0.5 + 0.5 S_event when C <= C_idle (idle 0.5, a perfect run 1) and 0.5 (1 - (C - C_idle) / C_max) when C > C_idle, C_max being the cost of level 3 everywhere for the whole episode; on a null event (C_idle = 0) it is 1 - C / C_max. It needs no clipping, so the weighted_average aggregator records it unchanged; S_event, C, miss, fa, C_idle and C_max are in the result's metadata.

No internet for the agent: `deploy_agent` turns off every tool of the agent's own (`builtin_tools` `{"disable": "*"}`: no shell, files, web search or fetch), its web tools (`web_tools: false`) and its peer tools (`peer_tools: false`), so its only tools are the env's twelve; the framework refuses an agent that can't take this. `scripts/desk_tasks.py --egress-allow <host> ...` also writes an egress allowlist (`network_policy`) for sandbox providers that enforce one.

Written by `scripts/desk_tasks.py`; `scripts/desk_e2e.py` plays one end to end with a scripted reference policy and checks it against an in-process Session. The tasks deploy the framework's default agent; `scripts/desk_tasks.py --agent <id>` writes them for another.

| task | event | split |
|---|---|---|
| `2006-11-15-kuril` | Kuril Islands | dev |
| `2007-08-15-pisco` | Pisco, Peru | eval |
| `2009-09-29-samoa` | Samoa | eval |
| `2010-02-27-maule` | Maule, Chile | eval |
| `2011-03-11-tohoku` | Tohoku, Japan | showcase |
| `2012-10-28-haida-gwaii` | Haida Gwaii, Canada | dev |
| `2013-02-06-santa-cruz` | Santa Cruz Islands | dev |
| `2014-04-01-iquique` | Iquique, Chile | dev |
| `2014-04-03-iquique-aftershock` | Iquique M7.7 aftershock | dev |
| `2015-09-16-illapel` | Illapel, Chile | eval |
| `2016-04-16-ecuador` | Muisne, Ecuador | eval |
| `2016-11-13-kaikoura` | Kaikoura, New Zealand | dev |
| `2016-12-17-new-ireland` | New Ireland, Papua New Guinea | eval |
| `2020-07-22-simeonof` | Simeonof, Alaska | dev |
| `2021-02-10-loyalty` | Loyalty Islands | eval |
| `2021-03-04-kermadec` | Kermadec Islands | dev |
| `2021-07-29-chignik` | Chignik, Alaska | dev |
| `2022-09-19-michoacan` | Michoacan, Mexico | eval |
| `2023-12-02-mindanao` | Hinatuan, Mindanao | eval |
| `2025-07-16-sand-point` | Sand Point, Alaska | eval |
| `2025-07-20-kamchatka-foreshock` | Kamchatka foreshock | eval |
| `2025-07-29-kamchatka` | Kamchatka | eval |
| `2025-09-18-kamchatka-m78` | Kamchatka M7.8 aftershock | eval |
| `2025-10-10-davao` | Davao Oriental | eval |
| `2025-12-08-aomori` | Off Aomori, Japan | eval |
| `2026-03-24-tonga-deep` | Tonga intermediate-depth | eval |
| `2026-04-20-sanriku` | Off Sanriku, Japan | eval |
| `2026-06-07-sarangani` | Sarangani, Mindanao | eval |
| `2026-11-30-rat-islands` | Rat Islands, Aleutians | eval |

Data: USGS ComCat earthquake solutions and NWS PTWC/NTWC products (public domain); NOAA NDBC DART and CO-OPS tide gauges (public domain); IOC Sea Level Station Monitoring Facility gauges and the truth derived from them (CC BY-NC 4.0, non-commercial, DOI 10.14284/482). The image carries data/v1 unchanged; data/LICENSE and data/v1/manifest.d/*.json give every file's source and terms.
