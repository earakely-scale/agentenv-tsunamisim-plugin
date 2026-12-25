# V3 held-out protocol HO-3 (DRAFT, not frozen, 2026-12-24)

**Status: DRAFT. No survey is chosen (options A, B, C below), and HO-3 is not frozen.** The v3b-2 work found no
candidate that clearly beats v3b-1. Its estimate of v3b-1's chance of passing a fresh survey under HO-2's bars is about
0.1 (behaviour.md, "Chance of passing a fresh survey"), so freezing waits for the maintainer (behaviour.md decisions
B18 and B19). The rules and predictions below are drafts. Nothing here has been run against any survey.

HO-1 and HO-2 failed and stay on record;
both surveys have been seen and may be used only as labelled tuning data (PLAN, "Decided 2026-12-24", after HO-2).
The next model version (v3b-2) gets one run on a fresh survey, under this protocol, frozen before that run and run only
with the maintainer's go. This file records the blind search for that survey. It holds survey designs only: no result
of any candidate is written here, and none has been read by the author.

## What HO-3 needs

- A resident survey of a real Japanese tsunami warning or advisory (the track runs model B in JP zones only; US zones
  keep V1's inputs), on an event not used in tuning: not Kamchatka 2025, off-Aomori 2025, off-Sanriku 2026, Chile 2010
  or Tohoku 2011.
- A probability sample, an in-zone base (where the respondent was, or lives, against the hazard map), and a base large
  enough for HO-2's bars to be more than a coin toss (about 300 in zone or more).
- HO-1/HO-2's four statistics for in-zone residents: S1 evacuated, S2 car (of evacuees), S3 trip of 10 minutes or
  less (of evacuees), S4 congestion (of evacuees), or as many of them as possible.
- Terms that let the numbers be used with citation (the practice for the tuning surveys).

## How the search was done

Two subagents (Japan; outside Japan), each briefed to report designs only (frame, sampling, screening, item wording
and routing, files, terms, which pages print results), never results, and to log anything seen by accident. Their
downloads and notes are in the build scratch area, not in the repository. No data table of any candidate was
downloaded.

## Candidates (designs only)

| Candidate | Event (JMA facts) | Sample | In zone | S1 | S2 | S3 | S4 | Terms | What it could test |
|---|---|---|---|---|---|---|---|---|---|
| Niigata City citizens' survey, 2024 (city review, 資料1-5) | Noto, 2024-01-01 16:10 (holiday); warning for the Niigata coast 16:12; shaking 5強 in four wards | 4,000 random residents 18+, post/web, 2024-07; 2,037 returned | Q8: was the place you were in the inundation zone (about 400 yes; many "don't know") | yes (tables by zone) | yes, but tabled over all evacuees | open minutes, grouped with a 10-minute line, tabled over all evacuees | none | city site: no reproduction except private use or quotation | felt shaking, a warning outside the calibration region (covariates), winter holiday afternoon |
| Toyama Prefecture residents' survey, 2024 | Noto, same event; warning; 5強 in Toyama, Himi, Imizu | 3,000 two-stage random, post/web, 2024-06/07; 1,708 valid | Q9 (about one fifth yes) | yes (upstairs counts; quake in general), not tabled by zone | yes (those who moved) | none (departure-time bins only) | "車が渋滞した" among difficulties (multiple choice) | prefecture site: no reproduction except quotation | as Niigata; departure times |
| Watari town (IRIDeS), 2022 advisory | Fukushima-oki, 2022-03-16 23:36; advisory; shaking 6弱 | 1,000 random households living in the 2011 inundation area, post; 497 valid | by residence | yes (upstairs counts) | yes | car evacuees only (trip-time bins with a 10-minute line) | car evacuees only | the report allows reuse with attribution; the university site does not | advisory response with shaking, at night |
| Watari town (IRIDeS), 2021 advisory | Miyagi-oki, 2021-03-20 18:09; advisory; 5弱 | as above; 445 valid | by residence | yes | yes | car only | car only | as above | as above, evening |
| Tonga eruption (CIDIR, U. Tokyo), 2022 | 2022-01-15/16 around midnight; warning in Amami and Iwate; no shaking | every household in chosen postal areas; Miyako 384, Amami 307 returned | F5, own home | yes | yes | none (clock times only) | car evacuees only | site: no copying without permission | far-field night warning; in-zone figures not published |
| Miyazaki Prefecture, FY2024 | Hyuganada, 2024-08-08 16:42; advisory; 6弱 Nichinan | 7,000 random in or next to the zone; 3,108 returned | frame only (includes neighbours) | yes | yes | none | none | site: no reproduction except quotation | advisory with strong shaking |
| Kaikōura township, 2016 (thesis) | NZ, 2016-11-14 00:02; violent shaking; warnings from 01:00 | letterbox drop, 12.4% response, n = 131, 28 months later | none (address only) | yes | yes | open minutes | yes | all rights reserved | outside the model's domain; too small |

Not usable: JMA's Noto 2024 survey (S1 only listed); Imizu City and Toyooka City (self-selected or missing items);
Ishinomaki 2016 (S1 seen by the searcher, so not blind) and Watari 2016 (partly seen); Hawaii Department of Health
CASPERs (no item on behaviour in a real warning); HDOT's Kamchatka study (not public; same event as tuning); Port
Alberni 2018, Petone 2016, Iquique 2014, Banda Aceh 2012, Padang 2008 (convenience or quota samples, unpublished
instruments, or outside the domain). New Zealand's 5 March 2021 survey (Smith 2023) and Christchurch 2016 (Barnhill
2020) are theses whose repository blocks automated access: unverified. Surveys of tuning events (Tomakomai and Shima
2025, Kamchatka) are excluded. The agency's e-Stat series (防災庁) holds only Tohoku 2011, Kamchatka 2025, off-Aomori
2025 and off-Sanriku 2026; no survey of a later event was found.

## Assessment

No candidate is adequate as a single HO-3: none has all four statistics for in-zone residents, from a random sample,
in its published tables. The two Noto 2024 surveys together cover S1 to S4 for a fresh event with felt shaking, but
S2 and S3 in zone (Niigata) and S1 in zone (Toyama) need the raw data, and S4 would come from a different survey than
S1 to S3. Watari 2022 is in zone and random but advisory only, in one town, with S3 and S4 for car evacuees only and a
small evacuee base.

## Options (decision for the maintainer)

- **A. Prospective HO-3.** Freeze the protocol with v3b-2's predictions as a function of the scenario, and run it on
  the agency's first e-Stat resident survey of the next Japanese tsunami warning (the HO-1/HO-2 template: S1 to S4 in
  zone, a few hundred in zone). Fresh by construction; the timing depends on the next warning.
- **B. Ask for raw data.** Niigata City (S1 to S3 in zone, about 400) and Toyama Prefecture (S4, and S1 in zone) for
  Noto 2024, then freeze HO-3 on them. A fresh event with felt shaking; needs the data holders' agreement.
- **C. A partial test now.** Watari 2022 (S1, S2 in zone; S3 and S4 for car evacuees only). Weak, and advisory only.

Recommended: A, with B requested in parallel (if the data arrive before the next warning, B becomes HO-3). Under A no
survey result exists yet, so modelling cannot contaminate it; under B and C the candidates above are set aside
unread from now on.

## Draft pre-registration (not frozen)

Written so that HO-3 can be a future event of unknown type (option A): the predictions are a function of the
scenario, and the extraction and pass rule are fixed before any survey is read. The text marked [survey choice] depends
on B19.

**Version under test.** v3b-1 (`data/v3/behaviour_params_v3b1.json`, SHA-256 `39616c298bfa...`), if decision B16 is A
and B18 is A. Under B18 B, the version is V3.1's and the grid is regenerated before freezing.

**Which survey counts** [survey choice].
- A: the first resident survey published by the Cabinet Office (disaster management) or its successor agency in the
  e-Stat series with in-zone tables (the HO-1/HO-2 template), of a Japanese tsunami warning or major warning issued
  after the freeze. "First" means the earliest such event among surveys whose tables are first released after the
  freeze. An advisory-only event, or a survey by a municipality or a university, does not count. It is recorded with
  the predictions as a descriptive check.
- B: Niigata City 2024 (S1 to S3 in zone, from the raw data) together with Toyama Prefecture 2024 (S4; S1 in zone if
  the raw data allow), as one test, once the data holders agree.
- C: Watari 2022 (S1 and S2 in zone; S3 and S4 for car evacuees).

**Extraction** (as HO-2's, item by item):
- In zone: respondents who were in the hazard-map inundation zone at the time. If the survey asks only where they
  live, those who live in it. "Don't know" is excluded and its count reported.
- S1: evacuated, including moving to an upper floor or a nearby tall building (the model has no separate vertical
  evacuation). Base: in-zone respondents.
- S2: main means car, driver or passenger. Base: evacuees who answered.
- S3: reported trip time in the survey's first bin. Base: evacuees who recall the trip time. A first bin ending at 10
  minutes inclusive, or "under 15 minutes", is read in the model at the true edge 12.5 minutes (heaping to 5 minutes).
  Any other first bin is read at its own true edge under the same rule (`behaviour.true_edge`). Open minutes are
  counted as 10 or less.
- S4: congestion reported, of all evacuees. If only car users were asked, of car users, with the model read for car
  users.

**Scenario rules** (`ho3.zone_from_spec`, primary rule; HO-1, HO-2 and the seen tuning scenarios use the same):
- One zone per prefecture with in-zone respondents. Its weight is the in-zone respondents in that prefecture where
  the survey prints them (a design fact); otherwise the prefecture's in-zone population from M2's census mesh.
- Products: JMA's bulletins for the forecast regions covering the surveyed municipalities, in minutes after origin.
  Orders follow the municipal-1 rule after a 10-minute lag; if the municipalities' order times are published, those
  are used instead.
- Felt shaking: JMA intensity 4 or more in the surveyed municipalities. Time of day is recorded. v3b-1 has no term
  for either.
- Zone mix: Sanriku's (`w_std` 0.318). Car shift: the prefecture's census car-commuting share on the logit, against
  the mean of Sanriku's three prefectures. Distance and road load: at the reference.
- 50,000 simulated persons per zone, seed 20270101, heaping, non-car congestion visibility 0.5.

**Pass.** Every available statistic within HO-2's bars (S1 7 points; S2, S3, S4 10 points). One run, after the
maintainer's go; no partial credit. The run recomputes the predictions from the frozen inputs before it opens the
survey.

**Missing items, small bases.**
- The survey counts as a test only if it has S1 and at least two of S2 to S4 in zone. Missing statistics are listed
  as untested, and the pass rule covers those present.
- It needs at least 300 in-zone respondents and at least 60 evacuees. At 300 in zone, a model right on average and
  without between-event variation passes about 0.8 of the time.
- A survey that fails either rule is recorded with its predictions and is not a test. Under A, the next qualifying
  survey is used.

**Predictions** (v3b-1; `python -m tsunamisim_v3.ho3 --design`, `data/v3/ho3_design.json`, 30,000 per zone; one row
per timeline and prefecture for 14 coastal prefectures). Ranges across the prefectures, in percent:

| Timeline (JMA products, minutes after origin) | S1 | S2 | S3 (12.5 min) | S4 (all evacuees) |
|---|---|---|---|---|
| near-field warning (warning 3; advisory 180; cleared 600) | 26.4 | 34.4 to 79.7 | 58.2 to 68.5 | 2.8 to 49.0 |
| near-field advisory then warning (advisory 2; warning 8; advisory 210; cleared 425) | 26.4 | 34.4 to 79.7 | 60.3 to 70.3 | 2.5 to 46.8 |
| far-field advisory, warning after an hour (advisory 12; warning 75; advisory 740; cleared 1,925) | 26.6 | 34.4 to 79.7 | 69.3 to 81.2 | 0.7 to 21.8 |
| near-field major warning (major 3; warning 120; advisory 360; cleared 900) | 36.2 | 34.4 to 79.7 | 43.9 to 64.7 | 10.5 to 61.7 |

S1 depends only on the warning level and S2 only on the prefecture (Kanagawa 34.4 lowest, Toyama 79.7 highest). Felt
shaking and time of day change nothing; the design code checks this on every row. S3 and S4 follow each scenario's
queue: more queue means fewer short trips and more congestion. A real event is run from its own products with the same
code, not read from this grid.

Sensitivity, not used: with the V1 zones' exposure covariates (distance and road load from v3e-1) instead of the
reference, S3 is 74.5 to 93.2. That is far above every surveyed S3 (54.9 to 64.2), which is why the primary rule keeps
HO-1 and HO-2's reference covariates.

## Exposure (what was seen; no numbers)

- The author: two narratives relayed in the searchers' reports, about the Niigata 2024 survey (that many people
  outside the zone also evacuated) and about a paper on the 2022 Tonga tsunami in Japan (night-time difficulty and
  congestion). Neither gives an in-zone S1 to S4 value.
- The searchers: Ishinomaki 2016 S1 (from a search summary), so it is excluded; rough shares for JMA's Noto survey
  (S2-type), Aoshima 2024 (S2), Port Alberni (S1), Kaikōura (S1-like), Petone (S1); narratives for Watari 2016, Miyagi
  2016, Yamagata 2019, Toyooka, Miyazaki FY2024 free text, and several non-S1-to-S4 items. The full list is in the
  build notes.
- Since then (v3b-2 work, 2026-12-24): the author has read the results of the tuning-survey search (Kii 2004,
  Yamagata-oki 2019 Atsumi and Sanpoku, Ishinomaki 2016 and 2012, Noto 2007, Aceh 2012, the Kuril 2006/07 ratios;
  listed in behaviour.md). None is an HO-3 candidate. No HO-3 candidate's results were read, none was used for
  tuning, and no data holder was contacted.
