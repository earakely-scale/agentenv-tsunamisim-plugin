# V3 held-out protocol HO-2 (fixed 2026-12-23, re-frozen 2026-12-24 on the refit model, before its first run on the test data)

HO-2 tests behaviour model v3b-1 (M1's products and municipal orders, M2's queue and covariates; `docs/v3/behaviour.md`)
once, on a resident survey it was not fitted to and that nobody on this track has read. It follows HO-1's form (PLAN,
"Held-out protocol HO-1"). HO-1 run 0 failed on S2 and stays on record (decision 4, A).

**Status: run once on 2026-12-24 (run 0, at commit `ac0cada6`): FAIL.** S1 and S3 fall outside their bars; S2
and S4 are within theirs. The result is recorded below as it came out; nothing was refitted or adjusted afterwards.
The maintainer gave the go on 2026-12-24 (H1 A, H2 A; run once, after the B2 model fix, on the refit version;
`docs/v3/PLAN.md`, "Decided 2026-12-24"), and the re-freeze was committed and pushed before the run.

## Test data

Cabinet Office (防災担当), 青森県東方沖を震源とする地震に関する住民調査 (the 2025-12-08 off-Aomori Mw 7.5 event: tsunami
warning 23:23 JST for Hokkaido's central Pacific coast, Aomori's Pacific coast and Iwate). e-Stat statistics code
00100308. Web panel, fieldwork 2026-02-06 to 02-12, n = 3,500 residents of Hokkaido, Aomori and Iwate; the evacuation
questions are asked of the 332 respondents who were at home in their municipality at 23:23 and inside the hazard-map
inundation zone (screening SC1 to SC3, codes 3 to 5). The tables pool the three prefectures.

| File | Role | SHA-256 |
|---|---|---|
| `data/v3/heldout/ho2/estat_000040419213_tables.xlsx` (e-Stat statInfId 000040419213) | single tabulation tables: the only file the run reads | `853759bc816c5e0eaf1a84773f13d779b61e6eb51bd913ab19082e47e5869af2` |
| `data/v3/heldout/ho2/estat_000040419212_report.pdf` (statInfId 000040419212) | the survey report, pinned for the record; not read by code | `a7a21aeb65c7b5dd42e16045b4fb3c3e24c2de6b08e077d65cf9697171fe80e8` |
| `data/v3/sources/ho2/cao_r8chosahyou.pdf` | the questionnaire (design only: item wording and routing) | `7a0260bf…` (manifest) |
| `data/v3/sources/ho2/jma_202512tokushuu_1_1.pdf` | JMA monthly report: product times (scenario) | `90d35402…` (manifest) |
| `data/v3/scenarios/ho2_aomori2025.json` | the scenario: products, order lag, strata, covariates | `700ca2f225b718ade2fd8903bd0e8d5c53013497a934b4c9e977c9503451720d` (frozen) |

Licence: e-Stat terms (Government of Japan Standard Terms of Use 2.0, compatible with CC BY 4.0; numeric data outside
copyright). Calibration code never reads any of these: `calibrate.read_json` refuses every path containing "heldout",
"kamchatka2025" or "ho2", and `tests/test_v3_ho2.py` records every file a v3b-1 calibration opens.

## Gate statistics and bars

| | Statistic (question) | Base | Bar |
|---|---|---|---|
| S1 | evacuated (問3, 「避難した」; includes moving to an upper floor or a nearby tall building) | the 332 in-zone respondents | +/- 7 points |
| S2 | car, of evacuees (附問3-3, main means, single answer: 「自動車」) | evacuees | +/- 10 points |
| S3 | 10 minutes or less to the place they went, of evacuees who recalled (附問3-4, first bin 「0～10分」; 「時間は覚えてない」 excluded) | evacuees who recalled | +/- 10 points |
| S4 | congestion, of evacuees (附問3-5, 「渋滞が発生していた」; asked of every evacuee) | evacuees | +/- 10 points |

The observed values are not known to the author of this protocol (see "Blind design").

**Why these bars.** The same as HO-1's (decision D3): the test is of transfer error, and a model's errors in
participation, mode, speed and congestion matter at these sizes (7 points of participation keep the evacuation cost
within about 30%; 10 points separate a car-dominated from a walking evacuation and a gridlocked from a free one). This
survey's bases are small, so the bars are only 2 to 3 sampling SEs wide (table below): a model that is right in
expectation fails at least one statistic by sampling noise alone about 17% of the time (16.7%, treating the four as independent).
The maintainer kept HO-1's bars knowing this (H1 A, 2026-12-24).

Design numbers (`python -m tsunamisim_v3.ho2 --design`, parameters below, 50,000 simulated residents, seed 20251208;
model only, no survey number read). The bases are expected ones: S1's is the 332, the others are 332 x the model's
evacuated share, and S3's is further scaled by HO-1's recall share (784 / 1,012); the SE is binomial at that base.

| | Model prediction | Expected base | Sampling SE | Bar | Bar in SEs | Chance a right model lands outside |
|---|---|---|---|---|---|---|
| S1 evacuated | 26.6% | 332 | 2.42 pts | 7 | 2.89 | 0.4% |
| S2 car, of evacuees | 71.0% | 88 | 4.83 pts | 10 | 2.07 | 3.8% |
| S3 within 10 minutes | 65.1% | 68 | 5.76 pts | 10 | 1.73 | 8.3% |
| S4 congestion, of evacuees | 37.2% | 88 | 5.15 pts | 10 | 1.94 | 5.2% |

The model predictions are recorded here as the protocol's pre-registered predictions; run 0 recomputes them with the
same inputs and seed, so it gets the same numbers. Re-frozen 2026-12-24 on the refit parameters (below): recomputed
with `--design`, they are the same to two decimals as on 2026-12-23 (S1 26.59, S2 71.04, S3 65.09, S4 37.25; P(fail
if right) 0.1671), because the B2 change acts only on when evacuees return, which no gate statistic uses, and the
refit left every fitted value unchanged.

**Pass.** All four within their bars, for the primary run. No partial credit.

## Primary run

`python -m tsunamisim_v3.ho2 --run-label run0 --go <ref>` at a commit that contains this protocol. The run checks the
frozen parameters and scenario hashes (`ho2.PARAMS_SHA256`, `ho2.SCENARIO_SHA256`) before it opens the tables, and
never overwrites a recorded run:

- parameters: `data/v3/behaviour_params_v3b1.json`, SHA-256
  `39616c298bfabb8a60d44e2cef63d31c3f8221ef6179847212e3fcf27425e5e7` (v3b-1 refit of 2026-12-24 with the warning-hold
  return rule of decision B2; primary fit, CTM queue, M2 covariates); the run refuses any other file;
- scenario `data/v3/scenarios/ho2_aomori2025.json`: one pooled zone of 332 (the tables are not broken down by
  prefecture); JMA products: advisory 23:17 (1.85 min after origin), warning 23:23 (7.85), downgraded to advisory 02:45
  (209.85), cleared 06:20 (424.85); municipal orders by the municipal-1 rule after a 10-minute issue lag [A];
  standard-zone share w_std = 0.318 (JP-SANRIKU's E2 / E3, as sanriku2026); felt shaking; M2 covariates at the
  reference values (car shift 0, distance shift 0, road load factor 1: the same three prefectures and the same
  screening as sanriku2026, the reference region);
- 50,000 simulated residents; seed 20251208; heaping measurement (as calibration); non-car congestion visibility 0.5
  (decision 9, A).

**Model-to-survey mapping.** S1: share of the simulated in-zone population that departs (the model has no separate
vertical evacuation; going upstairs or into a nearby tall building counts as departing). S2: mean car probability of
evacuees. S3: share of evacuees whose reported travel time is at most 10 minutes: under heaping to 5 minutes, a true
time under 12.5 minutes; non-recall is missing at random. S4: share of evacuees reporting congestion (car users above
the delay threshold; others on a congested link with probability 0.5).

**Reported with it, not gated.**
- Monte Carlo spread over 5 seeds (20251208 to 20251212).
- No-refit variants: non-car congestion visibility 0 and 1; point queue instead of CTM; order lag 0 and 30 minutes;
  everyone in the standard zone (w_std = 1); advisory response off; road load x0.5 and x2 (the zone's
  `t_clear_factor`).
- v3b-0 (HO-1's model) on the same scenario, for comparison.
- The tuning fits next to the test numbers.

What HO-2 does and does not test: it tests v3b-1's transfer to another event (night, winter, strong shaking, a
warning that was downgraded after 3.4 hours) in the region it was calibrated on. It does not test the covariates: the
survey's frame is the reference region, so they are 0, 0 and 1 here. They are tested only through the refit they
cause (Shingu's covariates move the fitted parameters).

**One clean run.** Run 0 is recorded verbatim (`data/v3/heldout/ho2/run0.json` and a results section added to this
file) with its commit, the go reference and input hashes. Any change after run 0 makes a new model version, and its
runs on this survey are labelled post-look and cannot pass HO-2.

## Run 0 (2026-12-24): FAIL

`python -m tsunamisim_v3.ho2 --run-label run0 --go "..."` at commit `ac0cada6`, once. Output `data/v3/heldout/ho2/run0.json` (pinned in the manifest). Go reference, verbatim: "maintainer's go of 2026-12-24: docs/v3/PLAN.md 'Decided 2026-12-24' (HO-2 runs once after the monotonicity fix, on the refit version; H1 A, H2 A), relayed by the coordinator; protocol re-frozen in commit ac0cada6". Inputs: parameters `39616c298bfa`, scenario `700ca2f225b7`, tables `853759bc816c`, each as frozen.

| | Model | Observed (count / base) | Model - observed | Bar | Result |
|---|---|---|---|---|---|
| S1 evacuated | 26.59% | 34.34% (114 / 332) | -7.75 pts | +/- 7 | **FAIL** |
| S2 car, of evacuees | 71.04% | 78.07% (89 / 114) | -7.03 pts | +/- 10 | pass |
| S3 within 10 minutes | 65.09% | 54.95% (50 / 91) | +10.15 pts | +/- 10 | **FAIL** |
| S4 congestion, of evacuees | 37.25% | 38.60% (44 / 114) | -1.34 pts | +/- 10 | pass |

**HO-2 primary: FAIL** (all four within their bars was required; no partial credit). The model's predictions are the pre-registered ones to two decimals.

Size of the misses against sampling error (binomial SE at the observed share and base): S1's -7.75 points is 3.0 SEs (SE 2.61 points at 332); S3's +10.15 points is 1.9 SEs (SE 5.22 points at the 91 evacuees who recalled a time). The observed bases differ from the design's expected ones (evacuees 114 against 88; recall base 91 against 68), since the model's S1 was low.

**Reported with it, not gated** (same output file):

- Monte Carlo spread over the 5 seeds (20251208 to 20251212): S1 26.33 to 26.84, S2 71.04 to 71.36, S3 65.09 to 66.43, S4 36.42 to 37.67 (%). Every seed is outside the S1 and S3 bars.
- No-refit variants (model - observed, points; a variant is not a pass):

  | Variant | S1 | S2 | S3 | S4 | All four within |
  |---|---|---|---|---|---|
  | visibility_0 | -7.75 (out) | -7.03 | +10.15 (out) | -4.56 | no |
  | visibility_1 | -7.75 (out) | -7.03 | +10.15 (out) | +1.88 | no |
  | point_queue | -7.75 (out) | -7.03 | +5.92 | +7.38 | no |
  | order_lag_0 | -7.74 (out) | -7.03 | +6.69 | +3.38 | no |
  | order_lag_30 | -7.78 (out) | -7.03 | +22.86 (out) | -18.27 (out) | no |
  | all_standard_zone | -0.51 | -7.03 | +0.58 | +10.00 (out) | no |
  | advisory_response_off | -7.79 (out) | -7.04 | +8.49 | +1.03 | no |
  | road_load_x0.5 | -7.75 (out) | -7.03 | +32.60 (out) | -34.83 (out) | no |
  | road_load_x2 | -7.75 (out) | -7.03 | -13.45 (out) | +23.47 (out) | no |
  | v3b-0 (HO-1's model) | -7.88 (out) | -9.95 | +10.88 (out) | +0.82 | no |

  all_standard_zone's S4 difference is +10.004 points, just outside its bar.
- The tuning fits next to the test (sanriku2026: the same template, region and screening): evacuated 26.7% model against 26.1% survey; car, of evacuees, 70.7% against 70.2%. The test survey's 34.3% evacuated and 78.1% by car are both higher than the tuning survey's.
- Secondary tables read by the run: travel-time bins of the 114 evacuees 0-10 / 11-20 / 21-30 / 31-60 / over 60 minutes = 50 / 18 / 12 / 5 / 6, not recalled 23; main means: car 89, on foot 23, motorcycle or bicycle 1, other 1; congestion 44 of 114.

What the numbers show, without a refit: the model under-predicts participation (26.6% against 34.3%) under every variant except "everyone in the standard zone" (33.8%), and over-predicts short trips (65.1% within 10 minutes against 54.9%); the point queue and a zero order lag bring S3 inside its bar but leave S1 outside. v3b-0 misses the same two statistics. The scenario records felt shaking, but the model's shaking response is 0 (`q_shake`, not identifiable from the tuning data). Per this protocol, any change made now is a new model version, and its runs on this survey are post-look and cannot pass HO-2.

## Blind design

- The survey candidates were found by a subagent instructed to report designs only (who was asked what, bases, item
  wording, licence), never results, and to list the files and pages that print results.
- The tables' layout was read from a masked dump: every number in the workbook replaced by `#` before anyone looked
  (`xlsx_mask.py` in the build notes). The extraction code (`ho2.extract_observed`) was written against that dump
  and tested on a synthetic workbook of the same layout (`tests/test_v3_ho2.py`); it checks that the 問3 base is 332
  and that each follow-up question's base equals the evacuees, and fails on any other layout.
- The design numbers above use the model only (`python -m tsunamisim_v3.ho2 --design`). The parameters changed
  three times between the first design run and this commit (each survey's car share from its own scenario; the
  CTM's cumulative-curve times; the facts file refreshed after the US road-load reference changed, same values).
  Each change came from tuning-side checks (`docs/v3/behaviour.md`); no survey number was read at any point.
- **Disclosure.** While looking for product times in a Cabinet Office council document of 2026-03-02 about the
  off-Aomori response (not pinned), the author saw advisory-week preparedness shares from this survey (items of the
  問10 type about the 後発地震注意情報, n = 3,500). They are not gate items and not used. No gate statistic was seen.
- Decisions made with the model only and fixed here: the bars (HO-1's), S3's edge at 10 minutes (the first published
  bin), S4 over all evacuees (the question's base), the pooled zone, the covariates at the reference.
- **Re-freeze of 2026-12-24.** After the maintainer's decision B2 (evacuees stay away while their warning is in force;
  US zones keep V1's inputs in the cost), the model was changed and refitted on the tuning data only, and the protocol
  re-frozen before any run. What changed: the parameters file, whose only difference is the new field
  `return_rule = "warning-hold"` (every fitted value and the fit's nll, 254.100, are identical; SHA-256 `b277ab78aa18`
  to `39616c298bfa`), and with it `ho2.PARAMS_SHA256`. The pre-registered predictions were recomputed and are unchanged.
  Unchanged: the scenario (SHA-256 `700ca2f225b7`), the four statistics, the bars, the pass rule, the population, the
  seeds, the measurement model and the reported-with-it list. The US change does not reach HO-2 (a Japanese scenario,
  and the US switch is in the cost track, not the behaviour model). No survey number has been read at any point: the
  tables have been seen only as the masked dump, and `extract_observed` has run only on the synthetic workbook of the
  tests.

## Candidates considered

From the blind search (designs only), best first:

1. **Cabinet Office, off-Aomori 2025** (chosen): same template and region as sanriku2026, fresh, redistributable,
   the four HO-1 statistics all present. Weakness: pooled tables and n = 332, so no regional gate (decision 3's B is
   not possible with it) and wide sampling error.
2. Ishinomaki and Watari 2016 (random household samples; congestion and time bins only for car evacuees; the host's
   terms forbid reuse).
3. Banda Aceh 2012 (Goto et al. 2013; usable with caveats, © JSCE).
4. Kaikoura 2016 (Tilley 2020).
5. Tonga 2022 in Japan (University of Tokyo III).
6. Tomakomai 2025.
7. Port Alberni 2018.
8. Iquique 2014.
9. JMA Noto 2024.
10. Petone.
11. Watari advisories.
12. Toyama and Shima.

The Hawaii Department of Transportation's study of the 2025 Kamchatka evacuation has no public report yet; Hawaii
Department of Health CASPER surveys (east Hawaii 2025; Kauai 2025 and 2026; west Hawaii 2026) were found but not
assessed. A US test would need one of these.

## Decisions (decided by the maintainer on 2026-12-24)

- **H1. Bars at n = 332.** Options: (A) keep HO-1's bars (recommended: the bars measure what matters for the cost, and
  widening them after seeing the base would make a pass cheaper on a small survey); (B) widen each bar to the larger
  of HO-1's bar and 1.96 SE, combined in quadrature; (C) require three of four. **Decided: A.**
- **H2. The test survey.** Options: (A) Cabinet Office off-Aomori 2025 (recommended); (B) wait for a US survey (HDOT)
  so the US grammar and shadow traffic are tested too. **Decided: A.**
- **H3. The go.** **Given 2026-12-24:** run HO-2 once, after the B2 fix, on the refit version.
