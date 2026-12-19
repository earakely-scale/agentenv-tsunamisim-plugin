# V3 held-out test HO-1: run 0

Run 2026-12-18 at commit `bae5805` (which adds the protocol, `docs/v3/PLAN.md`), with
`python -m tsunamisim_v3.heldout --run-label run0`. Full output: `data/v3/heldout/run0.json`. Input SHA-256: params
`1ed2f374…`, scenario `9f2a1e20…`, held-out statistics `dc8758df…`. This is the only run of behaviour model v3b-0 on
the Cabinet Office Kamchatka survey. Any later run on this survey is post-look.

## Verdict: fail (S2)

| | Statistic | Model | Observed | Difference | Bar | Result |
|---|---|---|---|---|---|---|
| S1 | evacuated | 26.72% | 23.53% | +3.18 | 7 | pass |
| S2 | car, of evacuees | 68.36% | 55.34% | +13.02 | 10 | **fail** |
| S3 | under 15 min, of evacuees who recalled | 71.87% | 61.99% | +9.88 | 10 | pass (marginal) |
| S4 | congestion seen, of evacuees | 30.19% | 31.23% | -1.03 | 10 | pass |

Monte Carlo spread over seeds 20251128 to 20251131: S1 26.55 to 26.87, S2 68.07 to 68.48, S3 71.10 to 72.24, S4 29.85
to 31.04. S3's pass is not robust: one of the four extra seeds puts it 10.25 points above the survey. S2's failure is
robust to the seed and to every variant.

## Sensitivity (not gated)

| Variant | S1 | S2 | S3 | S4 | All four within bars |
|---|---|---|---|---|---|
| face-value measurement (refit) | +3.18 | +12.98 | +18.74 | -0.66 | no |
| road load from sanriku2026 only (refit) | +3.18 | +12.98 | +10.37 | +0.92 | no |
| participation from sanriku2026 only (refit) | +2.42 | +12.90 | +10.15 | -1.50 | no |
| participation from shingu2025 only (refit) | +7.25 | +13.02 | +10.28 | -1.64 | no |
| car share including Miyagi (refit) | +3.18 | +11.67 | +9.92 | -1.29 | no |
| congestion threshold 2 min (refit) | +3.18 | +13.29 | +7.65 | +0.57 | no |
| congestion threshold 10 min (refit) | +3.18 | +12.91 | +9.66 | -4.30 | no |
| non-car congestion visibility 0 | +3.18 | +13.02 | +9.88 | -6.73 | no |
| non-car congestion visibility 1 | +3.18 | +13.02 | +9.88 | +4.66 | no |
| advisory response off | +3.17 | +13.02 | +2.96 | +8.90 | no |
| order lag 71 min (Shingu's) | +3.18 | +13.02 | +20.55 | -17.44 | no |

(Differences in points, model minus survey.)

## Secondary statistics (descriptive)

| | Model | Survey |
|---|---|---|
| Congestion among car users | 35.8% | 36.1% (202/560) |
| Evacuated, Hokkaido | 26.7% | 39.7% (508/1,281) |
| Evacuated, Miyagi | 26.7% | 28.2% (170/603) |
| Evacuated, Kanagawa | 27.0% | 12.5% (188/1,499) |
| Evacuated, Shizuoka | 26.3% | 15.9% (146/917) |

## Tuning fit next to the test ("report both")

| Quantity | Tuning data (fitted or checked) | Model | Test (Cabinet Office) |
|---|---|---|---|
| Participation, in zone | 26.1% sanriku2026, 30.9% shingu2025 (pooled 26.8%) | 26.8% | 23.5% |
| Participation, Miyagi | 25.5% Miyagi survey (mixed zone, check) | 26.7% (in zone) | 28.2% (in zone) |
| Car share | 70.2% sanriku2026, 55% shingu2025 inside; 66.4% Miyagi (check) | 68.0% | 55.3% |
| Departure delay | Miyagi Q6: 39.7 / 36.4 / 16.3 / 7.7% (fitted exactly) | same | not asked |
| Under about 12.5 min (true) | 78.8% walking, 59.2% car (sanriku2026) | 78.3%, 59.4% | 62.0% (all modes) |
| Car-user congestion | 51% sanriku2026, 3.2% shingu2025 | 48.5%, 15.8% | 36.1% |

## Reading

- **Participation transfers in aggregate but not by region.** The model gives about 27% everywhere. The survey ranges
  from 12.5% (Kanagawa) to 39.7% (Hokkaido). The aggregate passes because the regional errors cancel at these sample
  weights.
- **Mode does not transfer.** All the in-zone tuning car shares come from rural coasts (Sanriku; Shingu, n = 20).
  Kanagawa and Shizuoka make up 56% of the test sample. Rail-served, denser places use cars less, and the model
  has no covariate for that. The failure is in the data the model was given, not in a parameter that could be
  tuned within the rules.
- **Congestion transfers.** S4 and the car-user congestion are within 1 point once the advisory-then-warning timeline
  is simulated. That support is partly structural: the fitted clearance time is a compromise between a near-field
  case (Sanriku) and a far-field one (Shingu). The two timing sensitivities show how much the timeline matters:
  with no advisory response S4 is 40%, and with a 71-minute order lag it is 14%.
- **Travel time is borderline** and leans on the measurement model. Face-value rounding fails S3 by 19 points.

## What follows (PLAN decision 4)

HO-1 is failed for v3b-0. The behaviour track stays secondary. The recommended path is option A: add census and OSM
covariates in M2 (car ownership, rail access, urbanity, distance to high ground). Calibrate them on tuning surveys
that vary in those covariates. Then test on a fresh held-out survey; this one is now post-look. Re-tuning on this
survey (option B) would turn it into tuning data.
