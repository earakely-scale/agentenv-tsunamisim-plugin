# Decision D2: cost weights in person units

Status: **adopted, 2026-12-17** (the decisions are in the next section). The scorer (`SCORING_VERSION` "v1c-1") reads
each zone's `M_de` and `A_de_per_hour` from `data/v1/zones.json`, which `scripts/derive_weights.py --write-zones`
writes; the normalised miss term (section 9 change 1) and per-threshold exposure (change 2) are built. The V1
placeholders (P_z = 1, w = (1, 1, 1), a = (0.05, 0.005, 0.001)) are gone. The derivation below is kept as written for
the draft; an outside review is optional and post-hoc.

Files:
- `scripts/derive_weights.py` computes everything below from one inputs block (`INPUTS` and the 46-row `ZONES`
  table). Change one input and run it again to regenerate.
- `hub/weights/d2_proposal.json` holds the proposed values, their ranges and sources, and the indicative re-scoring.
  The scorer never reads it.
- `data/v1/zones.json` holds, per zone, the exposures `E1`, `E2`, `E3` and the adopted costs `M_de` [3] and
  `A_de_per_hour` [3] (the JSON's `zones.*.M_de_full_miss` and `A_de_per_needless_hour`, E as integers, M and A to 4
  significant figures). Its manifest row (`data/v1/manifest.d/sealevel.json`) carries the sha256.

Commands:
- `.venv/bin/python scripts/derive_weights.py` prints the proposal.
- `--rescore` adds the indicative re-scoring, with two checks: the placeholder re-score against the logged C, and the
  shipped `zones.json` coefficients against `scoring.score_levels` (4.7e-10 de).
- `--rescore --write` also writes the JSON.
- `--write-zones` writes the costs into `data/v1/zones.json` and updates its manifest row. Two runs give the same
  bytes. Run it after any change of an input, then re-run the references.

The output is deterministic: the Monte Carlo seed is fixed, and two runs give byte-identical JSON.

Inputs come from three research memos of 2026-12-17: A (cost of an unneeded warning), B (harm of a missed threshold)
and C (exposure per zone). Their downloaded sources sit outside the repository, under
`/private/tmp/claude-502/s/110436036710/scratchpad/d2/{topicA,topicB,exposure}/`. Tags used throughout:
- **[M]** measured: a value read from a primary source;
- **[D]** derived: the arithmetic is shown;
- **[A]** assumed: the reviewer can change it.

## Decisions (2026-12-17)

The proposal is adopted as the project's own best recommendation, without waiting for the external review: the
normalised scorer with per-threshold exposure (sections 5 and 9). The answers to section 10's questions:

1. **Precaution: none.** The score is pure expected deaths-equivalent, with no multiplier on M. A precaution
   multiplier π on every M gives the same S as dividing every A by π, so the sensitivity is reported instead
   (dataset card; `runs/refs-v1c`, pooled S eval / dev):

   | Player | adopted (π = 1) | π = 3 | π = 14.6 (= FA ratio p05) |
   |---|---:|---:|---:|
   | R3 forecast rule | −0.170 / 0.312 | 0.023 / 0.566 | 0.100 / 0.667 |
   | R2 magnitude rule | −2.728 / −23.33 | −0.687 / −7.55 | 0.124 / −1.28 |
   | R5 PTWC's real products | −3.660 / −15.15 | −0.712 / −4.69 | 0.460 / −0.54 |
   | R1 always level 3 | −153.6 / −3805 | −50.5 / −1268 | −9.57 / −259 |

2. **Advisory quantities as derived** (D1, the beach-closure value, c1, I1). Harbour and vessel damage avoided stays
   out of M_1: the scorer counts people, not property. This leaves the advisory's value low where harbours are large
   (California 2010 and 2011).
3. **φ2 = 0.057 and φ3 = 0.070 stay as stated assumptions**, with their sensitivity (section 6: over φ2's range a_2
   runs 0.35 → 0.0053; over N3's, w_3/w_2 runs 7.5 → 224).
4. **No compliance scaling of A_2.** Every zone's evacuation cost rests on the people present in it, as derived.
5. **Normalised miss term, β = 0.5.** The dataset card reports β = 0.3 and 0.8.
6. **Exposure as modelled.** The 100-km extent rule and the modelled footprint are accepted, including its likely
   high bias in dense urban lowland (JP-BOSO, PH-MINDANAO). Japan and Chile stay multi-zone. NZ-KERMADEC keeps
   exposure 0: all its costs are 0, so its levels cost nothing, and it stays a listed zone (the prompt says so).
7. **No cry-wolf term.**
8. **One VSL for every zone:** US DOT's $14.2M, base year 2025.

Not adopted: the time-of-day exposure (section 9 item 3) and the one-off charge per raise (item 4). Both would break
the separable per-minute cost, on which the clairvoyant, R3's per-minute Bayes rule and the reward bound rely.

The external review becomes optional and post-hoc: comments are welcome and would lead to a new scoring version.

**Under the adopted scorer** (`runs/refs-v1c`, docs/runner.md): pooled eval S R1 −153.6, R2 −2.728, R3 −0.170, R5
−3.660; dev R1 −3805, R2 −23.33, R3 0.312, R5 −15.15; showcase R1 0.034, R2 0.012, R3 0.216, R5 −0.027. The eval idle
cost is 67.6 de, of which Illapel 2015 holds 68%; the dev idle cost is 1.26 de, of which Iquique 2014 holds 96%. The
one-bit GatedMax(8.2) policy of red team G3 scores eval S −25.6, so G3 passes.

## 0. Bottom line

1. **Units.** Every weight is in deaths-equivalent (de). Money converts at one value of a statistical life (VSL) for
   every zone: US DOT's $14.2M for base year 2025 [A]. Injuries convert with DOT's fractions of VSL [M].
2. **The scorer's "full miss" is not P_z w_k (1 − a_k).** The miss density m adds up to 1 over the hour before arrival.
   It then adds 1 per hour from T_z to T_end(k). So a zone that is never warned pays P_z w_k (1 − a_k)(1 + h_zk).
   On the dev split, the mean of h over zone-events is 5.65 h, 6.17 h and 2.77 h for k = 1, 2, 3 [M, truth at
   44a3fb9].
   - Under the placeholders, one never-warned zone therefore costs as much as **126, 1,427 and 3,766 zone-hours** of
     needless advisory, warning and major warning.
   - Counting only the pre-arrival hour gives 19, 199 and 999.
   - Section 2 gives both mappings.
3. **Proposed values.** The same measured costs give two sets of constants: one for a recommended scorer change
   ("normalised") and one that drops into today's scorer.

| Quantity | V1 placeholder | **Normalised scorer (recommended)** | MC 5–95% | Today's scorer, drop-in | MC 5–95% |
|---|---:|---:|---:|---:|---:|
| a_1 (advisory) | 0.05 | **0.23** | 0.065–0.73 | 0.67 | 0.32–0.95 |
| a_2 (warning) | 0.005 | **0.051** | 0.0037–0.53 | 0.28 | 0.026–0.89 |
| a_3 (major) | 0.001 | **0.0028** | 0.00016–0.026 | 0.011 | 0.0006–0.091 |
| w_1 / w_2 | 1 | **0.0060** | 0.00044–0.075 | 0.011 | 0.0012–0.079 |
| w_3 / w_2 | 1 | **26.9** | 1.1–865 | 39.3 | 2.0–754 |
| w_2, absolute | – | 1.09e-4 de per person | | 2.0e-5 de per person | |
| P_z | 1 | **E2_z**: people present in the standard evacuation zone, 24-h mean, 0 to 440,000 (section 3) | | same | |
| Zone-hours of needless level k that cost as much as one never-warned zone | 126 / 1,427 / 3,766 | **3.3 / 18.6 / 352** | | 3.3 / 18.6 / 352 | |
| Lowest probability of reaching threshold k at which an 8-h level k pays off: 8 / (8 + zone-hours) | 0.060 / 0.0056 / 0.0021 | **0.71 / 0.30 / 0.022** | | same | |

   Both forms price a whole event the same way. They differ only in how they split the miss cost between lead time and
   the hours after arrival. Compared with the placeholders, the measured costs make a needless warning hour about 77
   times as expensive relative to a miss (1,427 / 18.6), and a needless advisory hour about 38 times (126 / 3.3). They
   weight a missed ≥ 3 m crest about 27 to 39 times a missed 1 m crest, and they make a missed advisory nearly free
   next to a missed warning.

4. **Indicative re-scoring.** Pooled S, eval / dev. These are the same logs, which the agents played under the
   placeholder costs, re-scored before the adoption (truth at 44a3fb9, the earlier 18-event split). Section 7 has the
   full tables; the references re-run under the adopted scorer are in the Decisions section above.

| Player | V1 placeholders | Normalised, per-threshold exposure (recommended) | Today's scorer, drop-in constants |
|---|---:|---:|---:|
| GPT-6.1 Terra (run 1) | **0.89** / 0.85 | −8.76 / −0.21 | −13.26 / 0.06 |
| Claude Opus 5.5 (run 1) | 0.69 / **0.87** | **0.04** / **0.65** | −0.36 / **0.77** |
| R5 PTWC real products | 0.82 / 0.65 | −12.34 / −1.51 | −18.17 / −1.04 |
| R3 forecast rule | 0.66 / 0.73 | −10.06 / −4.51 | −15.37 / −3.81 |
| R2 magnitude rule | 0.43 / 0.12 | −8.03 / −1.59 | −11.85 / −1.37 |
| R0 idle | 0 / 0 | 0 / 0 | 0 / 0 |
| R1 always level 3 | −1.34 / 0.01 | −463 / −69 | −670 / −59 |

   - Under every proposal variant, Claude ranks above Terra, R5, R3, R2 and R1 on both splits, and Terra drops far
     below it. Idle (S = 0) beats Claude on eval in some variants: today's-scorer constants, β = 0.3, single-zone
     JP/CL, and the false-alarm-ratio 95th percentile.
   - Under the central proposal, every player except Claude (and the clairvoyant) does worse than idle on the eval
     split.
   - Kamchatka 2025 holds 98.9% of the eval idle cost. There, Terra paid 131 de of needless warnings, mostly in
     JP-BOSO, PE-CALLAO, EC-LIBERTAD and JP-SANRIKU, against 13.7 de of misses that doing nothing would have cost.
   - This is **indicative only**: agents told these costs would have acted differently.

5. **Main uncertainties**, in order of their effect on a_2 and w_3 / w_2 (section 6):
   - **φ2, φ3** [A]: the share of the evacuation-zone population that a 1–3 m or ≥ 3 m crest actually floods.
   - **D2** [D]: mortality in a 1–3 m footprint, from near-field fragility curves.
   - **The shadow-evacuation factor** [A]: people moving from outside the zone.
   - **D1** [D, n = 1]: drowning rate of beach users in a 0.3–1 m event.
   - **The value of lost beach time** [D].

   In the normalised form, the 5–95% interval of a_2 spans a factor of about 140. The placeholder a_1 lies below the
   5th percentile in both forms. The placeholder a_2 lies near the 5th percentile in the normalised form and below it
   in today's form.

## 1. Units and the single VSL

- Unit: deaths-equivalent (de). One de is one statistical death; an injury counts as a fraction of a death.
- **VSL = $14.2M** for analyses with base year 2025 [A, as D2 asks: one value, stated]. Source: US DOT, Departmental
  Guidance on Valuation of a Statistical Life, table "Current and Prior Year VSL Value"
  (https://www.transportation.gov/office-policy/transportation-policy/revised-departmental-guidance-on-valuation-of-a-statistical-life-in-economic-analysis).
  The live site returned HTTP 403, so it was read through a Wayback copy saved in topicB/dot/wb_vsl.html.
- Cross-check: HHS central $13.6M, with low and high $6.3M and $20.7M, for 2025 (ASPE, Standard Values for Regulatory
  Impact Analysis 2025, Table 1, p.2,
  https://aspe.hhs.gov/sites/default/files/documents/639756a60fbe7e51786bcec176ad52f1/Standard-RIA-Values-2025.pdf)
  [M].
- **Injuries** [M]: fractions of VSL by maximum AIS level are minor 0.003, moderate 0.047, serious 0.105, severe 0.266
  and critical 0.593 (DOT VSL Guidance 2021 Update, Table 2, p.10,
  https://web.archive.org/web/2024id_/https://www.transportation.gov/sites/dot.gov/files/2021-03/DOT%20VSL%20Guidance%20-%202021%20Update.pdf).
  "Serious" is mapped to MAIS 3, and minor injuries and mild heatstroke to MAIS 1 [A].
- **What VSL changes.** Only the money terms scale as 1/VSL: lost time, business disruption and beach value. The harm
  terms do not.
  - At the HHS low/high VSL, the normalised a_k become (0.41, 0.10, 0.0059) and (0.17, 0.037, 0.0021).
  - w_3 / w_2 moves only from 25.6 to 27.3.
- **Dollar years.** Converted to 2025$ with approximate CPI-U factors [A, memo A]: 2001 ×1.82, 2008 ×1.50, 2016 ×1.34,
  2024 ×1.03.

## 2. How the scorer's constants map to costs (algebra check)

The scorer (contract §7) charges, per zone z, minute t and threshold k:

    c_z(t) = P_z Σ_k w_k [ (1 − a_k) m_zk(t) 1(Y_zk ≥ θ_k) 1(l_z(t) < k) + (a_k/60) 1(¬ok_zk(t)) 1(l_z(t) ≥ k) ]

Write each zone-threshold pair as two coefficients:
- the miss coefficient P_z w_k (1 − a_k), in de per unit of m;
- the false-alarm coefficient P_z w_k a_k, in de per needless zone-hour.

Then P_z w_k is their sum and a_k is the false-alarm share. Facts that follow from the code:

1. **Thresholds add.** A zone at level 0 with Z ≥ 3 m pays the miss terms of k = 1, 2 and 3. A level 3 on a null zone
   pays a_1 + a_2 + a_3 per hour. So every research quantity must be an **increment**:
   - A_zk is the extra cost per hour of level k over level k − 1.
   - M_zk is the extra harm avoided by raising level k − 1 to k when threshold k is reached.
2. **A correct level costs nothing.** While the threshold is reached and t ≤ T_end, holding the level costs nothing in
   the scorer. So A_zk is the whole evacuation cost, charged only to the needless part.
3. **Miss cost of a never-warned zone.**
   - The pre-arrival part sums to F(60) = 1 when the agent is paged at least 60 min before T_z.
   - The post-arrival part adds 1/60 per minute up to T_end(k).
   - The total is P_z w_k (1 − a_k)(1 + h_zk).
   - Measured over the dev split at 44a3fb9, the mean h̄_k is 5.65 h (n = 38), 6.17 h (n = 10) and 2.77 h (n = 1,
     Illapel 2015 CL-COQUIMBO) [M]. The script recomputes these values from git.
   - Over all 18 events the means are 6.56, 4.88 and 2.77 h.
   - Memo B reported 8.1, 6.0 and 2.8 h over 18 events with truth.json. The difference is unexplained; probably memo B
     read truth files on disk while they were being rebuilt. This memo uses the 44a3fb9 values throughout.
4. **One shape for every zone.** Today's scorer has one P_z per zone and one a_k per threshold. It can hold an
   arbitrary set of (A_zk, M_zk) exactly only if A_zk/M_zk is the same in every zone and P_z w_k has the same shape
   across zones. Section 3 shows when that holds.

**Two mappings of the same costs.** M_zk is the harm of a full miss per event, A_zk is per needless zone-hour, and
h̄_k is as above.

| | Normalised scorer (recommended; needs the change in section 9) | Today's scorer (constants only) |
|---|---|---|
| Miss density | β·[F(L) − F(L−1)] before T_z, plus (1 − β)/N_post(z,k) per scored minute in [T_z, T_end(k)] | unchanged |
| A never-warned zone pays | exactly M_zk | (1 + h_zk) / (1 + h̄_k) × M_zk, which is M_zk on average |
| P_z w_k | A_zk + M_zk | A_zk + M_zk / (1 + h̄_k) |
| a_k | A_zk / (A_zk + M_zk) | A_zk / (A_zk + M_zk / (1 + h̄_k)) |

- **Normalised form.** The brief's identity, "a full miss costs P_z w_k (1 − a_k)", holds exactly only here.
- **Today's scorer** is matched on totals: a zone that is never warned pays M on average. The price is that lead time
  is worth only 1/(1 + h̄) of a miss (15% for k = 1, 14% for k = 2 and 27% for k = 3), with the rest charged per
  post-arrival hour.
- Memo B argues that 30–80% of a far-field miss is avoidable only before arrival (central β = 0.5) [A]. Its evidence:
  - Hilo 1960: the largest wave came about an hour after the first.
  - California 2010: the largest surge came 5 h after onset.
  - Crescent City 2011: flooding about 20 h after onset (Wilson et al. 2013).
- **Matching M itself to each post-arrival hour.** The alternative, setting P_z w_k (1 − a_k) = M_zk in today's
  scorer, makes a never-warned zone pay (1 + h̄) M, which overstates misses 3.8 to 7.2 times. It is kept only as a
  sensitivity ("current, no h̄ division").

**Is a_k "well below 1"?** a_k = A/(A + M) always lies between 0 and 1, and it is a ratio within one threshold.
- In the normalised form, a_2 = 0.051 and a_3 = 0.0028 are well below 1.
- The advisory is not: a_1 = 0.23 in the normalised form and 0.67 in today's form.
  - The research gives a needless advisory hour about 1.0e-6 de per beach user, and the harm avoided by a needed
    advisory about 3.4e-6 de per beach user per event. Three to four hours of needless advisory therefore cost as much
    as a missed one.
  - Today's form divides the miss by 1 + h̄_1 = 6.65, which pushes a_1 higher still.
- This is a finding to review, not an algebra error (questions 1–2, section 10).

## 3. Exposure per threshold

Memo C gives three resident populations per zone, inside an extent of 100 km around the zone's gauge, on its side of
the Voronoi boundary with the other 45 scored gauges, in the same country, and excluding Tokyo Bay:
- P_inund: the maximum-class (extreme) zone;
- P_warn: the standard or historic zone;
- P_adv: people on beaches, in harbours and on boats by day.

The sources are official maps where they exist (Hawaii, American Samoa, Sanriku 2011, Callao, Gisborne, Iquique).
Elsewhere memo C used GHS-POP 2020 within land ≤ 15 m elevation and ≤ 2 km of the sea:
- validated against 9 official values: geometric-mean bias ×1.06, spread ×/÷1.45, worst ×/÷2;
- fitted on the same 9 values;
- biased high in dense urban lowland (×1.65 Honolulu, ×2.02 Lima).

The script turns these populations into 24-h means of the people present:

- **E1** = P_adv × τ_adv, with τ_adv = 0.525 [A]. Memo A's advisory multipliers are 1.0 by day (07–19 h) and 0.05 at
  night; their 24-h mean is 0.525.
- **E2** = (P_warn + V) × τ_res, with τ_res = 1.1 [A]. Memo C §4d gives the day population as 1.2 × the night one.
  - V is the hotel visitors in the standard zone, Hawaii only [D, memo C §4c]: 44% of the 2024 average daily visitor
    census. Hilo 4,400; Kawaihae 11,800; Kahului 22,900; Honolulu 49,100; Nawiliwili 12,500.
- **E3** = (P_inund + 1.26 V) × τ_res [D]. The extreme zone holds 26% more hotel visitors on Oahu (Wood et al. 2018),
  applied to every Hawaii zone [A]. E3x = E3 − E2 is the population that only a major warning moves.

Which term uses which exposure:

| Term | Exposure | Why |
|---|---|---|
| Advisory miss M_z1 and advisory false alarm A_z1 | E1 | an advisory clears beaches, harbours and boats |
| Warning false alarm A_z2 | E2 (E3 in single-zone jurisdictions) | a warning empties the standard zone; Japan and Chile empty the whole mapped zone |
| Warning miss M_z2 | φ2 × E2 | only the people inside the area a 1–3 m crest floods are at risk |
| Major false alarm A_z3 | E3 − E2 (0 in single-zone jurisdictions) | the extra people moved |
| Major miss M_z3 | φ3 × E3 | the people inside a ≥ 3 m footprint |

The 1 m and 3 m thresholds therefore use evacuation-zone (inundation) exposure, and the 0.3 m threshold uses advisory
exposure.

**The footprint fractions φ2 and φ3** bridge the evacuation-zone population to the people a wave actually floods.
- φ2 = N2 / median(E2) = 1,000 / 17,600 = **0.057** [A]. N2 is memo B's assumed number of people in the flooded
  footprint of a 1–3 m wave in a median zone: central 1,000, range 100–10,000. The range used is 0.0057 to 0.57.
- φ3 = N3 / median(E3) = 3,600 / 51,700 = **0.070** [D/A]. N3 = 50 de / 0.014 de per person. Memo B's per-zone w_3
  was about 140 de; it cut that to about 50 after a Hilo 1946 check (98 deaths × 1.2–1.5 × about 0.4 compliance).
  - Range 1,000–30,000 (φ3 = 0.019 to 0.58).
  - Japan 1960 (122 deaths, no warning, mostly Sanriku) implies about 0.01 for JP-SANRIKU, whose max-class zone is
    the 2011 footprint.
  - Hilo 1946, at today's exposure, implies about 0.2.
  - So φ3 probably differs between zones whose max-class map was drawn for a local megathrust (Japan, Chile, Peru,
    Hikurangi) and zones drawn for far-field waves (Hawaii). V1 uses one value.

**Consequences.**
- With person units, pooled skill is dominated by the large modelled zones. PH-MINDANAO and JP-BOSO hold 42% of
  ΣE2 (2.06M) and 43% of ΣE3 (6.10M), and memo C flags both as probably biased high.
- NZ-KERMADEC has P = 0 (only a staffed station), so it is no longer scored. A floor is a reviewer decision.
- Under the current scorer, P_z = E2_z. The other thresholds use the median ratios over the 45 zones with E2 > 0:
  E1/E2 = 0.148, E3/E2 = 3.0 and (E3 − E2)/E2 = 2.0 [D].
  - For most zones, memo C derived P_warn as 0.33 × P_inund, so the ratio for k = 3 is nearly exact.
  - The ratio for k = 1 varies from 0.05 (the atolls, Tumaco) to 1.0 (Rapa Nui; Valparaíso 0.89, Antofagasta 0.83).
  - Against per-threshold exposures, the re-scoring shows this approximation changes pooled S by 0.01–0.04 for Claude
    and 0.04–0.56 for Terra, whose eval S is between −9 and −13; no player changes rank (section 7).

Per-zone values (central, de; A per needless hour). P_z = E2 for both proposals. Ranges and source types per zone are
in the JSON (`zones.*.inputs`).

| Zone | E1 advisory | E2 standard zone (= P_z) | E3 max-class | M_z1 | M_z2 | M_z3 | A_z1 /h | A_z2 /h | A_z3 /h | Conf. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| HI-HILO | 1,102 | 7,069 | 15,486 | 0.0037 | 0.73 | 15 | 0.0011 | 0.039 | 0.035 | High |
| HI-KAWAIHAE | 1,418 | 13,619 | 20,425 | 0.0048 | 1.4 | 20 | 0.0014 | 0.076 | 0.028 | Low |
| HI-KAHULUI | 3,202 | 40,853 | 73,543 | 0.011 | 4.2 | 72 | 0.0033 | 0.23 | 0.14 | High |
| HI-HONOLULU | 18,375 | 125,510 | 288,053 | 0.062 | 13 | 281 | 0.019 | 0.7 | 0.68 | High |
| HI-NAWILIWILI | 1,680 | 16,591 | 30,547 | 0.0056 | 1.7 | 30 | 0.0017 | 0.092 | 0.058 | High |
| AS-PAGOPAGO | 788 | 6,928 | 11,484 | 0.0026 | 0.72 | 11 | 0.0008 | 0.038 | 0.019 | High |
| GU-APRA | 2,992 | 3,850 | 11,000 | 0.01 | 0.4 | 11 | 0.0031 | 0.021 | 0.03 | Low |
| JP-HOKKAIDO-E | 2,152 | 20,900 | 63,800 | 0.0072 | 2.2 | 62 | 0.0022 | 0.12 | 0.18 | Low |
| JP-SANRIKU | 10,500 | 110,000 | 345,384 | 0.035 | 11 | 337 | 0.011 | 0.61 | 0.98 | Medium |
| JP-BOSO | 73,500 | 418,000 | 1,320,000 | 0.25 | 43 | 1,287 | 0.075 | 2.3 | 3.8 | Low |
| JP-KII | 9,975 | 110,000 | 341,000 | 0.034 | 11 | 332 | 0.01 | 0.61 | 0.96 | Low |
| RU-KAMCHATKA | 3,622 | 7,370 | 22,000 | 0.012 | 0.76 | 21 | 0.0037 | 0.041 | 0.061 | Low |
| RU-KURILS | 121 | 814 | 2,420 | 0.00041 | 0.084 | 2.4 | 0.00012 | 0.0045 | 0.0067 | Very low |
| PH-MINDANAO | 49,875 | 440,000 | 1,320,000 | 0.17 | 46 | 1,287 | 0.051 | 2.4 | 3.7 | Low |
| ID-SULAWESI-N | 16,275 | 94,600 | 286,000 | 0.055 | 9.8 | 279 | 0.017 | 0.52 | 0.8 | Low |
| PG-MANUS | 945 | 12,100 | 37,400 | 0.0032 | 1.3 | 36 | 0.00097 | 0.067 | 0.11 | Low |
| SB-HONIARA | 4,252 | 25,300 | 75,900 | 0.014 | 2.6 | 74 | 0.0043 | 0.14 | 0.21 | Low |
| VU-EFATE | 1,838 | 10,670 | 31,900 | 0.0062 | 1.1 | 31 | 0.0019 | 0.059 | 0.088 | Low |
| NC-LOYALTY | 131 | 715 | 2,200 | 0.00044 | 0.074 | 2.1 | 0.00013 | 0.004 | 0.0062 | Very low |
| FJ-SUVA | 6,300 | 38,500 | 121,000 | 0.021 | 4 | 118 | 0.0064 | 0.21 | 0.34 | Low |
| TO-TONGATAPU | 1,522 | 17,600 | 53,900 | 0.0051 | 1.8 | 53 | 0.0016 | 0.098 | 0.15 | Low |
| WS-APIA | 3,622 | 17,600 | 53,900 | 0.012 | 1.8 | 53 | 0.0037 | 0.098 | 0.15 | Low |
| CK-RAROTONGA | 184 | 1,870 | 5,830 | 0.00062 | 0.19 | 5.7 | 0.00019 | 0.01 | 0.016 | Very low |
| PF-TAHITI | 4,095 | 19,800 | 60,500 | 0.014 | 2 | 59 | 0.0042 | 0.11 | 0.17 | Low |
| PF-MARQUESAS | 89 | 154 | 462 | 0.0003 | 0.016 | 0.45 | 9.1e-05 | 0.00085 | 0.0013 | Very low |
| NZ-EAST | 892 | 10,890 | 33,000 | 0.003 | 1.1 | 32 | 0.00091 | 0.06 | 0.092 | Medium |
| NZ-KERMADEC | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | Placeholder |
| CL-IQUIQUE | 5,775 | 22,000 | 65,245 | 0.019 | 2.3 | 64 | 0.0059 | 0.12 | 0.18 | Med-High |
| CL-ANTOFAGASTA | 7,350 | 8,910 | 27,500 | 0.025 | 0.92 | 27 | 0.0075 | 0.049 | 0.077 | Low |
| CL-COQUIMBO | 7,875 | 17,600 | 51,700 | 0.026 | 1.8 | 50 | 0.008 | 0.098 | 0.14 | Low-Med |
| CL-VALPARAISO | 13,650 | 15,400 | 46,200 | 0.046 | 1.6 | 45 | 0.014 | 0.085 | 0.13 | Low-Med |
| CL-TALCAHUANO | 12,075 | 51,700 | 154,000 | 0.041 | 5.3 | 150 | 0.012 | 0.29 | 0.43 | Low-Med |
| CL-RAPANUI | 121 | 121 | 363 | 0.00041 | 0.013 | 0.35 | 0.00012 | 0.00067 | 0.001 | Very low |
| PE-CALLAO | 68,250 | 93,500 | 282,047 | 0.23 | 9.7 | 275 | 0.07 | 0.52 | 0.78 | Med-High |
| EC-LIBERTAD | 8,925 | 70,400 | 209,000 | 0.03 | 7.3 | 204 | 0.0091 | 0.39 | 0.58 | Low |
| EC-GALAPAGOS | 578 | 5,170 | 15,400 | 0.0019 | 0.53 | 15 | 0.00059 | 0.029 | 0.043 | Low |
| CO-TUMACO | 3,045 | 55,000 | 165,000 | 0.01 | 5.7 | 161 | 0.0031 | 0.3 | 0.46 | Low |
| MX-GUERRERO | 4,725 | 12,100 | 35,200 | 0.016 | 1.3 | 34 | 0.0048 | 0.067 | 0.096 | Low |
| MX-MANZANILLO | 4,200 | 42,900 | 132,000 | 0.014 | 4.4 | 129 | 0.0043 | 0.24 | 0.37 | Low |
| SV-ACAJUTLA | 3,202 | 19,800 | 61,600 | 0.011 | 2 | 60 | 0.0033 | 0.11 | 0.17 | Low |
| CR-QUEPOS | 2,992 | 25,300 | 74,800 | 0.01 | 2.6 | 73 | 0.0031 | 0.14 | 0.21 | Low |
| MH-MAJURO | 462 | 9,240 | 27,500 | 0.0016 | 0.96 | 27 | 0.00047 | 0.051 | 0.076 | Medium |
| KI-TARAWA | 1,628 | 33,000 | 100,100 | 0.0055 | 3.4 | 98 | 0.0017 | 0.18 | 0.28 | Medium |
| KI-KIRITIMATI | 121 | 2,420 | 7,480 | 0.00041 | 0.25 | 7.3 | 0.00012 | 0.013 | 0.021 | Medium |
| FM-POHNPEI | 735 | 3,190 | 9,680 | 0.0025 | 0.33 | 9.4 | 0.00075 | 0.018 | 0.027 | Low |
| PW-MALAKAL | 320 | 2,530 | 7,810 | 0.0011 | 0.26 | 7.6 | 0.00033 | 0.014 | 0.022 | Low |

## 4. Each weight's formula and inputs

All values are per exposed person: central (5–95% range read as a split lognormal) [tag]. The Monte Carlo varies every
input marked "MC". VSL, τ, the visitor ratio and h̄ are held fixed.

### 4.1 False-alarm cost A_k (memo A)

**A_1** = beach_loss / VSL = $14.5 per user-hour / $14.2M = **1.02e-6 de per beach/harbour user-hour** [D].
- Range $7.5–89.5/h, MC.
- Source: Parsons, Leggett, Boyle & Kang, travel-cost RUM model, Univ. Delaware WP 08-10, abstract
  (https://ideas.repec.org/p/dlw/wpaper/08-10..html). Closing the Padre Island beaches loses about $28 per trip
  (2001$) [M].
- Arithmetic [D]: $28 × 1.82 = $51 (2025$), over a 3.5-h visit [A], = $14.5/h.
  - Low: $20 (2008$, the MRE 24(3):213–235 version) × 1.50 / 4 h = $7.5/h.
  - High: $180 per displaced trip × 1.50 / 3 h = $89.5/h.
- No measured harm from advisory-only actions was found, and no measured cost of port closure. Both are gaps.

**Evacuation cost per evacuee-hour** = VOT/VSL + harm = 2.43e-6 + 3.4e-7 = **2.77e-6 de** [D].
- **VOT** = $34.55/h [D]: the mean of HHS unpaid time ($19.75/h) and the fully loaded wage (2 × median $23.79 =
  $47.58/h), ×1.03 to 2025$.
  - Source: HHS 2025, p.4 (same PDF as section 1) [M, figures checked in the downloaded text].
  - Low: unpaid only, $20.3/h.
  - High: $85.6/h, business disruption in California's over-evacuation area. Wood, Wilson, Jones et al. 2017, Nat
    Hazards 86(2):619–643, doi:10.1007/s11069-016-2709-y, abstract: $122M for 159,271 employees over 1.5 days [M].
    Arithmetic [D]: 12 work-hours assumed [A], ×1.34 to 2025$.
- **Harm** = 3.4e-7 de per evacuee-hour (1.3e-7 to 1.6e-6) [D]. Japan, Kamchatka 2025, a daytime evacuation in a
  41 °C heat wave:
  - 1 death (a car went over a cliff while evacuating), 1 serious injury and 18 minor (FDMA 12th report, 14 Nov 2025,
    §2(1) table, https://www.fdma.go.jp/disaster/info/items/20250730kamutyatukatunami12.pdf) [M].
  - 12 heatstroke cases, 2 moderate and 10 mild (FDMA White Paper R7, special feature 2-2,
    https://www.fdma.go.jp/publication/hakusho/r7/report2/69384.html) [M].
  - In de [D]: 1 + 0.105 + 18 × 0.003 + 2 × 0.047 + 10 × 0.003 = 1.28 de.
  - Spread over 0.47M evacuees [D/A]: more than 2M residents were under instructions, and 23.5% of 4,300 surveyed
    evacuated (Cabinet Office, 1 Dec 2025, p.8, https://www.bousai.go.jp/jishin/pdf/r7_3shiryo1.pdf). That gives
    2.7e-6 per evacuee, spread over 8 h [A]; Honolulu 2025 lasted 8.1 h [M].
  - This rests on 1–2 deaths, so a single event's Poisson interval spans about ×0.03 to ×5.6.

**A_2** = evacuation cost × S = 2.77e-6 × 2 = **5.55e-6 de per person-hour present in the standard zone** [D].
- **S** = 2 (1–5), MC [A]: the shadow-evacuation and closure factor, people moving or losing time from outside the
  zone.
- Anchors:
  - City & County of Honolulu DEM After Action Report on 29 Jul 2025, Finding 8, p.11: "92% of trips by vehicle on Oahu
    were unnecessary"; "many businesses outside the evacuation zone closed"
    (https://download.veoci.com/ZFOi6y4jRaAV1HFx/Final.CCH_DEM_07-25Tsunami_AARdocx.pdf) [M, figure checked in the
    downloaded text].
  - Hawaii top-down against bottom-up [D]. Bernard 2005 (Nat Hazards 35(1):5–24, abstract) put an averted statewide
    evacuation at $68M, which is $119M in 2025$, or 8.4 de. 173,965 person-slots in the zone (USGS SIR 2007-5208,
    abstract) × 8 h × 2.8e-6 = 3.9 de. The ratio is 2.2.
- Check [D]: Oahu by day, 181k present × 8 h × 5.55e-6 = 8.0 de, close to the 8.4 de top-down.

**A_3** = evacuation cost × S_3 = 2.77e-6 × 1.5 = **4.16e-6 de per extra person-hour**, on E3 − E2 [D].
- **S_3** = 1.5 (1–2), MC [A]: fewer of the extra trips are unnecessary.
- The Oahu extreme zone holds 2.43 × the standard zone's person-slots (Jones, Peters & Wood 2018 USGS data release,
  doi:10.5066/F7862FNT; memo A §3.4) [D].

Left out of V1:
- A cry-wolf term. The evidence is mixed: Kanai & Katada 2012 (JASDIS 10:91) points one way; Sugiura et al. 2019
  (Geosciences 9(8):326), Trainor et al. 2015 (WCAS 7(4):333–352) and Dow & Cutter 1998 the other.
- A one-off charge per raise.
- Time-of-day factors, which section 9 describes as a scorer option.

### 4.2 Miss harm M_k (memo B)

**M_1** = c1 × D1 × I1 = 0.7 × 3.2e-6 × 1.5 = **3.36e-6 de per beach/harbour user per event** [D].
- **c1** = 0.7 (0.5–0.9), MC [A]: the share of beach and harbour users an advisory clears. No measurement was found;
  onlookers work against it.
- **D1** = 3.2e-6 (1e-6 to 1e-5), MC [D, n = 1]: Peru, Hunga Tonga 2022, an advisory-band event with no warning
  issued. 2 drowning deaths (INDECI, via Padilla et al. 2024, NHESS 24:3095, p.3096,
  https://nhess.copernicus.org/articles/24/3095/2024/) [M], over 2e5–2e6 beach users on a summer Saturday [A].
- **I1** = 1.5 (1.2–3), MC [A]: de per death, injuries added.

**M_2** = c2 × D2 × I2 × φ2 = 0.35 × 4e-3 × 1.3 × 0.057 = **1.03e-4 de per person present in the standard zone**
[D]. Per person inside the footprint it is 1.82e-3.
- **c2** = 0.35 (0.25–0.6), MC [A, anchored on surveys]:
  - Japan 2010 major warning: 37.5% evacuated (CAO/FDMA press release, 13 Apr 2010, p.1–3,
    https://www.bousai.go.jp/jishin/tsunami/hinan/pdf/100413-1kisya.pdf) [M, checked].
  - Miyagi 2025: 25.5% evacuated (https://www.pref.miyagi.jp/documents/61385/kekka.pdf) [M].
  - Iwate 2026: 26% of people inside the mapped zone and 40% of people who received an order evacuated (CAO,
    https://www.bousai.go.jp/jishin/tsunami/hinan/pdf/r8chosabunseki_2_iwate.pdf, p.3–4) [M, checked].
- **D2** = 0.4% (0.1–1.5%), MC [D]: mortality per unprotected person at depths of about 0–1.5 m.
  - Koshimura, Namegaya & Yanagisawa 2009, 土木学会論文集B 65(4):320–331, Table 3, p.326: Φ[(h − 3.92)/1.15], which
    gives 0.56% at 1 m and 1.8% at 1.5 m (https://www.jstage.jst.go.jp/article/jscejb/65/4/65_4_320/_pdf).
  - Suppasri et al. 2016, Front. Built Environ. 2:32, Table 4, p.10 (1.3% at 1 m,
    https://www.frontiersin.org/articles/10.3389/fbuil.2016.00032/pdf).
  - Both are near-field fragilities. Far-field flows are slower, which argues for the low end.
- **I2** = 1.3 (1.2–1.5), MC [A]: Hilo 1960 had 282 seriously injured to 61 deaths (USGS Circular 1187,
  https://pubs.usgs.gov/circ/c1187/).
- **φ2**: see section 3.

**M_3** = w3_person × φ3 = 0.014 × 0.070 = **9.75e-4 de per person present in the max-class zone** [D].
- **w3_person** = 0.014 (0.003–0.096), MC [D, memo B §5]: I3 × [(1 − s) c3 D3u + s (c3 − c2) D3l] = 1.2 × [0.7 × 0.4
  × 0.03 + 0.3 × 0.1 × 0.10].
  - s is the share of the footprint in the lower strip, c3 the major-warning compliance, and D3u, D3l the mortality in
    the upper and lower strips. All are [A], anchored on the CAO 2003 and 2011 materials and the Koshimura fragility.
- **φ3**: see section 3.

### 4.3 The per-person values and the post-arrival division

| k | A_k, de per person-hour (base) | M_k, de per person per event (base) | M_k / (1 + h̄_k) for today's scorer |
|---|---:|---:|---:|
| 1 advisory | 1.02e-6 (E1) | 3.36e-6 (E1) | 5.05e-7 |
| 2 warning | 5.55e-6 (E2) | 1.03e-4 (E2) | 1.44e-5 |
| 3 major | 4.16e-6 (E3 − E2) | 9.75e-4 (E3) | 2.59e-4 |

**Scorer constants** [D], with P_z = E2, r1 = E1/E2 = 0.148, r3 = E3/E2 = 3.0 and r3x = (E3 − E2)/E2 = 2.0.

Normalised form:
- w_1 = (3.36e-6 + 1.02e-6) × 0.148 = 6.5e-7, and a_1 = 1.02 / 4.38 = 0.233.
- w_2 = 1.03e-4 + 5.55e-6 = 1.09e-4, and a_2 = 0.051.
- w_3 = 9.75e-4 × 3 + 4.16e-6 × 2 = 2.93e-3, and a_3 = 8.3e-6 / 2.93e-3 = 0.0028.

Today's form: the same with M / (1 + h̄):
- w = (2.26e-7, 2.0e-5, 7.84e-4);
- a = (0.669, 0.278, 0.0106).

## 5. Proposed values

- **Recommended: the normalised scorer** (section 9 change 1).
  - a = (0.23, 0.051, 0.0028).
  - w = (6.5e-7, 1.09e-4, 2.93e-3) de per person, which is (0.0060, 1, 26.9) normalised.
  - β = 0.5.
  - P_z = E2_z as in the table, optionally with per-threshold exposure (section 9 change 2).
- **Drop-in for today's scorer.**
  - `ALPHA` = (0.67, 0.28, 0.011).
  - `W` = (2.26e-7, 2.0e-5, 7.84e-4), or (0.011, 1, 39.3) normalised.
  - zones.json `population` = E2_z.
  - S does not depend on the overall scale, so the normalised w work equally well.
- The JSON carries both forms, the per-zone M and A, the per-zone sources and the Monte Carlo percentiles.

## 6. Sensitivity

**Monte Carlo** (20,000 draws, seed 20261217, exposures at central values) [D]:

| | Normalised: 5% / 50% / 95% | Today's scorer: 5% / 50% / 95% |
|---|---|---|
| a_1 | 0.065 / 0.26 / 0.73 | 0.32 / 0.70 / 0.95 |
| a_2 | 0.0037 / 0.058 / 0.53 | 0.026 / 0.31 / 0.89 |
| a_3 | 0.00016 / 0.0025 / 0.026 | 0.0006 / 0.0094 / 0.091 |
| w_1 / w_2 | 0.00044 / 0.0069 / 0.075 | 0.0012 / 0.012 / 0.079 |
| w_3 / w_2 | 1.1 / 32 / 865 | 2.0 / 37 / 754 |
| zone-hours per never-warned miss, k = 1 / 2 / 3 (both forms) | 0.38 / 2.9 / 14 · 0.90 / 16 / 273 · 38 / 395 / 6,100 | same |

**One input at a time** (normalised form; the input at its low → high end):
- **a_2** moves most with:
  - N2 (φ2): 0.35 → 0.0053;
  - D2: 0.18 → 0.014;
  - S: 0.026 → 0.12;
  - VOT: 0.033 → 0.11;
  - VSL: 0.10 → 0.037;
  - c2: 0.070 → 0.030.
- **a_1** moves with:
  - D1: 0.49 → 0.089;
  - beach value: 0.14 → 0.65;
  - I1: 0.28 → 0.13;
  - c1: 0.30 → 0.19.
- **w_3 / w_2** moves with:
  - N3: 7.5 → 224;
  - w3_person: 5.8 → 184;
  - N2: 185 → 2.8;
  - D2: 93 → 7.5.

**Placeholders against these ranges.** The placeholder a_1 = 0.05 lies below the 5th percentile in both forms. a_2 =
0.005 lies near the 5th percentile in the normalised form and below it in today's form. a_3 = 0.001 lies inside both
intervals. Equal weights w = (1, 1, 1) lie far outside: the 95th percentile of w_1/w_2 is 0.08, and the 5th
percentile of w_3/w_2 is 1.1.

## 7. Indicative re-scoring

**Method.**
- Inputs: the 90 episode logs in `runs/refs-v1` (R0, R1, R2, R3, R5 and the clairvoyant), `runs/terra-v1` and
  `runs/claude-v1`, which are the first run of each model.
- Truth, zones and events come from commit 44a3fb9 through `git show`, because the truth files on disk are being
  rebuilt.
- `scripts/derive_weights.py` reuses `scoring.truth_arrays`, `scoring._terms`, `products.level_matrix` and
  `logs.products_from_log`. It replaces only the final weighted sum with per zone-threshold coefficients.
- Check: with the placeholders it matches `scoring.score_levels` and every logged C to within 5e-7.
  - It reproduces the README's dev values (Claude 0.867, Terra 0.850, R3 0.733, R5 0.652, R2 0.119).
  - The first-run eval values are Claude 0.689 and Terra 0.894. The README reports 0.726 and 0.890 over 3 runs.
  - The README's a × 10 check also matches: Claude 0.369, Terra −0.840, R5 −1.486.
- S is pooled: 1 − ΣC / ΣC_idle over the split.

**INDICATIVE.** The agents (and the R3 rule, whose thresholds are the placeholder a_k) acted on the placeholder costs
that the system prompt spells out (`prompt.py`). Told these costs they would act differently.

**Main variants**, pooled S, eval / dev:

| Player | V1 placeholder | placeholder a × 10 (README check) | Normalised, per-threshold exposure (recommended) | Normalised, constants (P_z = E2) | Today's scorer, constants | Normalised costs, equal P_z = 1 |
|---|---:|---:|---:|---:|---:|---:|
| Clairvoyant | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| GPT-6.1 Terra (run 1) | 0.89 / 0.85 | −0.84 / −0.67 | −8.76 / −0.21 | −9.13 / −0.15 | −13.26 / 0.06 | −4.50 / 0.20 |
| Claude Opus 5.5 (run 1) | 0.69 / 0.87 | 0.37 / 0.42 | 0.04 / 0.65 | 0.02 / 0.67 | −0.36 / 0.77 | 0.35 / 0.66 |
| R5 PTWC real products | 0.82 / 0.65 | −1.49 / −2.00 | −12.34 / −1.51 | −12.61 / −1.45 | −18.17 / −1.04 | −4.75 / −0.79 |
| R3 forecast rule | 0.66 / 0.73 | −1.21 / −1.83 | −10.06 / −4.51 | −10.62 / −4.68 | −15.37 / −3.81 | −5.45 / −1.67 |
| R2 magnitude rule | 0.43 / 0.12 | −0.64 / −4.87 | −8.03 / −1.59 | −8.07 / −1.56 | −11.85 / −1.37 | −3.39 / −0.74 |
| R0 idle | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| R1 always level 3 | −1.34 / 0.01 | −39.6 / −14.7 | −463 / −68.6 | −476 / −69.3 | −670 / −59.5 | −212 / −26.0 |

**Sensitivities of the recommended variant**, pooled S, eval / dev. The last two columns are today's-scorer variants
for comparison.
- "FA ratio p05/p95" scales every A by the 5th or 95th Monte Carlo percentile of A_2/M_2 against its central value
  (×0.068 and ×20.8).
- "Single-zone JP/CL" makes any warning in Japan or Chile empty the whole max-class zone.
- "Current, no h̄ division" is today's scorer with P_z w_k (1 − a_k) = M_zk, an upper bound on misses.

| Player | FA ratio p05 | FA ratio p95 | β = 0.3 | β = 0.8 | single-zone JP/CL | current, no h̄ division | current, per-threshold | current, equal P |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GPT-6.1 Terra (run 1) | 0.33 / 0.77 | −202 / −20.8 | −8.75 / −0.02 | −8.77 / −0.61 | −13.00 / −0.92 | −0.93 / 0.72 | −12.70 / 0.02 | −8.14 / 0.35 |
| Claude Opus 5.5 (run 1) | 0.68 / 0.79 | −13.4 / −2.19 | −0.04 / 0.75 | 0.18 / 0.45 | −0.27 / 0.60 | 0.50 / 0.85 | −0.32 / 0.76 | 0.06 / 0.77 |
| R5 PTWC real products | −0.03 / 0.58 | −274 / −45.9 | −12.36 / −1.15 | −12.30 / −2.28 | −27.78 / −2.38 | −1.78 / 0.45 | −17.72 / −1.08 | −8.41 / −0.48 |
| R3 forecast rule | 0.24 / 0.45 | −229 / −110 | −10.05 / −3.81 | −10.06 / −6.00 | −15.40 / −8.22 | −1.20 / −0.02 | −14.53 / −3.64 | −9.72 / −1.23 |
| R2 magnitude rule | 0.26 / 0.07 | −184 / −36.9 | −8.07 / −1.40 | −7.95 / −1.99 | −10.27 / −2.35 | −1.02 / −0.10 | −11.75 / −1.38 | −6.34 / −0.65 |
| R1 always level 3 | −30.7 / −3.77 | −9,641 / −1,447 | −462 / −60.5 | −463 / −85.8 | −500 / −74.6 | −90.6 / −11.3 | −650 / −58.6 | −353 / −22.3 |

In every row the clairvoyant scores 1 and R0 scores 0.

**Where the cost comes from** (de, recommended variant).

Idle cost by threshold (k = 1, 2, 3):

| Split | V1 placeholder (units) | Proposal (de) |
|---|---|---|
| eval | 196, 25, 0 | 1.0, 12.9, 0 |
| dev | 237, 68, 3.2 | 0.9, 16.3, 37.2 |

- **Advisory misses dominate today's score and almost vanish under the proposal.** Under the placeholders, advisory
  misses are 89% of the eval idle cost; under the proposal they are 7%.
- **Each split rests on one event.** Kamchatka 2025 holds 98.9% of the eval idle cost under the proposal (97.7% under
  the placeholders). Illapel 2015 holds 83.8% of the dev idle cost, through CL-COQUIMBO's 4.6 m crest, the only
  ≥ 3 m zone in the dev and eval splits.
- **Kamchatka 2025, eval** (doing nothing there would cost 13.7 de):
  - Terra: 131 de of needless levels and no misses.
  - Claude: 8.6 de of needless levels and 3.8 de of misses.
  - R5: 155 de of needless levels and 1.7 de of misses.
- **Largest eval false-alarm costs by zone:**
  - Terra: JP-BOSO 34.8, PE-CALLAO 14.5, EC-LIBERTAD 10.9, JP-SANRIKU 10.0, JP-KII 8.9.
  - R5: JP-BOSO 61.2, EC-LIBERTAD 21.5, PH-MINDANAO 20.8.
  - Claude: HI-HONOLULU 4.6, JP-SANRIKU 1.6.
- **What the ranking depends on.** It hinges on large Japanese, Philippine and South American zones. The modelled
  exposures of JP-BOSO and PH-MINDANAO are probably biased high, by about ×1.7–2 going by the urban-lowland
  validation zones (memo C). Halving both changes no player's rank on either split. Eval / dev S becomes:
  Claude 0.06 / 0.66, Terra −7.40 / −0.21, R5 −9.53 / −1.50, R3 −8.73 / −3.97, R2 −6.19 / −1.51.

**Reading the result.**
- In every proposal variant, Claude ranks above every other model and reference except idle on both splits. Idle
  beats Claude on eval in four of the variants (today's-scorer constants, β = 0.3, single-zone JP/CL, FA ratio p95).
- Only at the 5th percentile of the FA:miss ratio does any player other than Claude beat idle on eval (Terra 0.33,
  R3 0.24, R2 0.26).
- **Hindsight, not ex-ante optimality.** That PTWC's real products score far below idle on these zones says that,
  with hindsight, their needless levels cost more people-equivalents than the misses they prevented. Real centres act
  ex ante, under forecast uncertainty and with other objectives. Whether the benchmark should include a precaution
  premium is question 1 below.

## 8. What is measured and what is assumed

| Input | Value | Status |
|---|---|---|
| VSL | $14.2M | measured (DOT) and adopted as a single value [A] |
| Injury fractions of VSL | DOT MAIS table | [M] |
| Value of time | $34.55/h (20.3–85.6) | [M] HHS figures; the averaging and 2025$ conversion are [D/A] |
| Evacuation harm | 3.4e-7 de per evacuee-hour | [D] from one event (Japan 2025); duration 8 h [A] |
| Shadow factors S, S_3 | 2 (1–5), 1.5 (1–2) | [A], anchored on Honolulu 2025 and the Hawaii cost ratio |
| Beach-closure value | $14.5 per user-hour | [D] from one RUM study; visit length [A] |
| c1 | 0.7 | [A], no measurement |
| D1 | 3.2e-6 | [D], n = 1 event plus an assumed beach population |
| c2 | 0.35 | [A] anchored on three surveys [M] |
| D2 | 0.4% | [D] from near-field fragility fits [M] |
| I1, I2, I3 | 1.5, 1.3, 1.2 | [A]; I2 checked on Hilo 1960 |
| w3_person | 0.014 | [D], built from assumed s, c3, D3u, D3l |
| φ2, φ3 | 0.057, 0.070 | [A]; the most important unmeasured inputs |
| Exposures P_inund, P_warn, P_adv | per zone | official [M] for 12 zones, modelled [D] elsewhere; P_warn = 0.33 × P_inund [D] outside Hawaii and American Samoa; P_adv anchored on Oahu only [A] |
| τ_adv, τ_res, visitor ratio | 0.525, 1.1, 1.26 | [A], [A], [M] for Oahu applied to Hawaii [A] |
| h̄_k | 5.65, 6.17, 2.77 h | [M] from truth (k = 3: n = 1) |
| β | 0.5 (0.3–0.8) | [A] |

## 9. Scorer and prompt changes

**Built on 2026-12-17** (`SCORING_VERSION` "v1c-1", `PROMPT_VERSION` "p5", `docs/CONTRACT-v1.md` sections 2, 7 and 8),
except items 3 and 4, which are not adopted. The text below is the specification as written for the draft; each item
starts with what was built.

1. **Built.** `scoring._densities` returns the pre-arrival density and the post-arrival mask, and `_terms` combines
   them with `BETA` = 0.5. **Normalised miss term** (recommended). In `_terms`, return the pre-arrival density and the post-arrival mask
   separately, and use
   `m = β · m_pre + (1 − β) · post / N_post(z,k)`, with N_post the number of scored minutes in [T_z, T_end(k)].
   - A never-warned zone then pays exactly P_z w_k (1 − a_k), and a_k = A/(A + M).
   - `zone_minute_cost` (the clairvoyant) follows unchanged.
   - Implemented for the re-scoring as `normalised_density` in the script.
2. **Built.** `scoring.cost_arrays` reads `M_de` and `A_de_per_hour` [Z,3] from the zones (`--write-zones`);
   `truth_arrays` no longer returns P. **Per-threshold exposure, with separate miss and false-alarm coefficients.**
   zones.json gains, per zone, `M_de` [3]
   and `A_de_per_hour` [3] (the JSON's `zones.*.M_de_full_miss` and `A_de_per_needless_hour`), or the exposures
   `E1`, `E2`, `E3` with the per-person rates.
   - `truth_arrays` returns matrices [Z,3] in place of the scalar `P`.
   - The miss term becomes `M[:, :, None] · m · reached · below · scored`, and the false-alarm term
     `A[:, :, None] / 60 · fa_mask`.
   - W and ALPHA then disappear from the scorer.
   - Needed because the advisory exposure is not proportional to the evacuation-zone exposure across zones, and A_z3
     uses E3 − E2 while M_z3 uses E3.
   - The re-scoring shows that the approximation through P_z = E2 changes pooled S by 0.01–0.04 for Claude and
     0.04–0.56 for Terra, with no change of rank. It is optional for V1 and needed for exactness.
3. **Not adopted** (it would break the separable per-minute cost). **Time of day** (optional). Local solar time at T_z (longitude / 15 h) could select day or night exposure: E1 × 1.0
   by day, × 0.05 at night; E2 and E3 × 1.2 and × 1.0; A_2 cost per person, per memo A, × 1.0 by day and × 0.4 at night,
   renormalised. V1 uses 24-h means.
4. **Not adopted** (same reason). **One-off charge per raise** (optional, memo A): about 1–2 h of A_2 per new raise, because each flip triggers a new
   evacuation trip.
5. **Built** (prompt p5: costs in de, M_de and A_de_per_hour per zone and threshold, the β split and the break-even
   probability; `list_zones` returns E1–E3, M_de and A_de_per_hour). **Prompt and tools.** The system prompt states the placeholder costs and equal zone weights (`prompt.py`, "HOW YOU
   ARE SCORED"). It would need the new a_k, w_k and per-zone exposure, and `list_zones` should return each zone's
   P_z (or E1–E3).
6. **Built**, as the per-minute Bayes rule from the scorer's terms (`references.bayes_level`; docs/runner.md).
   **References.** R3 sets a zone to the highest k with P(Y ≥ θ_k) ≥ a_k. With the new costs its natural threshold
   is the break-even probability A·T / (A·T + M), not a_k.
7. **Kept at 0** (decision 6). **NZ-KERMADEC.** With person units its P is 0 and the zone stops counting. Either keep it at 0 or set a floor.

## 10. Questions for the external reviewer

Answered for now by the Decisions section above; a reviewer's answers remain welcome.

1. **Precaution.** In person units at one VSL, the measured costs make a needless 8-h warning break even at
   P(Z ≥ 1 m) ≈ 0.3, and a needless advisory at P(H2 ≥ 0.3 m) ≈ 0.7. Real warning centres warn far more readily.
   Should the benchmark score pure expected de, or add an explicit precaution multiplier on M? If a multiplier, what
   value and on what basis?
2. **Advisory.**
   - D1 rests on one event (Peru 2022) and an assumed beach population.
   - The beach-closure cost is a full recreational-trip loss.
   - Harbour and vessel damage avoided (California 2010: more than $3M; 2011: more than $50M; Wilson et al. 2013) is
     left out of M_1.
   Are these the right quantities for a_1 and w_1?
3. **Footprint fractions.** Is there a validated relation between the crest at a gauge (Z) and the population
   actually flooded, to replace φ2 and φ3? This is the single largest lever on a_2 and w_3/w_2.
4. **Evacuation cost transfer.**
   - A_2 is anchored on Hawaii's top-down productivity loss: S ≈ 2, everyone present in the zone bearing the cost.
   - In Japan 2025 only about 25% evacuated. A bottom-up Japanese estimate, 0.47M evacuees × 2.77e-6 ≈ 1.3 de per
     hour of warning, is about 2.8 times below what the model charges the four Japanese zones per needless warning
     hour: ΣE2 = 658,900 × 5.55e-6 ≈ 3.7 de/h.
   Should A_2 scale with local compliance? Should M_2 and A_2 then share the same compliance factor?
5. **Post-arrival term.** Adopt the normalised miss term? With what β (the share of harm only a pre-arrival product
   avoids)?
6. **Exposure.**
   - Accept the 100-km extent rule and the modelled footprint, including its bias high in dense urban lowland
     (JP-BOSO and PH-MINDANAO together are 42% of the warning exposure)?
   - Treat Japan and Chile as single-zone jurisdictions?
   - Keep NZ-KERMADEC at 0?
7. **Cry wolf.** No term in V1, because the measured evidence is mixed (memo A §3.5). Do you agree?
8. **VSL.** One US value for every zone, as D2 requires. Across HHS low to high, a_2 moves from 0.10 to 0.037. Is
   that acceptable, or should the money terms use another single value?

## 11. Sources

**Memo A** (false-alarm costs; sources under `scratchpad/d2/topicA/src/`):
- US DOT VSL guidance (URL in section 1).
- HHS/ASPE Standard RIA Values 2025, Table 1 p.2 and p.4.
- Wood, Wilson, Jones et al. 2017, Nat Hazards 86(2):619–643, doi:10.1007/s11069-016-2709-y (abstract).
- Bernard 2005, Nat Hazards 35(1):5–24 (abstract, https://ideas.repec.org/a/spr/nathaz/v35y2005i1p5-24.html).
- Honolulu DEM After Action Report 2025: Finding 8 p.11, timeline p.4, Observation 3 p.6 (URL in 4.1).
- USGS SIR 2007-5208 (https://pubs.usgs.gov/publication/sir20075208).
- Jones, Peters & Wood 2018, USGS data release, doi:10.5066/F7862FNT.
- Wood, Jones, Peters & Richards 2018, IJDRR 28:271–283, doi:10.1016/j.ijdrr.2018.03.009.
- FDMA 12th report (14 Nov 2025) and White Paper R7 (URLs in 4.1).
- Cabinet Office, 1 Dec 2025, pp.8, 11–12 (URL in 4.1).
- Miyagi Prefecture survey, 28 Oct 2025 (URL in 4.2).
- Parsons et al., Univ. Delaware WP 08-10, and Marine Resource Economics 24(3):213–235 (2009).
- State of Hawaii Data Book 2024, Table 7.47 (https://files.hawaii.gov/dbedt/economic/databook/2024-individual/07/074724.pdf).
- Kanai & Katada 2012, JASDIS 10:91, doi:10.24709/jasdis.10.0_91.
- Sugiura et al. 2019, Geosciences 9(8):326.
- Trainor et al. 2015, WCAS 7(4):333–352.

**Memo B** (miss harm; sources under `scratchpad/d2/topicB/`):
- DOT VSL Guidance 2021 Update, Table 2 p.10 (URL in section 1).
- Cabinet Office WG material, 27 Apr 2021, 資料2, slides 19–23 (https://www.bousai.go.jp/jishin/nihonkaiko_chishima/WG/pdf/dai6kai/siryo2.pdf).
- Koshimura, Namegaya & Yanagisawa 2009, Table 3 p.326 (URL in 4.2).
- Suppasri et al. 2016, Table 4 p.10 (URL in 4.2).
- Central Disaster Management Council 2003, 資料4 参考資料 別紙1 p.3 (https://www.bousai.go.jp/kaigirep/chuobou/senmon/tounankai_nankaijishin/9/pdf/siryou4.pdf).
- Cabinet Office 2011 Tohoku survey, pp.1–4 (https://www.bousai.go.jp/kaigirep/chousakai/tohokukyokun/7/pdf/1.pdf).
- USGS Circular 1187 (Atwater et al. 2005).
- Padilla et al. 2024, NHESS 24:3095, p.3096 and p.3106.
- Wilson et al. 2013, Pure Appl. Geophys. 170:1127–1147 (https://www.conservation.ca.gov/cgs/Documents/Tsunami/Wilsonetal_2010and2011tsunamis_%20in_CA.pdf).
- Cabinet Office, 30 Oct 2025, 資料3, pp.2–4 (https://www.bousai.go.jp/jishin/pdf/r7_2shiryo3.pdf).
- CAO/FDMA, 13 Apr 2010 (URL in 4.2).
- Cabinet Office 2026 Iwate survey, pp.3–4 (URL in 4.2).
- Doocy et al. 2013, PLOS Currents Disasters, PMC3644289.

**Memo C** (exposure; sources and model under `scratchpad/d2/exposure/`):
- Wood, Peters & Jones 2025, USGS data release, doi:10.5066/P13GXERU.
- Hawaii State Hazard Mitigation Plan 2023, §4.13, Tables 4.13-18 to 4.13-20, pp.4.13-28 and 4.13-29.
- USGS SIR 2007-5208, PDF p.20.
- USGS SIR 2016-5053.
- Wood et al. 2018, IJDRR 28:271.
- DBEDT Data Book 2024, Tables 7.06, 7.07 and 7.47.
- Statistics Bureau of Japan 2011, inundated-area population tables (sinsui03.pdf, sinsui04.pdf).
- CENEPRED 2020, Lima–Callao scenario, Tablas 12–14, pp.43–45.
- Hikurangi Response Planning Toolbox 2020, PDF p.124.
- INE Chile, 12 Aug 2021 (SIEDU), and La Tercera 2019.
- GHS-POP R2023A, doi:10.2905/2FF68A52-5B5B-4A22-8F40-C41DA8332CFE.
- SRTM15+ v1 via NOAA CoastWatch ERDDAP.

Full URLs for memo C are in its reference list, which is kept with the memo. The 46-row table in the script (`ZONES`)
transcribes memo C's section 5, with official counts used for central values where memo C rounded them.

**Checked against the downloaded files** while drafting this memo: the DOT $14.2M VSL; the HHS $13.6M VSL, $19.75/h
and $23.79/h; the DOT MAIS fractions; the AAR's 92% figure; the Hawaii Data Book attendance; the 37.5% (2010) and 26%
(2026) evacuation rates; and Koshimura's 3.92 / 1.15 fit. Every other value is as the memos report it.
