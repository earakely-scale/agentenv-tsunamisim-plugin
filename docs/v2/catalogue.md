# V2 scenario catalogue: Kuril-Kamchatka (M2) and the M3 zones

20,000 draws from the Tier-1 prior (`docs/v2/prior.md`) with a fixed seed (20261219), and each draw's outcomes at
every V1 zone in V1's truth conventions. The oracle will use it as its scenario set (PLAN decision 8: an importance
sampling proposal, certified later by SE ≤ 0.015). Code: `src/tsunamisim_v2/catalogue.py`; runner:
`scripts/v2_build_catalogue.py`; committed outputs: `data/v2/catalogue/<tag>_manifest.json` and
`<tag>_stability.json`.

## Status

**Built at 8′ on the 7-row store** (dry run), tag `kuril_kamchatka_pacific_4m_c2_36h_n20000_s20261219`. The lead
adopted the 14-row basis for Tier 1. Its 4′ catalogue, `kuril_kamchatka_r14_pacific_4m_36h_n20000_s20261219`, was
built at the end of the box run (05:05Z on 2026-12-20, `docs/v2/greens.md`). Its RU-KAMCHATKA column was invalid
until the receiver patch. The column's truth gauge, `ioc:petr`, was read at a cell of Avacha Bay that the 4′ grid cuts
off from the ocean, so its amplitudes were zero: P(H ≥ 0.3 m) was 0.0001, against 0.426 at 8′.

**On the patched and pruned store (2026-12-21).** The outcomes and report ran again twice:

- on the patched store (240 receivers, 05:42Z, 127 s);
- on the pruned one (239 receivers, 05:55Z, 131 s).

The scenarios and ETAs do not depend on the store, so they were reused unchanged. No zone reads a DART, and the prune
leaves the pack's gauge and zone arrays as they were (same size and CRC-32), so it changes no outcome: only the store's
sha256 in the meta changes.

- **Only RU-KAMCHATKA's column changed.** Every other zone's row of the stability file is identical.
- **RU-KAMCHATKA** now has P(Y ≥ 0.3, 1, 3 m) = **0.517**, 0.233, 0.070 (± 0.004, 0.003, 0.002). Its median ETA is
  0.9 h. The 8′ dry run gives 0.426, 0.182, 0.054. The 4′ cell, (1724, 732), is 13.5 km from the gauge in 14.8 m of
  water, and takes the global site factor (2.24).
- **The no-data risk**, before and after the patch:

  | Scenarios | 2.5k | 5k | 10k | 15k | 20k |
  |---|---|---|---|---|---|
  | Risk (de), zero RU-KAMCHATKA column | 17.18 | 15.64 | 14.69 | 14.76 | 14.79 |
  | Risk (de), patched | 17.99 | 16.49 | 15.51 | 15.58 | 15.60 |

  From 10k to 20k it changes by 0.62 % (0.64 % before).
- **Exceedance, 10k against 20k**: max |ΔP| 0.0033, max |ΔP|/SE 1.88, over 84 cells with P ≥ 0.01.
- **Draws.** The Mw median is 7.814, as before. No zone's window runs past the end of its series.
- **The manifest** carries the pruned store's sha256 `64a139dd…`, and no `invalid` block.

| File (`<tag>` n20000, 4′) | Bytes | SHA-256 |
|---|---|---|
| `scenarios.npz` | 9,042,480 | `00f7ecd2…12ec` |
| `etas.npz` | 3,234,851 | `4275b206…5422` |
| `outcomes.npz` | 15,504,460 | `a24a701c…8ac7` |

**Nested to 160k on the patched and pruned store (2026-12-21, box).** The season recipe needs this catalogue
(`docs/v2/oracle.md`, "Commands", step 1). Steps 20k → 40k → 80k → 160k, each with `--extend-from` n/2, 36 workers,
from 06:08Z to 06:42Z.

- **The code.** The box checkout was at an older commit (5db1ae1) without `--extend-from`. Its `src/tsunamisim_v2/`
  and `scripts/v2_*.py` were set to main's 084344c (56 files, sha-checked). Every change on the catalogue's path
  keeps the default behaviour: kinematic timing off, no depth weight. The meta is unchanged.
- **Checked first.** Main's code recomputed chunks 0 and 79 of the n20000 catalogue, which the older code had built.
  All 11 arrays of each chunk came out byte-identical.
- **Checked after.** Each catalogue's first n/2 rows of `scenarios.npz`, `etas.npz` and `outcomes.npz` are
  byte-identical to the smaller catalogue's. Each step took the smaller one's ETA rows and all its outcome chunks.
- **The store.** The manifests carry the pruned store's sha256 `64a139dd…`. The manifest and stability files of
  each N are committed; the npz files stay on the box, under `raw/v2/catalogue/<tag>/`.

| N | Wall time (box) | ETAs | Outcomes | No-data risk (de) | Change from N/2 | RU-KAMCHATKA P(≥ 0.3 m) | `outcomes.npz` |
|---|---|---|---|---|---|---|---|
| 20k | (above) | | | 15.603 | +0.62 % | 0.517 ± 0.004 | `a24a701c…8ac7` |
| 40k | 242 s | 101 s, 15,381 fields | 136 s, 80 chunks | 15.763 | +1.02 % | 0.513 ± 0.002 | `7efb1f2f…1f03` |
| 80k | 585 s | 169 s, 25,048 fields | 406 s, 160 chunks | 15.689 | −0.47 % | 0.511 ± 0.002 | `22bed18a…2dc7` |
| 160k | 1,209 s | 389 s, 36,429 fields | 796 s, 320 chunks | 15.580 | −0.70 % | 0.511 ± 0.001 | `ff9a1519…a099` |

- **The no-data risk** settles near 15.6 de. Its changes per doubling stay within ±1.02 % from 10k on. From 10k it
  moves 1.63 % to 40k, 1.17 % to 80k and 0.48 % to 160k. It remains the stand-in, not the gate.
- **The exceedance probabilities** change by at most 0.0049 from 20k to 40k, 0.0035 from 40k to 80k, and 0.0016
  from 80k to 160k (largest |ΔP| over all zones and thresholds).
- **Draws at 160k:** Mw median 7.806, 90th percentile 8.485, 99th 9.12, maximum 9.30; 9.6 % reach Mw 8.5. Every
  zone's P(≥ 0.3 m) is at least 0.0185. No zone's window runs past the end of its series.
- **Box times.** The steps ran while the catconv2 run used the box too (load average about 60). Outcome chunks took
  44 s each at 40k and 60–85 s at 80k and 160k. The ETA step scales with the new travel-time fields.

| File (8′ dry run, under `raw/v2/catalogue/<tag>/`) | Bytes | SHA-256 |
|---|---|---|
| `scenarios.npz` | 5,014,832 | `f75991ae…73e0` |
| `etas.npz` | 3,249,513 | `71d0a4c0…b516` |
| `outcomes.npz` | 15,426,231 | `7061601c5ed1c9dcbcf2ac7993ca2aa12463b26395398deefedb5b458c913d9a` |

Wall times of the 8′ dry run on the laptop: scenarios 1 s; ETAs 1,413 s for 15,651 travel-time fields (while the units ran); outcomes
427 s with 8 workers.

**Bayes-risk gate: see `docs/v2/oracle.md`, section "Results: catalogue-truth convergence".** The integration
agent runs it on its oracle's Bayes risk with importance sampling (PLAN decision 8; the lead's decision,
2026-12-19).

- **Run 2** passed at 20k but was not adopted. Its zone residuals rode on the catalogue row instead of being drawn per
  episode.
- **A corrected re-run** draws the zone residuals per episode and lets the oracle integrate over them. It will choose N
  from 20k, 40k, 80k and 160k.

The hook here is unchanged: `catalogue.bayes_risk_stability(oracle_risk, outcomes)`. The stability files still record
`"status": "pending: needs the oracle"`.

**Extending to a larger N.** The final 4′ catalogue may need 40k–160k rows. A larger catalogue's first rows are the
smaller one's, byte for byte, because a row is a pure function of (seed, index).

`--extend-from N0` reuses the finished N0 catalogue with the same settings:

- its ETA rows;
- its full outcome chunks, rewritten with the new catalogue's metadata.

Only rows N0 to N are computed. Without the flag every row is computed, and the bytes are the same. This was checked
at 8′: n = 500 extended from n = 250, against n = 500 built from scratch, gives byte-identical `etas.npz` and
`outcomes.npz`.

For example, after the box chain's n20000:

```
.venv/bin/python -I scripts/v2_build_catalogue.py scenarios etas outcomes report --n 40000 --extend-from 20000 \
    --greens kuril_kamchatka_r14_pacific_4m_36h --basis kuril_kamchatka_r14 --site-grid pacific_4m --workers 36
```

**Box times.** The 4′ n20000 build took 222 s on the box with 36 single-thread workers: scenarios 1.7 s, ETAs
95.1 s, outcomes 124.1 s, report 0.7 s. The ETA and outcome steps scale with the rows computed. Extending from
the n20000 catalogue therefore takes, as a linear upper bound:

| Target N | Rows computed | Box time (36 workers) |
|---|---|---|
| 40k | 20k | about 4 min |
| 80k | 60k | about 11 min |
| 160k | 140k | about 26 min |

Extending in steps (20k → 40k → 80k → 160k) costs the same in total, since each step computes only its new rows.
These replace the laptop-scaled estimates sent earlier (10, 30 and 70 min).

**Measured (2026-12-21, in steps):** 242 s, 585 s and 1,209 s, so 4.0, 13.8 and 33.9 min from n20000.
- At 40k this met the bound.
- At 80k and 160k it was 25–30 % over, because the catconv2 run shared the box. The outcome chunks took 60–85 s
  instead of 44 s, and the ETA fields went at 95 per second instead of 150.

**Stand-in, for information only: the no-data risk.** The cheapest level per zone-minute under the catalogue (V1 scoring v1c-1, minutes
0–24 h) changes by **3.86 %** from 10k to 20k. That is above the 2 % bar.

| Scenarios | 2.5k | 5k | 10k | 15k | 20k |
|---|---|---|---|---|---|
| Risk (de) | 21.14 | 18.67 | 17.25 | 17.83 | 17.94 |

- The change is driven by rare large events at a few zones: PH-MINDANAO (5.06 de at 20k), JP-SANRIKU (3.86) and
  JP-BOSO (1.17) carry 56 % of the risk.
- The no-data risk is not the gate's quantity: the oracle's risk with data weighs the tail differently. It does say
  that plain Monte Carlo at 20k is short of a 2 % bar, which is why the gate uses importance sampling. The catalogue
  is a pure function of (seed, index), so n = 40,000 extends n = 20,000 exactly.
- **The 40k extension** (`<tag>` with n40000; its manifest and stability files are committed as evidence, its npz files
  are not): the first 20,000 outcomes are byte-identical to the n20000 catalogue's, and the risk at 40k is 17.43 de,
  **2.95 %** from 20k. Still above 2 %. ETAs 403 s, outcomes 784 s with 10 workers. Its exceedance against 20k: max
  |ΔP| 0.0051, max |ΔP|/SE 2.27. Plain Monte Carlo approaches a 2 % bar on this stand-in slowly (3.9 % at 10k → 20k,
  3.0 % at 20k → 40k).

**Exceedance, 10k against 20k**: max |ΔP| 0.0034, max |ΔP|/SE 1.73, and a largest relative difference of 0.11 among the
78 zone-level cells with P ≥ 0.01. No zone's window runs past the end of its series.

**Draws.** Mw median 7.81, 90th percentile 8.50, 99th 9.12, maximum 9.30; 9.9 % of draws reach Mw 8.5.

**Largest exceedance probabilities**, P(Y ≥ 0.3 m) ± SE, with the median ETA:

| Zone | P(≥ 0.3 m) | P(≥ 1 m) | P(≥ 3 m) | ETA median |
|---|---|---|---|---|
| RU-KAMCHATKA | 0.426 ± 0.003 | 0.182 | 0.054 | 0.9 h |
| HI-KAHULUI | 0.285 ± 0.003 | 0.070 | 0.014 | 6.5 h |
| JP-HOKKAIDO-E | 0.226 ± 0.003 | 0.073 | 0.015 | 0.9 h |
| CL-COQUIMBO | 0.218 ± 0.003 | 0.052 | 0.010 | 20.7 h |
| PF-MARQUESAS | 0.214 ± 0.003 | 0.047 | 0.008 | 11.4 h |
| JP-SANRIKU | 0.205 ± 0.003 | 0.058 | 0.012 | 1.5 h |

Every zone's P(≥ 0.3 m) is at least 0.013, and every zone has a truth-gauge receiver.

## Outcomes

A scenario is a source and its site terms. The source is `Prior.scenario(seed, index)`. The site terms are
ε_g ~ N(0, 0.38²), one per zone gauge, from a separate stream PCG64([seed, index, 1]), so adding them does not change
the source. For each scenario and V1 zone:

- **Series.** x(t) = f_g exp(ε_g) Σ_j s_j G_j(t) at the zone's truth gauge (at the zone point if the gauge has no
  receiver), from the packed Green's functions, every 60 s from the origin.
- **ETA.** Taken as `scripts/build_truth.py` takes it: V1's engine travel-time field for the scenario's epicentre
  (the surface point of its hypocentre) and Mw, read at the zone point, else at the zone's gauge, else origin +
  distance / 200 m/s.
- **Truth.** `tsunamisim_core.truth.zone_truth(t0, 60, x, tide = 0, origin, ETA)` with 3 h of zeros before the
  origin. This gives H2, Z, T_z, T_end per threshold, observed and censored. Y = H2 for 0.3 m and Z for 1 m and 3 m
  (decision D1).
- **Small signals.** Where max |x| < 0.07 m, V1's despiker cannot flag a sample, the pre-event mean is exactly 0, and
  no level is reached. The record is then H2 and Z of the window (`truth._window_stats`), with T_z = ETA and no T_end,
  computed directly. `tests/test_v2_catalogue.py` checks that this path and the full one give exactly what
  `zone_truth` gives on the whole series.

Storage, all under `raw/v2/catalogue/<tag>/` (git-ignored):

- `scenarios.npz`: the scalar draws and the slip in CSR form;
- `etas.npz`;
- `outcomes.npz`: H2, Z, T_z, T_end, eta, eps, observed, censored and peak, each (20,000 × 46) float32, with
  T_end × 3;
- `chunks/`: 250 scenarios each. Each chunk also holds the summed V1 zone-minute level costs used for the no-data
  Bayes risk.

The manifest in `data/v2/catalogue/` holds the hashes.

## Stability

The M2 gate is that the oracle's Bayes risk changes by less than 2 % from 10k to 20k scenarios. The oracle does not
exist yet, so `catalogue.bayes_risk_stability(risk_fn, outcomes)` takes it as a function, and the report checks two
stand-ins:

1. **Exceedance probabilities** P(Y_zk ≥ θ_k) per zone and threshold, from the first 10k scenarios against all 20k.
2. **The no-data oracle's Bayes risk.** At each zone-minute of the 24-h horizon this oracle holds the level with the
   least expected V1 cost under the catalogue (`scoring.zone_minute_cost`, v1c-1, M_de and A_de_per_hour from
   `zones.json`). Its expected cost per episode is reported at 2.5k, 5k, 10k, 15k and 20k.

## M3 zones

Only a zone whose prior gate passed gets a catalogue (the safeguard; `docs/v2/prior.md`, "M3 results").

| Zone | Prior gate | Catalogue |
|---|---|---|
| Japan Trench | pass | **built**: `japan_trench_r18_pacific_4m_36h_n20000_s20261219`, nested to 160k |
| Peru-Chile | pass | **built**: `peru_chile_r14_pacific_4m_36h_n20000_s20261219`, nested to 160k |
| Tonga-Kermadec | fail | none |
| Aleutians | fail | none |
| Cascadia | not evaluable | none |

**Settings.** The code and settings are Kuril-Kamchatka's, on each zone's 4′ store and parameter file
(`v2-prior-jt-0.1`, `v2-prior-pc-0.1`): n 20,000, seed 20261219, chunks of 250, the 46 V1 zones and V1's truth
conventions. Each catalogue was built on 2026-12-21, from a `git archive` of 4bfe68a:

- Japan Trench on box 3, 22:45Z–22:49Z, with 24 workers, beside the Aleutian and Cascadia zone stores and gates;
- Peru-Chile on box 5, 22:45Z–22:49Z, with 48 workers.

The `check` step below is this commit's. It adds a step and changes no other.

| | Japan Trench | Peru-Chile |
|---|---|---|
| Wall time | scenarios 2 s; ETAs 92 s (10,644 travel-time fields); outcomes 147 s; report 1 s | 2 s; 91 s (17,418 fields); 103 s; 1 s |
| `scenarios.npz` | 8,933,068 B, `c6ff97c5…eca3` | 8,828,918 B, `96fcb69e…7dd4` |
| `etas.npz` | 2,618,916 B, `3a3b1baa…6272` | 3,483,892 B, `4a4ae8dc…d272` |
| `outcomes.npz` | 14,511,370 B, `db8b0724…bc91` | 15,965,792 B, `ad43589b…0f71` |
| Exceedance, 10k against 20k | max \|ΔP\| 0.0029, max \|ΔP\|/SE 2.47, largest relative difference 0.081 over 85 cells with P ≥ 0.01 | 0.0048, 1.89, 0.084 over 84 cells |
| No-data risk (de) at 2.5k / 5k / 10k / 15k / 20k | 45.43 / 43.04 / 41.91 / 41.28 / 41.67 | 22.59 / 23.02 / 21.90 / 22.10 / 22.32 |
| Change, 10k to 20k (stand-in) | 0.60 % | 1.91 % |
| Largest risk zones at 20k (de) | JP-SANRIKU 11.27, PH-MINDANAO 9.23, JP-BOSO 7.57 (67 % of the total) | PE-CALLAO 5.46, CL-TALCAHUANO 4.64, JP-BOSO 2.33 (56 %) |
| Mw | median 7.814, 90th percentile 8.496, 99th 9.123, maximum 9.298; 9.9 % reach 8.5 | the same (the magnitude draw does not depend on the basis) |
| Units per scenario | mean 57.9, median 25 | mean 55.3, median 24 |
| Windows past the series end | 0 | **4,837** of 920,000 zone-scenarios (below) |
| Smallest P(≥ 0.3 m) of any zone | 0.014 (KI-KIRITIMATI) | 0.005 (KI-KIRITIMATI) |

**Largest exceedance probabilities**, P(Y ≥ 0.3 m) ± SE, with the median ETA. Every zone reads its truth gauge's
receiver.

| Japan Trench | P(≥ 0.3 m) | P(≥ 1 m) | P(≥ 3 m) | ETA median |
|---|---|---|---|---|
| JP-SANRIKU | 0.747 ± 0.003 | 0.326 | 0.090 | 0.2 h |
| CL-COQUIMBO | 0.301 ± 0.003 | 0.084 | 0.019 | 22.0 h |
| HI-KAHULUI | 0.280 ± 0.003 | 0.074 | 0.014 | 7.6 h |
| CL-TALCAHUANO | 0.250 ± 0.003 | 0.064 | 0.014 | 22.4 h |
| JP-HOKKAIDO-E | 0.246 ± 0.003 | 0.069 | 0.015 | 0.7 h |
| JP-BOSO | 0.188 ± 0.003 | 0.049 | 0.009 | 0.6 h |

| Peru-Chile | P(≥ 0.3 m) | P(≥ 1 m) | P(≥ 3 m) | ETA median |
|---|---|---|---|---|
| PF-MARQUESAS | 0.468 ± 0.004 | 0.142 | 0.035 | 10.7 h |
| CL-COQUIMBO | 0.454 ± 0.004 | 0.186 | 0.058 | 1.4 h |
| CL-TALCAHUANO | 0.396 ± 0.003 | 0.150 | 0.042 | 2.0 h |
| PE-CALLAO | 0.309 ± 0.003 | 0.102 | 0.024 | 1.7 h |
| HI-HILO | 0.271 ± 0.003 | 0.059 | 0.010 | 13.8 h |
| CL-IQUIQUE | 0.253 ± 0.003 | 0.093 | 0.024 | 1.4 h |

**Windows past the series end (Peru-Chile).** A zone's truth window is [ETA − 30 min, ETA + 12 h], and the series
end at 36 h. Some of Peru-Chile's far-field ETAs pass 24.5 h, so their windows end after the series:

- **Where:** 4,837 zone-scenarios in 4,474 scenarios: ID-SULAWESI-N 4,474, PH-MINDANAO 354, JP-KII 6, and one each at
  JP-HOKKAIDO-E, JP-SANRIKU and RU-KURILS. The largest ETA is 25.15 h.
- **How much is cut:** at most the window's last 38.9 min (median 13.6 min). No such record is censored, and all are
  observed.
- **Where they fall:** every one of these windows opens after origin + 24 h, the end of an episode's score.
  - H2 and Z still count before the arrival: whether Y reaches a threshold sets the miss density and decides whether a
    raised level is a false alarm.
  - 87 of these cells reach 0.3 m and 3 reach Z ≥ 1 m. Their H2 and Z come from at least the first 11.3 h of the 12-h
    window.
- **The run length was chosen for Kuril-Kamchatka's ETAs** (about 22 h at most; `docs/v2/greens.md`, "Run length").
  Japan Trench has none past the end.

**The `check` step** (`scripts/v2_build_catalogue.py check`, writes `data/v2/catalogue/<tag>_check.json`). These are
the checks of this doc and of `prior.md` that need no oracle and are not in the report:

| Check | Japan Trench | Peru-Chile |
|---|---|---|
| Every scenario's slip × area × μ against its M0 (`prior.md`: within 3 × 10⁻⁷) | max 2.87 × 10⁻⁷: pass | max 2.47 × 10⁻⁷: pass |
| Scenarios 0, 1, 4999, 9999 and 19999 redrawn alone against their stored rows (a row is a pure function of seed and index) | identical | identical |
| Outcome chunk 0 recomputed against its file | identical (all arrays) | identical |
| Truth receivers | 46 of 46 zones on their truth gauge's receiver; no zone-point fallback | 46 of 46 |

**Checks done for each catalogue, without the oracle:**

- the exceedance stability (10k against 20k);
- the no-data Bayes risk at 2.5k–20k, the stand-in;
- the Mw quantiles;
- the windows past the series end;
- the `check` step;
- the nested extension to 160k, with each step's report (below).

**Checks pending the oracle** (after the oracle and generator merge, v2-oracle-0.8):

- **The Bayes-risk gate** (2 %, `catalogue.bayes_risk_stability(oracle_risk, outcomes)`). The stability files record
  `"status": "pending: needs the oracle"`.
- **The catalogue size N for the season.** This is the catalogue-truth convergence run (`docs/v2/oracle.md`), over
  20k, 40k, 80k and 160k.
- **The oracle catalogue.** That is the first N rows with the `zone_int` meta and each (row, zone)'s packed prior draws:
  `v2_generate_season.py catalogue --zone-int`, the season recipe's step 2. It is built after the generator's changes
  are merged.
- **The checks that read the oracle catalogue or its episodes**: the SBC and the headroom gate.

**Nested to 160k (2026-12-21, box 3 for Japan Trench, box 5 for Peru-Chile, 48 workers each, 23:03Z–23:27Z).** This
is the season recipe's step 1 (`docs/v2/oracle.md`, "Commands"). It needs no oracle. It ran 20k → 40k → 80k → 160k,
each step with `--extend-from` n/2, then the `check` step at 160k.

- **Checked after.** In each catalogue, the first n/2 rows of every array in `scenarios.npz`, `etas.npz` and
  `outcomes.npz` are byte-identical to the smaller catalogue's (both zones, every step).
- **What is committed.** The manifest and stability files of each N, and the 160k check file. The npz files stay on
  the boxes, under `/opt/tsunamisim/m3p/repo/raw/v2/catalogue/<tag>/`.
- **A first launch was refused.** It left out `--zone`, so the script took the default zone's parameter file. The
  `--extend-from` meta check refused it before any ETA was computed. Its one output, a 40k `scenarios.npz` drawn with
  Kuril-Kamchatka's parameters, was deleted. The n20000 files are unchanged.

| Zone | N | Wall time: scenarios, ETAs, outcomes, report | New travel-time fields | No-data risk (de) | Change from N/2 | Max \|ΔP\| from N/2 | Largest P(≥ 0.3 m) | Windows past the end | `outcomes.npz` |
|---|---|---|---|---|---|---|---|---|---|
| Japan Trench | 20k | (above) | 10,644 | 41.666 | +0.60 % from 10k | | JP-SANRIKU 0.747 ± 0.003 | 0 | `db8b0724…bc91` |
| | 40k | 3, 57, 116, 1 s | 10,535 | 41.165 | −1.20 % | 0.0040 | 0.746 ± 0.002 | 0 | `5dee5be0…1f73` |
| | 80k | 5, 77, 209, 3 s | 14,393 | 41.071 | −0.23 % | 0.0018 | 0.747 ± 0.002 | 0 | `801f49a4…50d0` |
| | 160k | 10, 98, 408, 6 s | 18,336 | 41.013 | −0.14 % | 0.0015 | 0.748 ± 0.001 | 0 | `bf8d5985…1220` |
| Peru-Chile | 20k | (above) | 17,418 | 22.324 | +1.91 % from 10k | | PF-MARQUESAS 0.468 ± 0.004 | 4,837 | `ad43589b…0f71` |
| | 40k | 3, 92, 129, 2 s | 17,213 | 22.344 | +0.09 % | 0.0042 | 0.469 ± 0.002 | 9,709 | `9a8a02cc…5025` |
| | 80k | 5, 161, 224, 3 s | 30,482 | 22.827 | +2.16 % | 0.0021 | 0.468 ± 0.002 | 19,361 | `cbc58827…be7b` |
| | 160k | 9, 259, 416, 6 s | 48,658 | 22.657 | −0.75 % | 0.0014 | 0.467 ± 0.001 | 38,636 | `974377a3…bf9f` |

- **The no-data risk** (the stand-in) settles near 41.0 de for Japan Trench, which changes by less than 0.25 % per
  doubling from 40k on. Peru-Chile's changes per doubling are +0.09 %, +2.16 % and −0.75 % (Kuril-Kamchatka's stayed
  within ±1.02 % from 10k on). The Bayes-risk gate itself waits for the oracle.
- **Draws at 160k** (both zones, since the magnitude draw does not depend on the basis): Mw median 7.806, 90th
  percentile 8.485, 99th 9.12, maximum 9.30; 9.6 % reach Mw 8.5. These are Kuril-Kamchatka's 160k numbers.
- **Every zone's P(≥ 0.3 m) at 160k** is at least 0.015 for Japan Trench and 0.005 for Peru-Chile (KI-KIRITIMATI in
  both).
- **Windows past the series end** grow in proportion to N in Peru-Chile: 0.52 % of zone-scenarios at 160k, as at 20k.
- **The `check` step at 160k:**
  - redraws: identical;
  - chunk 0 recomputed: identical;
  - 46 of 46 zones on their truth gauge's receiver;
  - units per scenario: mean 57.0 and 54.6, medians 25 and 24.

  The M0 item records `"pass": false`, at 3.71 × 10⁻⁷ (Japan Trench) and 3.78 × 10⁻⁷ (Peru-Chile), against the
  3 × 10⁻⁷ taken from `prior.md`. That figure is the largest error seen at 20k, not a bound. Slips are rounded to
  10⁻⁶ m after the rescale to M0, so a scenario's bound is 5 × 10⁻⁷ divided by its area-weighted mean slip. Three
  scenarios of 160,000 in each zone exceed 3 × 10⁻⁷ (Mw 7.55–7.57, mean slips 0.26–0.45 m), and every scenario is
  within its bound (the worst, 3.71 × 10⁻⁷, has a bound of 1.42 × 10⁻⁶). It is a tolerance taken from too small a
  sample, not a draw defect. The step and its tolerance are left as they ran, and the check files are committed as
  written.
