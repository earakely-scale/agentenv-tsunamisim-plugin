# V2 Tier-1 oracle, event directories, regret and seasons (M2)

This note covers the last M2 components: `src/tsunamisim_v2/oracle.py`, `eventdir.py` and `regret.py`, and the
scripts `scripts/v2_generate_season.py` and `scripts/v2_season_report.py`. It records every choice made where the
plan left room. Numbers marked DRY RUN come from a small stand-in catalogue. They are not gate results.

## What each piece does

- **oracle.py.** It computes the exact posterior over a scenario catalogue, by enumeration, at every scored minute
  of an episode. The posterior uses everything an agent could have read by that minute. From it the oracle builds
  the zone-minute tables. Any V1 cost weights turn those tables into posterior expected costs and the Bayes action.
  The same file holds the SBC helpers.
- **eventdir.py.** It writes one episode as a V1 event folder inside a season data root, which V1's `Session` plays
  unchanged. It also holds the audit that checks the agent-visible files.
- **regret.py.** It turns a policy's level matrix, taken from a V1 episode log, into regret against the oracle. It
  pools regret over a season into ρ and checks realised cost against expected cost.
- **v2_generate_season.py.** Each episode is a deterministic function of (season seed, episode index). The script
  writes the event folder, the oracle tables and one hidden manifest row per episode. A `catalogue` stage builds
  the oracle's catalogue file from the physics catalogue.
- **v2_season_report.py.** It plays R0–R3 and the Bayes policy through V1's `Session` (`play`). It then computes ρ,
  the headroom gate, skill and the cost check (`report`), and the SBC reliability (`sbc`).

## The oracle

**Prior.** The prior is uniform over the catalogue rows. A row is a source (slip on the unit sources) together with
its 62 site terms ε. The first 46 are the zone gauges, in zone order, and they are the terms the catalogue's
outcomes were computed with. The other 16 are the extra gauges.

**Information at minute t.** The oracle uses three sources:

- every ComCat row the session can show by t;
- every gauge sample visible by t (sample time + latency);
- every DART sample released by t: the 15-min samples, and the whole-minute event-mode samples.

**Likelihood.** It has two parts:

- **ComCat.** The magnitude-stream emulator's exact density, `magstream.logpdf`. It is re-implemented over the whole
  catalogue at once, and the tests check it against `logpdf` to 1e-10.
- **Stations.** For each station, the conditional AR(2) likelihood of `realday.ar_loglik` applied to the residual
  minus the scenario's signal:
  - At a gauge, the residual is raw − tide_agent and the signal is f_g·exp(ε_g)·Σ slip·G.
  - At a DART, the residual is height − tide and the signal is Σ slip·G minus its value at the origin, because a
    bottom-pressure sensor rides out the coseismic uplift, as the emulator models it.
  - The likelihood is a sum of one-step innovation terms. A term counts from the time its sample and the two
    samples before it are all visible. The tests check it against `ar_loglik` differences.

**Tables.** The tables, per zone, threshold and scored minute, are:

- **a1, a2, a3:** P(scored, Y ≥ θ and T_z − t in the lead bin [1,15], [16,30] or [31,60] min);
- **apost:** E[1(scored, Y ≥ θ, T_z ≤ t ≤ T_end) / N_post];
- **b:** P(scored and not ok);
- **p:** P(scored and Y ≥ θ).

They are stored as float32, with ESS and the importance-sampling standard error of p. The expected cost of level l
is linear in the tables. A test checks it against the posterior mean of V1's `scoring.zone_minute_cost` to 1e-10,
for random posteriors and for other weights and β.

**Bayes action.** The Bayes action is the level of least expected cost, with ties going to the lower level.

## Choices made where the plan left room

1. **Where truth comes from.** The default is `--mode catalogue`, as the brief and the plan's oracle section say. The
   truth is a catalogue row, including its ε, and the posterior is exact. Decision 8 asks for truth from the
   continuous prior instead. `--mode continuous` does that: the truth is a fresh `Prior.scenario` draw with fresh
   ε, and its outcomes come from `catalogue.outcomes`. The same enumeration then acts as self-normalised
   importance sampling with the catalogue as the proposal, and the result carries `p_se`, the delta-method error
   of p, and the ESS. The "continuous refinement" (resample-move) of decision 8 is not built. The lead should pick
   one of these modes for M2.
2. **apost and p instead of the plan's a4.** v1c-1 spreads the post-arrival miss share (1 − β) over the N_post
   scored minutes, and N_post differs from scenario to scenario. So the table needed is E[1/N_post · 1(...)], not a
   probability. The table p is not needed for the cost, but SBC uses it.
3. **What counts as scored.** "Scored" follows V1: the zone is observed, and a censored zone counts only at the
   thresholds it reached. Tier-1 truth is noise-free, so it has no noise band and no loss time.
4. **Every visible sample counts.** V1's `get_dart` thins samples to one a minute within a window. Shifting the
   window shows them all, so the oracle uses them all.
5. **DART 15-s samples are ignored.** In the emulator, a 15-s value between whole minutes is a linear interpolation
   of the whole-minute noise and signal, plus a background term that is the same for every scenario. So it says
   nothing about the scenario beyond its two whole-minute neighbours. It could add information only while it is
   visible and the next whole-minute sample is not.
6. **Triggers are ignored.** Whether and when a DART triggers depends on the scenario: the seismic trigger depends
   on Mw and distance, and the detector trigger on the signal. The oracle does not use this information. This is an
   approximation, and SBC judges it.
7. **Noise models.**
   - Gauges: AR(2) on raw − tide_agent over the 24 h before the origin.
   - DART 15-min samples: AR(2) over the 3 days before the origin.
   - DART 1-min samples: AR(2) fitted on the emulator's own 1-min background over the day before the origin, built
     from the station's AR model plus the background level, written to the millimetre.
   - Innovation sd floors: 1 mm for gauges and 15-min DART samples, 0.2 mm for 1-min DART samples.
   - DART tide: V1's `tide_fit` on the pre-origin samples visible at the page, kept fixed for the episode.
   - Decision 12 found the DART AR coverage too low (0.63). If SBC fails because of the DARTs, inflate their
     variance.
8. **Which stations are used.**
   - A gauge needs a receiver in the Green's-function store.
   - A DART needs a receiver within 50 km of its real-day position (V1's rule: the deployment in place, else the
     current position) and at least a day of 15-min data in the 3 days before the origin.
   - The generator and the oracle apply the same rules. A gauge whose samples are off the 60-s lattice would be
     dropped; none has been seen.
   - Six pool DARTs have no receiver: 21346, 21347, 21348, 46451, 46452 and 56001.
9. **What the agent can see in an episode folder.**
   - travel_times.json is not written. An ETA table from the true hypocentre would locate the source, and V1's
     tools never read it.
   - DART files hold only V1's loader fields and the trigger. Distance, event-mode episodes, coverage and quality,
     and the emulator's cause and trigger fields are left out.
   - events.json takes lat, lon, depth and mw_final from the last released synthetic origin solution, never from
     the true source. Its split is "eval", and its name and place are generic.
   - ComCat codes are "v2" followed by a hash.
   - No agent-visible text depends on V1 being published separately.
10. **Episode ids.** An episode id is a hash of (season, seed, index). It reveals nothing without the seed, so an
    evaluation season's seed must stay private.
11. **Site terms for the extra gauges.** The 16 extra gauges extend the catalogue's site-term stream to 62 draws.
    The first 46 draws are unchanged, and a test checks this.
12. **Regret.**
    - The level matrix comes from the episode log through V1's `level_matrix`: a product counts from its issue
      time.
    - ρ pools sums over the season and carries a delta-method standard error.
    - The Bayes policy is replayed through the Session with V1's privileged scheduling, as the clairvoyant is. Its
      regret is exactly 0, and a test checks this.
13. **SBC.** It takes p = P(scored and reached) at 13 fixed minutes after the origin (5 min to 12 h), for every zone
    and threshold. The plan asks for every decile within ±0.03. A decile with fewer than 200 pairs is reported but
    not judged, so the `pass` flag covers only the deciles with enough pairs. Pairs from one episode are correlated,
    so the binomial error understates the real error.
14. **Determinism.**
    - npz files are written with fixed zip dates (`hindcast._write_npz`).
    - Sparse products run in CSR order, and JSON keys keep a fixed order.
    - Each component has its own PCG64 stream: [season seed, index, stream] for draws and site terms, and named
      hashes for the emulator seeds.
    - The manifest leaves out wall times.
    - A re-run, in any episode order, is byte-identical, and a test checks this.

## DRY RUN (2026-12-18, local)

**Setup.**

- The full catalogue is not built yet: outcomes.npz is missing, and 255 of 602 unit runs at 8′ exist.
- The stand-in catalogue has 300 rows: the first scenarios of the physics catalogue whose units all exist. It
  leans to small sources: Mw 7.50–8.63, median 7.85.
- Episodes use the real-day pool.
- The dry run has 40 episodes and 1,437 scored minutes each.

**Results.**

| Quantity | DRY RUN value |
|---|---|
| ESS (posterior effective sample size), median over episodes | 300 at 5 min, 96 at 8 min, 6 at 10 min, 3 at 15 min, 1 at 20 min |
| First minute with ESS < 1.5 | median 17.5 min (range 7–32 min) |
| ρ(R3) | 1.00 (SE 0.002) |
| ρ(R2) | 7.6 |
| ρ(R1) | 396 |
| Bayes policy regret | 0 |
| Bayes policy V1 skill S | 0.90 |
| R3 skill S | 0.00 |
| Realised minus expected cost, R0 | −0.23 per episode (z = −2.2) |
| Realised minus expected cost, Bayes | −0.003 (z = −0.15) |
| SBC, deciles with ≥ 200 pairs | 0–0.1, 0.1–0.2 and 0.9–1.0, all within 0.005 |
| SBC, the other seven deciles | 7–92 pairs each, so not judged; their gaps reach 0.25 |

The events split into 5 threat, 23 advisory and 12 null.

**Timing.** All times are on this machine at load ~10.

- Generation, oracle included: 1.7–9.9 s per episode for each worker, median 6.9 s.
- Oracle alone: 0.3–0.8 s per episode with 300 rows. On a 20,000-row probe with the catalogue's real sparsity (583k non-zero
  slips), it takes 22–24 s per episode and peaks at 1.9 GB, plus the store.
- Playing five policies: about 3 s per episode.

## Risks to the headroom gate

1. **The posterior collapses, so the oracle becomes nearly clairvoyant.** The emulator's W-phase solutions are
   very close to the true source. The W-phase centroid sd is 1 km and the mechanism sd 0.5–1°. These spreads were
   fitted against ComCat's own final solution, not against the true source.
   - In the dry run the first moment tensor is released at a median of 18 min, and the ESS falls to 1 at a median
     of 17.5 min. With 20,000 rows the posterior will likely sit on one row or a few.
   - The oracle is then close to a clairvoyant forecaster, and ρ(R3) measures how far R3 is from a clairvoyant. The
     gate would pass for a reason that says little about forecasting.
   - An agent that holds the published catalogue could match rows the same way.
   - In continuous mode the posterior would collapse onto the wrong row, and the SE certificate would fail.
   - Proposed fix, in the emulator and the oracle together: add a hidden "final solution" error between the true
     source and the stream. For example, a centroid error of 15–20 km, a mechanism error of 5–10° and an Mw error
     of about 0.1, shared by all rows of a channel.
   - The oracle can integrate this error exactly. For the Gaussian location and angle terms, a shared Gaussian
     latent gives a closed form (Sherman–Morrison). For Mw it needs a short quadrature.
2. **IOC gauges are missing for recent blocks.** The local real-day pool has no IOC gauge files for 27 of 73 blocks
   (2022-08 on), so those episodes carry only CO-OPS gauges. This needs a re-fetch.
3. **Trigger information is ignored** (choice 6), and **DART AR coverage is low** (choice 7). Both can bias SBC.
4. **The dry-run catalogue is not representative.** It leans to small Mw, so its ρ values say nothing about the
   real season.

## Commands

Real catalogue (once outcomes.npz and the packed greens.npz exist):

```
.venv/bin/python -I scripts/v2_generate_season.py catalogue \
    --catalogue-dir raw/v2/catalogue/kuril_kamchatka_pacific_4m_c2_36h_n20000_s20261219 \
    --store raw/v2/greens/kuril_kamchatka_pacific_4m_c2_36h/greens.npz --out raw/v2/oracle/catalogue_n20000.npz
.venv/bin/python -I scripts/v2_generate_season.py generate --season m2t1 --seed <private> --n 2000 \
    --catalogue raw/v2/oracle/catalogue_n20000.npz --store raw/v2/greens/kuril_kamchatka_pacific_4m_c2_36h/greens.npz \
    --workers 60
.venv/bin/python -I scripts/v2_generate_season.py merge --season m2t1
.venv/bin/python -I scripts/v2_season_report.py play --season m2t1 --workers 60
.venv/bin/python -I scripts/v2_season_report.py report --season m2t1
.venv/bin/python -I scripts/v2_season_report.py sbc --season m2t1 --max-n 500
```

**Cost estimate.** Each episode takes about 35 s of CPU: about 5 s to generate, 24 s for the oracle and 3–5 s to play.
So 2,000 episodes take about 20 CPU-hours: 20–30 min on 64 cores, if memory allows about 2 GB per worker. On Linux
the workers share the store and the catalogue through fork. SBC reuses the season's first 500 oracle files.
