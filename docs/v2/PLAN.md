# TsunamiSimEnv V2 ("Forecast Lab"): build plan

Status: draft, 2026-12-18. Milestone M1 (hindcast gate) is in progress: the solver, the sources, the metrics and
the gate machinery are built. Rounds 2 and 3 of the earlier gate failed on DART amplitudes; M1 is now split into
M1a (the solver from published sources, gated) and M1b (source scatter, reported), decision 10. Round 4's M1a fails
on one criterion, the share of DART first-wave peaks within 20% (54% against 2/3). The diagnosis
(`docs/v2/hindcast.md`) finds no solver upgrade that closes the gap; most misses come from how the gate reads the
observed records, and the rest from one source (Iquique) and low signal. The recommendation awaits the lead.

## What V2 is

V2 keeps V1's seat: the agent is the PTWC duty scientist. It also keeps V1's tools, their per-minute costs and V1's
scorer. V1 has twelve tools. A V2 synthetic episode (world `v2t1`) shows the agent 11: no `get_bulletins`, and
`end_turn` is called `stand_by`. What changes is where the events come from. V2 adds **synthetic oceans**:
earthquakes drawn from a **published prior**, propagated by physics we control, and recorded on **real days** (real
tides, real noise windows, real DART and gauge uptime). The agent is not told that a V2 event is synthetic (decision
of 2026-12-21, below).

Because the prior is published and the physics is ours, the **information-feasible Bayes action** is exact. That is
the best levels any policy could issue at each minute, given everything released up to that minute. Each episode can
therefore be scored by **ex-ante regret** against that action, not only by cost against one noisy outcome.

- **Tier 1.** Linear physics on a fine fault basis, an oracle for the exact posterior (the catalogue weights exact, the
  zone part a Monte Carlo estimate; docs/v2/oracle.md), and at least 2,000 episodes per season.
- **Tier 2.** Nonlinear truth with an approximate reference.
- **Real track.** V1's real-event track continues next to both tiers.
- **Source zones.** Six in the end. Training: Kuril-Kamchatka, Japan Trench, Cascadia. Held out: Aleutians,
  Tonga-Kermadec, Peru-Chile.

V2 lives in `main` next to V1 and replaces it when it ships. Until then V2 only adds files: `src/tsunamisim_v2/`,
`scripts/v2_*.py`, `tests/test_v2_*.py`, `docs/v2/`, and small pinned files under `data/v2/`. No V1 file changes
before the switch-over (M5).

Guiding rules (V1's, carried over):

- **One code path.** V2 calls V1's session, tools, truth processor and scorer. It never re-implements them.
- **Determinism.** Same seed and inputs give the same bytes.
- **Information feasibility.** Nothing the agent sees depends on data released after the current virtual time.
- **Inverse-crime guard.** The agent's `forecast` tool stays on V1's coarse engine: 0.25° Dijkstra travel times and
  the scaling law, not the V2 solver.
- **Weights are swappable.** Oracle tables store posterior probabilities, never actions. Changing the provisional
  cost weights (w, α, P_z, and F with its current knots) needs no new physics or oracle run. Until the weights are
  reviewed, V2 uses V1's current weights.

## Package layout

```
src/tsunamisim_v2/
  okada.py        Okada (1985) surface deformation                                          [built]
  ffm.py          USGS finite-fault products: parse, deform, check against USGS               [built]
  swe.py          linear long-wave solver on a sphere (C grid, leapfrog, open edges)          [built]
  hindcast.py     real event + published source -> station series                             [built]
  metrics.py      DART peak and arrival, gauge Aida K and kappa                               [built]
  faults.py       per-zone fault basis: unit sources on USGS Slab2 geometry                   [M2]
  greens.py       unit-source Green's functions: run, store, superpose                        [M2]
  prior.py        the published prior: magnitude, rupture size and position, stochastic slip  [M2]
  catalogue.py    the scenario catalogue drawn from the prior (fixed seed), and its forward series [M2]
  realday.py      real-day pool: tide, noise model, outages, DART mode history per station     [M2]
  dartsim.py      DART emulator: detection trigger, 15-s/1-min/15-min modes, V1 release model [M2]
  magstream.py    product-stream emulator fitted on ComCat magnitude-revision histories        [M2]
  eventdir.py     synthetic episode -> a V1-format event directory                            [M2]
  oracle.py       exact posterior by enumeration over the catalogue -> zone-minute tables      [M2]
  regret.py       ex-ante regret of a levels timeline against the oracle tables                [M2]
scripts/
  v2_build_bathy.py  v2_fetch_ffm.py  v2_hindcast.py                                           [built]
  v2_build_faults.py  v2_build_greens.py  v2_fetch_realdays.py  v2_fit_magstream.py
  v2_build_catalogue.py  v2_generate_season.py  v2_build_oracle.py  v2_score_regret.py  v2_headroom.py
data/v2/      small, deterministic, SHA-pinned files only: source pins, fault basis tables, prior and emulator
              parameters, season manifests (seeds and real days), Green's-function and catalogue hashes
raw/v2/       downloads and large derived files (git-ignored): ETOPO subsets, grids, USGS products, real-day
              records, Green's functions, catalogue series
runs/v2/      hindcast runs, seasons, oracle tables, regret reports (git-ignored; published to the HF dataset)
```

When V2 ships, `tsunamisim_v2` joins the wheel through a `v2` extra in `pyproject.toml`. That extra needs no new
dependency so far: numpy only. netCDF4 is needed only to build the bathymetry, as for V1.

## How a synthetic episode becomes something the existing Session can play

V1's `Session(event_id, data_root=...)` reads everything through `tsunamisim_core.data`. The forecast engine finds
its grid and parameters through `geo.data_dir()`, which falls back to the repo's `data/v1` when the data root has
no `bathy/`. So a **season data root** with V1's layout plays unchanged:

```
runs/v2/seasons/<season>/root/          # pass as data_root, or set TSUNAMISIM_DATA
  events.json                           # one row per episode, V1 schema
  zones.json, gauges_extra.json         # V1's files, copied (same zones, same gauges)
  events/<episode_id>/
    comcat_versions.json                # magstream emulator output for the true source
    bulletins.json                      # [] in the M2 slice (decision 6)
    dart/<station>.json                 # real-day record + synthetic signal, V1 format and release model
    gauges/<gauge>.json                 # real-day raw record + synthetic signal; tide_agent = V1 pre-origin fit
    travel_times.json                   # V1 engine ETAs from the true hypocentre (truth windows only, as in V1)
    truth.json                          # V1 truth processor on the synthetic gauge records (see below)
runs/v2/seasons/<season>/oracle/<episode_id>.npz   # outside the data root: never readable by tools
runs/v2/seasons/<season>/manifest.json             # seed, prior version, catalogue index, real day, hashes
```

### Episode recipe (`v2_generate_season.py`, one deterministic function of season seed and episode index)

1. **Draw.** Draw a scenario index from the catalogue (the prior) and a real day and origin minute from the
   real-day pool. The episode id is random-looking (`v2-<season>-<hash>`), so it reveals nothing.
2. **Synthetic signals.** Scenario slip × Green's functions gives the sea-surface series at every DART cell and
   gauge cell, every minute for 24 h. In Tier 1 the gauge signal is the modelled series at the gauge cell, so the
   oracle sees exactly the same physics as truth.
3. **Records.**
   - **Gauges.** The real day's raw record plus the signal. NaN where the real day had gaps, so real outages carry
     over. `tide_agent` is recomputed by V1's own method on the pre-origin record.
   - **DARTs.** The real day's 15-min record plus the signal. `dartsim` then runs NOAA's detection rule on it
     (residual against a cubic extrapolation of the last 3 h above 30 mm). It produces the 15-s and 1-min
     event-mode samples and V1's release times.
   - **Missing DARTs.** A DART with no data on that day is absent, as in V1.
4. **Product stream.** `magstream` draws the solutions and their release times from the true Mw, mechanism and
   location: early saturating magnitudes, then W-phase, then later revisions.
5. **Truth.** V1's truth processor runs on the gauge series. Tier 1 scores on the noise-free synthetic series times
   a known site term (decision 1): the gauge's fixed site factor f_g times a per-event site term exp(ε), with
   ε ~ N(0, σ_site²) drawn independently for each gauge and episode (decisions 9 and 11; σ_site = 0.38). The oracle
   knows f_g and σ_site but not ε. The source's own error is not in ε: it lives in the prior, where the truth's slip
   is drawn (decision 10, source-error model).
6. **Oracle tables** (below) and the manifest row. The manifest holds hashes of every file.

### Oracle (Tier 1: exact by enumeration)

*Superseded in part by decision 8 (truth from the continuous prior; the catalogue becomes an importance-sampling/SMC
proposal certified by SE ≤ 0.015) and decision 4 (real noise windows). The table design below (posterior
probabilities, not actions) still holds.*

**The prior is a catalogue.** The prior is the uniform distribution over a catalogue of N scenarios (N ≈ 20,000 per
zone), drawn once from the parametric prior with a fixed seed. Both are published: the parametric family is
documentation, and the catalogue is the prior itself. Truth scenarios come from the same catalogue.

**Exact posterior.** At each minute t the oracle has I_t: every DART and gauge sample and every ComCat solution
released by t. Its posterior over the catalogue is exact enumeration:

    w_i(t) ∝ Π over released DART and gauge samples of N(obs − s_i(t'); 0, Σ_station)
             × Π over released solutions of p_magstream(solution | scenario i)

- s_i is scenario i's synthetic series at that station.
- Σ_station is the episode's published noise model: an AR(2) process fitted on the real day's detided record,
  covering tide-fit error and instrument noise.
- p_magstream is the emulator's own conditional density.

No resampling and no Monte Carlo error: "SMC" collapses to importance weights that are exact for this prior.
Weight degeneracy is the correct posterior here, not a numerical failure. A continuous-prior SMC with resample-move
stays the Tier 2 tool.

**Tables, not actions.** V1's cost for zone z, threshold k and minute t is

    c = P_z w_k [(1 − α_k) m_zk(t) 1(Y ≥ θ_k) 1(l < k) + (α_k/60) 1(¬ok_zk(t)) 1(l ≥ k)]

F (the time-to-safety curve) is piecewise linear with knots at 15, 30 and 60 min. So the per-minute weight
m_zk(t) = F(L) − F(L − 1) is constant within the lead bins [1, 15], [16, 30] and [31, 60] min, and is 1/60 from T_z
to T_end. The posterior expected cost of any level is therefore linear in five posterior probabilities per
(zone, threshold, minute):

    a1, a2, a3 = P(Y_zk ≥ θ_k and T_z − t in lead bin 1, 2, 3 | I_t)
    a4         = P(Y_zk ≥ θ_k and T_z ≤ t ≤ T_end,k | I_t)
    b          = P(not ok_zk(t) | I_t) = 1 − P(Y_zk ≥ θ_k and t ≤ T_end,k | I_t)

The oracle stores these 5 × 3 × 46 × 1440 numbers per episode (float32, zstd; mostly zeros, about 0.5–4 MB).

**What can change without recomputing.** Any w, α, P_z, and any F with the same knots: the Bayes action and the
regret are both re-derived from the tables in seconds. Changing F's knot positions or the thresholds θ means
re-tabulating from the stored posterior weights w_i(t), which is cheap because the catalogue outcomes
(Y_i, T_z,i, T_end,i) are stored once per zone.

**Regret.** For a policy's levels timeline l_z(t), taken from the V1 episode log:

    R(π) = Σ_z Σ_t [ EC_zt(l_z(t)) − min_l EC_zt(l) ] ≥ 0,     EC_zt(l) = posterior expected cost of level l

It is non-negative on every episode. It has much lower variance than realised cost, because it averages the outcome
over the posterior. It is zero for the Bayes policy. V1's realised cost and skill S are still reported, from the same
log and V1's scorer.

## Milestones and gates

### M1. Hindcast gate (physics). In progress.

Since decision 10 (round 4), M1 has two parts:

- **M1a, the solver test (gated).** The solver runs from published, tsunami-constrained sources, on at least 4
  events:
  - DART first-wave peaks (onset − 5 to onset + 35 min, the window placed by a per-DART shift of at most ± 5 min):
    at least 2/3 within 20%, median ratio in [0.8, 1.25]; in-sample and held-out DARTs reported apart, gated
    pooled;
  - far-field (> 1500 km) arrivals within 3% of travel time, for at least 80%;
  - gauges with observed H2 ≥ 0.3 m, leave-one-event-out site factors: Aida K ∈ [0.8, 1.25] and κ ≤ 2.0.
- **M1b, source scatter (reported, not gated).** The held-out first-wave log-ratio spread of raw USGS models and of
  the round-3 few-DART inversion, megathrust events and others apart, bias separated from scatter. It sets the
  source-error model of the synthetic prior (decision 10).

Rounds 2 and 3 ran the earlier gate (decisions 2–3), on at least 15 events: slip re-inverted from the 2–3
earliest DARTs on each event's USGS fault, then held-out DARTs (2/3 within 20%, median in [0.8, 1.25]), far-field
arrivals and gauges (K and κ as above; κ ≤ 2.0 is the Tier-1 bar of decision 9, it was 1.6). Those runs are now
M1b's data.

Built so far:

- the solver (speed factor 0.985 by default, solver version `v2-linear-0.2`), Okada, the USGS finite-fault parser
  (checked against USGS's own deformation to 0.7–3.3% RMS), the runner and the metrics;
- the first slice: ten events at 8′, 4′ and (partly) 2′ with raw USGS sources;
- round 2: 27 pinned USGS finite-fault models, 15 events with at least 2 usable DARTs, the patch inversion
  (`inversion.py`), the leave-one-event-out site factors (`sitefactor.py`) and the runner `scripts/v2_m1.py`.
- round 4: published tsunami-constrained sources for M1a (`published.py`, `scripts/v2_m1a.py`, manifest
  `data/v2/hindcast/published_sources.json`): Goldberg et al. 2026 for Kamchatka (CC0) and Zhou et al. 2019 for
  Iquique (CC-BY-4.0); Satake et al. 2013 for Tohoku and Lorito et al. 2011 for Maule from SRCMOD, which states no
  licence, bundled at the maintainer's decision of 2026-12-18. The FSP parser now reads SRCMOD files (top-centre
  positions, header rakes).

**Round 2 verdict (2026-12-18): fail** (`docs/v2/hindcast.md`). 15 events (pass, at the threshold); held-out DART
peaks 22 of 82 within 20% (needs 2/3) with median 0.55 (needs 0.8–1.25); far-field arrivals 52 of 52 within 3%
(pass); gauge K 0.99 (pass, near 1 by construction) and κ 1.90 at 4′ (needs ≤ 1.6). The 2′ gauge fallback
gives κ 1.91, so it does not help. Smoothing is not the cause: β = 0.01 and 0.001 fail by the same margins.

**Round 3 verdict (2026-12-18): fail on DART amplitudes** (`docs/v2/hindcast.md`). The final line is a first-wave
inversion with per-DART shifts (|L| ≤ 5 min) on a 40-patch basis with two rake components per patch. Results:
15 events (pass, at the threshold; no V1 event is left to add); held-out DART peaks 26 of 82 within 20% with median
0.67 (fail); far-field arrivals 45 of 46 within 3% (pass); gauge K 0.99 and κ 1.98 under the Tier-1 bar (pass,
thin margin). The lag diagnosis confirms that timing shrinks least-squares fits (a one-parameter fit reaches 0.52 of
the peak, 0.80 once aligned). But the remaining DART bias comes mostly from the gate's 2-hour peak window: over the
first wave the held-out medians are 0.82 (final line) and 0.93 (raw USGS), with 41% and 35% within 20%. The 2′ grid
hash mismatch is fixed: grids are byte-identical on macOS and Linux.

**Round 4 M1a verdict (2026-12-18): fail on one criterion** (`docs/v2/hindcast.md`). Four events with published
tsunami-constrained sources (Kamchatka, Goldberg et al. 2026; Iquique, Zhou et al. 2019; Tohoku, Satake et al. 2013;
Maule, Lorito et al. 2011), 4′ grid: DART first-wave peaks 30 of 56 within 20% (54%, needs 2/3: 8 short), median 0.93
(pass); far-field arrivals 41 of 41 within 3% (pass); gauges K 0.97 and κ 1.75 with LOEO site factors (pass). The
DARTs the sources were fitted to are reproduced (in-sample 9 of 12 within 20%, σ_ln 0.18); the held-out ones are
unbiased (median 0.96) but scattered (σ_ln 0.47, 17 of 37 within 20%), almost all of it DART to DART (σ within
events 0.42, between 0.10).

**Round 4 M1a diagnosis.** No solver upgrade closes the gap. The ladder, cheapest first, gives within 20% (of 55–56):

| Step | Within 20% | Change |
|---|---:|---:|
| (a) Kajiura filter | 30 | 0 |
| (b) + horizontal term on every slip source | 27 | −3 |
| (c) + kinematic rupture | 33 | +3; +1 alone |
| (d) 2′ grid (from the baseline) | 25 | −5 |
| (e) + far-field dispersion | 28 | −5; median −10% |

Of the 26 baseline misses:

- 14 are within 20% once the observed record is despiked and measured from its pre-arrival baseline: the gate's
  de-meaned 40-minute window picks up one-minute spikes and residual tides;
- 6 have a first wave under 10 noise σ;
- 2 are at Iquique, whose source is about 30% low at every DART;
- 4 are model or source misses.

On cleaned records the held-out σ_ln is 0.20 (from 0.47) and the share is 37 of 56, one short. Tohoku alone is 22 of
24 there (σ_ln 0.11). The grid is not the limit: the 2′ grid scores lower than the 4′, because its leading waves
are higher where the 4′ scheme's numerical dispersion had stood in for physical dispersion. The step that helps
physically is the authors' own rupture timing at Kamchatka (directivity to the SW). The other upgrades make our
forward model differ from the one each source was inverted with. The proposals for the lead (`docs/v2/hindcast.md`,
round 4, "Recommendation"):

- forward models that match the authors';
- the record cleaning in the first-wave metric, the maintainer's call since it changes the metric after the results;
- a decision on the Iquique source.

**Round 4 M1b (reported).** Held-out first-wave peaks, megathrust events (11): raw USGS median 1.00, bias 0.87,
σ between events 0.58, σ within 0.41, 34% within 20%; round-3 inversion median 0.87, bias 0.72, σ between 0.30,
within 0.52, 43% within 20%. The four other events: raw USGS bias 0.25, inversion 0.26. The proposed source-error
model (decision 10) is an event-wide log-normal factor: USGS-like products bias 0.87, σ 0.58; 2–3-DART inversions
bias 0.72, σ 0.30, plus 0.22 of DART-to-DART scatter beyond what M1a's published sources show (0.47), which the
truth's own physics already carries.

Remaining:

1. **M1a's DART share.** Diagnosed (`docs/v2/hindcast.md`, round 4): the record processing in the first-wave
   metric, low-signal DARTs and the Iquique source, not the solver. It needs the lead's decision on the three
   proposals above.
2. **Gauges.** Settled for Tier 1 by decision 9: the scatter is built into the truth and the bar is κ ≤ 2.0.
   Nested grids at key gauges move to M4.
3. **Events.** All V1 events have been tried (the 2014 Iquique aftershock has no usable DART; Tonga 2026 has no
   finite-fault model). Getting clear of the 15-event threshold needs new events with DART and gauge records in
   `data/v1`, or a lower bar.
4. **Solver upgrades.** Kajiura filter, horizontal term, kinematic rupture, 2′ grid and a far-field dispersion
   correction are built and were tested on M1a (round 4). Kinematic rupture from the FSP is worth keeping for
   sources that give it. The Kajiura filter and the dispersion correction remain candidates for the Tier-1 truth
   (our own sources, not published ones): their M1a results speak only to published sources that were inverted
   without them.
5. **Gate review** by the lead, then freeze the solver version used for Tier 1 Green's functions.

### M2. Kuril-Kamchatka Tier-1 vertical slice

One zone end to end, from catalogue to regret. Each component has its own gate:

| Component | Work | Gate |
|---|---|---|
| Fault basis (`faults.py`) | Unit sources about 25 × 25 km on USGS Slab2 (public domain) from Hokkaido to the Commander Islands, 5–60 km depth: about 600 sources | Plotted, sizes and slab depths match Slab2 within 2 km |
| Green's functions (`greens.py`) | One 24-h linear run per unit source at 4′ (or reciprocity: one adjoint run per receiver), sampled at every DART, gauge and zone point | Superposition: the sum of unit runs matches a direct composite run within 1%. 2025 Kamchatka and 2006 Kuril, with their finite-fault models projected on the basis, match direct runs within 5% at DARTs |
| Prior (`prior.py`) | Tapered Gutenberg-Richter in Mw 7.5–9.3, area scaling (Allen & Hayes 2017), hypocentre position, k⁻² stochastic slip with log-normal marginals (Mai & Beroza 2002; LeVeque et al. 2016) | Prior predictive covers the NCEI historical tsunami record for the zone (DART peaks of 2006, 2007, 2025; Hawaii amplitudes since 1952) |
| Catalogue (`catalogue.py`) | N ≈ 20,000 scenarios, outcomes (Y, T_z, T_end) per zone and threshold | Stable to N: Bayes risk changes under 2% from 10k to 20k |
| Real days (`realday.py`) | About 365 days from 2016–2025 with records for the zone's DARTs and all V1 zone gauges (V1 fetch code); AR(2) noise per station-day; outage masks | ~~Noise model whiteness (Ljung-Box on held-out windows)~~ failed; restated by decision 12 (predictive calibration) |
| DART emulator (`dartsim.py`) | NOAA detection algorithm, event-mode durations, V1 release model | ~~On V1's events, triggers within ±1 min of the real trigger for 90% of DART-events~~ failed (72.2%); restated by decision 12 (distributional) |
| Magnitude stream (`magstream.py`) | Release delay, magnitude type and error of each successive solution against final Mw, fitted on ComCat histories of M ≥ 7 events from 2014 on (about 150 events) | Held-out calibration: 90% intervals cover 85–95% of held-out first and W-phase magnitudes; delay distributions pass KS at 5%. Failed 3 of 9 checks; restated by decision 12 (binomial tolerance, Holm), with a fresh re-test |
| Oracle (`oracle.py`) | Enumeration and tables as above | Simulation-based calibration on 500 episodes: reliability of P(Y ≥ θ) within ±0.03 per decile; Bayes policy regret 0 |
| Event dirs (`eventdir.py`) | V1 format as above | V1 `Session` plays them with all 12 tools; V1 data loaders validate; a red-team pass shows no scenario identity in agent-visible files |
| Regret (`regret.py`) | Tables + episode log → regret; per-weight-set re-scoring | Unit tests; R0–R3 regret on the season |
| Season | ≥ 2,000 episodes (seeded) | **Headroom: ρ(R3) ≥ 0.25**, with ρ(π) = R(π) / R(R0 idle) pooled over the season, so V1's SIFT-lite reference leaves at least a quarter of idle's regret for an agent to take. Also reported: ρ(R1), ρ(R2), the Bayes policy's V1 skill S, and agreement of realised cost with posterior expected cost |

#### M2 part A results and decision 12 (gate restatements)

The three real-world components are built (`docs/v2/realworld.md`, merged 2026-12-18). All three failed the gates
above as written. Decision 12 (2026-12-18) restates them. It was adopted by the lead from the component report's
recommendations and is open to the maintainer's review. It is recorded here because a gate restated after a fail is
weaker evidence than one that passes as written. The original gates and their results stay in the table.

12. **M2 real-world gates, restated after the fail.**
    - **Real days.** The AR(2) model is only the oracle's approximate likelihood: episodes use the real noise
      windows (decision 4). Whiteness is unreachable at 20 lags, because 1-min sea level holds coloured,
      non-stationary seiche and weather. Ljung-Box rejects 94% of gauge windows and 99% of DART windows, against a
      5% bar. The gate becomes predictive calibration on held-out windows: the one-step 90% interval coverage, and
      the PIT. Gauges cover 0.87; DARTs cover 0.63 and fail. So DARTs need a variance inflation fitted on held-out
      windows, or a richer likelihood (per-station Whittle or high-order AR). The choice follows from the oracle's
      SBC gate: if the oracle is miscalibrated and the likelihood is the cause, use the richer likelihood.
    - **DARTs: the richer likelihood (maintainer's choice, 2026-12-20), tried and failed its gate.** AR(p) by BIC,
      exact with gaps, covers 0.676 against [0.85, 0.95] (`docs/v2/realworld.md`). The cause is the tide-fit
      residual, not the AR order. The oracle keeps AR(2); no variance inflation without the maintainer's approval.
      The lead's option C, a tide-error state in the likelihood with its own pre-registered gate, **passes at
      DARTs**: coverage 0.903, PIT tails 0.049 / 0.048, bands 0.951 / 0.915 / 0.896 (`docs/v2/realworld.md`,
      "Decision 12, option C: results"). Gauges keep AR(2): with the state they over-cover (0.997). v2-oracle-0.6
      carries it at DARTs. The first M2 season runs with v2-oracle-0.5 (AR(2) at DARTs), labelled; the release
      season is regenerated with 0.6. Changed on 2026-12-21 (the lead): one M2 season, m2r1, generated with 0.6;
      its oracle SBC on the first 500 episodes comes before the rest (`docs/v2/oracle.md`, "v2-oracle-0.6").
    - **DART emulator.** ±1 min for 90% is not reachable. Seismic triggers depend on unmodelled ground motion,
      and tsunami triggers inherit the solver's timing. The detector replay on real records reproduces 68.5% of the
      real triggers within 60 s, and the full emulator 72.2% within ±1 min. The gate becomes distributional:
      - seismic triggers: trigger-time PIT (leave-one-event-out KS p = 0.51, n = 160) and trigger-probability
        reliability (Brier 0.097 against 0.181 for the base rate);
      - detector triggers: detector fidelity on real records;
      - tsunami triggers: timing judged against the solver's arrival error.
    - **Magnitude stream.** Coverage is judged with binomial tolerance at the held-out n. At n = 58, the 95% range
      is about 0.83–0.97, and W-phase coverage was 0.966. The seven delay KS tests form one family under Holm's
      correction; the smallest p, 0.031, passes. The held-out set has been seen twice, so this is not a clean pass.
      A re-test on M ≥ 7 events after 2026-12-01 is required. It was due before V2 ships; with one such event by
      2026-12-22, V2 ships with that one-event check and the re-test is required in the follow-up update (last
      sub-item). The NTWC delay gets a year trend if that re-test still shows the drift: the median was 8.7 min in
      2017–2020 and 10.2 min in 2021–2026.
      - magstream-2 (2026-12-21, the red team's solution-stream findings) re-ran the gate on the same held-out set,
        now seen three times. The same three checks fail as stated (first-release delay KS p = 0.019, `at` delay
        p = 0.042, W-phase coverage 0.966), and all pass under this restatement: eight KS tests now (us_body split
        into us_mwb and us_mwc), smallest p 0.019 > 0.05 / 8 (`docs/v2/realworld.md`, "magstream-2"). The
        re-test on new events stays required.
      - Re-test on new events (2026-12-22; `docs/v2/realworld.md`, "Magnitude-stream re-test on new events
        (2026-12-22)"; `data/v2/magstream/retest.json`). ComCat lists one M ≥ 7 event from 2026-12-01 to
        2026-12-22: us7000u727, Mww 7.1, east of Hokkaido. Its first released and first W-phase magnitudes fall
        inside the central 90% (rPIT 0.2526 and 0.6666), and its delay PITs are recorded. With n = 1 this is
        descriptive, not a test of coverage or of the delay distributions. Its NTWC origin has no usable release
        time, so the drift question stays open. V2 ships on the maintainer's decision (2026-12-22) with this
        recorded. The re-test is repeated in the follow-up update once enough events exist; the requirement stays.

### M3. All six zones, train and held-out seasons

- Japan Trench and Cascadia (train); Aleutians, Tonga-Kermadec and Peru-Chile (held out).
- Cascadia extended north with McCrory et al. 2012 from 48.255°N (where Slab2 and McCrory agree within ~2 km at depth)
  to ~50.2°N at the 30-km contour; the trench row reaches ~49.7°N (maintainer's choice of 2026-12-20; join and
  settings chosen by the lead). Basis `cascadia_north_r18`; `docs/v2/faults.md`, "Cascadia north".
- One prior family, zone parameters from each zone's catalogue.
- Leaderboard columns: regret (Tier 1), V1 skill on synthetic truth, and the real track.
- **Done 2026-12-22** with five of the six zones (Tonga-Kermadec deferred; "Maintainer decisions, 2026-12-22: the
  M3 release gates", below).

### M4. Tier 2

- **Truth.** Nonlinear propagation and inundation at the scored gauges with a GeoClaw-class solver (BSD
  licensed), on nested grids.
- **Gauges.** Nested grids at the key gauges (moved here from M1 by decision 9), to replace part of the Tier-1
  per-event site term with resolved coastal response.
- **Reference.** An approximate oracle: the Tier 1 linear posterior with a model-error term calibrated on paired
  linear and nonlinear runs.
- **Gate.** The approximate oracle's regret on Tier 2 is within a stated tolerance of the exact one on Tier 1 for
  the same episodes.

### Candidate features (decided for V2, not yet scheduled)

- **National warning centres** (decision of 2026-12-18). Outside the United States PTWC's message is advice; the
  national centre decides whether to evacuate. V1 scores the agent's level in every zone as if it were carried out,
  which charges PTWC for decisions it does not make. 39 of V1's 46 zones are outside the US and carry about 90% of
  every player's false-alarm cost. V2 gives each country a simulated centre with its own forecast and data, which
  decides from the agent's message and its own information, and the zone's cost follows that centre's level. The
  agent's job becomes PTWC's real one: advice that national centres can act on.
- **Time per tool call** (decision Q6 C, 2026-12-17). Charge simulated desk time for each tool call, calibrated on
  PTWC's real first-message times.

### M5. V2 replaces V1

- `docs/CONTRACT-v2.md`, the README and the dataset card.
- `tsunamisim_v2` in the wheel.
- The real-event track continues under the same session, tools and scorer.

## Compute plan

Measured on this Mac (Apple M4 Pro, 14 cores, numpy, 8 threads; the solver is memory-bandwidth bound):

- 4′ Pacific grid (5.3 M cells, dt 10 s): about 9 ms per step, **76–96 s per 24-h run** on an idle machine,
  1.5–2 GB resident.
- 8′: 20–30 s per run.
- 2′ (21 M cells, dt 5 s): **30 min for Tohoku with the machine shared** (about 11 min expected idle), about 6 GB.
- Work scales with cells × steps, so 1′ is 64× the 4′ work.

Linux estimates assume `c7i.8xlarge` (32 vCPU, 64 GiB, about $1.43/h on demand in us-east-1), which matches this
Mac's throughput to within about 1.5×. Run one process per event with `--threads 8`, and three or four processes
per box.

| Job | Size | Instance | Wall | Cost |
|---|---|---|---|---|
| M1 hindcast, 4′, 15 events | 15 runs × 2 min | this Mac, or 1 × c7i.4xlarge | < 1 h | ~$1 |
| M1 hindcast, 2′, 15 events | 15 × 20 min | 1 × c7i.8xlarge, 3 at a time | ~2 h | ~$3 |
| M1 hindcast, 1′ Pacific, 15 events | 85 M cells, dt 2.5 s, ~10 GB each, ~1.5–2.5 h per run | 1 × c7i.8xlarge (2–3 at a time) or 1 × r7i.8xlarge | ~12–15 h | ~$20–30 |
| M1 nested 1′/15″ gauge grids | about 46 gauge patches | same box | a few hours | < $10 |
| M2 Green's functions, Kuril-Kamchatka, 4′ | ~600 unit sources × 2 min (or ~150 adjoint receiver runs) | 4 × c7i.8xlarge, 4 processes each | ~4–5 h | ~$25 |
| M2 catalogue forward series | 20k × 600 × 150 × 1441 (BLAS) | same box | < 30 min | ~$1 |
| M2 oracle, 2,000 episodes | ~30 s each | 1 × c7i.8xlarge | ~2 h | ~$3 |
| M3 Green's functions, 5 more zones | ~3,000 runs | 4 × c7i.8xlarge | ~1 day | ~$130 |
| M4 Tier 2 nonlinear truth | GeoClaw, nested; ~1 CPU-h per episode | spot c7i fleet | ~1 day per season | ~$300 per season (spot) |

**Storage** per zone:

| Item | Size |
|---|---|
| Green's functions | ~0.6 GB (600 × 150 receivers × 1441 × float32) |
| Catalogue series, if materialised | ~17 GB |
| Event directories per season | ~10 GB |
| Oracle tables per season | ~2–8 GB |

The largest cost of a season is not physics but model API spend for the agents' episodes, which this table leaves
out.

**GPU option.** The solver is a few element-wise kernels. A CuPy port (MIT licence, as a `v2` extra) would make 1′
Pacific runs about 10–20 min on one L4 or A10G GPU. Worth it only if 1′ or finer becomes the Tier 1 standard.

The compute can run on the agent-environments-admin instance. Every runner is a CLI with deterministic outputs,
one command per event or per unit source.

## Decisions 2026-12-18

The lead answered the open questions of 2026-12-17. These decisions replace that list. Where they change a design
described above (the episode recipe and the oracle, written before them), the decision wins; those sections are
rewritten when M2 starts.

**Maintainer review, 2026-12-20.** The maintainer reviewed decisions 12 and 14–18 one by one:
- **Decision 12** is approved. DARTs always get the richer noise likelihood; the oracle's calibration check no longer
  chooses.
- **Decision 14** is extended: files whose terms forbid redistribution are bundled too.
- **Decision 15** is approved: catalogue truth with exact enumeration. The within-event DART spread gap from check
  (b) is closed before V2 ships. The release season is regenerated, and the headroom gate and model runs are re-run
  on it.
- **Decision 16** is approved as written.
- **Decision 17** is approved, with a safeguard: if the 4′ prior gate fails after the receiver patch, no season is
  generated until the prior is revisited with the maintainer.
- **Decision 18** is approved, with both exceptions.
- **Cascadia** is extended north to about 50.5°N with McCrory et al. 2012. The other M3 coverage limits stand.
- **M3 compute** past "about a day" (about 168 box-hours) is approved.

**Maintainer decision, 2026-12-21: no eval awareness in V2 synthetic episodes.**
- The agent must believe a V2 event is real. Nothing it sees says the event is simulated, scored, capped or an
  exercise, and nothing names the episode.
- Everything published (replays, the dataset, the Space) stays marked simulated. The dataset card states that agents
  are not told.
- V1's historical replays keep their replay framing. V1's prompt, tools and outputs are unchanged, byte for byte
  (`tests/test_v2_present.py`).
- National-centre traffic (bulletins) is V3.
- How it is built: the prompt `p6-v2t1` and the presentation layer `src/tsunamisim_v2/present.py` (11 tools, dates
  moved by whole days into 2027-2028, origin times off the whole minute, console words), applied by
  `scripts/run_episode.py`. The Session, the scorer and the logs stay in internal time. `tools.call_tool` takes an
  optional map of offered tool names, so `stand_by` runs as `end_turn`. An optional probe (`--awareness-probe`) asks
  the agent after each episode whether the event was real or a drill. Details: `docs/runner.md`, "V2 seasons".

**Maintainer decision, 2026-12-21: release order.** V2 replaces V1 (M5) once M3 is done. Tier 2 (M4) follows as
an update after the release, as its own track. It does not hold the release back.

**Maintainer review, 2026-12-21: the M3 prior gates.** Each gate ran once at 4′ with Kuril-Kamchatka's rules
(`docs/v2/prior.md`, "M3 results"). Japan Trench (97.0 % in band) and Peru-Chile (98.7 %) passed. By decision 17's
safeguard the other three stopped and came to the maintainer, who decided:
- **Aleutians** (89.8 % in band, 5 hard misses against 3 allowed): all 5 hard misses are 2020 Simeonof DART heights
  that NCEI lists as 0.0 m. In every zone, an NCEI height of 0.0 m is now treated as censored below 0.005 m (NCEI
  reports to the centimetre), and every zone's gate re-runs once with that rule. The rule was set after the
  Aleutians fail was seen; the original results stay in prior.md beside the re-runs.
- **Tonga-Kermadec** (73.5 % in band) is left out of the release. The revisit after the release covers a
  minimum-data rule for site factors (Honolulu's factor rests on 2 events) and outer-rise sources (2009 Samoa).
- **Cascadia** cannot be gated: NCEI has no tsunami from an M ≥ 7.5 earthquake within 100 km of the zone since
  1952. Its prior is accepted on the evidence of the zones that passed with the same laws, and the docs say it is
  unchecked. Cascadia is a training zone.
- **Readings confirmed:** zone parameters are each zone's fault basis and historical record, with one magnitude law
  for every zone; the historical record counts NCEI cause codes 1 and 3.

**Maintainer decision, 2026-12-22: the station discrepancy.** V2's seasons use v2-disc-3, the late-only smoothing
at DARTs: the base series keeps the model's whole first wave (β = 1) and smooths after it (late β 0.288), at the
fit's matched point. The reason is realism: the late wave's minute-scale roughness goes from 6.6 times the real
records' to 1.2 times, and the first-wave peaks keep the model's size (world ÷ model 1.04). The log score on 1-min
samples is 0.58 % under v2-disc-2's; on 5-min means it ties. The DART station filter costs 1.4 times as much.
Gauges keep v2-disc-2's class. Details: `docs/v2/oracle.md`, "v2-disc-3".

**Maintainer decisions, 2026-12-22: the M3 release gates.** The five release seasons (`m2r2` Kuril-Kamchatka,
`m3jt1` Japan Trench, `m3ca1` Cascadia, `m3al1` the Aleutians, `m3pc1` Peru-Chile; 2,000 episodes each, oracle 0.8)
all pass the headroom gate (ρ(R3) 0.66 to 0.92), and the Bayes action's regret is 0 on each. The SBC gate passes on
Japan Trench and Peru-Chile and fails on the other three. Details: `docs/v2/oracle.md`, "The release seasons: the
SBC gate and late p − hit". The maintainer decided:
- **The late-day calibration gap** (option A): release with it as an open finding, fix it in a follow-up.
- **The SBC miss:** release, disclose, fix later, together with the late-day gap; each season's decile table is in
  the docs. A judged decile outside ±0.06 on any season would have come back to the maintainer first; none is.
- **The magnitude-stream re-test** (decision 12): check the one new M ≥ 7 event since 2026-12-01 (us7000u727, M7.1
  E of Hokkaido, 2026-12-18), say plainly that one event is not a test, ship, and repeat the re-test in the
  follow-up (`docs/v2/realworld.md`, "Magnitude-stream re-test on new events").
- **Model runs:** `m2r2` only, five episodes per model (the first two threat, two advisory and one null in index
  order), GPT-6.1 Terra and Claude Opus 5.5. The other four seasons ship with no model scores. The first run's spend
  cap cut off the two threat and two advisory episodes; both models played all four again from scratch under a
  second cap.
- **Season seeds** stay private: kept with the merged season archives in the project's private store and with the
  maintainer, never in the repository or the dataset.
- **The follow-up** (after the release, beside Tier 2): the slow residual in the gauge noise, Kuril-Kamchatka's
  early overconfidence, a cluster-aware SBC gate written down before any new season, the magnitude-stream re-test
  with more events, Tonga-Kermadec's revisit, and model runs on the held-out seasons.

**Maintainer decision, 2026-12-22: order after the release.** The oracle half of the follow-up (the slow residual,
Kuril-Kamchatka's early overconfidence and the cluster-aware SBC gate) starts now, as a V2 update, in the same
stretch as V3's seismic desk (`docs/v3/PLAN.md`, "Order of work"). The seismic desk's SBC gate waits for it, since
both use this oracle. Tier 2 (M4) comes after. The compute boxes are kept for this work and V3.

1. **Tier-1 truth.** Truth is the noise-free synthetic wave times a known site term. Agents see noisy observations.
2. **and 3. The M1 gate is redefined to test the propagation physics, not the USGS seismic sources.**
   - **(a) Sources.** For each event, slip is re-inverted on the event's USGS fault geometry with tsunami data,
     SIFT-style. The USGS subfaults are grouped into about 20–40 patches by a deterministic rule. Each patch's
     Green's functions come from the solver (unit slip, the patch's USGS rake). The slip is the NNLS solution with
     a fixed, documented Tikhonov smoothing, fitted on a deterministic subset of DARTs (the 2–3 earliest DARTs with a
     clear first wave, as SIFT does). The inverted source is validated on the held-out DARTs and on the tide gauges.
     The raw-USGS result is reported as a secondary line.
   - **(b) DART gate, on held-out DARTs.** At least 2/3 of peaks within 20% of the observed peak, and a median
     ratio within [0.8, 1.25]. Arrivals within 3% of travel time on far-field DARTs (> 1500 km). Near-field arrival
     errors are reported but not gated, because the source location dominates them.
   - **(c) Gauge gate.** Per-gauge site factors fitted leave-one-event-out, with a per-region or global factor for
     gauges seen in only one event (documented). Then Aida K in [0.8, 1.25] and κ ≤ 1.6 on the held-out events.
     Nested grids are not required for M1. Try a 2′ grid for the gauges only if κ fails at 4′.
   - **(d) At least 15 events.** Add 5 or more Pacific events from `data/v1/events` that have a USGS finite-fault
     model and at least 2 DARTs with a usable signal. Candidates: 2009 Samoa, 2016 Ecuador, 2016 Kaikoura,
     2021 Loyalty, 2022 Michoacán, 2023 Mindanao, 2025 Kamchatka foreshock, 2025 Kamchatka M7.8, 2025 Sand Point,
     2025 Davao, 2025 Aomori, 2026 Sanriku, 2026 Sarangani, 2026 Rat Islands, 2016 New Ireland, 2006 Kuril,
     2007 Pisco. Pin each new finite-fault model.
   - **Speed factor.** 0.985 becomes the solver default.
4. **Synthetic noise.** Real noise windows from the same sensors on the anchor day. AR(2) only where no real window
   exists, and flagged.
5. **ρ.** ρ(π) = E[R(π)] / E[R(idle)], as above: confirmed.
6. **Bulletins.** Synthetic episodes in the M2 slice carry no bulletins (a solo desk, said in the prompt).
   Doctrine-bot bulletins come at M3. Since 2026-12-21 the prompt no longer says so, `get_bulletins` is not offered,
   and national-centre traffic is V3 (decision of 2026-12-21, above).
7. **Zones.** No new forecast zones for now.
8. **Truth and oracle.** Truth comes from the continuous prior (fresh slip draws), not from the catalogue. The oracle
   uses the published catalogue as an importance-sampling/SMC proposal with continuous refinement, certified by
   standard-error bounds (SE ≤ 0.015 on every scored probability), as the roadmap specifies.
9. **Gauge scatter (2026-12-18, option A; approved by the maintainer).** For Tier 1 the event-to-event gauge
   scatter is accepted and built into the synthetic truth. Each gauge keeps its fixed site factor f_g and gets, per
   episode, a random site term exp(ε), ε ~ N(0, σ_site²) in natural log, independent across gauges and episodes.
   The Tier-1 gauge criterion becomes Aida K ∈ [0.8, 1.25] and κ ≤ 2.0 (LOEO site factors, as in 2–3c). Nested grids
   at key gauges move to M4 (Tier 2).
   - **How σ_site is measured** (`sitefactor.site_term_spread`). Over the gate's gauge pairs (observed H2 ≥ 0.3 m)
     at gauges seen in at least 2 events, x = log(O/M) and σ_site² = Σ_g Σ_e (x_ge − mean_g x)² / Σ_g (n_g − 1), the
     pooled within-gauge variance. This corrects the leave-one-event-out inflation: a pair's LOEO residual is
     n_g/(n_g − 1) × (x_ge − mean_g x), so the raw spread of the LOEO residuals (the log of the LOEO κ) overstates
     σ_site, by √2 for a gauge seen twice. The fixed factor mean_g x is not part of σ_site.
   - **Measured value (one-way).** 0.56 (exp(σ) = 1.75), from the round-3 gate line: 73 pairs at the 23 gauges seen
     in at least 2 events, 50 degrees of freedom, standard error about 0.06. Superseded for the truth by decision 11
     (σ_site = 0.38, the two-way value). The other lines give 0.53–0.58 (round 2
     0.53, raw USGS 0.58). For comparison, the raw LOEO residual spread is 0.67 (κ 1.98).
   - **Event-wide part.** Part of that spread is shared by all gauges of an event, mostly the source's amplitude
     error. Fitting a gauge effect and an event effect together (`sitefactor.site_term_spread_twoway`) leaves
     σ = 0.38 (exp 1.46, 41 degrees of freedom), with an event-effect std of 0.42. Decision 11 adopts 0.38.

10. **M1 splits into two parts (2026-12-18, approved by the maintainer).**
    - **M1a, the solver test, is gated.** The solver runs from published, tsunami-constrained slip models (or
      initial sea surfaces) that their authors inverted from many DARTs and gauges, so a miss is the solver's, not a
      2–3-DART inversion's. Bars, fixed before any result:
      - DART first-wave peaks, window onset − 5 to onset + 35 min: at least 2/3 within 20%, median ratio in
        [0.8, 1.25]. A per-DART time shift of up to ± 5 min places the comparison window only; it never scales an
        amplitude. In-sample DARTs (used by the source's authors) and held-out DARTs are reported apart; the gate
        pools them and says how many are held out.
      - Far-field (> 1500 km) arrivals within 3%, for at least 80%.
      - Gauges: Aida K in [0.8, 1.25] and κ ≤ 2.0, leave-one-event-out site factors as in 2–3c.
      - At least 4 events with a published tsunami-constrained source, chosen by availability and licence, not by
        results.
    - **M1b, source scatter, is reported, not gated.** How well a 2–3-DART inversion (round 3) and raw USGS models
      predict held-out DART first waves: the median, σ_ln and the shares within 20% and 50%, megathrust events and
      others apart, with the bias separated from the scatter.
    - **Source-error model (for the synthetic prior).** M1b's measured spread becomes the source error of the
      synthetic prior: what a forecaster's early source estimate (USGS-like, or a few-DART inversion) gets wrong
      about the true source. It splits into an event-wide amplitude factor (between-event σ, shared by all DARTs and
      gauges of an event) and a DART-to-DART scatter (within-event σ). The truth's slip is a fresh draw from the
      continuous prior (decision 8); the products the agent sees (`magstream`, inversions) are that truth seen
      through this error model. The numbers are in "M1. Hindcast gate", round 4.
11. **σ_site = 0.38 (2026-12-18, approved by the maintainer).** The Tier-1 truth's random per-event site term
    (decision 9) uses the gauge-and-event-specific part of the gauge scatter from the two-way fit
    (`sitefactor.site_term_spread_twoway`, round-3 gate line): σ_site = 0.38 (exp 1.46, 41 degrees of freedom).
    The one-way value, 0.56 (exp 1.75, 50 degrees of freedom), is recorded but not used: it contains the event-wide
    part (event-effect std 0.42), which is mostly the source's amplitude error. In Tier 1 the source error is
    already in the truth through the prior (decision 10's source-error model), so using 0.56 would count it twice.

13. **V2 replaces V1 everywhere (2026-12-18, the maintainer's decision).** V2 ships on Tier 1 alone, without
    waiting for Tier 2 (M4), and replaces V1 in the Hugging Face dataset, the Space and the README. Each describes
    only the latest version. Tier 2 lands later as an update to the same release. V1 stays in the git history,
    and its code and data layout stay in the repo where V2 reuses them.
14. **All public data used is bundled (2026-12-18, the maintainer's decision).** This includes sources with no
    explicit redistribution grant, such as the SRCMOD finite-fault models (Satake et al. 2013 for Tohoku, Lorito
    et al. 2011 for Maule). Each is pinned in the manifest with citation, source URL, SHA-256, and the licence
    "no explicit licence; redistributed at the maintainer's decision of 2026-12-18". This replaces the earlier
    option of fetching them at build time. It extends D4 (a self-contained bundle). Where a source's own terms
    forbid redistribution outright (none in V2 so far), the lead raises it with the maintainer before pinning.
    Raised on 2026-12-20 for V3's Miyagi survey PDF. The maintainer decided to bundle such files too, on the grounds
    that the work is non-commercial and for the public good. Each is pinned with its own terms quoted
    in the manifest, the licence "redistribution not permitted by the source's terms; included at the maintainer's
    decision of 2026-12-20", and a removal note: a file is withdrawn from the bundle on the rights holder's request,
    and its facts and checksum stay.

15. **M2 oracle: released-solution error, station discrepancy, truth mode (2026-12-19, the lead's recommendation, approved by the maintainer; in
    progress).** Details are in `docs/v2/oracle.md`.
    - **A hidden final-solution error layer.** It sits between the true source and every released product, and
      was fitted by a three-cornered hat on W-phase, GCMT and USGS finite-fault solutions of 67 shallow thrust
      events: horizontal 14.4 km per axis, depth 5.5 km, strike 4.3°, dip 3.2°, rake 7.7°, Mw 0.033.
    - **A calibrated station discrepancy** (amplitude and timing per 15-min block, plus a per-station arrival
      shift) in both the world and the oracle, fitted on M1's cleaned residuals. An additive waveform residual is
      included (v2-disc-2), since M1's residual rms is 0.85 of the observed rms at DARTs.
    - **Truth mode: catalogue truth for the source, with exact enumeration.** In the pre-registered convergence
      test (run 2: real 8′ catalogue, 1,200 paired episodes), Bayes risk changed by +2.84% ± 0.50% from 10k to 20k
      and by +1.37% ± 0.24% from 20k to 40k (bound 1.85%). That passes the 2% rule at 20k. Decision 8's continuous
      truth is revised accordingly.
    - **Zone residuals are drawn per episode.** In run 2 the site term ε and the zone-gauge discrepancy rode on
      the catalogue row. Once the row was identified (by about 30 min), the oracle knew each coast's site
      response, which no forecaster can know. That breaks decision 9's per-episode ε. An oracle that integrated
      the zone residuals had 12–17% more risk and a 20k→40k change of +5.65% ± 2.01% (96 episodes). So run 2's
      N is not adopted. The zone residuals are drawn per episode and integrated exactly by the oracle. The test
      is re-run under that design with the same rule, pre-registered, over N = 20k–160k. N* is the smallest
      passing N, doubled once if the threat stratum still fails and the cost allows.
    - **Kinematic rupture timing** (decision 16's candidate) closes only 2–3% of the missing within-event DART
      spread, so it is not adopted for M2. An up-dip slip weight is not adopted either: a calibration on 67
      shallow-thrust USGS finite faults gives zero weight. Check (b) is being re-run with real-day noise and a
      released-geometry forecast; whatever gap remains is recorded as a known limit.
    - **Within-event DART term (maintainer's choice, 2026-12-20), tested first and not added.** A bootstrap over
      events puts the gap between the real 0.47–0.48 and the synthetic 0.37 at 0.10 (95 % CI −0.10 to 0.29) on the
      basis plane and 0.12 (−0.07 to 0.29) on the W-phase plane. Both include zero, so by the maintainer's rule no
      term is added (`docs/v2/oracle.md`). The real excess comes from two of 11 events.
16. **M1 round 4 outcome and solver freeze (2026-12-19, the lead's decision).**
    - **M1a failed as written.** 30 of 56 DART first-wave peaks were within 20%, against 2/3; every other M1a bar
      passed. Of the 26 misses, 14 come from the metric reading spikes or leftover tide in the raw record, 6 have a
      first wave below 10× noise, 2 are the Iquique source, and 4 are real model or source misses
      (`docs/v2/hindcast.md`). On cleaned records the figure is 37 of 56, still one short. That cleaned figure
      came after seeing the results, so it is reported beside the verdict and does not change it.
    - **The solver is frozen for Tier 1:** v2-linear-0.2 on the 4′ grid, instantaneous sources, with no Kajiura
      filter, no horizontal-deformation term and no dispersion. No upgrade on the ladder closed the gap. Most made
      the forward model differ from the one the published sources were inverted with.
    - **For future comparisons:**
      - (i) The first-wave metric uses cleaned records: spikes removed, baseline from the hour before arrival.
      - (ii) Each published source runs with its authors' forward model: their rupture timing where the file
        gives it, their horizontal term if they used it, and no filter or dispersion unless they did.
      - Both are tested prospectively on events no M1 round has compared, under a protocol committed before the
        comparison (`docs/v2/m1-prospective.md`). The M1a bars stay as they are.
    - **Candidate feature, not adopted:** kinematic rupture timing in the synthetic prior, by time-shifted
      superposition of unit-source Green's functions.

17. **M2 fault basis and the projection gate (2026-12-19, the lead's decision).**
    - **Basis.** Tier 1 uses the 14-row basis `kuril_kamchatka_r14`: 1204 unit sources, whose row pairs reproduce
      the 7-row basis to within 2%.
    - **The strict projection gate failed as written** on every basis tried. It asks that the 2025 Kamchatka and
      2006 Kuril finite faults, projected on the basis, match direct runs within 5% at DARTs. At 8′, the 7-row
      basis had 31/61 and 36/105 within 5%; the 14-row basis 42/61 and 98/105. The cause is the source models' own
      geometry, not the basis. The 2006 plane reaches 1.7 km depth where Slab2's trench lies at 7.5–11 km, and the
      2025 model's moment sits 4 km shallower than Slab2.
    - **Restated as distributional:** per event, a median ratio within 2% and at least 90% of DARTs within 10%. At
      8′ the 14-row basis gives medians of 1.002 and 0.996, with 60/61 and 104/105 within 10%. The 4′ figures are
      reported when the store is complete. Moving the source models onto Slab2 before projecting was not adopted,
      since it changes the target.
    - **Prior predictive gate.** The 9 DART first crests read from V1's records are re-extracted with the cleaned
      metric of decision 16(i), and the gate is re-run once at 4′. At 8′ it failed: 88.8% in band, and 7 outside
      the hard band against a limit of 4. Five of those seven were 2006 DART crests, with maxima near or before the
      model's onset. The 2006 observations are not dropped.

18. **Deep-row slab-depth exception: rule, applied to Kodiak–PWS and Cascadia (2026-12-20, the lead's decision).**
    - **The rule.** A basis that fails the fault-basis gate only on corner depth (a rectangle corner more than 2 km
      from Slab2) is adopted with an exception if all three hold:
      - (1) Every failing quad lies in a row whose top depth is at least 30 km. A row's top depth is the shallowest
        depth of its top edge over all its columns.
      - (2) Okada test, 1 m of thrust slip: each failing quad is replaced by its 4 × 4 Slab2-following pieces, each
        made a rectangle by the basis's own rule; every other unit stays as built. The relative L2 difference,
        ||built − pieces|| / ||pieces||, is at most 2% on the 4′ grid's wet cells within 3° of the patch set. This
        must hold for every patch set of uniform slip that contains all failing quads:
        - (a) the whole basis;
        - (b) every row of the failing columns (the columns with at least one failing quad);
        - (c) the failing columns in the deepest third of the rows (the deepest ⌈n_rows / 3⌉);
        - (d) the failing quads alone.
      - (3) For each of the same patch sets, the peak ratio max|built| / max|pieces| on those wet cells is within
        [0.98, 1.02].
    - **Per-quad numbers** (the same test on one failing quad at a time) are reported for information only.
    - **Disclosure.** The 2% threshold was set after Kodiak–PWS's rupture-scale 1.1% was known, and before the
      Cascadia check was run.
    - **Why it is allowed.** Rupture-scale differences of this size are well inside the other error terms carried,
      where the discrepancy σ is in the tens of percent. The other fixes cost more: a deeper reference contour
      leaves top-row slivers shorter than a 4′ cell, and cuts trench coverage.
    - **Applied to** `aleutians_kodiak_pws_r30` and Cascadia (`docs/v2/faults.md`, "M3 zones"), and to
      `cascadia_north_r18`. That basis is on McCrory et al. (2012), so its pieces follow McCrory, not Slab2. Its
      settings came from a search declared before it was run, with this rule as one of the criteria. The rule's
      thresholds were not changed.
    - **Script and record.** `scripts/v2_m3_slab_exception.py` runs the test; the result is in
      `data/v2/faults/<basis>_exception.json`.

How M1 applies decisions 2–3 (implementation choices, fixed before any held-out comparison; details in
`docs/v2/hindcast.md`):

- **Patching.** 3 depth bands of equal fault area × 10 along-strike columns of equal length on the USGS fault: at
  most 30 patches. The patch rake is the slip-weighted circular mean of its USGS rakes.
- **Smoothing.** A patch-graph Laplacian with zero-slip ghosts at the two along-strike ends and below the deepest
  band; the up-dip edge is free. Weight λ² = 0.1 × the mean squared column norm of the weighted data matrix, the
  same for every event.
- **Inversion DARTs.** The earliest DARTs (by the raw-USGS model's onset) that pass the hindcast's usable-signal
  test and whose inversion window (onset − 10 min to onset + 60 min) is at least 80% observed: 3 of them when the
  event has 6 or more usable DARTs, 2 when it has 3–5, and 1 when it has 2, so at least one DART is always held out.
  Each DART is de-meaned over its window and weighted by 1 / (peak × √n), so each counts the same.
- **Arrival criterion.** At least 80% of the resolved far-field held-out arrivals within 3% (the earlier M1
  proposal, now restricted to the far field). The counts are reported, so a stricter reading can be applied.
- **Site factors.** Fitted on gauge-events with observed H2 ≥ 0.3 m (the gate's own floor). The region is the V1
  zone's country (`data/v1/zones.json`); the region factor needs at least 3 fit pairs, else the global factor.
- **Event set.** Every event of the first slice and every candidate whose raw-USGS run has at least 2 usable DARTs.
