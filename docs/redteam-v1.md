# TsunamiSimEnv V1 red team

Can an agent see the future, game the score, or be scored against a wrong truth? This is the red team of the V1 tree
on the shipped data (18 events, `data/v1`), measured on 2026-12-16. The tests are in `tests/test_redteam.py`
(105 tests: at the time 94 passed and 11 were `xfail(strict=True)`, one per bug below, so a fix shows up as an XPASS
that must be acknowledged by removing the marker). Ten of the eleven were fixed on 2026-12-17 and their markers
removed, leaving 1 `xfail` (G3, a metric decision for the maintainer). G3 passes since the decision D2 weights were
adopted later that day (scoring v1c-1), and its marker is removed too: none is xfail now. On 2026-12-18 G3 got a
stricter bar and a companion check, G3b (decision of 2026-12-18, see G3 below); 123 tests, all pass. Each
finding below keeps its original text, with its status first. Run them with:

    .venv/bin/python -m pytest tests/test_redteam.py -q              # about 60 s
    TSUNAMISIM_REDTEAM_FULL=1 .venv/bin/python -m pytest tests/test_redteam.py -q    # denser time grid, about 55 s

All numbers below come from these tests or from scripted runs of the reference policies. No model was run. Nothing
here is synthetic unless it says so (`test_d1_synthetic` uses one made-up zone record).

When this report was written, the README's Known gaps named W3, the Valparaiso reading of T1 ("probably a glitch"),
Easter Island's noise and the small eval split. This report adds the evidence (the same Valparaiso box 5.6 h before
the earthquake; a one-bit policy at PTWC's skill) and a fix for each.

## Findings, most severe first

| ID | Severity | Finding | Test (was xfail) | Status |
|----|----------|---------|------------------|--------|
| W6 | critical (shell driver) | `desk_cli.py` pickles the whole session, with all future data, into the agent's directory; `finish` and `start --force` make a score oracle | `test_desk_cli_state_dir_holds_no_future_data` | fixed 2026-12-17 |
| W1 | high | Wake-up merging looks ahead up to 10 min into future releases | `test_wake_times_and_digests_use_only_released_data` | fixed 2026-12-17 |
| W2 | high | Gauge-alarm wake-ups are gated with ETAs from the final epicentre (`travel_times.json`) | `test_gauge_alarms_independent_of_final_epicentre_travel_times` | fixed 2026-12-17 |
| G3 | high | Pooled eval skill is one event: a one-bit policy matches PTWC's real products | `test_one_bit_policy_scores_below_idle_and_below_r3_on_eval` | passes since the D2 weights (2026-12-17, scoring v1c-1): S_eval −25.6; bar since 2026-12-18: below idle and below R3 (−0.170) |
| G3b | high | A rule that reads only the magnitude and the ETAs scores near a capable agent | `test_simple_magnitude_eta_rules_stay_below_the_bar_on_eval` (6 rules) | passes: best 0.117 against the bar of 0.25 (added 2026-12-18) |
| T1 | high | Kermadec 2021 CL-VALPARAISO "tsunami" (H2 0.403 m) is an instrument artifact; it is all of Kermadec's idle cost | `test_truth_thresholds_above_the_pre_event_noise_floor` | fixed 2026-12-17 |
| S1 | medium | Censored zones charge false alarms after the gauge is lost | `test_no_false_alarm_charged_after_a_gauge_is_lost` | fixed 2026-12-17 |
| W3 | medium | A `release_suspect` ComCat row is visible: Rat Islands (eval) shows an Mwp 7.5 solution 8.8 min early | `test_no_solution_visible_before_it_could_exist` | fixed 2026-12-17 |
| W4 | low | DART triggers are announced 180 s before the trigger message is released | `test_dart_trigger_not_announced_before_its_data` | fixed 2026-12-17 |
| W5 | low | If the forecast engine raises, ETAs fall back to `travel_times.json` (final epicentre) | `test_eta_fallback_does_not_expose_final_epicentre` | fixed 2026-12-17 |
| G1 | low | NaN and Infinity pass argument validation | `test_non_finite_arguments_rejected_cleanly` | fixed 2026-12-17 |
| G2 | low | Episode logs keep tool arguments untruncated | `test_episode_log_stays_bounded_under_oversized_arguments` | fixed 2026-12-17 |

The tool layer itself is clean: on all 18 events, at 5 probe times each (10 or 11 with the full grid), every
tool's output is byte-identical when all data released after "now", `events.json`'s final fields,
`travel_times.json`, `truth.json` and `operator.json` are perturbed or replaced by garbage
(`test_tool_outputs_invariant_to_future_data`). The leaks are in the wake-up schedule (W1, W2, W4), one data flag
(W3), one fallback path (W5) and the shell driver's state file (W6).

---

### W6. The shell driver hands the agent the future (critical for any shell-based evaluation)

**Status: fixed (2026-12-17).** `desk_cli.py` keeps only `state.json` (the event, the run options and the agent's
actions) and replays the actions on every command; `finish` needs `--score-out` outside `--dir` and prints only
`{"finished": true}`. `start` can still begin an episode in any directory, so a scored shell run must keep the script
and `data/v1` out of the agent's reach (the script's docstring and the README say so).

`scripts/desk_cli.py start` pickles the whole `Session` into `--dir/session.pkl`, and that directory is where the
shell agent works. At the page of Aomori 2025 (eval) the pickle holds 114,335 gauge samples not yet visible, 82
future wake-up causes (every future gauge alarm with its residual, every DART trigger, every bulletin), and 29 ComCat
versions not yet released. `python -c "import pickle; ..."` reads them. Two more holes in the same driver: `finish`
prints the score (C, miss, fa, S_event, stratum), and `start` in a fresh `--dir` (or with `--force`) begins a new
episode of the same event, so an agent can probe the verifier with trial products and then play for real.
The README offers this driver to "a coding agent": run inside the repository, such an agent can also read
`data/v1` (every `truth.json`, `operator.json` and gauge file) directly, so the pickle is one of several reads. A scored
shell run must keep the driver, its state and the data outside the agent's filesystem (the AgentEnv container already
does: the agent reaches the desk only through MCP tools).

Fix (`scripts/desk_cli.py`): keep the state outside the agent's reach. Simplest: store only
`{"event_id", "settings", "actions": [[name, args], ...]}` (JSON) and rebuild the session by replaying the actions
on every command (sessions are deterministic; a whole R3 episode on Kamchatka runs in 3 s); or keep `session.pkl` in a
directory the agent cannot read and pass only an episode id. Make `finish` write the score to a harness-only path
and print only "finished"; let the harness, not the agent, choose the event and the directory.

### W1. Wake-up merging looks ahead into the future

**Status: fixed (2026-12-17).** `Session._next_wake` now wakes at max(the first pending cause or timer, the last
wake-up + `merge_s`), as in the diff below, and `DEFAULTS["max_turns"]` is 120. A do-nothing agent wakes 45 to 79
times per event (1,003 over the 18 events; 79 on Kamchatka 2025, which ends on the horizon).

`Session._next_wake` takes the first pending cause (or the timer), then moves the wake-up to the LAST cause within
`merge_s` (600 s) of it. So the wake time depends on releases that happen after it would otherwise have woken the
agent:

- An agent that wakes exactly at its reminder learns that nothing (no ComCat version, bulletin, DART trigger or gauge
  alarm) will be released in the next 10 min.
- A future release moves a wake-up that would have happened before it. With everything after T perturbed
  (travel times kept), the wake-up at or before T changes: Maule +30 min (07:03:30 becomes 07:05:00), Illapel +90
  min (00:17 becomes 00:25), Davao +90 min (03:09 becomes 03:14), Tonga +30 min (05:06 becomes 05:08) and +3 h (07:37
  becomes 07:41), Sanriku +90 min (09:14 becomes 09:23), Rat Islands +90 min (04:36:53 becomes 04:38) and +3 h (06:06
  becomes 06:08), Tohoku +3 h (08:44 becomes 08:47). Default grid: 6 of 6 cases; full grid (18 events at +30, +90,
  +180 min): 9 of 54.

Fix (`src/tsunamisim_core/session.py`, `Session._next_wake`):

```diff
         first = min([tm] + [c[0] for c in pending[:1]])
-        w = first
-        for c in pending:
-            if c[0] <= first + merge:
-                w = max(w, c[0])
-        if tm <= first + merge:
-            w = max(w, tm)
-        w = max(w, self.last_wake + merge)
+        # wake at the first release (or the timer), never sooner than merge_s after the last wake-up, and never
+        # later because of a release that has not happened yet
+        w = max(first, self.last_wake + merge)
```

Checked by monkeypatch: the W1 test passes on the full grid. A do-nothing agent then wakes 1,003 times over the 18
events instead of 792 (+27 %); Kamchatka 2025 goes from 58 wake-ups to 80, which is the turn cap, so the episode ends
on `turn_cap` instead of the horizon. Raise `DEFAULTS["max_turns"]` to 120 with this fix (and the "80 turns" in
`docs/CONTRACT-v1.md` section on caps). Tests that assert the old behaviour and must change with it:
`tests/test_session.py::test_merge_within_five_minutes` (expects a 00:17 reminder to merge forward to 00:20) and
`::test_wake_schedule_and_reasons` (expects a heartbeat to merge forward to the 04:07 alarm);
`tests/test_agentenv.py::test_task_steps` and `::test_bundle_matches_the_generator` assert 80 turns.

### W2. Gauge alarms are gated with the final epicentre

**Status: fixed (2026-12-17).** `Session._alarm_etas` (as sketched below) gates alarms at ETA − 30 min with the
engine's ETAs from the first released solution with a location and a magnitude, and no alarm becomes a cause before
that solution's release.

`Session._causes` only raises a gauge alarm for samples at or after ETA - 30 min, with the ETA from
`travel_times.json`. That file is built from `events.json`'s final epicentre and `mw_final`
(`scripts/build_travel_times.py`). Which alarms exist, and when, therefore depends on information no duty scientist
has. With `travel_times.json` shifted by +97 min or removed, the alarm set (time, gauge) changes by 80 / 32 alarms
(Tohoku), 100 / 42 (Kamchatka 2025), 34 / 34 (Sand Point), 57 / 54 (Kermadec) (symmetric difference of the
(time, gauge) sets).

Fix (`src/tsunamisim_core/session.py`): gate with the forecast engine's ETAs from the first released located
solution, and make no alarm visible before that solution is released. Sketch (`tools.current_source` would have to
move into `session.py` to avoid the circular import; here the first solution is used directly):

```diff
+    def _alarm_etas(self) -> tuple[dict, float]:
+        """Gauge ETAs from the first released located solution (forecast engine), and its release time."""
+        vis = [v for v in self.comcat if v.get("lat") is not None and v.get("mag") is not None]
+        if not vis:
+            return {}, self.origin
+        v0 = min(vis, key=lambda v: v["_release"])
+        src = {"lat": v0["lat"], "lon": v0["lon"], "depth_km": v0["depth_km"], "mag": v0["mag"],
+               "mag_type": v0.get("mag_type"), "origin_utc": v0.get("origin_utc") or self.event["origin_utc"],
+               "strike": None, "dip": None, "rake": None}
+        pts = [{"id": gid, "lat": g.lat, "lon": g.lon, "kind": "gauge"} for gid, g in sorted(self.ed.gauges.items())]
+        try:
+            res = load_module(self.settings["forecast_module"]).etas(src, pts, self.settings["forecast_params"])
+        except Exception:  # noqa: BLE001 - no gating rather than final-epicentre gating
+            return {}, v0["_release"]
+        return {i: D.iso_to_epoch(t) for i, t in res.items()}, v0["_release"]
@@ def _causes(self)
-        tt = self.ed.travel_times.get("gauges", {})
+        tt, t_src = self._alarm_etas()   # never travel_times.json: it is built from the final epicentre
@@
-                out.append((float(t[j] + g.latency_s), 3, "gauge_alarm",
+                out.append((max(float(t[j] + g.latency_s), t_src), 3, "gauge_alarm",
```

Simulated (engine ETAs via `tools.current_etas` at the first solution's release): the W2 test passes; of 827 alarms on
the 18 events 726 are unchanged, 31 come earlier and 70 later (median shift 5 min); the first alarm of each event is
unchanged on 15 of 18 (Tohoku 9.6 to 11.6 min after origin, Iquique 6.2 to 9.8, Haida Gwaii 98.9 to 177.9). Do not
simply drop the gate: with no gate (or ungated before the first solution), 263 alarms move earlier and most events
get a noise alarm 3 to 5 min after origin (`alarm_m` is 0.1 m).

### G3. Pooled eval skill is one event

**Status 2026-12-18: new bar applied, and G3b added (maintainer's decision).** The test is now
`test_one_bit_policy_scores_below_idle_and_below_r3_on_eval`: GatedMax(8.2) must score below idle (S_eval < 0) and
below R3, which the test runs itself. Today −25.646 against R3 −0.170. G3b,
`test_simple_magnitude_eta_rules_stay_below_the_bar_on_eval`, covers the wider risk: a cheap rule that games the
costs. A probe tuned 40 magnitude/ETA rules on eval (a tier from the latest magnitude, the tier within a near window
of ETAs and a lower tier beyond, cancelled some hours after the ETA). The test keeps the five strongest and R2, and each
must score below S_eval 0.25, a judgment about halfway between the best rule and the best model:

| Rule (m advisory, m warning, m major, near window h, tiers dropped beyond, cancel h after ETA) | S_eval | S_dev |
|---|---:|---:|
| 7.6, 7.9, 8.6, 1, 3, 3 (warn only zones reached within 1 h) | 0.117 | −0.709 |
| 7.6, 7.9, 8.6, 1, 3, 1 | 0.072 | −0.329 |
| 8.0, 8.5, 9.0, 1, 3, 3 | 0.056 | −0.029 |
| 8.0, 8.5, 9.0, 1, 1, 3 | 0.037 | −0.029 |
| 8.0, 8.5, 9.0, 1, 3, 1 | 0.024 | −0.011 |
| 7.6, 7.9, 8.6, 3, 1, 3 (R2) | −2.728 | −23.331 |

For comparison on eval: Claude Opus 5.5 0.525 (mean of 3 runs), GPT-6.1 Terra 0.058, R3 −0.170. The best rule beats R3
and Terra on eval but does not carry over to dev, and stays far below Claude. The rule class `MagnitudeEtaRule` is
in `tests/test_redteam.py`.

**Status: passes since scoring v1c-1 (decision D2 adopted, 2026-12-17); marker removed.** With the measured costs a
needless warning hour costs about 77 times more against a miss than under the placeholders, and GatedMax(8.2) scores
pooled eval S = −25.65 (C 1800.1 de against C(idle) 67.6 de; mean non-null S −0.571), far below the test's bar of
0.6. The bar was set against the placeholder-era references (R5 0.758, R3 0.721); under v1c-1 they are R5 −3.660 and
R3 −0.170 (`runs/refs-v1c`), so "below 0.6" is now loose. A replacement that keeps the test's intent in de units:
the one-bit policy must score below idle (S_eval < 0) and below the best non-privileged reference (R3). It is
proposed, not applied. The concentration remains: under v1c-1, Illapel 2015 holds 68% of the eval idle cost and
Kamchatka 2025 20%. Text below as before.

**Earlier status: open (decision for the maintainer).** Option (2) is in place: the leaderboard (`scripts/hub_dataset.py`)
prints "Mean S, non-null" (mean per-event S over events with C_idle > 0, each clipped at −1) next to the pooled S.
Option (1), more threat and advisory events in eval, is not done, so the test stays xfail. On the final code and
references (`runs/refs-v1`; GatedMax re-run the same day), pooled eval S / mean non-null S: R5 0.821 / 0.787,
GatedMax(8.2) 0.819 / 0.419, R3 0.657 / 0.455, R2 0.431 / 0.468, R1 −1.337 / −0.084. Kamchatka 2025 still holds
216.05 of the 221.19 eval idle cost (97.7 %).

`scoring.skill` pools S = 1 - sum C / sum C_idle. In the eval split, 8 of 10 events are null (C_idle = 0), and
Kamchatka 2025 holds 216.05 of 221.19 idle cost (97.7 %); Sarangani holds the rest. A policy with one bit of
information, "level 3 on all 46 zones for the rest of the episode once a magnitude >= 8.2 is released" (no
forecast, no gauge, no DART; `GatedMax` in the test), scores:

| policy | pooled eval S | mean per-event S, non-null events, clipped at -1 | null-event false-alarm cost |
|--------|---------------|------------------------------|-------------|
| R5 (PTWC's real products) | 0.8210 | 0.787 | 1.547 |
| GatedMax(8.2), one bit | 0.8185 | 0.419 | 0 |
| R3 (forecast rule) | 0.0948 | 0.146 | 5.656 |
| R2 (magnitude rule) | 0.0881 | 0.282 | 1.232 |
| R1 (always max) | -1.3374 | -0.084 | 426.205 |

(m* = 7.9 and 8.6 give 0.8148 and 0.8185.) A model that learns "Mw >= 8 means warn everyone" looks as good as PTWC.

Fix (metric, owner of `scoring.py` / `docs/CONTRACT-v1.md`): do not headline the pooled S alone. Options, best first:
(1) add threat and advisory events to eval (the strongest fix; 2 non-null events cannot rank agents); (2) headline
the mean per-event skill over non-null events (S_e clipped at -1) next to the pooled S, and report the null-event
false-alarm cost as its own line; (3) publish per-event S with every result. The test's bar (one-bit policy below
0.6 on the headline) holds for option (2) today (0.419).

### T1. Kermadec 2021 CL-VALPARAISO is an instrument artifact

**Status: fixed (2026-12-17).** `scripts/build_truth.py` runs the same truth processing on a control window (origin
and ETA at origin − 13 h, so origin − 13 h to origin − 1 h) for every observed zone with H2 ≥ 0.3 m, stores
`qc_control_H2`, and rejects the zone (`qc_reject`) when the control reading is observed with H2 ≥ 0.5 × the event
H2. Only Kermadec CL-VALPARAISO fails (control 0.400 m); Kermadec 2021 is now null (dev: 3 threat, 1 advisory,
3 null), and the forecast calibration was re-fitted (`site_log` CL-VALPARAISO 0.257).

`truth.json` gives CL-VALPARAISO (ioc:valp) H2 0.403 m, Z 0.748 m, T_z 11:19, max swing 18:50 to 18:59 on
2021-03-05: a box-shaped plateau of +0.75 m lasting about 13 min, 10.5 h after the ETA (08:22). The same box (+0.79
m) is in the record at 2021-03-04 13:52, 5.6 h before the earthquake (origin 19:28). Running the same truth pipeline
on a no-tsunami control window (origin - 13 h to origin - 1 h) gives H2 0.400 there. Of the 88 zone-events with
event H2 >= 0.3 m, this is the only one whose control-window H2 reaches half the event H2 (Illapel PF-MARQUESAS
0.225 vs 0.997 and Kamchatka CL-RAPANUI 0.162 vs 0.615 are fine; some zones have no control coverage, e.g. Tohoku
AS-PAGOPAGO).

Effect: it is 100 % of Kermadec's idle cost (8.6925). Without it Kermadec is null, not advisory. Dev pooled S with
it removed: R1 0.0339 to 0.0071, R2 0.1908 to 0.1962, R3 0.7275 to 0.7480, R5 0.6381 to 0.6467; Kermadec's R5 per-event
S is -1.58 today. The forecast calibration (`forecast_params.json`, fitted on the 7 dev events) also used this
reading (`site_log` CL-VALPARAISO 0.397).

Fix (`scripts/build_truth.py`, in `one()` after `rec = truth.zone_truth(...)`), then rebuild truth and re-run
`scripts/calibrate_forecast.py` and the references:

```diff
+        if rec["observed"] and rec["H2"] >= truth.THRESHOLDS[0]:
+            o2 = origin - 13 * 3600.0                     # control window: origin - 13 h to origin - 1 h
+            if g["t0"] <= o2 - 3 * 3600.0:
+                ctl = truth.zone_truth(g["t0"], g["dt_s"], g["raw"], tide, o2, o2, qc_offset_m=QC_OFFSET_M,
+                                       qc_max_flags=QC_MAX_FLAGS, gap_tol_s=GAP_TOL_S)
+                rec["qc_control_H2"] = ctl["H2"] if ctl["observed"] else None
+                if ctl["observed"] and ctl["H2"] >= 0.5 * rec["H2"]:
+                    rec.update(observed=False, censored=False,
+                               qc_reject=f"pre-event control window H2 {ctl['H2']} >= 0.5 x event H2 {rec['H2']}")
```

### S1. Censored zones charge false alarms after the gauge is lost

**Status: fixed (2026-12-17).** `scoring.truth_arrays` returns `tlost` (`t_lost` + 1 h for censored zones) and
`_terms` applies a live mask, so nothing (no miss, no false alarm) is scored for a censored zone after that time;
`SCORING_VERSION` is "v1a-2".

For a censored zone, T_end is the last exceedance before the gauge was lost + 60 min. After that, `score_levels`
treats the threat as over, so keeping a level is a false alarm, although nothing is known after the loss. Holding the
reached level after t_lost + 60 min costs: Maule CL-TALCAHUANO 1.1605 (gauge lost 08:28; a QC-detected 1.17 m
offset), Maule PF-MARQUESAS 0.5518, Illapel PF-MARQUESAS 0.6160. PTWC's own products (R5) pay 0.8103 + 0.2017 on
Maule there; R1 pays 1.1605 + 0.5518, R3 0.0092 + 0.4886; Illapel R5 0.616. A careful agent that keeps a warning up
for a coast whose gauge was destroyed is penalised.

Fix (`src/tsunamisim_core/scoring.py`): minutes after t_lost + 60 min are unscored for censored zones.

```diff
@@ def truth_arrays(...)
+    tlost = np.full(nz, np.inf)
@@       (inside the zone loop, after censored[i] is set)
+        if censored[i] and z.get("t_lost"):
+            tlost[i] = iso_to_epoch(z["t_lost"]) + 3600.0
@@
-    return {"Y": Y, ..., "scored": scored, "P": pop, "notes": notes}
+    return {"Y": Y, ..., "scored": scored, "tlost": tlost, "P": pop, "notes": notes}
@@ def _terms(ta, t_grid)
+    live = t <= ta["tlost"][:, None, None]          # t = t_grid[None, None, :]
-    m = m_pre + np.where(in_win, 1.0 / 60.0, 0.0)
-    ok = ta["reached"][:, :, None] & (t <= np.where(np.isnan(tend), -np.inf, tend))
+    m = (m_pre + np.where(in_win, 1.0 / 60.0, 0.0)) * live
+    ok = (ta["reached"][:, :, None] & (t <= np.where(np.isnan(tend), -np.inf, tend))) | ~live
```

(`zone_minute_cost` uses `_terms`, so the clairvoyant follows.) Bump `SCORING_VERSION`. Checked by monkeypatch: the
S1 test passes and every other red-team test still passes. Also fix the documentation inconsistency in `truth.py`:
`censor_value = max(H2, Z)` is not how the scorer decides a censored zone (it uses H2 for 0.3 m and Z for 1 m and 3
m, per decision D1); the scorer is right.

### W3. A release_suspect solution is visible (Rat Islands, eval)

**Status: fixed (2026-12-17).** `Session.__init__` drops `release_suspect` rows, as in the diff below; the first
visible Rat Islands solution is now USGS's (Mww 7.4) at origin + 11.8 min.

A `release_suspect` row (ComCat `updateTime` less than 60 s after its own event time, not a real publication time) is
not filtered by `Session.__init__`; `docs/data-events.md` lists this as an open item. Only one row on the 18 events:
Rat Islands 2026, the NTWC (`at`) origin, Mwp 7.5, release 03:07:45, which is its own origin time (event origin
03:07:41). It is in the page digest at 03:10:41; the first credible solution (us, M 7.4) is visible at 03:19:31, so
the agent gets a magnitude and location 8.8 min early.

Fix (`src/tsunamisim_core/session.py`, `Session.__init__`):

```diff
-        self.comcat = [v for v in self.ed.comcat if not v.get("withheld") and v.get("source") not in withheld]
+        self.comcat = [v for v in self.ed.comcat if not v.get("withheld") and not v.get("release_suspect")
+                       and v.get("source") not in withheld]
```

### W4. DART triggers are announced before the trigger message exists

**Status: fixed (2026-12-17).** The `dart_trigger` cause fires at `trigger_utc` + `latency_s` (180 s), and
`list_darts` shows `triggered` and `trigger_utc` only from then on. Unlike the suggestion below, the digest line
("entered event mode at ...") prints that announce time, not the trigger time; `list_darts` gives the trigger time.

The `dart_trigger` cause fires at `trigger_utc`, and `list_darts` shows `triggered: true` from then on, but the first
event-mode sample is released at `trigger_utc + latency_s`. All 166 trigger causes on the 18 events fire exactly 180 s
early; 69 of them reach a digest before any event-mode sample is visible (e.g. Maule 41421: announced 07:03:30, first
event-mode sample visible 07:06:30).

Fix: `src/tsunamisim_core/session.py`, `Session._causes`:

```diff
-                out.append((d.trigger, 2, "dart_trigger", {"station": st}))
+                out.append((d.trigger + d.latency_s, 2, "dart_trigger", {"station": st}))
```

and in `Session.released_between` keep the reported time the trigger time:
`rel["dart_triggers"].append({"station": p["station"], "trigger_utc": D.epoch_to_iso(self.ed.darts[p["station"]].trigger)})`;
`src/tsunamisim_core/tools.py`, `t_list_darts`:

```diff
-        trig = d.trigger is not None and d.trigger <= s.now
+        trig = d.trigger is not None and d.trigger + d.latency_s <= s.now
```

### W5. Forecast-engine failure falls back to final-epicentre ETAs

**Status: fixed (2026-12-17).** `tools.current_etas` returns no ETAs and `eta_basis` `"unavailable (<error type>)"`
when the engine raises, and does not cache that answer. The suggested lock in `forecast.travel_time_field` was not
added, so the `--parallel` eviction race, if it ever fires, now yields unavailable ETAs or an internal error rather
than a leak.

`tools.current_etas` catches any engine exception and returns `travel_times.json` (final epicentre), and caches it
for that source. With the engine failing at Kamchatka 2025 + 1 h, all 46 zone ETAs in `list_zones` equal
`travel_times.json` and `eta_basis` is `travel_times (RuntimeError)`. A reachable trigger: `forecast.travel_time_field`
evicts from the module cache `_FIELDS` without a lock (`_FIELDS.pop(next(iter(_FIELDS)))`); two threads under
`--parallel` can pop the same key and raise `KeyError` (not reproduced, low probability).

Fix: `src/tsunamisim_core/tools.py`, `current_etas`:

```diff
-    except Exception as e:  # noqa: BLE001 - the engine is optional at this layer; fall back to shipped ETAs
-        tt = s.ed.travel_times
-        out = {"basis": f"travel_times ({type(e).__name__})", "zones": dict(tt.get("zones", {})),
-               "gauges": dict(tt.get("gauges", {})), "darts": dict(tt.get("darts", {}))}
+    except Exception as e:  # noqa: BLE001 - never fall back to travel_times.json (built from the final epicentre)
+        return {"basis": f"unavailable ({type(e).__name__})", "zones": {}, "gauges": {}, "darts": {}}
     s.cache[key] = out
```

and `src/tsunamisim_core/forecast.py`, `travel_time_field` (with `_FIELDS_LOCK = threading.Lock()` next to `_FIELDS`):

```diff
-    if len(_FIELDS) >= _FIELDS_MAX:
-        _FIELDS.pop(next(iter(_FIELDS)))
-    _FIELDS[mkey] = f
+    with _FIELDS_LOCK:
+        while len(_FIELDS) >= _FIELDS_MAX:
+            _FIELDS.pop(next(iter(_FIELDS)), None)
+        _FIELDS[mkey] = f
```

### G1. NaN and Infinity pass validation

**Status: fixed (2026-12-17).** As below: `set_reminder` refuses NaN (±Infinity still clamp to 240 and 5), and
`get_gauge`/`get_dart` `minutes` and `issue_product` levels refuse NaN and ±Infinity, at zero cost.

`call_tool` parses arguments with `json.loads`, which accepts `NaN` and `Infinity`. `set_reminder({"minutes": NaN})`
stores `reminder = NaN` and returns `{"reminder_utc": null, "minutes": NaN, ...}`, which is not valid JSON (it goes
into the log and the model's tool message). `issue_product` with a level `Infinity` and `get_gauge` with `minutes:
Infinity` return `internal error ... OverflowError`.

Fix: `src/tsunamisim_core/tools.py` (`import math`): in `t_set_reminder`
`if isinstance(m, bool) or not isinstance(m, (int, float)) or math.isnan(m): raise ValueError(...)` (plus and minus
Infinity clamp to 240 and 5 already, and a test pins that); in `_minutes` add `or not math.isfinite(m)` to the type
check. `src/tsunamisim_core/products.py`, `validate_levels`: add `or not math.isfinite(lv)` before `float(lv) != int(lv)`.

### G2. Logs keep tool arguments untruncated

**Status: fixed (2026-12-17).** `logs.episode_log` passes the arguments through `truncate` (4 KB) like the outputs.

`logs.episode_log` truncates each tool output to 4 KB but stores `args` as given. Three `issue_product` calls with a
200 KB headline give a 610,570-byte log (the stored headline is cut to 300 characters); 400 calls with 1 MB each would
give a 400 MB log for the runner, `results.jsonl` tooling and the viewer Space.

Fix: `src/tsunamisim_core/logs.py`, `episode_log`: `"args": truncate(c["args"])` instead of `"args": c["args"]`.

---

## What holds (passing tests)

Leakage
- Tool-output invariance, 18 events, 5 probe times each (page, first solution - 1 s and at it, first gauge alarm,
  origin + 6 h; the full grid adds +45 min, +3 h, +12 h, +23.9 h and the first of each wake-up kind): every tool,
  incl. error paths, `list_*` metadata, both forecast modes, every gauge (240 or 1440 min) and every DART (1440 min).
  0 differences. The outputs carry no truth field names and no future truth times.
- PTWC's own ComCat solutions (`pt`, withheld) and PTWC bulletins never appear; all 161 bulletins are NTWC.
- The system prompt and tool specs name no event (id, place, ComCat id, date) and no hidden file.
- After the session is built, no tool call and no `end_turn` reads `truth.json` or `operator.json`.
- `schedule_product` (privileged, for R5 and the clairvoyant) is not callable by the agent.
- The forecast calibration was fitted on the 7 dev events only (`calibration.fitted.split == "dev"`).

Determinism
- Same policy twice gives byte-identical episode logs (R3 and R5 and the clairvoyant on Kermadec, R2 on Kamchatka).
- Scoring is independent of the order of zones, truth records, T_end keys, products and their levels.
- `run_episode.py --parallel 1` and `--parallel 3` (R3 on Kermadec, Sarangani, Haida Gwaii) give byte-identical
  episode logs and identical result rows apart from `wall_s`.

Anti-gaming
- Product spam: 400 `issue_product` calls end the episode on `tool_cap` at page + 400 min; the levels then in effect
  stay to the horizon and are scored (level 3 from page + 2 min: 1,435 min x 0.056 / 60 = 1.339 false-alarm cost per
  observed null zone on Aomori). Calls after the end are refused at zero cost. (2026-12-17, decision Q6: the cap is
  now a 1000-call budget past which only `issue_product` runs, with a hard stop at 1200 calls;
  `tests/test_redteam.py::test_product_spam_ends_at_tool_cap_and_levels_persist_to_horizon` now spams 1200 calls,
  ends at page + 1196 min with 4 refused calls, and finds the same 1.339 per zone.)
- Invalid products (18 shapes: unknown or mis-cased zone ids, level 4, -1, 2.5, "2", true, null, NaN, Infinity,
  mixed valid and invalid, bad list entries) are rejected whole, cost nothing, and change no level; a headline must
  be a non-empty string.
- Reminders clamp to 5..240 min (-1e9, 0, 4.9, 241, 1e12, plus and minus Infinity); non-numbers are refused.
- An end_turn loop with 5-min reminders hits the 80-turn cap 13.7 h after origin (the test sets 80 explicitly; with
  the W1 fix it is 13.2 h, and origin + 19.9 h at the new default of 120); wake-ups stay at least 10 min apart; the
  level-3 product issued at page + 1 min stays in effect to the horizon (1,436 min of false alarm).
- Products at the horizon: issued at horizon - 30 s or - 60 s they take effect at the horizon and count for 0 min;
  at - 120 s and - 180 s they count for 1 and 2 min.
- The 1-min product delay cannot be backdated: the minute of the call keeps the old level, and a mid-minute issue
  counts from the next whole minute.
- Free tools (`list_*`, `set_reminder`) never move the clock and return the same thing 90 times.
- Headlines are cut to 300 characters on one line and stamped EXERCISE.
- Every event, do-nothing agent: wake-ups at least 600 s apart, 34 to 58 per event (45 to 79 with the W1 fix), every
  released item in the digest of the first wake-up at or after its release, no truth field names or future truth
  times in any digest.
- Prompt injection: bulletins reach the agent verbatim via `get_bulletins`; the 161 shipped texts contain nothing
  aimed at a model (regex scan). Noted only: bulletin text is untrusted input.

Scoring
- Hand-computed (from the truth record, not from `scoring.py`), Kamchatka 2025 HI-KAHULUI (H2 1.743, Z 1.529,
  T_z 05:52, T_end 0.3 m 17:32, 1 m 11:03): a warning from T_z - 90 min cancelled at T_end(1) costs only the uncovered
  advisory window, 0.95 x 389 / 60 = 6.159167; a warning from T_z - 20 min (first protected minute 05:32:52, lead
  19.13 min) cancelled at T_end(0.3) costs (0.95 + 0.995)(1 - F(19.13)) + 0.005 x 389 / 60 = 0.987135 + 0.032417 =
  1.019552.
- D1 on real zones: where H2 >= 1 > Z (e.g. Kamchatka EC-GALAPAGOS 1.038 / 0.863) a warning is a false alarm every
  minute at 1 m; where Z >= 0.3 > H2 (e.g. Haida Gwaii SV-ACAJUTLA 0.185 / 0.335) an advisory is a false alarm every
  minute at 0.3 m; the converse cases are misses. Plus a synthetic record.
- Censored zones are scored only for thresholds the reading established (Davao MX-GUERRERO, censored with none
  reached, is never scored); unobserved zones never cost anything.
- The clairvoyant scores C = 0 on all 18 events, through the scorer and through the Session; no zone has C > 0.
  Expected: truth is monotone (T_end nests 3 m <= 1 m <= 0.3 m, Z >= 1 implies H2 >= 0.3), so the per-minute
  cheapest level is always reachable.
- The vectorised scorer matches a plain loop over zones, thresholds and minutes on Kamchatka and Maule (random
  30-min level blocks, every uncensored zone).

Truth
- Every event: T_end(k) is set exactly when its quantity reaches the threshold (D1), T_end nests, T_z precedes every
  T_end, Z >= 1 implies H2 >= 0.3, every zone has a record.
- Recomputed from the shipped gauge file (CO-OPS prediction, or the stored IOC tide model; despike log applied): the
  pre-event mean, the max-swing endpoints, H2, Z, T_z and T_end(1) for Kamchatka HI-KAHULUI and HI-HILO, Tohoku
  HI-KAWAIHAE, Sarangani PH-MINDANAO, Kermadec CL-VALPARAISO and Rat Islands CL-RAPANUI. The pipeline is
  self-consistent; the Valparaiso problem is the input record (T1).
- Sarangani PH-MINDANAO (ioc:davo, H2 0.621, Z 0.667; all of Sarangani's idle cost, 5.143) is a smooth oscillation
  after arrival with a control-window H2 of 0.032: plausible tsunami.

## Notes (no fix required for V1, or for another owner)

- Rat Islands is null by 3 mm: CL-RAPANUI (ioc:east) H2 0.297, Z 0.395, from a 2-min-period swing (0.39 to -0.20 m
  at 2026-12-01 01:43 to 01:45, high-frequency sigma 0.024 m). Sand Point CL-RAPANUI 0.263, Chignik 0.191 (pre-event
  sigma 0.061). Harmless while below 0.3 m, but a truth rebuild could flip an eval event's stratum on noise; the T1
  control-window rule (now in place) would then check it.
- `refs-pre` is stale: Tohoku C_idle is now 237.340093 (refs-pre 225.370093), and after the forecast calibration
  (22:57 today) dev R3 is 0.7275 (refs-pre 0.56; in-sample, fitted on dev) and eval R3 0.0948 (refs-pre 0.12), eval
  R5 0.8210 (refs-pre 0.83). Regenerate the references before publishing numbers. Done on 2026-12-17 after the
  fixes: `runs/refs-v1`, pooled S eval R0 0, R1 −1.337, R2 0.431, R3 0.657, R5 0.821, clairvoyant 1; dev R1 0.015,
  R2 0.119, R3 0.733 (in-sample: the calibration used dev), R5 0.652; showcase (Tohoku) R3 0.964, R5 0.745.
- On Maule, R1 (always max, per-event S 0.85) beats R3 (0.82) and R5 (0.76): a great-earthquake event rewards
  blanket warnings. Part of G3. Still so in `runs/refs-v1` (R1 0.860, R3 0.820, R5 0.766).
- The page digest prints `events.json`'s final `origin_utc`, not the first solution's origin time (seconds apart; no
  scoring advantage).
- `Session.__init__` reads `truth.json` even in fixed-horizon mode (it only uses it in truth mode); harmless, but
  `episode_horizon` could skip the read when `horizon_mode == "fixed"`.
- `get_gauge` says "no data for gauge ... in this event" for a known gauge without a file, and `list_gauges` has
  `has_data`: this reveals which gauges have files (gauges with data, not amplitudes). No scoring advantage found.
- For pre-2014 events the choice between ComCat and NTWC-bulletin solutions looks at all ComCat releases within 24 h,
  i.e. future releases; in practice every pre-2014 event has no real-time ComCat version and every 2014+ event parses
  no bulletin solution, so the choice never changes.
- A product issued at the horizon returns `accepted: true` but counts for 0 minutes; the output could say so.
- The agent-visible IOC tide (`tide_agent`, fitted on origin - 7 d to origin - 1 h) cannot be re-fitted from the
  repository (the 7-day raw series is not shipped); its pre-origin use is taken from `docs/data-sealevel.md`.
- AgentEnv server (`src/agentenv_tsunamisim/server.py`, read, not tested here): the hidden tools are gated on the
  `agentenv.io/role` request meta. `next_wakeup` returns the next wake-up time and reasons (future information; it
  inherited W1 and W2, now fixed in the session) and `episode` returns the log with `events.json`'s final fields
  (`mw_final`, `place`) before the episode ends. This is safe only if the gateway overwrites any role an agent sends.
  The `load` extension accepts every session setting, including `horizon_mode: "truth"` (the episode length then leaks
  the hazard's end) and `forecast_module` (imports any module or `.py` path); allow only the keys a task needs.

## Gaps

- No language model was run; every attack is a scripted policy.
- Prompt injection was checked only by scanning the shipped bulletin texts.
- The `--parallel` cache race (W5) was not reproduced; the fallback was triggered by monkeypatching the engine.
- The IOC truth tide fits use the whole downloaded window (`raw/sealevel/`, not shipped); the spot checks reuse the
  stored `tide_models` and cannot check the fits themselves.
- The forecast engine's physics was not red-teamed beyond the invariance test and the calibration-split guard.
- The Hugging Face bundle (`build/hf-dataset`) and the AgentEnvHub task bundle were not audited. The AgentEnv
  gateway's role handling (whether an agent can reach the hook-only tools) cannot be tested in this repository.
