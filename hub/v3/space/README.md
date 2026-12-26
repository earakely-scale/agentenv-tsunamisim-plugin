---
title: TsunamiSimEnv
emoji: 🌊
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
license: cc-by-nc-4.0
short_description: Replays of an AI duty scientist at a tsunami warning desk
---

# TsunamiSimEnv · the PTWC desk, replayed

An AgentEnv environment in which the agent plays the duty scientist at the Pacific Tsunami Warning Center (PTWC).
Seismograms, earthquake solutions, DART deep-ocean buoys and tide gauges arrive on a virtual clock, and the agent keeps a threat
level (none, advisory, warning, major warning) in effect for each of {n_zones} coastal zones.

**Most replays here are of simulated events.** The earthquakes and tsunamis of the simulated seasons never happened:
each is drawn from a published prior for one subduction zone. The tsunami is propagated by linear long-wave physics
and added to a real day's gauge and DART records; the shaking is computed for 144 real stations and added to their
real background noise. After the origin the gauge and seismic noise comes from a model fitted to real noise. **The agent playing was not told the event was
simulated**: what it saw passes through a presentation layer that moves dates into 2027-2028 and speaks in console
words, so that its behaviour is not that of a model that knows it is being tested. Each simulated replay shows both
what the logs record and what the agent saw. The real-event replays rebuild real Pacific earthquakes from archived
data on their real clock; there the agent is told it is a replay.

**This Space holds replays only.** Nothing here calls a model or issues anything. TsunamiSimEnv is a research
simulation, not a warning service and not for operational use.

## What you see

- **The map:** each zone coloured by the level the player had in effect; after the wave reached the zone, an outer
  ring in the colour the zone's truth called for. Pale lines are 1-hour travel-time isochrones.
- **The tide gauge:** click a zone. The line is the de-tided water level at its gauge, with the 0.3, 1 and 3 m
  thresholds and the player's level as a shaded band. On simulated events it is the record the agent received
  (tide and noise plus the simulated wave); the truth is the noise-free simulated wave.
- **The seismograms** (simulated events that have them): the stations' records around the P wave or over the first
  hour, with the player's picks. Triangles on the map are the stations.
- **Magnitude against time** (simulated events with seismograms): each estimate the player computed from the
  seismograms and each released solution, at the minute it was available, against the simulated earthquake's own.
- **The oracle's posterior** (simulated events): at the selected zone, the probability of reaching 0.3, 1 and 3 m
  given everything released so far, with the best level (the Bayes action) and the player's level beneath.
- **What the agent saw** (simulated events): each page and console result as the agent received them.
- **The desk log:** every page, request and product in the log's own words, in time order.
- **Every player on this event:** regret R against the Bayes action (simulated events), cost C and its parts, and
  skill S = 1 - C / C(idle).

Open a replay directly with `?event=<id>&player=<tag>&t=<seconds after origin>`.

## Players

{players}

{n_replays} replays over {n_events} events: {events}. The default view is {default}.

## How it is scored

On a simulated event the oracle knows the prior and the physics, so it can compute, at every minute, the posterior
expected cost of each level given everything released by then. A player's **regret** R is the sum over zones and
minutes of its level's expected cost minus the cheapest level's: 0 for the Bayes action, never negative. A season
pools it as rho = sum R(player) / sum R(idle), so 0 is the oracle and 1 is doing nothing. The oracle usually knows
which earthquake it is by about minute 4, because the seismograms come from one Earth model and a finite list of
scenarios; a real centre stays uncertain for longer. The cost itself (in
deaths-equivalent, de) is the same on both tracks: a missed threat costs what the late warning could no longer
protect, and a needless warning hour costs what an evacuation there costs (decision D2). Details are in the
dataset card and in the repository's `docs/CONTRACT-v3.md`.

## Links

- Code, the environment and this viewer: [agentenv-tsunamisim-plugin]({repo}) (Apache-2.0).
- The seasons, the oracle tables, every run and the leaderboard: [the dataset]({dataset}).
- Built on the [AgentEnv Framework](https://www.agentenvframework.com).

## Data and attribution

- Simulated events: TsunamiSimEnv's prior and physics on USGS Slab2 fault geometry (public domain), recorded on real
  days of NOAA CO-OPS (public domain), IOC Sea Level Station Monitoring Facility (UNESCO-IOC / VLIZ,
  doi:10.14284/482, CC BY-NC 4.0) and NOAA NDBC DART (public domain; some stations owned by other agencies) records.
- Seismograms: simulated ground motion on the recorded background noise of the networks IU, II, US, AK, AT and C1
  (CC BY 4.0, through EarthScope), AU (Geoscience Australia, CC BY 4.0), G (GEOSCOPE, CC BY 4.0), GE (GEOFON,
  CC BY 4.0) and NZ (GeoNet, CC BY 3.0 NZ). No seismogram here is a network's record of a real earthquake. Each
  network's citation and DOI are in the dataset card. A network's data are withdrawn if it asks.
- Real events: USGS ComCat (public domain), the gauges and DARTs above, and NWS warning products via the Iowa
  Environmental Mesonet's text archive.
- Bathymetry: NOAA NCEI ETOPO 2022 (public domain, doi:10.25921/fd45-gt74). Coastlines: Natural Earth (public domain).

No agency named here is affiliated with this work or endorses it: not NOAA, the NWS, PTWC, NTWC, NDBC, USGS or
UNESCO-IOC.

## Licence

The replays contain gauge series derived in part from IOC SLSMF data, which are CC BY-NC 4.0, so this Space is
published under CC BY-NC 4.0 (non-commercial). The viewer code is Apache-2.0 in the GitHub repository.
