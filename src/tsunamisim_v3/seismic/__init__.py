"""The seismic desk's generator synthesis and the oracle's seismic likelihood (V3 M8; docs/v3/seismic.md and
docs/v3/seismic_likelihood.md).

- ``store``: the Green's-function stores (the W-phase store's depth x distance tables of Pyrocko elastic10 traces),
  node lookup, the elastic10 weights and the rotation to Z, N, E.
- ``synth``: a catalogue row's synthetic seismograms at the stations: the sum over its fault patches of each
  patch's response, shifted by its rupture onset on the channel's sample lattice and convolved with the row's rise
  time.
- ``noise``: the per channel-day noise model (an AR fit on the record before the origin), its exact Gaussian
  innovations and the generator's noise draw from it.
- ``lik``: the oracle's seismic likelihood of every catalogue row given the waveforms released by a time, with the
  per-station amplitude and timing errors integrated out exactly.

numpy and scipy only."""
