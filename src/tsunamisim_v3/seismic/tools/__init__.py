"""The seismic desk's analysis tools (V3 M8; docs/v3/seismic_tools.md).

Each tool is a fixed function of the waveforms released by the current virtual time: the same call on the same data
gives the same answer.

- ``arrivals``: predicted arrival times, TauP on iasp91 (ObsPy, LGPL-3, as a library).
- ``picker``: an STA/LTA trigger with an AIC onset on a released vertical trace (numpy, scipy).
- ``mwp``: the broadband P-wave moment magnitude of Tsuboi et al. (1995) as PTWC computes it (numpy, scipy).
- ``wphase``: the W-phase moment tensor, Geoscience Australia's ga-wphase run as a separate program on a Mineos
  PREM-with-ocean Green's-function database (``wphase_runner.py`` is the separate program's entry point).
"""
