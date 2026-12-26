"""The seismic desk's analysis tools (V3 M8; docs/v3/seismic_tools.md).

Each tool is a fixed function of the waveforms released by the time of the call: the same call on the same data
gives the same answer.

The desk's two bands, as released (counts, with each channel's response): the W band at 1 sample/s (LHZ, else a
broadband channel decimated) carries the earthquake's signal below about 10 mHz only (low-passed there with a
zero-phase filter, so it is not delayed); above 10 mHz it is the station's recorded noise. The P band at 5 samples/s
(vertical) carries the P wave to about 1 Hz. ``wphase`` reads the W band; ``picker`` and ``mwp`` read the P band.

- ``arrivals``: predicted arrival times, TauP on iasp91 (ObsPy, LGPL-3, as a library).
- ``picker``: an STA/LTA trigger with an AIC onset on a released vertical trace (numpy, scipy).
- ``mwp``: the broadband P-wave moment magnitude of Tsuboi et al. (1995) as PTWC computes it (numpy, scipy).
- ``wphase``: the W-phase moment tensor, Geoscience Australia's ga-wphase run as a separate program on a Mineos
  PREM-with-ocean Green's-function database (``wphase_runner.py`` is the separate program's entry point).
"""


def require_obspy():
    """ObsPy (the package's ``seismic`` extra), imported only by the tools that need it."""
    try:
        import obspy
    except ImportError as e:
        raise ImportError("this seismic tool needs ObsPy: pip install 'agentenv-tsunamisim[seismic]'") from e
    return obspy
