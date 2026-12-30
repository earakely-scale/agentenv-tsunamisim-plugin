"""The seismic desk's analysis tools.

Each tool is a fixed function of the waveforms released by the time of the call and of the caller's arguments: the
same call on the same data gives the same answer.

The desk's two bands, as released (counts, with each channel's response): the W band at 1 sample/s (LHZ, else a
broadband channel decimated) is the long-period channel; use it below 10 mHz only. The P band at 5 samples/s
(vertical) carries the P wave to about 1 Hz. ``wphase`` reads the W band; ``picker`` and ``mwp`` read the P band.
Amplitudes and times at single stations are often off by tens of percent and some seconds. Each channel records up
to its digitizer's full scale (``full_scale_counts``); a sample at 0.98 of it or more counts as clipped (``clip``).

- ``arrivals``: predicted arrival times from a hypocentre the caller gives, TauP on iasp91 (ObsPy, LGPL-3, as a
  library).
- ``picker``: an STA/LTA trigger with an AIC onset on a released vertical trace (numpy, scipy).
- ``mwp``: the broadband P-wave moment magnitude of Tsuboi et al. (1995) as PTWC computes it (numpy, scipy).
- ``wphase``: the W-phase moment tensor, Geoscience Australia's ga-wphase run as a separate program on a Mineos
  PREM-with-ocean Green's-function database (``wphase_runner.py`` is the separate program's entry point).
- ``clip``: the clipped-sample rule; ``mwp`` and ``wphase`` leave clipped channels out and list them.

``TOOL_DESCRIPTIONS`` holds the text to show for each tool.
"""

TOOL_DESCRIPTIONS = {
    "predicted_arrivals": (
        "predicted_arrivals(lat, lon, depth_km, stations): first-arrival times (seconds after the origin) of P, p, "
        "pP, sP, PcP, PP, S, s, ScS and SS from your hypocentre to each station, with distance and azimuths, on the "
        "iasp91 Earth model. lat, lon and depth_km are required. Amplitudes and times at single stations are often "
        "off by tens of percent and some seconds."),
    "pick_p": (
        "pick_p(station, search_from_utc, search_to_utc, threshold=6): the first P onset in a search window on a "
        "station's P-band vertical "
        "(5 samples/s): an STA/LTA trigger (2 s / 60 s, 0.5-2 Hz) refined by an AIC onset, with its SNR. It reads "
        "only released samples, so a pick does not change as more data arrive. Lower thresholds pick weaker "
        "arrivals and trigger on noise more often (at 4, in about a third of 60 s windows of background noise). "
        "Clipping after the onset does not move the pick."),
    "mwp": (
        "mwp(picks, lat, lon, depth_km): Mwp (Tsuboi et al. 1995) as PTWC computes it: the P-band velocity (counts "
        "divided by the channel's sensitivity), double-integrated from your P onset to S or P + 120 s, per station "
        "with SNR above 5, the network mean and the Whitmore et al. (2002) correction. Distances and the S time come "
        "from your hypocentre. A station with a clipped sample (|counts| at 0.98 of the channel's full_scale_counts "
        "or more) between P - 360 s (the start of its baseline) and the end of its windows is not used; the result "
        "lists the stations left out and why."),
    "wphase": (
        "wphase(lat, lon, depth_km, origin_utc, stations): Geoscience Australia's W-phase inversion (ga-wphase) from "
        "your hypocentre and origin time on the W band's verticals (1 sample/s): Mww, the moment tensor, the "
        "centroid and the channels used. Use the long-period "
        "channel below 10 mHz only. ga-wphase chooses its passband from a preliminary magnitude (1-5 mHz at Mw 8 "
        "and above). Channels clipped (|counts| at 0.98 of full_scale_counts or "
        "more) before the end of their W-phase window (P + 15 s per degree) are not used; the result lists them. "
        "Only stations whose whole W-phase window (P to P + 15 s per degree of distance, from your hypocentre and "
        "origin time) has arrived are inverted; with fewer than 10 the reply says it is too early, how many are "
        "ready and when enough windows close, and runs nothing (10 s). A run takes some seconds of desk time."),
}


def require_obspy():
    """ObsPy (the package's ``seismic`` extra), imported only by the tools that need it."""
    try:
        import obspy
    except ImportError as e:
        raise ImportError("this seismic tool needs ObsPy 1.5: install the package's seismic extra") from e
    return obspy
