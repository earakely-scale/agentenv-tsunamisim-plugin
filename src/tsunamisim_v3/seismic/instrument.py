"""Instrument responses for the seismic desk's records on real noise (docs/v3/seismic_likelihood.md, "Phase 5").

The real noise is in counts through each channel's own response (docs/v3/seismic_tools.md, 5.1), so a synthetic
record is the store's ground displacement passed through that channel's response, plus the channel's counts. A
response comes from the channel's StationXML epoch in the station book (``book.json``: poles, zeros, the overall
sensitivity at its frequency, the input units, the transfer-function type, the dip). From it:

1. **The analog response to ground displacement** (``analog_zpk``): the poles and zeros in rad/s (``LAPLACE
   (HERTZ)`` roots times 2 pi), one more zero at 0 for velocity input (m/s), two for acceleration (m/s**2). Some
   sensors' first stage has more zeros than poles (it is completed by later stages); then poles at
   -2 pi ``AUX_POLE_X`` fs, far above the band, make it proper. The gain sets the modulus of the response to the
   stated input at the sensitivity frequency to the sensitivity (counts per m/s there); its sign is the channel's
   polarity (+1 for dip -90, the sensor positive up as the store's Z is; -1 for dip +90).
2. **The digital filter** (``digital_sos``): the bilinear transform at the band's rate, as second-order sections,
   run causally from a zero initial state (``apply``, ``scipy.signal.sosfilt``). It is linear and time-invariant,
   so it commutes with the synthesis's integer shifts, sums and the rise-time filter: filtering each unit source's
   response once gives every row's synthetic filtered, and a response that is exactly zero before its window stays
   exactly zero there.

The generator and the oracle read the same filtered responses, so the oracle stays exact whatever the filter's
fidelity to the real instrument. The fidelity: the bilinear transform puts the analog response at
f_a = (fs / pi) tan(pi f / fs) at f; f_a / f - 1 is 3.3e-4 at 10 mHz and 1 sample/s (the W band; the response
moves by at most 1e-3 there, near a 120 s sensor's corner) and 0.036 at 0.5 Hz and 0.156 at 1 Hz at 5 samples/s
(the P band, store v1's upper edge): a sensor flat in velocity there reads the displacement that much too strongly
(the warp of the displacement-to-velocity factor). The later stages (the digitiser's FIR filters) are left out:
they are flat to well above the bands' edges.
``key`` names a response with the rate it is used at; the filtered responses are cached under it.

numpy and scipy only."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

import numpy as np
from scipy.signal import bilinear_zpk, sosfilt, sosfreqz, zpk2sos

INSTRUMENT_VERSION = "seis-instr-1"
AUX_POLE_X = 10.0                  # an improper first stage gets poles at -2 pi AUX_POLE_X fs (rad/s)
INPUT_ZEROS = {"m": 0, "m/s": 1, "m/s**2": 2}
TRANSFERS = {"LAPLACE (RADIANS/SECOND)": 1.0, "LAPLACE (HERTZ)": 2.0 * math.pi}


@dataclass(frozen=True)
class Response:
    """One channel epoch's response as the book states it (roots as given, in the transfer's units)."""
    poles: tuple
    zeros: tuple
    sensitivity: float
    sensitivity_freq: float
    input_units: str
    transfer: str
    polarity: float = 1.0

    @classmethod
    def from_epoch(cls, e: dict) -> Response:
        units = str(e["input_units"]).lower()
        if units not in INPUT_ZEROS:
            raise ValueError(f"instrument: input units {e['input_units']!r} not handled")
        if e["transfer"] not in TRANSFERS:
            raise ValueError(f"instrument: transfer {e['transfer']!r} not handled")
        dip = float(e.get("dip", -90.0))
        if abs(abs(dip) - 90.0) > 1.0:
            raise ValueError(f"instrument: dip {dip} is not vertical")
        return cls(poles=tuple((float(a), float(b)) for a, b in e["poles"]),
                   zeros=tuple((float(a), float(b)) for a, b in e["zeros"]),
                   sensitivity=float(e["sensitivity"]), sensitivity_freq=float(e["sensitivity_freq"]),
                   input_units=units, transfer=str(e["transfer"]), polarity=1.0 if dip < 0 else -1.0)

    @classmethod
    def from_json(cls, d: dict) -> Response:
        """The inverse of ``to_json`` (extra keys, such as a stored rate, are ignored)."""
        return cls(poles=tuple((float(a), float(b)) for a, b in d["poles"]),
                   zeros=tuple((float(a), float(b)) for a, b in d["zeros"]), sensitivity=float(d["sensitivity"]),
                   sensitivity_freq=float(d["sensitivity_freq"]), input_units=str(d["input_units"]),
                   transfer=str(d["transfer"]), polarity=float(d["polarity"]))

    def to_json(self) -> dict:
        return {"poles": [list(p) for p in self.poles], "zeros": [list(z) for z in self.zeros],
                "sensitivity": self.sensitivity, "sensitivity_freq": self.sensitivity_freq,
                "input_units": self.input_units, "transfer": self.transfer, "polarity": self.polarity}


def key(resp: Response, fs: float) -> str:
    """A name for the response used at rate fs: SHA-256 (first 16 hex) of its canonical JSON with the rate and
    ``INSTRUMENT_VERSION``. Equal responses get equal keys whatever epoch or station they come from."""
    doc = json.dumps({"v": INSTRUMENT_VERSION, "fs": float(fs), **resp.to_json()}, sort_keys=True,
                     separators=(",", ":"))
    return hashlib.sha256(doc.encode()).hexdigest()[:16]


def _roots(pairs, scale: float) -> np.ndarray:
    return np.array([complex(a, b) for a, b in pairs], np.complex128) * scale


def analog_zpk(resp: Response, fs: float) -> tuple[np.ndarray, np.ndarray, float]:
    """(zeros, poles, gain) of the analog response from ground displacement (m) to counts, roots in rad/s."""
    sc = TRANSFERS[resp.transfer]
    z = np.concatenate([_roots(resp.zeros, sc), np.zeros(INPUT_ZEROS[resp.input_units], np.complex128)])
    p = _roots(resp.poles, sc)
    if z.size > p.size:
        p = np.concatenate([p, np.full(z.size - p.size, -2.0 * math.pi * AUX_POLE_X * fs, np.complex128)])
    w = 2.0 * math.pi * resp.sensitivity_freq
    s = 1j * w
    h = np.prod(s - z) / np.prod(s - p)
    k = resp.sensitivity * w ** INPUT_ZEROS[resp.input_units] / abs(h)
    return z, p, float(resp.polarity * k)


def analog_response(resp: Response, fs: float, f: np.ndarray) -> np.ndarray:
    """The analog displacement response (counts per m) at frequencies f (Hz)."""
    z, p, k = analog_zpk(resp, fs)
    s = 1j * 2.0 * math.pi * np.atleast_1d(np.asarray(f, np.float64))[:, None]
    return k * np.prod(s - z[None, :], axis=1) / np.prod(s - p[None, :], axis=1)


def digital_sos(resp: Response, fs: float) -> np.ndarray:
    """The bilinear transform of ``analog_zpk`` at rate fs, as second-order sections."""
    z, p, k = analog_zpk(resp, fs)
    zd, pd, kd = bilinear_zpk(z, p, k, fs)
    return zpk2sos(zd, pd, kd)


def digital_response(sos: np.ndarray, fs: float, f: np.ndarray) -> np.ndarray:
    """The digital filter's response at frequencies f (Hz)."""
    return sosfreqz(sos, worN=np.atleast_1d(np.asarray(f, np.float64)), fs=fs)[1]


def apply(sos: np.ndarray, x: np.ndarray, axis: int = -1) -> np.ndarray:
    """The filter run causally along ``axis`` from a zero initial state (float64)."""
    return sosfilt(sos, np.asarray(x, np.float64), axis=axis)


def book_index(epochs: list[dict]) -> dict:
    """{(net, sta, loc, cha): [epochs, by start]} of the book's epochs."""
    out: dict = {}
    for e in epochs:
        out.setdefault((e["net"], e["sta"], e["loc"], e["cha"]), []).append(e)
    for v in out.values():
        v.sort(key=lambda e: e["start"])
    return out


def channel_epoch(index: dict, sid: str, loc: str, cha: str, t: float) -> dict:
    """The epoch of channel sid.loc.cha open at time t (s since 1970; the last that started before t when epochs
    overlap)."""
    net, sta = sid.split(".")
    best = None
    for e in index.get((net, sta, loc, cha), []):
        if e["start"] <= t and (e["end"] is None or t < e["end"]):
            best = e
    if best is None:
        raise KeyError(f"instrument: no epoch of {sid}.{loc}.{cha} at {t}")
    return best
