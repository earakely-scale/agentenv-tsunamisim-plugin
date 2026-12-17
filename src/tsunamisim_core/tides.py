"""Harmonic tide analysis and prediction (numpy only).

The model is the classical one:

    h(t) = mean + sum_c f_c * A_c * cos(V_c(t) + u_c - g_c)

with V_c the equilibrium (astronomical) argument from the Doodson numbers of constituent c, f_c and u_c the nodal
amplitude factor and phase correction (IHO/Schureman approximations, evaluated at the centre of the fit window and
held fixed), A_c the amplitude and g_c the Greenwich phase lag, both fitted by (optionally robust) least squares.

Constituents the window cannot resolve are dropped by the Rayleigh criterion: a constituent is kept only if
|f_i - f_j| * span >= rayleigh for every constituent j already kept (priority order below). When ``infer=True``
an unresolved P1, K2, N2 or Q1 is not dropped but inferred from its reference (K1, S2, M2, O1) with the
equilibrium-tide amplitude ratio and equal phase lag, which keeps the spring-neap and diurnal-inequality structure
for short windows. Times are epoch seconds (UTC).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

__all__ = ["CONSTITUENTS", "DEFAULT_NAMES", "TideModel", "fit", "fit_predict", "frequency_cph"]

J2000 = 946728000.0  # 2000-01-01T12:00:00Z

# Doodson numbers (tau, s, h, p, N', p') and extra phase in degrees.
CONSTITUENTS: dict[str, tuple[tuple[int, int, int, int, int, int], float]] = {
    "M2": ((2, 0, 0, 0, 0, 0), 0.0),
    "S2": ((2, 2, -2, 0, 0, 0), 0.0),
    "N2": ((2, -1, 0, 1, 0, 0), 0.0),
    "K2": ((2, 2, 0, 0, 0, 0), 0.0),
    "K1": ((1, 1, 0, 0, 0, 0), 90.0),
    "O1": ((1, -1, 0, 0, 0, 0), -90.0),
    "P1": ((1, 1, -2, 0, 0, 0), -90.0),
    "Q1": ((1, -2, 0, 1, 0, 0), -90.0),
    "M4": ((4, 0, 0, 0, 0, 0), 0.0),
    "MS4": ((4, 2, -2, 0, 0, 0), 0.0),
}
# Priority (typical amplitude order) used by the Rayleigh selection.
DEFAULT_NAMES = ("M2", "K1", "S2", "O1", "N2", "P1", "K2", "Q1", "M4", "MS4")
# Inference: unresolved constituent -> (reference, equilibrium amplitude ratio). Equal Greenwich phase lag.
INFERENCE = {"P1": ("K1", 0.3308), "K2": ("S2", 0.2719), "N2": ("M2", 0.1915), "Q1": ("O1", 0.1916)}

# mean longitude rates, degrees per day
_S_RATE, _H_RATE, _P_RATE, _N_RATE, _PP_RATE = 13.17639648, 0.98564736, 0.11140353, -0.05295377, 0.0000471


def _astro(t: np.ndarray):
    """Return (tau, s, h, p, N, pp) in degrees at epoch seconds t."""
    d = (np.asarray(t, dtype=float) - J2000) / 86400.0
    s = 218.3164477 + _S_RATE * d
    h = 280.4664567 + _H_RATE * d
    p = 83.3532465 + _P_RATE * d
    n = 125.0445479 + _N_RATE * d
    pp = 282.9373 + _PP_RATE * d
    ut_hours = np.mod(np.asarray(t, dtype=float), 86400.0) / 3600.0
    tau = 15.0 * ut_hours + 180.0 + h - s
    return tau, s, h, p, n, pp


def frequency_cph(name: str) -> float:
    """Constituent frequency in cycles per hour."""
    (a, b, c, d_, e, f), _ = CONSTITUENTS[name]
    tau_rate = 15.0 + (_H_RATE - _S_RATE) / 24.0
    deg_per_h = a * tau_rate + b * _S_RATE / 24.0 + c * _H_RATE / 24.0 + d_ * _P_RATE / 24.0 + e * (-_N_RATE) / 24.0 \
        + f * _PP_RATE / 24.0
    return deg_per_h / 360.0


def _V(name: str, t: np.ndarray) -> np.ndarray:
    (a, b, c, d_, e, f), extra = CONSTITUENTS[name]
    tau, s, h, p, n, pp = _astro(t)
    return a * tau + b * s + c * h + d_ * p + e * (-n) + f * pp + extra


def _nodal(name: str, t_mid: float) -> tuple[float, float]:
    """Nodal amplitude factor f and phase correction u (degrees) at t_mid."""
    n = math.radians(float(_astro(np.array([t_mid]))[4][0]))
    c1, c2, c3 = math.cos(n), math.cos(2 * n), math.cos(3 * n)
    s1, s2, s3 = math.sin(n), math.sin(2 * n), math.sin(3 * n)
    fm2, um2 = 1.0004 - 0.0373 * c1 + 0.0002 * c2, -2.14 * s1
    if name in ("M2", "N2"):
        return fm2, um2
    if name in ("S2", "P1"):
        return 1.0, 0.0
    if name == "K2":
        return 1.0241 + 0.2863 * c1 + 0.0083 * c2 - 0.0015 * c3, -17.74 * s1 + 0.68 * s2 - 0.04 * s3
    if name == "K1":
        return 1.0060 + 0.1150 * c1 - 0.0088 * c2 + 0.0006 * c3, -8.86 * s1 + 0.68 * s2 - 0.07 * s3
    if name in ("O1", "Q1"):
        return 1.0089 + 0.1871 * c1 - 0.0147 * c2 + 0.0014 * c3, 10.80 * s1 - 1.34 * s2 + 0.19 * s3
    if name == "M4":
        return fm2 * fm2, 2 * um2
    if name == "MS4":
        return fm2, um2
    raise KeyError(name)


@dataclass
class TideModel:
    """A fitted harmonic tide. ``predict(t)`` evaluates it at epoch seconds."""

    mean: float
    amp: dict[str, float]
    phase: dict[str, float]  # Greenwich phase lag g, degrees
    nodal: dict[str, tuple[float, float]]
    inferred: dict[str, tuple[str, float]] = field(default_factory=dict)
    t_start: float = 0.0
    t_end: float = 0.0
    rms: float = float("nan")
    n_used: int = 0

    @property
    def names(self) -> list[str]:
        return list(self.amp)

    @property
    def span_days(self) -> float:
        return (self.t_end - self.t_start) / 86400.0

    @property
    def amplitude_rms(self) -> float:
        """The tide's size: the standard deviation of a sum of cosines with these amplitudes, sqrt(sum(A^2) / 2), in
        the record's units. Unlike one constituent it does not depend on the tidal regime (diurnal or semidiurnal),
        so it compares records of one station across years (data QC in fetch_sealevel.py and build_truth.py)."""
        return math.sqrt(0.5 * sum(a * a for a in self.amp.values()))

    def predict(self, t) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        out = np.full(t.shape, self.mean, dtype=float)
        for c, a in self.amp.items():
            f, u = self.nodal[c]
            out += f * a * np.cos(np.radians(_V(c, t) + u - self.phase[c]))
        return out

    def to_dict(self) -> dict:
        return {
            "mean": round(self.mean, 5),
            "constituents": {c: {"amp": round(self.amp[c], 5), "g": round(self.phase[c], 3),
                                 "f": round(self.nodal[c][0], 6), "u": round(self.nodal[c][1], 4),
                                 **({"inferred_from": self.inferred[c][0]} if c in self.inferred else {})}
                             for c in self.amp},
            "t_start": self.t_start,
            "t_end": self.t_end,
            "rms": None if not math.isfinite(self.rms) else round(self.rms, 5),
            "n_used": self.n_used,
        }

    @classmethod
    def from_dict(cls, d: dict) -> TideModel:
        cons = d["constituents"]
        return cls(
            mean=float(d["mean"]),
            amp={c: float(v["amp"]) for c, v in cons.items()},
            phase={c: float(v["g"]) for c, v in cons.items()},
            nodal={c: (float(v["f"]), float(v["u"])) for c, v in cons.items()},
            inferred={c: (v["inferred_from"], 0.0) for c, v in cons.items() if "inferred_from" in v},
            t_start=float(d.get("t_start", 0.0)),
            t_end=float(d.get("t_end", 0.0)),
            rms=float(d["rms"]) if d.get("rms") is not None else float("nan"),
            n_used=int(d.get("n_used", 0)),
        )


def select_constituents(span_h: float, names=DEFAULT_NAMES, rayleigh: float = 1.0, infer: bool = True):
    """Rayleigh selection. Returns (resolved list, {inferred: (reference, ratio)})."""
    kept: list[str] = []
    for c in names:
        fc = frequency_cph(c)
        if all(abs(fc - frequency_cph(k)) * span_h >= rayleigh for k in kept):
            kept.append(c)
    inferred = {}
    if infer:
        for c in names:
            if c not in kept and c in INFERENCE and INFERENCE[c][0] in kept:
                inferred[c] = INFERENCE[c]
    return kept, inferred


def fit(t, y, names=DEFAULT_NAMES, rayleigh: float = 1.0, infer: bool = True, robust: bool = False,
        clip_sigma: float = 3.0, max_iter: int = 6, min_samples: int = 288, min_span_h: float = 25.0):
    """Least-squares harmonic fit. Returns a TideModel, or None if the data are too short (< min_span_h)."""
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(t) & np.isfinite(y)
    t, y = t[ok], y[ok]
    if t.size < min_samples:
        return None
    span_h = (t.max() - t.min()) / 3600.0
    if span_h < min_span_h:
        return None
    kept, inferred = select_constituents(span_h, names, rayleigh, infer)
    t_mid = 0.5 * (t.min() + t.max())
    nodal = {c: _nodal(c, t_mid) for c in list(kept) + list(inferred)}
    cols = [np.ones_like(t)]
    for c in kept:
        f, u = nodal[c]
        arg = np.radians(_V(c, t) + u)
        cc, ss = f * np.cos(arg), f * np.sin(arg)
        for ic, (ref, ratio) in inferred.items():
            if ref == c:
                fi, ui = nodal[ic]
                argi = np.radians(_V(ic, t) + ui)
                cc = cc + ratio * fi * np.cos(argi)
                ss = ss + ratio * fi * np.sin(argi)
        cols.extend([cc, ss])
    X = np.column_stack(cols)
    w = np.ones_like(y, dtype=bool)
    coef = None
    for _ in range(max_iter if robust else 1):
        coef, *_ = np.linalg.lstsq(X[w], y[w], rcond=None)
        resid = y - X @ coef
        if not robust:
            break
        sig = 1.4826 * float(np.median(np.abs(resid[w] - np.median(resid[w]))))
        if not math.isfinite(sig) or sig <= 0:
            break
        w_new = np.abs(resid) <= clip_sigma * sig
        if w_new.sum() < max(min_samples, len(cols) * 4) or np.array_equal(w_new, w):
            break
        w = w_new
    resid = y - X @ coef
    amp, phase = {}, {}
    for i, c in enumerate(kept):
        a, b = coef[1 + 2 * i], coef[2 + 2 * i]
        amp[c] = float(math.hypot(a, b))
        phase[c] = float(math.degrees(math.atan2(b, a)) % 360.0)
    for ic, (ref, ratio) in inferred.items():
        amp[ic] = amp[ref] * ratio
        phase[ic] = phase[ref]
    return TideModel(mean=float(coef[0]), amp=amp, phase=phase, nodal=nodal, inferred=dict(inferred),
                     t_start=float(t.min()), t_end=float(t.max()), rms=float(np.sqrt(np.mean(resid[w] ** 2))),
                     n_used=int(w.sum()))


def fit_predict(t_fit, y_fit, t_out, **kw) -> np.ndarray:
    """Fit on (t_fit, y_fit) and predict at t_out; all-NaN if the fit is impossible."""
    m = fit(t_fit, y_fit, **kw)
    if m is None:
        return np.full(np.shape(t_out), np.nan)
    return m.predict(t_out)
