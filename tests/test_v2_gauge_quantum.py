"""Finding 3, option B: a gauge record on a native lattice (realday.native_quantum) is dithered by its quantum
(realday.dither) before the unrounded signal is added, so the oracle's plain linear filter of the signal holds and
what is left is the file's mm rounding."""

import numpy as np
import pytest

from tsunamisim_v2 import realday as R


def test_native_quantum_reads_the_lattice():
    rng = np.random.default_rng(0)
    x = 1.5 + np.cumsum(rng.normal(0, 0.01, 1440))
    assert R.native_quantum(np.round(x, 2)) == 0.01
    assert R.native_quantum(np.round(x, 3)) == 0.001
    assert R.native_quantum(x) is None
    cm = np.round(x, 2)
    cm[::200] += 0.0037                              # a few despiked (interpolated) samples: still cm
    assert R.native_quantum(cm) == 0.01
    cm[::50] += 0.0037                               # too many off the lattice
    assert R.native_quantum(cm) == 0.001 or R.native_quantum(cm) is None
    assert R.native_quantum(np.round(x, 2)[:10]) is None
    with_gaps = np.round(x, 2)
    with_gaps[100:400] = np.nan
    assert R.native_quantum(with_gaps) == 0.01


@pytest.mark.parametrize("q", [0.01, 0.001])
def test_dither_is_one_uniform_quantum(q):
    u = R.dither(q, 20000, 7)
    assert np.array_equal(u, R.dither(q, 20000, 7)) and not np.array_equal(u, R.dither(q, 20000, 8))
    assert np.max(np.abs(u)) <= q / 2
    assert abs(float(np.mean(u))) < 0.02 * q and abs(float(np.var(u)) - q * q / 12.0) < 0.05 * q * q / 12.0
    assert np.array_equal(R.dither(None, 5, 7), np.zeros(5))


def test_dithered_record_plus_signal_is_the_signal_plus_the_records_own_noise():
    """A cm record, dithered and stored to the mm: before the origin it shows no cm lattice; after it, the residual
    against the unrounded signal is the dithered record plus the file's mm rounding (within 0.5 mm, mean 0), so the
    oracle's innovation minus its plain filtered signal is the record's filtered noise to within that rounding."""
    rng = np.random.default_rng(2)
    n, q = 4000, 0.01
    t = np.arange(n, dtype=float)
    tide = 1.2 + 0.4 * np.sin(2 * np.pi * t / 745.0)
    noise = np.zeros(n)
    for i in range(2, n):
        noise[i] = 0.6 * noise[i - 1] + 0.2 * noise[i - 2] + rng.normal(0, 0.004)
    raw = np.round((tide + noise) / q) * q                   # a cm record
    assert R.native_quantum(raw) == 0.01
    sig = np.where(t >= 2000, 0.3 * np.sin(2 * np.pi * (t - 2000) / 37.0), 0.0)
    u = R.dither(R.native_quantum(raw[:2000]), n, 11)
    file = np.round(raw + u + sig, 3)
    assert R.native_quantum(file[:2000]) == 0.001 and R.native_quantum(file[2000:]) == 0.001
    resid = file - sig - (raw + u)
    assert np.max(np.abs(resid)) <= 5e-4 + 1e-12 and abs(float(np.mean(resid[2000:]))) < 3e-5
    c = np.array([1.0, -0.6, -0.2])
    k = np.arange(2002, n)
    e = file - tide
    inn = sum(c[lag] * e[k - lag] for lag in range(3))
    V = sum(c[lag] * sig[k - lag] for lag in range(3))
    real = sum(c[lag] * (raw + u - tide)[k - lag] for lag in range(3))
    assert np.max(np.abs(inn - V - real)) <= 5e-4 * np.abs(c).sum() + 1e-12
