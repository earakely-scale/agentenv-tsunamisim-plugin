"""Finding 3: a gauge's synthetic signal on the record's native lattice, and the oracle's likelihood with the same
quantised signal (realday.native_quantum, realday.quantise_signal, oracle.quantised_filtered_signal)."""

import numpy as np
import pytest

from tsunamisim_v2 import oracle as O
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
def test_rounding_raw_plus_signal_is_raw_plus_quantised_signal(q):
    rng = np.random.default_rng(1)
    raw = np.round(rng.normal(2.0, 0.3, 5000) / q) * q
    s = rng.normal(0, 0.05, 5000)
    assert np.allclose(np.round((raw + s) / q) * q, raw + R.quantise_signal(s, q), atol=1e-12)
    assert R.quantise_signal(s, None) is not None and np.array_equal(R.quantise_signal(s, None), s)


def test_quantised_likelihood_reads_the_real_noise_exactly():
    """At the true row, the oracle's innovation minus its quantised filtered signal is the real record's own
    filtered noise: the AR likelihood is the noise model's, as before the origin."""
    rng = np.random.default_rng(2)
    n, q = 600, 0.01
    t = np.arange(n, dtype=float)
    tide = 1.2 + 0.4 * np.sin(2 * np.pi * t / 745.0)
    noise = np.zeros(n)
    for i in range(2, n):
        noise[i] = 0.6 * noise[i - 1] + 0.2 * noise[i - 2] + rng.normal(0, 0.004)
    raw = np.round((tide + noise) / q) * q                   # a cm record
    U = np.zeros((3, n))                                     # three units' signals (0 before sample 300)
    for j in range(3):
        U[j, 300:] = (0.02 + 0.01 * j) * np.sin(2 * np.pi * (t[300:] - 300) / (25 + 7 * j))
    S = np.array([[0.7, 0.2, 0.0], [0.1, 0.4, 0.9]])
    scale = np.array([1.3, 0.8])
    true = 1
    obs = raw + R.quantise_signal(scale[true] * (S[true] @ U), q)
    c = np.array([1.0, -0.6, -0.2])
    k = np.arange(2, n)
    e = obs - tide
    u = sum(c[lag] * e[k - lag] for lag in range(3))
    V = O.quantised_filtered_signal(S, U, k, c, scale, q)
    real = sum(c[lag] * (raw - tide)[k - lag] for lag in range(3))
    assert np.allclose(u - V[true], real, atol=1e-12)
    # the unquantised signal would leave the rounding in the residual (up to q / 2 per sample)
    V0 = scale[true] * sum(c[lag] * (S[true] @ U)[k - lag] for lag in range(3))
    assert np.max(np.abs(u - V0 - real)) > 0.002
    # rows by rows: each row's quantised signal is its own
    assert np.allclose(V[0], sum(c[lag] * R.quantise_signal(scale[0] * (S[0] @ U), q)[k - lag] for lag in range(3)))
