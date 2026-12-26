"""How often G6's rule fails for an oracle that is right by construction, and for one that is not
(docs/v3/seismic_likelihood.md, "G6 and G7: results").

From minute 4 the seismic oracle holds the truth row alone, so at G6's check minutes p is the truth row's probability
of reaching each threshold under V2's site term, Phi(ln(Y / theta) / 0.38), and the outcome is drawn from that same
site term: right by construction. This redraws the site term with fresh seeds (not G6's 606) for G6's 500 truths and
for 1,000 and 2,000 truths drawn uniformly over the bench catalogue (seeds 7001, 7002; not season seeds), scores
p against the outcomes, and counts how often each rule fails. "Wrong" oracles state each outcome's amplitude 10 % or
25 % too high (p from 1.1 Y or 1.25 Y). Rules: V2's (every decile with at least 200 pairs, the 13 check minutes
pooled, within 0.03); the same within max(0.03, k x the decile's episode-cluster bootstrap se), k = 2, 2.5, 3; the
gap pooled over the deciles in [0.3, 0.9] within 2 of its cluster se.

usage: v3_seis_g6_power.py --outc benchout.npz --runs DIR (G6's npz: the truths)"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.special import ndtr

THETA = np.array([0.3, 1.0, 3.0])
SD = 0.38
NCHECK = 13
NB = 10
BOOT = 1000


def per_episode(oc: dict, truths, seed: int, bias: float):
    """Per episode and decile of p: pairs, sum of p, sum of outcomes."""
    n = np.zeros((len(truths), NB))
    sp, sy = np.zeros_like(n), np.zeros_like(n)
    for e, (ie, t) in enumerate(truths):
        y = np.stack([oc["H2"][t], oc["Z"][t], oc["Z"][t]], axis=-1)
        with np.errstate(divide="ignore"):
            p = np.where(y > 0, ndtr(np.log(np.maximum(bias * y, 1e-300) / THETA) / SD), 0.0)
        eps = np.random.default_rng([seed, ie]).normal(0.0, SD, size=y.shape[0])
        hit = (y * np.exp(eps)[:, None] >= THETA).astype(np.float64)
        m = np.broadcast_to(oc["observed"][t][:, None], hit.shape)
        p, hit = p[m], hit[m]
        b = np.minimum((p * NB).astype(np.int64), NB - 1)
        n[e] = np.bincount(b, minlength=NB)
        sp[e] = np.bincount(b, p, NB)
        sy[e] = np.bincount(b, hit, NB)
    return n, sp, sy


def rules(n, sp, sy, W) -> dict:
    N, P, Y = n.sum(0), sp.sum(0), sy.sum(0)
    gap = np.where(N > 0, (Y - P) / np.maximum(N, 1), 0.0)
    judged = N * NCHECK >= 200
    Nb, Pb, Yb = W @ n, W @ sp, W @ sy
    with np.errstate(invalid="ignore", divide="ignore"):
        se = np.nanstd(np.where(Nb > 0, (Yb - Pb) / Nb, np.nan), axis=0)
    out = {"v2": bool(np.any(judged & (np.abs(gap) > 0.03)))}
    for k in (2.0, 2.5, 3.0):
        out[f"cluster_{k}"] = bool(np.any(judged & (np.abs(gap) > np.maximum(0.03, k * se))))
    band = slice(3, 9)
    bg = (Y[band].sum() - P[band].sum()) / N[band].sum()
    bgb = (Yb[:, band].sum(1) - Pb[:, band].sum(1)) / Nb[:, band].sum(1)
    out["band_2se"] = bool(abs(bg) > 2 * np.std(bgb))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outc", required=True)
    ap.add_argument("--runs", required=True)
    a = ap.parse_args()
    oc = dict(np.load(a.outc))
    nrows = oc["Z"].shape[0]
    g6 = sorted((int(f.stem.split("_")[1]), int(np.load(f)["truth"])) for f in Path(a.runs).glob("t6_*.npz"))
    sets = [(len(g6), "G6's truths", g6)]
    for n, s in ((1000, 7001), (2000, 7002)):
        sets.append((n, f"uniform, seed {s}", list(enumerate(np.random.default_rng(s).integers(nrows, size=n).tolist()))))
    for n, name, truths in sets:
        W = np.random.default_rng(1).multinomial(n, np.full(n, 1.0 / n), size=BOOT).astype(np.float64)
        nseed = 200 if n <= 1000 else 100
        for bias in (1.0, 1.1, 1.25):
            r = [rules(*per_episode(oc, truths, 20_000 + s, bias), W) for s in range(nseed)]
            print(f"{n} truths ({name}), amplitude x {bias}, {nseed} site-term seeds: fail rate",
                  {k: round(float(np.mean([x[k] for x in r])), 3) for k in r[0]}, flush=True)


if __name__ == "__main__":
    main()
