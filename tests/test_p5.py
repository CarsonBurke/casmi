"""List-conditional forward evidence: the numba kernel against a direct reading of its definition."""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp
from scipy.stats import rankdata

from casmi.studies.p5 import group_features, loglik


def _reference(L: np.ndarray, w: np.ndarray) -> np.ndarray:
    M, W = len(L), w.sum()
    lpi = L @ w
    lpi -= logsumexp(lpi)
    ru = (w * M * np.exp(L - logsumexp(L, axis=0))).sum(1) / W
    rf = (w * np.exp(L + lpi[:, None] - logsumexp(L + lpi[:, None], axis=0))).sum(1) / W
    ranks = (rankdata(L, axis=0) - 1) / (M - 1) if M > 1 else np.ones_like(L)
    return np.column_stack([ru, rf, (w * ranks).sum(1) / W])


def test_group_features_match_definition():
    rng = np.random.default_rng(0)
    eps = 0.3
    # Two queries; query 0 has groups of 3 and 1 rows, query 1 one group of 4 with a tie and unreached peaks.
    peaks = [5, 7]
    w = rng.random(sum(peaks))
    qoffs = np.r_[0, peaks[0]]
    sizes, owner = [3, 1, 4], [0, 0, 1]
    poff, qoff, npk, starts, dens = [], [], [], [0], []
    for size, q in zip(sizes, owner, strict=True):
        for _ in range(size):
            d = rng.normal(0, 3, peaks[q])
            d[rng.random(peaks[q]) < 0.3] = -np.inf
            poff.append(sum(len(x) for x in dens))
            dens.append(d)
            qoff.append(qoffs[q])
            npk.append(peaks[q])
        starts.append(starts[-1] + size)
    dens[-1][:] = dens[-2]  # an exact tie
    flat = np.concatenate(dens).astype(np.float32)
    args = (flat, w, np.array(starts), np.array(poff), np.array(qoff), np.array(npk), eps)
    got = group_features(*args)
    lik = loglik(flat, w, np.array(poff), np.array(qoff), np.array(npk), eps)
    for g, (a, b) in enumerate(zip(starts[:-1], starts[1:], strict=True)):
        q = owner[g]
        ws = w[qoffs[q]:qoffs[q] + peaks[q]]
        L = np.stack([np.logaddexp(np.log(eps), np.log1p(-eps) + dens[i].astype(np.float32)) for i in range(a, b)])
        np.testing.assert_allclose(got[a:b], _reference(L, ws), rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(lik[a:b], L @ ws, rtol=1e-6)


def test_rows_without_peaks_are_null():
    out = group_features(np.zeros(1, np.float32), np.ones(1), np.array([0, 2]), np.zeros(2, np.int64),
                         np.zeros(2, np.int64), np.zeros(2, np.int64), 0.5)
    assert np.isnan(out).all()
