"""Check the fused counterfactual against a direct matrix construction."""

import numpy as np
import pytest

from casmi import metric
from scripts.discovery import crossfit_mass_centering as probe


def literal(u, t, family, target):
    x = u.astype(float)
    y = t.astype(float)
    sx = x.std(1)
    sy = y.std(1)
    a = np.divide(sx, sy, out=np.ones_like(sx), where=(sy > 0) & (sx > 0))
    d = (y - y.mean(1)[:, None]) * a[:, None] - (x - x.mean(1)[:, None])
    result = np.zeros((len(x), 6, 2), np.int32)
    result[:, :, 0] = metric.MAX_RANK
    donors = np.empty((len(x), 2), np.int64)
    margin = np.zeros((len(x), 2))
    for i, tgt in enumerate(target):
        rows = [x[i], y[i]]
        for k, mask in enumerate((np.arange(len(x)) != i, family != family[i])):
            donors[i, k] = mask.sum()
            shift = d[mask].mean(0) if mask.any() else np.zeros(x.shape[1])
            rows.extend((y[i] - shift / a[i], x[i] + shift))
            if tgt >= 0 and len(shift) > 1:
                peer = np.argmax(np.where(np.arange(len(shift)) == tgt, -np.inf, y[i]))
                margin[i, k] = (shift[tgt] - shift[peer]) / a[i]
        if tgt >= 0:
            for k, row in enumerate(rows):
                high, tied = metric.place(row, row[tgt])
                result[i, k] = (high.sum(), tied.sum() - 1)
    return result, donors, a, margin


@pytest.mark.slow(reason="Compiles the production Numba reduction once")
def test_fused_matches_literal_ties_missing_siblings_and_rescaling():
    rng = np.random.default_rng(170)
    x = rng.normal(size=(9, 7)).astype(np.float32)
    y = rng.normal(size=x.shape).astype(np.float32)
    x[1] = 4
    y[4] = 8
    y[0, 3] = y[0, 0]
    family = np.array([0, 1, 2, 1, 3, 2, 2, 3, 2])
    target = np.array([0, 5, 4, -1, 1, 0, 2, 4, 5])
    groups = np.array([1, 1, 3, 1, 1, 3, 3, 2, 1])
    order = np.lexsort((family, groups))
    cuts = np.r_[0, np.unique(groups, return_counts=True)[1].cumsum()]
    got = probe.intervention(
        x.ravel(), y.ravel(), np.arange(0, x.size + 1, x.shape[1]), order, cuts, family, target
    )
    for g in np.unique(groups):
        use = groups == g
        expected = literal(x[use], y[use], family[use], target[use])
        for new, old in zip(got, expected, strict=True):
            np.testing.assert_allclose(new[use], old, rtol=1e-12, atol=1e-12)


def test_positive_scale_and_shift_have_no_transfer():
    x = np.arange(16, dtype=np.float32).reshape(4, 4)
    y = x * np.array([[2], [4], [8], [1]], dtype=np.float32) + 10
    got = probe.intervention(
        x.ravel(), y.ravel(), np.arange(0, 17, 4), np.arange(4), np.array([0, 4]), np.arange(4), np.arange(4)
    )
    np.testing.assert_array_equal(got[0], np.repeat(got[0][:, :1], 6, axis=1))
    np.testing.assert_array_equal(got[2], [0.5, 0.25, 0.125, 1.0])
    np.testing.assert_array_equal(got[3], 0.0)
