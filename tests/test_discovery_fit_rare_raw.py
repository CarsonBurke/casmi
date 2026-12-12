from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import fit_rare_raw as raw


@pytest.mark.parametrize("delta", [[-2, 4, 0.1, -0.1, 11, 0.1], [0, 0, 0, 0, -10.3, 0], [0] * 6])
def test_full_mask_intersections(delta):
    weights = np.random.default_rng(314).integers(1, 256, (16, 64)).astype(float)
    # Include absent, degenerate, perfectly overlapping and complementary bits.
    weights[np.arange(6)] *= raw.BITS.T
    weights[6] = 0
    weights[7, 1:-1] = 0
    weights[8, np.arange(64) % 8 != 1] = 0
    margin = np.c_[weights.sum(1), weights @ raw.rare.BITS]
    change = raw.rare.BITS @ delta
    left, right, best = raw.envelope(margin, margin, weights.max(1), change)
    y = weights * np.exp(change)
    assert np.all(y.sum(1) + 1e-8 >= left)
    assert np.all(y.sum(1) - 1e-8 <= right)
    assert np.all(y.max(1) - 1e-8 <= best)
    if np.count_nonzero(delta) <= 1:
        np.testing.assert_allclose(left, right)
        np.testing.assert_allclose(left, y.sum(1))


def test_streaming_precision_and_zero_tail():
    # Membership 0 perfectly tracks 2. All opportunities for bit 4 are below
    # the rank cutoff and one observation has only one eligible candidate.
    scores = np.array([[300, 298, 293, 292], [-3, -18, -23, -74], [0, -np.inf, -np.inf, -np.inf]])
    flags = np.array([[5, 5, 16, 23], [0, 2, 16, 21], [5, 0, 0, 0]], np.uint8)
    mask = np.c_[np.ones(64), raw.rare.BITS]
    all_mass = np.einsum("ij,ijk->ik", np.exp(scores), mask[flags])
    with np.errstate(divide="ignore"):
        logz = np.log(all_mass).astype("f")
    menu = SimpleNamespace(
        scores=scores[:, :2],
        sid=np.zeros((3, 2)),
        flags=flags[:, :2],
        valid=np.isfinite(scores[:, :2]),
        mass=logz,
    )
    labels = SimpleNamespace(target=np.array([0, 2, 0]))
    support, _, _, low, high, cutoff = raw.support(menu, labels)
    assert support["exposed"] == [3, 2, 3, 0, 2, 0]
    assert support["available"] == [2, 1, 2, 0, 0, 0]
    assert not high[-1].any()
    assert not high[:, [4, 6]].any()
    shifts = raw.rare.BITS @ [1.1, -0.3, 0.7, -10, 10.6, -1]
    left, right, best = raw.envelope(low, high, cutoff, shifts)
    shifted = np.exp(scores[:, 2:] - logz[:, :1] + shifts[flags[:, 2:]])
    assert (left <= shifted.sum(1)).all()
    assert (right >= shifted.sum(1)).all()
    assert (best >= shifted.max(1)).all()


def test_invalid_support_or_shift():
    residual = np.zeros((2, 7))
    with pytest.raises(ValueError, match="nonadditive"):
        raw.envelope(residual, residual, np.ones(2), np.r_[0.0, np.ones(63)])
    with pytest.raises(ValueError, match="inconsistent residual"):
        raw.marginals(residual, np.full_like(residual, 1.1), np.ones(2, bool))
    with pytest.raises(ValueError, match="inconsistent residual"):
        raw.marginals(residual, np.full_like(residual, 0.8), np.ones(2, bool))
