import numpy as np
import pytest

from scripts.discovery import mass_grid
from scripts.discovery import mass_grid_issue as grid


def test_ordered_ward_matches_serial_merging():
    hist = np.random.default_rng(458).random(95)
    hist[7::4] = 0
    for width in (1, 12, 37):
        edges, weights = grid.ward(hist, width)
        x = np.flatnonzero(hist)
        groups = list(np.split(x, len(x)))
        while len(groups) > width:
            w = np.array([hist[u].sum() for u in groups])
            m = np.array([np.average(u, weights=hist[u]) for u in groups])
            i = np.argmin(np.diff(m) ** 2 / (1 / w[1:] + 1 / w[:-1]))
            groups[i : i + 2] = [np.concatenate(groups[i : i + 2])]
        np.testing.assert_allclose(weights, [hist[u].sum() for u in groups])
        mass = grid.OFFSET * np.expm1((x + 0.5) * grid.RESOLUTION)
        np.testing.assert_array_equal(
            np.searchsorted(edges, mass), np.repeat(np.arange(width), list(map(len, groups)))
        )
    with pytest.raises(ValueError):
        grid.ward(hist, 150)


def test_mass_histogram_masks_receivers_and_weights_owners_equally():
    hist = np.zeros(500000)
    n = grid.histogram(
        hist,
        np.array([True, False]),
        np.array([0, 2, 3]),
        np.array([0, 1, 2, 3]),
        np.array([100.0, 200.0, 10.0]),
        np.array([1.0, 60.0, 1000.0]),
        np.array([110.0, 200.0, 15.0]),
        np.ones(3),
    )
    assert n == 2
    np.testing.assert_allclose(hist[hist > 0], [0.5, 0.02])


def test_replace_breaks_old_collision_and_preserves_channel_power():
    edges = np.linspace(0, 327.66, 32767)
    owner = np.array([0, 1, 2])
    off = np.array([0, 2, 3])
    mz = np.array([99.996, 100.005, 99.996])
    ptr = np.array([0, 2, 4])
    ids = np.array([5000, 40101, 5000, 51029])
    weights = np.array([0.8, 0.6, 0.6, 0.8], np.float32)
    p, k, v = mass_grid._replace(
        owner, off, mz, np.ones(3, np.float32), np.array([200.0, 190.0]), np.ones(2), ptr, ids, weights, edges
    )
    assert p.tolist() == [0, 3, 5]
    assert k[0] == k[3] and k[0] != k[1]
    np.testing.assert_array_equal(k[[2, 4]], ids[[1, 3]])
    np.testing.assert_array_equal(v[[2, 4]], weights[[1, 3]])
    np.testing.assert_allclose([np.linalg.norm(v[:2]), v[3]], weights[[0, 2]], rtol=1e-6)
