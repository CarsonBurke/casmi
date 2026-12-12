import numpy as np

from casmi.inverse import analog_memory_convergence as model


def test_shared_tags_only_once_per_parent():
    keys = np.array([1, 7, 7, 8, 2, 7, 8, 3, 7, 9], np.uint64)
    extent = np.array([0, 4, 7, 10])
    overlap, rows = model.screen(keys, extent, np.array([0, 1, 2]), np.array([-1, -1, -1, 1, -1, -1]))
    np.testing.assert_array_equal(overlap, [[2, 2, 1], [2, 2, 1], [1, 1, 2]])
    np.testing.assert_array_equal(rows[:, 1], [0, 0, 1, 2])
    out, active = model.evidence(
        overlap, rows, np.ones(4, bool), np.zeros(len(keys), np.uint32), np.array([1, 1, 2])
    )
    assert active[3].all()
    assert out[3, 0] == 3 and out[3, 1] == 2 and out[3, 17] == 4
    assert out[3, 9] == 2.5
    assert out[3, 6] == 2 and out[3, 7] == 1
    np.testing.assert_allclose(out[3, 11], 2 / 3)


def test_listing_deletion_matches_removing_donor():
    overlap = np.array([[2, 1, 1], [1, 3, 2], [1, 2, 4]])
    edges = np.array([[0, 1, 0], [0, 2, 1], [1, 0, 2], [2, 1, 3]])
    x, _ = model.evidence(overlap, edges, np.ones(4, bool), np.zeros(4, np.uint32), np.array([0, 1, 2]))
    y, _ = model.evidence(
        overlap[1:, 1:],
        np.array([[2, 0, 0], [2, 1, 1], [1, 0, 3]]),
        np.ones(3, bool),
        np.zeros(4, np.uint32),
        np.array([1, 2]),
    )
    np.testing.assert_allclose(x[0], y[2])


def test_equality_requires_complete_certificates():
    old = np.array([2, 1, 5, 2, 1, 5], np.int32)
    extra = np.array([2, 1, 4], np.int32)
    new = np.array([0, 0, 0, 2, 1, 5], np.int32)
    pairs = np.array([[0, 1], [0, -1], [-2, -2], [-3, 1]])
    result = model.matched(pairs, old, np.array([0, 3, 6]), extra, np.array([0, 3]), new, np.array([0, 3, 6]))
    np.testing.assert_array_equal(result, [True, False, False, True])
