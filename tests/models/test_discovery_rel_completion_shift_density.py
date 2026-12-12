import numpy as np

from casmi.models.inverse import completion_shift_density as density


def test_opportunity_excludes_self_and_symmetric_repetition():
    index = dict(
        sid=np.array([[20, 40, 30, -1], [40, -1, -1, -1]]),
        physical=np.array([20, 30, 40]),
        start=np.array([0, 1, 2, 4]),
        position=np.array([0, 2, 1, 4]),
        keys=np.array([7, 11, 11, 7, 9, 8, 11, 9, 11, 10], np.uint64),
        info=np.full(10, 1 << 18, np.uint32),
        offset=np.array([0, 5, 7, 10]),
        ptr=np.array([0, 5, 7, 13]),
        price=np.array([1, 5, 5, 1, 0, 2, 5, 0, 1, 5, 6, 7, 8], np.float32),
    )
    r, u = density.lookup(index)
    labels = np.ones((2, 4), np.int32)
    z = np.zeros((2, 4))
    keys, _, _, x, matched = density.recipient(index, r, u, labels, z, z, 0)
    np.testing.assert_array_equal(keys, [9, 10, 11])
    np.testing.assert_array_equal(matched, [True, False, False])
    np.testing.assert_allclose(np.exp(x[:, 0]), [1, 1, 3], rtol=1e-6)
    np.testing.assert_allclose(np.exp(x[:, 1]), [0.5, 0.5, 2])
    np.testing.assert_allclose(np.exp(x[:, 9]).sum(), 3.0, rtol=1e-6)
    keys, _, _, x, matched = density.recipient(index, r, u, labels, z, z, 1)
    np.testing.assert_array_equal(keys, [10, 11])
    np.testing.assert_array_equal(x[:, 6], [8, 6])
    assert not matched.any()


def test_selection_retains_different_sources_without_contact_repetition():
    x = np.zeros((8, len(density.FIELDS)))
    x[:, 6] = np.arange(8)
    x[0, 0] = 10
    x[1, 1] = 10
    x[2, 9] = 10
    known = np.arange(8) == 7
    chosen, rank = density.select(x, np.arange(8.0), known, 1)
    np.testing.assert_array_equal(chosen, np.arange(7))
    np.testing.assert_array_equal(rank.argmax(0), [3, 6, 0, 1, 2])
