import numpy as np

from scripts.discovery import valence_guided_v13 as order


def test_unpack_and_contact():
    # Carbon with three hydrogens joined to oxygen with one.
    from casmi.structure.pickled import ELEMENT_OF

    z = np.array([6, 8], np.int64)
    h = np.array([3, 1], np.int64)
    atom = (ELEMENT_OF[z].astype(np.int64) + (16 << 11) + (h << 7)).astype(np.int32)
    bonds = np.array([(1 << 8) + (13 << 16)], np.int32)
    cols = (np.array([0, 2]), np.array([0, 1]), atom, bonds)
    expected = order.law.code(z + (16 << 8) + (h << 13), np.array([[0, 1]]), np.ones(1, np.int64))
    key = np.array([order.certify.digest(expected)], np.uint64)
    m = order.search(np.array([0]), cols, key, np.array([0]), np.array([0, len(expected)]), expected)
    np.testing.assert_array_equal(m, [0])


def test_permutations_hold_members():
    owner = np.array([0, 0, 0, 1, 1, 1])
    tie = np.arange(6)
    base = np.array([0.7, 0.8, 1, 0.5, 0.6, 1])
    mask = np.array([1, 0, 1, 1, 1, 1], bool)
    idx = np.array([0, -1, 1, 2, 3, -1])
    scores = np.broadcast_to(np.array([3, 0, 3, 0])[:, None], (4, len(order.guided.ARMS)))
    result = dict(order.rankings(owner, tie, base, mask, idx, scores, np.ones(4, bool)))
    np.testing.assert_array_equal(result["v13"], [2, 1, 0, 5, 4, 3])
    np.testing.assert_array_equal(result["standalone"], [0, 1, 2, 5, 3, 4])
    np.testing.assert_array_equal(result["support_first"], [2, 1, 0, 4, 3, 5])
