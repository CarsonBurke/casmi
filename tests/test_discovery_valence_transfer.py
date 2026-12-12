import numpy as np

from scripts.discovery import valence_transfer as t


def fixture():
    labels = np.array([6 + (16 << 8) + (h << 13) for h in [3, 2, 2, 2, 2, 3]])
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]], np.uint8)
    feat = np.tile(np.array([1, 0, 0], np.int8), (5, 1))
    atom = np.zeros((6, 9), np.int8)
    atom[:, 2] = [3, 2, 2, 2, 2, 3]
    key = t.VA._write(labels, edges, feat, np.array([0, 1, 2]), 2)
    off = np.array([0, len(key)])
    ids = np.array([0], np.int32)
    return atom, edges, feat, (key, off, t.tags(key, off, ids), ids, np.array([2]), np.array([0]))


def test_balanced_cut_and_independent_support():
    a, b, f, bank = fixture()
    assert t.joints(a, b, f, bank).tolist() == [[0, 0]]
    bank[-2][0] = 1
    assert t.joints(a, b, f, bank).shape == (0, 2)


def test_expand():
    choices = np.array([[1, 2, 0], [2, 3, 1]])
    records = np.array([[0, 1, 2], [0, 2, 3], [2, 2, 3]])
    slot, idx = t.expand(choices, records)
    assert slot.tolist() == [0, 0, 4, 5, 5]
    assert idx.tolist() == [0, 1, 2, 0, 1]


def test_new_order_with_original_catalogue_positions():
    from scripts.discovery.valence_transfer_price import reprice

    price = np.array([[2.0, 0.0, 1.0, -np.inf, 3.0]])
    group = np.array([[0, 0, 1, -1, 0]])
    shifts = np.broadcast_to([0.0, 4.0, 1.0, -np.inf, -np.inf], (3, 1, 5))
    rows = reprice(price, group, shifts)
    np.testing.assert_array_equal(rows[-1], [[0.0, 2.0, 1.0, -np.inf, 3.0]])
    np.testing.assert_allclose(np.exp(rows).sum(2), np.full((5, 1), np.exp(price).sum()))
    np.testing.assert_allclose(rows[:, 0, 2], 1.0)
    assert np.all(rows[:, 0, 4] == 3.0)
