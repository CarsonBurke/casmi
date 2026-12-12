import numpy as np

from scripts.discovery import prospective_cap_chemistry as c


def test_unordered_routes_and_multiplicity_are_distinct_constraints():
    x = np.array([[31, 1, 2, 3, 4, 7, 1], [20, 5, 5, 2, 6, 1, 0], [20, 5, 5, 2, 6, 1, 0]], np.int64)
    sig = c.signatures(x, 3, (1, 2, 3))
    assert c.equal(sig, c.signatures(x[::-1], 3, (1, 2, 3))).all()
    other = c.equal(sig, c.signatures(x[:2], 2, (1, 2, 3)))
    assert other.tolist() == [True] * 6 + [False] * 3
    x[0, 2] += 1
    changed = c.equal(sig, c.signatures(x, 3, (1, 2, 3)))
    assert changed.tolist() == [True] * 4 + [False] * 5


def test_direct_cut_chemical_key_independent_of_local_id_uses_h_shift_and_isotopes():
    whole = np.zeros((2, 24), np.uint8)
    whole[1, 8:10] = [13, 20]
    cuts = np.zeros((2, 24), np.uint8)
    cuts[:, 4] = 1
    cuts[:, 8:10] = [6, 9]
    idx = np.array([[1]], np.int32)
    inventory = (idx, whole, np.array([0, 0, 2]), cuts, np.zeros(3, np.int32), cuts[:0])
    table = np.zeros((1, 17), np.int16)
    table[0, 16] = 1
    p = np.array([[0, 0, 0, 5, 0, 0, 0, 0], [0, 1, 0, 5, 0, 0, 0, 0]], np.uint8)
    iso = np.array([1, 1], np.uint8)
    occ = np.array([[17]], np.int32)
    marks = np.zeros((1, 1, 16), np.float32)
    marks[:, :, 0] = 100
    marks[:, :, 2] = 200
    entry = (
        (np.array([0, 2]), p, iso),
        (np.array([0, 0]), p[:0], iso[:0]),
        marks,
        occ,
        np.zeros((1, 1), np.int8),
    )
    out = np.zeros((2, 7), np.int64)
    assert c.collect(0, 0, inventory, table, np.array([0, 0]), entry, entry, out) == (2, 2)
    assert np.array_equal(out[0], out[1])
    assert out[0, 0] == 34
    assert out[0, 2] == 6 + (11 << 9)
    assert out[0, 4] == (1 << 20) + (1 << 18)
    assert out[0, 6] == 1
