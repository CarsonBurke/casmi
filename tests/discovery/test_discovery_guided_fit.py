import numpy as np

from scripts.discovery import guided_fit_nearest as near
from scripts.discovery import guided_fit_ops as ops
from scripts.discovery import guided_fit_rank as rank


def test_six_formula_deltas():
    # propene alcohol, C=C-C-O; check all valid sites, H transfer and exact new valence.
    z = np.array([6, 6, 6, 8]) + ops.NEUTRAL + ops.H * np.array([2, 1, 2, 1])
    e = np.array([[0, 1], [1, 2], [2, 3]])
    b = np.array([2, 1, 1])
    for op, expected in enumerate(((1, 2, 0), (0, 0, 1), (0, 2, 0), (0, -2, 0), (1, 2, 1), (2, 2, 1)), 1):
        sites = ops.sites(z, e, b, op)
        assert sites.size
        for site in sites:
            labels, edges, order = ops.draw(z, e, b, op, site)

            def composition(x):
                return np.array([((x & 255) == 6).sum(), ((x >> 13) & 31).sum(), ((x & 255) == 8).sum()])

            np.testing.assert_array_equal(composition(labels) - composition(z), expected)
            valence = (labels >> 13) & 31
            np.add.at(valence, edges[:, 0], order)
            np.add.at(valence, edges[:, 1], order)
            np.testing.assert_array_equal(valence, np.where((labels & 255) == 6, 4, 2))


def test_tanimoto_order_exclusions_and_ties():
    fp = np.zeros((6, 32), np.uint64)
    fp[:, 0] = [7, 3, 3, 15, 1, 3]
    ref = np.array([20])
    idx = np.full((1, 3), -1, np.int32)
    sim = np.full((1, 3), -1, np.float32)
    near.search(fp, 20, 20, 26, np.array([22]), np.array([0]), ref, fp[:1], idx, sim)
    np.testing.assert_array_equal(idx, [[23, 21, 25]])
    np.testing.assert_allclose(sim, [[0.75, 2 / 3, 2 / 3]])


def test_witness_and_view_separation():
    # Same physical structure via two symmetric sites and one independent parent.
    ptr = np.array([0, 5, 7, 7])
    rows = np.array([0, 0, 1, 0, 2, 1, 0])
    eq = np.array([0, 0, 0, 1, 1, 0, 1])
    native = np.array([1.0, 1.0, 1.5, 1.0, 0.0, 1.5, 1.0], np.float32)
    evidence = np.zeros((len(rows), 5), np.float32)
    evidence[4, 0] = 0.8
    held, control, _, counts = rank.rank(ptr, rows, eq, native, evidence)
    np.testing.assert_array_equal(held[0, :3], [4, 0, 2])
    np.testing.assert_array_equal(control[0, :3], [2, 0, 4])
    np.testing.assert_array_equal(counts[[0, 6]], [2, 1])
    assert held[1, 0] == 5 and (held[2] < 0).all()


def test_visible_alias_priority_and_intervention_origin():
    from scripts.discovery import guided_fit_store as store

    classes = np.arange(1, 33, dtype=np.uint8)[None, :]
    classes[0, 16:19] = [3, 16, 17]
    classes[0, 24:26] = [1, 16]
    truth = classes == 3
    zero = np.zeros(1, int)
    features = np.ones((1, 16), np.float32)
    bank = store.Bank(
        np.arange(1),
        classes,
        np.zeros((1, 32), np.float32),
        np.zeros((1, 32), int),
        np.zeros((1, 16)),
        truth,
        np.array([2]),
        zero,
        zero,
        zero,
        zero,
        zero,
        zero,
        np.broadcast_to(np.arange(16) % 8, (1, 16)),
        features,
        features,
        np.ones((1, 16, 5)),
        features,
    )
    assert bank.target()[0] == 2
    assert bank.target(3)[0] == 15
    assert bank.target(1)[0] == 1
    assert not bank.view().valid[0, 15]
    assert bank.view(3).valid[0, 15] and not bank.view(3).valid[0, 16]
    assert bank.view(1).position[0, 15] == 136
    assert bank.provenance(3).parent[0, 0] == 0
    assert bank.provenance(3).parent[0, 1] == -1
