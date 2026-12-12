import numpy as np

from casmi.inverse.biosynthesis import generate, signature


def graph(edges, oxygen=()):
    a = np.zeros((48, 8), np.uint8)
    for i, j in edges:
        for u, v in ((i, j), (j, i)):
            a[u, 4 + a[u, 2]] = v + 1
            a[u, 2] += 1
            a[u, 0] = 4 if u in oxygen else 1
            a[u, 1] = 64 + (2 if u in oxygen else 4) - a[u, 2]
    return a


def test_moves_are_connected_unique_and_preserve_inventory():
    g = graph([(0, 1), (1, 2), (2, 3), (3, 4), (2, 5), (5, 6)], (5,))
    out, counts, _ = generate(g[None], np.arange(1), 3)
    assert counts[0] > 0
    keys = {signature(g, 7)}
    for a in out[0, : counts[0]]:
        assert sorted(map(tuple, a[:, :4])) == sorted(map(tuple, g[:, :4]))
        seen = {0}
        for _ in range(7):
            seen |= {int(j) - 1 for i in seen for j in a[i, 4:] if j}
        assert len(seen) == 7
        for i in seen:
            assert a[i, 2] == np.count_nonzero(a[i, 4:])
            for v in a[i, 4:]:
                if v:
                    assert i + 1 in a[v - 1, 4:]
        keys.add(signature(a, 7))
    assert len(keys) == 1 + counts[0]


def test_rejects_ring_edges_and_contracted_drawings():
    a = graph([(0, 1), (1, 2), (2, 3), (3, 0)])
    b = graph([(0, 1), (1, 2), (2, 3), (3, 4), (2, 5), (5, 6)], (5,))
    b[0, 2] |= 128
    out, counts, _ = generate(np.stack([a, b]), np.arange(2), 3)
    assert not out.any() and not counts.any()


def test_graph_signature_ignores_neighbor_order():
    g = graph([(0, 1), (1, 2), (1, 3), (3, 4)])
    h = g.copy()
    h[1, 4:7] = h[1, 4:7][::-1]
    assert signature(g, 5) == signature(h, 5)


def test_encoding_ignores_atom_and_neighbor_order():
    import torch

    from casmi.inverse.biosynthesis_energy import Energy, drawing

    graph1 = graph([(0, 1), (1, 2), (1, 3), (3, 4)])
    graph2 = graph([(3, 2), (2, 0), (2, 4), (4, 1)])
    x, a = drawing(torch.tensor(np.stack([graph1, graph2])))
    assert x.shape == (2, 48, 64)
    assert a.shape == (2, 48, 48)
    assert not x[:, 5:].any() and not a[:, 5:].any()
    v = Energy(width=8, depth=2)(x, a)
    torch.testing.assert_close(v[0], v[1])


def test_nearest_ignores_other_inventory_and_padding():
    from scripts.discovery.biosynthesis_inputs import nearest

    groups = np.array([[1, 1, -1, 2, 1], [2, 3, -1, 2, -1]])
    rows, slots, valid = nearest(groups, np.array([[3, 2, 9, 8, 4], [2, 4, 5, 6, 8]]), np.array([1, 5]))
    assert rows.tolist() == [0]
    assert slots[0, :3].tolist() == [1, 4, 0]
    assert valid.tolist() == [[True, True, True, False]]


def test_normalization_and_permutation_keep_the_same_inventory():
    from scripts.discovery.biosynthesis_issue import negative, normalize

    group = np.array([[2, 9, 2, -1, 9], [-1, -1, -1, -1, -1], [1, 1, 3, 7, 1]])
    start = np.array([[0.1, 86, 90, 0, 4], [0, 0, 0, 0, 0], [2, 7, -9, 1, -5]])
    trial = start[:, ::-1] * -3
    out = normalize(group, start, trial)
    moved = negative(group, trial)
    assert not out[group == -1].any()
    for i, values in enumerate(group):
        for k in set(values) - {-1}:
            hit = values == k
            np.testing.assert_allclose(np.logaddexp.reduce(out[i, hit]), np.logaddexp.reduce(start[i, hit]))
            np.testing.assert_allclose(np.diff(out[i, hit]), np.diff(trial[i, hit]))
            assert sorted(moved[i, hit]) == sorted(trial[i, hit])


def test_conditional_slopes_recover_known_odds():
    from unittest.mock import patch

    import torch

    from scripts.discovery import biosynthesis_issue as issue

    z = torch.zeros((10, 2))
    y = torch.tensor([0] * 8 + [1] * 2)
    x = torch.tensor([[1.0], [0.0]]).repeat(10, 1, 1)
    with patch.object(issue.fit, "upload", torch.as_tensor):
        sol = issue.calibrate(z, y, x)
    np.testing.assert_allclose(sol["slopes"], [np.log(4)], atol=1e-6)


def test_exchange_witness_includes_each_training_negative():
    from scripts.discovery.biosynthesis_grade import exchanges, overlap, pairs, token

    a = graph([(0, 1), (1, 2), (2, 3), (3, 4), (2, 5), (5, 6)], (5,))
    out, count, _ = generate(a[None], np.array([30], np.int32), 3)
    b = exchanges(a, 7)
    assert count[0] >= 1
    for row in out[0, : count[0]]:
        assert signature(row, 7) in b
    assert overlap(token(a), token(a)) == 1
    idx = np.array([[0, 1], [1, 0]])
    mask = np.array([[False, True], [False, False]])
    close, bridge = pairs(idx, np.stack([a, out[0, 0]]), mask, np.array([0, 2]))
    np.testing.assert_array_equal(bridge, mask)
    assert not close[1].any()


def test_placement_support_and_mass_oracle():
    from scripts.discovery.biosynthesis_support import classes, transfer

    a = graph([(0, 1), (1, 2), (2, 3), (3, 4), (2, 5), (5, 6)], (5,))
    moved, _, _ = generate(a[None], np.array([30], np.int32), 3)
    b = a.copy()
    b[2, 1] += 1
    idx = np.array([[0, 1, 2], [2, 1, 0], [1, 2, 0]])
    slot = np.array([0, 0, 3])
    same = np.array([[True] * 3, [True] * 3, [False] * 3])
    mask = classes(np.stack([a, moved[0, 0], b]), idx, same, slot)
    assert mask.tolist() == [[True, True, False], [True, False, False], [False] * 3]
    z = np.array([[1.0, 2.0, 3.0]] * 3)
    swap, merge = transfer(z, mask, slot)
    np.testing.assert_array_equal(swap[0], [2, 1, 3])
    np.testing.assert_allclose(np.exp(merge[0]), [np.exp(1) + np.exp(2), 0, np.exp(3)])
    np.testing.assert_array_equal(swap[1:], z[1:])
    np.testing.assert_array_equal(merge[1:], z[1:])
