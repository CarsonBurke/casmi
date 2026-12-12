from types import SimpleNamespace

import numpy as np

from casmi.inverse import analog_memory_local as transfer
from scripts.discovery.analog_memory_donors import by_peak, join


def sites(n, edges):
    raw = np.zeros((48, 8), np.uint8)
    raw[:n, 0] = 1
    for x, y in edges:
        for a, b in ((x, y), (y, x)):
            raw[a, 4 + raw[a, 2]] = b + 1
            raw[a, 2] += 1
    return raw


def equal(a, b, u, v, mask):
    return transfer.same_root(a, b, u, v, np.uint64(mask), np.uint64(mask), np.empty((5, 48), np.int32))


def test_rooted_graph_requires_port_location_cycle_bonds_and_backtracking():
    edges = [(0, 1), (0, 2), (1, 3), (2, 4), (4, 5)]
    a = sites(6, edges)
    flipped = [0, 2, 1, 3, 4, 5]
    b = sites(6, [(flipped[x], flipped[y]) for x, y in edges])
    # Both branches look the same at their first atom. Trying shorter first
    # on one and longer first on the other must trigger backtracking.
    b[0, 4:6] = b[0, 4:6][::-1]
    assert equal(a, b, 0, 0, 63)
    assert equal(a, b, 0, 1, 63)  # the two central atoms of this path are symmetric
    assert not equal(a, b, 0, 2, 63)
    b[3, 2] |= 64
    assert not equal(a, b, 0, 0, 63)
    ring = sites(6, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)])
    wrong = ring.copy()
    wrong[0, 5] += 64
    wrong[5, 5] += 64
    assert equal(ring, ring, 0, 2, 63)
    assert not equal(ring, wrong, 0, 2, 63)


def test_donor_incidence_spliced_by_physical_address_and_peak():
    a = np.arange(3 * 8, dtype=np.uint8).reshape(3, 8)
    a[:, 0] = [8, 4, 6]
    b = np.zeros((1, 8), np.uint8)
    parts = [
        (np.array([2, 0]), np.array([0, 1]), np.array([0, 1, 3]), (a,)),
        (np.array([1]), np.array([0]), np.array([0, 1]), (b,)),
    ]
    starts, (x,) = join(3, parts)
    peak, h = by_peak(3, starts, x)
    assert starts.tolist() == [0, 2, 3, 4]
    assert h[:, 0].tolist() == [4, 6, 0, 8]
    assert np.flatnonzero(np.diff(peak)).tolist() == [4, 6, 96, 200]


def fixture():
    values = np.zeros((1, 96, 16), np.float32)
    values[0, :2, :4] = [[100, 200, 300, 0.5], [200, 100, 300, 0.5]]
    whole = np.zeros((1, 24), np.uint8)
    whole[0, 5] = whole[0, 8] = 4
    whole[0, 6] = 128
    cut = np.zeros((1, 24), np.uint8)
    cut[0, :9] = [1, 2, 1, 2, 1, 2, 128, 0, 2]
    hits = np.zeros((3, 8), np.uint8)
    hits[:, 0] = [0, 0, 1]
    hits[:, 2] = [0, 0, 1]
    graph = SimpleNamespace(
        index=np.zeros((1, 1), np.int32),
        values=values,
        whole=whole,
        cut_off=np.array([0, 1], np.int32),
        cuts=cut,
        mask=np.array([[3, 0]], np.uint64),
        hit_off=np.array([0, 3], np.int32),
        hits=hits,
    )
    peak_off, d = by_peak(1, graph.hit_off, hits)
    raw = sites(4, [(0, 1), (1, 2), (2, 3)])[None]
    donor = SimpleNamespace(
        whole=whole.copy(),
        sites=raw.copy(),
        cut_off=graph.cut_off,
        cuts=cut.copy(),
        mask=graph.mask.copy(),
        peak_off=peak_off,
        hits=d,
    )
    donor.sites[0, 3, 0] = 3
    neighbors = SimpleNamespace(rows=np.full((1, 8), -1, np.int32), assignments=np.zeros((1, 8, 96), np.int8))
    neighbors.rows[0, 0] = 0
    neighbors.assignments[0, 0, :2] = [1, -2]
    return np.arange(1), graph, raw, donor, values, neighbors


def test_shifted_peak_requires_complement_and_symmetric_cuts_count_once():
    args = fixture()
    out = transfer.measure(*args)
    assert np.allclose(out[0, 0], [1, 1, 0.5, 0.5, 0.5, 0.5, 0.3125, 1, 0.25, 1, 0])
    args[-1].assignments[0, 0, 1] = 2
    out = transfer.measure(*args)
    assert np.allclose(out[0, 0, :6], [1, 0.5, 0.5, 0, 0.25, 0.5])
    assert out[0, 0, 7] == 0


def test_charge_and_atom_inventory_reject_isobaric_false_match():
    args = fixture()
    args[3].cuts[0, 6] = 127
    out = transfer.measure(*args)
    assert np.allclose(out[0, 0], [0] * 9 + [1, 0])
    args[3].cuts[0, 6] = 128
    args[3].cuts[0, 10] = 1
    assert np.array_equal(out, transfer.measure(*args))


def test_port_match_exhaustive_over_every_permutation():
    from itertools import permutations

    # Six carbons, five ring/chain geometries. Compare anchored bijections.
    variants = [
        [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)],
        [(0, 1), (1, 2), (1, 3), (3, 4), (4, 5)],
        [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 5)],
        [(0, 1), (1, 2), (2, 3), (0, 3), (3, 4), (4, 5)],
        [(0, 1), (1, 2), (2, 3), (3, 4), (0, 4), (4, 5)],
    ]
    for x in variants:
        expected = np.zeros((6, 6), bool)
        y = [(5 - i, 5 - j) for i, j in x]
        edges = {tuple(sorted(e)) for e in y}
        for p in permutations(range(6)):
            if {tuple(sorted((p[i], p[j]))) for i, j in x} == edges:
                expected[np.arange(6), p] = True
        a, b = sites(6, x), sites(6, y)
        actual = [[equal(a, b, i, j, 63) for j in range(6)] for i in range(6)]
        assert np.array_equal(actual, expected)
