import numpy as np

from scripts.denovo.partial_graph import blind_masks, embed, graph_of


def edges(n, bonds):
    matrix = np.zeros((n, n), dtype=np.uint8)
    for a, b, order in bonds:
        matrix[a, b] = matrix[b, a] = order
    return matrix


def test_strict_checks_bonds_and_induced_adjacency():
    atoms = np.ones((3, 3), dtype=np.int8)
    path = edges(3, [(0, 1, 1), (1, 2, 1)])
    double = edges(3, [(0, 1, 2), (1, 2, 1)])
    ring = edges(3, [(0, 1, 1), (1, 2, 1), (0, 2, 1)])
    ports = np.ones(3, dtype=np.bool_)
    assert embed(atoms, path, ports, atoms, double)[0] == 0
    assert embed(atoms, path, ports, atoms, double, strict=False)[0] == 1
    assert embed(atoms, path, ports, atoms, ring, strict=False)[0] == 0
    assert embed(atoms, path, ports, atoms, path, budget=0) == (-1, 0)


def test_ports_allow_hydrogen_and_attachments_but_keep_charge():
    parent = np.array([[1, 2, 0], [2, 3, 0]], dtype=np.int8)
    target = np.array([[1, 1, 0], [2, 3, 0], [3, 0, 0]], dtype=np.int8)
    pe = edges(2, [(0, 1, 1)])
    te = edges(3, [(0, 1, 1), (0, 2, 1)])
    assert embed(parent, pe, np.array([True, False]), target, te)[0] == 1
    assert embed(parent, pe, np.array([False, True]), target, te)[0] == 0
    target[0, 2] = 1
    assert embed(parent, pe, np.array([True, False]), target, te)[0] == 0


def test_frozen_regions_are_distinct_and_connected():
    path = edges(5, [(i, i + 1, 1) for i in range(4)])
    masks = blind_masks(path, 40)
    assert len(masks) == 2
    for root, retained in masks:
        removed = sorted(set(range(5)) - set(retained))
        assert root in removed
        assert len(removed) == 2
        assert path[tuple(removed)]
    assert not np.array_equal(masks[0][1], masks[1][1])


def test_cached_explicit_hydrogen_is_folded():
    columns = {
        "atom_off": np.array([0, 2]),
        "bond_off": np.array([0, 1]),
        "atom": np.array([[6, 1, 2, 0], [1, 1, 0, 0]], dtype=np.int8),
        "bond": np.array([[0, 1]], dtype=np.uint8),
        "bond_feat": np.array([[1]], dtype=np.int8),
    }
    atoms, adjacency = graph_of(columns, 0, hydrogen=1)
    assert atoms.tolist() == [[6, 3, 0]]
    assert adjacency.tolist() == [[0]]
