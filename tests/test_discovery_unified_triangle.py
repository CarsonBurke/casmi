import numpy as np

from scripts.discovery.unified_triangle import permutations, triangles


def test_triangle_uses_last_inserted_edge_once():
    assert triangles(np.array([[0, 1], [1, 2], [2, 3]])) == []
    cycles = triangles(np.array([[0, 1], [1, 2], [0, 3], [0, 2], [1, 3]]))
    assert {tuple(sorted(c)) for c in cycles} == {(0, 1, 2), (0, 1, 3)}


def test_reconstructed_atom_orders_rule_out_two_opposite_first_choices():
    loops = [(0, 1, 2), (0, 1, 3)]
    perms = list(permutations(5, loops))
    assert len(perms) == 7
    for p in perms:
        np.testing.assert_array_equal(np.sort(p), np.arange(5))
        assert p[-1] == 4
