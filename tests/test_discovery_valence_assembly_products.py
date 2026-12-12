"""The slot budget is for distinct products after quotienting equivalent arrangements."""

import numpy as np
from rdkit import Chem

from casmi.structure.graph import drawn_graph
from scripts.discovery import valence_assembly_products as p


def cells(smiles):
    cells_ = p.s.caps.va.decompose(*drawn_graph(Chem.MolFromSmiles(smiles)))[2]
    return sorted([x for x, _ in cells_], key=lambda x: -int((x[1 : x[0] + 1] >> 20).sum()))


def packed(parts):
    return np.concatenate(parts), np.r_[0, np.cumsum([len(c) for c in parts])]


def test_two_way_regioisomer_symmetry():
    c = cells("Cc1ccc(O)cc1")
    mat = np.array([[0, 1, 2, -1], [0, 2, 1, -1]], np.int32)
    direct = np.array([[-1, 1, 2, -1]], np.int32)
    empty = np.full((1, 4), -1, np.int32)
    lengths, keys, recipe = p.draw(*packed(c), direct, mat, empty, 8, 5)
    assert np.count_nonzero(lengths, axis=1).tolist() == [1, 1]
    assert np.array_equal(recipe[1, 0], mat[0])
    a = keys[1, 0, : lengths[1, 0]]
    projected = p.project(a, np.array([0, len(a)], np.int64))
    assert projected[0].any()


def test_free_rotation_before_spending_budget():
    c = cells("Cc1cccc(O)c1N")
    tri = np.array([[0, 1, 2, 3]], np.int32)
    empty = np.full((1, 4), -1, np.int32)
    lengths, _, _ = p.draw(*packed(c), empty, empty, tri, 9, 8)
    assert np.count_nonzero(lengths[1]) == 3
