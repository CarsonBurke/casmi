"""Fixtures for exact valence and cyclic-factor decomposition."""

import numpy as np
import pytest
from rdkit import Chem

from casmi.structure.graph import drawn_graph
from scripts.discovery import inverse_writer_absent
from scripts.discovery import valence_assembly as va


def parts(smiles):
    arrays = drawn_graph(Chem.MolFromSmiles(smiles))
    return va.decompose(*arrays)


def row(keys):
    return sorted(k.tobytes() for k in keys)


def test_symmetric_substitutions_change_ports_not_capped_core():
    ortho = parts("Cc1ccccc1O")
    para = parts("Cc1ccc(O)cc1")
    assert row(ortho[3]) == row(para[3])
    assert row(a for a, _ in ortho[2]) != row(a for a, _ in para[2])
    assert row(b for _, b in ortho[2]) == row(b for _, b in para[2])
    assert row(parts("c1cnccc1")[3]) == row(ortho[3])


def test_spiro_fused_and_disjoint_systems():
    assert len(parts("C1CCC2(CC1)CCC2")[3]) == 1
    assert len(parts("c1ccccc1-c1ccccc1")[3]) == 2
    assert len(parts("c1ccc2ccccc2c1")[3]) == 1
    assert row(parts("O=C1CCCCC1")[3]) == row(parts("C1CCCCC1")[3])


def test_directed_terminals_and_block_endpoints():
    graph = drawn_graph(Chem.MolFromSmiles("CC(=O)OCC"))
    terminals, ends, cells, rings = va.decompose(*graph)
    old = inverse_writer_absent.halves(*graph, 1, 128, np.full(16, 4096, np.int32))
    assert [t.tobytes() for t in terminals] == [k.tobytes() for k, _ in old]
    assert len(cells) == 5 and len(ends) == 4 and len(rings) == 0
    for i, (open_, closed) in enumerate(cells):
        labels = open_[1 : 1 + open_[0]]
        n = (ends == i).sum()
        assert (labels >> 20).sum() == n
        assert sum((closed[1 : 1 + closed[0]] >> 13) & 31) == sum((labels >> 13) & 31) + n


def test_disconnected_is_rejected():
    with pytest.raises(ValueError, match="disconnected"):
        parts("C.C")
