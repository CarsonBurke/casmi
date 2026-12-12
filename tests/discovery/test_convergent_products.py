import numpy as np
import pytest
from rdkit import Chem

from casmi.inverse import convergent_products as c
from casmi.inverse import local_parent as parent
from casmi.inverse import local_transduction as law
from casmi.structure.graph import drawn_graph
from scripts.discovery.rel_completion_raw_edits import inputs


def test_move_encoding_rejects_out_of_domain():
    move = np.array([117, 1, -1, 255], np.int64)
    assert np.array_equal(c.decode(c.encode(move)), move)
    with pytest.raises(ValueError, match="unrepresentable"):
        c.encode(np.array([0, 65535, 0, 0]))


def test_known_collision_requires_equality():
    codes = np.array([[1, 1, 2], [2, 1, 2]], np.int32)
    with pytest.raises(ValueError, match="unequal"):
        c.compress(codes, np.ones(2, np.uint64), np.zeros((2, 4), np.int64), np.empty((2, 2), np.uint64))


def test_single_expansion_per_orbit_and_consistent_handles():
    atoms, ends, state = drawn_graph(Chem.MolFromSmiles("c1ccccc1"))
    source = inputs((atoms, ends, state))
    index = np.zeros(len(parent.SHIFT), np.int64)
    shift = np.arange(len(index), dtype=np.int16)
    n, rows, volume, refused = c.batch(
        index, shift, np.array([0, len(atoms)]), atoms, np.array([0, len(ends)]), ends, state
    )
    assert refused == 0
    assert n.sum() == len(rows) < volume
    ptr = np.r_[0, n.cumsum()]
    for k, rules in enumerate(parent.RULES):
        part = rows[ptr[k] : ptr[k + 1]]
        expected = law.products(*source, rules)
        assert np.array_equal(part[:, 0], np.unique(expected[1]))
        for key, handle in part:
            computed = law.code(*law.materialize(*source, c.decode(handle)))
            assert key == law.digest(computed)
