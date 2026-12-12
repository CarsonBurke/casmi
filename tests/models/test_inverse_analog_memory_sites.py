from types import SimpleNamespace

import numpy as np
import pytest

from casmi.models.inverse import analog_memory_sites as sites


def allocate(choices, loss=0):
    masks = np.array([[1, 0], [2, 1]], dtype=np.uint64)
    origins = np.zeros((len(choices), 8), np.uint8)
    origins[:, 1:3] = choices
    out = np.zeros(65, np.float64)
    weights = np.zeros(256, np.float64)
    total = sites.allocation(65, 0, masks, origins, loss, 85.0, 0.75, out, np.empty(256, np.int32), weights)
    assert total == pytest.approx(0.75) and not weights.any()
    return out


def test_orientation_and_high_atom():
    product = allocate([(1, 0)])
    assert product[1] == product[64] == 0
    assert product[0] == 0.75
    assert np.all(allocate([(1, 0)], 1) == allocate([(1, 1)]))
    assert np.all(allocate([(1, 0)], 1) + product == 0.75)


def test_multiplicity_and_ambiguity():
    expected = allocate([(1, 0), (0, 0)])
    assert np.all(expected == allocate([(1, 0), (0, 0), (0, 0)]))
    assert expected[1] == expected[0] == expected[64] == 0.375
    assert expected[2] == 0.75
    q = np.array([70, 50])
    assert sites.ambiguous(q, q, 0)
    assert sites.ambiguous(q, q, 1)
    assert not sites.ambiguous(q, np.array([70, 51]), 0)


def test_signed_edges_and_no_excluded_branches():
    sid = np.full((2, 8), -1)
    sid[:, 0] = 3
    formula = np.zeros((2, 8, 16), np.int16)
    formula[:, 0, :3] = [2, 4, 1]
    ref = np.zeros((4, 16), np.int16)
    ref[:, :3] = [[2, 2, 1], [1, 4, 2], [4, 4, 1], [2, 5, 2]]
    routes = SimpleNamespace(
        owner=np.array([0, 0, 0, 1]),
        group=np.arange(4),
        active=np.array([1, 1, 1, 0], bool),
        unknown=np.zeros(2),
    )
    result = sites.edges(sid, formula, routes, ref)
    assert result.group.tolist() == [0, 1]
    assert result.delta[:, :3].tolist() == [[0, -2, 0], [-1, 0, 1]]
    with pytest.raises(ValueError):
        sites.edges(sid[:1], formula, routes, ref)
    with pytest.raises(ValueError):
        sites.single_edit(ref.astype(np.uint8))
