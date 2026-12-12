import numpy as np
import pytest

from casmi.models.inverse import completion_contacts as contact
from casmi.models.inverse import completion_shift as shift
from casmi.core.structure import certify


def chain():
    atoms = np.zeros((5, 9), np.int8)
    atoms[:, 2] = (3, 2, 2, 2, 3)
    edges = np.array([[i, i + 1] for i in range(4)], np.uint8)
    state = np.zeros((4, 3), np.int8)
    state[:, 0] = 1
    return atoms, edges, state


def apply(graph, op):
    atoms, edges, state = (x.copy() for x in graph)
    j, side, dest = shift.decode(op)
    atoms[edges[j, side], 2] += 1
    atoms[dest, 2] -= 1
    edges[j, side] = dest
    return atoms, edges, state


@pytest.mark.slow(reason="first Numba compilation of exact inverse and production H kernel")
def test_inverse_edges_equal_forward_without_duplicate_or_self_contacts():
    g = chain()
    q, users = np.empty((1, 2048), np.float32), np.empty(0, np.int64)
    _, op, _ = shift.expand(*g, q, users)
    arrays = [g] + [apply(g, x) for x in op[1:]]
    ids = np.array([certify.digest(contact.record(*a, -1)) for a in arrays], dtype=np.uint64)
    idx = np.argsort(ids)
    n, lost, matches = contact.incoming(*g, ids[idx], idx)
    assert n == 12 and lost == 0
    assert len(matches) == len(np.flatnonzero(ids != ids[0]))
    assert {i for i, _ in matches} == set(np.flatnonzero(ids != ids[0]))
    for i, witness in matches:
        assert contact.verify(g, arrays[i], witness)
        assert not contact.verify(g, g, witness)
        _, forward, _ = shift.expand(*arrays[i], q, users)
        assert any(contact.verify(arrays[i], g, int(x)) for x in forward[1:])


def test_disconnected_drawing_has_no_witness():
    a, e, s = chain()
    empty = np.zeros(0, np.uint64)
    n, lost, matches = contact.incoming(a, e[:-1], s[:-1], empty, np.zeros(0, np.int64))
    assert (n, lost, matches) == (-3, 0, [])


def test_deletion_excludes_answer_and_does_not_use_padding():
    f = contact.adjusted_ranks
    assert f([1, 2, 3, 5], 1, [3, 2, 5, 4]).tolist() == [2, 1, 3, 0]
    assert f([1, 2, 3, -1], -1, [4, 1]).tolist() == [0, 1]
    assert f([-1], -1, [4, 1]).tolist() == [0, 0]
    with pytest.raises(ValueError):
        f([1, 3], 1, [1])
    with pytest.raises(ValueError):
        f([3, 3], 1, [3])
