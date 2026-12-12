import numpy as np
import pytest

from casmi.inverse import completion_branch_ids as ids
from casmi.structure.pickled import ELEMENT_OF
from scripts.discovery import rel_completion_branch_release as release


@pytest.mark.slow(reason="compile compact digest lookup")
def test_logical_order_invariant_to_storage():
    keys = np.array([3, 4, 3, 3 + (1 << 32), 4], np.uint64)
    table, first, ix = ids.index(keys, np.array([2, 0]), np.array([3, 2]))
    assert first.tolist() == [2, 3, 4]
    assert ix.tolist() == [0, 2, 0, 1, 2]
    assert ids.coverage(ix, first).tolist() == [0, 1]
    query = np.array([0, 4, 6, 3, 3 + (1 << 32)], np.uint64)
    assert ids.locate(keys[first], table, query).tolist() == [-1, 2, -1, 0, 1]


@pytest.mark.slow(reason="compile competing physical order and certificate replay")
def test_equal_centers_and_wrong_drawings():
    atom = np.zeros((5, 9), np.int8)
    atom[:, 0] = ELEMENT_OF[6]
    atom[:, 2] = [3, 2, 2, 2, 3]
    graph = (
        np.array([0, 5]),
        atom,
        np.array([0, 4]),
        np.array([[i, i + 1] for i in range(4)], dtype=np.int16),
        np.ones((4, 3), np.int8),
    )
    pack = ids.operations.encode_numpy
    moves = pack(np.array([[0, 0, -1, -1], [0, 4, -1, -1], [0, 2, -1, -1]]))
    parent = np.array([0, 0, 0], np.int32)
    assert ids.verify(parent, np.repeat(moves[:1], 3), parent, moves, graph, False).tolist() == [
        True,
        True,
        False,
    ]
    assert not ids.verify(parent, moves, parent, moves, graph, True).any()


def test_role_replay_includes_inactive_lists():
    src = dict(owner=np.array([7, 8, 7]), sid=np.array([2, 2, 3]), shift=np.array([2, 2, 3]))
    plan = ids.operations.plan(**src)
    n = len(plan["sid"])
    sizes = np.zeros((n, 3), np.int32)
    sizes[0, 2] = 1
    layers = [(dict(index=np.arange(n), stats=sizes), np.array([[20, 11]], np.uint64))]
    x = release.combine(plan, layers, src, "fixture", True)
    assert np.array_equal(x.sid, src["sid"][x.row])
    assert x.length.sum() == 2 and len(x.digest) == 1
    assert x.moves.tolist() == [11]
