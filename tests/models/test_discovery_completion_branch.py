import numpy as np
import pytest

from casmi.models.inverse import completion_branch as branch
from casmi.models.inverse import completion_placement as old
from casmi.core.structure.pickled import ELEMENT_OF


def test_operator_and_parent_sharing_is_exact():
    q = int(np.argmax(branch.LENGTH))
    rows = np.array([2, 4, 1, 1], np.int32)
    parent = np.array([9, 9, 5, 9], np.int32)
    delta = np.array([q, q, q, (q + 1) % branch.N_SHIFT])
    x = branch.plan(rows, parent, delta)
    assert len(x["rule"]) == 2 * branch.LENGTH[q] + branch.LENGTH[delta[-1]]
    for i in range(4):
        cols = x["group"][slice(*x["ptr"][i : i + 2])]
        assert (x["sid"][cols] == parent[i]).all()
        assert np.array_equal(x["rule"][cols], branch.law.RULES[delta[i]])
    with pytest.raises(ValueError, match="duplicate"):
        branch.plan(np.ones_like(rows), parent, delta)


@pytest.mark.slow(reason="compile exact certificate equality and compressed actions")
def test_digest_collision_is_rejected_and_refusals_recorded():
    cert = np.array([[1, 3, 2], [1, 3, 2], [0, 0, 0]], np.int32)
    keys = np.array([2, 2, 0], np.uint64)
    handles = np.array([[2, 0, -1, -1], [2, 1, -1, -1], [3, 1, -1, -1]], np.int64)
    target = np.empty((3, 2), np.uint64)
    assert branch.unique(cert, keys, handles, target) == (1, 1)
    assert target[0, 1] == branch.encode_numpy(handles)[0]
    assert np.array_equal(branch.decode_numpy(target[:1, 1]), handles[:1])
    cert[1, 0] = 2
    with pytest.raises(ValueError, match="distinct children"):
        branch.unique(cert, keys, handles, target)


@pytest.mark.slow(reason="compile all operator families on a short chain")
def test_equality_with_held_placement_on_the_same_legal_motions():
    atoms = np.zeros((5, 9), np.int8)
    atoms[:, 0] = ELEMENT_OF[6]
    atoms[:, 2] = [3, 2, 2, 2, 3]
    graph = (
        np.array([0, 5]),
        atoms,
        np.array([0, 4]),
        np.array([[i, i + 1] for i in range(4)], dtype=np.int16),
        np.ones((4, 3), np.int8),
    )
    mol = branch.native.native(0, *graph)
    rule = np.arange(branch.N_RULE, dtype=np.int16)
    stats, data = branch.batch(np.zeros(len(rule), np.int32), rule, graph)
    ptr = np.r_[0, stats[:, 2].cumsum()]
    for j in rule:
        keys, ops, count, _, lost = old.alternatives(*mol, int(j))
        assert stats[j].tolist() == [count, lost, len(keys)]
        z = data[ptr[j] : ptr[j + 1]]
        assert np.array_equal(z[:, 0], keys)
        assert np.array_equal(branch.decode_numpy(z[:, 1]), ops)
