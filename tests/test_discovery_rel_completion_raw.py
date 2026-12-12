from types import SimpleNamespace

import numpy as np
import pytest

from casmi.inverse import completion_raw as policy
from scripts.discovery import rel_completion_raw_edits as edits


def test_formula_budget_is_owner_local_and_never_inserts_missing_support():
    raw = SimpleNamespace(
        offsets=np.array([0, 3, 3, 4]),
        owner=np.array([0, 0, 0, 2]),
        group=np.array([7, 3, 1, 5]),
        probability=np.array([0.5, 0.25, 0.25, 1.0]),
        active=np.ones(4, bool),
    )
    selected = policy.select(raw, depth=2, budget=8)
    assert selected.owner.tolist() == [0, 0, 2]
    assert selected.group.tolist() == [7, 1, 5]
    assert selected.budget.tolist() == [5, 3, 8]
    assert selected.prior.tolist() == [0.5, 0.25, 1.0]
    with pytest.raises(ValueError):
        policy.select(raw, depth=4, budget=3)


def test_modification_produces_real_h_transfer_and_preserves_seed():
    labels = 6 + 16 * 256 + (np.array([3, 2, 2, 3]) << 13)
    edges = np.array([[0, 1], [1, 2], [2, 3]])
    orders = np.ones(3, np.int64)
    unmodified = (labels.copy(), edges.copy())
    rows, moves = edits.candidates(labels, edges, orders, 17)
    assert len(rows) > 0
    lengths = rows[:, -1]
    assert np.all(lengths == 8)
    hs = np.sort((rows[:, 1:5] >> 13) & 31, axis=1)
    assert np.any((hs == [1, 3, 3, 3]).all(1))
    assert (hs.sum(1) == 10).all()
    packed = edits.encode(labels, edges, orders, moves)
    assert packed.shape == (len(rows), 1152) and np.all(packed.any(1))
    assert np.array_equal(labels, unmodified[0]) and np.array_equal(edges, unmodified[1])


def test_emission_roundtrips_graph_and_preserves_skeleton():
    from casmi.inverse import completion_raw_export as export
    from casmi.structure import certify
    from casmi.structure.skeleton import skeleton_digest

    atoms = 6 + 16 * 256 + (np.array([3, 2, 2, 3]) << 13)
    edges = np.array([[0, 1], [1, 2], [2, 3]])
    code = certify.certificate(atoms, *certify.csr_of(4, edges, np.ones(3, np.int64))).astype("<i4")
    ptr = np.array([0, len(code)])
    assert export.literals(code, ptr, [0, 0], 1) == ["CCCC", "CCCC"]
    assert export.skeletons(code, ptr).tolist() == [skeleton_digest("CCCC")]
