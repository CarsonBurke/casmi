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


def test_evidence_and_competition_conserve_mass_with_no_contact():
    from casmi.inverse import completion_raw_rank as rank

    class Constant:
        @staticmethod
        def logits(x):
            return 0.0

    prior = rank.evidence(np.array([2.0, 2.0, 2.0]), np.array([1, 2]), np.array([0.3, 0.7]))
    np.testing.assert_allclose(prior, [0.3, 0.7])
    db = np.log(np.array([0.6, 0.4]))
    mass = np.array([[0.2, 0.3, 2, 0.4, 0.4, 1], [0.1, 0.2, 2, 0.0, 0.0, 0], [0.0, 0.0, 0, 0.6, 0.6, 1]])
    new, vol = rank.compete(
        db,
        prior[:1],
        [np.array([1.0, 2.0])],
        np.array([2.0, 3.0, 4.0]),
        np.zeros(3),
        mass,
        np.array([False, True, False]),
        np.array([0, 3]),
        Constant(),
        Constant(),
    )
    np.testing.assert_allclose(vol.sum(1), 1.0)
    np.testing.assert_allclose(np.exp(new).sum(1) * vol[:, 0], vol[:, 1])
    assert np.isneginf(new[:, 1]).all()
    assert np.isneginf(new[:4, 2]).all()
    assert np.isfinite(new[4:, 2]).all()
    assert vol[1, 1] == pytest.approx(0.15 * 0.3 * 0.2)
    assert vol[5, 1] == pytest.approx(0.15 * 0.3 * 0.5)
    assert vol[7, 2] == pytest.approx(0.15 * (1 - 0.3 * 0.5))


def test_alias_resolution_keeps_catalogue_and_refills_boundary_ties():
    from casmi.inverse import completion_raw_prefix as law

    score = np.array([2.0, 0.5, 0.25, 0.25])
    assert law.prefix(np.array([1.0]), score, depth=4).tolist() == [1, 0, 2, 3, 4]
    old, new = law.ambiguous(
        np.array([7, 8]), np.array([9, 1]), np.array([2, 3, 4, 5]), np.array([1, 11, 11, 13])
    )
    assert old.tolist() == [8]
    assert new.tolist() == [2, 3, 4]
    spellings = {2: "C", 3: "O", 4: "O", 5: "", 6: "N"}
    assert law.rejected([2, 3, 4, 5, 6], [b"c"], {2: b"c", 3: b"o", 4: b"o"}, spellings) == [2, 4, 5]
    assert law.prefix(np.empty(0), np.array([-np.inf])).size == 0


def test_mixed_physical_control_is_preserved_at_fixed_residual():
    from casmi.inverse import completion_hazard as law

    db = np.log(np.array([0.25, 0.75]))
    log_prior = np.log(np.array([0.2, 0.1, 0.01]))
    correction = np.log(np.array([0.5, 9.0, 1.0]))
    preserve, free = law.compete(db + 3.0, db, log_prior, correction, np.arange(3))
    assert np.exp(preserve).sum() / np.exp(db + 3.0).sum() == pytest.approx(0.31)
    assert np.exp(free).sum() == pytest.approx(1.01)
    assert preserve.argmax() == free.argmax() == 1


def test_metric_alias_is_removed_after_physical_reordering():
    from casmi.inverse import completion_hazard as law

    preserve, free = law.compete(
        np.zeros(1), np.zeros(1), np.array([1.0, 0.0, 3.0]), np.array([0.0, 2.0, 0.0]), np.array([5, 5, -1])
    )
    assert np.isneginf(preserve[[0, 2]]).all()
    assert preserve[1] == pytest.approx(1.0)
    assert free[1] == pytest.approx(2.0)
