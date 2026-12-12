import numpy as np
import pytest

from scripts.discovery import isomer_fit_coverage as audit


def test_exact_unordered_pairs_ignore_singletons_and_missing_group_values():
    group = np.array([2, 4, 2, 0, 2, 0])
    i, j = audit.pairs(group)
    assert set(zip(i.tolist(), j.tolist(), strict=True)) == {(0, 2), (0, 4), (2, 4), (3, 5)}


def test_one_repeated_padding_vote_cannot_rescue_nearest():
    live = np.array([[True, True], [True, False]])
    ids = np.array([[[0, 1], [2, 0]], [[2, 1], [0, 2]]])
    assigned = audit.batch_ids(ids, live)
    np.testing.assert_array_equal(assigned, [[0, 1], [0, 0], [1, 0]])
    out = audit.interactions(np.array([1, 1, 1]), np.array([[7], [8], [7]], dtype=np.uint64), assigned)
    assert out["visible_pairs"] == 2
    assert out["retained_nearest"] == 1
    assert out["proximity"]["0.8"]["seen"] == 0
    assert out["partial_within_chunk_size"] == 3
    ids[0, 0, 0] = 1
    with pytest.raises(ValueError, match="owner"):
        audit.batch_ids(ids, live)


def test_fixed_bank_does_not_gain_exposure_with_epochs():
    p = audit.rotation(np.array([0, 100]), np.array([0, 10]), 2)
    assert p["eligible_owners"] == 1
    assert p["inclusion"]["fixed"]["mean"] == 0.1
    assert np.isclose(p["inclusion"]["independent"]["mean"], 0.19)
    assert p["inclusion"]["disjoint"]["mean"] == 0.2
