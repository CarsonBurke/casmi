"""Selection and credit contracts for the fixed candidate-pair diagnostic."""

import numpy as np
import pytest

from scripts.discovery import transfer_prior_frontier as pairs


def fixture(n=5):
    scores = np.tile(np.arange(26, 0, -1), (n, 1)).astype(np.float32)
    valid = np.ones_like(scores, bool)
    public = np.ones((*scores.shape, len(pairs.transfer_prior.NAMES)), np.float32)
    public[:, 1::2, 1] += 1
    return public, scores, valid


def test_disjoint_original_slots_keep_misses_and_stop_at_twenty_four():
    public, scores, valid = fixture(6)
    before = scores.copy()
    target = np.array([0, 1, 3, 23, 24, 26])
    owners = np.ones(6, bool)
    family = np.array([1, 2, 3, 4, 4, 5])
    plan = pairs.contests(public, scores, valid)
    result = pairs.adjudicate(plan, target, owners, family)
    adjacent = result["contests"]["adjacent"]
    channel = adjacent["fields"]["pc_synonyms"]
    assert result["owners"] == 6 and result["families"] == 5
    assert adjacent["answers"] == 4 and adjacent["answers_below"] == 3
    assert adjacent["pairs"] == 72
    assert channel["wins"] == 3 and channel["losses"] == 1
    assert channel["delta"] == pytest.approx((1 / 3 - 1 / 4 + 1 / 23 - 1 / 24) / 6)
    assert channel["simultaneous95"][0] <= channel["delta"] <= channel["simultaneous95"][1]
    assert result["contests"]["first"]["fields"]["pc_synonyms"]["delta"] == 0
    assert adjacent["fields"]["pc_literature"]["ties"] == 4
    assert adjacent["fields"]["pc_literature"]["delta"] == 0
    np.testing.assert_array_equal(before, scores)


def test_close_includes_equality_at_last_live_score_and_stops_at_rank_twenty_five():
    public, scores, valid = fixture()
    valid[0, 11:] = False
    valid[1, 10:] = False
    valid[2, 1:] = False
    valid[3] = False
    public[~valid] = 0
    scores[~valid] = -900
    scores[4, 0] = 28
    scores[4, 25] = -900
    plan = pairs.contests(public, scores, valid)
    np.testing.assert_array_equal(plan.eligible[:, 0, 2], [True, False, False, False, False])
    result = pairs.adjudicate(plan, np.array([1, 1, 0, 26, 1]), np.ones(5, bool))
    assert result["contests"]["close"]["fields"]["pc_synonyms"]["delta"] == 0.1
    assert result["contests"]["first"]["fields"]["pc_synonyms"]["delta"] == 0.3


def test_ineligible_slots_never_reconnect_to_neighbors_or_count_against_hidden_target():
    public, scores, valid = fixture()
    formula = np.full(scores.shape, "C", dtype=object)
    formula[0, 1] = "O"
    formula[1, :2] = ""
    formula[2, :2] = None
    public[3, 0] = 0
    public[4, 1, 1] = 0
    plan = pairs.contests(public, scores, valid, formula=formula)
    np.testing.assert_array_equal(plan.eligible[:, 0, 0], [False, False, False, False, True])
    report = pairs.adjudicate(plan, np.array([1, 1, 1, 0, 1]), np.ones(5, bool))
    all_pairs = report["contests"]["adjacent"]
    assert all_pairs["answers"] == 1 and all_pairs["pairs"] == 56
    assert all_pairs["fields"]["pc_synonyms"]["delta"] == 0


def test_validate_support_and_grading_boundaries():
    public, scores, valid = fixture()
    with pytest.raises(ValueError, match="order"):
        pairs.contests(public, -scores, valid)
    valid[0, -1] = False
    with pytest.raises(ValueError, match="support"):
        pairs.contests(public, scores, valid)
    public[~valid] = 0
    plan = pairs.contests(public, scores, valid)
    with pytest.raises(ValueError, match="target"):
        pairs.adjudicate(plan, np.array([25, 26, 0, 1, 2]), np.ones(5, bool))
    with pytest.raises(ValueError, match="target"):
        pairs.adjudicate(plan, np.array([-1, 26, 0, 1, 2]), np.ones(5, bool))
