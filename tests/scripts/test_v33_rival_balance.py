from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.v33.rival_balance import ScoreTape, analyze, contrast_weights


def test_overlap_weights_are_information_weighted_and_reject_one_sided_cells():
    # Three strata sizes 1:2, 1:1, 0:1. Effective weights 2/3 : 1/2 : 0.
    seen = np.array([1, 0, 0, 1, 0, 0], bool)
    groups = np.array([1, 1, 1, 2, 2, 3])
    w = contrast_weights(seen, groups)
    np.testing.assert_allclose(w, np.array([4, -2, -2, 3, -3, 0]) / 7)
    np.testing.assert_allclose(w @ groups, 0, atol=1e-15)
    np.testing.assert_array_equal(contrast_weights(seen, seen), 0)
    np.testing.assert_allclose(contrast_weights(~seen, groups), -w)
    with pytest.raises(ValueError):
        contrast_weights(groups, groups)


def fixture():
    keys = tuple("TABCDEF")
    ctx = np.zeros((len(keys), 24))
    ctx[4:6, 0] = 1
    ctx[1:3, 7] = 1
    b = SimpleNamespace(
        cand_mc_rows=np.arange(len(keys)),
        target=0,
        bag_formula="mol",
        formula_ids=np.array([0, 0, 0, 0, 0, 0, 1]),
        ctx_feat=ctx,
        cand_phys_extra=np.zeros((len(keys), 12)),
        owner_id="q",
        cand_ik14=keys,
    )
    m = dict(
        is_true=np.arange(len(keys)) == 0,
        owner_id="q",
        metric_keys=keys,
        is_c3=ctx[:, 0],
        c3_routes={"BRICS": ctx[:, 0]},
    )
    return b, m


def scorer(b, m, offset=0.0):
    scores = b.ctx_feat[:, 0] - 2 * b.ctx_feat[:, 7] + offset * np.isin(b.cand_ik14, ["A", "B"])
    scores[[0, -1]] = 500  # truth and wrong formula should never enter
    return ScoreTape(["q"], [m["metric_keys"]], scores[None], np.ones((1, len(scores)), bool))


def test_pure_composition_can_fail_gate_without_any_membership_signal():
    b, m = fixture()
    out = analyze([b], [m], {"A"}, set(), {}, scorer(b, m))
    s = out["comparisons"]
    assert out["same_formula_slots"] == 5
    assert (s["raw"]["seen"], s["raw"]["unseen"]) == (1, 4)
    assert s["raw"]["results"]["cleared_ll_phys"]["gap"] == -2.0
    assert s["source"]["results"]["cleared_ll_phys"]["gap"] == -1.0
    assert s["prior_support"]["results"]["cleared_ll_phys"]["gap"] == 0
    assert s["exact_prior"]["results"]["cleared_ll_phys"]["raw_on_overlap"] == -2.0
    assert s["generated"]["results"] is None and s["joint"]["results"] is None
    assert s["raw"]["results"]["catalogue"]["ci95"] is None


def test_exact_control_preserves_membership_contrast_excluding_reused_negative():
    b, m = fixture()
    scores = scorer(b, m)
    scores.cleared_ll_phys[0, 1] += 0.25
    s = analyze([b], [m], set(), {"A"}, {"B": 2}, scores)["comparisons"]
    assert s["prior_support"]["results"]["cleared_ll_phys"]["gap"] == 0.25
    # B is the only eligible control with the same literature exposure.
    assert s["reuse"]["results"] is None
    assert s["vs_never_used"]["unseen"] == 3
    assert s["joint"]["owners"] == 1 and s["forward"]["owners"] == 0


def test_score_tape_requires_actual_binding():
    b, m = fixture()
    rows = scorer(b, m)
    for bad in (
        replace(rows, owner_ids=["z"]),
        replace(rows, metric_keys=[tuple("TCBADEF")]),
        replace(rows, cand_valid=~rows.cand_valid),
        replace(rows, cleared_ll_phys=rows.cleared_ll_phys + np.nan),
    ):
        with pytest.raises(ValueError, match="Score tape"):
            analyze([b], [m], {"A"}, set(), {}, bad)
    with pytest.raises(ValueError, match="No overlap"):
        analyze([b], [m], {"F"}, set(), {}, rows)


def test_common_support_separates_restriction_from_reweighting():
    a, m = fixture()
    b, n = fixture()
    b.owner_id = n["owner_id"] = "q2"
    b.bag_formula = "other"
    b.ctx_feat[2:, 0] = 1  # only seen rows remain in catalogue
    s = analyze([a, b], [m, n], {"A"}, set(), {})["comparisons"]
    assert s["raw"]["results"]["catalogue"]["gap"] == 0.75
    assert s["raw"]["results"]["catalogue"]["ci95"] == [0.5, 1.0]
    assert s["source"]["results"]["catalogue"]["raw_on_overlap"] == 0.5
    assert s["source"]["results"]["catalogue"]["gap"] == 0
    assert s["source"]["owners"] == 1


def test_retrieval_control_interpolates_only_with_same_stratum_negatives():
    from scripts.v33.rival_balance import _bracket

    # One bracketed positive. Another at 10 outside the range. Two lower
    # controls tied at 1. Exclude the exact match in a different stratum.
    seen = np.array([1, 1, 0, 0, 0, 0], bool)
    strata = np.array([0, 0, 0, 0, 0, 1])[:, None]
    ret = np.array([2, 10, 1, 1, 5, 2], float)
    w = _bracket(seen, ~seen, strata, ret)
    np.testing.assert_allclose(w, [1, 0, -0.375, -0.375, -0.25, 0])
    assert w @ (12 + 3 * ret) == 0
    ret[4] = 2
    np.testing.assert_array_equal(_bracket(seen, ~seen, strata, ret), [1, 0, 0, 0, -1, 0])


def test_retrieval_controls_exclude_other_positive_roles():
    b, m = fixture()
    b.cand_phys_extra[:, 8] = [0, 4, 3, 5, 1, 2, 6]
    b.ctx_feat[:, 7] = 0
    matches = analyze([b], [m], {"A"}, {"B"}, {})["comparisons"]
    # C alone cannot bracket A or B. Other positives never act as controls.
    assert matches["matched"]["results"] is None
    assert matches["matched_forward"]["results"] is None
    assert matches["matched_joint"]["results"] is None
