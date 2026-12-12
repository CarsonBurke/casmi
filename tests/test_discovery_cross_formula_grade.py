"""Synthetic exposure and calibration controls for cross-formula grading."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import cross_formula_grade as audit


def test_contact_counts_active_alternatives_and_separates_failed_menus():
    sid = np.array([[3, 1, 7], [2, 1, -1], [9, 7, -1]])
    groups = np.array([[0, 0, 1], [1, 0, -1], [3, 1, -1]])
    target = np.array([0, 0, 3], np.uint8)
    truth = np.array([1, 7, 3, -1, 5])
    counts, summary = audit.exposure(truth, sid, groups, target)
    assert counts["positive"].tolist() == [0, 0, 1, 0, 0]
    assert counts["same"].tolist() == [1, 0, 0, 0, 0]
    assert counts["extra"].tolist() == [1, 1, 0, 0, 0]
    assert counts["failed"].tolist() == [0, 1, 0, 0, 0]
    assert summary == dict(
        positive=2, same=1, extra=2, failed=2, reached_with_extra=2, reached_without_same=1, missed=1
    )
    target[1] = 2
    with pytest.raises(ValueError, match="padding"):
        audit.exposure(truth, sid, groups, target)


def test_common_support_excludes_missing_and_unmatched_rank_bands():
    group = np.array([1, 1, 1, 1, 1, 2, 2, 3])
    target = np.array([1, 24, 6, 25, 0, 0, 0, 128])
    exposed = np.array([1, 0, 0, 0, 1, 0, 1, 1], bool)
    delta = np.array([1.0, 0.4, 0.6, -1, -1, -0.5, 0.5, -1])
    assert audit.matched(group, target, exposed, 128, delta) == dict(
        contact=2, uncontacted=3, strata=2, yes=0.75, no=0.0
    )


def test_unknown_and_padded_formulas_never_create_oracles():
    formula = np.array([["A", "B"], ["A", ""], ["A", ""], ["A", "B"]])
    valid = np.ones_like(formula, bool)
    valid[2, 1] = False
    masks, same = audit.compositions(formula, valid, np.array([1, 0, 0, 2]))
    assert masks["unknown"].tolist() == [False, True, False, False]
    assert masks["mixed"].tolist() == [True, False, False, True]
    assert masks["single"].tolist() == [False, False, True, False]
    assert same.tolist() == [[False, True], [False, False], [True, False], [False, False]]


def test_owner_shift_leaves_centered_chemistry_unchanged():
    base = np.array([[-2, 1], [-1, -np.inf]], np.float32)
    e = np.array([[0, 4], [2, 0]], np.float32)
    arms = audit.trial.MODELS
    logits = np.stack([base + e for _ in arms])
    logits[arms.index("cross")] += np.array([[-1], [1]])
    tape = SimpleNamespace(arms=arms, logits=logits)
    comparison = audit.chemistry(tape, base)["contrasts"]["cross - repeat"]
    assert comparison == pytest.approx(dict(shift_rms=1, relative_rms=0, cosine=1))


def test_formula_penalty_exact_log_factorization_and_lexical_ties():
    z = np.array([[0, 0, np.log(2.0)], [0, -np.inf, -np.inf]])
    target = np.array([0, 3])
    lexical = np.array([["B", "A", "C"], ["D", "", ""]])
    formulas = np.array([[1, 1, 0], [1, 0, 0]])
    masks, same = audit.compositions(formulas, np.isfinite(z), target)
    assert masks["mixed"].tolist() == [True, False]
    rr, nll = audit.within(z, target, lexical, same)
    assert rr.tolist() == [0.5, 0.0]
    np.testing.assert_allclose(nll, [[np.log(2), np.log(2)], [0, 0]])
    same[0, 0] = False
    with pytest.raises(ValueError, match="oracle"):
        audit.within(z, target, lexical, same)
