"""Data-free audit of the compact generated competition, including the conditional read."""

import numpy as np
import pytest

from scripts.discovery import generated_competition_judge as judge
from scripts.discovery import generated_custody as custody


def test_no_proposals_and_wrong_structure_on_right_formula_are_misses():
    empty = np.array([], dtype=bool)
    abstain = judge.metrics(np.array([], float), empty, empty)
    assert not any(
        abstain[k] for k in ("rr", "paid_rr", "hit", "reachable", "formula_reach", "formula_hit", "within_rr")
    )
    wrong = judge.metrics(np.array([2.0, 4.0]), np.array([False, False]), np.array([True, False]))
    assert wrong["formula_reach"] and wrong["formula_hit"]
    assert not wrong["reachable"] and wrong["within_rr"] == wrong["rr"] == wrong["hit"] == 0


def test_aliases_pay_once_by_key_but_each_issued_drawing_takes_a_position():
    # Two appearances of the same rival ahead of two drawings of the truth.
    scores = np.arange(27, 0, -1, dtype=float)
    truth = np.arange(27) >= 25
    keys = [f"rival-{i}" for i in range(24)] + ["rival-0", "answer", "answer"]
    result = judge.metrics(scores, truth, truth.copy(), keys)
    assert result["reachable"] and result["hit"] == 1
    assert result["rr"] == pytest.approx(1 / 25)
    assert result["paid_rr"] == 0
    assert result["formula_hit"] and result["within_rr"] == 1
    # Missing identities cannot silently collapse two unrelated rivals.
    keys[0] = keys[24] = None
    result = judge.metrics(scores, truth, truth.copy(), keys)
    assert result["rr"] == result["hit"] == 0
    assert result["formula_reach"] and not result["formula_hit"]
    assert result["within_rr"] == 1


@pytest.mark.parametrize("answer, paid", [(24, 1 / 25), (26, 0)])
def test_cutoff_tie_credits_one_third_hit_with_a_separate_paid_order(answer, paid):
    scores = np.r_[np.arange(24, 0, -1), 0.0, 0.0, 0.0]
    truth = np.arange(len(scores)) == answer
    result = judge.metrics(scores, truth, truth.copy())
    assert result["reachable"]
    assert result["hit"] == pytest.approx(1 / 3)
    assert result["rr"] == pytest.approx(1 / 75)
    assert result["paid_rr"] == pytest.approx(paid)
    assert bool(result["formula_hit"]) == bool(paid)


def test_best_alias_beats_input_order_and_within_formula_deduplicates_rivals():
    # In descending order the distinct keys are z, x, answer. z has the wrong formula.
    logits = np.array([1.0, 4.5, 4.0, 6.0, 5.0])
    truth = np.array([True, False, True, False, False])
    formula = np.array([True, True, True, False, True])
    keys = ["answer", "x", "answer", "z", "x"]
    result = judge.metrics(logits, truth, formula, keys)
    assert result["rr"] == pytest.approx(1 / 3)
    assert result["within_rr"] == pytest.approx(1 / 2)
    assert result["hit"] == 1
    assert result["paid_rr"] == pytest.approx(1 / 4)


def test_relative_score_tolerance_uses_expected_rank():
    # A near top tie under casmi.metric.place, but distinct physical scores.
    result = judge.metrics(np.array([1.0, 1.000001]), np.array([True, False]), np.ones(2, bool))
    assert result["rr"] == result["within_rr"] == pytest.approx(0.75)
    assert result["paid_rr"] == pytest.approx(0.5)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_no_implicit_loss_of_unscored_slots_or_unscored_queries(bad):
    with pytest.raises(ValueError):
        judge.metrics(np.array([bad, 0.0]), np.array([False, True]), np.ones(2, bool))
    with pytest.raises(ValueError):
        judge.paired(np.array([0.0, bad]), np.array([0, 1]))


def test_unaligned_truth_axes_and_empty_grade_refused():
    with pytest.raises(ValueError):
        judge.metrics(np.ones(2), np.array([True]), np.ones(2, bool))
    with pytest.raises(ValueError):
        judge.metrics(np.ones((2, 1)), np.ones(2, bool), np.ones(2, bool))
    with pytest.raises(ValueError):
        judge.paired(np.array([], float), np.array([], int))


def test_whole_families_move_together_but_questions_get_equal_weight():
    families = np.array([103, 17, 103, 103])
    grade = judge.paired(np.array([-1.0, 1.0, 0.0, 0.0]), families)
    assert grade["n"] == 4 and grade["families"] == 2
    assert grade["mean"] == pytest.approx(0)
    # Sampling two clusters gives -1/3, zero or one. Sampling owners can reach -1.
    np.testing.assert_allclose(grade["ci95"], [-1 / 3, 1])
    cancelled = judge.paired(np.array([-1.0, 0.0, 1.0, 0.0]), families)
    np.testing.assert_array_equal(cancelled["ci95"], [0.0, 0.0])


def test_all_304_owner_slots_survive_abstention_and_component_projection():
    # 380 potential questions lose 76 original parent-control ordinals.
    names = np.array([f"query-{i}" for i in range(390)])
    family = np.arange(390)
    family[:380] -= family[:380] % 10
    family[381] = 380
    fold = np.r_[np.full(380, 3), 1, 1, 1, 1, 1, 0, 2, 2, 3, 3]
    sources = [["held"]] * 380 + [
        ["a"],
        ["b"],
        ["c"],
        ["a", "held"],
        ["held"],
        ["c"],
        ["d"],
        ["a"],
        ["b", "held"],
        ["c"],
    ]
    roles = custody.roles(names, family, fold, sources)
    chosen = roles.single_source(3)
    q = np.flatnonzero(roles.test(3, chosen))
    assert len(q) == 304 and (q < 380).all() and (q % 5 != 2).all()
    train = roles.train(3, excluded_source_id=chosen)
    np.testing.assert_array_equal(np.flatnonzero(train), [380, 381, 386])
    np.testing.assert_array_equal(np.flatnonzero(roles.donors(380, train)), [386])
    # The held source cannot contribute through a multi-source alias.
    np.testing.assert_array_equal(roles.donors(q[0], train), train)
    blank = np.zeros(len(q))
    trial = blank.copy()
    trial[0] = 1
    result = judge.paired(trial - blank, roles.family[q])
    assert result["n"] == 304 and result["families"] == 38
    assert result["mean"] == pytest.approx(1 / 304)
    # All families have eight records, and only the first family can contribute a gain.
    draws = np.random.default_rng(20261211).multinomial(38, np.full(38, 1 / 38), size=4096)
    np.testing.assert_allclose(result["ci95"], np.quantile(draws[:, 0] / 304, [0.025, 0.975]))


def test_injected_positive_at_either_end_of_tie_has_equal_conditional_credit():
    # Twenty-five proposals on the right formula, none of them an answer.
    logits = np.zeros(25)
    truth = np.zeros(25, bool)
    formula = np.ones(25, bool)
    raw = judge.metrics(logits, truth, formula)
    for position in (0, 25):
        conditional = judge.metrics(
            np.insert(logits, position, 0.0),
            np.insert(truth, position, True),
            np.insert(formula, position, True),
        )
        expected = sum(1 / rank for rank in range(1, 26)) / 26
        assert conditional["rr"] == conditional["within_rr"] == pytest.approx(expected)
        assert conditional["hit"] == pytest.approx(25 / 26)
    assert raw["rr"] == raw["hit"] == 0 and not raw["reachable"]


def test_explicit_alias_propagation_and_missing_key_validation():
    logits = np.array([7.0, 5.0, 3.0, 1.0])
    truth = np.array([False, False, False, True])
    formula = np.ones(4, dtype=bool)
    grade = judge.metrics(logits, truth, formula, ["answer", "r1", "r2", "answer"])
    assert grade["rr"] == grade["paid_rr"] == 1
    # Label propagation for this call must leave other policy reads untouched.
    np.testing.assert_array_equal(truth, [False, False, False, True])
    for malformed in (["answer"], ["r", " ", "r", "answer"]):
        with pytest.raises(ValueError):
            judge.metrics(logits, truth, formula, malformed)
