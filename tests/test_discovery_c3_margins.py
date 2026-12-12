import numpy as np
import pytest

from scripts.discovery import c3_margins as audit


def panel():
    keys = np.array(list("ABCBACABC"))
    score = np.array([1.0, 3.0, 2.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    c = audit.Contest.bind(
        np.array([0, 3, 6]), np.repeat(np.arange(3), 3), keys, score, np.array(["A", "A", "D"])
    )
    return c, score


def test_tie_issuance_and_missing_weight():
    c, score = panel()
    base = c.standings(score)
    np.testing.assert_array_equal(c.won, [False, True, False])
    np.testing.assert_array_equal(c.rival, [1, 3, 6])
    np.testing.assert_allclose(base["rr"], [1 / 3, 0.75, 0])
    np.testing.assert_allclose(base["one"], [0, 0.5, 0])
    assert not base["pair"].any()


def test_overtaking_one_key_does_not_guarantee_first():
    c, score = panel()
    base = c.standings(score)
    score[1] = 0
    after = c.standings(score)
    delta = audit.change(base, after, np.ones(3, bool), c.has)
    assert delta["pair_reversed"] == 1
    assert delta["new_strict_first"] == 0
    assert delta["rr_delta"] == pytest.approx((1 / 2 - 1 / 3) / 3)
    score[2] = 0
    assert audit.change(base, c.standings(score), np.ones(3, bool), c.has)["new_strict_first"] == 1


def test_strict_loss_to_third_rival():
    c, score = panel()
    score[4] = 2
    before = c.standings(score)
    score[5] = 2.1
    change = audit.change(before, c.standings(score), np.ones(3, bool), c.has)
    assert change["pair_conceded"] == 0
    assert change["strict_first_lost"] == 1


def test_duplicate_answer_throws():
    with pytest.raises(ValueError, match="multiple target"):
        audit.Contest.bind(np.array([0]), np.array([0, 0]), np.array(["A", "A"]), np.ones(2), np.array(["A"]))


def test_accounting_includes_fallback_and_only_one_copy_of_interactions():
    t = np.arange(32, dtype=float).reshape(2, 16)
    t[0] = 0
    fallback = np.array([-3.4, 0.0])
    d = dict(terms=t, direct=t.sum(1) + fallback, fallback=fallback)
    terms = audit.aggregate_terms(d)
    assert terms["fallback"][0] == -3.4 and terms["inverse"][1] == sum(t[1, [6, 7, 8, 9, 13, 14]])
    assert terms["physics"][1] == sum(t[1, [10, 11, 12, 15]])
    d["direct"][1] += 1
    with pytest.raises(AssertionError):
        audit.aggregate_terms(d)


def test_missing_is_neither_a_maximum_nor_a_fallback():
    channel = np.array([0, 0, 1, 0, 2, 1])
    t = np.zeros((len(channel), 16))
    w = np.ones_like(t)
    w[-1, 10] = 0
    t[2, 10] = -0.2
    data = dict(
        channel=channel,
        terms=t,
        start=np.array([0, 2]),
        is_search=channel != 2,
        owner=np.array([0, 0, 1, 1, 1, 1]),
        fallback=np.array([1.0, 0.2, 0.0, 0.0, 0.0, 0.0]),
    )
    state = audit.evidence_state(data, w)
    np.testing.assert_array_equal(sum(x.astype(int) for x in state.values()), np.ones(len(t)))
    np.testing.assert_array_equal(np.flatnonzero(state["fallback"]), [0, 1])
    assert state["missing"][4] and state["measured_max"][3] and state["measured_below"][2]
    t[4, 10] = 0.2
    with pytest.raises(ValueError, match="structurally missing"):
        audit.evidence_state(data, w)
