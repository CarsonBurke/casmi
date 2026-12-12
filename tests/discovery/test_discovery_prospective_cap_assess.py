import numpy as np

from scripts.discovery import prospective_cap_assess as a


def test_perfect_conditional_mass_can_outrank_an_intervening_formula():
    prices = np.array([[1.2, 1, 1, 1000], [2, 1, 1, 1000]])
    valid = np.array([[True, True, True, False]] * 2)
    group = np.array([[False, True, True, False]] * 2)
    assert np.allclose(a.conditional(prices, valid, group), [1.0, 0.5])


def test_indifferent_class_credits_only_first_25_even_when_all_equal():
    p = np.arange(40)[None]
    report, scores = a.ambiguity(p, -p, np.array([0]), np.ones_like(p, bool), np.array([39]))
    assert report["pairs"] == 39 and report["leading_tie"] == 1
    np.testing.assert_allclose(scores["uniform"], (1 / np.arange(1, 26)).sum() / 40)
    assert scores["base"][0] == 0 and scores["public"][0] == 1


def test_leading_price_reverses_while_different_candidate_wins_for_every_scale():
    prices = np.array([[0.0, 1, 0.5]])
    pieces = dict(public=np.array([[0.0, 2, 0.0]]))
    pieces["native"] = prices - pieces["public"]
    movement = np.array([[2.0, 0, 3]])
    valid = np.ones_like(prices, bool)
    flags = dict.fromkeys(a.chemistry.LEVELS, np.zeros(1, bool))
    stats = a.errors(prices, pieces, movement, np.array([0]), valid, valid, np.array([1]), flags)["all"]
    assert stats["n"] == stats["loses_to_another"] == stats["price_wins_lead"] == stats["beats_leader"] == 1
    assert stats["positive"] == stats["signed"] == stats["stripped"] == 0
