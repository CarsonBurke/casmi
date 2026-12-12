"""Literal synthetic event, answer, tie and action enumeration for the pre-search policy."""

from dataclasses import replace
from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from casmi.metric import MAX_RANK, TIE_RTOL, place
from scripts.v35.route_value import Action, Candidate, Event, Query, Slate, allocate, values


def _literal(slate):
    # Enumerate each possible answer and all its equally likely ranked positions.
    # Use production comparisons independently of the policy's sorted searches.
    total = Fraction(0)
    scores = np.array([c.score for c in slate.candidates if c.score is not None])
    for candidate in slate.candidates:
        if candidate.score is None:
            continue
        better, tied = place(scores, candidate.score)
        start, count = int(better.sum()) + 1, int(tied.sum())
        for rank in range(start, start + count):
            if rank <= MAX_RANK:
                total += Fraction(str(candidate.probability)) / (count * rank)
    return total


def _expand(cost, *candidates, missing=0):
    return Action(cost, (Event(1, Slate(candidates, missing)),))


def _rerank():
    # Strong evidence for the newly added key also revises the visible odds.
    current = Slate((Candidate("a", 1, 0.6), Candidate("b", 0, 0.2)), 0.2)
    promote = Slate((Candidate("b", 2, 0.3), Candidate("c", 0, 0.2), Candidate("a", 1, 0.4)), 0.1)
    drop = Slate((Candidate("c", 3, 0.1), Candidate("a", 1, 0.8), Candidate("b", None, 0.1)), 0)
    return Query(current, (Action(2, (Event(0.5, promote), Event(0.5, drop))),))


def test_event_updates_visible_mass_rank_and_displacement():
    query = _rerank()
    baseline, (keep, action) = values(query)
    assert keep.delta == keep.cost == 0
    assert baseline == Fraction(7, 10)
    assert action.recovered_mass == Fraction(3, 20)
    assert action.residual_mass == Fraction(1, 20)
    assert action.recovered_rr == Fraction(1, 12)
    assert action.promotion == Fraction(3, 40)
    assert action.displacement == Fraction(13, 40)
    assert action.delta == Fraction(-1, 6)
    assert baseline + action.delta == sum(_literal(e.after) / 2 for e in query.actions[0].events)
    assert all(p.spend == p.gain == 0 for p in allocate((query,), (0, 1, 100)))


def test_cutoff_tie_and_new_key_beyond_cutoff():
    prefix = tuple(Candidate(f"r{i}", 26 - i, 0) for i in range(24))
    visible = Slate((*prefix, Candidate("old", 1, 0.4)), 0.6)
    offers = tuple(_expand(1, *visible.candidates, Candidate("fresh", x, 0.6)) for x in (1, 0, 1.5))
    base, (_, tie, append, displace) = values(Query(visible, offers))
    assert base == Fraction(2, 125)
    assert tie.recovered_rr == Fraction(3, 250)
    assert tie.displacement == Fraction(1, 125)
    assert append.delta == 0 and append.recovered_mass == Fraction(3, 5)
    assert displace.displacement == base
    for offer, item in zip(offers, (tie, append, displace), strict=True):
        assert _literal(offer.events[0].after) == base + item.delta


def test_per_answer_nontransitive_near_ties_and_rounding_boundaries():
    d = 0.8 * TIE_RTOL
    scores = [1, 1 + d, 1 + 2 * d, 1 - TIE_RTOL, 1 + TIE_RTOL, -10, -10 - 10 * TIE_RTOL]
    for i in range(len(scores)):
        visible = Slate(tuple(Candidate(str(j), s, int(i == j)) for j, s in enumerate(scores)), 0)
        assert values(Query(visible, ()))[0] == _literal(visible)


def test_highest_missing_risk_can_waste_the_only_purchase():
    a = Candidate("a", 2, 0.1)
    b = Candidate("b", 2, 0.4)
    easy = Query(Slate((b,), 0.6), (_expand(1, b, Candidate("offer", 3, 0.5), missing=0.1),))
    for score, gain in ((1, Fraction(1, 200)), (3, Fraction(-1, 25))):
        hard = Query(Slate((a,), 0.9), (_expand(1, a, Candidate("offer", score, 0.01), missing=0.89),))
        assert hard.visible.missing > easy.visible.missing
        assert values(hard)[1][1].delta == gain
        (plan,) = allocate((hard, easy), (1,))
        assert plan.actions == (0, 1)
        assert plan.gain == Fraction(3, 20)  # .30 over two equally weighted owners.


def _empty(*options):
    return Query(
        Slate((), 1), tuple(_expand(cost, Candidate("new", 1, p), missing=1 - p) for cost, p in options)
    )


def test_cost_ratios_can_lose_and_unaffordable_actions_do_not_block_cheaper_ones():
    options = (_empty((2, Fraction(35, 100))),) + (_empty((3, Fraction(45, 100))),) * 2
    best, small = allocate(options, (6, 2))
    assert best.actions == (0, 1, 1)
    assert best.gain == Fraction(3, 10)
    assert small.actions == (1, 0, 0)


def test_all_combinations_of_exclusive_actions_and_outcomes():
    old = Slate((Candidate("one", 3, 0.4),), 0.6)
    a = Event(0.25, Slate((Candidate("two", 2, 0.9), Candidate("one", 1, 0.1)), 0))
    b = Event(0.75, Slate((Candidate("one", 1, 0.5), Candidate("three", 1, 0.4)), 0.1))
    many = Query(old, (Action(3, (a, b)), _expand(1, *old.candidates, Candidate("x", 2, 0.3), missing=0.3)))
    queries = (
        many,
        _empty((4, Fraction(2, 5)), (3, Fraction(1, 3))),
        _rerank(),
        _empty((0, Fraction(1, 10)), (2, Fraction(2, 5))),
        _empty((10**16, Fraction(3, 4))),
        many,
        Query(old, ()),
    )
    # Expectations sum across questions. Compute every event's expectation
    # directly from its conditional posterior, without incremental accounting.
    menu = []
    for q in queries:
        options = [(0, _literal(q.visible))]
        for action in q.actions:
            options.append(
                (action.cost, sum(Fraction(str(e.probability)) * _literal(e.after) for e in action.events))
            )
        menu.append(options)
    baseline = sum(m[0][1] for m in menu) / len(queries)
    all_plans = []
    for ids in product(*(range(len(m)) for m in menu)):
        paid, earned = zip(*(row[j] for row, j in zip(menu, ids, strict=True)), strict=True)
        all_plans.append((sum(earned) / len(queries), sum(paid), ids))
    budgets = (10**19, *range(18), 7, 10**16 - 1)
    for budget, plan in zip(budgets, allocate(queries, budgets), strict=True):
        expected = min((p for p in all_plans if p[1] <= budget), key=lambda p: (-p[0], p[1], p[2][::-1]))
        assert (plan.expected_rr, plan.spend, plan.actions) == expected
        assert plan.gain == plan.expected_rr - baseline


@pytest.mark.parametrize("bad", [-1, 0.5, True, np.nan])
def test_invalid_costs_and_caps(bad):
    with pytest.raises(ValueError):
        allocate((_empty(),), (bad,))
    with pytest.raises(ValueError):
        allocate((_empty((bad, 1)),), (0,))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1, 1.0001, True])
def test_bad_probabilities_and_future_reports_are_rejected(bad):
    q = _rerank()
    a = q.actions[0]
    wrong = [
        replace(q, visible=replace(q.visible, missing=bad)),
        replace(q, actions=(replace(a, events=(replace(a.events[0], probability=bad),)),)),
        replace(q, actions=(replace(a, events=a.events[:1]),)),
        Query(Slate((Candidate("x", 0, 0.5), Candidate("x", 1, 0.5)), 0), ()),
        Query(Slate((Candidate("x", np.inf, 1),), 0), ()),
        Query(q.visible, (_expand(3, Candidate("a", 1, 0.6), missing=0.4),)),
        Query(q.visible, (_expand(3, Candidate("a", 1, 0.2), Candidate("b", 1, 0.6), missing=0.2),)),
        {"visible": q.visible, "actions": q.actions, "target": 1},
        Query(q.visible, ({"cost": 1, "full_rr": 1},)),
        Query(q.visible, (Action(1, ({"chance": 1, "truth_key": "a"},)),)),
    ]
    for item in wrong:
        # Invalid hypotheses fail before policy selection even when unaffordable.
        with pytest.raises(ValueError):
            allocate((item,), (0,))
