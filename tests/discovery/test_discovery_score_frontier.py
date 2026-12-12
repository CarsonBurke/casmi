from fractions import Fraction as F

import pytest

from scripts.discovery.score_frontier import Frontier, score, table


def test_perfect_absent_still_needs_members():
    f = Frontier(F(".529"), F(".70"), F(".15"))
    assert f.absent_gain == F("1.14")
    assert f.absent_only() is None
    assert f.member_gain_bounds(F(1)) == (F(21, 850), F(171, 850))


def test_absent_only_boundary_and_joint_gain():
    f = Frontier(F(".529"), F(".70"), F(".25"))
    assert f.absent_only() == (0, F(".316"))
    assert f.member_gain_bounds(F(".30")) == (F(".128"), F(".228"))
    assert f.member_needed(score(F(".6"), F(".5"))) == F(5, 6)
    assert "0.1280–0.2280" in table()


def test_reach_and_ordering_interact():
    before = score(F(".4"), F(".3"))
    after = score(F(".6"), F(".5"))
    assert after - before == F(".06") + F(".08") + F(".04")


def test_bounds_against_discrete_credit_allocations():
    # Equal weights and tenth increments put every linear breakpoint on the grid.
    grid = [F(i, 10) for i in range(11)]
    for baseline, target, cap in [(3, 5, 3), (7, 10, 4), (1, 9, 2), (8, 8, 0)]:
        f = Frontier(grid[baseline], grid[target], F(1, 2))
        splits = [(a, m) for a in grid for m in grid if a + m == 2 * f.baseline]
        alone = [a for a, m in splits if 1 + m >= 2 * f.target]
        assert f.absent_only() == ((min(alone), max(alone)) if alone else None)
        minima = []
        for a, m in splits:
            gains = [
                y - m
                for x in grid
                for y in grid
                if a <= x <= a + grid[cap] and y >= m and x + y >= 2 * f.target
            ]
            if gains:
                minima.append(min(gains))
        assert f.member_gain_bounds(grid[cap]) == ((min(minima), max(minima)) if minima else None)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        Frontier(F(0), F(1), F(0))
    with pytest.raises(ValueError):
        score(F(2), F(0))
