"""Synthetic paid ballots only."""

from fractions import Fraction
from itertools import combinations

import pytest

from scripts.discovery.assembly_union import merge
from scripts.discovery.route_policy import select


def test_singletons_and_one_group_reproduce_union_even_at_cutoff():
    rows = [[f"{role}-{i}" for i in range(25)] for role in range(4)]
    rows[0][:4] = [None, "a", "a", "b"]
    rows[2][3] = "a"
    union = merge(rows)["union"]
    assert select(rows, {s: s for row in rows for s in row if s}) == union
    assert select(rows, {s: 0 for row in rows for s in row if s}) == union


def test_route_proxy_pools_measured_readers_and_counts_consensus_once():
    rows = [["a", "b"], ["a", "b"], [None, None, "c"], ["a"]]
    # a is measured+mixed, so it leaves measured-only b undiscounted.
    assert select(rows)[:3] == ["a", "b", "c"]
    rows[3] = []
    rows[1] = ["a", None, "b"]
    # b now has (1/2 + 1/3)/2, below pure c's 2/3.
    assert select(rows) == ["a", "c", "b"] + [None] * 22
    rows[1] = ["a"]
    rows[2] = [None] * 5 + ["c"]
    assert select(rows)[:3] == ["a", "c", "b"]


def test_shared_chemistry_optimal_at_every_prefix():
    rows = [["a", "b"], ["a", "b"], ["a", "c", "d"], [None, None, "e", "f"]]
    groups = dict(zip("abcdef", "xxxxyy", strict=True))
    scores = dict(zip("abcdef", [4, 1, 1, Fraction(2, 3), Fraction(2, 3), Fraction(1, 2)], strict=True))

    def utility(subset):
        total = Fraction()
        for group in set(groups.values()):
            values = sorted((scores[s] for s in subset if groups[s] == group), reverse=True)
            total += sum(Fraction(v, i) for i, v in enumerate(values, 1))
        return total

    chosen = select(rows, groups)
    assert chosen[:2] == ["a", "e"]
    for k in range(1, 7):
        assert utility(chosen[:k]) == max(map(utility, combinations(scores, k)))


def test_new_group_can_displace_redundant_vote_at_paid_cutoff():
    pure = [str(i) for i in range(25)]
    rows = [[None] * 24 + [pure[-1]], [], pure, [None] * 24 + ["late"]]
    union = merge(rows)["union"]
    assert "late" not in union
    groups = {s: 0 for s in pure} | {"late": 1}
    # Exact tie at 1/5 divided by 5 vs 1/25. Union precedence breaks it.
    assert select(rows, groups) == pure[:5] + ["late"] + union[5:24]


def test_empty_and_invalid_ballots():
    assert select([[], [], [None, ""], []]) == [None] * 25
    with pytest.raises(ValueError, match="component count"):
        select([[]] * 3)
    with pytest.raises(ValueError, match="over budget"):
        select([[], [], [], [None] * 26])
    with pytest.raises(ValueError, match="missing neighborhood"):
        select([[], [], [], ["a"]], {})
