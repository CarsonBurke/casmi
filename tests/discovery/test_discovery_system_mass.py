"""Aggregate hit bounds expose no individual assignments."""

import pytest

from scripts.discovery.system_mass import partition, possible, span


def test_intersecting_aggregate_constraints():
    cells = {"in": (14, (1 + 1 / 2 + 1 / 25) / 14), "out": (3, 0.0)}
    assert partition(cells, dict(n=17, hits=3, head=1)) == {"in": (3, 3), "out": (0, 0)}
    assert possible(1, 0.04, 1, 0) == {(1, 0)}
    assert possible(1, 0.5, 1, 0) == {(1, 0)}
    assert possible(4, 0.25, 3, 2) == {(1, 1), (2, 0), (3, 0)}


def test_ambiguous_partition_preserves_interval():
    result = partition({"a": (2, 0.5), "b": (2, 0.5)}, dict(n=4, hits=3, head=1))
    assert result == {"a": (1, 2), "b": (1, 2)}


def test_incompatible_groups_rejected():
    with pytest.raises(ValueError, match="count mismatch"):
        partition({"a": (2, 0.5)}, dict(n=3, hits=1, head=1))
    with pytest.raises(ValueError, match="compatible"):
        partition({"a": (2, 0.5)}, dict(n=2, hits=0, head=0))
    with pytest.raises(ValueError, match="invalid"):
        possible(3, float("nan"), 3, 0)


def test_support_marginals():
    assert span(100, 9, 96) == (5, 9)
    assert span(100, 9, 6) == (0, 6)
    with pytest.raises(ValueError, match="invalid"):
        span(100, 9, 101)
