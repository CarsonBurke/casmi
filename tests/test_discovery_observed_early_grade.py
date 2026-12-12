import numpy as np
import pytest

from scripts.discovery import observed_early_grade as grade


def test_no_test_answer_route():
    with pytest.raises(ValueError, match="visible"):
        grade.run("test")


def test_physical_ties_and_aliases():
    x = np.array([4.0, 3.0, 3.0, 2.0, 4.0])
    assert grade.rank_of(x, np.array([2, 1])) == (3, 1)
    assert grade.rank_of(x, np.array([4, 2])) == (2, 4)
    for p in (np.array([], int), np.array([-1])):
        with pytest.raises(ValueError, match="physical"):
            grade.rank_of(x, p)


def test_earlier_prices_recover_below_128_and_decompose():
    native = np.arange(200, 0, -1, dtype=np.float32)
    public = np.zeros_like(native)
    graph = np.zeros_like(native)
    public[-1] = 101
    graph[-1] = 100
    lengths = np.array([50, 150])
    result = grade.strength(native, graph, public, 1.0, lengths, np.array([-1.0, -2.0]), np.array([199]), 0)
    assert result["late"] == 200 and result["full"] == 1
    assert result["public"] == 100 and result["graph"] == 101
    assert result["within"] == result["oracle"] == result["exact"] == 1
    assert result["native"] == -199 and result["public_term"] == 101 and result["graph_term"] == 100
    assert result["formula"] == -1
    result = grade.strength(
        native, graph * 0, public * 0, 1.0, lengths, np.array([-1.0, -2.0]), np.array([199]), 0
    )
    assert result["within"] == result["oracle"] == result["exact"] == 0


def test_within_formula_and_inter_formula_are_different_limits():
    native = np.array([4.0, 3.0, 2.0, 1.0])
    public = graph = np.zeros_like(native)
    result = grade.strength(native, graph, public, 1.0, np.array([2, 2]), np.zeros(2), np.array([3]), 0)
    assert result["exact"] == pytest.approx(0.25)
    assert result["oracle"] == pytest.approx(1 / 3)
    assert result["within"] == pytest.approx(0.5)
