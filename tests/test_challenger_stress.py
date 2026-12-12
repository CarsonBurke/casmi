import numpy as np

from scripts.discovery import challenger_stress as c


def test_alias_order_and_missing():
    owner = np.array([0, 1, 1, 1, 0, 1, 2])
    key = np.array(list("abdacbd"), "S14")
    tie = np.array(list("acdafbz"), "S14")
    z = np.array([1.0, 3, 4, 2, 2, 4, 1])
    rank = c.ordered(owner, key, tie, z)
    assert rank.tolist() == [4, 0, 5, 2, 3, 6]
    got = c.rank_of(owner, key, np.array(list("adcq"), "S14"), rank)
    assert got.tolist() == [2, 2, 0, 0]
    assert c.credit(got).tolist() == [0.5, 0.5, 0, 0]


def test_fixed_budget_and_exposure():
    y = np.array([1, 4, 21, 26, 0])
    base = c.credit(y)
    tail = (y > 1) & (y <= 25)
    take = np.ones((5, 25), bool)
    take[0, 1:] = False
    z = np.zeros_like(take, float)
    z[:, 3] = 3
    assert c.rerank(z, take, y).tolist() == [1, 1, 21, 0, 0]
    s = c.scenario(np.full(5, 0.2), tail, base, y == 4)
    assert np.isclose(s["gross"], 0.15) and s["early"] == 1 and s["late"] == 0
