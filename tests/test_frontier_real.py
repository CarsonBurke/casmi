"""Small independent drawing checks. No TRAIN cache or physical role."""

import itertools

import numpy as np
import pytest

from casmi.chem import ELEMENTS
from scripts.discovery import frontier_real as real
from scripts.discovery import frontier_real_search as search


def graph(n, edges):
    g = np.zeros((n, n), np.int8)
    for a, b, d in edges:
        g[a, b] = g[b, a] = d
    return g


def test_inventory_census():
    f = np.zeros((5, len(ELEMENTS)), np.int16)
    f[:, :4] = [[1, 4, 1, 1], [7, 16, 0, 0], [7, 13, 2, 6], [5, 10, 2, 7], [2, 6, 1, 0]]
    f[-1, 4] = 1
    assert real.eligible(f, 14).tolist() == [True, True, False, True, False]
    assert real.eligible(f).tolist() == [True, True, False, False, False]


@pytest.mark.parametrize("n", [3, 4, 5, 6, 7])
def test_cycle_length_and_hidden_order(n):
    z = np.zeros(n, np.int32)
    g = graph(n, [(i, (i + 1) % n, 1) for i in range(n)])
    idx = search.indices(z, g)
    ring = idx[idx >= search._RING]
    np.testing.assert_array_equal((ring - search._RING) % 5, np.full(n, n - 2 if n < 7 else 0))
    assert len(idx) == 4 * n
    if n < 7:
        for p in itertools.islice(itertools.permutations(range(n)), 0, 12):
            np.testing.assert_array_equal(np.sort(idx), np.sort(search.indices(z[list(p)], g[np.ix_(p, p)])))


def test_conditional_factor_equivariance_and_neutral_budgets():
    z = np.array([0, 0, 2, 1, 0], np.int32)
    g = graph(5, [(0, 2, 2), (0, 3, 1), (0, 1, 1), (3, 4, 1)])
    expected = np.sort(search.indices(z, g))
    for p in itertools.permutations(range(5)):
        np.testing.assert_array_equal(expected, np.sort(search.indices(z[list(p)], g[np.ix_(p, p)])))
    invalid = g.copy()
    invalid[2, 3] = invalid[3, 2] = 1
    with pytest.raises(ValueError):
        search.indices(z, invalid)
    with pytest.raises(ValueError):
        search.indices(np.zeros(4, np.int32), graph(4, [(0, 1, 1), (2, 3, 2)]))


@pytest.mark.parametrize("f", [(4, 10, 0, 0), (5, 5, 1, 1), (4, 0, 4, 0), (8, 12, 2, 4)])
def test_proposal_preserves_inventory_and_optimum(f):
    w = np.sin(np.arange(search.WIDTH))
    z, start, best, accepted, attempts = search.draw(f, w, trajectories=12, steps=50, seed=3)
    assert len(start) == 12 and attempts >= 12 and accepted > 0
    for a, b in zip(start, best, strict=True):
        assert (4 - z - b.sum(1)).sum() == f[1]
        assert w[search.indices(z, b)].sum() >= w[search.indices(z, a)].sum() - 1e-9
    states = search._perturb(z, start[0], 14)
    assert len(states) == 7
    np.testing.assert_array_equal(states[0], start[0])
    for a in states:
        assert (4 - z - a.sum(1)).sum() == f[1]
        search.indices(z, a)


def test_unreachable_and_refused():
    w = np.zeros(search.WIDTH)
    for f in ((3, 9, 0, 0), (3, 3, 0, 0)):
        assert not len(search.draw(f, w, trajectories=8, steps=16, seed=5)[1])
    with pytest.raises(ValueError):
        search.draw((4, 10, 0, 0), w * np.nan, trajectories=2, steps=2, seed=1)


def test_aromatic_compatibility_preserves_labels_and_skeleton():
    from scripts.discovery import frontier_real_model as model

    z = np.zeros(6, np.int32)
    charge = z.copy()
    aromatic = graph(6, [(i, (i + 1) % 6, 4) for i in range(6)])
    h = np.ones(6, np.int32)
    candidates = list(model.forms(z, h, charge, aromatic))
    assert len(candidates) == 2
    exact = {model.key(z, c) for c in candidates}
    assert len(exact) == 1 and model.key(z, aromatic, h, charge) not in exact
    assert {model.key(z, c, skeleton=True) for c in candidates} == {model.key(z, aromatic, skeleton=True)}
    assert not list(model.forms(z, h, charge + 1, aromatic))
    assert not list(model.forms(z, h + 2, charge, aromatic))


def test_training_prior_and_adaptation_use_correct_sign():
    from scripts.discovery import frontier_real_model as model

    data = model.matrix([np.array([0, 0, 1], np.int32)] * 6 + [np.array([2], np.int32)] * 6)
    prior = model.fit(data)
    assert prior[0] > prior[1] > 0 and prior[2] > 0
    adapt = model.adapt(prior, data, np.array([1.0, 0.0]))
    assert adapt[0] > prior[0] and adapt[2] == pytest.approx(prior[2])
    np.testing.assert_array_equal(model.adapt(prior, data, np.zeros(2)), prior)
    with pytest.raises(ValueError):
        model.adapt(prior, data, np.ones(3))


def test_training_rows_and_slate_support(monkeypatch):
    from scripts.discovery import frontier_real_issue as issue
    from scripts.discovery import frontier_real_model as model

    def labels(_, row):
        assert row in {5, 6}
        z = np.zeros(5, np.int32)
        g = graph(5, [(i, i + 1, 1) for i in range(4)])
        return z, 4 - z - g.sum(1), z.copy(), g

    monkeypatch.setattr(model, "store_columns", lambda: None)
    monkeypatch.setattr(model, "read", labels)
    monkeypatch.setattr(issue, "ROUNDS", 12)
    monkeypatch.setattr(issue, "STEPS", 40)
    monkeypatch.setattr(issue, "grant", lambda: 1)
    f = (5, 12, 0, 0)
    rows = np.array([5, 6])
    q = (f, (5, 13, 0, 0), f)

    def measured(idx):
        assert set(idx) == {0, 1}
        return np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])

    result, stats = issue.issue(rows, np.array([f, f]), measured, q)
    assert stats["owners"] == 3 and stats["formulas"] == 2
    for i in range(3):
        for a in ("prior", "spectral"):
            np.testing.assert_array_equal(
                np.sort(result[a][i]), np.sort(result["optima"][result["group"][i]])
            )
    assert np.all(result["prior"][1] < 0)
    assert result["prior"][0, 0] >= 0
    assert np.all(result["prior"][0] == result["prior"][2])
    assert len(set(result["exact"])) == len(result["exact"])


def test_grade_independent_of_drawing_order_and_multiple_hits():
    from scripts.discovery import frontier_real_grade as grade
    from scripts.discovery import frontier_real_model as model

    z = np.array([0, 0, 2, 1, 0], np.int32)
    g = graph(5, [(0, 2, 2), (0, 3, 1), (0, 1, 1), (3, 4, 1)])
    k = model.key(z, g)
    u, h = grade.recover(k)
    assert model.key(u, h) == k
    np.testing.assert_array_equal(np.sort(search.indices(z, g)), np.sort(search.indices(u, h)))
    assert grade.uniform_hitrate(5, 2, 2) == pytest.approx(0.7)
    assert grade.uniform_hitrate(0, 0, 25) == 0
    assert grade.uniform_hitrate(4, 2, 25) == 1
    for invalid in ([-1, 0], [1, 1], [-2, -1]):
        with pytest.raises(ValueError):
            grade.unpad(np.array(invalid))


def test_no_credit_for_unissued_target():
    from scripts.discovery import frontier_real_grade as grade

    z = np.zeros(4, np.int32)
    g = graph(4, [(0, 1, 1), (0, 2, 1), (0, 3, 1)])
    slate = np.array([[-1, -1]])
    d = dict(group=[0], prior=slate, spectral=slate, initial=slate, skeleton=[], exact=[])
    result = grade.grade_one(d, 0, (z, 4 - g.sum(1), z, g), np.array([]), np.zeros(search.WIDTH))
    assert result["external_target_above_or_equal_25"] == 1
    for level in grade.LEVELS:
        assert result[level + "/issued"] == result[level + "/prior_25"] == 0
