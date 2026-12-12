from types import SimpleNamespace

import numpy as np
from scipy.special import logsumexp

from scripts.discovery import rival_offset_fit as fit


def test_source_redistribution_and_shift_invariance():
    db = np.array([[0.0, -1.0], [-2.0, 0.0]])
    h = np.array([[4.0, -15.0], [-3.0, 2.0]])
    odds = np.array([0.2, -1.3])
    result = fit.source(odds, db, h)
    np.testing.assert_allclose(logsumexp(result, 1) - logsumexp(db, 1), odds)
    np.testing.assert_allclose(fit.source(odds, db + 23, h - 61), result + 23)
    np.testing.assert_allclose(np.diff(result), np.diff(h))


def test_every_training_example_has_zero_same_family_or_held_donors():
    family = np.repeat(np.arange(1000), 3)
    fold = family % 4 + 1
    held = family % 11 == 0
    x = SimpleNamespace(family=family, fold=fold, held=held)
    seen = np.zeros(len(family), int)
    for route, k, train, take in fit.partitions(x):
        seen[take] += 1
        assert np.all(fold[take] == route) and np.all(fold[train] == route)
        assert np.all(held[take] == (k == 4))
        assert not held[train].any()
        assert not np.isin(family[take], family[train]).any()
    assert (seen == 1).all()


def test_choice_objective_ignores_padding_and_order():
    f = np.array([[[0.0, 1.0], [1.0, 2.0], [0.0, 1.0]], [[2.0, 1.0], [1.0, 0.0], [3.0, 2.0]]])
    mask = np.array([[1, 1, 0], [1, 1, 0]], bool)
    target = np.array([1, 0])
    before = fit.fit_choice(f, mask, target)
    f[:, 2] = 1e6
    after = fit.fit_choice(f[:, ::-1], mask[:, ::-1], 2 - target)
    np.testing.assert_allclose(before, after)
