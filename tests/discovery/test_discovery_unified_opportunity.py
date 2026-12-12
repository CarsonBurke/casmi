import itertools

import numpy as np
import pytest
from scipy.special import logit

from scripts.discovery import unified_opportunity as h


def test_weighted_crossings_equal_every_literal_rr_change():
    a, b = np.array([7.0, 2.0, -3.0]), np.array([5.0, 1.0, 0.0, -4.0])

    def direct(t, q):
        v = np.r_[a, b + t]
        if not q.any():
            return 0.0
        rank = 1 + (v[~q] > v[q].max()).sum()
        return 1 / rank if rank <= 25 else 0

    for i, j in itertools.product(range(-1, len(a)), range(-1, len(b))):
        truth = np.r_[np.arange(len(a)) == i, np.arange(len(b)) == j]
        offset, label, cost = h.cells(a, b, truth)
        for t in np.arange(-20.0, 21.0) + 0.25:
            reward = (cost * (2 * label - 1)) @ (offset + t > 0)
            assert reward == pytest.approx(direct(t, truth) - direct(-30, truth))


def test_includes_paid_boundary_and_empty_route():
    a = -np.arange(26.0)
    b = np.array([0.0])
    truth = np.arange(27) == 24
    x, t, w = h.cells(a, b, truth)
    assert tuple(w) == (0.04,) and x[0] == 24 and t[0] == 0
    x, t, w = h.cells(a, b[:0], truth[:-1])
    assert not len(x) + len(t) + len(w)
    for odds in (-1e3, 1e3):
        scores = h.merge(*[h.base.normalize(z)[0] for z in (a, b)], odds)
        assert np.isfinite(scores).all() and np.exp(scores).sum() == pytest.approx(1.0)


def test_library_exclusion_is_union_and_purges_every_sibling():
    family = np.array([1, 2, 3, 4, 2, 6])
    libs = [("a",), ("a", "b"), ("b", "d"), ("c",), ("z",), ("q",)]
    parts = list(h.splits(family, libs))
    _, _, fit, test = next(x for x in parts if x[:2] == ("library", "a+b"))
    np.testing.assert_array_equal(np.flatnonzero(test), [1])
    np.testing.assert_array_equal(np.flatnonzero(fit), [3, 5])


def test_training_never_reads_receiver_answers_or_complement_weights():
    n = 30
    features = np.c_[np.sin(np.arange(n)), np.ones(n)]
    missing = np.arange(n) % 3 == 1

    def train(target):
        return h.Training.from_rows(
            features, target, [(np.array([0.2]), np.array([m]), np.array([0.5])) for m in target]
        )

    test = np.arange(n) % 5 == 0
    a, ra = h.fit_predict(train(missing), ~test, test, 0.15)
    b, rb = h.fit_predict(train(missing ^ test), ~test, test, 0.15)
    np.testing.assert_array_equal(a, b)
    assert ra == rb
    pred, info = h.fit_predict(train(missing), ~test & ~missing, test, 0.15)
    assert info["fallback"] and (pred == logit(0.15)).all()


def test_decisions_differ_when_unreachable_targets_have_no_crossings():
    n = 40
    features = np.zeros((n, 1))
    missing = np.arange(n) % 2 == 1
    empty = (np.zeros(0),) * 3
    crossing = (np.zeros(1), np.zeros(1), np.array([0.5]))
    data = h.Training.from_rows(features, missing, [empty if m else crossing for m in missing])
    test = np.arange(n) < 2
    pred, _ = h.fit_predict(data, ~test, test, 0.5)
    assert np.max(abs(pred[:, 0])) < 1e-8 and (pred[:, 1] < 0).all()
    with pytest.raises(ValueError):
        h.fit_predict(data, ~test, ~test, 0.5)
