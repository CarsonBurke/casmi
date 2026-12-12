import numpy as np
import pytest

from casmi.inverse import completion_calibration as c


def feature(i):
    raw = np.array([2.0, 4.0, 0.5]) + i / 10
    duplicate = np.array([False, True, False])
    mass = np.array([[0.3, 0.4, 2], [0.2, 0.2, 1], [0.1, 0.1, 1]])
    return c.observations(np.array([1.0, 2.0]), raw, np.array([0.0, 9.0, 2.0]), mass, duplicate)


def test_prior_shift_and_exact_conservation():
    x, db, q = feature(4)
    np.testing.assert_allclose([np.exp(db).sum(), np.exp(q).sum()], [1.0, 1.0])
    assert q.argmax() == 1
    assert x[8] == pytest.approx(0.4)
    pred = np.array([np.log(2.0), 0.4])
    np.testing.assert_allclose(np.exp(c.events(pred, 0.2)), [2 / 3, 0.4 / 3, 0.6 / 3])
    np.testing.assert_allclose(np.exp(c.events(pred, 0.5)), [1 / 3, 0.8 / 3, 1.2 / 3])


def test_likelihood_weights_exclude_held_observations_and_labels():
    x = np.stack([feature(i)[0] for i in range(12)])
    missing = np.arange(10) % 2 == 0
    reached = np.arange(10) % 4 == 0
    fit = np.arange(12) < 8
    a, first = c.held_logits(x, missing, reached, fit, ~fit)
    missing[8:] = ~missing[8:]
    reached[8:] = ~reached[8:]
    b, _ = c.held_logits(x, missing, reached, fit, ~fit)
    np.testing.assert_array_equal(a, b)
    # Additional unlabelled recipients can change their own evidence only.
    x[-1] = 1e4
    x[-1, 8] = 0.2
    d, last = c.held_logits(x, missing, reached, fit, ~fit)
    np.testing.assert_array_equal(a[:-1], d[:-1])
    assert first.keys() == last.keys() == {"partition", "comparative", "reach"}
    for k in first:
        np.testing.assert_array_equal(first[k].weight, last[k].weight)
    with pytest.raises(ValueError):
        c.held_logits(x, missing, reached, fit, fit)
    with pytest.raises(ValueError):
        c.held_logits(x, missing, reached, ~fit, fit)


def test_unavailable_outcomes_and_one_class_fallback():
    x, _, q = c.observations(
        np.array([1.0]), np.array([2.0]), np.zeros(1), np.array([[0.3, 0.4, 2]]), np.array([True])
    )
    assert not len(q)
    f = np.array([True, False])
    predictions, models = c.held_logits(np.stack((x, x)), np.array([True]), np.array([False]), f, ~f)
    assert not models
    np.testing.assert_allclose(np.exp(c.events(predictions, 0.2)), np.tile([0.8, 0, 0.2], (1, 4, 1)))


def test_balancing_removes_empirical_prior():
    y = np.arange(30) % 3 == 0
    x = np.ones((len(y), 2))
    result = c.Likelihood.fit(x, y, balanced=True)
    np.testing.assert_allclose(result.logits(x), 0, atol=1e-12)


@pytest.mark.parametrize("answer,hit", [(1, True), (-1, True), (0, False), (-1, False)])
def test_full_order_grid_reproduces_scalar_tie_logic(answer, hit):
    from scripts.discovery import rel_completion_calibration_grade as judge

    events = c.events(np.array([[[0.0, 0.2], [0.0, 1.0]], [[1.0, 0.3], [-2.0, 0.87]]]), 0.5)
    db = np.log([0.25, 0.25, 0.5])
    novel = np.log([0.5, 0.25, 0.25])
    hits = np.array([False, hit, False])
    values = judge.ranks(db, novel, answer, hits, events)
    target = np.r_[np.arange(len(db)) == answer, hits]
    for i in range(2):
        for j in range(2):
            mass = events[i, j]
            expected = judge.grade.rank(np.r_[db + mass[0], novel + mass[1]], target)
            assert values[i, j].tolist() == list(expected)
