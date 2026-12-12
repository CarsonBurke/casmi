import numpy as np
import pytest
from scipy.optimize import check_grad
from scipy.special import logsumexp

from scripts.discovery import reference_odds as model
from scripts.discovery import reference_odds_fit as fit
from scripts.discovery import reference_odds_issue as issue


def encoded(i):
    link = np.array([0, 0, 0, 1])[i]
    scan = np.array([33, 33, 55, 66])[i]
    donor = np.array([1, 2, 1, 4])[i]
    values = np.array(
        [[0.8, 0.8, 9, 5, 1, 1], [0.7, 0.7, 8, 5, 3, 1], [0.6, 0.6, 7, 5, 4, 1], [0.2, 0.1, 5, 4, -4, 0]]
    )[i]
    lengths = np.full(len(i), 20)
    return model.encode(link, scan, donor, values, lengths, lengths)


def test_encoding_set_and_answer_deletion():
    features = encoded(np.arange(4))
    assert features.shape == (2, 36)
    np.testing.assert_allclose(encoded([2, 3, 0, 1]), features)
    np.testing.assert_array_equal(encoded([0, 1, 2]), features[:1])
    # Best two disjoint edges may both contact the overall winner.
    assert features[0, 30] == pytest.approx(0.6 * np.log(6))
    assert features[1, 30] == 0


def test_no_copied_source_candidates():
    owner = np.array([0, 0, 0, 1, 1, 1, 2])
    src = np.array([2, 1, 1, 1, 3, 3, 1])
    chosen, held, many, take = fit.queries(owner, src)
    np.testing.assert_array_equal(chosen, [0, 1, 2])
    np.testing.assert_array_equal(many, [True, True, False])
    np.testing.assert_array_equal(held, [1, 1, 1])
    np.testing.assert_array_equal(take, [1, 2, 3, 6])


def test_natural_no_match_and_deleted_answer_gradient():
    x = np.c_[np.ones(5), np.arange(5)]
    who = np.array([1, 1, 1, 3, 4])
    truth = np.array([True, False, False, True, False])
    fn = model.grouped_objective(x, who, truth, 0.0)
    b = np.array([0.7, -0.3])
    p = x @ b
    # Two positives at full weight, one natural null and one deleted-positive rival view.
    expected = (
        np.log1p(np.exp(p[:3]).mean())
        - p[0]
        + np.log(3)
        + np.log1p(np.exp(p[3]))
        - p[3]
        + np.log1p(np.exp(p[4]))
        + np.log1p(np.exp(p[1:3]).mean())
    )
    assert fn(b)[0] == pytest.approx(expected)
    assert check_grad(lambda v: fn(v)[0], lambda v: fn(v)[1], b) < 1.0e-6
    fn(np.array([1000.0, -5000.0]))
    with pytest.raises(ValueError, match="bad grouped targets"):
        model.grouped_objective(x, who, ~truth, 0.0)


def test_likelihood_prior_does_not_reuse_an_absent_slot():
    loglr, total = model.access(np.array([1, 1, 2]), np.log([2.0, 6.0, 4.0]), 4)
    np.testing.assert_allclose(np.exp(loglr), [1, 3, 4])
    np.testing.assert_allclose(np.exp(total), [0, 4, 4, 0])
    assert np.exp(model.logit(0.2)) == pytest.approx(0.25)


def test_sparse_early_equal_to_dense_with_aliases_and_late():
    energy = np.array([3.0, 2.0, 1.0, 0.0, 0.0, -1.0])
    pos = np.array([25, 24, 23])
    key = np.array([9, 9, 8])
    log_lr = np.log([15, 15, 20])
    old = np.array([20, 21, 22])
    z = logsumexp(energy)
    fresh, score = issue.update(old, energy, 20, pos, key, log_lr, z, 0.2, 3)
    dense = np.exp(energy - z)
    dense[pos - 20] += 0.25 * np.exp(log_lr)
    dense[5] = 0
    selected = np.argsort(-dense, kind="stable")[:3]
    np.testing.assert_array_equal(fresh, selected + 20)
    np.testing.assert_allclose(score, np.log(dense[selected]) + z)
    late, late_score = issue.update(old, energy, 20, pos, key, log_lr, z, 0.2, 3, late=True)
    np.testing.assert_array_equal(late, old)
    np.testing.assert_array_equal(late_score, energy[:3])


def test_exact_nonnegative_updates_across_ties_and_roster_sizes():
    rng = np.random.default_rng(13)
    for n in (2, 15, 99):
        values = rng.integers(-2, 2, size=n).astype(float)
        z = logsumexp(values)
        old = np.argsort(-values, kind="stable")[:6]
        for pos in (np.empty(0, int), rng.permutation(n)[: n // 2], np.arange(n)):
            increments = rng.normal(size=len(pos))
            selected, x = issue.update(old, values, 0, pos, pos, increments, z, 0.2, 6)
            exact = values.copy()
            exact[pos] = np.logaddexp(values[pos], z + model.logit(0.2) + increments)
            wanted = np.argsort(-exact, kind="stable")[:6]
            np.testing.assert_array_equal(selected, wanted)
            np.testing.assert_array_equal(x, exact[wanted])
