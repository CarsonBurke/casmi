"""Literal-subset and derivative checks, independent of the count-state formulas."""

import itertools
from collections import Counter

import numpy as np
import pytest

from scripts.discovery import catalogue_uncertainty_audit as audit


def literal(logits, size):
    exact, *drawn = np.exp(logits)
    k = len(drawn)
    z = exact + size * np.mean(drawn)
    v = size * (size - k) * np.var(drawn, ddof=1) / k
    return np.array([np.log(z), np.log(z) + 0.5 * v / z**2, np.log(z * z + v) / 2])


def test_differentiate_three_normalizers_and_centered_variance():
    logits = np.array([0.3, 1.1, -2.3, 0.0, 1.8, -1.2])
    size = 73
    weights = np.exp(logits)
    loss, deriv = audit.normalizers(weights[0], weights[1:], size, np.ones((1, 5), dtype=int))
    np.testing.assert_allclose(loss[0], literal(logits, size), atol=2e-15)
    eps = 1e-5
    by_logit = np.array(
        [
            (literal(logits + row, size) - literal(logits - row, size)) / (2 * eps)
            for row in eps * np.eye(len(logits))
        ]
    )
    np.testing.assert_allclose(deriv[0], by_logit.T, atol=2e-10, rtol=0)
    np.testing.assert_allclose(deriv[0].sum(axis=-1), 1.0)


def test_conditional_overlap_distribution_and_per_logit_mse_match_literal_subsets():
    case = audit.Population(6, 2, 4.0, 1.0)
    # Eight competing identities include two exact leaders. A five-row
    # catalogue draw can leave three, four or five residual alternatives.
    competitors = list(itertools.combinations(range(8), 5))
    counts, p = audit.distribution(6, 2, head=2, draws=5)
    observed = Counter()
    desired = np.array([1, 2, 2, 0.25, 0.25, 0.25, 0.25]) / 6
    losses, gradients = [], []
    for draw in competitors:
        cols = np.array([0] + [i - 1 for i in draw if i >= 2])
        observed[(sum(i in (2, 3) for i in draw), sum(i >= 4 for i in draw))] += 1
        logits = np.log(desired[cols] * 6)
        grad = np.zeros((3, 7))
        for column, row in zip(cols, 1e-5 * np.eye(len(cols)), strict=True):
            grad[:, column] = (literal(logits + row, 6) - literal(logits - row, 6)) / (2e-5)
        gradients.append(grad)
        losses.append(literal(logits, 6))
    assert set(observed) == set(map(tuple, counts))
    for state, prob in zip(counts, p, strict=True):
        assert prob == pytest.approx(observed[tuple(state)] / len(competitors))
    metrics = audit.summarize(case, head=2, draws=5)
    bias = np.abs(np.mean(gradients, axis=0) - desired).sum(axis=1)
    mse = np.mean(((np.array(gradients) - desired) ** 2).sum(axis=-1), axis=0)
    np.testing.assert_allclose(metrics["log_error"], np.mean(losses, axis=0) - np.log(6), atol=2e-14)
    np.testing.assert_allclose(metrics["bias_l1"], bias, atol=2e-10)
    np.testing.assert_allclose(metrics["mse"], mse, atol=2e-10)


@pytest.mark.parametrize("size", [0, 1, 6, 24, 1024])
def test_uniform_or_exhausted_masses_have_no_uncertainty(size):
    counts = np.array([[min(size, 24)]])
    loss, grad = audit.normalizers(1.0, [0.5], size, counts)
    np.testing.assert_allclose(loss, np.log(1 + 0.5 * size))
    np.testing.assert_allclose(grad[0, :, 0], 1 / (1 + 0.5 * size))
    np.testing.assert_allclose(grad[0, :, 1] * counts[0, 0], 0.5 * size / (1 + 0.5 * size))


def test_single_outlier_exposes_weak_sign_reversal_and_tied_rival_ceiling():
    _, deriv = audit.normalizers(1.0, [1.0, 1e-6], 10_000, np.array([[1, 31]]))
    assert deriv[0, 1, 2] < 0 < deriv[0, 2, 2]
    ratio = audit.summarize(audit.Population(10000, 1, 1, 0.009999))["strongest_fraction"][2]
    assert 0 < ratio <= (32 / 10008) * 2.009999


@pytest.mark.parametrize("missing", [0, 1, 33])
def test_unsupported_counts_raise(missing):
    with pytest.raises(ValueError, match="sample size"):
        audit.normalizers(1.0, [1.0], 32, np.array([[missing]]))
