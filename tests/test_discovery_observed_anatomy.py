"""Exact count controls used for the exposed source audit."""

from itertools import combinations, permutations

import numpy as np
import pytest

from scripts.discovery.observed_anatomy import sample_rr


@pytest.mark.parametrize("k", [0, 1, 3, 5, 9])
def test_exact_random_panel_rr(k):
    rivals = [0, 1, 1, 2, 2, 2]
    truth = 1
    rewards = []
    for subset in combinations(rivals, min(k, len(rivals))):
        tied = [x for x in subset if x == truth]
        above = sum(x > truth for x in subset)
        group = range(len(tied) + 1)
        rewards.append(np.mean([1 / (above + order.index(0) + 1) for order in permutations(group)]))
    actual = sample_rr(np.array([7, 1]), np.array([3, 0]), np.array([2, 0]), k)
    np.testing.assert_allclose(actual, [np.mean(rewards), 1.0])


def test_paid_cutoff_in_uniform_control():
    v = sample_rr(np.array([90, 70]), np.array([89, 24]), np.array([0, 1]), 200)
    np.testing.assert_allclose(v, [0, 1 / 50])
