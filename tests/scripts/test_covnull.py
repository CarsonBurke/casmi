"""covnull: the size-matched null is the exact expectation of the sampled one, and coverage is npchem's reach."""

import sys
from math import comb
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/ranker"))
covnull = pytest.importorskip("covnull")


def test_miss_probability_is_the_hypergeometric_zero():
    r = np.array([0, 1, 3, 7, 10])
    got = covnull.miss_probability(10, r, 3)
    np.testing.assert_allclose(got, [comb(10 - x, 3) / comb(10, 3) for x in r], atol=1e-12)


def test_the_null_is_the_expected_coverage_of_random_formulas():
    rng = np.random.default_rng(0)
    sub_mass = np.sort(rng.uniform(40, 400, 300))
    deltas = np.array([1.00728, np.nan])
    mz = np.concatenate([rng.choice(sub_mass, 12) + 1.00728 + rng.integers(-3, 4, 12) * covnull.M_H,
                         rng.uniform(40, 400, 8)])
    w = rng.uniform(0.5, 2, len(mz))
    n = 40
    r = covnull.reach_counts(sub_mass, deltas, mz)
    analytic = (w * (1 - covnull.miss_probability(len(sub_mass), r, n))).sum() / w.sum()
    draws = [(w * covnull.reached(covnull.ion_masses(sub_mass[rng.choice(len(sub_mass), n, replace=False)], deltas),
                                  mz)).sum() / w.sum() for _ in range(4000)]
    assert abs(np.mean(draws) - analytic) < 3 * np.std(draws) / np.sqrt(len(draws))
    assert covnull.reached(covnull.ion_masses(sub_mass, deltas), mz)[:12].all()
