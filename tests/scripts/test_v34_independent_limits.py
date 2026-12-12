"""Independent small-case checks for the retrospective Direct limits."""

from itertools import product

import numpy as np
import pytest

from scripts.v34.rank_limits import limits, value


def test_rank_25_tie_charges_one_owner_once_at_the_original_mixture():
    # Two distinct owners. The masked answer can move from 27 to a tie for
    # 25th/26th place. An unrelated swap on its own slate gets no credit.
    scores = np.r_[np.arange(25.0, 1, -1), 1.0, 1.0, 0.0, 8.0, 3.0]
    fixed = dict(
        score=scores,
        start=np.array([0, 27]),
        prior_rr=np.array([0.0, 1.0]),
        weight=np.array([0.15, 0.85]),
        truth=np.isin(np.arange(len(scores)), [26, 27]),
    )
    pairs = np.array([[0, 24, 26], [1, 27, 28], [0, 0, 1]])
    gain = value(fixed, pairs)
    np.testing.assert_allclose(gain, [0.15 / 50, -0.85 / 2, 0], atol=1e-14, rtol=0)
    # Eligibility acts on interventions only. A smaller support must not
    # rescale the eligible owner's contribution or borrow another slot.
    np.testing.assert_array_equal(value(fixed, pairs[:1]), gain[:1])
    with pytest.raises(ValueError, match="slot"):
        value(fixed, np.array([[0, 24, 28]]))


def test_monotone_and_linear_bounds_equal_exhaustive_legal_flip_sets():
    gap = np.array([1.0, 1, 2, 3, 2, 4, 4, 6])
    ion = np.array([-1.0, -1, -2, -4, -3, -2, 0, 1])
    gain = np.array([4.0, -6, 3, -5, 2, 1, 8, -9]) / 100
    source = np.array([True, False, True, True, False, False, False, True])
    # Enumerate admissible decisions directly. For a common coefficient
    # every point with a smaller or equal required coefficient must flip.
    choices = np.array(list(product([False, True], repeat=len(gap))))
    choices = choices[~choices[:, ion >= 0].any(axis=1)]
    dominates = (gap[:, None] >= gap) & (ion[:, None] >= ion)
    ratio = gap / np.where(ion < 0, -ion, np.inf)

    def oracle(implies):
        forbidden = choices[:, :, None] & ~choices[:, None, :] & implies
        return (choices[~forbidden.any(axis=(1, 2))] @ gain).max()

    actual = limits(gap, ion, gain, source)
    assert actual["linear"]["max_gain"] == pytest.approx(oracle((ratio[:, None] >= ratio) & (ion < 0)))
    assert actual["monotone"] == pytest.approx(oracle(dominates))
    assert actual["by_source"] == pytest.approx(oracle(dominates & (source[:, None] == source)))
    assert actual["signed_perfect"] == pytest.approx(0.1)
    assert actual["all_perfect"] == pytest.approx(0.18)
