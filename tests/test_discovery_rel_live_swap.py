import numpy as np
import pytest

from scripts.discovery import rel_live_swap as swap


def test_derangement_preserves_mass_neighbors_strata_scan_counts_and_singles():
    groups = ["a", "b", "a", "a", "b", "a", "single"]
    masses = [[102], [111, 113], [77], [101], [112, 114], [78], [31]]
    result, distance = swap.match(groups, masses)
    np.testing.assert_array_equal(result, [3, 4, 5, 0, 1, 2, 6])
    assert distance[6] == 0
    assert distance[2] == pytest.approx(abs(np.log(77) - np.log(78)))
    assert distance[1] == pytest.approx((np.log(112 / 111) + np.log(114 / 113)) / 2)


def test_three_equal_mass_donors_cannot_use_themselves():
    donor, gap = swap.match(["a"] * 3, [[12]] * 3)
    assert (donor != np.arange(3)).all()
    np.testing.assert_array_equal(gap, 0)
    with pytest.raises(ValueError, match="precursor"):
        swap.match(["a"] * 3, [[12], [0], [1]])


def test_family_components_link_a_recipient_to_each_spectrum_reuse():
    from scripts.discovery import rel_live_swap_grade as grade

    donor = np.array([1, 0, 3, 2, 4, 5])
    family = np.array([0, 1, 1, 2, 3, 3])
    result = grade.linked(family, donor)
    assert np.unique(result[:4]).size == np.unique(result[4:]).size == 1
    assert result[3] != result[4]


def test_matching_independently_does_not_assume_true_composition():
    from scripts.discovery import rel_live_swap_grade as grade

    donor = np.array([1, 0, 3, 2, 4, 5])
    family = np.array([0, 1, 1, 2, 3, 3])
    formula = np.array(list("AABCBB"))
    desc, exact = grade.composition(formula, list("aabbcc"), donor, family)
    np.testing.assert_array_equal(exact, [True, True, False, False, False, False])
    assert desc["formula"] == dict(possible=5, distinct_families=5)
    assert desc["matched"] == dict(possible=4, distinct_families=2)
