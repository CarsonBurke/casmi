import numpy as np
import pytest

from casmi.inverse.fragments import alternatives, match_fragments
from casmi.studies.inverse_architecture_audit import (
    capacity_report,
    energy_signature,
    exact_peak_evidence,
    heavy_composition,
    paired_precision,
)


def test_union_of_ties_is_not_an_explanation_and_matches_control():
    masses = np.array([10.0, 10.0, 20.0])
    cuts = np.array([1, 1, 0], np.uint8)
    masks = np.array([[1, 0], [2, 0], [3, 0]], np.uint64)
    mz = np.array([10.0, 20.0, 99.0])
    deltas = np.array([0.0, np.nan])
    result = exact_peak_evidence(masses, cuts, masks, mz, deltas)
    np.testing.assert_array_equal(result[0], [2, 2, 2, 2, 1, 1, 0])
    np.testing.assert_array_equal(result[1], [1, 1, 1, 2, 2, 2, 1])
    assert not result[2].any()
    code = np.zeros((1, 3), np.int16)
    union = np.zeros((1, 3, 2), np.uint64)
    stat = np.zeros((1, 3, 3), np.float32)
    match_fragments(np.array([0, 3]), masses, cuts, masks, np.array([0]), np.array([0]),
                    mz[None], np.array([3]), deltas[None], code, union, stat)
    np.testing.assert_allclose(np.expm1(stat[0, :, 0]), result[:, 0], atol=1e-6)
    np.testing.assert_array_equal(union[0, :, 0], [3, 3, 0])
    packed = alternatives((np.array([0, 3]), masses, cuts, masks), np.array([0]), np.array([0]),
                          mz[None], np.array([3]), deltas[None], 1)
    np.testing.assert_array_equal(packed["count"][0], result[:, 1])


def test_duplicate_same_explanation_is_deduplicated_but_ion_states_are_distinct():
    result = exact_peak_evidence(np.array([10., 10.]), np.array([0, 0], np.uint8),
                                 np.array([[1, 0], [1, 0]], np.uint64),
                                 np.array([10.]), np.array([0., 0.]))
    np.testing.assert_array_equal(result[0], [4, 2, 1, 1, 1, 1, 1])


def test_higher_penalty_match_does_not_inflate_best_union():
    result = exact_peak_evidence(np.array([10., 10.]), np.array([0, 1], np.uint8),
                                 np.array([[1, 0], [2, 0]], np.uint64),
                                 np.array([10.]), np.array([0., np.nan]))
    np.testing.assert_array_equal(result[0], [2, 1, 1, 1, 1, 1, 1])


def test_capacity_reports_global_coverage_not_average_per_pair():
    report = capacity_report(np.array([0, 1, 257]), capacities=(128, 256))
    assert report["capacities"]["128"]["overflow_pairs"] == 1
    assert report["capacities"]["128"]["retained_explanation_fraction"] == pytest.approx(129 / 258)
    assert capacity_report(np.array([], dtype=int))["capacities"]["128"]["retained_explanation_fraction"] == 1


def test_energy_summary_collision_preserves_different_recorded_sets():
    first, summary = energy_signature([10., 20., 30., np.nan])
    second, other = energy_signature([10., 15., 25., 30.])
    assert summary == other
    assert first != second
    assert energy_signature([np.nan]) == ((), None)


def test_prospective_precision_does_not_claim_paired_empirical_variance():
    result = paired_precision({"npC2": 50, "npC3": 50, "pubC2": 100, "pubC3": 100})
    assert result["paired_difference_sd_upper_bound"] > 0.01
    with pytest.raises(ValueError):
        paired_precision({"npC2": 0})


def test_identity_prefilter_retains_protonation_equivalents():
    assert heavy_composition("CH5N") == heavy_composition("CH6N+")
    assert heavy_composition("C2H4O2") == heavy_composition("C2H3O2-")
    assert heavy_composition("CH5N") != heavy_composition("CH4O")
