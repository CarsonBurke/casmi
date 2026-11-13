"""Pure-math counterexamples for the archived target and the version2 correction."""
import pytest

from casmi.studies.v4_bin_phase_audit import pair_case, unobserved_phase_audit


def test_centroid_delta_target_can_reverse_fixed_ion_preference_at_boundary():
    common = {"sigma": .0009925392267276156, "width": .01, "phase": 0., "smoothed_target": False}
    below = pair_case(**common, observation=100-1e-6)
    above = pair_case(**common, observation=100+1e-6)
    assert below["continuous_true_minus_rival_log_density"] > 2
    assert above["continuous_true_minus_rival_log_density"] > 2
    assert below["true_minus_rival_neg_js"] > .4
    assert above["true_minus_rival_neg_js"] < -.2
    assert below["true_minus_rival_neg_reverse_kl"] > 7
    assert above["true_minus_rival_neg_reverse_kl"] < -6


def test_gaussian_target_corrects_boundary_direction_but_not_grid_resolution():
    common = {"sigma": .0009925392267276156, "width": .01, "smoothed_target": True}
    edge = [pair_case(**common, phase=0., observation=100+jitter) for jitter in (-1e-6, 1e-6)]
    interior = pair_case(**common, phase=.005, observation=100+1e-6)
    assert all(row["true_minus_rival_neg_js"] > .17 for row in edge)
    assert all(row["true_minus_rival_neg_reverse_kl"] > .58 for row in edge)
    # Smoothing fixes this directional counterexample; a coarse finite partition
    # still changes the amount of distinguishable evidence across grid phases.
    assert 0 < interior["true_minus_rival_neg_js"] < .01


def test_missing_physical_ion_retains_mass_but_bin_concentration_depends_on_phase():
    result = unobserved_phase_audit(sigma=.0009925392267276156)
    assert all(row["unobserved_total"] == pytest.approx(.45) for row in result["phases"])
    assert result["range"]["unobserved_l2"]["max_over_min"] == pytest.approx(2., abs=3e-6)
    assert result["range"]["unobserved_max"]["max_over_min"] == pytest.approx(2., abs=2e-6)
    assert result["range"]["unobserved_hurdle"]["max_over_min"] > 1.22
