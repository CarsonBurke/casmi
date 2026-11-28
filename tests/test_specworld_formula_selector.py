import numpy as np
import pytest

from casmi.chem import formula_mass, formula_vector, parse_adduct, parse_formula
from casmi.specworld.formula_selector import (
    FEATURE_NAMES,
    QueryScorer,
    Scan,
    fragment_support,
    ions,
    isotope_ratios,
)
from casmi.specworld.lattice_geometry import LatticeGeometry


@pytest.mark.parametrize("adduct", ["[M+H]+", "[M+Na]+", "[2M+2H]2+", "[M-H]-"])
def test_shared_count_box_reproduces_independent_physics_tic(adduct):
    formulas = ["C3H8O2", "C3H6O2", "C4H8O", "C2H6O2", "C4H6O3"]
    counts = np.array([formula_vector(parse_formula(f)) for f in formulas])
    peaks = np.r_[np.arange(2., 60.), 13.0072764, 14.010630, 31.017841, 33.028405, 40.998190]
    weights = np.arange(1., len(peaks) + 1)
    geometry = LatticeGeometry()
    shared = fragment_support(geometry, counts, adduct, parse_adduct(adduct).n_mol, peaks, weights, 85.)
    expected = []
    for comp in counts:
        edges = geometry.match(comp, adduct, peaks, precursor_mz=85.)
        any_order = np.unique(edges.peak)
        mono = np.unique(edges.peak[edges.order == 0])
        expected.append((weights[any_order].sum() / weights.sum(), weights[mono].sum() / weights.sum(),
                         len(any_order) / len(peaks)))
    np.testing.assert_allclose(shared, expected, atol=1e-14, rtol=0)


def test_plausible_windows_use_observed_adducts_and_keep_missing_envelopes():
    fs = [parse_formula(f) for f in ("C2H6O", "C3H8O", "C4H10O")]
    masses = np.array([formula_mass(f) for f in fs])
    scorer = QueryScorer(masses, np.array([formula_vector(f) for f in fs]))
    sodium = parse_adduct("[M+Na]+").ion_mz(masses[1])
    deprot = parse_adduct("[M-H]-").ion_mz(masses[2])
    a = Scan(np.array([13.0072764]), np.array([8.]), sodium, "[M+Na]+", polarity=1)
    b = Scan(np.array([15.]), np.array([1.]), deprot, "[M-H]-", polarity=-1)
    ids, evidence = scorer.score([a, b])
    np.testing.assert_array_equal(ids, [1, 2])
    np.testing.assert_allclose(evidence[:, FEATURE_NAMES.index("adduct_scan_support")], .5)
    assert np.isnan(evidence[:, FEATURE_NAMES.index("isotope1_abs_log_error")]).all()
    ids, evidence = scorer.score([a, b], neutral_mass=masses[0])
    np.testing.assert_array_equal(ids, [0])
    assert evidence[0, FEATURE_NAMES.index("adduct_scan_support")] == 1


def test_envelope_only_fragment_is_removed_from_every_constituent():
    counts = np.array([formula_vector(parse_formula(f)) for f in ("C2H8O", "CH8O2")])
    carrier = "[M+H]+"
    peak = parse_adduct(carrier).ion_mz(formula_mass(parse_formula("C2H4O2")))
    geometry = LatticeGeometry()
    assert geometry.match(counts.max(axis=0), carrier, np.array([peak])).peak.size > 0
    features = fragment_support(geometry, counts, carrier, 1, np.array([peak]), np.array([1.]), 110.)
    np.testing.assert_array_equal(features, np.zeros((2, 3)))


def test_isotope_windows_follow_charge_and_subtract_local_background():
    peaks = np.array([50., 50.5017, 50.515, 51.003])
    intensities = np.array([100., 23., 3., 6.])
    np.testing.assert_allclose(isotope_ratios(peaks, intensities, 50., 2), [.20, .06])


def test_missing_adduct_fallback_counts_one_isotope_observation_per_scan():
    assert "[M+CHO2]-" in [name for name, _, _ in ions(None, -1)]
    assert all(ion.n_mol > 0 for _, ion, _ in ions("[0M+H]+", 1))
    formula = parse_formula("C3H6O2")
    mass = formula_mass(formula)
    scorer = QueryScorer(np.array([mass]), np.array([formula_vector(formula)]))
    precursor = parse_adduct("[M-H]-").ion_mz(mass)
    scan = Scan(np.array([precursor, precursor + 1.00335]), np.array([100., 10.]), precursor,
                None, polarity=-1, high_res=True)
    ids, evidence = scorer.score([scan], neutral_mass=mass)
    np.testing.assert_array_equal(ids, [0])
    assert evidence[0, FEATURE_NAMES.index("adduct_scan_support")] == 1
    assert evidence[0, FEATURE_NAMES.index("isotope1_observations")] == 1
