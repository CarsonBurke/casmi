"""Small physical controls for the measurement-only center and the separate judge."""

from dataclasses import replace

import numpy as np
import pytest

from casmi.chem import formula_mass, parse_adduct, parse_formula
from casmi.v32.input import CleanQueryBag, CleanScan
from scripts.discovery.precursor_rescue import (
    ISO_HAL_SHIFT,
    LOSSES,
    Catalogue,
    classify,
    interpretations,
    oracle,
    propose,
    rounding_compatible,
)


def _bag(pmz, peaks, adduct="[M+H]+"):
    mz, intensity = np.asarray(sorted(peaks), dtype=float).T
    scan = CleanScan(mz, intensity, mz, intensity, pmz, adduct, (), "qtof")
    return CleanQueryBag("opaque", (scan,), pmz, parse_adduct(adduct).neutral_mass(pmz), adduct, "qtof")


def test_disagreement_requires_independent_loss_support_or_intact_ion():
    pmz = 301.0
    root = pmz + 0.225
    loss = root - LOSSES["H2O"]
    assert propose(_bag(pmz, [(loss, 0.5), (loss + 0.001, 0.9), (root, 0.019)])) is None
    bag = _bag(pmz, [(loss, 0.5), (root - LOSSES["CO2"], 0.4), (pmz, 0.95)])
    prediction = propose(bag)
    assert prediction.anchors == ("CO2", "H2O")
    assert prediction.change == pytest.approx(0.225)
    assert (prediction.center + prediction.mirror) / 2 == pytest.approx(bag.neutral_mass)
    # Predictions cannot depend on any part of a query or molecule ID.
    assert propose(replace(bag, molecule_id="different")) == prediction
    assert propose(_bag(pmz, [(pmz + 0.501, 1.0)])) is None


def test_bag_votes_never_multiply_an_anchor_across_repeated_scans():
    scan1 = _bag(301, [(301.2, 1.0)])
    scan2 = _bag(301, [(301.3, 0.3), (301.3 - LOSSES["CO"], 0.3)])
    prediction = propose(replace(scan1, scans=scan1.scans * 3 + scan2.scans))
    assert prediction.scan == 3
    assert prediction.change == pytest.approx(0.3)


def test_union_counts_overlapping_windows_once_and_removes_all_masked_rows():
    db = Catalogue(
        np.array([99.996, 100.0, 100.004, 100.008]), np.array([0, 1, 5, 7, 9]), np.array([3, 5, 6])
    )
    assert db.count([100.0]) == 4
    assert db.count([100.004, 100.0, 100.0]) == 6
    assert db.count([100.0, 300.0]) == 4
    assert db.count([]) == 0


def test_weak_ion_is_a_diagnostic_bound_without_blind_support():
    atoms = parse_formula("C12H12O6")
    ion = parse_adduct("[M+H]+")
    root = ion.ion_mz(formula_mass(atoms))
    bag = _bag(root + 0.11, [(root, 0.01), (77.05, 1.0)])
    assert propose(bag) is None
    report = oracle(bag, atoms, [ion], None)
    assert report["peak_formula"] and report["joint_oracle"] and not report["recorded_oracle"]
    assert report["best_source"] == "peak"


def test_same_polarity_ion_and_isotope_requires_compatible_composition():
    atoms = parse_formula("C11H9Br2N5O2")
    ion = parse_adduct("[M+Na]+")
    mz = ion.ion_mz(formula_mass(atoms)) + ISO_HAL_SHIFT
    bag = _bag(mz, [(77.05, 1.0)])
    report = oracle(bag, atoms, [ion, parse_adduct("[M+H]+")], None)
    assert report["recorded_oracle"] and not report["carrier_formula"] and not report["isotope_formula"]
    assert not any("halogen" in k for k, _ in interpretations(parse_formula("C6H6"), ion))
    assert not list(interpretations(parse_formula("C6H6"), parse_adduct("[M-H2O+H]+")))
    negative = parse_adduct("[M-H]-")
    wrong = _bag(negative.ion_mz(formula_mass(atoms)), [(77.05, 1.0)])
    assert not oracle(wrong, atoms, [negative, ion], None)["joint_oracle"]


def test_rounded_display_is_only_an_opportunity_bound():
    bag = _bag(301.0, [(101.0, 1.0)])
    assert rounding_compatible(bag.scans[0], bag.neutral_mass + 0.20)
    assert not rounding_compatible(bag.scans[0], bag.neutral_mass + 0.51)
    assert not rounding_compatible(replace(bag.scans[0], precursor_mz=301.025), bag.neutral_mass + 0.0265)
    assert classify(dict(final_primary=True, declared_formula=False)) == "canonical key already present"
    assert classify(dict(final_primary=False, final_hit=True)) == "retained by existing alternate"


def test_new_blind_center_reuses_production_halogen_restriction():
    from casmi.chem import formula_vector
    from scripts.discovery.precursor_rescue_keys import Target, extended

    atoms = parse_formula("C11H9Br2N5O2")
    ion = parse_adduct("[M+H]+")
    neutral = formula_mass(atoms)
    mass = ion.ion_mz(neutral) + ISO_HAL_SHIFT
    bag = _bag(mass + 0.052, [(mass, 0.4)])
    prediction = propose(bag)
    target = Target([(neutral, formula_vector(atoms))], [])
    assert [h.hyp_type for h in extended(bag, prediction) if target.eligible(h)] == ["iso_m2_hal"]
    assert not any(target.eligible(h) for h in extended(bag, prediction, reflected=True))
    assert extended(bag, None) == []


def test_sparse_canonical_identity_overrides_conflicting_source_spelling():
    from types import SimpleNamespace

    from casmi.chem import formula_vector
    from scripts.discovery.precursor_rescue_keys import nominations

    atoms = parse_formula("C11H9Br2N5O2")
    index = SimpleNamespace(
        group_mass=np.array([formula_mass(atoms)]),
        group_formula=np.array([formula_vector(atoms)]),
        group_off=np.array([0, 4]),
        ik14=np.array([b"A", b"B", b"A", b"X"]),
        key_rows=np.array([0, 1]),
        key=np.array([b"X", b"A"]),
    )
    assert nominations(index, atoms, [b"A"]) == (4, [1], [2])
    assert nominations(index, atoms, [b"A"], aliases=True) == (4, [1], [2, 3])
