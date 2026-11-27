import itertools

import numpy as np

from casmi.chem import ELECTRON, ELEMENT_MASSES, MONOISOTOPIC, formula_vector, parse_formula
from scripts.multistep_tic.formula import neutral_products, subformula_support


def counts(formula):
    return formula_vector(parse_formula(formula))


def test_loss_vectors_require_atoms_and_keep_unrelated_rows_empty():
    rows = np.array([counts("C7H12O6"), counts("C2H4"), counts("CH2O")])
    out = neutral_products(rows)
    np.testing.assert_array_equal(out["h2o"], [counts("C7H10O5"), counts("C")])
    np.testing.assert_array_equal(out["co"], [counts("C6H12O5"), counts("H2")])
    np.testing.assert_array_equal(out["ch2o"], [counts("C6H10O5")])
    np.testing.assert_array_equal(out["c2h4"], [counts("C5H8O6")])
    np.testing.assert_array_equal(out["h2_gain"], [counts("C7H14O6"), counts("C2H6"), counts("CH4O")])
    np.testing.assert_array_equal(out["hexose_residue"], [counts("CH2O")])
    assert not len(out["nh3"])


def test_formula_box_matches_exhaustive_ions_and_precursor_cap():
    parent = counts("C2H4O")
    sodium = MONOISOTOPIC["Na"]
    hydrogen = MONOISOTOPIC["H"]
    formulas = np.array([counts("C") * c + counts("H") * h + counts("O") * o
                         for c, h, o in itertools.product(range(3), range(5), range(2))])
    monomers = formulas @ ELEMENT_MASSES
    ions = np.r_[monomers + hydrogen - ELECTRON, monomers + sodium - ELECTRON]
    precursor = 51.
    tolerance = .001
    peaks = np.r_[ions, ions + .0007, ions + .0017, np.nan, 92.1]
    legal = ions[(ions > 1.) & (ions <= precursor + tolerance)]
    expected = np.any(np.abs(legal[:, None] - peaks[None]) <= tolerance, axis=0) & (peaks > 1.)
    np.testing.assert_array_equal(
        subformula_support(parent, peaks, precursor, 1, sodium, 0, 0., tolerance), expected
    )


def test_formula_box_defends_signed_carrier_requirements_and_optional_valence_filter():
    oxygen = counts("O2")
    lost_carrier = -counts("CH3")
    carrier = float(lost_carrier @ ELEMENT_MASSES)
    target = oxygen @ ELEMENT_MASSES + carrier + ELECTRON
    assert not subformula_support(oxygen, [target], 42., -1, carrier, -3, 0., .001)[0]
    # With H available but no carbon, legacy H-only validity admits this
    # pseudo-carrier. Complete composition correctly rejects it.
    parent = counts("H4O2")
    target = counts("H3O2") @ ELEMENT_MASSES + carrier + ELECTRON
    assert subformula_support(parent, [target], 42., -1, carrier, -3, 0., .001)[0]
    assert not subformula_support(parent, [target], 42., -1, carrier, -3, 0., .001,
                                  carrier_delta=lost_carrier)[0]
    protonated_h8 = counts("H8") @ ELEMENT_MASSES + MONOISOTOPIC["H"] - ELECTRON
    assert subformula_support(counts("CH8"), [protonated_h8], 40., 1, np.nan, 0, 0., .001)[0]
    assert not subformula_support(counts("CH8"), [protonated_h8], 40., 1, np.nan, 0, 0., .001, rdbe_min=-1.)[0]
