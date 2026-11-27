from itertools import product

import numpy as np
import pytest

from casmi.chem import ELECTRON, ELEMENT_MASSES, MONOISOTOPIC, formula_vector, parse_formula
from casmi.forward.isotopes import NUCLIDES
from scripts.multistep_tic.isotope_box import isotope_box_support


def counts(formula):
    return formula_vector(parse_formula(formula))


def shifts(element):
    light, *_ = NUCLIDES[element][0]
    return [mass - light for mass, _ in NUCLIDES[element]]


def test_mass_windows_agree_with_small_exhaustive_isotope_box():
    parent, sodium = counts("CO"), counts("Na")
    mono = sodium @ ELEMENT_MASSES - ELECTRON
    ions = []
    for c, o in product((0, 1), repeat=2):
        c_shifts = shifts("C") if c else [0.]
        o_shifts = shifts("O") if o else [0.]
        base = mono + c * MONOISOTOPIC["C"] + o * MONOISOTOPIC["O"]
        ions.extend(base + dc + do for dc, do in product(c_shifts, o_shifts) if 1 <= round(dc + do) <= 2)
    ions = np.asarray(ions)
    peaks = np.r_[ions, ions + .0007, ions + .0025, np.nan, mono]
    precursor = 52.8
    absolute = .001
    admissible = ions[ions <= precursor + absolute]
    expected = (np.abs(admissible[:, None] - peaks[None]) <= absolute).any(axis=0)
    actual = isotope_box_support(
        parent, peaks, precursor, 1, sodium @ ELEMENT_MASSES, 0, 0., absolute, carrier_delta=sodium,
    )
    np.testing.assert_array_equal(actual, expected)


def test_two_substitutions_require_two_atoms_and_include_signed_carrier_atoms():
    sodium = counts("Na")
    carbon_shift = shifts("C")[1]
    mono = MONOISOTOPIC["C"] + MONOISOTOPIC["Na"] - ELECTRON
    peaks = [mono + carbon_shift, mono + 2 * carbon_shift,
             mono + MONOISOTOPIC["C"] + 2 * carbon_shift]
    for root, expected in (("C", [True, False, False]), ("C2", [True, False, True])):
        np.testing.assert_array_equal(isotope_box_support(
            counts(root), peaks, 65., 1, sodium @ ELEMENT_MASSES, 0, 0., .001, carrier_delta=sodium,
        ), expected)
    chlorine = counts("Cl")
    # The neutral drawing has no Cl. The observed anion supplies one.
    mono = MONOISOTOPIC["C"] + MONOISOTOPIC["Cl"] + ELECTRON
    assert isotope_box_support(counts("C"), [mono + shifts("Cl")[1]], 52., -1,
                               chlorine @ ELEMENT_MASSES, 0, 0., .001, carrier_delta=chlorine)[0]


def test_carrier_composition_is_required_and_cannot_remove_absent_atoms():
    delta = -counts("Cl")
    carrier = delta @ ELEMENT_MASSES
    target = 4 * MONOISOTOPIC["C"] + carrier + ELECTRON + shifts("C")[1]
    with pytest.raises(ValueError, match="signed carrier composition"):
        isotope_box_support(counts("C4"), [target], 65., -1, carrier, 0, 0., .001)
    assert not isotope_box_support(counts("C4"), [target], 65., -1,
                                   carrier, 0, 0., .001, carrier_delta=delta)[0]
