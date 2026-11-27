import numpy as np
import pytest

from casmi.chem import ELEMENT_MASSES, MONOISOTOPIC
from casmi.forward.data import I_H, I_O, item_table
from scripts.multistep_tic.attribution import compare_scan
from scripts.multistep_tic.support import Ion, PROPOSED, Scan, counts, ion_masses


def test_recipe_matches_native_item_table_under_both_carrier_columns():
    f = np.stack([counts("CH2"), counts("C2H4O"), counts("C3H6O2")])
    mass = f @ ELEMENT_MASSES
    for charge, carrier, carrier_h, name in (
        (1, MONOISOTOPIC["Na"], 0, "[M+Na]+"),
        (-1, MONOISOTOPIC["Cl"], 0, "[M+Cl]-"),
        (1, MONOISOTOPIC["N"] + 4 * MONOISOTOPIC["H"], 4, "[M+NH4]+"),
        (-1, None, 0, "[M-H]-"),
    ):
        ion = Ion(charge, carrier, carrier_h, name, None)
        expected, ok = item_table(mass, f[:, I_H], f[:, I_O], charge, ion.native_mass, carrier_h, 2)
        proton = ion_masses(f, mass, ion)
        retained = ion_masses(f, mass, ion, retention=True)
        np.testing.assert_array_equal(np.sort(np.r_[proton, retained]), np.sort(expected[ok]))


def test_operator_recovery_distinguishes_pair_residue_from_candidate_marginal():
    mz = np.array([50., 60., 70., 80., 90.])
    scan = Scan(7, mz, np.array([10., 20., 30., 40., 50.]), np.array([True, True, True, True, False]),
                110., Ion(1, None, 0, "[M+H]+", None), np.tile(mz - .001, (2, 1)),
                np.tile(mz + .001, (2, 1)), .0, .0)
    t0 = np.tile([True, False, False, False, False], (2, 1))
    r0 = np.tile([False, True, False, False, False], (2, 1))
    left = np.tile([False, True, True, False, False], (2, 1))
    right = np.tile([False, False, False, False, False], (2, 1))
    zero = np.zeros_like(t0)
    observed = []
    for native, op in ((t0, left), (r0, right)):
        observed.append(dict.fromkeys(PROPOSED, zero) | {
            "native": native, "two_cut": native, "carrier_lost": native, "carrier_retained": zero,
            "structural_union": op, "three_cut": op, "isotope_extended": zero, "bare_carrier": zero,
            "formula_box": np.tile([False, False, True, True, False], (2, 1)),
        })
    by_name = {r["operator"]: r for r in compare_scan(scan, *observed) if r["window"] == "broad"}
    third = by_name["three_cut"]
    assert third["base_leftover"] == pytest.approx(.7)
    assert third["truth_only"] == pytest.approx(.3)
    assert third["delta_net"] == pytest.approx(.5)
    assert by_name["partition_structural"]["recovered"] == pytest.approx(.3)
    assert by_name["partition_valid_subformula"]["recovered"] == pytest.approx(.4)
    assert by_name["partition_no_mono_subformula"]["raw_recovered"] == pytest.approx(1 / 3)
