import numpy as np
import polars as pl

from casmi.chem import ELECTRON, ELEMENT_MASSES
from scripts.ceiling_audit.physics import (
    counts,
    estimate,
    ion_for,
    lattice_masks,
    scan_metrics,
    structural_masses,
)


def test_lattice_h_shift_and_retained_sodium():
    parent = counts("CH4")
    ion = ion_for("[M+Na]+")
    peaks = np.array([counts("CH6Na") @ ELEMENT_MASSES - ELECTRON, 31.9876])
    mono, isotope = lattice_masks(parent, peaks, 90., ion, 5., .001)
    np.testing.assert_array_equal(mono, [True, False])
    assert np.all(isotope[mono])


def test_lattice_respects_atoms_removed_by_precursor_adduct():
    parent = counts("CH4O")
    oxygen = np.array([counts("O") @ ELEMENT_MASSES - ELECTRON])
    plain = ion_for("[M+H]+")
    dehydrated = ion_for("[M-H2O+H]+")
    assert lattice_masks(parent, oxygen, 49., plain, 5., .001)[0][0]
    assert not lattice_masks(parent, oxygen, 31., dehydrated, 5., .001)[0][0]


def test_same_graph_support_and_precursor_diagnostic():
    formulas = counts("CH4O")[None, :]
    parent = formulas[0]
    masses = formulas @ ELEMENT_MASSES
    ion = ion_for("[M+H]+")
    one_water = float(counts("CH3") @ ELEMENT_MASSES - ELECTRON)
    support = structural_masses((formulas, masses, formulas, masses), ion)
    row = scan_metrics(np.array([one_water, 50.]), np.array([12., 3.]),
                       float(counts("CH5O") @ ELEMENT_MASSES - ELECTRON), [], ion, parent, support)

    assert row["tight_two_cut_tic"] == 0.
    assert row["tight_two_cut_water_tic"] == .8
    assert row["tight_forward_v4_tic"] == .8
    assert row["tight_lattice_bright"] == .5
    assert row["tight_above_precursor_tic"] == .2
    assert row["tight_inconsistent_precursor_tic"] == 0.


def test_board_mixture_is_reweighted_and_requires_each_class():
    q = pl.DataFrame({"cls": ["C1", "C2", "C2", "C3"], "family": ["a", "b", "c", "d"],
                      "native_lattice_tic": [1., 0., .5, .5]})
    mix = {"C1": .16, "C2": .45, "C3": .39}
    result = estimate(q, mix, draws=100)
    assert np.isclose(result["metrics"]["native_lattice_tic"][0], .16 + .45 * .25 + .39 * .5)
    assert estimate(q.filter(pl.col("cls") != "C2"), mix) is None
