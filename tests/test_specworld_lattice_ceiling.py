from types import SimpleNamespace

import numpy as np
import polars as pl

from casmi.chem import ELECTRON, ELEMENT_MASSES, formula_vector, parse_formula
from casmi.forward.isotopes import NUCLIDES
from scripts.specworld.lattice_ceiling import (
    cut_ions,
    ion_contract,
    match_cut_depths,
    summarize,
    truth_cut_formulas,
)


def test_cut_geometry_retains_native_depth_and_exact_satellites():
    counts = np.stack([formula_vector(parse_formula(f)) for f in ("C2H5", "Br")])
    mono = counts @ ELEMENT_MASSES
    charge, carriers = ion_contract("[M+Na]+")
    masses, depths = cut_ions(counts, mono, np.array([2, 3], np.int8), charge, carriers)
    sodium = carriers[1] @ ELEMENT_MASSES
    bromine_shift = NUCLIDES["Br"][1][0] - NUCLIDES["Br"][0][0]
    probes = np.array([mono[0] + sodium - ELECTRON, mono[1] + sodium - ELECTRON + bromine_shift, 1000.])
    assert match_cut_depths(probes, masses, depths).tolist() == [2, 3, 4]
    assert ion_contract("[2M+Na]+") is None


def test_cut_formula_depth_is_minimum_over_native_fragments():
    def fragments(row):
        return None, None, np.array([3, 1, 3], np.int8), None, np.array([0, 0, 1])

    f = np.array([[0, 1], [2, 4], [2, 5]], np.int16)
    store = SimpleNamespace(fragments=fragments, formula_table=lambda row: (f, np.arange(len(f))))
    counts, mass, cuts = truth_cut_formulas(store, [0])
    np.testing.assert_array_equal(counts, f[:2])
    np.testing.assert_array_equal(mass, [0, 1])
    np.testing.assert_array_equal(cuts, [1, 3])
    assert truth_cut_formulas(store, []) is None


def test_tic_reduction_weights_queries_equally_and_preserves_abstention():
    data = {
        "bag_id": [1, 1, 2, 3], "truth_formula": ["C", "C", "H2O", "C2H4"],
        "status": ["supported"] * 4, "cascade_overflow": [False, False, True, False],
    }
    for scope in ("raw", "retained"):
        data[f"{scope}_two_cut"] = [0., .5, .5, None]
        data[f"{scope}_cascade"] = [.5, 1., .5, None]
        data[f"{scope}_lattice"] = [1., 1., .75, .5]
        data[f"{scope}_null_lattice"] = [.25, .25, .5, .5]
        data[f"{scope}_h_granted_lattice"] = [1., 1., .75, .5]
        data[f"{scope}_native_carrier_lattice"] = [.75, .75, .5, .5]
    result = summarize(pl.DataFrame(data))["raw"]
    assert result["all_lattice_queries"] == 3
    assert result["paired_queries"] == 2
    assert result["paired_scans"] == 3
    assert result["all_lattice_mean"] == .75
    assert result["null_lattice_mean"] == 5 / 12
    assert result["paired_tic"] == {"two_cut": .375, "cascade": .625, "lattice": .875}
