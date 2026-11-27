from types import SimpleNamespace

import numpy as np
import polars as pl

from scripts.diffspec_align.fit_roster import _swap_menu, _valid_scans


def test_swaps_keep_formula_ion_mass_and_copy_disjointness():
    store = SimpleNamespace(
        mol_id=np.arange(9),
        precursor_mz=np.array([201., 201., 201., 201., 202., 201., 201., 201., 201.]),
        adduct_id=np.array([0, 0, 0, 1, 0, 0, 0, 0, 0], dtype=np.int16),
        lib_id=np.zeros(9, dtype=np.int8),
        peak_off=np.arange(10),
    )
    owners = pl.DataFrame({
        "mol_id": np.arange(9),
        "metric_key": ["AAAA", "AAAA", "BBBB", "CCCC", "DDDD", "EEEE", "FFFF", "GGGG", "HHHH"],
        "smiles": [str(i) for i in range(9)],
        "formula": ["C10H8"] * 8 + ["C10H9"],
    })
    query = pl.DataFrame({
        "qid": [12], "truth_key": ["AAAA"], "truth_smiles": ["0"], "truth_formula": ["C10H8"],
        "ion": pl.Series([0], dtype=pl.Int16), "root": [0],
        "library": pl.Series([0], dtype=pl.Int8), "precursor": [201.],
    })
    references = pl.DataFrame({"qid": [12], "key": ["EEEE"], "root": [6]})
    permissible = _swap_menu(query, references, SimpleNamespace(store=store, owners=owners),
                             np.ones(9, bool), np.array([0, 1, 0, 3, 4, 5, 6, 7, 8]))
    assert permissible["swap_scan"].to_list() == [7]
    assert permissible["same_library"].to_list() == [True]


def test_physical_scan_membership_never_wraps_negative_rows():
    rows = np.array([-1, 0, 1, 2, 3, 4])
    permitted = np.array([True, False, True])
    np.testing.assert_array_equal(_valid_scans(rows, permitted), [False, True, False, True, False, False])


def test_fit_adduct_alias_does_not_accept_a_different_carrier():
    from scripts.diffspec_align.fit_roster import _equivalent_adduct

    assert _equivalent_adduct("[M+H2O+H]+", "[M+H+H2O]+")
    assert not _equivalent_adduct("[M+H]+", "[M+Na]+")
    assert not _equivalent_adduct("[M+H]+", "[2M+H]+")
