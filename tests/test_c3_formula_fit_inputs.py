import numpy as np
import polars as pl
import pytest

from casmi.chem import parse_adduct
from scripts.editsearch.c3_formula_fit_inputs import _choose, _physical, _series_mask, _verify_copy_roles


def test_balanced_subsample_uses_member_caps_and_is_order_independent():
    owners = pl.DataFrame({
        "qid": list(range(10)),
        "digest": list("fiecdbghaj"),
        "family": ["curated"] * 6 + ["gnps"] * 3 + ["other"],
        "mass_band": [0, 0, 1, 1, 1, 1, 0, 1, 1, 0],
        "mode": ["positive"] * 3 + ["negative"] * 3 + ["positive"] * 4,
    })
    sample = _choose(owners, 7)
    assert dict(sample.group_by("family").len().iter_rows()) == {"curated": 3, "gnps": 3, "other": 1}
    assert _choose(owners.reverse(), 7).equals(sample)
    assert _choose(owners, 100).height == len(owners)


def test_series_veto_is_inclusive_and_closes_linked_recipient_owners():
    candidates = pl.DataFrame({
        "qid": [0, 1, 2, 3, 4, 5],
        "metric_key": ["a", "b", "c", "d", "x", "e"],
        "scaffold": ["ring", "cage", "steroid", "", "", ""],
        "fit_copy_group": [0, 1, 1, 3, 4, 5],
    })
    held = pl.DataFrame({"qid": [6, 7], "metric_key": ["x", "y"], "scaffold": ["ring", ""]})
    fingerprints = np.array([[1 << 20], [127], [1 << 21], [63], [1 << 22], [1 << 23], [1023], [1 << 24]],
                            dtype=np.uint64)
    withheld, counts = _series_mask(candidates, held, fingerprints)
    assert withheld.tolist() == [True, True, True, False, True, False]
    assert counts == {"keys": 1, "scaffold": 1, "morgan": 1, "linked_copy_additions": 1, "withheld": 4}


def test_copy_roots_exclude_held_and_never_cross_model_selection():
    owners = pl.DataFrame({"qid": [21, 33], "fit_dev": [False, True], "spectra": [[0, 1], [2]]})
    assert _verify_copy_roles(owners, np.array([0, 0, 2]), np.array([3]))["copy"].to_list() == [0, 0, 2]
    with pytest.raises(ValueError, match="copies cross"):
        _verify_copy_roles(owners, np.array([0, 0, 0]), np.array([3]))
    with pytest.raises(ValueError, match="copies cross"):
        _verify_copy_roles(owners, np.array([0, 0, 2]), np.array([2]))


def test_physical_selection_uses_observed_adduct_peak_count_and_neutral_mass(tmp_path):
    proton, sodium, negative = (parse_adduct(x) for x in ("[M+H]+", "[M+Na]+", "[M-H]-"))
    ions = [proton, proton, proton, sodium, negative, negative, proton, proton]
    masses = [310., 311., 312., 313., 314., 315., 316., 317.]
    meta = pl.DataFrame({
        "mol_id": [5] * 8,
        "adduct": [i.name for i in ions],
        "domain": ["qtof"] * 8,
        "lib": ["gnps"] * 8,
        "high_res": [True] * 6 + [False, True],
        "mode": ["positive"] * 5 + ["negative", "positive", "positive"],
        "precursor_mz": [i.ion_mz(m) for i, m in zip(ions, masses, strict=True)],
        "n_peaks": [20, 50, 40, 7, 100, 10, 100, 0],
    })
    path = tmp_path / "meta.parquet"
    meta.write_parquet(path)
    requested = pl.DataFrame({"qid": [5] * 8, "spectrum_row": list(range(8)), "copy": [0, 0, 2, 3, 4, 5, 6, 7]})
    result = _physical(requested, path, 3)
    assert result["spectrum_row"].to_list() == [1, 5, 3]
    assert result["neutral_mass"].to_list() == [311., 315., 313.]
