import polars as pl
import pytest

from scripts.specworld.formula_picker_panels import physical_roster, verify_bags


def inputs():
    roles = pl.DataFrame({
        "qid": [20, 10], "bag_id": [12, 11], "spectra": [[1], [2, 0]],
        "truth_formula": ["C14H12O", "C12H10"], "truth_key": ["private-a", "private-b"],
    })
    metadata = pl.DataFrame({
        "mol_id": [200, 300, 200], "spec_id": [100, 101, 102],
        "precursor_mz": [110.0023, 213.0071, 115.1112], "adduct": ["[M-H]-", "[M+H]+", "[M+Na]+"],
        "mode": ["negative", "positive", "positive"], "domain": ["orbitrap"] * 3,
        "high_res": [True] * 3, "lib": ["a"] * 3, "n_peaks": [10, 30, 20],
    })
    return roles, metadata


def test_label_free_roles_retain_recorded_mass_and_physical_scan_order():
    roles, metadata = inputs()
    verify_bags(roles, roles.select("bag_id", "spectra").reverse(), 2)
    queries, scans = physical_roster(roles, metadata.lazy())
    assert queries.columns == ["qid", "bag_id", "spectra"]
    assert queries["qid"].to_list() == [10, 20]
    assert scans["spectrum_row"].to_list() == [2, 0, 1]
    assert scans["precursor_mz"].to_list() == [115.1112, 110.0023, 213.0071]
    assert "truth_formula" not in scans.columns and "truth_key" not in scans.columns


def test_rejects_shared_or_wrong_physical_acquisitions():
    roles, metadata = inputs()
    wrong = roles.with_columns(spectra=pl.Series([[1], [2, 1]]))
    with pytest.raises(ValueError, match="shared physical"):
        physical_roster(wrong, metadata.lazy())
    wrong = roles.with_columns(spectra=pl.Series([[0], [2, 1]]))
    with pytest.raises(ValueError, match="owners"):
        physical_roster(wrong, metadata.lazy())
    with pytest.raises(ValueError, match="physical acquisition bags"):
        verify_bags(roles, wrong.select("bag_id", "spectra"), 2)


def test_empty_bag_stays_in_denominator():
    roles, metadata = inputs()
    roles = roles.with_columns(spectra=pl.Series([[], [2, 0]]))
    queries, scans = physical_roster(roles, metadata.lazy())
    assert queries["qid"].to_list() == [10, 20]
    assert queries["spectra"].to_list() == [[2, 0], []]
    assert scans["qid"].to_list() == [10, 10]
