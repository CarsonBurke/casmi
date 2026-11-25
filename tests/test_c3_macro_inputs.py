import polars as pl
import pytest

from casmi.chem import parse_adduct
from scripts.editsearch.c3_macro_inputs import _mass_windows, _neutral_masses, _spectral_lanes


def test_neutral_mass_projection_keeps_only_signed_interpretable_scans(tmp_path):
    path = tmp_path / "meta.parquet"
    proton = parse_adduct("[M+H]+")
    pl.DataFrame({
        "adduct": ["[M+H]+", "[M+H]+", "unknown", "[M+H]+"],
        "precursor_mz": [proton.ion_mz(100.), proton.ion_mz(102.), 310., proton.ion_mz(900.)],
    }).write_parquet(path)
    queries = pl.DataFrame({
        "qid": [3, 5, 6],
        "spectra": [[0, 2, 1], [2], []],
        "formula": ["C8H14", "CH4", "C2H6"],
    })
    masses = _neutral_masses(queries, path)
    assert masses["qid"].to_list() == [3]
    assert masses["query_mass"].to_list() == pytest.approx([101.])
    assert _neutral_masses(queries.filter(pl.col("qid") > 3), path).is_empty()
    with pytest.raises(ValueError, match="precursor store"):
        _neutral_masses(pl.DataFrame({"qid": [4], "spectra": [[10]]}), path)


def test_nearest_formula_uses_mass_then_physical_row_and_caps_founders():
    catalogue = pl.DataFrame({
        "neutral_mass": [100.] * 10 + [100.0003],
        "formula": ["C6H12O"] * 9 + ["C5H8O2", "C7H16"],
        "isomer_row": list(range(2, 11)) + [100, 1],
        "mkey": [letter * 14 for letter in "ABCDEFGHIJK"],
        "smiles": ["C"] * 11,
    })
    masses = pl.DataFrame({"qid": [2, 4, 6], "query_mass": [100., 100.00029, 101.]})
    formulas, keys = _mass_windows(masses, catalogue)
    assert formulas.rows() == [(2, "C6H12O"), (4, "C7H16")]
    assert keys.filter(qid=2)["mkey"].to_list() == [letter * 14 for letter in "ABCDEFGH"]
    assert keys.filter(qid=2)["rank"].to_list() == list(range(1, 9))
    assert _mass_windows(masses.filter(qid=6), catalogue)[1].is_empty()


def test_delta_lane_selects_only_unused_compatible_unrestricted_donors():
    rows = pl.DataFrame({
        "panel": ["clean_z"] * 7, "qid": [7] * 6 + [8], "source": ["analog_any"] * 7,
        "rank": [1, 2, 3, 4, 5, 6, 1], "mkey": [letter * 14 for letter in "ABCDEFG"],
        "smiles": ["C"] * 7, "formula": ["C2H6"] * 5 + ["C2H6O", "C2H6"],
        "score": [1., .9, .8, .7, .6, .5, .4],
    })
    queries = pl.DataFrame({"qid": [7, 8], "formula": ["C2H6O", None]})
    lanes = _spectral_lanes(rows, queries)
    assert lanes.filter(source="spectral")["mkey"].to_list() == [letter * 14 for letter in "ABCDG"]
    assert lanes.filter(source="spectral_delta")["mkey"].to_list() == ["E" * 14]
