import polars as pl
import pytest

from casmi.chem import parse_adduct
from scripts.specworld.formula_selector_held_mass import archived_query_masses, raw_query_masses


def _geometry():
    queries = pl.DataFrame({"qid": [4, 5, 6], "bag_id": [20, 21, 22], "spectra": [[0, 1], [2], []]})
    scan = pl.DataFrame({
        "qid": [4, 4, 5], "bag_id": [20, 20, 21], "spectrum_row": [0, 1, 2],
        "adduct": ["[M+H]+", "[M-H]-", "unknown"],
        "precursor_mz": [parse_adduct("[M+H]+").ion_mz(100.), parse_adduct("[M-H]-").ion_mz(110.), 200.],
    })
    return queries, scan


def test_raw_masses_use_recorded_adducts_without_changing_order():
    queries, scan = _geometry()
    observed = raw_query_masses(queries, scan)
    assert observed.select(queries.columns).equals(queries)
    assert observed["query_mass"].to_list() == [105., None, None]
    zero_mz = scan.with_columns(pl.when(pl.col("spectrum_row") == 1).then(0.).otherwise(pl.col("precursor_mz")).alias("precursor_mz"))
    assert raw_query_masses(queries, zero_mz)["query_mass"].to_list() == [100., None, None]
    with pytest.raises(ValueError, match="ordering changed"):
        raw_query_masses(queries, scan.reverse())


def test_archived_masses_preserve_missing_owners_and_require_one_window():
    queries, _ = _geometry()
    archive = pl.DataFrame({"qid": [4, 4, 5, 7], "query_mass": [99.9, 99.9, 202., 11.]})
    replay = archived_query_masses(queries, archive.lazy())
    assert replay["query_mass"].to_list() == [99.9, 202., None]
    assert replay.select(queries.columns).equals(queries)
    with pytest.raises(ValueError, match="one finite positive neutral mass"):
        archived_query_masses(queries, pl.concat([archive, pl.DataFrame({"qid": [4], "query_mass": [100.]})]).lazy())
