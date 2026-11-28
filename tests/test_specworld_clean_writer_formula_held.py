import polars as pl
import pytest

from scripts.specworld.read_clean_writer_formula_held import _physical


def test_held_bridge_keeps_original_qids_and_ordered_acquisitions():
    queries = pl.DataFrame({"qid": [3, 91]})
    bridge = pl.DataFrame({
        "qid": [3, 91],
        "incumbent_bag_id": [123, 45],
        "blind_bag_id": [0, 1],
        "spectra": [[10, 6], [40]],
    })
    signed = pl.DataFrame({"qid": [91, 3], "bag_id": [1, 0], "spectra": [[40], [10, 6]]})
    issue = signed.select("qid", "bag_id")
    assert _physical(queries, bridge, signed, issue).rows() == [(3, 123), (91, 45)]

    changed = signed.with_columns(pl.col("spectra").list.sort())
    with pytest.raises(ValueError, match="ordered acquisition identity"):
        _physical(queries, bridge, changed, issue)
