import numpy as np
import polars as pl
import pytest

from casmi.data.lineage import competition_lineage


def tables():
    raw = pl.DataFrame({"ingest_lib": ["mona", "massbank", "NIST copy", "riken"],
                        "inchikey14": ["A", "B", "C", "D"]})
    structures = pl.DataFrame({"mol_id": [10, 11, 12, 13], "train_ik14s": [["A"], ["B"], ["C"], ["D"]]})
    # Filtered, noncontiguous raw IDs in a deliberately different order.
    meta = pl.DataFrame({"spec_id": [3, 0, 2], "mol_id": [13, 10, 12], "lib": ["riken", "mona", "NIST copy"]})
    return meta, structures, raw


def test_lineage_predicate_tracks_original_filtered_row_order():
    meta, structures, raw = tables()
    np.testing.assert_array_equal(competition_lineage(meta, structures.reverse(), raw), [True, True, False])


@pytest.mark.parametrize("column,value", [("lib", "wrong-library"), ("mol_id", 11), ("spec_id", 99)])
def test_wrong_library_identity_or_raw_index_fails_closed(column, value):
    meta, structures, raw = tables()
    meta = meta.with_columns(pl.when(pl.col("spec_id") == 3).then(pl.lit(value)).otherwise(pl.col(column)).alias(column))
    with pytest.raises(ValueError, match="structure/library lineage"):
        competition_lineage(meta, structures, raw)


def test_duplicate_ownership_mapping_is_rejected_instead_of_multiplying_rows():
    meta, structures, raw = tables()
    structures = structures.with_columns(pl.when(pl.col("mol_id") == 13)
                                         .then(pl.lit(["D", "D"])).otherwise(pl.col("train_ik14s")).alias("train_ik14s"))
    with pytest.raises(ValueError, match="structure/library lineage"):
        competition_lineage(meta, structures, raw)
