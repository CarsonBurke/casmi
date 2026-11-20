import polars as pl

from scripts.denovo.roster_misses import protocol_fate


def test_catalogue_status_cannot_reclassify_a_protocol_c3_miss():
    rows = pl.DataFrame({
        "cls": ["C3", "C3", "C3", "C2", "C2", "C2"],
        "catalogue": ["present", "absent", "unresolved", "present", "present", "absent"],
        "raw_hit": [True, False, False, True, False, False],
    })
    assert rows.select(protocol_fate()).to_series().to_list() == [
        "absent_by_protocol", "absent_by_protocol", "absent_by_protocol",
        "retrieved_then_dropped", "present_no_retrieval_witness", "indexed_absent",
    ]
