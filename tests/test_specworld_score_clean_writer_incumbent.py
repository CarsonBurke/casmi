import polars as pl
import pytest

from scripts.specworld.evaluate_clean_writer import OFFER_SCHEMA
from scripts.specworld.score_clean_writer_incumbent import issued_prefix


def test_issued_prefix_preserves_rank_and_drawing():
    roster = pl.DataFrame({"qid": [9, 4, 3], "offered": [17, 1, 0]})
    offers = pl.DataFrame(
        [(9, "A" * 13 + chr(64 + rank), "CC", "C2H6", 1.0, rank, rank, 17)
         for rank in range(17, 0, -1)] + [(4, "A" * 14, "CO", "CH4O", 0.9, 1, 0, 1)],
        schema=OFFER_SCHEMA, orient="row",
    )
    rows = issued_prefix(offers, roster)
    assert rows.height == 17
    assert rows.select("qid", "smiles", "formula", "source_rank").row(0) == (4, "CO", "CH4O", 1)
    assert rows.filter(pl.col("qid") == 9)["source_rank"].to_list() == list(range(1, 17))
    with pytest.raises(ValueError, match="signed K16 offer prefix"):
        issued_prefix(offers.filter((pl.col("qid") != 9) | (pl.col("source_rank") != 7)), roster)
    with pytest.raises(ValueError, match="signed K16 offer prefix"):
        issued_prefix(offers.with_columns(pl.lit("A" * 14).alias("metric_key")), roster)
