import polars as pl
import pytest

from casmi.specworld.union_slate import UnionSource, assemble_union, join_union_scores

MASKED = "A" * 14
SHARED = "B" * 14
BACKFILL = "C" * 14
GEN_ONLY = "D" * 14
UNISSUED = "E" * 14


def _source(rows, extra, *, limit=None):
    schema = [("qid", pl.Int64), ("metric_key", pl.String), ("source_rank", pl.UInt32), *extra]
    return UnionSource(
        pl.DataFrame(rows, schema=schema, orient="row"),
        limit,
        tuple(name for name, _ in extra if name != "issued"),
    )


def _exclusions():
    return pl.DataFrame({"qid": [10], "metric_key": [MASKED]})


def test_union_masks_before_cutoff_and_preserves_independent_generation():
    legacy = _source(
        [(10, MASKED, 1, 0.8), (10, SHARED, 2, 0.7), (10, SHARED, 3, 0.6), (10, BACKFILL, 4, 0.5)],
        [("legacy_score", pl.Float64)],
        limit=2,
    )
    substructure = _source([(10, SHARED, 1), (10, MASKED, 2)], [], limit=2)
    engine = _source(
        [(10, UNISSUED, 1, False), (10, MASKED, 2, True), (10, SHARED, 3, True), (10, GEN_ONLY, 4, True)],
        [("issued", pl.Boolean)],
    )
    catalogue = {"legacy": legacy, "substructure": substructure}
    roster = pl.DataFrame({"qid": [10, 11]}, schema={"qid": pl.Int32})
    slate = assemble_union(
        roster, catalogue=catalogue, generated={"engine": engine}, catalogue_exclusions=_exclusions(),
    )
    assert slate["qid"].dtype == pl.Int32
    assert slate.drop("qid").rows() == [
        (MASKED, None, None, None, 2),
        (SHARED, 2, 0.7, 1, 3),
        (BACKFILL, 4, 0.5, None, None),
        (GEN_ONLY, None, None, None, 4),
    ]


def test_union_applies_mask_per_panel_and_orders_ties_independently_of_input_order():
    rows = pl.DataFrame(
        {
            "panel": ["w1", "w1", "w1", "h1"],
            "qid": [10, 10, 10, 10],
            "metric_key": [MASKED, SHARED, SHARED, MASKED],
            "source_rank": [1, 2, 2, 1],
            "isomer_row": [1, 2, 8, 1],
        }
    )
    roster = rows.select("panel", "qid").unique()
    settings = dict(
        generated={},
        catalogue_exclusions=_exclusions().with_columns(panel=pl.lit("w1")),
        query_columns=("panel", "qid"),
    )
    forward = assemble_union(roster, catalogue={"v7": UnionSource(rows, 1, ("isomer_row",))}, **settings)
    reverse = assemble_union(roster, catalogue={"v7": UnionSource(rows.reverse(), 1, ("isomer_row",))}, **settings)
    assert forward.equals(reverse)
    assert forward.rows() == [("h1", 10, MASKED, 1, 1), ("w1", 10, SHARED, 2, 2)]


def test_right_and_wrong_scores_align_to_the_same_fixed_slate():
    key = ["qid", "metric_key"]
    slate = pl.DataFrame({"qid": [10, 10, 11], "metric_key": [BACKFILL, SHARED, MASKED]})
    right = slate.reverse().with_columns(physics=pl.Series([1.0, 2.0, 3.0]))
    wrong = slate.tail(2).with_columns(pl.col("qid").cast(pl.Int32), physics=pl.Series([4.0, 5.0]))
    scored = join_union_scores(slate, right, ("physics",))
    swapped = join_union_scores(slate, wrong, ("physics",))
    assert scored.select(key).equals(slate)
    assert swapped.select(key).equals(slate)
    assert scored["physics"].to_list() == [3.0, 2.0, 1.0]
    assert swapped["physics"].to_list() == [None, 4.0, 5.0]
    with pytest.raises(pl.exceptions.ComputeError, match="join keys"):
        join_union_scores(slate, pl.concat([wrong, wrong]), ("physics",))


def test_assembly_requires_generator_issuance_and_explicit_query_roster():
    legacy = _source([(10, SHARED, 1)], [])
    roster = pl.DataFrame({"qid": [10]})
    with pytest.raises(ValueError, match="issued witness"):
        assemble_union(roster, catalogue={}, generated={"engine": legacy}, catalogue_exclusions=_exclusions())
    with pytest.raises(ValueError, match="outside the query roster"):
        assemble_union(
            roster, catalogue={"legacy": legacy}, generated={},
            catalogue_exclusions=_exclusions().with_columns(qid=pl.lit(11)),
        )
