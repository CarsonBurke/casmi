import polars as pl
import pytest

from scripts.specworld.substructure_multiformula import QUERY, allocate, lane_requests


def test_requests_preserve_physical_rows_and_only_take_five_blind_formulas():
    physical = pl.DataFrame({"panel": ["h1", "h1"], "qid": [70, 10], "bag_id": [7, 8]})
    posterior = pl.DataFrame({
        "qid": [10] * 7, "formula": list("ABCDEFG"), "rank": range(1, 8), "posterior": [.40, .2, .1, .1, .1, .07, .03],
    }).reverse()
    result = lane_requests(physical, posterior)
    assert result.select(QUERY).unique().rows() == [("h1", 10, 8)]
    assert result["query_row"].to_list() == [1] * 5
    assert result["formula"].to_list() == list("ABCDE")
    with pytest.raises(ValueError, match="contiguous"):
        lane_requests(physical, posterior.filter(pl.col("rank") != 1))


def test_global_candidate_budget_tracks_posterior_and_duplicate_refill():
    lanes = pl.DataFrame({
        "panel": ["h1"] * 3, "qid": [10] * 3, "bag_id": [11] * 3,
        "formula": ["major", "minor", "trace"], "formula_rank": [1, 2, 3],
        "formula_posterior": [.8, .18, .02],
    })
    rows = [
        ("h1", 10, 11, formula, key * 14, rank)
        for formula, keys in (("major", "ABCD"), ("minor", "AEF"), ("trace", "GH"))
        for rank, key in enumerate(keys, 1)
    ]
    offers = pl.DataFrame(rows, schema=[*QUERY, "formula", "metric_key", "source_rank"], orient="row")
    result = allocate(lanes, offers, limit=4)
    permuted = allocate(lanes.reverse(), offers.reverse(), limit=4)
    assert all(table.equals(permuted[arm]) for arm, table in result.items())
    assert result["round_robin"]["metric_key"].str.slice(0, 1).to_list() == list("AEGB")
    assert result["posterior_rank"]["metric_key"].str.slice(0, 1).to_list() == list("ABCD")
    assert all(table["source_rank"].to_list() == [1, 2, 3, 4] for table in result.values())
    assert allocate(lanes, offers.head(0))["round_robin"].height == 0


def test_allocation_rejects_an_unbound_or_incomplete_rank_prefix():
    roles = pl.DataFrame({
        "panel": ["h1"], "qid": [10], "bag_id": [11],
        "formula": ["major"], "formula_rank": [1], "formula_posterior": [1.0],
    })
    offers = roles.select(*QUERY, "formula").with_columns(metric_key=pl.lit("A" * 14), source_rank=pl.lit(2))
    with pytest.raises(ValueError, match="contiguous"):
        allocate(roles, offers)
    with pytest.raises(ValueError, match="signed formula lanes"):
        allocate(roles, offers.with_columns(bag_id=pl.lit(12)))
