from math import e

import polars as pl
import pytest

from scripts.specworld.substructure_multiformula import QUERY, allocate, allocate_scores, lane_requests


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


def test_score_merge_normalizes_entire_lane_before_global_cap_and_dedup():
    lanes = pl.DataFrame({
        "panel": ["h1", "h1"], "qid": [10, 10], "bag_id": [11, 11],
        "formula": ["wide", "narrow"], "formula_rank": [1, 2], "formula_posterior": [.6, .4],
    })
    offers = pl.DataFrame(
        [
            ("h1", 10, 11, "wide", "A" * 14, 1, 16.),
            ("h1", 10, 11, "wide", "B" * 14, 2, 16.),
            ("h1", 10, 11, "narrow", "A" * 14, 1, 0.),
        ],
        schema=[*QUERY, "formula", "metric_key", "source_rank", "substructure_score"], orient="row",
    )
    result = allocate_scores(lanes, offers, limit=1)
    assert result["conditional_prefix"]["formula"].to_list() == ["narrow"]
    assert result["conditional_prefix"]["joint_score"].exp().to_list() == pytest.approx([.4])
    assert result["unnormalized_diagnostic"]["formula"].to_list() == ["wide"]
    shifted = offers.with_columns(
        pl.when(pl.col("formula") == "narrow").then(10000.).otherwise(pl.col("substructure_score"))
        .alias("substructure_score"),
    ).reverse()
    changed = allocate_scores(lanes.reverse(), shifted, limit=2)
    assert changed["conditional_prefix"]["formula"].to_list() == ["narrow", "wide"]
    assert changed["conditional_prefix"]["joint_score"].exp().to_list() == pytest.approx([.4, .3])
    assert changed["unnormalized_diagnostic"]["formula"].to_list() == ["narrow", "wide"]


def test_score_merge_uses_temperature_eight_and_stable_tiebreaks():
    lanes = pl.DataFrame({
        "panel": ["h1", "h1"], "qid": [10, 10], "bag_id": [11, 11],
        "formula": ["major", "minor"], "formula_rank": [1, 2], "formula_posterior": [.5, .5],
    })
    offers = pl.DataFrame(
        [(10, "minor", "A" * 14, 1, 8.), (10, "major", "B" * 14, 1, 8.), (10, "major", "C" * 14, 2, 0.)],
        schema=["qid", "formula", "metric_key", "source_rank", "substructure_score"], orient="row",
    ).with_columns(panel=pl.lit("h1"), bag_id=pl.lit(11))
    result = allocate_scores(lanes, offers)
    assert result["conditional_prefix"]["formula"].to_list() == ["minor", "major", "major"]
    assert result["conditional_prefix"]["joint_score"].exp().to_list() == pytest.approx([.5, .5 * e / (e + 1), .5 / (e + 1)])
    assert result["unnormalized_diagnostic"]["formula"].to_list() == ["major", "minor", "major"]
