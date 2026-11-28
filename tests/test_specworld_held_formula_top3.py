import polars as pl
import pytest

from scripts.specworld.held_formula_top3 import (
    _reserve_guard,
    held_requests,
    reserve_primary_roles,
    scored_slate,
)

A, B, C = (c * 14 for c in "ABC")


def test_top3_retains_full_roster_but_encodes_each_available_query_once():
    physical = pl.DataFrame({"panel": ["w1"] * 3, "qid": [8, 2, 3], "bag_id": [66, 64, 65],
                             "spectra": [[80], [20], [30]]})
    ranks = pl.DataFrame({"qid": [2, 2, 2, 2, 8], "formula": ["A", "B", "C", "D", "E"],
                          "rank": [1, 2, 3, 4, 1], "posterior": [0.4, 0.3, 0.2, 0.1, 1.0]})
    active, lanes = held_requests(physical, ranks)
    assert physical.height == 3
    assert active.select("qid", "bag_id", "query_row").rows() == [(2, 64, 0), (8, 66, 1)]
    assert lanes.select("qid", "query_row", "formula").rows() == [(2, 0, "A"), (2, 0, "B"), (2, 0, "C"), (8, 1, "E")]
    invalid = ranks.with_columns(pl.when(pl.col("formula") == "B").then(3).otherwise(pl.col("rank")).alias("rank"))
    with pytest.raises(ValueError, match="invalid frozen formula prefix"):
        held_requests(physical, invalid)


def test_shared_global_budget_rejects_masked_or_extra_lane_offers():
    lanes = pl.DataFrame({"panel": ["w1", "w1"], "qid": [2, 2], "bag_id": [64, 64], "formula": ["A", "B"],
                          "formula_rank": [1, 2], "formula_posterior": [0.8, 0.2]})
    offers = pl.DataFrame({"panel": ["w1"] * 4, "qid": [2] * 4, "bag_id": [64] * 4, "formula": ["A", "A", "B", "B"],
                           "metric_key": [A, B, A, C], "source_rank": [1, 2, 1, 2], "isomer_row": [10, 20, 30, 40],
                           "substructure_score": [0.2, 0.1, 10., 9.], "substructure_ll": [0.1, 0., 11., 10.]})
    empty = offers.select("panel", "qid", "bag_id", "metric_key").head(0)
    result = scored_slate(lanes, offers, empty, 2)
    assert result.select("metric_key", "source_rank", "isomer_row").rows() == [(A, 1, 10), (B, 2, 20)]
    with pytest.raises(ValueError, match="masked key"):
        scored_slate(lanes, offers, empty.vstack(offers.select(empty.columns).head(1)), 2)
    with pytest.raises(ValueError, match="fixed lane law"):
        scored_slate(lanes, offers, empty, 1)


def test_reserve_roles_keep_only_measured_primary_and_guard_model_selection():
    reserve = pl.DataFrame({"qid": [991], "reserve_qid": [7], "spectra": [[123, 124]], "spec_ids": [[4, 5]]})
    native = pl.DataFrame({"qid": [7, 7], "bag_id": [14, 15], "mol_id": [991, 991],
                           "spectra": [[123, 124], [123, 124]], "lane": ["selection"] * 2,
                           "variant": ["primary", "matched"], "truth_key": ["unused"] * 2})
    roles = reserve_primary_roles(reserve, native)
    assert roles.select("qid", "bag_id", "spectra").rows() == [(991, 14, [123, 124])]
    assert "truth_key" not in roles.columns
    with pytest.raises(ValueError, match="primary physical scans"):
        reserve_primary_roles(reserve.with_columns(spectra=pl.lit([123])), native)
    families = pl.DataFrame({"qid": [991], "family": ["murcko:ABC"]})
    fits = pl.DataFrame({"qid": [11, 22]})
    scaffold = pl.DataFrame({"qid": [11, 22], "scaffold": ["", "DEF"]})
    _reserve_guard(roles, families, fits, pl.Series([10, 20]), scaffold)
    with pytest.raises(ValueError, match="early selection overlaps"):
        _reserve_guard(roles, families, fits, pl.Series([10, 123]), scaffold)
    with pytest.raises(ValueError, match="early selection overlaps"):
        _reserve_guard(roles, families, fits, pl.Series([10, 20]), scaffold.with_columns(scaffold=pl.lit("ABC")))
