import polars as pl

from scripts.iso_unified.s1_rescue import PICKS, reserve
from scripts.iso_unified.s1_rescue_replay import slot_overlay


def test_reserve_round_robin_preserves_core_and_uses_unique_keys():
    rows = pl.DataFrame(
        {"qid": [1] * 8, "ik14": ["A1", "B1", "A2", "A3", "A3a", "B2", "A4", "C1"],
         "mkey": ["a", "b", "c", "d", "d", "e", "f", "g"],
         "formula": ["A", "B", "A", "A", "A", "B", "A", "C"],
         "ll": [8., 4., 6., 20., 9., 2., 3., 100.],
         "writer": [7., 8., 4., 1., 15., 9., 2., 250.], "is_true": [True] * 8}
    )
    base = rows.head(3).with_columns(nomination_rank=pl.Series([1, 2, 3])).select(*PICKS)
    result = reserve(base, rows, 3, 2)
    assert result["ik14"].to_list() == ["A1", "A3", "B2"]
    assert result["nomination_rank"].to_list() == [1, 2, 3]
    assert reserve(base, rows.with_columns(is_true=~pl.col("is_true")), 3, 2).equals(result)


def test_reserve_falls_back_when_a_query_has_no_qualified_outside_candidate():
    rows = pl.DataFrame({"qid": [1, 1, 1], "ik14": ["a", "b", "c"], "mkey": ["a", "b", "c"],
                        "formula": ["A", "A", "B"], "ll": [2., 1., 100.], "writer": [2., 1., 100.]})
    base = rows.head(2).with_columns(nomination_rank=pl.Series([1, 2], dtype=pl.UInt32)).select(*PICKS)
    assert reserve(base, rows, 2, 1).equals(base)


def test_overlay_reassigns_only_selected_formula_slots():
    shelf = pl.DataFrame({"qid": [1] * 5, "ik14": ["a", "b", "c", "d", "e"],
                         "key": ["a", "b", "c", "d", "e"], "formula": ["A", "A", "A", "B", "A"],
                         "legacy_2q": [2., 1.99, 0., 3., 1.5]})
    window = shelf.head(4).select("qid", "ik14", mkey=pl.col("key"), formula=pl.col("formula"))
    evidence = window.select("qid", "ik14").with_columns(ll=pl.Series([0., 100., 0., 200.]))
    result, info = slot_overlay(shelf, window, evidence)
    assert result.sort("ik14")["legacy_2q"].to_list() == [1.99, 2., 0., 3., 1.5]
    assert info["keys_moved"] == 2
