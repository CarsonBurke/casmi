from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from casmi.pipeline.crossfit import component, panel


def world():
    relations = {"morgan_a": np.array([0]), "morgan_b": np.array([1]), "alias_a": np.array([4]), "alias_b": np.array([5])}
    table = pl.DataFrame({"mol_id": np.arange(8), "family": [0, 1, 2, 2, 3, 4, 5, 6]})
    return relations, table


def test_exposure_levels_follow_training_set_and_relations():
    relations, table = world()
    trained = np.array([1, 0, 1, 0, 0, 1, 0, 0], bool)
    level = component.exposure(trained, relations, table)
    assert level.tolist() == [0, 1, 0, 1, 1, 0, 2, 2]


def test_unmarked_component_is_refused_on_touched_molecules():
    relations, table = world()
    trained = np.array([1, 0, 1, 0, 0, 1, 0, 0], bool)
    level = component.exposure(trained, relations, table)
    clean = component.Component("c", "ranking", trained)
    assert component.column(clean, np.array([6, 7]), level) == "clean"
    for molecules in (np.array([0, 6]), np.array([3, 7])):
        with pytest.raises(component.Exposed):
            component.column(clean, molecules, level)
        assert component.column(component.Component("c", "ranking", trained, exposed=True), molecules, level) == "exposed"


def test_fold_generation_mismatch_is_refused():
    trained = np.zeros(8, dtype=bool)
    old = component.Component("old", "ranking", trained, fold_generation="s1")
    with pytest.raises(component.FoldGenerationMismatch):
        component.check_generation(old, expected="s2")
    component.check_generation(old, expected="s1")
    untagged = component.Component("untagged", "ranking", trained)
    component.check_generation(untagged, expected="s2", require=False)
    with pytest.raises(component.FoldGenerationMismatch):
        component.check_generation(untagged, expected="s2", require=True)


def test_role_metrics_separate_reach_from_rank():
    s = component.Scores(np.arange(4), np.array([True, True, True, False]), np.array([0, 30, 1, 0]), np.array([0, 0, 1, 0]), np.array([10, 50, 5, 0]))
    ranking = component.metrics("ranking", s)
    assert ranking["rr"].tolist() == [1.0, 0.0, pytest.approx(0.5 * (1 / 2 + 1 / 3)), 0.0]
    assert np.isnan(ranking["rr_given_listed"][3]) and ranking["top1"].tolist() == [1, 0, 0, 0]
    assert ranking["ceiling"].tolist() == [1, 1, 1, 0]
    assert component.metrics("end_to_end", s)["ceiling"].tolist() == [1, 0, 1, 0]
    retrieval = component.metrics("retrieval", s)
    assert retrieval["reach"].tolist() == [1, 1, 1, 0] and retrieval["reach_at_budget"].tolist() == [1, 0, 1, 0]


def test_issued_keys_score_first_distinct_occurrence_within_budget():
    table = pl.DataFrame({"key": ["A", "B", "C", "D"]})
    keys = [["A", "X"], ["X", "X", "B"], ["X"], [f"K{i}" for i in range(25)] + ["D"]]
    s = component.issued_scores(table, np.arange(4), keys)
    assert s.listed.tolist() == [True, True, False, False]
    assert s.better.tolist() == [0, 1, 0, 0] and s.size.tolist() == [2, 2, 1, 25]


def test_batch_union_has_no_nulls_and_keeps_class_one_membership():
    from casmi.pipeline.crossfit import panel

    labelled = pl.DataFrame({
        "remove_rows": [[1, 2], [3]], "remove_rows_all": [[1, 2, 9], [3]],
        "remove_molecules": [[], [7]], "molecules": [[5], [7]],
    }, schema={"remove_rows": pl.List(pl.UInt32), "remove_rows_all": pl.List(pl.UInt32), "remove_molecules": pl.List(pl.UInt32), "molecules": pl.List(pl.UInt32)})
    union = panel.batch_union(labelled, pl.Series([0, 0]))
    assert union["remove_molecules"].to_list() == [[7]]
    assert union["remove_molecules_all"].to_list() == [[5, 7]]
    only = panel.batch_union(labelled.head(1), pl.Series([3]))
    assert only["remove_molecules"].to_list() == [[]]
    for name in union.columns[1:]:
        assert union[name].list.eval(pl.element().is_null().any()).list.first().sum() == 0


def test_split_rows_counts_rows_without_an_instrument_as_reference() -> None:
    rows = pl.DataFrame({"bag": [1, 1, 1, 2], "spec_id": [10, 11, 12, 13], "instrument_type": ["timsTOF", None, "Orbitrap", None]})
    out = {r["bag"]: r for r in panel.split_rows(rows).to_dicts()}
    assert out[1]["timstof_rows"] == [10]
    assert out[1]["reference_rows"] == [11, 12]
    assert out[2]["timstof_rows"] == []
    assert out[2]["reference_rows"] == [13]


@pytest.mark.skipif(not (panel.PANEL / "removal.parquet").exists(), reason="panel removal lists are not built")
def test_store_rows_surviving_the_mask_are_exactly_what_the_class_rule_allows() -> None:
    full = pl.read_parquet(panel.PANEL / "removal.parquet")
    union = pl.read_parquet(panel.PANEL / "removal_by_batch.parquet")
    check = panel.verify(full, union)
    assert check["ok"]
    for source in ("store", "train"):
        assert check[f"{source}|class"]["survivors_not_allowed"] == 0
        assert check[f"{source}|all"]["survivors"] == 0
        assert check[f"{source}|class"]["allowed_but_removed"] <= int(full["copy_rows"].list.len().sum())
        assert check[f"{source}|class"]["survivors"] > 0
