import polars as pl
import pytest

from casmi.studies import stage_diagnostic as sd


def rows() -> pl.DataFrame:
    # Query 1: three rows, the truth second by `s` (one row has no `s`) and tied for first by `t`.
    # Query 2: the truth has no `s`. Query 3: no truth.
    return pl.DataFrame({
        "qid": [1, 1, 1, 2, 2, 3, 3], "ik14": list("abcdefg"),
        "is_true": [True, False, False, True, False, False, False],
        "s": [2.0, 3.0, None, None, 1.0, 1.0, 2.0], "t": [1.0, 1.0, 0.0, 5.0, 4.0, 1.0, 2.0]})


def test_positions_are_expected_over_ties_and_null_without_a_truth_score():
    pos = sd.positions(rows(), ["s", "t"])
    got = {(q, c): (rr, rank) for q, c, rr, rank in pos.iter_rows()}
    assert set(got) == {(1, "s"), (1, "t"), (2, "s"), (2, "t")}  # query 3 has no truth
    assert got[1, "s"] == (.5, 2)  # the row without a score is not ahead
    assert got[1, "t"] == (pytest.approx(.75), 1.5)  # first or second, equally
    assert got[2, "s"] == (None, None) and got[2, "t"] == (1, 1)
    assert sd.common(pos)["qid"].unique().to_list() == [1]


def test_the_best_of_several_truth_rows_is_the_truth_and_they_do_not_outrank_each_other():
    frame = pl.DataFrame({"qid": [1, 1, 1], "is_true": [True, True, False], "s": [1.0, 3.0, 2.0]})
    assert sd.positions(frame, ["s"]).select("rr", "rank").row(0) == (1, 1)


def positions() -> pl.DataFrame:
    ranks = {"joint_mean": [1, 3, 30, 6], "stage1": [2, 1, 4, 6], "stage2": [1, 7, 1, 40]}
    return pl.DataFrame([{"qid": q, "pool": "pub", "cls": "C3" if q < 3 else "C2", "score": c, "rank": float(r), "rr": 1 / r}
                         for c, col in ranks.items() for q, r in enumerate(col)])


def test_summary_per_cell_and_score():
    table = sd.summary(positions())
    row = table.filter((pl.col("cls") == "C3") & (pl.col("score") == "stage2")).row(0, named=True)
    assert (row["queries"], row["top1"], row["top5"], row["top25"], row["median_rank"]) == (3, pytest.approx(2 / 3), pytest.approx(2 / 3), 1, 1)
    assert row["rr"] == pytest.approx((1 + 1 / 7 + 1) / 3)


def test_transitions_count_the_queries_a_stage_brings_in_and_puts_out():
    moved = sd.transitions(positions(), "stage1", "stage2").filter(pl.col("cls") == "C3").row(0, named=True)
    # Queries 0 and 2 come to rank 1 and query 1 leaves it, and leaves the top 5.
    assert (moved["rescued_top1"], moved["lost_top1"], moved["rescued_top5"], moved["lost_top5"]) == (2, 1, 0, 1)
    assert moved["stages"] == "stage1 -> stage2" and moved["queries"] == 3
    assert moved["rr_change"] == pytest.approx(((1 - 1 / 2) + (1 / 7 - 1) + (1 - 1 / 4)) / 3)


def test_demotions_are_of_the_truths_a_single_score_has_first():
    table = sd.demotions(positions(), ["joint_mean", "stage1"], "stage2").filter(pl.col("cls") == "C3")
    got = {r["single"]: r for r in table.iter_rows(named=True)}
    assert (got["joint_mean"]["first"], got["joint_mean"]["then_below_1"], got["joint_mean"]["still_first"]) == (1, 0, 1)
    assert (got["stage1"]["first"], got["stage1"]["then_below_1"], got["stage1"]["then_below_5"], got["stage1"]["then_below_25"]) == (1, 1, 1, 0)
    assert (got["any"]["first"], got["any"]["then_below_5"], got["any"]["still_first"]) == (2, 1, 1)


def test_table_joins_the_scores_to_the_shortlist_rows(tmp_path):
    keys = {"qid": [1, 1, 2], "ik14": ["a", "b", "c"]}
    pl.DataFrame(keys | {"formula": ["X", "X", "Y"], "smiles": ["C"] * 3}).write_parquet(tmp_path / "short.parquet")
    beyond = {"qid": [1, 1, 2, 2], "ik14": ["a", "b", "c", "z"]}  # the stages rank the pool, not the shortlist
    pl.DataFrame(beyond | {"is_true": [True, False, False, True], "rank_score": [.1, .2, .3, .4]}).write_parquet(tmp_path / "one.parquet")
    pl.DataFrame(beyond | {"is_true": [True, False, False, True], "rank_score": [.9, .8, .7, .6]}).write_parquet(tmp_path / "two.parquet")
    pl.DataFrame({"qid": [1], "ik14": ["a"], "fwd_ll": [-3.0]}).write_parquet(tmp_path / "fwd.parquet")
    pl.DataFrame(keys | {"e2s_lr": [1.0, 2.0, 3.0]}).write_parquet(tmp_path / "e2s.parquet")
    got = sd.table(tmp_path / "short.parquet", tmp_path / "one.parquet", tmp_path / "two.parquet",
                   {"fwd_ll": tmp_path / "fwd.parquet"}, tmp_path / "e2s.parquet").sort("qid", "ik14")
    assert got.columns == ["qid", "ik14", "formula", "stage1", "is_true", "stage2", "fwd_ll", "e2s_lr"]
    assert got["stage1"].to_list() == [.1, .2, .3] and got["stage2"].to_list() == [.9, .8, .7]
    assert got["fwd_ll"].to_list() == [-3.0, None, None] and got["is_true"].to_list() == [True, False, False]
