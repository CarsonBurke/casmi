import numpy as np
import polars as pl
import pytest

from casmi.e2s.evaluate import (
    attach,
    cells,
    coverage,
    last,
    paired,
    read_scores,
    replaced,
    same_formula,
    truth_groups,
)
from casmi.eval.report import tie_counts


def table(rows: list[tuple], columns: list[str]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=columns, orient="row").cast({"qid": pl.UInt32})


def scores(rows: list[tuple]) -> pl.DataFrame:
    """(qid, ik14, score) rows with the twin equal to the score, as `read_scores` gives a table without one."""
    return table(rows, ["qid", "ik14", "score"]).with_columns(pl.col("score").cast(pl.Float64), score_non_np=pl.col("score"))


def position(cands: pl.DataFrame, score: str = "rank_score") -> dict[int, tuple[int, int]]:
    """qid -> (negatives above, negatives tied with) its best true row."""
    return {q: (b, t) for q, b, t in tie_counts(cands.with_columns(mkey=pl.col("ik14")), score).iter_rows()}


# Query 0: the truth "a" is second of four in stage 1 and on the shortlist of three. Query 1: the truth "h" is
# last in stage 1 and off the shortlist.
STAGE1 = table([(0, "a", True, 3.0), (0, "b", False, 4.0), (0, "c", False, 2.0), (0, "d", False, 1.0),
                (1, "e", False, 9.0), (1, "f", False, 8.0), (1, "g", False, 7.0), (1, "h", True, 6.0)],
               ["qid", "ik14", "is_true", "rank_score"]).with_columns(rank_score_non_np=pl.col("rank_score"))
SHORT = np.array([True, True, True, False, True, True, True, False])


def test_read_scores_twin_and_nan(tmp_path):
    path = tmp_path / "scores.parquet"
    pl.DataFrame({"qid": [0, 0], "ik14": ["a", "b"], "score": [1.5, float("nan")], "other": [0, 0]}).write_parquet(path)
    t = read_scores(path)
    assert t.columns == ["qid", "ik14", "score", "score_non_np"] and t.schema["qid"] == pl.UInt32
    assert t["score"].to_list() == [1.5, None] and t["score_non_np"].to_list() == [1.5, None]
    pl.DataFrame({"qid": [0], "ik14": ["a"], "score": [1.0], "score_non_np": [-2.0]}).write_parquet(path)
    assert read_scores(path)["score_non_np"].to_list() == [-2.0]
    pl.DataFrame({"qid": [0], "ik14": ["a"], "score": [float("-inf")]}).write_parquet(path)
    with pytest.raises(ValueError, match="infinite"):
        read_scores(path)


def test_replacement_reorders_the_shortlist_and_lifts_it():
    # The off-shortlist "d" and "h" get scores far above everything: they are not shortlist rows, so not read.
    s = scores([(0, "a", 5.0), (0, "b", 1.0), (0, "c", 7.0), (0, "d", 1e6), (1, "e", 1.0), (1, "f", 2.0), (1, "g", 3.0), (1, "h", 1e6)])
    new, cover = replaced(STAGE1, SHORT, s)
    assert position(new) == {0: (1, 0), 1: (3, 0)}  # "c" alone above the truth; the whole shortlist above "h"
    assert position(STAGE1) == {0: (1, 0), 1: (3, 0)} and new["rank_score"][1] < new["rank_score"][0]  # "b" was above
    lifted = new.with_columns(short=pl.Series(SHORT)).group_by("short").agg(lo=pl.col("rank_score").min(), hi=pl.col("rank_score").max())
    assert lifted.filter("short")["lo"].item() > lifted.filter(~pl.col("short"))["hi"].item()
    off = new.filter(~pl.Series(SHORT)).sort("qid")["rank_score"].to_numpy()
    assert np.array_equal(np.argsort(off), np.argsort(STAGE1.filter(~pl.Series(SHORT)).sort("qid")["rank_score"].to_numpy()))
    assert cover == {"rows": 6, "scored_rows": 6, "truths": 1, "scored_truths": 1, "queries": 2, "scored_truth_queries": 1}


def test_replacement_twin_orders_its_own_column():
    s = scores([(0, "a", 5.0), (0, "b", 1.0), (0, "c", 7.0)]).with_columns(score_non_np=-pl.col("score"))
    new, _ = replaced(STAGE1, SHORT, s)
    assert position(new, "rank_score")[0] == (1, 0) and position(new, "rank_score_non_np")[0] == (1, 0)
    assert new.filter(pl.col("ik14") == "b")["rank_score_non_np"].item() > new.filter(pl.col("ik14") == "a")["rank_score_non_np"].item()


def test_missing_scores_rank_last_on_the_shortlist():
    # The truth is the lowest scored row: only the scored "b" is above it; the unscored "c" (NaN as null) is below.
    new, cover = replaced(STAGE1, SHORT, scores([(0, "a", -50.0), (0, "b", -40.0), (0, "c", None)]))
    assert position(new)[0] == (1, 0) and (cover["scored_rows"], cover["scored_truths"]) == (2, 1)
    # An unscored truth is below every scored row and tied with the other unscored one, still above stage 1's rest.
    new, cover = replaced(STAGE1, SHORT, scores([(0, "b", 1e9)]))
    assert position(new)[0] == (1, 1) and cover["scored_truths"] == 0
    assert new.filter(pl.col("ik14") == "a")["rank_score"].item() > new.filter(pl.col("ik14") == "d")["rank_score"].item()
    # No score at all: the shortlist is one tie above the rest.
    new, _ = replaced(STAGE1, SHORT, scores([(0, "a", 1.0)]).head(0))
    assert position(new) == {0: (0, 2), 1: (3, 0)}


def test_last_is_below_scores_of_any_magnitude():
    t = pl.DataFrame({"score": [1e30, None, -1e30]}).select(last("score"))["score"]
    assert t[1] < t[2] and t.null_count() == 0


def test_attach_refuses_repeated_candidates():
    with pytest.raises(AssertionError, match="repeat"):
        attach(STAGE1, scores([(0, "a", 1.0), (0, "a", 2.0)]))


# Query 0 (np/C2): formula X holds the truth "a"; formula Y's rows outscore it and are not read. Query 1 (pub/C3):
# the truth "f" in X is unscored. Query 2 has no truth and is not read.
ROWS = table([(0, "a", "X", True, 1.0), (0, "b", "X", False, 2.0), (0, "c", "X", False, 0.0), (0, "d", "Y", False, 9.0),
              (0, "e", "Y", False, 8.0), (1, "f", "X", True, 3.0), (1, "g", "X", False, 1.0), (1, "h", "Z", False, 5.0),
              (2, "i", "X", False, 1.0)], ["qid", "ik14", "formula", "is_true", "ref"])
META = table([(0, "np", "C2"), (1, "pub", "C3"), (2, "pub", "C2")], ["qid", "pool", "cls"])


def test_truth_groups_keeps_the_truths_formula():
    assert truth_groups(ROWS)["ik14"].to_list() == ["a", "b", "c", "f", "g"]


def test_same_formula_reads_only_the_truths_formula():
    s = scores([(0, "a", 5.0), (0, "b", 1.0), (0, "c", 7.0), (0, "d", 99.0), (0, "e", 98.0), (1, "g", 0.0), (2, "i", 4.0)])
    out = same_formula(ROWS, s, ("ref",), META)
    assert out["coverage"] == {"rows": 5, "scored_rows": 4, "truths": 2, "scored_truths": 1, "queries": 2, "scored_truth_queries": 1}
    everyone, covered = out["all"]["cells"], out["scored"]["cells"]
    # Query 0: "c" alone above the truth (formula Y's 99 and 98 are not read), RR 1/2. Query 1: the unscored truth
    # is below the scored "g", RR 1/2. The reference: second of three, and first.
    assert everyone["score"]["np/C2"] == {"n": 1, "rr25": 0.5} and everyone["score"]["pub/C3"] == {"n": 1, "rr25": 0.5}
    assert everyone["ref"]["np/C2"]["rr25"] == 0.5 and everyone["ref"]["pub/C3"]["rr25"] == 1.0
    assert everyone["score"]["all"]["n"] == 2 and everyone["score"]["pub/C2"] == {"n": 0, "rr25": None}
    assert everyone["score"]["np/pub C2/C3 macro"]["rr25"] is None  # np/C3 and pub/C2 have no query
    assert covered["score"]["all"] == {"n": 1, "rr25": 0.5} and covered["ref"]["all"] == {"n": 1, "rr25": 0.5}
    assert out["all"]["paired"]["score - ref"]["all"] == {"n": 2, "diff": -0.25, "ci90": pytest.approx([-0.5, 0.0])}
    assert set(out["all"]["paired"]["score - ref"]) == {"all", "np/C2", "pub/C3", "np/pub C2/C3"}


def test_same_formula_unscored_rows_are_last_not_neutral():
    # "b" is unscored and the truth is below the query's mean score: neutral would put "b" above it.
    out = same_formula(ROWS, scores([(0, "a", -1.0), (0, "c", 10.0)]), ("ref",), META)
    assert out["all"]["cells"]["score"]["np/C2"]["rr25"] == 0.5
    # Nothing scored: every group is one tie (expected RR of a three-way and a two-way tie) and no query is "scored".
    out = same_formula(ROWS, scores([(0, "a", 1.0)]).head(0), ("ref",), META)
    assert out["all"]["cells"]["score"]["np/C2"]["rr25"] == pytest.approx((1 + 1 / 2 + 1 / 3) / 3)
    assert out["all"]["cells"]["score"]["pub/C3"]["rr25"] == pytest.approx(0.75) and "scored" not in out


def test_cells_macro_and_paired_cells():
    r = table([(0, "np", "C2", 1.0, 0.5), (1, "np", "C3", 0.5, 0.5), (2, "pub", "C2", 0.0, 1.0), (3, "pub", "C3", 0.25, 0.0),
               (4, "pub", "C3", 0.75, 0.0), (5, "e180", "C2", 1.0, 1.0)], ["qid", "pool", "cls", "rr", "rr_ref"])
    c = cells(r)
    assert c["np/pub C2/C3 macro"]["rr25"] == pytest.approx((1.0 + 0.5 + 0.0 + 0.5) / 4)  # equal cells, not queries
    assert c["e180 C2/C3 macro"]["rr25"] is None and c["e180"] == {"n": 1, "rr25": 1.0} and c["pub/C3"]["n"] == 2
    d = paired(r, np.random.default_rng(0))
    assert d["np/pub C2/C3"]["n"] == 5 and d["np/pub C2/C3"]["diff"] == pytest.approx(0.1)
    assert d["np/pub C2/C3"]["ci90"][0] < 0.1 < d["np/pub C2/C3"]["ci90"][1]
    assert d["e180/C2"] == {"n": 1, "diff": 0.0, "ci90": [0.0, 0.0]} and "e180/C3" not in d and "np/C1" not in d


def test_coverage_counts_scored_rows_and_truths():
    t = attach(STAGE1.select("qid", "ik14", "is_true"), scores([(0, "a", 1.0), (0, "b", None), (1, "e", 2.0)]))
    assert coverage(t) == {"rows": 8, "scored_rows": 2, "truths": 2, "scored_truths": 1, "queries": 2, "scored_truth_queries": 1}
