import polars as pl

from scripts.denovo.writer_benchmark import score


def test_writer_credit_separates_full_stock_absence_from_below_25():
    q = pl.DataFrame({"qid": [1, 2, 3, 4], "key": ["x", "y", "z", "p"],
                      "stock_present": [False, True, True, True], "baseline_rr": [0., 0., 1., .5]})
    issue = pl.DataFrame({"qid": [1, 2, 3, 4], "keys": [["other", "x"], ["y"], [], ["p"]]})
    result = score(q, issue).sort("qid")
    assert result["absent_credit"].to_list() == [.5, 0., 0., 0.]
    assert result["listed_gain"].to_list() == [0., 1., 0., .5]
    assert result["listed_loss"].to_list() == [0., 0., 1., 0.]
    assert result["delta"].to_list() == [.5, 1., -1., .5]


def test_zero_native_weight_keeps_uniform_interval():
    from scripts.denovo.writer_benchmark import intervals

    rows = pl.DataFrame({"formula": ["A", "B"], "delta": [.1, -.2], "judge_weight": [0., 0.]})
    out = intervals(rows)
    assert out["native"] is None
    assert out["uniform"] == [-.2, .1]
