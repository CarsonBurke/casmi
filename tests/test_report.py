import polars as pl
import pytest

from casmi.eval.report import report, true_ranks


def test_true_ranks_ties_and_missing():
    c = pl.DataFrame({
        "qid": [0, 0, 0, 1, 1, 2],
        "key": list("abcdef"),
        "is_true": [False, True, False, False, False, True],
        "s": [2.0, 1.0, 1.0, 0.0, 1.0, None],
    })
    r = dict(true_ranks(c, "s").iter_rows())
    assert r == {0: 2.5, 2: 1.0}


def test_report_headline():
    c = pl.DataFrame({"qid": [0, 0, 1], "key": ["a", "b", "c"], "is_true": [True, False, True], "s": [1.0, 0.0, 0.0]})
    q = pl.DataFrame({"qid": [0, 1, 2], "pool": ["np", "np", "np"], "cls": ["C1", "C2", "C3"]})
    table, head = report(c, q, "s")
    assert head == pytest.approx((0.16 + 0.45) / 2)  # the pub pool is empty here
    assert table.filter(pl.col("cls") == "C3")["recall"][0] == 0.0


def test_true_ranks_multiple_true_rows():
    # Two tautomeric true rows: the best one counts and the other never pushes it down.
    c = pl.DataFrame({"qid": [0, 0, 0, 0], "is_true": [True, False, True, False], "s": [3.0, 2.0, 1.0, 0.5]})
    assert dict(true_ranks(c, "s").iter_rows()) == {0: 1.0}
    c = c.with_columns(pl.Series("s", [1.0, 2.0, 3.0, 4.0]))
    assert dict(true_ranks(c, "s").iter_rows()) == {0: 2.0}
