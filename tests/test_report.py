import polars as pl
import pytest

from casmi.eval.report import query_weights, report, true_ranks, truth_literature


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


def test_c2_obscurity_reweights_toward_unstudied_truths():
    # Two C2 queries: an obscure truth (literature 0) ranked first, a famous one (literature 500) missed.
    c = pl.DataFrame({"qid": [0, 0, 1, 1], "is_true": [True, False, True, False], "s": [1.0, 0.0, 0.0, 1.0],
                      "pc_literature": [0.0, 9.0, 500.0, 0.0]})
    q = pl.DataFrame({"qid": [0, 1], "pool": ["pub", "pub"], "cls": ["C2", "C2"]})
    mrr_w = {a: report(c, q, "s", a)[0]["mrr_w"][0] for a in (0.0, 1.0)}
    assert mrr_w[0.0] == pytest.approx((1 + 0.5) / 2)
    # At full obscurity the bins get weights 0.467 / 0.5 and 0.008 / 0.5.
    assert mrr_w[1.0] == pytest.approx((0.467 * 1 + 0.008 * 0.5) / (0.467 + 0.008))
    w = query_weights(q, truth_literature(c), 1.0, pools={"pub": 1.0})
    assert w["w"].sum() == pytest.approx(0.45)


def test_bootstrap_paired_difference():
    import numpy as np

    from casmi.eval.report import bootstrap

    rng = np.random.default_rng(0)
    rows, qs = [], []
    for q in range(400):
        pool, cls = ["np", "pub"][q % 2], ["C1", "C2", "C3"][q % 3]
        qs.append({"qid": q, "pool": pool, "cls": cls})
        for c in range(10):
            true = c == 0
            rows.append({"qid": q, "is_true": true, "pc_literature": 1.0,
                         "good": (5.0 if true else 0.0) + rng.normal(), "bad": rng.normal()})
    cands, queries = pl.DataFrame(rows), pl.DataFrame(qs)
    b = bootstrap(cands, queries, ["bad", "good"], n=300)
    good = b.row(1, named=True)
    assert good["ci90_lo"] - 1e-9 <= good["headline"] <= good["ci90_hi"] + 1e-9
    assert good["diff_ci90_lo"] > 0 and good["p_better"] == 1.0
    assert b.row(0, named=True)["diff"] == 0.0
