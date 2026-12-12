import numpy as np
import polars as pl
import pytest

from casmi.eval.report import (
    NO_SPECTRA_SHARE,
    bootstrap,
    query_weights,
    reciprocal_ranks,
    tie_counts,
    report,
    true_ranks,
    truth_popularity,
)
from casmi.metric import grouped_rr
from casmi.studies.query_rr import per_query



def distinct(*args, **kwargs) -> pl.DataFrame:
    """A candidate table whose rows are distinct structures: a metric key of its own each (`tie_counts`)."""
    c = pl.DataFrame(*args, **kwargs)
    return c.with_columns(mkey=pl.int_range(pl.len()).cast(pl.String))

def test_true_ranks_ties_and_missing():
    c = distinct({
        "qid": [0, 0, 0, 1, 1, 2],
        "key": list("abcdef"),
        "is_true": [False, True, False, False, False, True],
        "s": [2.0, 1.0, 1.0, 0.0, 1.0, None],
    })
    r = dict(true_ranks(c, "s").iter_rows())
    assert r == {0: 2.5, 2: 1.0}


def test_report_headline():
    c = distinct({"qid": [0, 0, 1], "key": ["a", "b", "c"], "is_true": [True, False, True], "s": [1.0, 0.0, 0.0]})
    q = pl.DataFrame({"qid": [0, 1, 2], "pool": ["np", "np", "np"], "cls": ["C1", "C2", "C3"], "nn_lib": 0.5})
    table, head = report(c, q, "s")
    assert head == pytest.approx(0.16 + 0.45)  # the pub pool is empty here, so np carries every class
    assert table.filter(pl.col("cls") == "C3")["recall"][0] == 0.0


def tied(c: pl.DataFrame, ties: str) -> dict[int, float]:
    return dict(reciprocal_ranks(c, "s", ties).iter_rows())


def test_tie_definitions_differ_only_on_ties():
    # q0: a two-way tie at the top (the audit's .6667 against .75); q1: untied rank 2; q2: tied at ranks 24-26,
    # where the midrank 25 still scores but a tie order puts the truth beyond 25 two times in three.
    c = distinct({"qid": [0, 0, 1, 1, 1] + [2] * 26, "is_true": [True, False, False, True, False, True] + [False] * 25,
                      "s": [1.0, 1.0, 2.0, 1.0, 0.0, 1.0] + [2.0] * 23 + [1.0] * 2})
    midrank, expected = tied(c, "midrank"), tied(c, "expected")
    assert midrank == pytest.approx({0: 2 / 3, 1: 0.5, 2: 1 / 25})
    assert midrank == {q: 1 / rank for q, rank in true_ranks(c, "s").iter_rows()}  # 1 / the midrank, within 25
    assert expected == pytest.approx({0: 0.75, 1: 0.5, 2: 1 / 24 / 3 + 1 / 25 / 3})
    assert dict(reciprocal_ranks(c, "s").iter_rows()) == midrank  # the historical default
    # The canonical definition is the one the posterior judge and LB calibration use.
    qid = c["qid"].to_numpy()
    starts = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1]])
    assert per_query(starts, c["is_true"].to_numpy(), c["s"].to_numpy()) == pytest.approx([expected[q] for q in range(3)])


def test_report_counts_ties_as_asked():
    c = distinct({"qid": [0, 0, 1, 1], "is_true": [True, False, True, False], "s": [1.0, 1.0, 1.0, 0.0],
                      "in_coconut": True, "pc_literature": 0, "pc_patents": 0.0, "pc_synonyms": 0})
    q = pl.DataFrame({"qid": [0, 1], "pool": ["np", "pub"], "cls": ["C1", "C1"], "nn_lib": 0.5})
    table, head = report(c, q, "s")
    assert table["mrr"].to_list() == pytest.approx([2 / 3, 1.0]) and table["top1"].to_list() == [0.0, 1.0]
    table, head_expected = report(c, q, "s", ties="expected")
    assert table["mrr"].to_list() == pytest.approx([0.75, 1.0]) and table["top1"].to_list() == [0.5, 1.0]
    w = dict(query_weights(q, truth_popularity(c)).iter_rows())
    assert head_expected - head == pytest.approx(w[0] * (0.75 - 2 / 3))
    boot = {t: bootstrap(c, q, ["s"], n=10, ties=t)["headline"][0] for t in ("midrank", "expected")}
    assert boot == pytest.approx({"midrank": head, "expected": head_expected})


def test_true_ranks_multiple_true_rows():
    # Two tautomeric true rows: the best one counts and the other never pushes it down.
    c = distinct({"qid": [0, 0, 0, 0], "is_true": [True, False, True, False], "s": [3.0, 2.0, 1.0, 0.5]})
    assert dict(true_ranks(c, "s").iter_rows()) == {0: 1.0}
    c = c.with_columns(pl.Series("s", [1.0, 2.0, 3.0, 4.0]))
    assert dict(true_ranks(c, "s").iter_rows()) == {0: 2.0}


def _with_counts(c: pl.DataFrame) -> pl.DataFrame:
    # Popularity from literature alone: log1p(literature).
    return c.with_columns(pc_patents=pl.lit(0.0), pc_synonyms=pl.lit(0))


def test_c2_obscurity_reweights_toward_unstudied_truths():
    # Two C2 queries: an obscure, poorly covered truth (literature 0, coverage 0.3: cell (0, 0)) ranked
    # first, a famous, well covered one (literature 500, coverage 0.9: cell (4, 2)) at rank 2.
    c = _with_counts(distinct({"qid": [0, 0, 1, 1], "is_true": [True, False, True, False], "s": [1.0, 0.0, 0.0, 1.0],
                                   "pc_literature": [0.0, 9.0, 500.0, 0.0]}))
    q = pl.DataFrame({"qid": [0, 1], "pool": ["pub", "pub"], "cls": ["C2", "C2"], "nn_lib": [0.3, 0.9]})
    mrr_w = {a: report(c, q, "s", a)[0]["mrr_w"][0] for a in (0.0, 1.0)}
    assert mrr_w[0.0] == pytest.approx((1 + 0.5) / 2)
    t = NO_SPECTRA_SHARE
    assert mrr_w[1.0] == pytest.approx((t[0, 0] * 1 + t[4, 2] * 0.5) / (t[0, 0] + t[4, 2]))
    w = query_weights(q, truth_popularity(c), 1.0, pools={"pub": 1.0})
    assert w["w"].sum() == pytest.approx(0.45)


def test_c3_reweights_by_coverage_alone():
    c = _with_counts(distinct({"qid": [0, 1], "is_true": False, "s": 0.0, "pc_literature": 0.0}))
    q = pl.DataFrame({"qid": [0, 1], "pool": ["pub", "pub"], "cls": ["C3", "C3"], "nn_lib": [0.3, 0.9]})
    w = dict(query_weights(q, truth_popularity(c), 1.0, pools={"pub": 1.0}).iter_rows())
    m = NO_SPECTRA_SHARE.sum(1)
    assert w[0] == pytest.approx(0.39 * m[0] / (m[0] + m[4])) and w[1] == pytest.approx(0.39 * m[4] / (m[0] + m[4]))


def test_c2_cells_are_shared_across_pools():
    # np samples only famous C2 truths, pub only obscure ones. At full obscurity the obscure cell's target
    # share goes to pub's obscure queries rather than to np's least famous ones.
    lit = {0: 500.0, 1: 50.0, 2: 0.0, 3: 0.0}  # popularity bins 2, 1, 0, 0
    c = _with_counts(distinct({"qid": list(lit), "is_true": True, "s": 1.0, "pc_literature": list(lit.values())}))
    q = pl.DataFrame({"qid": list(lit), "pool": ["np", "np", "pub", "pub"], "cls": "C2", "nn_lib": 0.3})
    w = dict(query_weights(q, truth_popularity(c), 1.0).iter_rows())
    assert sum(w.values()) == pytest.approx(0.45)
    t = NO_SPECTRA_SHARE[0]
    present = t[0] + t[1] + t[2]
    assert w[2] + w[3] == pytest.approx(0.45 * t[0] / present)
    assert w[0] == pytest.approx(0.45 * t[2] / present) and w[1] == pytest.approx(0.45 * t[1] / present)
    w0 = dict(query_weights(q, truth_popularity(c), 0.0).iter_rows())
    assert all(v == pytest.approx(0.45 / 4) for v in w0.values())  # pool-balanced without reweighting


def test_bootstrap_paired_difference():
    import numpy as np

    from casmi.eval.report import bootstrap

    rng = np.random.default_rng(0)
    rows, qs = [], []
    for q in range(400):
        pool, cls = ["np", "pub"][q % 2], ["C1", "C2", "C3"][q % 3]
        qs.append({"qid": q, "pool": pool, "cls": cls, "nn_lib": 0.5})
        for c in range(10):
            true = c == 0
            rows.append({"qid": q, "is_true": true, "pc_literature": 1.0, "pc_patents": 0.0, "pc_synonyms": 0,
                         "good": (5.0 if true else 0.0) + rng.normal(), "bad": rng.normal()})
    cands, queries = distinct(rows), pl.DataFrame(qs)
    b = bootstrap(cands, queries, ["bad", "good"], n=300)
    good = b.row(1, named=True)
    assert good["ci90_lo"] - 1e-9 <= good["headline"] <= good["ci90_hi"] + 1e-9
    assert good["diff_ci90_lo"] > 0 and good["p_better"] == 1.0
    assert b.row(0, named=True)["diff"] == 0.0


def test_midrank_reproduces_the_historical_definition():
    # `true_ranks` as of 3c7b6d9, verbatim: frozen gates and recorded headlines depend on it.
    def historical(cands, score):
        scored = cands.select("qid", "is_true", pl.col(score).cast(pl.Float64).fill_nan(None).fill_null(-float("inf")).alias("s"))
        truth = scored.filter(pl.col("is_true")).group_by("qid").agg(pl.col("s").max().alias("s_true"))
        return (scored.filter(~pl.col("is_true")).join(truth, on="qid", how="right").group_by("qid")
                .agg((1 + (pl.col("s") > pl.col("s_true")).sum() + 0.5 * (pl.col("s") == pl.col("s_true")).sum()).alias("rank")))

    rng = np.random.default_rng(0)
    n = 3000
    s = rng.integers(0, 6, n).astype(float)
    s[rng.random(n) < 0.05] = np.nan
    c = distinct({"qid": np.sort(rng.integers(0, 120, n)), "is_true": rng.random(n) < 0.05, "s": s})
    assert true_ranks(c, "s").sort("qid").equals(historical(c, "s").sort("qid"))
    rr = historical(c, "s").select("qid", pl.when(pl.col("rank") <= 25).then(1.0 / pl.col("rank")).otherwise(0.0).alias("rr"))
    assert reciprocal_ranks(c, "s").sort("qid").equals(rr.sort("qid"))


def test_rivals_count_once_per_metric_key():
    # query 0: rival "x" drawn three times above the truth, "y" once: rank 3, not 5; a drawing of the truth's key
    # ("t") below it is no rival. Query 1: a keyless rival stands alone, the two ties of key "z" count once.
    c = pl.DataFrame({"qid": [0] * 6 + [1] * 4,
                      "is_true": [True, False, False, False, False, False, True, False, False, False],
                      "s": [1.0, 3.0, 2.5, 2.0, 1.5, 0.5, 1.0, 1.0, 1.0, 1.0],
                      "mkey": ["t", "x", "x", "x", "y", "t", "t", None, "z", "z"]})
    counts = {q: (b, t) for q, b, t in tie_counts(c, "s").iter_rows()}
    assert counts == {0: (2, 0), 1: (0, 2)}
    # a drawing of the truth's key above the true row is the truth: it stands for it
    lifted = c.with_columns(s=pl.when(pl.int_range(pl.len()) == 5).then(9.0).otherwise(pl.col("s")))
    assert dict((q, b) for q, b, _ in tie_counts(lifted, "s").iter_rows())[0] == 0


def test_key_counts_agree_with_grouped_rr():
    rng = np.random.default_rng(1)
    n = 3000
    qid = np.sort(rng.integers(0, 150, n))
    c = pl.DataFrame({"qid": qid, "is_true": rng.random(n) < 0.05, "s": rng.integers(0, 6, n).astype(float),
                      "mkey": rng.integers(0, 12, n).astype(str)})
    starts = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1]])
    want = grouped_rr(starts, c["is_true"].to_numpy(), c["s"].to_numpy(), c["mkey"].to_list())
    got = dict(reciprocal_ranks(c, "s", ties="expected").iter_rows())
    for q, w in zip(qid[starts], want, strict=True):
        assert (np.isnan(w) and q not in got) or got[q] == pytest.approx(w)


def test_tie_counts_needs_metric_keys():
    with pytest.raises(ValueError, match="metric keys"):
        tie_counts(pl.DataFrame({"qid": [0], "is_true": [True], "s": [1.0]}), "s")
