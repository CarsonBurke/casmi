import polars as pl
import pytest

from casmi.specworld.union_metrics import paired_report, query_outcomes, swapguard_report


def slate(rows, *, value="score"):
    return pl.DataFrame(rows, schema=["qid", "metric_key", value], orient="row")


def roster():
    return pl.DataFrame({
        "qid": [3, 2, 1, 4],
        "truth_key": ["C", "B", "A", "D"],
        "family": ["c", "a", "a", "d"],
        "cls": ["C3", "C2", "C1", "C3"],
        "pool": ["pub", "np", "pub", "pub"],
    })


def test_exact_key_ties_and_complete_roster():
    rows = slate([(1, "A", .1), (1, "X", .100001), (2, "X", .1), (3, "C", .5)])
    outcomes = query_outcomes(roster(), rows)
    assert outcomes["qid"].to_list() == [3, 2, 1, 4]
    assert outcomes["found"].to_list() == [True, False, True, False]
    assert outcomes["rr"].to_list() == [1.0, 0.0, .75, 0.0]

    c = slate([(1, "X", 2), (1, "A", 26), (4, "D", 3)], value="issued")
    issued = query_outcomes(roster(), c, rank_column="issued")
    assert issued["rr"].to_list() == [0.0, 0.0, 0.0, 1 / 3]
    assert issued["found"].to_list() == [False, False, True, True]
    assert query_outcomes(roster(), rows.head(0))["rr"].to_list() == [0.0] * 4


def test_family_paired_proposal_and_rank_decomposition():
    candidate = slate([(1, "A", 1.), (2, "B", 1.), (2, "X", 2.), (3, "C", 1.)])
    control = slate([(1, "A", 1), (2, "B", 1), (4, "D", 2)], value="issued")
    weights = pl.DataFrame({
        "qid": [1, 2, 3, 4, 5],
        "pool": ["pub", "np", "pub", "pub", "pub"],
        "absent": [False, False, True, True, True],
        "weight": [.1, .3, .1, .1, .4],
    }).with_columns(pl.col("qid").cast(pl.UInt32))
    summary = paired_report(
        roster(), candidate, {"v7-fix": control, "identity": candidate},
        chemistry_weights=weights, board_class_mix=True, cohort="w1-disj",
        rank_columns={"v7-fix": "issued"}, draws=128,
    )
    assert summary["queries"] == 4
    assert summary["families"] == 3
    plain = summary["plain"]["metrics"]
    assert plain["v7-fix_proposal_delta_mrr25"]["estimate"] == .125
    assert plain["v7-fix_ranking_delta_mrr25"]["estimate"] == -.125
    assert plain["v7-fix_delta_mrr25"]["estimate"] == 0
    assert plain["v7-fix_delta_recall"]["estimate"] == 0
    assert plain["identity_delta_mrr25"] == {"estimate": 0.0, "ci95": [0.0, 0.0]}
    weighted = summary["board_class_mix"]["metrics"]
    assert weighted["v7-fix_proposal_delta_mrr25"]["estimate"] == pytest.approx(.39 * .25)
    assert weighted["v7-fix_ranking_delta_mrr25"]["estimate"] == pytest.approx(-.45 / 2)
    assert weighted["v7-fix_delta_mrr25"]["estimate"] == pytest.approx(
        weighted["v7-fix_proposal_delta_mrr25"]["estimate"] + weighted["v7-fix_ranking_delta_mrr25"]["estimate"]
    )
    assert 0 < summary["board_class_mix"]["usable_bootstrap_draws"] < 128
    chemistry = summary["board_chemistry"]
    assert chemistry["metrics"]["v7-fix_proposal_delta_mrr25"]["estimate"] == pytest.approx(.60 * .25)
    assert chemistry["metrics"]["v7-fix_ranking_delta_mrr25"]["estimate"] == pytest.approx(-.30 / 2)


def test_boundaries_fail_closed():
    rows = slate([(1, "A", 1.)])
    with pytest.raises(ValueError, match="unique"):
        query_outcomes(roster(), pl.concat([rows, rows]))
    with pytest.raises(ValueError, match="outside"):
        query_outcomes(roster(), slate([(5, "A", 1.)]))
    with pytest.raises(ValueError, match="finite"):
        query_outcomes(roster(), slate([(1, "A", float("nan"))]))
    weights = pl.DataFrame({
        "qid": [1, 2, 3, 4],
        "pool": ["pub", "np", "pub", "pub"],
        "absent": [False, False, True, True],
        "weight": [.25] * 4,
    })
    no_c3 = roster().filter(pl.col("cls") != "C3")
    with pytest.raises(ValueError, match="missing mass 0.39"):
        paired_report(no_c3, rows, {"v7": rows}, board_class_mix=True)
    with pytest.raises(ValueError, match="missing target mass 0.5000"):
        paired_report(no_c3, rows, {"v7": rows}, chemistry_weights=weights, cohort="w1-disj")
    with pytest.raises(ValueError, match="must sum to one"):
        paired_report(roster(), rows, {"v7": rows}, chemistry_weights=weights.head(2), cohort="w1-disj")
    with pytest.raises(ValueError, match="every signed query"):
        distinct_qids = weights.with_columns(qid=pl.col("qid") + 10)
        paired_report(roster(), rows, {"v7": rows}, chemistry_weights=distinct_qids, cohort="w1-disj")
    with pytest.raises(ValueError, match="cohort='w1'"):
        paired_report(roster(), rows, {"v7": rows}, chemistry_weights=weights, cohort="np500")


def test_swapguard_keeps_archive_and_fixed_slate_separate():
    queries = roster().head(2)
    right = slate([(3, "C", 2.), (3, "Y", 1.), (2, "B", 2.), (2, "X", 1.)])
    perm = slate([(3, "X", 1.), (2, "X", 1.)])
    matched = right.with_columns(score=-pl.col("score")).reverse()
    report = swapguard_report(queries, right, perm, matched)
    assert report["queries"] == report["rho_usable"] == 2
    assert report["perm_mrr25"] == 0
    assert report["right_mrr25"] == 1
    assert report["matched_wrong_mrr25"] == .5
    assert report["median_rho"] == pytest.approx(-1.)
    assert report["passed"]
    flat = swapguard_report(queries, right, perm, matched.with_columns(score=pl.lit(0.)))
    assert flat["median_rho"] is None
    assert flat["rho_undefined"] == 2
    assert not flat["passed"]
    with pytest.raises(ValueError, match="same metric keys"):
        swapguard_report(queries, right, perm, matched.head(3))
    with pytest.raises(ValueError, match="entire signed query roster"):
        swapguard_report(queries, right, perm.head(1), matched)
