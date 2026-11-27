import numpy as np
import polars as pl

from scripts.v7_c3_portfolio.route import build_plan, router_ranks


def _actions(qids, keys):
    return pl.DataFrame({
        "qid": qids,
        "keys": pl.Series([[k] for k in keys], dtype=pl.List(pl.String)),
        "slots": pl.Series([[1] for _ in keys], dtype=pl.List(pl.Int32)),
    })


def test_router_finite_rank_and_stable_ties():
    assert router_ranks(np.array([.5, np.nan, .5, .4]), np.array([7, 3, 4, 9])).tolist() == [2, 5, 1, 3]


def test_cross_tier_and_guards_leave_parent_intact():
    labels = pl.DataFrame({
        "qid": [1, 2, 3, 4, 5],
        "admit": [True, True, False, True, True],
        "v2_rank": [1, 552, 553, 554, 1_400],
        "v7_rank": [552, 1, 550, 554, 555],
        "truth_key": ["a", "b", "c", "d", "e"],
    })
    prefix = _actions([1, 3], ["p1", "p3"])
    suffix = _actions([2, 4, 5], ["s2", "s4", "s5"])
    veto = pl.DataFrame({"qid": [4]})
    old = build_plan(labels, prefix, suffix, veto, 30, "v2")
    new = build_plan(labels, prefix, suffix, veto, 30, "v7")
    assert old["keys"].to_list() == [["p1"], ["s2"], [], [], []]
    assert new["keys"].to_list() == [[], [], [], [], ["s5"]]
    assert new["available"].to_list() == [False, False, True, True, True]
