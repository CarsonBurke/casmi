import numpy as np
import polars as pl
import pytest

from casmi.absent.shift_seed import Route, Site
from scripts.editsearch import c3_site_benchmark as bench


def _route(anchor, removed=0):
    return Route(Site(anchor, removed, 0), None)


def test_atom_site_pruning_uses_common_anchor_space_and_consistent_cost():
    routes = [_route(0, 3), _route(1), _route(2), _route(0)]
    right = np.array([0., .1, .4])
    shuffled = np.array([.4, 0., .1])
    assert bench._site_ranks(routes, right, shuffled) == {0: (1, 3, 1), 1: (2, 2, 3), 2: (3, 1, 2)}
    assert bench._site_ranks(routes[:3], right, shuffled) == {0: (3, 3, 1), 1: (1, 2, 3), 2: (2, 1, 2)}


def test_exact_drawing_is_counted_once_and_top_two_site_control_is_matched():
    donor = bench.Donor(1, 8, 9, "CC", "C2H6")
    keys = {"A": "A" * 14, "B": "B" * 14, "alias": "B" * 14}
    tickets = (
        (bench.Ticket(0, "C3H8", _route(0), 2., -1., 0., (1, 3, 1), 3, True), donor, "A"),
        (bench.Ticket(0, "C3H8", _route(1), 1.9, 2., -1., (2, 1, 3), 3, True), donor, "B"),
        (bench.Ticket(0, "C3H8", _route(2), 1., 1., 1., (3, 2, 2), 3, True), donor, "alias"),
    )
    candidates, witnesses = bench._rank(2, list(tickets), keys)
    frame = pl.DataFrame(candidates, schema=bench.CANDIDATE_SCHEMA, orient="row")
    assert len(witnesses) == 3
    assert frame.filter(arm="prior")["mkey"].to_list() == [keys["A"], keys["B"]]
    assert frame.filter(arm="atom")["mkey"].to_list() == [keys["B"], keys["A"]]
    assert frame.filter(arm="atom_pruned")["mkey"].to_list() == [keys["B"]]
    assert frame.filter(arm="shuffle_pruned")["mkey"].to_list() == [keys["A"], keys["B"]]
    allowed = pl.DataFrame({"qid": [2], "formula": ["C3H8"]})
    bench._verify_arms(frame, allowed)
    with pytest.raises(ValueError, match="formula membership"):
        bench._verify_arms(frame, allowed.with_columns(formula=pl.lit("C4H10")))


def test_late_empty_arm_and_missing_exact_witness_keep_zero_metrics():
    values = pl.DataFrame({"qid": [1, 2], "issued_truth_formula": [True, False],
                           "direct": [True, False], "macro": [False, True], "attainable": [True, False],
                           "n_feasible": [1, 0],
                           **{arm: [None, None] for arm in bench.ARMS},
                           **{f"site_{arm}": [None, None] for arm in bench.RANKERS}},
                          schema_overrides={name: pl.Int64 for name in
                                            (*bench.ARMS, *(f"site_{arm}" for arm in bench.RANKERS))})
    result = bench._endpoints(values, ("n_feasible",))
    assert result["queries"] == 2
    assert result["issued_truth_formula"] == result["attainable_in_frozen_menu"] == 1
    assert result["site_eligible_truths"] == result["candidate_metrics"]["atom"]["mrr_at_25"] == 0
    assert result["candidate_metrics"]["atom"]["direct_macro_union"] == 2
