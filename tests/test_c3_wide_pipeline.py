import polars as pl
import pytest

from casmi.isoformer.c3_router import request_table
from kaggle.writer.c3_wide_pipeline import RerankedPrefix, partition, seed_candidates


def test_wide_route_preserves_prefix_and_never_replaces_a_guarded_out_slot():
    q = pl.DataFrame({"qid": list(range(10)), "spectra": [[i] for i in range(10)]})
    scores = q.select("qid").with_columns(p_absent=pl.lit(.5)).reverse()
    guard = q.select("qid", admit=pl.col("qid") != 1)
    old = request_table(scores, q, guard)
    wide = request_table(scores, q, guard, 50)
    prefix, suffix = partition(wide, len(q), 50)
    assert prefix.drop("route_rank").equals(old)
    assert suffix.select("qid", "route_rank").rows() == [(2, 3), (3, 4), (4, 5)]
    with pytest.raises(ValueError, match="outside"):
        partition(wide.with_columns(route_rank=pl.col("route_rank") + 5), len(q), 50)


def test_seed_candidates_bind_counted_router_drawing_and_order_by_incumbent():
    parent = pl.DataFrame({"qid": [3, 3, 3, 4], "ik14": ["a", "b", "c", "a"],
                           "smiles": ["C", "CC", "O", "C"], "formula": ["CH4", "C2H6", "H2O", "CH4"],
                           "score": [1., 2., 3., 4.]})
    counted = pl.DataFrame({"qid": [3, 3, 4], "ik14": ["a", "b", "a"]})
    suffix = pl.DataFrame({"qid": [3], "route_rank": [4]})
    assert seed_candidates(parent, counted, suffix).select("qid", "ik14").rows() == [(3, "b"), (3, "a")]


def test_prefix_preserves_skip_count_and_slots_while_verifier_reorders_keys():
    selected = pl.DataFrame({"qid": [7, 8], "keys": [["one", "two"], []], "slots": [[2, 5], []]})

    class FixedPlacement:
        def plan(self, candidates, requests):
            return selected

    verified = pl.DataFrame({"qid": [7, 7, 7, 8], "key": ["one", "two", "three", "x"],
                             "rank": [1, 2, 3, 1], "omni": [.2, .1, 1., 2.]})
    out = RerankedPrefix(FixedPlacement(), verified, ("omni",)).plan(pl.DataFrame(), pl.DataFrame())
    assert out.select("qid", "slots").equals(selected.select("qid", "slots"))
    assert out["keys"].to_list() == [["one", "three"], []]
