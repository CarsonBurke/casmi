import polars as pl
import pytest

from scripts.ceiling_audit.losses import apply_actions, classify, rank_ledger


def test_ledger_reads_metric_keys_once_and_preserves_tie_uncertainty():
    queries = pl.DataFrame({"qid": [1, 2, 3], "truth_key": ["truth"] * 3, "truth_formula": ["C2H6O"] * 3})
    scores = pl.DataFrame({
        "qid": [1, 1, 1, 2, 2, 3],
        "key": ["rival", "rival", "truth", "truth", "other", "other"],
        "ik14": ["rival_a", "rival_b", "truth", "truth", "other", "other"],
        "formula": ["C2H6O"] * 6,
        "score": [3.0, 2.0, 1.0, 0.5, 0.5, 0.5],
    })

    ledger, rivals = rank_ledger(queries, scores)
    assert ledger["loss"].to_list() == ["strict_rank_loss", "top_tie", "missing_ranked_key"]
    assert ledger["rr"].to_list() == pytest.approx([0.5, 0.75, 0.0])
    assert rivals.sort("qid")["rival_key"].to_list() == ["rival", "other"]


def test_an_unsupported_co_winner_preserves_unresolved_status():
    ledger = pl.DataFrame({"qid": [1, 2, 3, 4], "loss": ["strict_rank_loss"] * 3 + ["top_tie"]})
    rivals = pl.DataFrame({
        "qid": [1, 1, 2, 3, 4],
        "rival_key": ["overlap", "untested", "separated", "other_formula", "tie"],
        "same_formula": [True, True, True, False, True],
    })
    evidence = pl.DataFrame({
        "qid": [1, 2],
        "rival_key": ["overlap", "separated"],
        "replicate_scale_status": ["overlap", "separated"],
    })
    assert classify(ledger, rivals, evidence)["loss"].to_list() == [
        "unresolved", "replicate_scale_separated", "cross_formula", "top_tie",
    ]


def test_two_inserts_at_the_same_gap_preserve_the_action_order():
    shelf = pl.DataFrame({
        "qid": [1, 1, 1], "key": ["a", "b", "c"], "ik14": ["a", "b", "c"],
        "formula": ["C2H6O"] * 3, "legacy_2q": [0.8, 0.8, 0.3],
    })
    plan = pl.DataFrame({"qid": [1], "keys": [["second", "third"]], "slots": [[2, 3]]})
    geometry = pl.DataFrame({"qid": [1], "gap_1": [1], "gap_2": [3], "gap_3": [3], "gap_5": [4]})
    generated = plan.explode("keys", "slots", empty_as_null=False).select("qid", pl.col("keys").alias("key"))
    ranked = apply_actions(shelf, plan, geometry, generated).sort("score", descending=True)
    assert set(ranked["key"][:2]) == {"a", "b"}
    assert ranked["score"][0] == ranked["score"][1]
    assert ranked["key"][2:].to_list() == ["second", "third", "c"]
