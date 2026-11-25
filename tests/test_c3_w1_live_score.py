import polars as pl
import pytest

from scripts.editsearch.c3_w1_live_score import ID, _equal_bags, _score_exact, _support_summary


def rows():
    return pl.DataFrame({
        "bag_id": [1, 1, 2, 2, 3, 3], "qid": [11, 11, 22, 22, 33, 33],
        "rank": [0, 1, 0, 1, 0, 1], "ik14": list("abcdef"), "key": list("ABCDEF"),
        "formula": ["CH4"] * 6, "row": list(range(6)), "ok": [True] * 6,
    })


def test_reuse_requires_entire_ordered_drawings_and_scans():
    original = rows()
    incoming = original.with_columns(rank=pl.when(pl.col("bag_id") == 2).then(1 - pl.col("rank")).otherwise(pl.col("rank")))
    observed = pl.DataFrame({"bag_id": [1, 2, 3], "spectra": [[1, 2], [3], [4, 5]]})
    native = pl.DataFrame({"bag_id": [1, 2, 3], "spectra": [[1, 2], [3], [5, 4]]})
    assert _equal_bags(incoming, original, observed, native).to_list() == [1]
    assert not len(_equal_bags(incoming.head(1), original, observed, native))
    incoming = incoming.with_columns(row=pl.when(pl.col("ik14") == "a").then(50).otherwise(pl.col("row")))
    assert not len(_equal_bags(incoming, original, observed, native))


def test_exact_score_verifies_unsupported_issued_slots():
    source = rows().head(2).with_columns(ok=pl.Series([True, False]))
    bags = pl.DataFrame({"bag_id": [1], "spectra": [[301]]})
    predictions = source.select(ID).with_columns(score=pl.Series([-1., None]))
    assert _score_exact(source, predictions.reverse(), bags).sort("ik14").equals(predictions)
    with pytest.raises(ValueError, match="finite live scores"):
        _score_exact(source, predictions.with_columns(pl.col("score").fill_null(0.)), bags)


def test_support_bounds_keep_negative_baseline_and_offscreen_effects():
    q = pl.DataFrame({"in_470": [True, False, False, False], "triggered": [True, True, True, False],
                      "changed": [True, True, False, False], "control_rr": [0., .8, .2, .75],
                      "control_hit": [False, True, True, True], "policy_hit": [True, False, True, True],
                      "policy_scorable": [True, False, True, True]})
    result = _support_summary(q)
    assert result["w1"]["support_gains"] == result["w1"]["support_losses"] == 1
    assert result["w1"]["possible_paired_mrr25_delta"] == pytest.approx([-.2, .05])
    assert result["w1"]["lost_baseline_rr_on_dropped_truth"] == .2
    assert result["outside_470"]["possible_paired_mrr25_delta"] == pytest.approx([-.8/3, -.8/3])
    augmented = q.with_columns(reused=pl.Series([True, False, False, False]),
                               reused_rr=pl.Series([.5, 0., 0., 0.]))
    known = _support_summary(augmented)["w1"]
    assert known["known_paired_mrr25_delta"] == .125
    assert known["paired_mrr25_bounds_after_reuse"] == pytest.approx([-.075, -.075])
    assert known["fresh_unknown_bags"] == 1
