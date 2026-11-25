import numpy as np
import polars as pl
import pytest
from scipy.special import expit

from scripts.iso_rag.held_read import bag_read, lane_result


def test_full_denominator_and_paired_calibration_are_separate():
    owners = np.arange(8)
    ids = np.arange(2 * len(owners))
    bags = pl.DataFrame({
        "bag_id": ids, "qid": np.repeat(owners, 2), "component": np.repeat(owners, 2),
        "bag_has_truth": ids % 2 == 0, "paired_eligible": ids < 14,
    })
    candidates = bags.head(14).select("bag_id", "qid", ik14=pl.col("bag_id").cast(pl.String),
                                      key=pl.col("bag_id").cast(pl.String), is_true="bag_has_truth",
                                      ok=pl.lit(True), rank=pl.lit(0))
    za = np.where(np.arange(14) % 2, 2., -1.)
    scores = candidates.select("bag_id", "qid", "ik14").with_columns(
        score=pl.lit(.25), z_absent=pl.Series(za), p_absent=pl.Series(expit(za - .25)),
    )
    rows = bag_read(bags, candidates, scores)
    result = lane_result(rows, "calibration")
    assert result["denominator_owners"] == 8
    assert result["paired_owners"] == 7
    assert result["present_mrr25"] == 7 / 8
    assert result["cross_fitted_absence"]["nll"] < result["native_absence"]["nll"]
    assert result["calibrator"]["slope"] > 0
    assert "calibrator" not in lane_result(rows, "selection")

    with pytest.raises(ValueError, match="disagrees with its unchunked logits"):
        bag_read(bags, candidates, scores.with_columns(p_absent=pl.lit(.5)))
    with pytest.raises(ValueError, match="frozen candidates"):
        bag_read(bags, candidates, scores.head(13))
