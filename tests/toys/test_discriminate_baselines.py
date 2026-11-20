"""T-B baselines: an unscored rival ranks below a scored truth; an unscored truth is a miss."""
import importlib.util
from pathlib import Path

import polars as pl

spec = importlib.util.spec_from_file_location("toyb_baselines", Path(__file__).parents[2] / "scripts/toys/discriminate/baselines.py")
bl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bl)


def test_unscored_rivals_rank_below_truth_and_unscored_truth_is_a_miss():
    z = pl.DataFrame({
        "mol_id": [1, 1, 1, 1, 2, 2, 2, 3, 3],
        "is_true": [False, True, False, False, True, False, False, True, False],
        "score": [None, 0.5, None, 0.9, None, 0.1, 0.2, 1.0, 1.0],
    })
    out = {r["mol_id"]: r for r in bl.score_lists(z).iter_rows(named=True)}
    assert out[1]["rr"] == 0.5  # one scored rival above; the two unscored ones below, not tied
    assert out[2]["rr"] == 0.0 and not out[2]["truth_scored"]
    assert out[3]["rr"] == 0.75 and out[3]["truth_scored"]  # a scored tie: expected rank 1.5
