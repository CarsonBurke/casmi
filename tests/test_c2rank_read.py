import importlib.util
from pathlib import Path

import numpy as np
import polars as pl


def head():
    spec = importlib.util.spec_from_file_location("c2rank_head", Path(__file__).parents[1] / "scripts/c2rank/head.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_a_query_without_rows_counts_zero_in_every_cell():
    h = head()
    p = pl.DataFrame({
        "qid": [0, 0, 1, 1], "truth_formula": [True] * 4, "source": ["listed"] * 4, "is_true": [True, False, False, True],
        "metric_key": ["a", "b", "c", "d"], "prov": [0] * 4, "tanimoto": [1.0, .3, .8, 1.0]})
    q = pl.DataFrame({"qid": [0, 1, 2], "pool": ["pub"] * 3, "cls": ["C2"] * 3, "judge_weight": [1.0, 1.0, 2.0],
                      "nn_lib": [.9, .6, .3], "slice": [False] * 3, "analog": ["resolved"] * 3, "deposit": ["same"] * 3})
    score = np.array([2.0, 1.0, 3.0, 1.0])  # query 0 right (rr 1), query 1 second (rr .5), query 2 has no rows
    rr, _ = h.readouts(p, {"x": score}, q)
    full = rr.filter(pl.col("lists") == "full").sort("qid")
    assert full["qid"].to_list() == [0, 1, 2] and full["rr"].to_list() == [1.0, .5, 0.0]
    s = h.summarise(rr).filter(pl.col("cell") == "all", pl.col("lists") == "full")
    assert s["n"].item() == 3
    np.testing.assert_allclose(s["rr"].item(), 1.5 / 3)
    np.testing.assert_allclose(s["judge"].item(), 1.5 / 4)
