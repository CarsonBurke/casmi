import importlib.util
from pathlib import Path

import numpy as np
import polars as pl
import pytest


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


def test_signed_folds_preserve_pair_order_and_require_coverage(tmp_path):
    h = head()
    path = tmp_path / "folds.parquet"
    pl.DataFrame({"qid": [2, 1], "fold": [0, 4]}).write_parquet(path)
    pairs = pl.DataFrame({"qid": [1, 2, 1], "pair": [0, 1, 2]})
    bound = h.with_folds(pairs, path, ("qid",))
    assert bound["pair"].to_list() == [0, 1, 2]
    assert bound["fold"].to_list() == [4, 0, 4]
    with pytest.raises(ValueError, match="Missing or invalid fold"):
        h.with_folds(pl.DataFrame({"qid": [3]}), path, ("qid",))


def test_kg_column_rows_can_index_torch_tensors(tmp_path, monkeypatch):
    h = head()
    members = tmp_path / "data/e2s/kgroups"
    members.mkdir(parents=True)
    split = tmp_path / "s2.parquet"
    pl.DataFrame({"group": [20]}).write_parquet(split)
    pl.DataFrame({"group": [20], "formula": ["H2O"]}).write_parquet(members / "members.parquet")
    pl.DataFrame({
        "bag": [0, 0, 1, 1], "formula": ["CH4"] * 4, "kind": [0] * 4, "group": [10] * 4,
        "lib": [0] * 4, "metric_key": ["a", "b", "a", "b"], "is_true": [True, False, False, True],
    }).write_parquet(tmp_path / "pairs.parquet")
    monkeypatch.setattr(h, "ROOT", tmp_path)
    monkeypatch.setattr(h, "KG", tmp_path)
    monkeypatch.setattr(h, "S2", split)
    _, _, columns, targets = h.kg_lists()
    assert len(columns) == 2 and all(col.dtype == np.int64 for col in columns)
    assert all(targets[col].sum() == 1 for col in columns)
