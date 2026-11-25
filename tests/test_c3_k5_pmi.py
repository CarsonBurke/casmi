import numpy as np
import polars as pl
import pytest

from casmi.aligned.retriever_fit import binding
from scripts.editsearch.c3_k5_pmi import SCHEDULE, STEP, _check_adducts, _checked_checkpoint, _ranks


def test_held_partial_checkpoint_is_distinct_from_final_release(tmp_path):
    guard_path = tmp_path / "fit_guard.json"
    guard_path.write_text("{}")
    guard = {
        "cohort_sha256": "cohort",
        "inputs": {"fit_recipients": {"sha256": "recipients"}, "copy_closure": {"v3_proof": {"sha256": "copies"}}},
    }
    state = {
        "config": {"sources": 1, "lossless": True}, "recipe": {"steps": SCHEDULE, "lossless": True},
        "step": STEP, "culled": False, "holdout": "cohort", "pmi_retriever": binding(guard_path, guard, SCHEDULE),
        "ema": {"n": STEP, "avg": [object()]},
    }
    status = {"step": STEP, "steps": SCHEDULE, "done": False, "culled": False}
    _checked_checkpoint(state, status, guard, guard_path)
    for broken in (state | {"step": SCHEDULE}, state | {"holdout": "other"},
                   state | {"ema": {"n": STEP - 1, "avg": [object()]}}):
        with pytest.raises(ValueError, match="3,000-update boundary"):
            _checked_checkpoint(broken, status, guard, guard_path)
    with pytest.raises(ValueError, match="start from scratch"):
        _checked_checkpoint(state | {"recipe": state["recipe"] | {"init": "foreign"}}, status, guard, guard_path)


def test_k5_pmi_ranks_are_per_query_and_formula():
    q = pl.DataFrame({"qid": [3, 3], "formula": ["C2H6O", "C3H8O"], "panel": ["clean_z", "clean_z"]})
    c = pl.DataFrame({
        "isomer_row": [10, 5, 9, 3],
        "metric_key": ["A" * 14, "B" * 14, "C" * 14, "D" * 14],
        "formula": ["C2H6O", "C2H6O", "C3H8O", "C3H8O"],
        "smiles": ["CCO", "COC", "CCCO", "CC(C)O"],
    })
    order = np.arange(4, dtype=np.uint32)
    rows = _ranks(q, c, np.array([0, 2, 4]), order, np.array([1.0, 1.0, float("nan"), -10.0]))
    assert rows.select("formula", "mkey", "rank").rows() == [
        ("C2H6O", "B" * 14, 1), ("C2H6O", "A" * 14, 2), ("C3H8O", "D" * 14, 1),
    ]


def test_native_missing_second_carrier_keeps_exact_adduct_ordinals():
    ids = np.array([1, 0, 0], dtype=np.int16)
    deltas = np.array([[1., np.nan], [22., np.nan]])
    _check_adducts(ids, ids.copy(), deltas, deltas.copy())
    with pytest.raises(ValueError, match="adduct ordinals differ"):
        _check_adducts(ids, 1 - ids, deltas, deltas)
    with pytest.raises(ValueError, match="adduct ordinals differ"):
        _check_adducts(ids, ids, deltas, np.nan_to_num(deltas))
