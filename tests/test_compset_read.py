from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from scripts.compset_align.read import _mixtures, _pick, _rhos, evaluate
from scripts.frontier_autopsy.ranking import SCALES


def test_permutation_rho_uses_shared_metric_keys_and_ignores_constant_queries():
    right = pl.DataFrame(
        {"qid": [0, 0, 0, 0, 1, 1], "ik14": ["A", "B", "C", "D", "A", "C"],
         "key": ["u", "u", "v", "w", "u", "v"], "score": [1., 4., 3., 2., 1., 1.]}
    )
    swapped = pl.DataFrame(
        {"qid": [0, 0, 0, 1, 1], "ik14": ["X", "Y", "Z", "X", "Y"],
         "key": ["u", "v", "w", "u", "v"], "score": [4., 2., 3., 1., 2.]}
    )
    summary, vector = _rhos(right, swapped, ("score",), pl.DataFrame({"qid": [0, 1, 2]}))
    assert summary["score"] == {"common_keys": 5, "common_finite_keys": 5, "queries_with_finite_keys": 2,
                                "usable_queries": 1, "median_rho": .5}
    np.testing.assert_allclose(vector["score"], [.5, np.nan, np.nan])


def test_fusion_weights_require_both_caps_in_training_folds():
    fold = np.arange(5)
    n_scales = len(SCALES)
    train = np.tile(np.arange(n_scales, dtype=float)[:, None], (1, len(fold)))
    swapped = np.full_like(train, .1)
    rho = np.full_like(train, .25)
    rho[-1] = .251
    swapped[-2] = .101
    swapped[-3, 0] = .2
    selected, fit = _pick(train, fold, swapped, rho)
    assert selected.tolist() == [n_scales - 3] + [n_scales - 4] * 4
    assert [row["eligible_weights"] for row in fit] == [n_scales - 2] + [n_scales - 3] * 4
    np.testing.assert_array_equal(_pick(train, fold, swapped + 1., rho)[0], 0)


def test_full_shelf_scoring_keeps_native_positions_and_inactive_scores():
    parent = pl.DataFrame({"qid": [0, 0, 0, 1, 1, 1], "base": [0., 2., 4., 8., 9., 10.]})
    rows = pl.DataFrame({"qid": [0, 0, 1, 1], "signal": [-1., 1., np.nan, 0.]})
    arms = _mixtures(rows, parent, np.array([0, 2, 3, 4]), "base", "signal")
    np.testing.assert_array_equal(arms[0], parent["base"])
    assert arms[-1][1] == pytest.approx(0.)
    np.testing.assert_array_equal(arms[-1][3:], [8., 9., 10.])


def test_np_evaluation_binds_unequal_drawings_and_replays_guarded_scales():
    qids = list(range(5))
    queries = pl.DataFrame({"qid": qids, "truth_key": ["u"] * 5, "family": qids})
    right_rows = pl.DataFrame([
        {"qid": q, "ik14": drawing, "key": key, "is_true": key == "u", "forward": base,
         "formula": "C" if key == "u" else "C2"}
        for q in qids for drawing, key, base in [("a", "v", 1.), ("b", "u", 0.), ("c", "w", -1.)]
    ])
    swap_rows = pl.DataFrame([
        {"qid": q, "ik14": drawing, "key": key, "is_true": False, "forward": base, "formula": "C2"}
        for q in qids for drawing, key, base in [("d", "v", 0.), ("e", "w", 1.)]
    ])
    right = SimpleNamespace(name="np500-table", rows=right_rows, queries=queries)
    swap = SimpleNamespace(name="np500-table_perm", rows=swap_rows, queries=queries)
    right_scored = right_rows.select("qid", "ik14", signal=pl.col("ik14").replace_strict(
        {"a": -1., "b": 1., "c": 0.}
    ))
    swap_scored = swap_rows.select("qid", "ik14", signal=pl.col("forward"))
    report, ranked = evaluate(right, right_scored, ("signal",), swap=(swap, swap_scored))
    assert report["perm"]["forward"]["median_rho"] == pytest.approx(-1.)
    assert report["standalone"]["forward"]["mrr"] == .5
    assert report["truth_formula_standalone"]["queries"] == 5
    assert report["truth_formula_standalone"]["arms"]["forward"]["mrr"] == 1.
    assert report["perm_truth_formula_standalone"]["queries"] == 5
    assert report["perm_truth_formula_standalone"]["arms"]["forward"]["mrr"] == 0.
    fitted = report["forward_plus_oof"]["signal"]
    assert all(fitted["gate"].values())
    assert [row["weight"] for row in fitted["fits"]] == [1.] * 5
    np.testing.assert_array_equal(ranked["forward_plus_signal_oof"], 1.)
    np.testing.assert_array_equal(ranked["perm_forward_plus_signal_oof"], 0.)
