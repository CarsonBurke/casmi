import numpy as np
import polars as pl
import pytest

from scripts.lotus_eb.posterior import _collision, _memberships, RankContext, rerank, tie_positions
from scripts.lotus_eb.run import anchor_rows, score_batches


def test_distinct_molecule_collision_normalizes_multitaxon_lists():
    table = pl.DataFrame({"ik14": ["a", "b", "c", "d"], "genus": [["x", "y"], ["x"], ["y"], []]})
    n, collision = _collision(_memberships(table, "genus"), "genus")
    assert n == 3
    assert collision == pytest.approx(1 / 3)


def test_context_leave_key_out_matches_refit_and_uniform_context_abstains():
    taxa = {str(i): np.array(v) for i, v in enumerate(([0, 1], [0], [0], [0], [0], [1], [2]))}
    anchors = [(key, key) for key in taxa]
    p0 = np.array([.1, .4, .5])
    with_all = RankContext.fit(anchors, taxa, p0)
    refit = RankContext.fit(anchors[1:], taxa, p0)
    active, n, gain = with_all.predictive("0")
    refit_active, refit_n, refit_gain = refit.predictive("0")
    assert (active, n) == (refit_active, refit_n)
    assert gain == pytest.approx(refit_gain)
    assert with_all.log_ratio("0", taxa["0"], n) == pytest.approx(refit.log_ratio("0", taxa["0"], n))
    uniform = RankContext.fit([("a", "0"), ("b", "0"), ("c", "0"), ("d", "0")], taxa,
                              np.array([.5, .5]))
    assert not uniform.predictive("outside")[0]
    assert uniform.predictive("a") == (False, 3, None)


def test_reorder_interchanges_only_annotated_same_formula_near_tie_slots():
    scores = np.array([6., 5.99, 5.98, 5.96, 3.99])
    formulas = np.array(["f", "g", "f", "f", "f"])
    context = RankContext.fit([(str(i), "preferred") for i in range(8)],
                              {"preferred": np.array([1])}, np.array([.99, .01]))
    contexts = {name: context for name in ("order", "family", "genus", "species")}
    annotations = {name: {"leader": np.array([0]), "rival": np.array([1])} for name in contexts}
    eligible = tie_positions(scores, formulas)
    assert eligible.tolist() == [0, 2, 3]
    new, active, shifts = rerank(scores, ["leader", "x", "rival", "y", "rival"], eligible, "unknown",
                                 contexts, annotations)
    assert all(stat[0] for stat in active.values()) and shifts == 2
    np.testing.assert_array_equal(new, [5.98, 5.99, 6., 5.96, 3.99])


def test_anchor_margin_and_truth_columns_fail_closed():
    table = pl.DataFrame({"panel": ["p"] * 5, "qid": [1, 1, 2, 3, 3],
                          "key": ["A", "B", "C", "D", "E"], "ik14": ["a", "b", "c", "d", "e"],
                          "native": [6., 3., 5., 6., 4.], "formula": ["f"] * 5})
    assert anchor_rows(table)["qid"].to_list() == [1]
    with pytest.raises(ValueError, match="label-free"):
        score_batches(table.with_columns(is_true=pl.lit(False)), pl.DataFrame(), None)
