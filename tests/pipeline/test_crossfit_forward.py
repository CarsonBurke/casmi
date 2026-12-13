from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from casmi.pipeline.crossfit import component, folds, forward


def frame() -> pl.DataFrame:
    return pl.DataFrame({
        "bag": [0, 0, 0, 0, 1, 1, 1, 2, 2],
        "row": [0, 1, 2, 3, 0, 1, 2, 0, 1],
        "is_truth": [True, False, False, False, False, True, False, False, False],
        "same_formula": [True, True, False, False, True, True, True, True, True],
        "score": [3.0, 2.0, 5.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0],
    })


def test_truth_place_is_counted_inside_the_scope_only() -> None:
    f = frame()
    window = forward._measures(forward._places(f, "score", forward._scope("window"), "window")).sort("bag")
    formula = forward._measures(forward._places(f, "score", forward._scope("formula"), "formula")).sort("bag")
    assert window["better"].to_list()[:2] == [1, 0]
    assert window["rr"].to_list()[0] == 0.5
    assert formula["rr"].to_list()[0] == 1.0
    assert formula["percentile"].to_list()[0] == 1.0


def test_ties_give_the_expected_place_and_bags_without_a_truth_are_not_covered() -> None:
    got = forward._measures(forward._places(frame(), "score", forward._scope("window"), "window")).sort("bag")
    assert got["tied"].to_list()[1] == 2
    assert got["percentile"].to_list()[1] == 0.5
    assert abs(got["rr"].to_list()[1] - (1 + 1 / 2 + 1 / 3) / 3) < 1e-12
    assert got["covered"].to_list() == [True, True, False]


def test_permuted_control_keeps_each_list_and_its_scores() -> None:
    scores = frame().select("bag", "row", "score")
    got = forward.permuted_scores(scores)
    assert got.select("bag", "row").equals(scores.select("bag", "row"))
    assert got.group_by("bag").agg(pl.col("score").sort()).sort("bag").equals(scores.group_by("bag").agg(pl.col("score").sort()).sort("bag"))


def test_judge_forward_refuses_another_fold_generation() -> None:
    trained = np.zeros(4, dtype=bool)
    scores = pl.DataFrame({"bag": [0], "row": [0], "score": [0.0]})
    stale = component.Component("stale", "forward", trained, exposed=True, fold_generation="not-" + folds.generation())
    with pytest.raises(component.FoldGenerationMismatch):
        forward.judge_forward(stale, scores)
    with pytest.raises(component.FoldGenerationMismatch):
        forward.judge_forward(component.Component("untagged", "forward", trained), scores)
