from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from casmi.pipeline.crossfit import component, evaluate, folds, panel


def test_lists_are_judged_on_distinct_ranks_inside_the_budget() -> None:
    truth = pl.DataFrame({"bag": [0, 1, 2, 3], "truth": ["a", "b", "c", "d"]})
    late = pl.DataFrame({"bag": [2] * 30, "rank": list(range(30)), "key": [f"x{i}" for i in range(29)] + ["c"]})
    issued = pl.concat([pl.DataFrame({"bag": [0, 0, 0, 1, 1], "rank": [0, 0, 5, 3, 9], "key": ["z", "y", "a", "b", "q"]}), late])
    got = evaluate.rr_of_lists(issued, truth).sort("bag")
    assert got["rr"].to_list() == [0.5, 1.0, 0.0, 0.0]
    assert got["issued"].to_list() == [2, 2, 25, 0]


def test_cells_follow_class_kind_instrument_and_population() -> None:
    b = pl.DataFrame({
        "class": [1, 2, 2, 3, 3, 2, 2, 2],
        "kind": ["np", "np", "other", "np", "other", "np", "np", "np"],
        "domain": ["timstof", "timstof", "timstof", "orbitrap", "qtof", "qtof", "qtof", "orbitrap"],
        "population": [None, None, None, None, None, None, panel.NOT_PUBCHEM, panel.PAIRED_OTHER]})
    assert evaluate.labelled(b)["cell3"].to_list() == ["class1|np", "class2|np|unpaired", "class2|other", "class3|np", "class3|other|public", "class2|np|public",
                                                       "np not in PubChem|public", "class1 np molecule|public"]


def test_interval_is_the_weighted_ratio_and_resamples_whole_clusters() -> None:
    got = evaluate.interval(np.array([1.0, 3.0, 1.0]), np.array([1.0, 0.0, 1.0]), np.array([7, 7, 9]), np.random.default_rng(0), 500)
    assert got["value"] == pytest.approx(2 / 5)
    assert got["lo"] == pytest.approx(0.25) and got["hi"] == pytest.approx(1.0)


@pytest.fixture
def six(monkeypatch):
    table = pl.DataFrame({"mol_id": np.arange(6, dtype=np.uint32), "fold": [0, 0, 1, 1, 1, 1], "buffer": np.array([0, 0, 1, 0, 0, 0], np.uint8)})
    monkeypatch.setattr(folds, "load", lambda: table)
    monkeypatch.setattr(folds, "generation", lambda: "g")
    monkeypatch.setattr(component, "exposure", lambda trained: np.where(trained, 0, 2))
    return pl.DataFrame({"bag": [10, 11], "mol_id": [0, 1], "fold": [0, 0]})


def test_a_component_fit_inside_the_fit_mask_is_judged_clean(six) -> None:
    fit = np.array([False, False, False, True, True, True])
    got = evaluate.guard({0: component.Component("fit", "forward", fit, fold_generation="g")}, six)
    assert got["0"]["column"] == "clean" and got["0"]["bags"] == 2


@pytest.mark.parametrize("trained", [[True, False, False, True, False, False], [False, False, True, True, False, False]])
def test_training_on_the_judged_fold_or_its_buffer_is_refused(six, trained) -> None:
    with pytest.raises(component.Exposed):
        evaluate.guard({0: component.Component("leaky", "forward", np.array(trained), fold_generation="g")}, six)


@pytest.mark.parametrize("generation", [None, "other"])
def test_a_component_without_the_active_fold_generation_is_refused(six, generation) -> None:
    with pytest.raises(component.FoldGenerationMismatch):
        evaluate.guard({0: component.Component("stale", "forward", np.zeros(6, bool), fold_generation=generation)}, six)
