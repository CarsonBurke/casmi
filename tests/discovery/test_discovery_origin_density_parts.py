"""Frozen coefficient accounting. These fixtures never fit or load a model."""

from types import SimpleNamespace

import numpy as np
import pytest

from casmi import usage
from scripts.discovery import origin_density_parts as split
from scripts.discovery import system_grade


def example():
    owner = np.repeat(np.arange(4), 4)
    start = np.arange(0, 16, 4)
    menu = SimpleNamespace(start=start, owner=owner)
    route = np.tile([0, 0, 1, 1], 4)
    base = np.tile([0.2, 0.0, 0.0, 0.0], 4)
    x = np.tile([0.0, 0.0, 0.0, 1.0], 4)[:, None]
    design = SimpleNamespace(origins={"route": route}, x={"route_native": x}, valid=np.ones(16, bool))
    fit = dict(
        outer=dict(train=1, test=2, purged=0),
        tilts={"route_native": dict(shared=[4.0], origins=[1], deviations=[[0.0]], comparisons=[2])},
    )
    active = np.array([1, 1, 1, 0], bool)
    folds = np.array([0, 1, 0, 1])
    group = np.arange(4)
    other = dict(fit, outer=dict(train=2, test=1, purged=0))
    fits = {"0": fit, "1": other}
    scores = split.project(menu, design, folds, group, active, base, fits)
    return menu, design, folds, group, active, base, fits, scores


def test_frozen_partition_no_refit_and_coverage():
    menu, d, folds, group, active, base, fits, scores = example()
    origin = d.origins["route"]
    np.testing.assert_array_equal(scores["catalogue"], base)
    np.testing.assert_array_equal(scores["generated"], scores["both"])
    np.testing.assert_array_equal(scores["generated"][12:], base[12:])
    assert max(split.mass_errors(menu.owner, origin, scores).values()) < 1e-12
    scores["generated"][1] += 1
    with pytest.raises(ValueError, match="mass"):
        split.mass_errors(menu.owner, origin, scores)
    fits["0"]["outer"]["train"] += 1
    with pytest.raises(ValueError, match="receiving fold"):
        split.project(menu, d, folds, group, active, base, fits)


def test_literal_first_loss_to_generated_and_reverse_gain_and_missing():
    menu, d, _, group, active, _, _, scores = example()
    keys = np.tile([c * 14 for c in "ABCD"], 4)
    target = np.array([c * 14 for c in "ADEB"])
    truth = keys == target[menu.owner]
    orders = {}
    for label, name in (("direct", "direct"), ("route_native", "both")):
        ordered = system_grade.order(menu.start, keys, scores[name])[active]
        orders[label] = system_grade.sha(ordered.astype("S14").tobytes())
    args = (menu, keys, truth, target, d.origins["route"], active, scores, group, {"all": active[active]})
    rr, meta = split.readout(*args, orders)
    assert all(value[-1] == 0 for value in rr.values())
    result = meta["changes"]["all"]["arms"]["generated"]
    assert result["first_lost_by_origin"] == [[0, 1], [0, 0]]
    assert result["first_saved_by_origin"] == [[0, 0], [1, 0]]
    orders["direct"] = "x"
    with pytest.raises(ValueError, match="paid"):
        split.readout(*args, orders)


def test_symmetric_interaction_and_additivity():
    values = {"lib/generated": 0.5, "lib/direct": 0.4, "lib/both": 0.8, "lib/catalogue": 0.6}
    parts = split.decomposition(values, "lib")
    assert parts["interaction"] == pytest.approx(0.1)
    assert parts["generated"] == pytest.approx(0.15)
    assert parts["catalogue"] == pytest.approx(0.25)
    print("fixture usage", usage.process())
