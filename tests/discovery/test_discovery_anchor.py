from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import anchor
from scripts.discovery import anchor_model as model


def fixture(n=6, extra=False):
    # Two existing keys, two distinct new keys and an optional weak new tail.
    rows = [
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0, -np.log(2.0), 0.0, 0.0],
        [0.0, 0.0, 1.0, -np.log(3.0), 0.0, 0.0],
    ]
    data = [[0, 0.5, 1, 0.35], [-2, 0.2, 0, 0.2], [2, 0.7, 3, 0.6], [3, 0.8, 2, 0.4]]
    score = [1.2, 1.4, -1.2, -1.9]
    if extra:
        rows.append([0.0, 0.0, 1.0, -np.log(4.0), 0.0, 0.0])
        data.append([-8, 0.1, -8, 0.1])
        score.append(-2.1)
    length = len(rows)
    menu = SimpleNamespace(
        owner=np.repeat(np.arange(n), length),
        start=np.arange(n) * length,
        x={"global": np.tile(rows, (n, 1))},
        outside={"global": np.column_stack((np.ones(n), np.arange(n) / n, np.ones(n)))},
        fallback=np.full(n * length, np.nan),
    )
    physical = np.tile(data, (n, 1))
    return menu, model.Proposals.build(menu, physical), np.tile(score, n), np.full(n, -1.0)


def test_mass_and_existing_order_invariance():
    predictions = []
    for extra in (False, True):
        menu, p, g, outside = fixture(extra=extra)
        result, pred = model.issue(p, g, outside, np.array([1.0, 1.0, 1.0]), np.array([0.1, 0.8, 0.6, -0.5]))
        predictions.append(pred)
        for arm in ("anchor", "redistribute", "tail"):
            np.testing.assert_array_equal(g[~p.new], result[arm][~p.new])
        np.testing.assert_array_equal(np.isnan(result["tail"]), p.new)
        for arm, k in [("anchor", "anchor"), ("redistribute", "global")]:
            adjusted = result[arm]
            for lo, hi, miss, expected in zip(
                menu.start, np.r_[menu.start[1:], len(p.new)], outside, pred[k], strict=True
            ):
                mass = np.exp(adjusted[lo:hi])
                assert mass[p.new[lo:hi]].sum() / (mass.sum() + np.exp(miss)) == pytest.approx(expected)
    np.testing.assert_allclose(predictions[0]["anchor"], predictions[1]["anchor"], atol=0, rtol=0)
    assert np.all(predictions[0]["global"] < predictions[1]["global"])


def test_no_novel_keys_leave_existing_scores_unchanged():
    _, p, g, outside = fixture()
    p.new[:4] = False
    result, pred = model.issue(p, g, outside, np.ones(3), np.ones(4))
    for scores in result.values():
        np.testing.assert_array_equal(scores[:4], g[:4])
    for v in pred.values():
        assert v[0] == 0


def test_fitting_is_independent_of_held_owners_and_their_relatives():
    menu, p, g, outside = fixture()
    y = np.zeros(len(g), bool)
    y[[0, 6, 10, 12, 18, 20]] = True
    folds = np.array([0, 0, 1, 1, 2, 2])
    group = np.array([1, 2, 2, 3, 4, 5])
    active = np.ones(6, bool)
    weights = {}
    for k in np.unique(folds):
        count = (~np.isin(group, group[folds == k])).sum()
        weights[str(k)] = {"train": count, "test": 2, "weights": {"global": [1, 1, -1, 1, 2, 1, 0, 0, 0]}}
    rr, info = anchor.new_scores(menu, p, y, active, group, folds, weights)
    y[:12] = False
    y[[2, 4, 8]] = True
    _, changed = anchor.new_scores(menu, p, y, active, group, folds, weights)
    assert info["weights"]["0"] == changed["weights"]["0"]
    assert rr["tail"][1] == 0
    for record in info["weights"].values():
        assert record["discovery"][-1] <= 0 and min(record["discovery"][1:3]) >= 0
        assert min(record["within"]) >= 0


def test_calibration_ties_and_wrong_support():
    metric = anchor.calibration(np.array([True, False, True, False]), np.full(4, 0.5))
    assert metric["auc"] == metric["average_precision"] == 0.5
    assert metric["brier"] == 0.25
    assert metric["log_loss"] == pytest.approx(np.log(2))
    with pytest.raises(ValueError):
        model.binary(np.ones((5, 4)), np.zeros(5), np.zeros(5, bool))
    with pytest.raises(ValueError):
        model.conditional(np.ones((4, 3)), np.zeros(4), np.array([0, 0, 1, 1]), np.ones(4, bool))


def test_acquisition_concordance_preserves_ties():
    from scripts.discovery.anchor_diagnose import decompose

    event = np.array([False, True, False, True, False])
    p = np.array([0.8, 0.9, 0.2, 0.3, 0.3])
    library = np.array(["enveda-180", "enveda-180", "rest", "rest", "rest"])
    d = decompose(event, p, library)
    assert d["within"] == {"pairs": 3, "auc": 2.5 / 3}
    assert d["between"] == {"pairs": 3, "auc": 2 / 3}
    assert d["all"] == {"pairs": 6, "auc": 0.75}
