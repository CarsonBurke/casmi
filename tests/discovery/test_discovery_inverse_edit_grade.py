import numpy as np
import pytest

from scripts.discovery import inverse_edit_grade as trial


def physical():
    h = dict(
        owner=np.array([17, 17, 17, 17, 12, 12]),
        who=np.array([17, 12]),
        sid=np.array([1, 1, 2, 3, 1, 2]),
        rank=np.array([[0, 0, 1, -1, 1, 0]]).T,
        shift=np.array([2, 0, 1, 0, 3, 4]),
        target=np.array([0, 1, 0, 1, 2, 2]),
        native=np.array([2, 2, 2, 1, 1, 3], np.float32),
        evidence=np.zeros((6, 1), np.float32),
        eligible=np.array([[True, True, True, False, True, True]]).T,
        cut=np.full((2, 1), -np.inf),
        short=np.zeros((2, 1), bool),
    )
    return h, np.array([0, 5, 7, 5])


def test_prices_tie_broken_by_sid_and_displacements_held_independently(monkeypatch):
    h, skel = physical()
    monkeypatch.setattr(trial, "K", 2)
    h["cut"][:, 0] = [2, 1]
    h["native"][1] = 1
    h["eligible"][1] = False
    axis = trial.axes(h, 0, skel)
    np.testing.assert_array_equal(axis.row, [0, 2, 4, 5])
    h["eligible"][1] = True
    with pytest.raises(ValueError, match="displacement threshold"):
        trial.axes(h, 0, skel)
    skel[2] = skel[1]
    with pytest.raises(ValueError, match="skeleton"):
        trial.axes(h, 0, skel)


def test_reject_order_drift_and_wrong_identity():
    h, skel = physical()
    h["rank"][:3, 0] = [1, 1, 0]
    with pytest.raises(ValueError, match="price order"):
        trial.axes(h, 0, skel)
    raw = {name: h["native"].copy() for name in trial.RAW}
    trial.attached(h, raw)
    raw["identity"] += np.float32(0.001)
    with pytest.raises(ValueError, match="identity"):
        trial.attached(h, raw)


def test_exact_event_objective_and_gradient():
    x = np.array([[0.1, 0], [0.2, -1], [0.7, 1], [1, -0.4], [-0.7, 0.1]])
    z = np.array([11.0, 10.0, 11.0, -20.0, -19.0])
    inputs = (
        x,
        z,
        np.array([0, 3, 5]),
        np.array([True, True, False, False, True]),
        np.array([0, 2, 3]),
        np.ones(2),
    )
    par = np.array([0.32, -0.8])
    value, slope = trial.likelihood(par, *inputs)
    w = np.exp(z + x @ par)
    expected = (
        -np.log(w[:2].sum() / w[:3].sum()) - np.log(w[-1] / w[-2:].sum()) + 0.5 * trial.L2 * (par @ par)
    )
    assert value == pytest.approx(expected)
    numerical = [
        (trial.likelihood(par + dx, *inputs)[0] - trial.likelihood(par - dx, *inputs)[0]) / 2e-5
        for dx in np.eye(2) * 1e-5
    ]
    np.testing.assert_allclose(slope, numerical, atol=1e-8)


def test_held_output_does_not_consult_its_own_labels():
    n = 32
    h = dict(fold=np.repeat(np.arange(1, 5), 8), side=np.arange(n) % 2)
    y = dict(family=np.arange(n), indexed=(np.arange(n) % 4 >= 2))
    rows = np.arange(2 * n)
    axis = trial.Axis(rows, np.arange(n + 1) * 2, rows // 2, rows, rows)
    x = np.tile([[0.0, 0.0], [0.0, 1.0]], (n, 1))
    correct = rows % 2 == 1
    before, _ = trial.crossfit(h, axis, x, y, correct)
    correct[:2] = ~correct[:2]
    after, _ = trial.crossfit(h, axis, x, y, correct)
    np.testing.assert_array_equal(before[:2], after[:2])
    assert not np.array_equal(before[2:4], after[2:4])
    h["side"][0] = 1
    y["family"][0] = 2
    with pytest.raises(ValueError, match="assignments"):
        trial.crossfit(h, axis, x, y, correct)


def test_distinct_parents_and_conditional_nll():
    h, skel = physical()
    a = trial.axes(h, 0, skel)
    z = h["native"][a.row]
    positive = np.array([True, False, True, False, False])
    ranks, out = trial.parent_metrics(h, a, positive, z)
    # First donor's lower shift id wins, so with one shift only the second donor is correct.
    np.testing.assert_array_equal(ranks, [[1, 2, 1], [0, 0, 0]])
    np.testing.assert_allclose(out[0], [1, 0.5, 1, np.log(1.5), np.log(1.5), 0], atol=1e-14)
    np.testing.assert_array_equal(out[1], 0)
    with pytest.raises(ValueError, match="formula"):
        trial.parent_metrics(h, a, np.array([True, True, False, False, False]), z)


def test_held_shift_can_change_best_parent_without_moving_formula():
    h, skel = physical()
    a = trial.axes(h, 0, skel)
    z = np.array([1.0, 7.0, 3.0, 1.0, 4.0])
    positive = np.array([False, False, True, False, True])
    ranks, out = trial.parent_metrics(h, a, positive, z)
    np.testing.assert_array_equal(ranks, [[2, 2, 1], [1, 1, 1]])
    np.testing.assert_allclose(out[:, 3], out[:, 4] + out[:, 5])
    assert out[0, 5] == pytest.approx(np.logaddexp(1.0, 3.0) - 3)
    assert out[0, 4] > 3
    assert out[1, 4] == 0


def test_bootstrap_includes_zero_misses_and_all_depths():
    ranked = np.array([[0, 0], [4, 0], [0, 1], [0, 1]])
    rates = trial.curves(ranked).astype(float)
    bands = trial.comparisons(["a", "b"], [("b", "a")], np.arange(4), rates, depths=True)
    np.testing.assert_allclose(bands["delta"][0], [0.5, 0.5] + [0.25] * 8)


def test_repeated_donor_target_is_invalid():
    h, skel = physical()
    h["target"][1] = 0
    with pytest.raises(ValueError, match="duplicate"):
        trial.axes(h, 0, skel)
