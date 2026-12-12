from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import prospective_regate_issue as p


def test_policy_freeze_on_signed_axis_never_reorders_earlier_price():
    g = np.array([[1, 3, 3, -1]])
    m = SimpleNamespace(
        groups=g,
        sid=g,
        positions=g,
        native=np.array([[5.0, 2, 3, 0]], np.float32),
        scores=np.array([[4.0, 3, 2, 0]]),
        valid=g >= 0,
    )
    delta = np.array([[0.0, 2, 4, 0]], np.float32)
    orders = {"history": {arm: ({"products": m},) for arm in p.reader.ARMS}}
    shifts = {"history": {arm: {"D": 2 * delta, "compact": 3 * delta} for arm in p.reader.ARMS}}
    effects = {
        "history": {
            arm: {"products": {"like": delta, "geometry": delta, "mixed": np.stack([delta, delta])}}
            for arm in p.reader.ARMS
        }
    }
    arrays = orders, effects, shifts
    original, base, v = p.components(arrays, "history", "balanced", "mixed", "D")
    assert original is m and np.array_equal(base, m.scores + 2 * delta) and np.array_equal(v, delta)
    with pytest.raises(ValueError, match="unregistered"):
        p.components(arrays, "test", "balanced", "like", "D")
    with pytest.raises(ValueError, match="unregistered"):
        p.components(arrays, "history", "balanced", "mixed", "compact")


def test_family_bootstrap_restores_equal_denominators_and_separate_support():
    from scripts.discovery import prospective_regate_grade as grade
    from scripts.discovery import round_grade

    y = np.arange(192) // 2
    x = np.sin(np.arange(384)).reshape(len(y), 2)
    mask = np.ones_like(x, dtype=bool)
    point, ci, limits = grade.variable_intervals(y, x, mask, draws=230)
    a, b = round_grade.intervals(y, x[..., None], draws=230)
    np.testing.assert_allclose(ci, a[:, 0])
    np.testing.assert_allclose(limits, b[:, 0])
    mask[::2, 1] = False
    with pytest.raises(ValueError):
        grade.variable_intervals(y, x, mask, draws=230)
    point, ci, limits = grade.variable_intervals(y, x * mask, mask, draws=230)
    assert np.allclose(point, [x[:, 0].mean(), x[1::2, 1].mean()])
