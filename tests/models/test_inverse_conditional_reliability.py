from types import SimpleNamespace

import numpy as np
import pytest

from casmi.models.inverse import conditional_native
from casmi.models.inverse import conditional_reliability as law


def inputs():
    rng = np.random.default_rng(1212)
    g = np.array([[0, 2, -1, 0, 2, 0], [0, -1, -1, -1, -1, -1], [-1] * 6])
    raw = np.where(g[None] >= 0, rng.normal(size=(3, *g.shape)), 0)
    ions = np.zeros((3, 96, 16), dtype=np.float32)
    ions[:2, 0, [0, 1, 3, 9]] = [12, 11, 1, 1]
    grid = SimpleNamespace(mass=np.arange(3.0) + 200, reps=np.array([3, 9, 7]), formula=np.eye(3, 16))
    return g, raw, ions, grid


def prepare(g, a, ions, grid):
    return law.prepare(g, a[0], a[0] + a[1], a[2], ions, grid)


@pytest.mark.parametrize("mode", law.MODES)
def test_independent_raw_terms_are_monotone_even_when_recentered(mode):
    g, a, ions, grid = inputs()
    rng = np.random.default_rng(88)
    linear, _, width = law.layout(mode)
    w = rng.random(width) + 0.05
    frame = prepare(g, a, ions, grid)
    x = law.design(frame.logs, frame.context, frame.segment, mode)
    np.testing.assert_allclose(x @ w, law.transformed(frame, mode, w), rtol=0, atol=2e-14)
    base = law.price(frame, mode, w)
    assert base[1, 0] == a[:, 1, 0].sum() and not base[g < 0].any()
    for i in [0, 1, 3, 4, 5]:
        for j in range(3):
            changed = a.copy()
            changed[j, 0, i] += 1.2
            trial = law.price(prepare(g, changed, ions, grid), mode, w)
            valid = g[0] >= 0
            assert np.all((trial[0, i] - trial[0, valid]) >= (base[0, i] - base[0, valid]) - 1e-11)
    order = np.array([3, 2, 1, 5, 0, 4])
    reordered = prepare(g[:, order], a[:, :, order], ions, grid)
    np.testing.assert_allclose(law.price(reordered, mode, w), base[:, order], atol=1e-12)
    w[0] = 0
    with pytest.raises(ValueError, match="monotone"):
        law.price(frame, mode, w)
    beta = np.array([0.512, 1.04, 0.93])
    w = np.zeros(width)
    w[:linear] = np.tile(beta, linear // 3)
    control = conditional_native.price(
        g, a[0] / conditional_native.NATIVE, a[0] + a[1], a[2], conditional_native.Weights(*beta)
    )
    np.testing.assert_allclose(law.price(frame, mode, w), control, rtol=0, atol=1e-13)


def test_empty_support_and_empty_acquisition():
    g, a, ions, grid = inputs()
    x = prepare(g[2:], a[:, 2:], ions[2:], grid)
    assert not law.price(x, "joint", np.ones(law.layout("joint")[-1])).any()
    ions[:] = 0
    with pytest.raises(ValueError, match="missing observation"):
        prepare(g, a, ions, grid)
