"""Literal alias movement and moment-constrained sensitivity."""

from types import SimpleNamespace

import numpy as np

from scripts.discovery import portfolio_treatment as study


def test_alias_demoted_behind_two_and_unsupported_kept():
    price = np.broadcast_to(np.arange(15, 0, -1, dtype=float), (2, 15))
    ok = np.ones((2, 15), bool)
    ok[1, -1] = False
    slot = np.r_[np.arange(15), 0]
    d = SimpleNamespace(
        anchor=price,
        mask=ok,
        valid=ok.all(1),
        listed=np.zeros_like(ok),
        weak=np.zeros_like(price),
        rank=np.ones(2, int),
        owner=np.zeros(16, int),
        idx=slot,
        prior=np.r_[price[0], 14.9],
    )
    d.weak[:, 0] = -10
    np.testing.assert_allclose(study.replay(d, np.ones(2), 0, True), [-2 / 3, 0])
    d.weak[:, 0] = -4
    np.testing.assert_array_equal(study.replay(d, np.ones(2), 0, True), [0, 0])


def test_moment_neighborhood():
    w = np.array([0.1, 0.2, 0.7])
    x = np.array([[0.0], [0.0], [1.0]])
    y = np.array([0.4])
    a, _ = study.resp.projection(w, x, y)
    np.testing.assert_allclose(a, [0.2, 0.4, 0.4])
    np.testing.assert_allclose(study.resp.bounds(a, x, y, np.array([0.0, 1.0, 1.0])), [0.75, 0.8, 0.85])
    # This impossible target deliberately sends the unbounded dual to infinity.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        a, e = study.resp.projection(w, x, np.array([1.1]))
    assert a is None and abs(e - 0.1) < 1e-7
