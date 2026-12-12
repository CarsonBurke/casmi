"""Small independent checks on pressure limits and reconstruction."""

import numpy as np
import pytest

from scripts.discovery.rival_pressure import bound, interval, mass_possible, offset_bound, score_range


def test_competing_constraints_can_make_large_scaling_impossible():
    margin = np.array([-2.0, 1.0, 0.5])
    delta = np.array([0.5, -0.2, 0.0])
    assert interval(margin, delta) == (4.0, 5.0)
    for scale in (0, 1, 4, 4.2, 5, 8):
        assert (margin + delta * scale > 0).all() == (4 < scale < 5)
    lo, hi = interval(margin, np.array([0.2, -0.25, 0.0]))
    assert lo >= hi
    lo, hi = interval(np.array([-1.0, 1.0]), np.array([0.0, 1.0]))
    assert lo >= hi


def test_convex_attention_extrema_and_signed_transform_bound():
    raw = np.array([[1.0, -2.0], [0.0, 2.0], [2.0, 1.0], [-1.0, 4.0]])
    slope = np.array([1.3, -0.2])
    base = np.array([-2.0, -0.3, -5.0, 4.0])
    edges = 0.5 * np.arcsinh(raw[:, None, :] - raw[None, :, :]).transpose(2, 0, 1)
    best, upper = bound(base, edges, raw, slope)
    marg = []
    for weights in [*np.eye(4), np.array([0.1, 0.2, 0.3, 0.4])]:
        u = base + slope @ (edges @ weights)
        marg.append(u[0] - u[1:])
    np.testing.assert_allclose(np.max(marg, axis=0), best)
    assert (upper >= best - 1.0e-12).all()
    assert (best < 0).any()
    with pytest.raises(ValueError, match="edge shape"):
        bound(base, edges[:, :, :3], raw, slope)


def test_single_rival_attention_cannot_vary_margin():
    raw = np.array([[2.0], [0.0]])
    edge = 0.5 * np.arcsinh(raw[:, None, :] - raw[None, :, :]).transpose(2, 0, 1)
    best, upper = bound(np.zeros(2), edge, raw, np.ones(1))
    assert best[0] == pytest.approx(0.5 * np.arcsinh(2))
    assert upper[0] == pytest.approx(np.arcsinh(1))


def test_normalized_range_contains_shared_mixture_and_conserves_singletons():
    x = np.array([[2.0, -4.0], [-1.0, 3.0], [5.0, 1.0]])
    edge = 0.5 * np.arcsinh(x[:, None, :] - x[None, :, :]).transpose(2, 0, 1)
    b = np.array([-2.0, 3.0, 4.0])
    w = np.array([1.0, -0.3])
    for t in range(len(b)):
        lo, hi = score_range(b, edge, w, t)
        for p in [*np.eye(3), np.array([0.15, 0.2, 0.65])]:
            h = b + w @ (edge @ p)
            z = h[t] - np.logaddexp.reduce(h) + np.logaddexp.reduce(b)
            assert lo - 1e-12 <= z <= hi + 1e-12
    assert score_range(b[:1], edge[:, :1, :1], w, 0) == (-2.0, -2.0)


def test_formula_mass_limitation_includes_immutable_competitor():
    group = np.array([1, 0, 1, 0, 2])
    base = np.log([2.0, 1.0, 2.0, 4.0, 3.0])
    assert mass_possible(base, group, 2)
    base[-1] = np.log(5.0)
    assert not mass_possible(base, group, 0)
    base[-1] = np.log(0.3)
    base[1] = np.log(10.0)
    assert not mass_possible(base, group, 2)


def test_offset_uses_strongest_in_channel_and_only_active_heads():
    # First writer needs >2 to become first. The second writer cannot beat
    # the other writer, despite being only 0.5 behind the outside competitor.
    score = np.array([1.0, 3.0, 0.0, 2.0, 2.5, 4.0, 4.0, 3.0, 2.0, 7.0, 3.0, 1.0, 3.1, 3.0, 1.0])
    truth = np.tile([True, False, False], 5)
    writer = np.array([1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0], bool)
    active = np.array([1, 1, 1, 1, 0], bool)

    def check():
        return offset_bound(
            np.arange(5) * 3, np.repeat(np.arange(5), 3), truth, score, writer, active, dict(all=active)
        )

    r = check()
    assert r["writer_deficits"] == 2 and r["own_channel_leads"] == 1
    assert r["minimum_gap"] == 2
    assert r["controls"]["all"]["heads"] == 2
    assert r["controls"]["all"]["unavoidable"] == 1
    score[2] = 1.0
    assert check()["minimum_gap"] is None
