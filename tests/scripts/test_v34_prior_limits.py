from itertools import product

import numpy as np
import pytest

from casmi.metric import TIE_RTOL, grouped_rr
from scripts.v34.prior_limits import factors
from scripts.v34.prior_limits_solver import Plane, Ranks, sweep


def test_total_probability_adds_both_routes_before_taking_logs():
    log3 = np.log(3.0)
    d = dict(
        start=np.array([0, 4, 5]),
        owner=np.array([0, 0, 0, 0, 1, 2, 2]),
        generated=np.array([False, False, True, True, False, True, True]),
        channel=np.array([1, 0, 0, 2, 0, 2, 2]),
        is_search=np.array([True, True, True, False, True, False, False]),
        catalogue=np.array([log3, 0, 0, 0, 1, 0, 0]),
        ll_E=np.array([0, log3, 0, 0, 3, 0, 0]),
    )
    x = factors(d)
    p = np.exp(x["route_prior"][:4]) / 4
    np.testing.assert_allclose(p, [5 / 12, 1 / 12, 1 / 3, 1 / 6])
    np.testing.assert_allclose(p * np.exp(x["conditional_ll"][:4]), [1 / 3, 1 / 6, 1 / 3, 1 / 6])
    np.testing.assert_allclose(p * np.exp(x["search_joint_ll"][:4]), [1 / 5 + 1 / 6, 1 / 5, 4 / 15, 1 / 6])
    np.testing.assert_allclose(np.exp(x["occurrences"][:4]) / 4, [0.4, 0.2, 0.2, 0.2])
    np.testing.assert_allclose(x["within_catalogue"] + x["catalogue_mass"], d["catalogue"], atol=1e-14)
    np.testing.assert_allclose(x["route_prior"][4:], 0, atol=1e-14)
    np.testing.assert_allclose(x["conditional_ll"][4:], 0, atol=1e-14)
    # A search-wide unknown offset cannot be taken as evidence against the writer.
    d["ll_E"][d["is_search"]] += 112
    y = factors(d)
    for key in ("conditional_ll", "search_joint_ll"):
        np.testing.assert_allclose(y[key], x[key], atol=1e-12)
    d["ll_E"][3] = 1
    with pytest.raises(ValueError, match="route coverage"):
        factors(d)


def test_sweep_exact_boundary_symmetric_rivals_and_misses():
    r = Ranks.make(np.array([0, 0, 0, 1]), np.array([True, False, False, False]), 2)
    x = np.array([0.0, 1.0, -1.0, 0.0])
    d = np.array([0.0, TIE_RTOL, TIE_RTOL, 0.0])
    tie = (1 + 1 / 2 + 1 / 3) / 3
    s = sweep(r, d, x, np.eye(2))
    for k in ("best", "owner", "positive", "negative"):
        np.testing.assert_allclose(s[k], [tie, 0])
    np.testing.assert_allclose(r.grade(d + x), [0.5, 0])


def test_sweep_all_real_crossings_and_different_owner_oracles():
    r = Ranks.make(np.repeat(np.arange(3), 2), np.tile([True, False], 3), 3)
    d = np.array([0.0, 2.0, 0.0, 3.0, 0.0, 4.0])
    x = np.array([1.0, 0.0, -1.0, 0.0, 0.0, 0.0])
    w = np.array([[0.5], [0.3], [0.2]])
    s = sweep(r, d, x, w)
    np.testing.assert_allclose(s["owner"], [1.0, 1.0, 0.5])
    np.testing.assert_allclose(s["positive"], [0.75])
    np.testing.assert_allclose(s["negative"], [0.65])
    # Both scores vary identically. Sufficiently large shifts widen relative tolerance.
    s = sweep(r, d, np.ones(6), w)
    np.testing.assert_allclose(s["best"], [0.75])


def test_canonical_rr_including_cutoff_and_zero_hits():
    starts = np.array([0, 31, 32])
    owner = np.repeat(np.arange(3), [31, 1, 3])
    truth = np.isin(np.arange(len(owner)), [25, 31])
    r = Ranks.make(owner, truth, 3)
    d = np.arange(len(owner), dtype=float)
    d[:23] = 1e5
    d[23:31] = 128.0
    d[24] += TIE_RTOL * 4
    np.testing.assert_array_equal(r.grade(d), np.nan_to_num(grouped_rr(starts, truth, d)))
    with pytest.raises(ValueError, match="one slot"):
        Ranks.make(owner, truth | (d == 128), 3)


def test_plane_bounds_hold_on_all_quadrants_and_ties():
    rng = np.random.default_rng(311)
    owner = np.repeat(np.arange(12), 7)
    truth = np.arange(len(owner)) % 7 == 0
    r = Ranks.make(owner, truth, 12)
    d, x, y = rng.integers(-3, 4, size=(3, len(owner))).astype(float)
    w = np.arange(1, 13) / 78
    grid = (-1e7, -200, -2, -1, -0.1, 0, 0.5, 1.0, 1e4, 1e7)
    sampled = max(w @ r.grade(d + i * x + j * y) for i, j in product(grid, repeat=2))
    scalar = sweep(r, d, x, w[:, None])["best"][0]
    first = Plane(r, d, x, y, w).search(budget=0)
    final = Plane(r, d, x, y, w).search(budget=160)
    assert max(sampled, scalar, final["lower"]) <= final["upper"] + 1e-12
    assert first["lower"] <= final["lower"] <= final["upper"] <= first["upper"]
    assert final["gap"] < 0.1


def test_only_joint_correction_can_separate_both():
    r = Ranks.make(np.array([0, 0, 0]), np.array([True, False, False]), 1)
    d = np.array([0.0, 1.0, 1.0])
    x = np.array([0.0, -1.0, 0.0])
    y = np.array([0.0, 0.0, 1.0])
    w = np.ones(1)
    for v in (x, y):
        np.testing.assert_allclose(sweep(r, d, v, w[:, None])["best"], [0.5])
    cert = Plane(r, d, x, y, w).search()
    assert cert["lower"] == cert["upper"] == 1.0
