import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch

from casmi.inverse import scan_context as ctx


def _call(arrays, ids, *, parent=500.0, mode=1, ce=None, power=None, scans=None, pool=None):
    n = len(arrays)
    ce = np.full((n, 2), np.nan) if ce is None else np.asarray(ce, float)[:, None]
    x = np.concatenate(arrays)
    return ctx.project(
        np.array([0, n]) if scans is None else np.asarray(scans),
        np.r_[0, np.cumsum([len(a) for a in arrays])],
        np.broadcast_to(parent, n),
        np.broadcast_to(mode, n),
        ce,
        x,
        np.ones(len(x)) if power is None else np.asarray(power),
        np.array(ids),
        pool=pool,
    )


@pytest.mark.slow(reason="Compile and verify complete physical scan replay")
def test_conditional_witnesses_have_distinct_addresses_and_never_add_exposure():
    m = 101.7
    arrays = [
        [m - ctx.C13, m, m + ctx.C13, 500 - m + ctx.H],
        [m, m, 500 - m + ctx.H],
        [m - 2 * ctx.H, m + 20.0],
    ]
    x, r = _call(arrays, [[1, -1]], parent=[500, 500, 520], mode=[1, 1, -1], ce=[10, 20, 30])
    expected = {
        "scan_peaks": 4,
        "scan_omitted": 3,
        "owner_peaks": 9,
        "omitted_scans": 2,
        "exposures": 1,
        "same_parent": 1,
        "other_polarity": 1,
        "measured_ce": 1,
        "corrected_support": 1,
        "raw_support": 1,
        "precise_support": 1,
        "omitted_support": 1,
        "same_parent_support": 1,
        "new_ce_support": 1,
        "loss": 2,
        "omitted_loss": 2,
        "new_parent_loss": 1,
        "cross_mode": 1,
        "omitted_cross_mode": 1,
        "same_echo": 1,
        "cross_echo": 1,
        "omitted_same_echo": 1,
        "omitted_cross_echo": 1,
        "lighter": 1,
        "heavier": 1,
        "omitted_lighter": 1,
        "omitted_heavier": 1,
        "missing": 0,
    }
    assert r.shape == (1, len(ctx.AUDIT))
    assert not x[0, 1].any()
    for name, value in expected.items():
        assert np.expm1(x[0, 0, ctx.FIELDS.index(name)]) == pytest.approx(value), name
    assert x[0, 0, 2] == pytest.approx(0.75)
    assert x[0, 0, 5] == pytest.approx((0.75 + 2) / 3)
    assert x[0, 0, 28] == 1
    assert x[0, 0, 12] == pytest.approx(math.tanh(0.2))
    np.testing.assert_array_equal(ctx.bf16(x), torch.from_numpy(x).bfloat16().view(torch.uint16).numpy())


def test_mixed_occupancy_and_clutter_uses_all_nearby_peaks():
    m = 100.0
    sigma = math.sqrt(2 * (1e-6 + (5e-6 * m) ** 2))
    arrays = [[m], [m, m + sigma, m + 9 * sigma]]
    x, _ = _call(arrays, [[0, 1]])
    assert np.expm1(x[0, 0, 15]) == pytest.approx(1)
    assert np.expm1(x[0, 0, 16]) == pytest.approx((1 - 1 / 16) ** 2 / 2)
    assert np.expm1(x[0, 0, 30]) == pytest.approx(0.5)
    assert x[0, 0, 11] == 0


def test_reciprocal_self_is_held_out_and_duplicates_do_not_block_later_matches():
    x, a = _call([[99.0, 100.0], [30.0, 30.0, 100.001]], [[1, 4]])
    assert a[0, 5] == 0
    assert not x[:, :, 24:28].any()
    np.testing.assert_array_equal(x[:, :, 14], x[:, :, 15])
    y, b = _call([[99.0, 100.0, 120.0], [30.0, 30.0, 100.001, 120.001]], [[1, 5]])
    assert b[0, 5] == 2
    assert np.all(y[:, :, 15] > x[:, :, 15])
    assert np.sign(y[0, 0, 25]) == -np.sign(y[0, 1, 25]) == 1


def test_ppm_offset_held_out_regression_agrees_with_independent_normal_equations():
    a = np.linspace(25, 800, 99)
    b = a + 0.0014 + a * 6e-6
    p = 42
    b[p] += 0.0019  # deliberate outlier
    x, audit = _call([a, b], [[p]], parent=1000)
    selected = np.arange(len(a)) != p
    t = (a + b) * 0.0005
    dx = (b - a) * 1000
    w = 1 / (2 * (1 + (5 * t) ** 2) + (0.5 * dx) ** 2)
    A = np.stack((np.ones_like(t), t), 1)
    lhs = A[selected].T @ (A * w[:, None])[selected] + np.diag([1, 0.04])
    v = A[selected].T @ (dx * w)[selected]
    offset, slope = np.linalg.solve(lhs, v)
    h = np.expm1(x[0, 0, 15])
    assert x[0, 0, 25] == pytest.approx(h * offset / (1 + h))
    assert x[0, 0, 26] == pytest.approx(h * slope / 5 / (1 + h))
    assert h > np.expm1(x[0, 0, 14])
    assert audit[0, 4] == len(a) - 1
    assert audit[0, 7] < audit[0, 6]


def test_opposite_mode_scan_and_missing_scan_do_not_certify_repeat():
    x, _ = _call([[300.0], [300.0], [50.0]], [[0]], mode=[1, -1, 1], parent=[400.0, 400.0, 200.0])
    assert x[0, 0, 8] == x[0, 0, 15] == x[0, 0, 31] == 0
    y, _ = _call([[300.0], [50.0]], [[0]], parent=[400.0, 400.0])
    assert np.expm1(y[0, 0, 8]) == np.expm1(y[0, 0, 31]) == 1


def test_no_self_companion_and_no_synthetic_event_for_empty_owner():
    m = (500 + ctx.H) * 0.5
    x, _ = _call([[m]], [[-1], [0]], scans=[0, 0, 1])
    assert not np.any(x[0]) and not np.any(x[1, 0, 6:])
    with pytest.raises(ValueError, match="crossed occurrence"):
        _call([[m]], [[0], [-1]], scans=[0, 0, 1])
    with pytest.raises(ValueError, match="duplicate"):
        _call([[m]], [[0, 0]])
    with pytest.raises(ValueError, match="sorted"):
        _call([[m, 100]], [[0]])


def test_permutations_and_parallel_repeatability():
    a, b, c = [80.0, 90.0, 99.0], [80.001, 90.002, 125.0], [80.0004, 90.0, 128.0]
    x, _ = _call([a, b, c], [[0, 4, 6]], ce=[10.0, 20.0, 30.0])
    y, _ = _call([b, c, a], [[3, 1, 6]], ce=[20.0, 30.0, 10.0])
    np.testing.assert_allclose(x, y[:, ::-1], atol=1e-6)
    n = 80
    with ThreadPoolExecutor(max_workers=2) as pool:
        z, _ = _call(
            [a, b, c] * n,
            (np.arange(n) * 9)[:, None] + [0, 4, 6],
            ce=[10.0, 20.0, 30.0] * n,
            scans=np.arange(n + 1) * 3,
            pool=pool,
        )
    np.testing.assert_array_equal(z, np.repeat(x, n, axis=0))
