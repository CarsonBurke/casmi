"""Synthetic algebra checks only. No release outcomes."""

from itertools import product

import numpy as np
import pytest

from scripts.discovery import forecast_challenge as f


@pytest.mark.parametrize("k", [1.0, 2.2, 8.0])
def test_unknown_support_includes_every_realizable_gain(k):
    x, y, h = 0.71, 0.49, 0.007
    for order, dev_share, public_share in product((0.16, 0.2, 0.8), (0, 0.3, 1), (0, 0.7, 1)):
        missing = order / k
        z = x * (1 - h) + (1 - x) * (order * dev_share + missing * (1 - dev_share))
        actual = y * (1 - h) + (1 - y) * (order * public_share + missing * (1 - public_share))
        lo, hi = f.envelope(x, z, y, k, h)
        assert lo - 1e-12 <= actual <= hi + 1e-12
        if dev_share == 1 and public_share == 0:
            assert lo == pytest.approx(actual)
        if dev_share == 0 and public_share == 1:
            assert hi == pytest.approx(actual)


def test_free_damage_bound_and_jitter_cover_interior():
    a = f.Score("A", "a", "a", 0.705, 0.54)
    b = f.Score("B", "a", "a", 0.760, 0.55)
    k, h, j = 2.1, 0.007, 0.003
    lo, hi, free = f.uncertain(a, b, k, h, j)
    grid = np.linspace(-1, 1, 5)
    got_lo, got_hi, got_free = 1.0, 0.0, 1.0
    for s, t, u in product(grid, repeat=3):
        x, z, y = a.dev + s * 0.00005, b.dev + t * 0.00005, a.public + u * j
        low, high = f.envelope(x, z, y, k, h)
        got_lo = min(low - j, got_lo)
        got_hi = max(high + j, got_hi)
        for damage in np.linspace(0, (1 - z) / x, 9):
            got_free = min(got_free, f.envelope(x, z, y, k, damage)[0] - j)
    assert [lo, hi, free] == pytest.approx([got_lo, got_hi, got_free])


def test_pair_decision_orientation_uses_development_only():
    a = f.Score("A", "writer", "x", 0.73, 0.54)
    b = f.Score("B", "modern", "y", 0.77, 0.48)
    row = f.check(b, a, 2.0, 0.007, 2.0, 1.0)
    assert row == f.check(a, b, 2.0, 0.007, 2.0, 1.0)
    assert row["frontier"] and row["family"] == "between" and not row["matched"]
    assert row["wide"]["free_below"] and row["pair"] == "A->B"
    assert row["errors"]["forecast"] == pytest.approx(0.14)
    assert f.summarize([row])["quarter"]["mae"] == pytest.approx(0.07)


def test_anchor_weight_per_family():
    h = [
        f.Score("A", "modern", "x", 0.75, 0.50),
        f.Score("B", "modern", "x", 0.75, 0.48),
        f.Score("C", "writer", "x", 0.79, 0.52),
    ]
    points = f.point_forecast(h, 0.79, 0.03, 0.25)
    assert points["direct"]["score"] == pytest.approx(0.51)
    assert points["redesign"]["score"] == pytest.approx(0.5175)
    assert points["redesign"]["p_at_least_650"] < points["redesign"]["p_above_v13"] < 0.5


def test_invalid_and_changed_archive_refused(tmp_path):
    with pytest.raises(ValueError):
        f.envelope(0.79, 0.99, 0.50, 2.0, 0.5)
    with pytest.raises(ValueError):
        f.envelope(0.79, 0.74, 0.50, 2.0, 0.007)
    path = tmp_path / "aggregate"
    path.write_text("{}")
    with pytest.raises(ValueError):
        f.read(path, "a" * 64)
