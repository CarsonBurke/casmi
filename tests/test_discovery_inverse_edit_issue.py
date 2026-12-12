import numpy as np
import pytest

from scripts.discovery import inverse_edit_issue as issue


def test_unsorted_draw_routes_and_offsets():
    x = dict(
        first=np.arange(3),
        keys=np.array([1, 2, 105, 206]),
        owner=np.array([2, 1, 1, 0, 0]),
        query=np.array([3, 2, 2, 1, 0]),
        draw=np.array([0, 0, 1, 0, 1]),
        logical=np.arange(2),
        route=np.array([0, 1, 0]),
    )
    base, rows = issue.maprows(x)
    np.testing.assert_array_equal(base, [0, 11, 17, 23])
    np.testing.assert_array_equal(
        rows,
        [
            [17, 18, 19, 20, 21, 22],
            [11, 12, 13, 14, 15, 16],
            [11, 12, 13, 14, 15, 16],
            [0, 6, 7, 8, 9, 10],
            [0, 1, 2, 3, 4, 5],
        ],
    )


def test_cache_is_routed_and_only_needed_for_repeated_windows(monkeypatch):
    monkeypatch.setattr(issue, "STEP", 2)
    x = dict(
        owner=np.array([0, 0, 1, 2, 3, 3]),
        draw=np.array([0, 1, 0, 0, 1, 1]),
        logical=np.arange(2),
        route=np.array([0, 1, 0, 1]),
    )
    plan, count = issue.cache_plan(x)
    assert count == 1
    np.testing.assert_array_equal(plan, [[0, -1], [-1, -1]])


def test_no_hidden_price_shift_in_original_response():
    original = np.array([1.0, 2.0], np.float32)
    prices = np.ones((2, 6), np.float32)
    prices[:, 0] = original + 1e-5
    assert 0 < issue.check(prices, original) < 2e-5
    np.testing.assert_array_equal(prices[:, 0], original)
    for index, value in [(0, 1.02), (5, np.nan)]:
        altered = prices.copy()
        altered[0, index] = value
        with pytest.raises(ValueError, match="identity"):
            issue.check(altered, original)
