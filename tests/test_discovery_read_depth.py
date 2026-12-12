import numpy as np
import pytest

from scripts.discovery.read_depth import capacity, minimum


@pytest.mark.parametrize("d", [1, 2, 9, 23, 25, 26, 80])
def test_expected_prefix_gain_against_breaking_ties(d):
    counts = np.array([[0, 0], [0, 3], [4, 0], [11, 2], [24, 4], [49, 5], [25, 0]])
    hits = np.arange(len(counts)) != len(counts) - 1
    reached, credit = capacity(counts, hits, d)
    for i, (b, t) in enumerate(counts):
        ranks = np.arange(b + 1, b + t + 2)
        actual = np.where(ranks <= d, 1, ranks)
        assert reached[i] == pytest.approx((ranks <= d).mean() * hits[i])
        assert credit[i] == pytest.approx(np.mean((actual <= 25) / actual) * hits[i])


def test_minimum_does_not_promote_absent_sentinel():
    counts = np.array([[0, 0], [25, 0], [25, 0], [70, 0]])
    hits = np.array([True, False, True, True])
    widths = np.array([1, 100, 100, 100])
    assert [minimum(counts, hits, widths, t) for t in (0.25, 0.5, 0.75, 1)] == [1, 26, 71, None]
