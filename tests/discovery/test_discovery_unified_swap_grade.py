import numpy as np
import pytest

from scripts.discovery import unified_swap_grade as swap


def test_preserve_shared_slots_and_exclude_extra():
    own = np.array([0, 1, 3, 5])
    other = np.array([1, 2, 5])
    order = np.array([9, 8, 7, 6, 5, 4])
    a, b, r, _, _ = swap.match(own, other, other, order)
    np.testing.assert_array_equal(a, [1, 3, 5])
    np.testing.assert_array_equal(b, other)
    np.testing.assert_array_equal(r, [2, 3, 5])
    with pytest.raises(ValueError):
        swap.match(own, other[:0], other, order)


def test_only_recipient_scores_affect_rank_even_when_sender_prefers_another():
    vals = np.array([[3, 2, 1], [1, 3, 2]], float)
    db = (np.array([2.5]), np.array([True]), np.array([2.5, 1.25]))
    out = swap.evaluate((np.arange(3),) * 8, db, np.zeros(3, bool), vals, vals[:, ::-1])
    assert out[0, 0] == 1 and out[1, 0] == 0.5
    np.testing.assert_array_equal(out[1, 6:9], [0.5, -0.25, 0.75])
    assert out[1, -1] == 1


def test_clustered_aggregation_does_not_overweight_owners_with_many_peers():
    data = dict(
        pairs=np.array([[0, 1], [0, 2], [1, 2]]),
        values=np.zeros((3, len(swap.ARMS), len(swap.METRICS))),
        components=np.array([0, 0, 1]),
        overlap=np.array([0, 0, 10]),
    )
    data["values"][:, 0, 0] = 1
    data["values"][2, 4, 0] = 1
    out = swap.summarize(data, np.ones(3, bool))
    assert out["saved"] == 0.5 and out["overlap"] == 5
