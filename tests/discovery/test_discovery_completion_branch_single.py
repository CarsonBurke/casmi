"""A deterministic edit can still need a real cost in an absolute model."""

from types import SimpleNamespace

import numpy as np

from scripts.discovery import rel_completion_branch_single as single


def test_absolute_singletons_share_only_same_owner_graph():
    # Graph 0 is deterministic for owners 1 and 0, but only the latter
    # already has a score because it appears beside graph 1 there.
    x = SimpleNamespace(start=np.array([0, 1, 2, 3, 4, 5]))
    mapping = dict(index=np.array([0, 1, 0, 0, 0, 2], np.int32))
    p = dict(
        who=np.array([10, 30]),
        owner=np.array([0, 0, 1, 1, 0, 0], np.int16),
        question=np.array([0, 2, 2, 3, 4, 5, 6], np.int32),
        ptr=np.array([0, 1, 2, 2], np.int32),
        recipients=np.array([0, 0], np.int16),
        slot=np.array([0, 1, -1, -1, -1, -1], np.int32),
    )
    a, g, u, pending = single.pairs(p, x, mapping)
    np.testing.assert_array_equal(g, [0, 0, 2])
    np.testing.assert_array_equal(u, [0, 1, 0])
    np.testing.assert_array_equal(a["questions"], [2, 3, 4, 5])
    np.testing.assert_array_equal(a["inverse"], [1, 1, 0, 2])
    np.testing.assert_array_equal(a["reused"], [0])
    np.testing.assert_array_equal(a["position"], [0])
    np.testing.assert_array_equal(pending, [1, 2])
