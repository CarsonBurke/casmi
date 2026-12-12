import numpy as np

from scripts.discovery import cluster_train_order_build as build


def test_preserve_native_order_at_repeated_graph_ids():
    index = np.array([4, 3, 2, 3, 4, 5, 2], np.int32)
    old = build.Schedules(
        np.array([0, 1]), np.array([0, 2, 5], np.int32), np.array([1, 0, 2, 0, 1]), np.array([1, 2])
    )
    other = build.Schedules(
        np.array([2, 3, 4, 5, 6]),
        np.array([0, 1, 4, 6, 8, 9], np.int32),
        np.array([0, 1, 2, 0, 0, 1, 0, 1, 0]),
        np.array([0, 2, 1, 1, 0]),
    )
    x = build.dictionary(index, old, other)
    assert x.position.tolist() == [2, 1, 0, 5]
    assert x.atom_off.tolist() == [0, 1, 4, 6, 8]
    assert x.order.tolist() == [0, 2, 0, 1, 1, 0, 0, 1]
    assert x.width.tolist() == [0, 2, 1, 1]
