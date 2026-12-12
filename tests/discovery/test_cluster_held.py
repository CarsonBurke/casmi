from concurrent.futures import ThreadPoolExecutor

import numpy as np

from scripts.discovery import cluster_held_build as build
from scripts.discovery import cluster_order as orders


def test_original_and_reversed_bond_aliases():
    index = np.array([2, 1, 1, 3, 4, 5, 4], np.int32)
    ao = np.array([0, 0, 2, 2 + 2, 6, 9, 12], np.int32)
    bo = np.array([0, 0, 1, 2, 3, 5, 7], np.int32)
    a, b, c = (1 << 16) + 256, (1 << 16) + 1, (1 << 16) + 513
    bond = np.array([a, a, a, b, c, b, c], np.int32)
    # Both saved IDs alias the same ordered drawing. Prefer their own order.
    old = orders.Graphs(
        np.arange(2, dtype=np.int32),
        np.array([0, 2, 4]),
        np.arange(3),
        np.zeros(2),
        np.ones(2),
        np.array([0, 1, 1, 0], np.uint8),
        np.ones(2, np.uint8),
    )
    with ThreadPoolExecutor(1) as pool:
        x, stats = build.extend(pool, old, np.arange(2, 7, dtype=np.int32), index, (ao, bo, bond))
    assert stats["same_id_slots"] == 1 and stats["reused"] == 2 and stats["added"] == 1
    assert x.order[:4].tolist() == [1, 0, 0, 1]
    assert x.width.tolist() == [1] * 5
    assert x.src.tolist() == [0, 0, 1, 1, 1, 1, 1, 1]
    assert x.dst.tolist() == [1, 1, 0, 2, 0, 2, 0, 2]


def test_reversed_native_stream_gets_a_fresh_schedule():
    old = orders.Graphs(
        np.array([0]),
        np.array([0, 2]),
        np.arange(2),
        np.array([0]),
        np.array([1]),
        np.array([1, 0], np.uint8),
        np.array([1], np.uint8),
    )
    index = np.array([1, 2], np.int32)
    graph = (
        np.array([0, 0, 2, 4], np.int32),
        np.array([0, 0, 1, 2], np.int32),
        np.array([65536 + 256, 65536 + 1], np.int32),
    )
    with ThreadPoolExecutor(1) as pool:
        x, stats = build.extend(pool, old, np.array([1], np.int32), index, graph)
    assert stats["added"] == 1 and stats["reused"] == 0
    assert x.src.tolist() == [1] and x.dst.tolist() == [0]
