import numpy as np

from scripts.discovery import cross_sid_build as build


def test_literal_collision_and_stereo():
    a = np.frombuffer(b"C[C@@H]CC[C@H]CL", np.uint8)
    offsets = np.array([0, 8, 15, 16], np.int64)
    q = np.frombuffer(b"C[C@H]CC[C@@H]C", np.uint8)
    ptr = np.array([0, 7, 15], np.int64)
    assert build.match(a, offsets, q, ptr, build.index(q, ptr)).tolist() == [1, 0, -1]


def test_duplicate_and_masked_addresses():
    result = (np.array([0, 1, 2, 3, 0]), 4, np.array([0, 0, 1, 2]), np.array([0, 1, 2, 3], np.int32))
    args = (result, np.array([0, 2, 4]), np.array([1, 2]), np.array([2]))
    exact = build.project(*args, False)
    raw = build.project(*args, True)
    assert exact["sid"].tolist() == [-1, 2, 3, -1, -1]
    assert exact["allowed"].tolist() == [False, False, True, False, False]
    assert raw["sid"].tolist() == [0, -1, 3, -1, 0]
    assert raw["group"].tolist() == [0, -1, 1, -1, 0]
