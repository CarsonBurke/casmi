import numpy as np
import pytest

from scripts.discovery.intermediate_graph import extract, fingerprint


def edges(*pairs):
    return np.array([a + (b << 8) + (1 << 16) for a, b in pairs], np.int32)


def test_retained_component():
    atom = np.array([1, 2, 3, 4], np.int32)
    bonds = edges((0, 1), (1, 2), (2, 3))
    ref = fingerprint(atom, bonds, 1, 0, 2, 3)
    assert ref == fingerprint(atom[::-1].copy(), bonds, 1, 0, 2, 3)
    atom[0] += 7
    assert ref == fingerprint(atom, bonds[::-1].copy(), 2, 3, 1, 0)
    assert ref != fingerprint(atom, bonds, 1, 0, -1, -1)
    cycle = edges((0, 1), (1, 2), (2, 3), (3, 0))
    assert ref == fingerprint(atom, cycle, 1, 0, 2, 3)
    with pytest.raises(ValueError):
        fingerprint(atom, cycle, 1, 0, -1, -1)


def test_scan_address_and_port():
    graph = (
        np.array([0, 0, 3], np.int32),
        np.array([0, 0, 2], np.int32),
        np.array([5, 6, 7], np.int32),
        edges((0, 1), (1, 2)),
    )
    first = (
        np.array([0, 0, 2], np.int32),
        np.array([0, 1], np.uint8),
        np.array([1, 2], np.uint8),
        np.array([[90, 220], [190, 120]], np.float32),
        np.array([0, 310], np.float32),
    )
    second = (
        np.array([16384 + 256 + 1, 16384 + 256 + 2], np.int16),
        np.zeros(3, np.int32),
        np.zeros(0, np.uint8),
        np.zeros(0, np.uint8),
        np.zeros(0, np.float32),
        np.zeros((2, 2), np.int32),
        np.zeros(0, np.int16),
    )
    peaks = (
        np.array([0, 1], np.int32),
        np.array([6], np.int32),
        np.array([311.0073]),
        np.array([0, 4], np.int32),
        np.array([51.0, 101.0073, 191.0073, 121.0073]),
        np.array([1, 0.5, 0.3, 0.005], np.float32),
    )
    out = extract(0, 1, np.array([0]), np.array([[1, 0]], np.int32), graph, first, second, peaks)
    assert sorted(out[:, 2]) == [1, 2]
    assert (out[:, :2] == 0).all()
