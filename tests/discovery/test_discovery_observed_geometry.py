"""Portable transforms preserve physical owners, cut direction and topology ordinals."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import observed_geometry as geometry


def test_no_observations_means_no_context():
    values = np.zeros((3, 96, 16), np.float32)
    result = geometry.scans(None, np.zeros(3, np.int32), values)
    assert result.shape == (3, 96, 48) and result.dtype == np.uint16 and not result.any()
    with pytest.raises(ValueError):
        geometry.scans(None, np.ones(3, np.int32), values)


def test_precursor_only_on_complete_fixed_menu():
    groups = np.array([[4, 3, 4, -1]], np.int32)
    prior = np.array([[0.5, 0.75, -1, 0]])
    assert geometry.precursor(prior, groups, None, None, None, None) is prior
    prior[:, -1] = 1
    with pytest.raises(ValueError):
        geometry.precursor(prior, groups, None, None, None, None)


@pytest.mark.slow(reason="compile directed formula incidence and moment projection")
def test_compress_across_carriers_but_never_across_measurements():
    raw = np.zeros((2, 96, 16), np.float32)
    raw[:, :2, :10] = [[200, 0, 200, 0.9, 90, 0, 1, 1, 0, 1], [188, 12, 200, 0.1, 10, 0, 1, 1, 0, 1]]
    owner = np.array([0, 0, 1], np.int32)
    x = raw[owner]
    x[1, :2, 6] = 10
    whole = np.zeros((2, 24), np.uint8)
    whole[1, 8] = 3
    cut = np.zeros((2, 24), np.uint8)
    cut[:, 4] = cut[:, 8] = 1
    v = SimpleNamespace(
        source=SimpleNamespace(values=raw),
        owner=owner,
        values=x,
        whole=whole,
        cuts=cut,
        index=np.array([[1, 0], [0, 1], [1, 0]], np.int32),
        sid=np.array([-1, 2], np.int32),
        cut_off=np.array([0, 0, 2], np.int32),
    )
    t = geometry.transitions(v)
    assert t.alias.tolist() == [0, 0, 0, 0, 1, 1]
    assert t.count.tolist() == [2, 2]
    assert t.moments.shape == (2, 2, 32)
    assert t.moments[0, 1].any() and not t.moments[0, 0].any()
    x[1, 1, 6] += 1
    with pytest.raises(ValueError, match="carrier"):
        geometry.transitions(v)


def test_empty_and_sequential_topology_tiles():
    graph = geometry.Geometry(4)
    first = SimpleNamespace(
        offset=np.array([0, 2, 2]),
        pairs=np.array([0, 1, 1]),
        words=np.zeros((4, 2), np.uint32),
        span=np.array([54], np.uint16),
        degree=2,
    )
    graph.add(1, 3, first)
    with pytest.raises(ValueError):
        graph.add(1, 3, first)
    second = SimpleNamespace(
        offset=np.array([0, 1]),
        pairs=np.array([0, 0]),
        words=np.ones((2, 2), np.uint32),
        span=np.array([], np.uint16),
        degree=1,
    )
    graph.add(3, 4, second)
    result = graph.finish(np.array([0, 0, 2, 2, 2]), np.array([0, 0, 0, 0, 1]))
    assert result.index.tolist() == [[0, 0, 0], [0, 2, 0], [2, 0, 1], [2, 1, 1]]
    assert result.span.tolist() == [54] and result.degree == 2 and result.words[-1].all()
