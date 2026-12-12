"""Both sparse axes, repeated rows, graph replay, and padded outputs."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.utils._triton  # Cache registration for the shared GPU fixture.

from casmi.inverse.cleavage_pack import Batch, Store


def _fixture():
    sites = np.zeros((5, 48, 8), np.uint8)
    sites[1:, :, 0] = 1
    sites[:, :, 1] = np.arange(5)[:, None]
    sites[:, :, 2] = np.arange(48)[None, :]
    sites[:, :, 3] = 200
    sites[0] = 0
    cuts = np.arange(37 * 24, dtype=np.uint8).reshape(-1, 24)
    cuts[:, 0] = np.arange(37)
    cuts[:, 1] = 47
    hits = np.arange(41 * 8, dtype=np.uint8).reshape(-1, 8)
    # query 0 has two hits in two positions, query 1 is empty.
    # query 2 has 37 events for slot 0, two for slot 1, none for slot 2.
    hits[:, 1] = [1, 0] + [i % 34 for i in range(37)] + [0, 0]
    bridge = SimpleNamespace(
        index=np.array([[1, 0, 2], [0, 0, 4], [3, 2, 1]], np.int32),
        whole=np.arange(5 * 24, dtype=np.uint8).reshape(-1, 24),
        cuts=cuts,
        hits=hits,
        cut_off=np.array([0, 0, 2, 3, 37, 37], np.int32),
        hit_off=np.array([0, 1, 1, 2, 2, 2, 2, 39, 41, 41], np.int32),
    )
    return bridge, sites


def _equal(x: Batch, y: Batch):
    for name in x._fields:
        a, b = getattr(x, name), getattr(y, name)
        assert a.dtype == b.dtype and a.is_contiguous() and torch.equal(a.cpu(), b), name


def test_repetition_and_query_local_addresses():
    bridge, sites = _fixture()
    source = Store(bridge, sites, "cpu")
    np.testing.assert_array_equal(source.cost, [[3, 2], [0, 0], [37, 39]])
    assert source.cost.dtype == np.int64 and source.width == 3
    got = source.batch(torch.tensor([1, 0, 0], dtype=torch.int32), 7, 8)
    assert not got.overflow
    assert got.cut_live.tolist() == [True] * 6 + [False]
    assert got.hit_live.tolist() == [True] * 4 + [False] * 4
    assert got.candidate.tolist() == [3, 3, 5, 6, 6, 8, 0]
    assert got.edge.tolist() == [1, 2, 4, 5, 0, 0, 0, 0]
    np.testing.assert_array_equal(got.cut[:6], bridge.cuts[[0, 1, 2] * 2])
    np.testing.assert_array_equal(got.whole[:6], bridge.whole[[1, 1, 2] * 2])
    np.testing.assert_array_equal(got.hit[:4], bridge.hits[[0, 1] * 2])
    assert got.roots[1].tolist() == [[1, 1, 1, 200], [1, 1, 47, 200]]
    for values in (got.cut, got.whole, got.roots, got.hit):
        assert not values[-1].any()


@pytest.mark.parametrize("ids,c,h", [([0, 2], 39, 41), ([0, 2], 40, 40), ([-1], 200, 200), ([3], 0, 0)])
def test_capacity_and_invalid_rows_are_rejected(ids, c, h):
    source = Store(*_fixture(), "cpu")
    got = source.batch(torch.tensor(ids, dtype=torch.int32), c, h)
    assert got.overflow.dtype == torch.bool and got.overflow.ndim == 0 and got.overflow
    for field in got[:-1]:
        assert not field.any()


def test_contract_and_malformed_span():
    bridge, sites = _fixture()
    source = Store(bridge, sites, "cpu")
    with pytest.raises(ValueError, match="int32"):
        source.batch(torch.tensor([1]), 2, 3)
    with pytest.raises(ValueError):
        source.batch(torch.empty(0, dtype=torch.int32), 0, 0)
    with pytest.raises(ValueError):
        Store(bridge, sites[1:], "cpu")
    bridge.hit_off[5] = 1
    with pytest.raises(ValueError):
        Store(bridge, sites, "cpu")


@pytest.mark.gpu
def test_replay_deterministic_mutation_and_overflow():
    data = _fixture()
    oracle = Store(*data, "cpu")
    cuda = Store(*data, "cuda")
    with torch.cuda.stream(torch.cuda.Stream()):
        ids = torch.tensor([0, 1, 0], dtype=torch.int32, device="cuda")
        graph = torch.cuda.CUDAGraph()
        cuda.batch(ids, 40, 41)
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            got = cuda.batch(ids, 40, 41)
        for batch in ([0, 2, 1], [2, 2, 1], [1, 1, 1], [0, 1, 0], [0, -1, 1], [1, 0, 2]):
            q = torch.tensor(batch, dtype=torch.int32)
            ids.copy_(q)
            graph.replay()
            _equal(got, oracle.batch(q, 40, 41))


@pytest.mark.gpu
def test_zero_and_malformed_inputs():
    bridge, sites = _fixture()
    cuda = Store(bridge, sites, "cuda")
    oracle = Store(bridge, sites, "cpu")
    for row, c, e in [(1, 0, 0), (1, 5, 0), (2, 0, 39), (0, 3, 2), (0, 3, 1)]:
        ids = torch.tensor([row], dtype=torch.int32)
        _equal(cuda.batch(ids.cuda(), c, e), oracle.batch(ids, c, e))
    bridge.hits[0, 1] = 9
    cuda = Store(bridge, sites, "cuda")
    assert cuda.batch(torch.tensor([0], dtype=torch.int32, device="cuda"), 3, 2).overflow
    sites[1, 0] = 0
    with pytest.raises(ValueError, match="absent atom"):
        Store(bridge, sites, "cuda")
