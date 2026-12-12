"""Exact bridge and ring orientation, calibration, graph replay and overflow."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.utils._triton  # Shared GPU fixture registration.

from casmi.inverse import cleavage_pack as k1
from casmi.inverse import cleavage_two_features as features
from casmi.inverse import cleavage_two_pack as k2


def _row(n, q=0, ring=False, u=0, v=1):
    row = np.zeros(24, np.uint8)
    row[:10] = u, v, u, v, 4 if ring else 1, n, 128 + q, n if ring else 0, n, n if ring else 2 * n
    return row


def _fixture():
    sites = np.zeros((4, 48, 8), np.uint8)
    sites[1:, :, 0] = np.array([1, 3, 4])[:, None]
    sites[1:, :, 1] = np.arange(3)[:, None] + 64
    sites[1:, :, 2] = np.arange(48)
    sites[1:, :, 3] = 200
    bridge = SimpleNamespace(
        sha256="physical",
        menu="menu",
        index=np.array([[1, 0, 2], [0, 0, 0], [3, 2, 1]], np.int32),
        whole=np.stack([np.zeros(24, np.uint8), _row(8), _row(6, ring=True), _row(37, ring=True)]),
        cuts=np.stack([_row(5, 1), _row(2, -1), _row(1)]),
        cut_off=np.array([0, 0, 3, 3, 3], np.int32),
        hits=np.array([[3, 0, 0, 4, 0, 0, 0, 0]], np.uint8),
        hit_off=np.array([0] + [1] * 9, np.int32),
    )
    ring = [_row(0, ring=True), _row(2, 1, True), _row(5, 0, True)]
    ring.extend(_row(i, 0, True, i, i + 1) for i in range(35))
    marks = [[3, 16, 0, 1], [3, 32 + 12, 1, 2], [95, 64 + 6, 2, 1], [95, 96 + 6, 2, 1]]
    marks.extend([i, 64 + 16 + 6, 34, 0] for i in range(39))
    events = np.zeros((len(marks), 8), np.uint8)
    events[:, :4] = marks
    events[:4, 4:] = np.array([[-100, 200], [32767, -32768], [0, 0], [100, 300]], np.int16).view(np.uint8)
    two = SimpleNamespace(
        menu="menu",
        bridge="physical",
        ring_off=np.array([0, 0, 0, 3, 38], np.int32),
        ring=np.stack(ring),
        group=np.zeros(38, np.uint8),
        exposure=np.array([[0, 0], [3, 0], [0, 6], [0, 1190]], np.int32),
        off=np.array([0, 2, 2, 4, 4, 4, 4, 43, 43, 43], np.int32),
        hits=events,
    )
    return bridge, two, sites


def _stores(data, device="cpu"):
    bridge, two, sites = data
    single = k1.Store(bridge, sites, device)
    return single, k2.Store(single, bridge, two, sites)


def _peaks(n):
    peaks = torch.zeros((n, 96, 16))
    peaks[::2] = torch.tensor([100, 300, 400, 0.25, 240, 2, 19, -1, 0, 3, 0, 0, 0, 0, 0, 0])
    peaks[1::2] = torch.tensor([100, 400, 500, 0.16, 500, 0, 9, 1, 3, 2, 50, 20, 35, 0, 0, 0])
    return peaks


def _read(stores, ids, peaks, c=9, r=45, e=50):
    one, two = stores
    a = one.batch(ids, c, len(ids))
    b = two.batch(ids, c, r, e)
    return b, features.roots(b), features.sides(a, b), features.marks(b, peaks, one.width)


def test_oriented_pairs_retained_and_lost_inventories():
    stores = _stores(_fixture())
    np.testing.assert_array_equal(stores[1].cost, [[3, 4], [0, 0], [38, 39]])
    b, roots, sides, marks = _read(stores, torch.tensor([0, 0], dtype=torch.int32), _peaks(2))
    assert not b.overflow
    assert b.candidate[:8].tolist() == [0, 0, 2, 2, 3, 3, 5, 5]
    assert b.link[:8].tolist() == [[0, 3], [3, 5], [22, 21], [23, 20], [6, 9], [9, 11], [28, 27], [29, 26]]
    assert b.ring_candidate[:6].tolist() == [2] * 3 + [5] * 3
    assert b.exposure[:3].tolist() == [[3, 0], [0, 0], [0, 6]]
    assert b.ring_roots[0].tolist() == [[3, 65, 0, 200], [3, 65, 1, 200]]
    assert roots[0, :, 15].tolist() == [3, 3]
    assert sides[:4, :, 0].tolist() == [[2, -2], [1, -1], [-1, 1], [1, -1]]
    assert (sides[:4, :, 3] * 24).tolist() == [[3, 5], [5, 3], [3, 3], [3, 3]]
    assert torch.equal(sides[2], sides[3].flip(0))
    assert marks[:4, :4].tolist() == [[-3, 3, 0, 1], [3, 3, 0, 0], [0, 0, 1, 0], [0, 0, 1, 0]]
    assert marks[1, 24] > 0.99 and marks[1, 26] < -0.99
    assert marks[0, 10] == 0.5 and marks[4, 10] == pytest.approx(0.4)
    assert not roots[6:].any() and not sides[8:].any() and not marks[8:].any()


def test_empty_owners_and_candidates_without_measured_pairs():
    stores = _stores(_fixture())
    b, u, x, y = _read(stores, torch.tensor([1], dtype=torch.int32), _peaks(1), 0, 0, 0)
    assert not b.overflow and not (len(u) or len(x) or len(y))
    b, u, x, _ = _read(stores, torch.tensor([2], dtype=torch.int32), _peaks(1))
    assert b.exposure.tolist() == [[0, 1190], [0, 6], [3, 0]]
    assert b.ring_live.sum() == 38 and not b.candidate.any()
    assert u[34, 0, 9] == 0.5
    assert x[38, 0, 3] == pytest.approx(34 / 24)


@pytest.mark.parametrize("ids,c,r,e", [([0], 2, 3, 4), ([0], 3, 2, 4), ([0], 3, 3, 3), ([-1], 9, 45, 50)])
def test_overflow_rejects_all(ids, c, r, e):
    b = _stores(_fixture())[1].batch(torch.tensor(ids, dtype=torch.int32), c, r, e)
    assert b.overflow and all(not field.any() for field in b[:-1])


def test_binding_and_intramolecular_pair_guards():
    data = _fixture()
    bridge, two, sites = data
    two.menu = "wrong"
    with pytest.raises(ValueError, match="identities"):
        _stores(data)
    two.menu = bridge.menu
    stores = _stores(data)
    two.group[1] = 1
    with pytest.raises(ValueError, match="ring pair"):
        _read(stores, torch.tensor([0], dtype=torch.int32), _peaks(1))
    two.group[1] = 0
    two.hits[0, 3] = 3
    with pytest.raises(ValueError, match="event"):
        _read(stores, torch.tensor([0], dtype=torch.int32), _peaks(1))
    two.hits[0, 3] = 1
    sites[2, 0, 0] = 0
    with pytest.raises(ValueError, match="root"):
        _read(stores, torch.tensor([0], dtype=torch.int32), _peaks(1))


@pytest.mark.gpu
def test_cuda_replay_against_physical_cpu_oracle():
    data = _fixture()
    cpu = _stores(data)
    with torch.cuda.stream(torch.cuda.Stream()):
        gpu = _stores(data, "cuda")
        ids = torch.tensor([0, 1, 2], dtype=torch.int32, device="cuda")
        peaks = _peaks(3)
        p = peaks.cuda()
        _read(gpu, ids, p)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            got = _read(gpu, ids, p)
        for batch in ([2, 0, 0], [0, 1, 0], [1, 1, 1], [2, 2, 1], [-1, 1, 0], [0, 1, 2]):
            q = torch.tensor(batch, dtype=torch.int32)
            ids.copy_(q)
            peaks[:, :, 4] += 200
            p.copy_(peaks)
            graph.replay()
            want = _read(cpu, q, peaks)
            for key, a, b in zip(k2.Batch._fields, got[0], want[0], strict=True):
                assert a.dtype == b.dtype and a.is_contiguous() and torch.equal(a.cpu(), b), key
            for actual, expected in zip(got[1:], want[1:], strict=True):
                assert actual.dtype == torch.bfloat16
                torch.testing.assert_close(actual.cpu(), expected.bfloat16(), atol=1e-7, rtol=0.008)
