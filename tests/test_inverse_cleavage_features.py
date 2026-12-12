"""Independent physical checks and graph-replay parity for the cleavage decoder."""

import math

import pytest
import torch
import torch.utils._triton  # Shared GPU fixture cache registration.

from casmi.inverse import cleavage_features as f
from casmi.inverse.cleavage_pack import Batch


def fixture():
    # A charged cut, an exchanged labeling of that same cut, then padding.
    whole = torch.zeros((3, 24), dtype=torch.uint8)
    whole[:2, 5:14] = torch.tensor([12, 129, 6, 7, 8, 2, 3, 0, 0])
    cut = torch.zeros_like(whole)
    cut[:2, 4] = 2
    cut[0, 5:14] = torch.tensor([7, 127, 6, 6, 4, 1, 0, 0, 0])
    cut[1, 5:14] = torch.tensor([5, 130, 0, 1, 4, 1, 3, 0, 0])
    roots = torch.zeros((3, 2, 4), dtype=torch.uint8)
    roots[0] = torch.tensor([[3, 57, 26, 38], [4, 73, 1, 48]])
    roots[1] = roots[0].flip(0)
    hits = torch.zeros(5, 8, dtype=torch.uint8)
    hits[:4, :4] = torch.tensor([[3, 0, 1, 11], [3, 0, 0, 4], [3, 0, 1, 6], [3, 0, 1, 4]])
    hits[:4, 4:] = torch.tensor([[-100, 200], [0, 0], [32767, -32768], [100, 300]], dtype=torch.int16).view(
        torch.uint8
    )
    b = Batch(
        cut,
        whole,
        roots,
        torch.tensor([2, 3, 0], dtype=torch.int32),
        torch.tensor([True, True, False]),
        hits,
        torch.tensor([1, 0, 0, 0, 0], dtype=torch.int32),
        torch.arange(5) < 4,
        torch.tensor(False),
    )
    peaks = torch.zeros(2, 96, 16)
    peaks[0, 3] = torch.tensor([100, 300, 400, 0.25, 240, 2, 19, -1, 0, 3, 0, 0, 0, 0, 0, 0])
    peaks[1, 3] = torch.tensor([100, 400, 500, 0.16, 500, 0, 9, 1, 3, 2, 50, 20, 35, 0, 0, 0])
    return b, peaks


def test_side_exchange_equivariance_signed_inventories():
    b, _ = fixture()
    y = f.sides(b)
    assert y.dtype == torch.float32 and y.shape == (3, 2, 32)
    assert torch.equal(y[0], y[1].flip(0))
    assert not y[2].any()
    assert len(set(f.SIDE_FIELDS)) == 32
    side = dict(zip(f.SIDE_FIELDS, y[0].T.tolist(), strict=True))
    assert side["root_N"] == [1, 0] and side["root_O"] == [0, 1]
    assert side["root_charge"] == [-1, 1] and side["charge"] == [-1, 2]
    assert side["atom_fraction"] == pytest.approx([7 / 12, 5 / 12])
    assert side["aromatic_atoms"] == [0.5, 0]
    assert side["odd_electrons"] == [0, 1]
    assert side["order_minus_one"] == [1, 1]
    assert side["O"] == [0, 3 / 8]
    assert side["min_ring"] == [1, 0]


def test_signed_hit_bytes_and_calibration():
    b, peaks = fixture()
    y = f.marks(b, peaks, 3)
    assert y.dtype == torch.float32 and y.shape == (5, 32)
    assert not y[-1].any() and torch.isfinite(y).all()
    assert len(set(f.MARK_FIELDS)) == 32
    m = dict(zip(f.MARK_FIELDS, y.T.tolist(), strict=True))
    assert m["sodium"] == [1, 0, 0, 0, 0]
    assert m["proton"] == [0, 1, 1, 1, 0]
    assert m["mean_ce"] == pytest.approx([0.7, 0, 0, 0, 0])
    assert m["ce_range"] == pytest.approx([0.6, 0, 0, 0, 0])
    assert m["sqrt_fraction"] == pytest.approx([0.4, 0.5, 0.5, 0.5, 0])
    assert m["h"] == [-0.5, 0, 1, 0, 0]
    assert m["retains_adduct"] == [1, 0, 0, 0, 0]
    # sigma(m/z=100)^2 in the release's 1e−5 Da ticks is 12500.
    assert m["direct_error"][0] == pytest.approx(-100 / math.sqrt(12500 + 10000))
    assert m["direct_reliability"][0] == pytest.approx(12500 / 22500)
    assert m["loss_error"][0] == pytest.approx(200 / math.sqrt(12500 + 72500 + 40000))
    assert m["parent_error"][2] == pytest.approx(-1 / math.sqrt(50001))
    assert m["direct_error"][2] > 0.99 and m["loss_error"][2] < -0.99
    assert m["calibrated_error"][3] == 0 and m["calibrated_reliability"][3] == 1


def test_no_atom_label_or_scan_number_in_marks():
    b, peaks = fixture()
    y = f.marks(b, peaks, 3)
    peaks[..., 5] += 42
    b.hit[:, 1:3] ^= 1
    b.cut.zero_()
    b.roots.zero_()
    assert torch.equal(y, f.marks(b, peaks, 3))
    with pytest.raises(ValueError):
        f.marks(b, peaks.half(), 3)


@pytest.mark.gpu
def test_cuda_graph_stable_and_mutable():
    b, peaks = fixture()
    with torch.cuda.stream(torch.cuda.Stream()):
        x = Batch(*(item.cuda() for item in b))
        p = peaks.cuda()
        f.sides(x)
        f.marks(x, p, 3)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            sides, marks = f.sides(x), f.marks(x, p, 3)
        for active in (True, False, True):
            b.hit_live[0] = active
            b.cut_live[1] = active
            peaks[:, 3, 4] += 100
            x.hit_live.copy_(b.hit_live)
            x.cut_live.copy_(b.cut_live)
            p.copy_(peaks)
            graph.replay()
            for actual, expected in ((sides, f.sides(b)), (marks, f.marks(b, peaks, 3))):
                assert actual.dtype == torch.bfloat16
                torch.testing.assert_close(actual.cpu(), expected.bfloat16(), atol=1e-7, rtol=0.008)
