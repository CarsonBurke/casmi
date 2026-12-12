"""Independent compact rescue, duplicate and tie checks on deliberately small blocks."""

from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from casmi.inverse.refit import unpack
from scripts.discovery import observed_fast as fast
from scripts.discovery import observed_fast_order as order
from scripts.discovery import observed_issue as issue
from scripts.discovery import observed_issue_rank as rank


def test_lut_exact_msb_including_zero_bytes():
    rows = torch.arange(256, dtype=torch.uint8)[:, None].expand(-1, fast.WIDTH)
    query = torch.arange(fast.BITS).remainder(7).float()[None]
    lut = fast.lookup(query)
    z = lut[0, torch.arange(fast.WIDTH), rows.long()].sum(1)
    raw = unpack(rows, torch.arange(7, -1, -1).byte()).float() @ query[0]
    torch.testing.assert_close(z, raw, rtol=0, atol=0)


def test_offer_disjoint_windows_ties_and_lost_ceiling():
    offers = order.Offers(3, 3, "cpu")
    packed = torch.arange(8, dtype=torch.uint8)[:, None].expand(-1, fast.WIDTH)
    ids = torch.tensor([2, 0])
    offers.admit(ids, 0, packed[:4], torch.tensor([[1, 7, -torch.inf, 0], [-torch.inf, 2, 3, 4.0]]))
    assert offers.discarded.isneginf().all()
    offers.admit(ids, 4, packed[4:7], torch.tensor([[4, 3, 6], [4, 5, 4.0]]))
    offers.admit(ids[:1], 7, packed[7:], torch.tensor([[0.0]]))
    assert offers.positions[2].tolist() == [1, 6, 4]
    assert offers.scores[0].tolist() == [5, 4, 4]
    assert offers.positions[1].tolist() == [-1] * 3
    assert offers.discarded.tolist() == [4, -torch.inf, 3]
    for i in (0, 2):
        assert torch.equal(offers.bits[i], packed[offers.positions[i]])


def test_reprice_disjoint_owners_padding_and_tail(monkeypatch):
    monkeypatch.setattr(order, "TILE", 4)
    monkeypatch.setattr(order, "BITS", 8)
    plan = [(0, 4, NS(owners=[0, 1])), (4, 8, NS(owners=[2, 3])), (8, 10, NS(owners=[0]))]
    slots = np.array([[0, 3, 8, 9], [2, -1, -1, -1], [6, -1, -1, -1], [5, 7, -1, -1]])
    query = torch.arange(64).reshape(4, 16).float()
    raw = torch.arange(20).to(torch.uint8).reshape(10, 2)
    packed = raw[slots]
    rt, model = NS(unpack=unpack), NS(candidate=lambda x: x)
    z, audit = order.reprice(rt, model, query, plan, packed, slots)
    dense = unpack(raw, torch.arange(7, -1, -1).byte()).float()
    expected = np.zeros_like(z)
    for i, j in zip(*np.nonzero(slots >= 0), strict=True):
        prod = query[i] * dense[slots[i, j]]
        expected[i, j] = [prod.sum(), prod[:8].sum(), prod[8:].sum()]
    np.testing.assert_array_equal(z, expected)
    assert audit == dict(rescored=8, padded_rows=10, dot_blocks=4)


class Certificates:
    def __len__(self):
        return 12

    def __getitem__(self, row):
        return np.where(row == 1, 0, row)

    def resolve(self, row):
        return self[row].astype("S4")


def test_refilled_cutoff_drives_guard_and_stable_slot_ties():
    ids = np.array(["one", "two", "empty"])
    routes = NS(
        owner=np.array([0, 0, 1]),
        group=np.array([1, 3, 2]),
        visible=np.array([2, 2, 2]),
        probability=np.array([0.5, 0.5, 1.0]),
        active=np.ones(3, bool),
    )
    bank = NS(
        search=NS(routes=routes, ids=ids),
        ids=ids,
        selected=routes.active,
        bits=np.zeros((6, 2)),
        group=np.arange(1, 4),
        off=np.arange(0, 7, 2),
        sid=np.arange(6),
    )
    rt = NS(FIELDS=rank.FIELDS, CHANNELS=issue.CHANNELS, prefix=rank.prefix, repeats=rank.repeats)
    layout = issue.Layout(bank)
    prefix = np.array([[1, 4, 0], [3, 2, -1], [-1, -1, -1]])
    delta = order.offsets(bank, layout)
    exact = np.zeros((3, 3, 3), np.float32)
    exact[0, :, 0] = [9, 6, 9]
    discarded = np.array([5.999 + delta[0], -np.inf, -np.inf])
    output, slots, gap = order.rank(rt, bank, layout, Certificates(), 2, prefix, exact, discarded, delta)
    assert slots.tolist() == [[1, 2, 0], [5, 4, -1], [-1, -1, -1]]
    assert output.sid.tolist() == [[0, 4], [2, 3], [-1, -1]]
    assert gap == pytest.approx([0.001, np.inf, np.inf])
    exact[0, 1, 0] = 4
    _, _, gap = order.rank(rt, bank, layout, Certificates(), 2, prefix, exact, discarded, delta)
    assert gap[0] < 0
    with pytest.raises(ValueError, match="missing physical row"):
        order.physical_to_logical(layout, np.array([[2], [-1], [-1]]))


def test_single_file_offline_execution_sources(tmp_path):
    import runpy

    from scripts.discovery import observed_fast_run as launch

    source = tmp_path / "kernel.py"
    launch.pack(source)
    standalone = runpy.run_path(str(source))
    assert dict(standalone["sources"]()) == dict(launch.sources())
    with pytest.raises(FileExistsError):
        launch.pack(source)
    standalone["EMBEDDED"]["observed_fast.py"] += b"\n"
    with pytest.raises(ValueError, match="unexpected code"):
        dict(standalone["sources"]())
