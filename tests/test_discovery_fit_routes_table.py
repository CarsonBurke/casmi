"""Virtual acquisition rows, restored training derivatives and mass sign checks."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_discovery_observed_two_channel import _inputs

from casmi import chem
from casmi.inverse import cleavage_pack, cleavage_two_pack
from casmi.physics import precursor_iso_ppm as isotope
from scripts.discovery import cleavage_fit, path_archive
from scripts.discovery import fit_routes_calibration as cal
from scripts.discovery import fit_routes_table as tab
from scripts.discovery import observed_bridge_channel as first
from scripts.discovery import observed_two_channel as second


def fixture(shift=2):
    initial, inv = _inputs(shift)
    peaks = initial.source.values.copy()
    measured = peaks[..., 0] > 0
    peaks[..., 0][measured] += 0.00036
    peaks[..., 1][measured] -= 0.00023
    peaks[..., 2][measured] += 0.00013
    sites = initial.source.sites.copy()
    sites[1:, :3, 0] = 1
    sites[1:, :3, 1] = 66
    source = replace(
        initial.source, index=np.array([[2, 1], [1, 2], [0, 0]], np.int32), values=peaks, sites=sites
    )
    v = first.condition(source)
    y = second.assign(v, inv)
    return path_archive.Archive(v, y, SimpleNamespace(unique=sites), None, {}, {})


@pytest.mark.slow(reason="compile physical channel matcher")
def test_true_orders_and_each_gradient():
    v = fixture().bridge
    starts, counts, back = tab.addresses(v)
    assert counts.tolist() == [2, 2, 1]
    router = tab.Router(starts, counts, back, 9, "cpu")
    ids = torch.tensor([1, 2, 0, 0], dtype=torch.int32)
    rows = router(ids)
    assert not rows.overflow
    assert rows.ids.tolist() == [2, 3, 4, 0, 1, 0, 1, 5, 5]
    scores = torch.arange(2 * 6 * 2, dtype=torch.float32).reshape(2, 6, 2).requires_grad_()
    delta = scores[:, rows.ids]
    want = v.restore(scores[:, :-1])[:, ids]
    got = rows.restore(delta)
    torch.testing.assert_close(got, want, atol=0, rtol=0)
    grad1 = torch.autograd.grad(got.square().sum(), scores, retain_graph=True)[0]
    grad2 = torch.autograd.grad(want.square().sum(), scores)[0]
    assert torch.equal(grad1, grad2)
    for bad in ([-1, 0], [0, 3], [0, 0, 0, 0, 0]):
        invalid = router(torch.tensor(bad, dtype=torch.int32))
        assert invalid.overflow and not invalid.valid.any()
        assert not invalid.restore(scores[0, invalid.ids]).any()
    mixed = v.position.copy()
    mixed[0, 0] = mixed[2, 0]
    with pytest.raises(ValueError, match="projection"):
        tab.addresses(replace(v, position=mixed))


def test_scheduled_sums_include_multiple_virtual_rows():
    lengths = np.array([1, 2, 2, 3, 1, 1, 2, 4, 1, 3], np.int32)
    starts = np.cumsum(lengths) - lengths
    one = np.arange(lengths.sum() * 2).reshape(-1, 2) * 23
    two = np.flip(one, 0).copy() * 5
    cost, sentinel, cap, max_v = tab.budget(one, two, starts, lengths, 4, 3)
    seq, mask, expected = cleavage_fit.schedule(cost, 4, 3)
    assert sentinel == expected
    maxima = 0
    for ids, live in zip(seq.reshape(-1, 3), mask.reshape(-1, 3), strict=True):
        idx = np.concatenate([np.arange(starts[i], starts[i] + lengths[i]) for i in ids])
        maxima = max(maxima, len(idx))
        assert np.all(np.r_[one[idx].sum(0), two[idx].sum(0)] <= cap)
        assert live.any()
    assert max_v == maxima


def _batch(data):
    packed = tab.padded(data)
    v, sites = packed.bridge, packed.sites.unique
    starts, lengths, back = tab.addresses(data.bridge)
    table = tab.Table.__new__(tab.Table)
    table.store = cleavage_pack.Store(v, sites, "cpu")
    table.store.index = torch.tensor(v.index)
    table.extra = cleavage_two_pack.Store(table.store, v, packed.paths, sites)
    table.sites = torch.tensor(sites)
    table.peaks = tab._peaks(v.values, "cpu")
    table.cap = (64, 200, 64, 200)
    table.sentinel = (256, 512)
    table.router = tab.Router(starts, lengths, back, 9, "cpu")
    table._calibration = cal.Store.from_inputs(v, packed.paths, table.store, table.extra)
    return table.batch(torch.tensor([1, 2, 0, 1], dtype=torch.int32), table.sentinel), table


@pytest.mark.slow(reason="first Numba compile for labelled assignments")
@pytest.mark.parametrize("shift", [0, 2])
def test_physical_sign_and_isotope_allocation(shift):
    data = fixture(shift)
    (args, rows), table = _batch(data)
    assert not rows.overflow
    packed = table.calibration(args, rows)
    width = 2
    measured = 0
    for batch, marks, labels, off in (
        (args[0][0], packed.one, data.bridge.isotope, data.bridge.hit_off),
        (args[3].batch, packed.two, data.paths.isotope, data.paths.off),
    ):
        assert not batch.overflow
        expected = np.concatenate(
            [
                labels[off[i * width] : off[(i + 1) * width]]
                for i in rows.ids.tolist()
                if i < len(data.bridge.index)
            ]
        )
        assert torch.equal(marks.retained[marks.valid], torch.tensor(expected))
        assert torch.equal(marks.peak[marks.valid], batch.hit[batch.hit_live, 0].int())
        assert torch.all(marks.retained <= marks.parent)
        ticks = batch.hit[:, 4:].contiguous().view(torch.int16)
        assert torch.equal(marks.clipped, ((ticks == -32768) | (ticks == 32767)).any(1))
        for field in marks:
            assert not field[~marks.valid].any()
        # The known heavy-product table numbers the three label counts
        # 0, 1 and 2 for each composition. Retaining one additional H
        # instead of a 13C differs by only 4.47 mDa, a distinct hypothesis.
        take = (
            marks.valid
            & (marks.parent == shift)
            & (marks.precursor.abs() < 0.0002)
            & (marks.retained == marks.peak % 3)
        )
        if not take.any():
            continue
        measured += int(take.sum())
        assert not marks.clipped[take].any()
        assert ((marks.direct[take] - 0.00036).abs() < 0.00002).all()
        assert ((marks.loss[take] + 0.00023).abs() < 0.00002).all()
        assert ((marks.precursor[take] - 0.00013).abs() < 0.000004).all()
        assert torch.all(marks.element[take] == (chem.ELEMENT_INDEX["C"] if shift else -1))
        assert torch.allclose(marks.shift[take], torch.full_like(marks.shift[take], shift * isotope.DM_C13))
        assert not (marks.precursor[take] - marks.direct[take] - marks.loss[take]).abs().gt(0.00002).any()
    assert measured > 0 and packed.two.valid.any()
    if shift:
        assert set(packed.two.retained[packed.two.valid].tolist()) == {0, 1, 2}
