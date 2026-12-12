import math
import os

import numpy as np
import pytest
import torch

from casmi.inverse import atom_quadrature as q
from casmi.inverse import ion_acquisition as acq
from scripts.discovery import atom_strict
from scripts.discovery.atom_measurement_store import Measurements


def quadrature():
    counts = np.array([1, 2, 3, 17, 129], np.int32)
    n = counts.sum()
    offsets = np.arange(n + 1, dtype=np.int32) * 5
    ce = np.full((n, 6), np.nan, np.float32)
    ce[:, 0] = 10 + 10 * (np.arange(n) % 5)
    ce[2::3, 1] = 40
    ce[4::6, :] = np.nan
    x = Measurements(
        owners=np.arange(len(counts)),
        scan=np.arange(n, dtype=np.int32) + 3000,
        owner_offsets=np.r_[0, counts.cumsum()].astype(np.int32),
        peak_off=offsets,
        mz=np.tile([42.0, 55.0, 90.0, 100.0, 150.0], n),
        intensity=np.tile(np.array([1.0, 0.009, 0.01, 0.2, 0.005], np.float32), n),
        pmz=200.0 + np.arange(n) % 2,
        adduct=np.arange(n, dtype=np.int32) % 2,
        charge=np.where(np.arange(n) % 2, -1, 1).astype(np.int32),
        ce=ce,
    )
    return q.Quadrature(x, "cpu")


def test_evaluation_and_training_parity():
    raw = quadrature()
    model = acq.Crop(raw)
    prior = atom_strict.Crop(raw)
    ids = torch.arange(len(raw.x))
    for v in range(q.VIEWS):
        actual = model.get(ids, v)
        for old, new in zip(raw.get(ids, v), actual[:4], strict=True):
            assert torch.equal(new, old)
        assert torch.equal(actual.scan[:, 0], torch.zeros_like(ids))
        for local, k in [(actual.peak, 0), (actual.scan, 1)]:
            source = raw.table[:, v, :, k]
            assert torch.equal(
                source[:, :, None] == source[:, None, :], local[:, :, None] == local[:, None, :]
            )
    ids = ids.repeat(4)
    v = torch.arange(len(ids)) % q.VIEWS
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(34)
        pred = prior.get(ids, v)
        torch.random.default_generator.manual_seed(34)
        actual = model.get(ids, v)
    for old, new in zip(pred, actual[:4], strict=True):
        assert torch.equal(old, new)
    assert actual.features.shape == (*actual.scan.shape, 16)
    hidden = actual.context[:, :, 9].bool().all(1)
    assert hidden.any() and (~hidden).any()
    assert not actual.features[hidden][:, :, [6, 7, 10, 11, 14, 15]].any()
    assert torch.isfinite(actual.features).all()


def test_crop_all_addresses_and_wrap():
    sizes = torch.arange(1, q.VIEWS * q.POINTS + 1)
    grid = torch.arange(q.POINTS)
    for span in (sizes, sizes.clamp_max(2), sizes.clamp_max(1)):
        start = torch.where(span == sizes, 0, sizes - 1)
        v = sizes % q.VIEWS
        expected = atom_strict.addresses(sizes, start, span, v, grid)
        a, b = acq._addresses(sizes, start, span, v, grid)
        assert torch.equal(a, expected[0]) and torch.equal(b, expected[1])
        # Each visible interval visits every scan in one contiguous run.
        r = q.VIEWS * b + (a - 3 * b) % q.VIEWS
        scan = (2 * r + 1) * sizes[:, None] // (2 * q.VIEWS * q.POINTS)
        offset = (scan - start[:, None]) % sizes[:, None]
        assert (offset < span[:, None]).all() and (offset.diff() >= 0).all()


def example():
    mz = torch.tensor([[100.0, 100.0, 100.0, 120.0, 100.001, 100.003, 100.0, 130.0]])
    loss = torch.tensor([[51.0, 51.0, 51.0, 0.5, 51.003, 0.5, 51.0, 0.5]])
    scan = torch.tensor([[0, 0, 0, 0, 1, 1, 2, 2]])
    peak = torch.tensor([[0, 0, 0, 1, 2, 3, 4, 5]])
    context = torch.zeros((1, 8, 16))
    context[..., 0] = torch.tensor([0.5, 0.5, 0.5, 0.01, 0.25, 0.8, 0.9, 0.7])
    context[..., 5] = torch.tensor([0.5] * 6 + [-0.5] * 2)
    context[..., 7] = torch.tensor([0.4] * 4 + [0.2] * 2 + [0.6] * 2)
    return acq.Peaks(mz, loss, scan, context, scan, torch.empty(0), peak)


def test_mass_matches_distinct_events_and_missing_energy():
    p = example()
    y = acq.features_for(p, torch.ones_like(p.scan, dtype=torch.bool))
    scale = math.log(9)
    expected = torch.tensor(
        [
            1 / 3,
            math.log(3) / scale,
            math.log(4) / scale,
            1.0,
            0.0,
            0.5 / math.sqrt(0.2501),
            0.0,
            0.4,
            math.log(2) / scale,
            0.25,
            1.0,
            0.0,
            math.log(3) / scale,
            0.9,
            1.0,
            1.0,
        ]
    )
    torch.testing.assert_close(y[0, 0], expected)
    assert y[0, 3, 4] == 1 and not y[0, 3, 12:].any()
    assert y[0, 4, 8] == pytest.approx(math.log(2) / scale)
    p.context[..., 7] = 0.0
    z = acq.features_for(p, torch.ones_like(p.scan, dtype=torch.bool))
    assert not z[..., [6, 7, 10, 11, 14, 15]].any()


def test_censored_points_and_ties_have_no_effect():
    p = example()
    keep = torch.tensor([[False, True, False, True, False, False, True, True]])
    x = acq.features_for(p, keep)
    assert not x[~keep].any() and x[0, 1, 0] == 1
    assert x[0, 1, 2] == pytest.approx(math.log(3) / math.log(9))
    p.mz[~keep] = 100.0
    p.loss[~keep] = 51.0
    p.context[~keep] = 999.0
    assert torch.equal(x, acq.features_for(p, keep))
    assert not acq.features_for(p, torch.zeros_like(keep)).any()


@pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") != "1", reason="run the CPU interpreter explicitly")
def test_interpreted_kernel():
    p = acq.Crop(quadrature()).get(torch.tensor([2]), 2)
    mixed = (torch.arange(q.POINTS)[None, :] % 3 == 1) & (p.scan != 1)
    for keep in (None, mixed, torch.zeros_like(mixed)):
        actual = acq._launch(p, p.scan, p.peak, keep)
        expected = acq._reference(p, p.scan, p.peak, keep)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
