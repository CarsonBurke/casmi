"""Verify exact fold routing, holes, repeated inventory, interlaced physical owners and score I/O."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi.inverse import isomer, refit
from scripts.discovery import rel_issue_oof as oof
from scripts.discovery.refit_model_catalogue import Layout


def physical():
    return SimpleNamespace(
        width=8,
        owners=np.arange(5),
        scan=np.arange(5),
        owner_offsets=np.arange(6),
        indptr=np.arange(6) * 2,
        indices=np.array([0, 4, 1, 0, 2, 4, 3, 2, 4, 1], np.int32),
        values=np.tile(np.array([0.75, 0.5], np.float32), 5),
    )


def network():
    return isomer.Isomer("catalogue", width=8, hidden=8, channels=(4, 4, 4, 4)).eval()


@pytest.mark.parametrize("block", [1, 3, 6, 9, 25])
@torch.inference_mode()
def test_routes_match_manual_scoring(block):
    models = (network(), network())
    axis = physical()
    layout = Layout(np.array([1, 2, 0, 3, 1]), np.array([0, 1, 6, 7, 11]))
    routes = np.array([0, 0, 1, 1, 1], np.uint8)
    used = [[], []]
    handles = [
        m.encoder.register_forward_pre_hook(lambda m, args, j=i: used[j].append(len(args[0])))
        for i, m in enumerate(models)
    ]
    projections = oof.encode(models, axis, routes, layout.order, device="cpu")
    assert used == [[2], [3]]
    for h in handles:
        h.remove()
    packed = torch.arange(22, dtype=torch.uint8).reshape(-1, 2)
    bits = refit.unpack(packed, torch.arange(7, -1, -1).byte()).float()

    def read(a, b):
        for lo, hi, span in layout.tiles(a, b, block=block):
            yield lo, hi, span, packed[lo:hi]

    reader = SimpleNamespace(read=read, read_seconds=0.0)
    prices, report = oof.sweep(projections, reader, layout, [(0, 11)])
    assert all(report[0]["parity"])
    assert report[0]["projections"] == 11 + 5
    expected = []
    for owner, j in enumerate(routes):
        indices = torch.tensor(axis.indices.reshape(-1, 2)[owner : owner + 1]).long()
        values = torch.tensor(axis.values.reshape(-1, 2)[owner : owner + 1])
        y = models[j](indices, values, bits[layout.starts[owner] : layout.ends[owner]])
        expected.append(y[0])
    torch.testing.assert_close(prices, torch.cat(expected), atol=2e-5, rtol=2e-5)
    partial, _ = oof.sweep(projections, reader, layout, [(1, 4), (6, 10)])
    slots = torch.cat([torch.arange(a, b) for a, b in zip(layout.starts, layout.ends, strict=True)])
    live = ((slots >= 1) & (slots < 4)) | ((slots >= 6) & (slots < 10))
    assert torch.equal(partial.isfinite(), live)
    torch.testing.assert_close(partial[live], prices[live], atol=2e-5, rtol=2e-5)
    with pytest.raises(ValueError):
        oof.sweep(projections, reader, layout, [(1, 5), (4, 6)])


@pytest.mark.parametrize("routes", [[0, 1, 0, 1, 2], [0, 0, 0, 0, 0], [0, 1]])
def test_no_missing_or_shared_route(routes):
    with pytest.raises(ValueError):
        oof.encode((network(), network()), physical(), np.array(routes, np.uint8), np.arange(5), device="cpu")


def test_tape_preserves_native_order_and_requires_pinned_release(tmp_path, monkeypatch):
    root = tmp_path / "tape"
    monkeypatch.setattr(oof, "ROOT", root)
    z = torch.arange(25, dtype=torch.float32)
    proof = dict(shape=[1, len(z)], fit="checkpoint", routes="owner assignment")
    pin = oof.publish(z, dict(binding=proof), SimpleNamespace(report=lambda: {}))
    actual = oof.kernel.open_prices(root, pin, proof)
    assert np.array_equal(actual[0], z.numpy())
    with pytest.raises(ValueError):
        oof.kernel.open_prices(root, pin, dict(proof, routes="different"))
    (root / "scores.f32").write_bytes(b"\0" * 100)
    with pytest.raises(ValueError):
        oof.kernel.open_prices(root, pin, proof)
