"""No gradient, value or addressing channel from hidden peak coordinates."""

from types import SimpleNamespace

import torch

from casmi.inverse import ion_nested as nested


def test_reveal():
    context = torch.zeros(2, 4, 16)
    context[..., 0] = torch.tensor([[0.1, 0.099, 1, 0.0], [0.08, 0.72, 0.05, 0.01]])
    assert nested.visible(context).tolist() == [[True, False, True, False], [True, True, False, False]]


def test_scope_and_key_mask():
    scan = torch.tensor([[1, 1, 3, 2]])
    keep = torch.tensor([[True, True, True, False]])
    local, pooled = nested.masks(scan, keep)
    assert local[0, 0, 0].tolist() == [True, True, False, False]
    assert local[0, 0, 2].tolist() == [False, False, True, False]
    assert local.any(-1).all() and not local[..., 3].any() and not pooled[..., 3].any()


def test_private_coordinates_have_no_effect():
    net = nested.Network(16, d=64, graph_layers=0, scan_layers=2)
    scan = torch.tensor([[0, 0, 1, 2]])
    keep = torch.tensor([[True, False, True, False]])
    p = SimpleNamespace(
        mz=torch.rand(1, 4) * 50, loss=torch.rand(1, 4) * 10, adduct=scan, context=torch.randn(1, 4, 16)
    )
    f = torch.randn(1, 4, 16, requires_grad=True)
    s = nested.encode(net, p, f, scan, keep)
    assert (s.influence[~keep] == 0).all()
    (s.vector.sum() + s.influence.square().sum()).backward()
    assert (f.grad[~keep] == 0).all() and f.grad[keep].abs().sum() > 0
    p.mz[~keep] += 25
    p.context[~keep] *= -5
    scan[~keep] = 1
    b = nested.encode(net, p, 2 * f - f * keep[..., None], scan, keep)
    torch.testing.assert_close(s.vector, b.vector)
    torch.testing.assert_close(s.probe[keep], b.probe[keep])
    torch.testing.assert_close(s.influence, b.influence)
