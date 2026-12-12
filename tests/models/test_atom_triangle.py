import torch

from casmi.models.inverse.atom_triangle import Routes, joint_mass


def test_distinct_relations_same_marginals():
    x = torch.eye(2)
    w = torch.full((2,), 0.5)
    torch.testing.assert_close(joint_mass(x, x, w, True), joint_mass(x, x.flip(0), w, True))
    assert not torch.equal(joint_mass(x, x, w), joint_mass(x, x.flip(0), w))


def test_routing_equivariance_and_empty():
    layer = Routes()
    sites = torch.randn(2, 5, 128, requires_grad=True)
    edges = torch.randn(2, 4, 5, 5)
    valid = torch.tensor([[1, 1, 1, 1, 0], [0] * 5], dtype=torch.bool)
    a = torch.randn(1, 4, 7, 2, 5).masked_fill(~valid, -1e4).softmax(-1) * valid
    w = torch.randn(1, 7, 4).softmax(1)
    out = layer(sites, edges, valid, a, w, "joint")
    perm = torch.tensor([1, 4, 2, 0, 3])
    alt = layer(sites[:, perm], edges[:, :, perm][:, :, :, perm], valid[:, perm], a[..., perm], w, "joint")
    torch.testing.assert_close(out[..., perm], alt)
    torch.testing.assert_close((a * out).sum(-1), torch.zeros_like(a[..., 0]))
    assert out[:, :, :, 1].count_nonzero() == 0
    out.square().sum().backward()
    assert torch.isfinite(sites.grad).all() and sites.grad.abs().sum() > 0
