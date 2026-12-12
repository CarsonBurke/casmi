import torch

from casmi.inverse import poly_reader
from scripts.discovery.atom_context_store import GraphBatch


def test_permutation_and_gradient_firewall():
    net = poly_reader.Reader(32)
    graph = GraphBatch(
        torch.randint(8, (2, 5, 9)),
        torch.tensor([[True] * 3 + [False] * 2] * 2),
        torch.tensor([[0, 1] + 8 * [0]] * 2),
        torch.tensor([[1, 2] + 8 * [0]] * 2),
        torch.tensor([[1, 3] + 8 * [0]] * 2),
    )
    sites = torch.randn(2, 5, 32, requires_grad=True)
    glob = torch.randn(2, 32, requires_grad=True)
    a, b, d, _ = net(graph, sites, glob)
    grad = torch.autograd.grad(a.sum(), sites, retain_graph=True)[0]
    assert not grad[..., ~net.prior].any()
    assert not grad[:, 3:].any()
    assert torch.autograd.grad(d.sum(), sites)[0][..., ~net.prior].abs().sum() > 0
    idx = torch.tensor([1, 0, 2, 4, 3])
    perm = GraphBatch(graph.atom[:, idx], graph.valid[:, idx], idx[graph.src], idx[graph.dst], graph.bond)
    new = sites.detach()[:, idx]
    new[:, 3:] = 500
    for u, v in zip((a, b, d), net(perm, new, glob)[:3], strict=True):
        torch.testing.assert_close(u, v)
