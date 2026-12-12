import torch

from casmi.inverse.atom_links import adjacency
from scripts.discovery.atom_context_store import GraphBatch


def test_sparse_bond_pullback():
    g = GraphBatch(
        torch.empty(0),
        torch.ones(1, 3, dtype=torch.bool),
        torch.tensor([[0, 2, 0, 0, 0, 0]]),
        torch.tensor([[1, 1, 0, 0, 0, 0]]),
        torch.tensor([[4, 16, 0, 0, 0, 0]]),
    )
    w = torch.arange(17 * 2, dtype=torch.float32).view(17, 2).requires_grad_()
    a = adjacency(g, w, torch.float32)
    assert a[0, 0].tolist() == [[0, 8, 0], [8, 0, 32], [0, 32, 0]]
    grad = torch.arange(a.numel(), dtype=a.dtype).view_as(a)
    a.backward(grad)
    assert w.grad[4].tolist() == [4, 22] and w.grad[16].tolist() == [12, 30]
    assert w.grad[0].tolist() == [0, 0]
