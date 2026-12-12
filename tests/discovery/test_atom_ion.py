from types import SimpleNamespace

import numpy as np
import torch

from casmi.inverse import atom_ion as m
from casmi.inverse import atom_quadrature as q
from scripts.discovery.atom_context_store import GraphBatch


def test_quadrature_equal_scans_and_empty():
    # Three physical peak rows, one scan twice as intense, equal exposure.
    args = (
        np.array([0, 2, 2, 3], np.int32),
        np.array([0, 2, 3, 4], np.int32),
        np.array([4.0, 8.0, 3.0, 1.0]),
        np.array([1.0, 1.0, 0.2, 0.1], np.float32),
        np.full(3, 10.0),
        np.ones(3, dtype=np.int32),
    )
    out = q.addresses(*args, views=4, points=8)
    assert (out[1] == -1).all()
    assert (out[2, :, :, 0] == 3).all()
    for row in out[0]:
        np.testing.assert_array_equal(np.bincount(row[:, 0]), [2, 2, 4])
    assert (q.addresses(np.array([0, 0]), *args[1:]) == -1).all()


def _graph():
    n = 6
    atom = torch.zeros(n, 4, 9, dtype=torch.int32)
    atom[:, :, 0] = torch.arange(n)[:, None] + torch.arange(4)[None, :]
    valid = torch.tensor([[True, True, True, False]] * n)
    valid[-1] = False
    edges = torch.zeros(n, 8, dtype=torch.int32)
    u, v, b = edges.clone(), edges.clone(), edges.clone()
    u[:-1, :2] = torch.tensor([0, 1])
    v[:-1, :2] = torch.tensor([1, 2])
    b[:-1, :2] = torch.tensor([1, 4])
    return GraphBatch(atom, valid, u, v, b)


def test_renumbering_and_learning():
    net = m.AtomIon(d=64, graph_layers=2, scan_layers=1)
    g = _graph()
    z = net.molecules(g)
    # Exchange vertices 0,2 and reverse every edge.
    order = torch.tensor([2, 1, 0, 3])
    perm = net.molecules(GraphBatch(g.atom[:, order], g.valid[:, order], order[g.dst], order[g.src], g.bond))
    x = SimpleNamespace(
        mz=torch.tensor([88.0, 99.0, 131.0, 43.0]),
        pmz=torch.tensor([128.0, 132.0]),
        intensity=torch.tensor([0.1, 1.0, 0.01, 0.5]),
        adduct=torch.tensor([0, 1]),
        charge=torch.tensor([1, -1]),
        ce=torch.tensor([[float("nan"), 0.0], [10.0, 20.0]]),
    )
    peaks = q.select(x, torch.tensor([[[0, 0], [1, 0]], [[2, 1], [3, 1]]]))
    s = net.measurements(peaks)
    scores = net.scores(z, s)
    repeated = m.Spectra(*(x.repeat_interleave(3, dim=0) for x in s))
    singles = net.scores(z, repeated)
    torch.testing.assert_close(tuple(x.reshape(2, 3) for x in singles), scores, atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(net.scores(perm, s), scores, atol=2e-5, rtol=1e-5)
    valid = g.valid.any(1).view(2, 3)
    loss = m.objectives(
        net,
        z,
        s,
        scores,
        valid,
        torch.ones(2, dtype=torch.bool),
        torch.tensor([[1, 2], [3, 51111]]),
        torch.ones(2, 2),
    )
    loss.sum().backward()
    assert torch.isfinite(loss).all()
    for p in net.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
