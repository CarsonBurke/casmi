"""Compare the chemistry audit against the native implementation and exact adjoints."""

import numpy as np
import torch
from test_inverse_trajectory_site import graph_oracle
from test_inverse_trajectory_site_inputs import example

from casmi.inverse import trajectory_site, trajectory_site_inputs
from scripts.discovery import trajectory_site_memory as audit


def test_unpack_and_tied_physics():
    one, two, columns = example()
    z = trajectory_site_inputs.block(one, two, columns, [1])
    adj = audit.incoming(z.words, z.offset * 2, z.degree)
    edges = [(5, 3), (1, 0), (6, 4), (2, 1), (2, 3), (3, 4), (4, 1)]
    expected = graph_oracle(edges, range(7), 14)
    rows, cols = np.nonzero(adj >= 0)
    actual = torch.zeros_like(expected)
    actual[cols, adj[rows, cols]] = 1
    assert torch.equal(actual, expected)
    x = audit.decode(z.words[:, 0])
    assert x[0, 1] == 1 and x[3, 2] == 1 and x[6, 29] == 1 and x[8, 30] == 1
    net = trajectory_site.Propagation()
    graph = trajectory_site.Graph(x, torch.from_numpy(adj), None, None)
    for a, b in zip(net(graph, snapshots=True), audit.graph_states(net, x, adj, False), strict=True):
        torch.testing.assert_close(a, b)


def test_covariance_matches_tree_derivative():
    # Three paths meet at the final directed edge. No returning walk.
    edges = [(0, 3), (1, 3), (2, 3), (3, 4), (4, 5)]
    mask = graph_oracle(edges, range(5), 10)
    index = torch.full((3, len(mask)), -1, dtype=torch.int32)
    for i, r in enumerate(mask):
        active = r.nonzero().flatten()
        index[: len(active), i] = active.int()
    x = torch.randn(10, 3, requires_grad=True)
    w = torch.randn(3, 3) * 0.4
    v = torch.randn(2, 3) * 0.5
    hidden = [x]
    for _ in range(2):
        h = trajectory_site.reduce_reference(hidden[-1], index)
        hidden.append(torch.tanh(h @ w.T))
    out = v @ hidden[-1][8]
    sq = sum(torch.autograd.grad(y, x, retain_graph=True)[0].square().sum().item() for y in out)
    start = np.zeros((len(index[0]), 3, 3), np.float32)
    start[8] = (v.T @ v).numpy()
    result = audit.covariance([y.detach().numpy() for y in hidden], w.numpy(), index.numpy(), start)
    np.testing.assert_allclose(result[-1, 0], sq, rtol=1e-5)
    np.testing.assert_allclose(result[-1, 1], (v**2).sum().item(), rtol=1e-5)


def test_exact_partition_keeps_dual_endpoints():
    chain = np.arange(16, dtype=np.int32)
    adj = chain - 2
    adj[1::2] = chain[1::2] + 2
    adj[adj >= len(adj)] = -1
    adj = np.maximum(adj, -1)
    x = np.zeros(len(chain), dtype=np.uint32)
    x[0] = 1
    together = np.vstack((chain, chain + 16))
    both = np.r_[adj, np.where(adj >= 0, adj + 16, -1)]
    result = audit.separation(np.r_[x, 0 * x], both[None], together)
    assert np.array_equal(result, chain // 2)
