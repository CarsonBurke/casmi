"""Direction, chemical labels, paired geometry, real propagator gradients and erasure."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.utils._triton
from test_inverse_path_reader import fixture
from test_inverse_trajectory_site_inputs import example

from casmi.inverse import trajectory_site as model
from casmi.inverse import trajectory_site_inputs, trajectory_site_pack, yield_reader


def graph_oracle(edges, slots, n):
    # Per-row neighbors that can pass a signal to this directed bond.
    adj = torch.zeros(n, n)
    for j, (u, v) in enumerate(edges):
        for d, w in enumerate((u, v)):
            dest = slots[j] * 2 + d
            for k, (a, b) in enumerate(edges):
                if k != j and w in (a, b):
                    adj[dest, slots[k] * 2 + int(w == a)] = 1
    return adj


def test_tied_update_reaches_every_position_through_six_steps():
    edges = [(i, i + 1) for i in range(8)]
    n = 2 * len(edges)
    adj = graph_oracle(edges, range(len(edges)), n)
    index = torch.where(adj.any(1), adj.argmax(1), -1).int()[None]
    z = torch.randn(n, 32, requires_grad=True)
    net = model.Propagation()
    graph = model.Graph(z, index, None, None)
    y = net(graph, 6)
    grad = torch.autograd.grad(y[12].sum(), z)[0]
    active = grad.abs().sum(1) > 1e-8
    assert active.nonzero().flatten().tolist() == list(range(0, 13, 2))
    assert not torch.equal(net(graph, 2)[12], y[12])


def test_initial_and_erased_reader_are_exact():
    args = fixture()
    neighbors = torch.randn(1, 3, 16)
    graph = model.Graph(
        torch.randn(16, 32),
        torch.roll(torch.arange(16, dtype=torch.int32), 2)[None],
        torch.randn(4, 16),
        None,
    )
    model1 = model.Reader("geodesic")
    reference = yield_reader.Reader("repeat")
    reference.load_state_dict({k: v for k, v in model1.state_dict().items() if k in reference.state_dict()})
    expected = reference(*args, neighbors)
    assert torch.equal(model1(*args, neighbors, graph), expected)
    for head in (model1.directed, model1.arc, model1.segment):
        torch.nn.init.normal_(head.weight, std=0.1)
    erased = model1(*args, neighbors, graph, depth=None, segments=False)
    learned = model1(*args, neighbors, graph)
    assert torch.equal(erased, expected)
    assert not torch.equal(learned, expected)
    learned.sum().backward()
    assert all(torch.isfinite(p.grad).all() and p.grad.count_nonzero() > 0 for p in model1.graph.parameters())


@pytest.mark.gpu
def test_ragged_directed_tape_and_adjoint():
    one, two, columns = example()
    inputs = trajectory_site_inputs.block(one, two, columns, [1])
    draws = torch.tensor([[1, 0], [1, 0]], dtype=torch.int32, device="cuda")
    context = trajectory_site_pack.Store(
        torch.tensor([[0, 0, 0], [0, 7, 0]], dtype=torch.int32, device="cuda"),
        torch.from_numpy(inputs.words.view(np.int64)).cuda(),
        torch.from_numpy(inputs.span.view(np.int16)).cuda(),
        6,
        torch.from_numpy(one.cut_off).cuda(),
        torch.from_numpy(two.ring_off).cuda(),
        draws,
        np.array([[[0, 1]]], np.int32),
    )
    pair = SimpleNamespace(
        candidate=torch.tensor([0, 2, 0, 0], dtype=torch.int32, device="cuda"),
        link=torch.tensor([[0, 3], [6, 9], [16, 19], [0, 0]], dtype=torch.int32, device="cuda"),
        hit_live=torch.arange(4, device="cuda") < 3,
        hit=torch.zeros((4, 8), dtype=torch.uint8, device="cuda"),
    )
    with torch.cuda.stream(torch.cuda.Stream()):
        ctx = context.batch(draws, 8, 7, pair)
        x = torch.randn(len(ctx.chemistry), 16, device="cuda", requires_grad=True)
        vector = torch.randn_like(x)

        def update():
            layout = context.batch(draws, 8, 7, pair)
            z = model.aggregate(x, layout.incoming)
            return layout, z, torch.autograd.grad(z, x, vector)[0]

        update()
        capture = torch.cuda.CUDAGraph()
        with torch.cuda.graph(capture, stream=torch.cuda.current_stream()):
            g, got, dgot = update()
        capture.replay()
        assert not g.error.item()
        edges = [(5, 3), (1, 0), (6, 4), (2, 1), (2, 3), (3, 4), (4, 1)]
        n = len(g.chemistry)
        left = [0, 1, 2, 8, 9, 15, 16]
        right = [3, 4, 5, 10, 11, 17, 18]
        a = graph_oracle(edges, left, n) + graph_oracle(edges, right, n)
        expected = a / a.sum(1, keepdim=True).clamp_min(1).sqrt()
        torch.testing.assert_close(got.cpu(), expected @ x.cpu(), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(dgot.cpu(), expected.T @ vector.cpu(), rtol=1e-5, atol=1e-6)
        assert not g.span[2:].count_nonzero()
        assert torch.equal(g.span[0], g.span[1])
        assert g.span[0, 4] == 1 and g.span[0, 13] == 1 and g.span[0, 7] == 1
        assert g.chemistry[0, 1] == 1 and g.chemistry[3, 2] == 1
        assert g.chemistry[16, 29] == 1 and g.chemistry[16, 31] == 1
        assert g.chemistry[18, 30] == 1 and g.chemistry[0, 30] == 0
        draws[1] = 0
        pair.hit_live[1] = False
        capture.replay()
        assert not g.error.item() and not g.span[1].count_nonzero()
        assert not g.chemistry[6:12].count_nonzero()
