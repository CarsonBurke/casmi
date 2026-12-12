"""Independent path enumeration, state integration and physical marginal identities."""

import itertools

import pytest
import torch
from test_inverse_observable_products import _args

from casmi.inverse import concerted_fragmentation as model
from casmi.inverse import concerted_marginal as cp
from casmi.inverse import trajectory_site


def test_enumerate_state_and_bernoulli_decisions_and_check_all_adjoints():
    s = torch.rand((2, 3, 4, 8), dtype=torch.float64, requires_grad=True)
    a = torch.rand((2, 3, 8), dtype=torch.float64, requires_grad=True)
    w = torch.rand((2, 4), dtype=torch.float64, requires_grad=True)
    actual = cp.evidence(s, a, w)
    hazard = (s + 1).mean(3) / (a + 1).mean(2, keepdim=True)
    base = (hazard.log() * w[:, None]).sum(2)
    joint = 0
    for chosen in itertools.product([False, True], repeat=s.shape[2]):
        which = torch.tensor(chosen)
        event = torch.where(which, w / 2, 1 - w / 2).prod(1)
        signal = (1 + s[:, :, which]).prod(2) / (1 + a).pow(sum(chosen))
        joint = joint + event[:, None] * (((1 + a) * signal).sum(2) / (1 + a).sum(2)) / hazard[
            :, :, which
        ].prod(2)
    expected = base + joint.log()
    torch.testing.assert_close(actual, expected)
    gradient = torch.randn_like(expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, (s, a, w), gradient), torch.autograd.grad(expected, (s, a, w), gradient)
    )


def test_exact_one_ion_and_uninformative_limits():
    s = torch.rand(2, 3, 5, 8, dtype=torch.float64)
    a = torch.rand(2, 3, 8, dtype=torch.float64)
    w = 2 * torch.rand(2, 5, dtype=torch.float64)
    for x, y, z in (
        (s, a, torch.zeros_like(w)),
        (s, a, w * torch.tensor([0, 0, 1, 0, 0])),
        (s[..., :1].expand_as(s), a[..., :1].expand_as(a), w),
    ):
        independent, joint = cp.reference(x, y, z)
        torch.testing.assert_close(joint, torch.zeros_like(joint))
        torch.testing.assert_close(cp.evidence(x, y, z), independent)
    torch.testing.assert_close(cp.evidence(s, a, w), cp.evidence(s.flip((2, 3)), a.flip((2,)), w.flip((1,))))
    with pytest.raises(ValueError):
        cp.evidence(s, a[:, 1:], w)


def test_equal_site_marginals_can_support_both_directions():
    x = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    s = torch.stack((torch.stack((x, x)), torch.stack((x, 1 - x))))[None]
    base, change = cp.reference(s, torch.zeros(1, 2, 8), torch.ones(1, 2))
    assert base[0, 0] == base[0, 1]
    assert change[0, 0] > 0 > change[0, 1]


def test_opportunity_by_explicit_routes_and_gradients():
    role = torch.rand(7, 8, requires_grad=True)
    state = torch.rand(7, 8, requires_grad=True)
    group = torch.tensor([0, 0, 0, 1, 2, 2, 3], dtype=torch.int32)
    candidate = torch.tensor([0, 0, 0, 1, 1, 1, 2], dtype=torch.int32)
    total = model.opportunity(8 * role, role, state, group, 4, candidate, 4)
    i, j = ((group[:, None] == group[None]) & ~torch.eye(len(role), dtype=torch.bool)).nonzero().unbind(1)
    pair = 8 * (role[i] * role[j]).sum(-1, keepdim=True)
    direct = torch.zeros_like(total).index_add(0, candidate[i], pair * (state[i] + state[j]) / 2)
    torch.testing.assert_close(total, direct)
    delta = torch.randn_like(total)
    torch.testing.assert_close(
        torch.autograd.grad(total, (role, state), delta), torch.autograd.grad(direct, (role, state), delta)
    )


@pytest.mark.parametrize("arm", model.ARMS)
def test_marginal_chemistry_matched_after_learning(arm):
    primary, peaks, env, second, neighbors, counts = _args()
    n = 2 * (len(primary[0].cut) + len(second.batch.ring))
    graph = trajectory_site.Graph(
        torch.randn(n, 32),
        torch.full((2, n), -1, dtype=torch.int32),
        torch.randn(len(second.marks), 16),
        torch.zeros((), dtype=torch.bool),
    )
    args = (
        primary,
        peaks,
        env,
        second,
        neighbors,
        torch.randn(1, 2, 48).bfloat16(),
        torch.randint(0, 256, (7, 2, 32), dtype=torch.uint8),
        torch.ones(1),
        counts.primary,
        graph,
    )
    net = model.Reader(arm)
    with torch.no_grad():
        net.directed.weight.normal_(std=0.2)
        net.arc.weight.normal_(std=0.2)
        net.segment.weight.normal_(std=0.2)
    u, v = net.transform(primary, second, graph, "aligned")
    old_s, old_a = net.joint_rates(u, peaks, env, v)
    s, a = net.decompose(u, peaks, env, v)
    torch.testing.assert_close(s.mean(-1).flatten(), old_s)
    torch.testing.assert_close(a.mean(-1), old_a)
    weight = net.reliability(peaks, (neighbors, net.encode(args[5].float())))
    _, change = cp.reference(s, a, weight)
    price = net(*args)
    erased = net(*args, mode="erased")
    torch.testing.assert_close(price - erased, change)
    assert torch.isfinite(price).all() and not price[0, 1:].any()
    price.sum().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters() if p is not net.overlap
    )
    assert net.edge.weight.grad.norm() > 0 and net.site.weight.grad.norm() > 0
