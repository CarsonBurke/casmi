"""Compare both pair measures and their adjoints with explicit enumeration."""

import pytest
import torch
from test_inverse_observable_products import _args

from casmi.inverse import conditional_cleavage, trajectory_site
from casmi.inverse import cooperative_cleavage as model


def test_partition_and_gradients_for_multiple_and_singleton_groups():
    group = torch.tensor([0, 0, 1, 2, 2, 2, 3, 3], dtype=torch.int32)
    candidate = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2], dtype=torch.int32)
    u, v = (torch.rand(8, 8, requires_grad=True) for _ in range(2))
    full = model.opportunity(u, v, group, 4, candidate, 4)
    pairs = (
        (group[:, None] == group[None, :]) & (torch.arange(8)[:, None] < torch.arange(8)[None])
    ).nonzero()
    left, right = pairs.unbind(1)
    expected = (u[left] * v[right] + v[left] * u[right]).sum(1)
    enumerated = torch.zeros(4).index_add(0, candidate[left], expected)
    torch.testing.assert_close(full, enumerated)
    torch.testing.assert_close(
        torch.autograd.grad(full.sum(), (u, v), retain_graph=True),
        torch.autograd.grad(enumerated.sum(), (u, v)),
    )
    links = 2 * pairs + torch.randint(0, 2, pairs.shape)
    terms = model.observed(u, v, links)
    torch.testing.assert_close(2 * terms, expected)
    torch.testing.assert_close(terms, model.observed(u, v, links.flip(1)))
    assert not full[3]


def test_roles_permit_crossed_preferences_without_reordering_edge_sides():
    left = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    right = left.flip(1)
    links = torch.tensor([[0, 2], [0, 4], [4, 6], [2, 6]])
    assert model.observed(left, right, links).tolist() == [1.0, 0.0, 1.0, 0.0]
    rates = torch.rand(6)
    states = torch.randn(12, 16)
    net = model.Roles()
    u, v = net(states, rates)
    assert torch.allclose(model.observed(u, v, links), (rates[links // 2]).prod(-1))
    torch.testing.assert_close((u, v), net(states[torch.arange(12) ^ 1], rates))
    model.observed(u, v, links).sum().backward()
    assert net.next.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("arm", model.ARMS)
def test_joint_signal_at_initialization_and_after_learning(arm):
    one, peaks, env, two, neighbors, counts = _args()
    n = 2 * (len(one[0].cut) + len(two.batch.ring))
    graph = trajectory_site.Graph(
        torch.randn(n, 32),
        torch.full((2, n), -1, dtype=torch.int32),
        torch.randn(len(two.marks), 16),
        torch.zeros((), dtype=torch.bool),
    )
    args = (
        one,
        peaks,
        env,
        two,
        neighbors,
        torch.randn(1, 2, 48).bfloat16(),
        torch.randint(0, 256, (7, 2, 32), dtype=torch.uint8),
        torch.ones(1),
        counts.primary,
    )
    net = model.Reader(arm)
    parent = conditional_cleavage.Reader("factor")
    parent.load_state_dict({k: net.state_dict()[k] for k in parent.state_dict()})
    expected = parent(*args)
    value = net(*args, graph)
    torch.testing.assert_close(net(*args, graph, mode="independent"), expected)
    if arm != "like":
        torch.testing.assert_close(value, expected)
    assert torch.isfinite(value).all() and not value[0, 1:].any()
    value.sum().backward()
    for layer in (net.directed, net.segment):
        assert torch.isfinite(layer.weight.grad).all() and layer.weight.grad.abs().sum() > 0
    if net.roles is not None:
        layer = net.roles.first if arm == "like" else net.roles.next
        assert layer.weight.grad.abs().sum() > 0
        with torch.no_grad():
            layer.weight.normal_()
            assert not torch.equal(net(*args, graph), net(*args, graph, mode="independent"))


def test_registry_matches_the_physical_interventions():
    from scripts.discovery import cooperative_cleavage_issue, event_grade

    event_grade.declaration(cooperative_cleavage_issue)
    for role in ("receiver", "historical"):
        receipt = cooperative_cleavage_issue.binding("fit", role)
        assert receipt["upstream"]["role"] == role
        assert {"chemistry", "scan_context", "moments", "primary"} <= receipt["upstream"].keys()
