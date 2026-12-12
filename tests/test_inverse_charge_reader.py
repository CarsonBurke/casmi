"""Full path differentiation, transport conditioning and mass controls."""

import numpy as np
import pytest
import torch
from test_inverse_charge_tree import words
from test_inverse_observable_products import _args

from casmi.inverse import charge_flux, charge_reader, charge_tree, conditional_innovation, trajectory_site


def measurement():
    one, peaks, env, two, neighbors, counts = _args()
    # Endpoint, ring and padding occupy disjoint global address ranges.
    pairs = np.array([[5, 1], [6, 5], [7, 4], [0, 1], [1, 2], [2, 3], [3, 4], [4, 0]])
    records, n = charge_tree.drawing(words(pairs))
    assert n == 8
    table = torch.tensor([[0, 8, 0, 3, 5, 0], [0] * 6, [0] * 6], dtype=torch.int32)
    sizes = table[:, 3:].t().contiguous()
    start = sizes.cumsum(1, dtype=torch.int32) - sizes
    c, r = len(one[0].cut), len(two.batch.ring)
    incoming = torch.full((2, 2 * (c + r)), -1, dtype=torch.int32)
    src = pairs.ravel()
    positions = np.r_[np.arange(6), np.arange(2 * c, 2 * c + 10)]
    for j, edge in enumerate(positions):
        other = positions[(src == src[j]) & (positions != edge)]
        incoming[: len(other), edge] = torch.from_numpy(other ^ 1).int()
    tape = charge_flux.Tape(
        torch.from_numpy(records.view(np.int32)),
        table,
        start,
        two.batch.whole,
        incoming,
        c,
        r,
        torch.zeros((), dtype=torch.int32),
    )
    graph = trajectory_site.Graph(
        torch.randn(2 * (c + r), 32), incoming, torch.randn(len(two.marks), 16), torch.tensor(False)
    )
    one[1][:, :, 20] = 0.5
    one[1][:3, 0, 20] = torch.tensor([0.25, 0.125, 0.125])
    one[1][:3, 1, 20] = 1 - one[1][:3, 0, 20]
    two.inventory[:, 0, 4] = 0.5
    return (
        one,
        peaks,
        env,
        two,
        neighbors,
        torch.randn(1, 2, 48).bfloat16(),
        torch.randint(0, 256, (7, 2, 32), dtype=torch.uint8),
        torch.ones(1),
        counts.primary,
        graph,
        tape,
    )


def test_transport_ignores_power_and_count():
    marks = torch.randn(41, 32)
    given = charge_reader.transport(marks)
    marks[:, 4:13] = -999
    marks[:, 17] = 0
    marks[:, 24:] = 0
    assert torch.equal(given, charge_reader.transport(marks))


def test_event_fields_recover_bf16_fractions_and_complements():
    m, n = torch.triu_indices(128, 128, 1)
    m, n = (m + 1).float(), (n + 1).float()
    binding = torch.randn(len(n), 4)
    p = torch.rand_like(binding)
    delta = p - (m / n).unsqueeze(1)
    normal = charge_reader.enrichment(delta, binding, (m / n).bfloat16(), n)
    reverse = charge_reader.enrichment(-delta, binding, (1 - m / n).bfloat16(), n)
    torch.testing.assert_close(normal, torch.roll(reverse, 4, 1))
    a, b = normal.exp().chunk(2, dim=1)
    torch.testing.assert_close(a * m[:, None] + b * (n - m)[:, None], n[:, None].expand_as(a))
    assert not charge_reader.enrichment(delta * 0, binding, (m / n).bfloat16(), n).any()


@pytest.mark.parametrize("arm", charge_reader.ARMS)
def test_end_to_end_preserves_scalar_and_learns_from_both_products(arm):
    args = measurement()
    net = charge_reader.Reader(arm)
    control = conditional_innovation.Reader("scalar")
    control.load_state_dict({k: net.state_dict()[k] for k in control.state_dict()})
    base = control(*args[:-1])
    assert torch.equal(net(*args), base)
    assert torch.equal(net(*args, mode="uniform"), base)
    with torch.no_grad():
        for layer in (net.boundary, net.ring_boundary):
            layer.weight.normal_(std=0.1)
        if arm == "flux":
            net.occupation.response.weight.normal_(std=0.1)
    value = net(*args)
    value.sum().backward()
    assert torch.equal(net(*args, mode="uniform"), base)
    assert torch.isfinite(value).all() and not torch.equal(value, net(*args, mode="displaced"))
    active = [net.site_logit, net.boundary, net.ring_boundary]
    if arm == "flux":
        active.extend((net.occupation.binding, net.occupation.response))
        assert not torch.equal(value, net(*args, mode="unbound"))
    for layer in active:
        grad = layer.weight.grad
        assert grad is not None and torch.isfinite(grad).all() and grad.count_nonzero() > 0
    assert not value[0, 1:].any()
