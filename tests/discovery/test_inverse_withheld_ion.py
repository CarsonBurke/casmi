import pytest
import torch
from test_inverse_path_reader import fixture

from casmi.inverse import posterior_award, yield_reader
from casmi.inverse import withheld_ion as model
from scripts.discovery import withheld_ion_fit as trainer


def test_multiple_origins_cannot_confirm_their_own_peak():
    # Four possible routes of one measured peak. Every pair touches
    # either the queried bond or its complement.
    u = torch.randn(4, 8, requires_grad=True)
    x = torch.randn(1, 8, requires_grad=True)
    w = torch.rand(4, requires_grad=True)
    side = torch.tensor([0, 1], dtype=torch.int32)
    link = torch.tensor([[0, 2], [3, 1]], dtype=torch.int32)
    m = model.collect(u, x, w)
    r = model.route(m[:2], m[2:], side, link, 4)
    q = model.interactions(r, link, x)
    torch.testing.assert_close(q, torch.zeros_like(q), atol=2e-6, rtol=0)
    for grad in torch.autograd.grad(q.sum(), (u, x, w)):
        torch.testing.assert_close(grad, torch.zeros_like(grad), atol=2e-6, rtol=0)


def test_compare_each_sparse_path_against_all_alternatives():
    count = 7
    u = torch.randn(count, 8, requires_grad=True)
    pos = torch.randn(4, 8, requires_grad=True)
    x = pos[torch.tensor([2, 1, 2, 0, 0, 3, 3])]
    w = torch.rand(count, requires_grad=True)
    side = torch.tensor([0, 1, 3], dtype=torch.int32)
    link = torch.tensor([[0, 2], [3, 1], [3, 4], [2, 1]], dtype=torch.int32)
    m = model.collect(u, x, w)
    z = model.route(m[:3], m[3:], side, link, 6)
    result = torch.cat((model.interactions(z, side, x[:3]), model.interactions(z, link, x[3:])))
    sites = [[0], [1], [3], [0, 2], [3, 1], [3, 4], [2, 1]]
    expected = []
    for k, recipient in enumerate(sites):
        groups = []
        for reverse in (0, 1):
            val = sum(
                w[j] * u[j] * (x[j] - x[k])
                for a in recipient
                for j, v in enumerate(sites)
                if a ^ reverse in v
            )
            groups.append(val)
        expected.append(torch.cat(groups))
    exact = torch.stack(expected)
    torch.testing.assert_close(result, exact)
    ratio = torch.randn_like(result)
    g1 = torch.autograd.grad((result * ratio).sum(), (u, pos, w), retain_graph=True)
    g2 = torch.autograd.grad((exact * ratio).sum(), (u, pos, w))
    torch.testing.assert_close(g1, g2)


@pytest.mark.parametrize("arm", model.ARMS)
def test_physical_identity_and_match_after_ablating_update(arm):
    physical = fixture()
    args = (*physical, yield_reader.cache(physical[1]))
    net = model.Reader(arm)
    control = yield_reader.Reader("repeat")
    control.load_state_dict({k: v for k, v in net.state_dict().items() if k in control.state_dict()})
    baseline = control(*args)
    torch.testing.assert_close(net(*args), baseline)
    with torch.no_grad():
        for x in (net.primary_exchange, net.secondary_exchange):
            x.direction.weight.normal_()
    score, erased = net(*args, controls=True)
    torch.testing.assert_close(erased, baseline)
    assert not torch.allclose(score, erased)
    score.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


def test_peak_identity_across_width():
    key = torch.arange(36, dtype=torch.int32)
    pid = model.peak_id(key, 3, 4)
    assert pid.tolist() == sum(([3 * j + i for _ in range(4) for i in range(3)] for j in range(3)), [])


@pytest.mark.parametrize("arm", model.ARMS)
def test_conditional_award_and_censoring(arm):
    x = torch.tensor(
        [[0.2, 0.1, -torch.inf], [1.0, -0.1, 0.7], [0.1, -torch.inf, -torch.inf]], requires_grad=True
    )
    target = torch.tensor([1, 3, 0])
    active = torch.tensor([True, True, False])
    loss, nll, hits, reached = trainer.objective(x, target, active, arm)
    assert hits.item() == 0 and reached.item() == 1
    expected = -x[0, :2].log_softmax(0)[1]
    torch.testing.assert_close(nll, expected)
    if arm in trainer.SMOOTHING:
        expected = posterior_award.posterior_loss(x[:1, :2], target[:1], tau=trainer.SMOOTHING[arm])[0]
    torch.testing.assert_close(expected, loss)
    loss.backward()
    assert torch.isfinite(x.grad).all() and not x.grad[1:].any() and x.grad[0, 2] == 0
