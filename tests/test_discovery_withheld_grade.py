"""Independent quadratic and constrained-action checks of the released objectives."""

import pytest
import torch
from torch.nn import functional as F

from casmi.inverse import withheld_ion as model
from scripts.discovery import withheld_ion_fit as trainer


def sample():
    torch.manual_seed(4389)

    def events(codes, width):
        key = torch.tensor(codes, dtype=torch.int32)
        n = len(key)
        return model.Events(
            key,
            torch.rand(n, requires_grad=True),
            torch.randn(n, width, requires_grad=True),
            torch.randn(n, requires_grad=True),
        )

    # Two bags with two drawings each and three physical observations.
    # Multiple explanations of one peak, and two assignments sharing both cuts.
    primary = events([0, 0, 1, 3, 4, 6, 7, 9, 10], 32)
    secondary = events([0, 1, 1, 2, 3, 5, 6, 8, 9, 11], 16)
    side = torch.tensor([0, 1, 0, 4, 5, 8, 9, 12, 15], dtype=torch.int32)
    link = torch.tensor(
        [[0, 2], [0, 2], [1, 3], [0, 3], [4, 6], [5, 7], [8, 11], [9, 10], [12, 14], [13, 15]],
        dtype=torch.int32,
    )
    x = torch.randn(6, model.WIDTH, requires_grad=True)
    return 2, 2, 3, primary, secondary, side, link, 16, x


def dense(reader, batch, width, n, p, s, side, link, _, context):
    keys = torch.cat((p.key, s.key)).tolist()
    indicators = F.one_hot(torch.tensor(keys), batch * width * n).float()
    scale = torch.cat((p.scale, s.scale))
    z = torch.cat((p.logit, s.logit))
    mass = scale * (5 * (z / 5).tanh()).exp()
    prior = indicators.T @ mass
    # Sum competition explicitly among all K1 and K2 routes at the same observation.
    posterior = mass / (1 + (indicators @ indicators.T) @ mass)
    pos = torch.stack([context[k // (n * width) * n + k % n] for k in keys])
    direction = torch.cat(
        (reader.primary_exchange.direction(p.state), reader.secondary_exchange.direction(s.state))
    ).tanh()
    sender, gate = direction.split((8, 16), 1)
    sources = [[i] for i in side.tolist()] + link.tolist()
    shifts = []
    for i, recipient in enumerate(sources):
        by_group = []
        for group in range(2):
            coeff = []
            for j, origin in enumerate(sources):
                if keys[i] == keys[j] or keys[i] // n != keys[j] // n:
                    coeff.append(0)
                elif reader.shared:
                    coeff.append(int((len(origin) == 2) == group))
                else:
                    coeff.append(sum((a ^ group) in origin for a in recipient))
            w = torch.tensor(coeff) * posterior
            by_group.append((w[:, None] * sender * (pos - pos[i])).sum(0))
        shifts.append(torch.dot(torch.cat(by_group).asinh(), gate[i]))
    return indicators.T @ (scale * (5 * ((z + torch.stack(shifts)) / 5).tanh()).exp()), prior


@pytest.mark.parametrize("arm", ["topology", "global_pool"])
def test_common_competition_and_gradient_against_dense_oracle(arm):
    args = sample()
    reader = model.Reader(arm)
    params = [*args[3][1:], *args[4][1:], args[-1]]
    for net in (reader.primary_exchange, reader.secondary_exchange):
        params.extend(net.parameters())
        with torch.no_grad():
            net.direction.weight.normal_(std=0.25)
    actual = torch.stack(reader.transfer(*args))
    expected = torch.stack(dense(reader, *args))
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    direction = torch.randn_like(actual)
    gradients = [torch.autograd.grad((v * direction).sum(), params) for v in (actual, expected)]
    for x, y in zip(*gradients, strict=True):
        torch.testing.assert_close(x, y, rtol=5e-5, atol=2e-5)


def test_startup_only_receiver_gates_get_signal():
    args = sample()
    reader = model.Reader("topology")
    score, prior = reader.transfer(*args)
    torch.testing.assert_close(score, prior)
    score.sum().backward()
    for net in (reader.primary_exchange, reader.secondary_exchange):
        grad = net.direction.weight.grad
        assert not grad[:8].any() and grad[8:].abs().sum() > 0
    assert not args[-1].grad.any()


def action_gradient(logits, target, tau):
    """Explicit dense projection and derivative on a strict active face."""
    prob = logits.softmax(-1)
    d = torch.arange(1, 26, dtype=prob.dtype)
    gap = d.reciprocal() - F.pad(d[1:].reciprocal(), (0, 1))
    low = torch.full_like(d, -tau)
    high = torch.ones_like(low)
    for _ in range(62):
        mid = (low + high) / 2
        mass = ((prob[None, :] - mid[:, None]) / tau).clamp(0, 1).sum(1)
        low, high = torch.where(mass > d, mid, low), torch.where(mass > d, high, mid)
    action = ((prob[None, :] - mid[:, None]) / tau).clamp(0, 1)
    local = (action > 1e-10) & (action < 1 - 1e-10)
    truth = (torch.arange(len(prob)) == target).double()
    raw = (action - truth / tau) * local
    projected = (raw - raw.sum(1, keepdim=True) / local.sum(1, keepdim=True).clamp_min(1)) * local
    penalty = gap @ projected
    gradient = prob - truth + prob * (penalty - torch.dot(prob, penalty))
    value = -prob[target].log() + 1 + gap @ (0.5 * tau * action.square().sum(1) - action[:, target])
    return value, gradient


@pytest.mark.parametrize("arm", ["sharp", "smooth"])
def test_censored_posterior_action_gradients_on_realistic_width(arm):
    torch.manual_seed(8343)
    logits = torch.randn(4, 128, dtype=torch.float64) * 2.4
    logits[:, 1::5] = -torch.inf
    target = torch.tensor([3, 0, 128, 5])
    on = torch.tensor([True, True, True, False])
    loss = trainer.objective(logits.requires_grad_(), target, on, arm)[0]
    loss.backward()
    values = []
    for i in (0, 1):
        use = logits[i].isfinite()
        rank = use[: target[i]].sum()
        v, g = action_gradient(logits[i, use].detach(), rank, trainer.SMOOTHING[arm])
        values.append(v)
        torch.testing.assert_close(logits.grad[i, use], g, atol=1e-10, rtol=1e-9)
    torch.testing.assert_close(loss, sum(values), atol=1e-10, rtol=1e-9)
    assert not logits.grad[2:].any() and not logits.grad[:, 1::5].any()
