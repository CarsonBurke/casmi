"""Synthetic controls for reference updates, channel comparison and gradient isolation."""

from itertools import product

import pytest
import torch

from casmi.rival import RivalPosterior, objective
from casmi.rival_v2 import RivalPosteriorV2


@pytest.fixture
def cases():
    rng = torch.Generator().manual_seed(18)
    x = torch.rand(4, 6, 16, generator=rng)
    x[..., :5] *= -3
    x[..., 7] = torch.log1p(x[..., 7] * 40)
    gen = torch.tensor([[0, 0, 1, 1, 0, 1], [1] * 6, [0] * 6, [1, 1, 1, 0, 0, 0]], dtype=torch.bool)
    valid = torch.ones_like(gen)
    valid[:, -1] = False
    valid[1, 2:] = False
    x[gen] = x[gen] * torch.tensor([1] * 5 + [0] * 11)
    return x, gen, valid


def _loss(result):
    return objective(*result, torch.tensor([0, 1, 6, -100]), torch.tensor(True))


def _odds(result, mask):
    scores, _, outside = result
    return scores.masked_fill(~mask, -torch.inf).logsumexp(-1) - outside[:, 0]


def test_source_open_exact_reproduction_through_optimizer_step(cases):
    torch.manual_seed(146)
    control = RivalPosterior()
    torch.manual_seed(146)
    new = RivalPosteriorV2()
    for name, p in control.named_parameters():
        assert torch.equal(p, new.get_parameter(name))

    a = control(*cases, True, False, True, False)
    b = new(*cases, *torch.tensor([False, False, True, False]).unbind())
    for first, second in zip(a, b, strict=True):
        assert torch.equal(first, second)
    for model, output in ((control, a), (new, b)):
        _loss(output).backward()
        torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01).step()
    for name, p in control.named_parameters():
        assert torch.equal(p, new.get_parameter(name)), name
    assert all(
        p.grad is None or not p.grad.any()
        for name, p in new.named_parameters()
        if name not in control.state_dict()
    )


def test_continuous_signed_reference_supported_by_real_peak_matches():
    model = RivalPosteriorV2()
    u = torch.zeros(12, 3)
    u[:, :2] = torch.linspace(0, 1, 12)[:, None]
    assert (model.reference_score(u) == 0).all()
    u[:, 2] = torch.log1p(torch.tensor(8.0))
    for col in (0, 1):
        v = u.clone()
        v[:, col] = 0.5
        assert (model.reference_score(v).diff() > 0).all()
    measured = model.reference_score(u)
    assert measured[1] < 0 and measured[-2] > 0
    measured.sum().backward()
    assert torch.isfinite(model.log_strength.grad)
    assert torch.isfinite(model.penalty_logit.grad)


@pytest.mark.parametrize("signed", [True, False])
def test_late_update_uses_reference_once_on_both_source_and_conditional_odds(signed, cases):
    x, gen, valid = cases
    model = RivalPosteriorV2()
    z = x.clone()
    z[..., 5:8] = 0
    before = model(z, gen, valid, True, signed, True, True)
    after = model(x, gen, valid, True, signed, True, True)
    delta = after[1] - before[1]
    # Within a route, a change to log odds equals a difference of increments.
    for a, b in [(0, 1), (1, 4), (2, 3)]:
        observed = (after[0] - before[0])[0]
        torch.testing.assert_close(observed[a] - observed[b], delta[0, a] - delta[0, b])
    # The marginal update averages the likelihood ratio over the baseline
    # physical distribution within the route. Compare odds against outside.
    for source in (valid & gen, valid & ~gen):
        supported = source.any(-1)
        weights = before[1].masked_fill(~source, -torch.inf)[supported].softmax(-1)
        ratio = torch.exp(delta.masked_fill(~source, 0)[supported])
        expected = (weights * ratio).sum(-1)
        actual = torch.exp((_odds(after, source) - _odds(before, source))[supported])
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("signed", [True, False])
def test_every_arm_protects_evidence_and_source_marginals(signed, cases):
    x, gen, valid = cases
    model = RivalPosteriorV2()
    with torch.no_grad():
        model.comparison.calibrate[-1].weight.normal_(std=0.05)
    changed = x.clone()
    changed[..., 8:] = 0
    variants = []
    for contrast, late in product((False, True), repeat=2):
        flags = torch.tensor([contrast, signed, True, late]).unbind()
        a = model(x, gen, valid, *flags)
        b = model(changed, gen, valid, *flags)
        c = model(x, ~gen, valid, *flags)
        assert torch.equal(a[1], b[1]) and torch.equal(a[1], c[1])
        for source in (valid & gen, valid & ~gen):
            torch.testing.assert_close(_odds(a, source), _odds(b, source))
        variants.append(a[1])
        model.zero_grad(set_to_none=True)
        (a[0][valid].sum() + a[2].sum()).backward(retain_graph=True)
        for name, p in model.named_parameters():
            if name.startswith(("evidence.", "spectral.", "fragment_logit", "log_strength", "penalty_logit")):
                assert p.grad is None, name
        model.zero_grad(set_to_none=True)
        _loss(a).backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert all(torch.equal(variants[0], z) for z in variants[1:])


def test_channel_comparisons_ignore_order_and_padding(cases):
    x, gen, valid = cases
    model = RivalPosteriorV2()
    with torch.no_grad():
        model.comparison.calibrate[-1].weight.normal_(std=0.05)
    flags = (True, True, True, True)
    original = model(x, gen, valid, *flags)
    x[~valid] = 0
    alt = model(x.flip(1), gen.flip(1), valid.flip(1), *flags)
    for a, b in zip(original, alt, strict=True):
        torch.testing.assert_close(a, b.flip(1))
    disabled = model(x, gen, valid, False, True, True, True)
    assert not torch.allclose(original[0], disabled[0])
    assert not torch.allclose(original[2], disabled[2])


def test_static_switches_trace_under_bfloat16(cases):
    # Exercise fullgraph tracing on CPU fixtures without compiling kernels.
    model = RivalPosteriorV2()
    net = torch.compile(model, fullgraph=True, dynamic=False, backend="eager")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        scores = net(*cases, *torch.tensor([True, True, True, True]).unbind())
        loss = _loss(scores)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
