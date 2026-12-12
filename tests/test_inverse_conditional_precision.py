"""Verify both conditional probability levels including gradients and empty supports."""

import pytest
import torch
from test_inverse_observable_products import _args

from casmi.inverse import conditional_precision as cp
from casmi.inverse import scan_marks


def probabilities(x, mask):
    return x.masked_fill(~mask, -torch.inf).softmax(-1)


def fixture():
    groups = torch.tensor([[44, -1, 0, 44, 0, 17], [2, 2, -1, -1, 2, -1], [-1] * 6])
    g = cp.layout(groups)
    prior = torch.tensor(
        [[2.0, 0.0, 3.0, 0.0, -11.0, -200.0], [1.0, -1.0, 0.0, 0.0, -12.0, 0.0], [0.0] * 6],
        dtype=torch.double,
    )
    prior[~g.valid] = -torch.inf
    delta = torch.tensor(
        [[0.4, 0.0, 0.1, -3.0, 7.0, -180.0], [0.2, -0.5, 0.0, 0.0, 14.0, 0.0], [0.0] * 6], dtype=torch.double
    )
    within = torch.tensor([[0.1, 0.4, 1.3, 0.6, 2.0, 0.7], [0.3] * 6, [1.0] * 6], dtype=torch.double)
    power = cp.Powers(within, torch.tensor([[1.45], [0.15], [0.7]], dtype=torch.double))
    return g, prior, delta, power


def test_composed_odds_match_slow_formula_and_structure_terms_with_gradients():
    g, prior, delta, power = fixture()
    watched = tuple(t.requires_grad_() for t in (delta, *power))
    result = cp.posterior(g, prior, delta, power)
    assert torch.isfinite(result).all() and not result[~g.valid].any()
    terms = []
    for i, j in [(0, 3), (1, 0)]:
        labels = torch.unique(g.slot[i, g.valid[i]])
        masses = []
        for group in labels:
            members = g.slot[i] == group
            before = prior[i, members].logsumexp(0)
            after = (prior[i, members] + delta[i, members]).logsumexp(0)
            masses.append(before + power.formula[i, 0] * (after - before))
        truth = g.slot[i, j]
        address = labels == truth
        local = (prior[i] + power.within[i, truth] * delta[i]).masked_fill(g.slot[i] != truth, -torch.inf)
        terms.append(-torch.stack(masses).log_softmax(0)[address].sum() - local.log_softmax(0)[j])
    mask = g.valid[:2]
    estimate = -result[:2].masked_fill(~mask, -torch.inf).log_softmax(-1)[[0, 1], [3, 0]].sum()
    reference = sum(terms)
    torch.testing.assert_close(estimate, reference)
    for x, y in zip(
        torch.autograd.grad(estimate, watched), torch.autograd.grad(reference, watched), strict=True
    ):
        torch.testing.assert_close(x, y, atol=1e-10, rtol=1e-10)


def test_limits_exact_origin_and_padding():
    g, prior, delta, power = fixture()
    ones = cp.Powers(*(torch.ones_like(x) for x in power))
    zeros = cp.Powers(*(torch.zeros_like(x) for x in power))
    unit = cp.posterior(g, prior, delta, ones)
    assert torch.equal(unit[g.valid], (prior + delta)[g.valid])
    zero = cp.posterior(g, prior, delta, zeros)
    torch.testing.assert_close(probabilities(zero[:2], g.valid[:2]), prior[:2].softmax(-1))
    result = cp.posterior(g, prior, delta, power)
    shifted = cp.posterior(g, prior + 17, delta + 6, power)
    torch.testing.assert_close(shifted[g.valid], result[g.valid] + 23)
    torch.testing.assert_close(
        result.masked_fill(~g.valid, -torch.inf).logsumexp(-1), (prior + delta).logsumexp(-1)
    )
    with pytest.raises(ValueError, match="precision axes"):
        cp.posterior(g, prior, delta, cp.Powers(power.within, power.within))


def test_structural_temperature_cannot_change_formula_mass():
    g, prior, delta, power = fixture()
    p = cp.posterior(g, prior, delta, power)
    q = cp.posterior(g, prior, delta, cp.Powers(power.within * 3, power.formula))
    torch.testing.assert_close(g.partitions(p), g.partitions(q))


def test_equal_group_statistics_distinguish_structure_and_formula_separately():
    g, _, delta, _ = fixture()
    raw = torch.stack([delta, -2 * delta])
    left, right = cp.contrasts(g, raw)
    assert torch.count_nonzero(left[0, g.slot[0, -1]]) == 0
    assert right[0, 0, 2] < 0
    assert not right[1:].any() and not left[-1].any()
    translated, across = cp.contrasts(g, raw + 12)
    torch.testing.assert_close(left, translated)
    torch.testing.assert_close(right, across)


@pytest.mark.parametrize("arm", cp.ARMS)
def test_matches_initial_quality_and_heads_receive_gradients(arm):
    args = _args()[:-1]
    context = torch.randn(1, 2, 48).bfloat16()
    net = cp.Reader(arm)
    base = scan_marks.Reader("quality")
    base.load_state_dict({k: net.state_dict()[k] for k in base.state_dict()})
    raw = net(*args, context)
    torch.testing.assert_close(raw[0], base(*args, context), rtol=0, atol=0)
    peaks = args[1].clone()
    peaks[..., 6] += 3
    torch.testing.assert_close(net.acquisition(peaks, context), net.acquisition(args[1], context))
    g, prior, delta, _ = fixture()
    terms = raw[2:, 0, 0, None, None].expand(-1, *prior.shape)
    x = torch.cat((delta[None], -0.1 * delta[None], terms)).float()
    scales = net.powers(g, x)
    assert all(torch.eq(y, 1).all() for y in scales)
    z = net.score(g, prior.float(), x, scales)
    loss = -z[0].masked_fill(~g.valid[0], -torch.inf).log_softmax(-1)[3] + raw[0].sum()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    assert net.owner[-1].weight.grad.abs().sum() > 0
    if arm == "stability":
        assert net.across.weight.grad.abs().sum() and net.local.weight.grad.abs().sum()


def test_supplied_prior_independent_and_one_group():
    from scripts.discovery import conditional_precision_issue as issue
    from scripts.discovery import event_grade

    event_grade.declaration(issue)
    nets = {arm: cp.Reader(arm) for arm in cp.ARMS}
    g, _, delta, _ = fixture()
    raw = torch.stack(
        (delta, 0.5 * delta, torch.zeros_like(delta) + 0.91, torch.zeros_like(delta) - 0.34)
    ).float()
    values = issue.within(nets, [raw] * 3, delta.float(), g.valid)
    first, second = values.chunk(2)
    assert torch.equal(first, second)
    torch.testing.assert_close(first[-1][g.valid], 2 * torch.tensor(-0.34).sigmoid() * raw[0][g.valid])
    torch.testing.assert_close(first[2][g.valid], 2 * torch.tensor(0.91).sigmoid() * raw[0][g.valid])


def test_products_replay_packs_only_physical_precision_and_evidence():
    from types import SimpleNamespace

    import numpy as np

    from scripts.discovery import conditional_precision_raw as raw

    ids = torch.tensor([[7, 9, 7, 4, 9], [2, 2, 1, -1, -1], [-1] * 5])
    layout = cp.layout(ids)
    m = SimpleNamespace(
        groups=ids.numpy(),
        valid=layout.valid.numpy(),
        sid=ids.numpy(),
        scores=torch.where(layout.valid, torch.randn(*ids.shape, dtype=torch.float64), 0).numpy(),
    )
    nets = {arm: cp.Reader(arm) for arm in cp.ARMS}
    x = torch.randn(13, *ids.shape)
    x[3] = x[2]
    x[:, ~layout.valid] = 0
    pack = raw.doses(nets, x, ids)
    scores = raw.prices(m, pack.detach().numpy())
    assert not any(z[~m.valid].any() for z in scores.values())
    for i, (name, reader) in enumerate(nets.items()):
        term = x[4 * i : 4 * i + 4]
        control = reader.powers(layout, term)
        power = cp.Powers(*(p.double() for p in control))
        expected = reader.score(layout, torch.tensor(m.scores), term.double(), power)
        np.testing.assert_allclose(scores[name], expected.detach().numpy(), atol=1e-11)
    for a, b, mode in (("structure", "stability", "structure"), ("formula", "stability", "formula")):

        def distribution(price, mode=mode):
            z = torch.tensor(price)
            groups = layout.partitions(z)
            return (z - layout.gather(groups))[layout.valid] if mode == "structure" else groups

        torch.testing.assert_close(distribution(scores[a]), distribution(scores[b]))
    pack[-3, 0, 0] = -10
    with pytest.raises(ValueError, match="inconsistent precision"):
        raw.prices(m, pack.detach().numpy())
