import torch

from casmi.models.inverse import carrier_contrast as model


def test_charge_complement_and_observation_neutrality():
    net = model.Reader()
    n = 12
    with torch.no_grad():
        net.response.weight.normal_()
    ratio = torch.rand(n) * 0.8 + 0.1
    flux = torch.rand(n, 4) - ratio[:, None]
    a, b = model.enrichment(flux, ratio)
    torch.testing.assert_close(a.exp() * ratio[:, None] + b.exp() * (1 - ratio[:, None]), torch.ones_like(a))
    x = torch.randn(n, 16)
    marks = torch.randn(n, 32)
    p = torch.cat((flux, torch.rand(n, 4)), 1)
    q = torch.cat((-flux, torch.rand(n, 4)), 1)
    keep = net.activation(x, p, q, ratio, marks, 1, "full")
    marks[:, 10:13] = torch.randn(n, 3) * 3.0
    lose = net.activation(-x, q, p, 1 - ratio, marks, 1, "full")
    torch.testing.assert_close(keep, -lose)
    keep.square().sum().backward()
    assert net.charge.weight.grad.norm() > 0
    assert net.environment.weight.grad.norm() > 0


def test_contacts_require_same_composition_both_depths_and_two_positions():
    count = torch.ones(1, 5, 4, 2)
    count[:, 1, 2:, 0] = 2
    count[:, 2, :3, 1] = 2
    groups = torch.tensor([[7, 7, 7, 8, -1]])
    y = torch.tensor([0])
    values = torch.arange(20).float().view(1, 5, 4).requires_grad_()
    prior = torch.tensor([[0.0, 2.0, 3.0, 5.0, 40.0]])
    loss, n = model.comparison(values, count, prior, groups, y, 4)
    assert n.item() == 1 and loss > 0
    loss.sum().backward()
    assert (values.grad[0, 0, :2] < 0).all() and (values.grad[0, 1, :2] > 0).all()
    assert not values.grad[0, 2:].any()
    assert not values.grad[:, :, 2:].any()
    score = model.loss(values, count, prior, groups, y, top=4)
    assert torch.isfinite(score).all() and score[4, 0] == 1
    count.zero_()
    result = model.loss(values * 0, count, prior, groups, y, top=4)
    assert not result[2:].any() and torch.isfinite(result).all()


def test_paired_projection_reproduces_two_way_odds_and_centers_larger_menus():
    from casmi.models.inverse.carrier_projection import corrections

    score = torch.randn(1, 7, dtype=torch.float64)
    group = torch.tensor([[5, 5, 7, 7, 7, 9, -1]])
    counts = torch.ones((1, 7, 4, 2), dtype=torch.int32)
    counts[:, 1, 2:, 1] += 1
    x = torch.randn(2, 1, 7, 4)
    d = corrections(x, counts, score, group)
    expected = (x[:, :, 0, :2] - x[:, :, 1, :2]).double().sum(-1) / 2**0.5
    torch.testing.assert_close(d[:, :, 0] - d[:, :, 1], expected, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close((d[:, :, 2:5] * score[:, 2:5].softmax(-1)).sum(-1), torch.zeros_like(expected))
    assert not d[:, :, 5:].any()
    p = torch.tensor([1, 5, 4, 2, 0, 3, 6])
    torch.testing.assert_close(corrections(x[:, :, p], counts[:, p], score[:, p], group[:, p]), d[:, :, p])
    assert not corrections(x, counts * 0, score, group).any()


def test_all_native_charge_fractions_recover_exactly():
    from casmi.models.inverse.carrier_fraction import reconstruct

    n, m = torch.tril_indices(129, 129, -1)
    ratio = m.float() / n.float()
    torch.testing.assert_close(reconstruct(ratio.bfloat16(), n), ratio, atol=0, rtol=0)
