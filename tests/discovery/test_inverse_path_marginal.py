import numpy as np
import pytest
import torch
from test_inverse_path_reader import fixture

from casmi.inverse import ion_hazard, observable_products, path_reader
from casmi.inverse import path_marginal as marginal
from scripts.discovery import products_opportunity


@pytest.mark.parametrize("arm", path_reader.ARMS)
def test_reader_native_value_and_gradient(arm):
    inputs = fixture()
    net = path_reader.Reader(arm).eval()
    response = marginal.corrections(net, *inputs)
    expected = net(*inputs)
    assert response.shape == (2, 1, 2)
    torch.testing.assert_close(response[0], expected, atol=0, rtol=0)
    params = tuple(net.parameters())
    actual = torch.autograd.grad(response[0].sum(), params)
    original = torch.autograd.grad(expected.sum(), params)
    for x, y in zip(actual, original, strict=True):
        torch.testing.assert_close(x, y, rtol=0, atol=0)


def test_quadrature_matches_signals_and_observable_products():
    mass = torch.linspace(0, 2, 24).reshape(2, 3, 4)
    mass[0, 0].zero_()
    area = torch.tensor([[0.0, 0.25, 0.45], [0.2, 0.6, 1.2]])
    w = torch.linspace(0.02, 1.99, 8).reshape(2, 4)
    scan = torch.tensor([1.0, 3.0])
    for x in (mass, area, w):
        x.requires_grad_()
    native, increment = marginal.activity(mass.flatten(), area, w, scan)
    direct = ion_hazard.conditional(mass, area, w, scan)
    old = products_opportunity.integrated(mass, area, w, scan)["mix"]
    current = observable_products.mixed(mass, area, w, scan)
    for x, y in ((native, direct), (old, current), (increment, old - direct)):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    for score in (old, current):
        left = torch.autograd.grad((native + increment).sum(), (mass, area, w), retain_graph=True)
        right = torch.autograd.grad(score.sum(), (mass, area, w))
        for x, y in zip(left, right, strict=True):
            torch.testing.assert_close(x, y, rtol=1e-6, atol=1e-6)
    with pytest.raises(ValueError, match="axes"):
        marginal.activity(mass.transpose(1, 2), area, w, scan)


def cases():
    groups = np.array([[10**9, 2, 2, 10**9, 4], [-1, -1, -1, -1, -1], [42, 42, -1, 42, -1]], dtype=np.int64)
    base = np.array([[14.0, 20.0, -8.0, 17.0, 21.0], [0.0] * 5, [3.0, 4.0, 0.0, 2.0, 0.0]])
    increment = np.array([[1.0, -7.0, 6.0, -3.0, 0.5], [0.0] * 5, [1.0, 2.0, 0.0, 3.0, 0.0]])
    delta = np.array([[4.0, 3.0, 1.0, -4.0, 1.0], [0.0] * 5, [2.0, 5.0, 0.0, 1.0, 0.0]])
    return groups, base, np.stack((increment, delta))


def test_posterior_limits_iso_odds_and_reordering():
    groups, base, inc = cases()
    x = marginal.prices(groups, base, inc)
    assert not x[groups < 0].any()
    for i in (0, 2):
        live = groups[i] >= 0
        u = (base[i] + inc[0, i])[live]
        v = u + inc[1, i][live]
        score = x[i][live]
        np.testing.assert_allclose(np.logaddexp.reduce(score), np.logaddexp.reduce(u))
        for key in np.unique(groups[i][live]):
            f = groups[i][live] == key
            np.testing.assert_allclose(score[f] - score[f][0], u[f] - u[f][0])
            np.testing.assert_allclose(
                np.exp(score[f]).sum() / np.exp(score).sum(), np.exp(v[f]).sum() / np.exp(v).sum()
            )
    order = [2, 0, 3, 1, 4]
    np.testing.assert_allclose(
        x[:, order], marginal.prices(groups[:, order], base[:, order], inc[:, :, order])
    )
    np.testing.assert_array_equal(x[2], base[2] + inc[0, 2])
    np.testing.assert_array_equal(marginal.prices(groups[1:2], base[1:2], inc[:, 1:2]), base[1:2])
    with pytest.raises(ValueError, match="padding"):
        marginal.prices(groups, base + 1, inc)


def test_nested_loss_gradient_and_arbitrary_padding():
    g, b, inc = map(torch.from_numpy, cases())
    nominal = inc[0].clone().requires_grad_()
    integrated = (inc[0] + inc[1]).requires_grad_()
    b.requires_grad_()
    output = marginal.tensor_prices(g, b, torch.stack((nominal, integrated - nominal)))
    expected = marginal.prices(*cases())
    np.testing.assert_allclose(output.detach(), expected, atol=1e-12, rtol=0)
    f = g[0] == 2
    own = (nominal + b)[0]
    pooled = (integrated + b)[0]
    nll = output[0].logsumexp(0) - output[0, 1] + output[1].sum()
    manual = pooled.logsumexp(0) - pooled[f].logsumexp(0) + own[f].logsumexp(0) - own[1]
    params = (nominal, integrated, b)
    for x, y in zip(torch.autograd.grad(nll, params), torch.autograd.grad(manual, params), strict=True):
        torch.testing.assert_close(x, y, rtol=0, atol=1e-12)
        assert not x[g < 0].count_nonzero()


def test_extreme_evidence_offsets_stay_finite():
    g, b, inc = cases()
    inc[0, 0] *= 1e4
    inc[1, 0] *= 1e4
    x = marginal.prices(g, b, inc)
    y = marginal.tensor_prices(torch.from_numpy(g), torch.from_numpy(b), torch.from_numpy(inc))
    np.testing.assert_allclose(y, x, rtol=0, atol=1e-9)
