import torch

from scripts.discovery import retrieval_response as fit


def test_initialized_duplex_and_gradient():
    weights = torch.tensor([[0.75, 0.025, 0], [0.05, 0.0, 0]])
    indices = torch.tensor([[0, 1, 3], [1, 2, 3]])
    basis = fit.amplitude.Duplex(width=3, spectral=6, hidden=8, channels=(4,))
    prior = basis.project(indices, weights)
    for arm in fit.ARMS:
        model = fit.Response(arm, width=3, spectral=6, hidden=8, channels=(4,))
        with torch.no_grad():
            model.mass.copy_(basis.mass)
        signal = model.project(indices, weights)
        torch.testing.assert_close(signal, prior)
        g, k = torch.autograd.grad(signal.sum(), (model.mass, model.knots))
        assert torch.isfinite(k).all() and k.abs().max() > 0
        torch.testing.assert_close(g, torch.autograd.grad(prior.sum(), basis.mass, retain_graph=True)[0])


def test_response_interpolation_directionality_and_mask():
    table = torch.zeros(2, 2, 8, 9)
    table[0, 1, 3, 6] = 0.5
    table[1, 1, 3, 6] = 0.25
    x = torch.tensor([[0.125, 0.125, 0.0], [0.0, 0.0, 0.0]])
    bins = torch.tensor([[3, 6, 7], [0, 0, 7]])
    out = fit.response(table, bins, x)
    expected = torch.tensor(0.125).tanh().mul(4).exp()
    torch.testing.assert_close(out[1, 0, 0] / out[1, 0, 1], expected)
    torch.testing.assert_close(out[0], x)
    torch.testing.assert_close(out[1].norm(dim=1), x.norm(dim=1))
    assert torch.equal(out[1] == 0, x == 0)
