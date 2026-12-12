import pytest
import torch

from casmi.models.inverse import observed_search_model as model


def tiny():
    counts = torch.tensor([2, 3, 1, 4])
    owner = torch.repeat_interleave(torch.arange(4), counts)
    offset = torch.tensor([0, 2, 1, -1, 4, 3, 2, -1, 1, -1], dtype=torch.float64)
    target = torch.tensor([0, 2, 0, -1])
    x = torch.arange(30, dtype=torch.float64).reshape(10, 3).cos()
    return x, model.Fit.from_arrays(offset, owner, counts, target)


def test_gradient_and_covariance_equal_exact_local_probabilities():
    x, fit = tiny()
    w = torch.tensor([0.5, 1.7, -0.4], dtype=torch.float64, requires_grad=True)
    value, gradient, hessian = model.derivatives(x, fit, w)

    def objective(q):
        z = fit.offset + x @ q
        return -z[:2].log_softmax(0)[0] - z[2:5].log_softmax(0)[2] + 0.5 * q.square().sum()

    exact = objective(w)
    assert torch.allclose(value, exact)
    assert torch.allclose(gradient, torch.autograd.grad(exact, w)[0])
    assert torch.allclose(hessian, torch.autograd.functional.hessian(objective, w))
    assert model.moments(fit.offset, fit)[1][6:].sum() == 0


def test_conditional_optimum_is_offset_invariant():
    x, fit = tiny()
    coeff, trace = model.solve(x, fit)
    assert trace[-1]["decrement"] < 1e-8 and trace[0]["loss"] > trace[-1]["loss"]
    fit.offset = fit.offset + 11 * fit.owner
    other, _ = model.solve(x + fit.owner[:, None], fit)
    assert torch.allclose(coeff, other, atol=1e-8, rtol=1e-8)
    fit.active.fill_(False)
    with pytest.raises(ValueError):
        model.solve(x, fit)


def test_width_and_locality():
    formula = torch.arange(64).reshape(4, 16).float().remainder(9)
    product = torch.linspace(0, 1, 68).reshape(4, 17)
    scan = torch.ones((4, 10))
    sizes = torch.tensor([1.0, 0.0, 200.0, 5.0])
    x = model.build(formula, sizes, scan, product)
    assert x.shape == (4, len(model.COLUMNS))
    assert torch.isfinite(x).all()
    weights = {arm: torch.ones(len(model.columns(arm))) for arm in model.ARMS}
    scores = model.apply(x, weights)
    assert torch.allclose(scores[:, 0] + scores[:, 1], scores[:, 2])
    product[2] = 0
    ablated = model.apply(model.build(formula, sizes, scan, product), weights)
    assert torch.equal(ablated[[0, 1, 3]], scores[[0, 1, 3]])
    assert ablated[2, 0] == scores[2, 0] and ablated[2, 1] != scores[2, 1]
