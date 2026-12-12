import pytest
import torch

from casmi.models.inverse import conditional_residual as m


def test_binary_contexts_and_ion_multiplicity():
    a = torch.tensor([[[[3, 8], [0, 10], [3, 8], [3, 11], [2, 10]]]], dtype=torch.int16)
    out = m.unique_codes(a)
    assert out[out > 0].sort().values.tolist() == [2, 3, 8, 10, 11]
    x = torch.tensor([[[42.1, -1.1, 41.0, 0.25], [42.03, -0.9, 41.0, 0.81], [32.0, 5.0, 37.0, 1.0]]])
    cells = m.ion_cells(x, torch.tensor([[True, True, False]]))
    assert cells.count_nonzero() == 2 and cells[0, 42] == cells[0, 4095] == pytest.approx(0.9)


def test_outside_rows_and_universal_contexts():
    events = torch.tensor(
        [[[1.0 + 1e-7, 1.0 - 1e-7, 1.0], [0.2, 0.5, 1.0]], [[0.5, 0.5, 0.0], [0.9, 0.5, 0.0]]]
    )
    signals = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
    moments = m.estimate(events, torch.tensor([0, 128]), signals, 128)
    torch.testing.assert_close(moments.graph, torch.tensor([[1.0, 1.0, 1.0, 0.0], [0.2, 0.5, 1.0, 0.16]]))
    matrix = m.memory(moments)
    assert not matrix.interaction.any()
    assert torch.equal(matrix.table(signals)[0], matrix.table(signals)[1])


def test_fisher_adjustment_separates_opposite_ion_effects():
    events = torch.tensor([[[0.5, 0.5, float(i % 2)]] for i in range(8)])
    groups = torch.eye(2).repeat(4, 1)
    y = torch.arange(8) % 2
    summary = m.estimate(events, y, groups, 2)
    model = m.memory(summary)
    table = model.table(torch.eye(2))[:, 0, :]
    assert torch.equal(table[0, :5], table[1, :5])
    assert table[0, 5].item() == pytest.approx(torch.asinh(torch.tensor(-2 / 1.5)).item())
    torch.testing.assert_close(table[0, 5:], -table[1, 5:])
    reverse = m.estimate(events.flip(0), y, groups, 2)
    assert torch.equal(m.memory(summary + reverse).interaction, torch.zeros_like(model.interaction))


def test_conditional_derivatives_against_autograd():
    torch.manual_seed(173)
    x = torch.randn(5, 4, 3, dtype=torch.float64)
    w = torch.randn(3, dtype=torch.float64, requires_grad=True)
    y = torch.arange(5) % 3
    valid = torch.tensor([[True, True, True, False]] * 5)

    def exposed(z):
        return torch.nn.functional.cross_entropy((x @ z).masked_fill(~valid, -torch.inf), y, reduction="sum")

    value, grad, hess = m.derivatives(x, valid, y, w)
    torch.testing.assert_close(value, exposed(w))
    torch.testing.assert_close(grad, torch.autograd.grad(exposed(w), w)[0])
    torch.testing.assert_close(hess, torch.autograd.functional.hessian(exposed, w))


def test_null_model_and_chemical_order_are_separate():
    torch.manual_seed(1)
    n = 130
    active = torch.ones(n, 6, dtype=torch.bool)
    active[::2, -1] = False
    values = torch.randn(n, 6, 5)
    values[~active] = 0.0
    choices = (values[:, :, 1] + torch.randn(n, 6) * 0.5).masked_fill(~active, -torch.inf).argmax(1)
    choices[::7] = 6
    ions = torch.randn(n, 3, 16).abs()
    params, traces = m.fit(values, active, choices, ions)
    score, null = m.posterior(values, active, ions, **params)
    assert all(steps[-1] < steps[0] for steps in traces.values())
    assert params["coeff"][1] > params["coeff"][0]
    assert torch.isneginf(score[~active]).all()
    assert score.isfinite()[active].all() and null.isfinite().all()
    altered, outside = m.posterior(values, active, ions, params["coeff"], params["outside"] * 0)
    torch.testing.assert_close(altered, score)
    torch.testing.assert_close(outside, score.logsumexp(1))


@pytest.mark.parametrize("arm", m.MODELS)
def test_named_columns_order_and_interventions(arm):
    public = ["literature", "organisms"]
    design = m.design(
        arm, torch.ones(2, 4), torch.arange(32.0).view(1, 1, 32).expand(2, 4, 32), torch.ones(2, 4, 2)
    )
    names = m.feature_names(arm, public)
    assert design.shape == (2, 4, len(names)) and names[0] == "energy"
    if arm != "provenance":
        assert design[0, 0, names.index("radius_2_prevalence")] == 20
    if arm in ("joint", "provenance"):
        assert names[-2:] == public
