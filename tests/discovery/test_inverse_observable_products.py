"""End-to-end opportunity likelihood, with explicit projected equivalent products."""

import numpy as np
import pytest
import torch
from test_inverse_path_multiplicity import _physical

from casmi.inverse import (
    cleavage_pack,
    cleavage_two_pack,
    path_multiplicity,
    path_reader,
    yield_reader,
)
from casmi.inverse import (
    observable_products as model,
)
from scripts.discovery import event_grade, path_orbit_fit, path_orbit_issue


def _args():
    bridge, two = _physical()
    sites = np.ones((3, 48, 8), np.uint8)
    rows = np.array([0], np.int32)
    one = cleavage_pack.reference(bridge, sites, rows, 7, 2)
    pair = cleavage_two_pack.reference(bridge, two, sites, rows, 7, 11, 17)
    ctx = path_multiplicity.Store(bridge, two, "cpu").batch(torch.from_numpy(bridge.index[rows]), one, pair)
    primary = (one, torch.randn(7, 2, 32), torch.randn(2, 32), torch.ones(1), 3, 2)
    second = path_reader.Second(
        pair, torch.randn(11, 2, 16), torch.randn(11, 2, 32), torch.randn(17, 2, 16), torch.randn(17, 32)
    )
    peaks = torch.zeros(1, 2, 16)
    peaks[0, :, :5] = torch.tensor([[85.0, 15.0, 100.0, 0.7, 20], [49.0, 51.0, 100.0, 0.3, 10]])
    return primary, peaks, torch.randn(7, 2, 32), second, yield_reader.cache(peaks), ctx


@pytest.mark.parametrize("arm", model.ARMS)
def test_zero_initialization_constraint_and_learnability(arm):
    args = _args()
    reader = model.Reader(arm)
    reference = yield_reader.Reader("repeat")
    reference.load_state_dict({k: reader.state_dict()[k] for k in reference.state_dict()})
    baseline = reference(*args[:-1])
    value, erased, mixed = reader(*args, controls=True)
    torch.testing.assert_close(erased, baseline)
    for tensor in (value, erased, mixed):
        assert torch.isfinite(tensor).all()
        assert tensor.shape == (1, 3) and not tensor[0, 1:].any()
    if arm == "root":
        assert torch.equal(reader.exponents(), torch.tensor([0.5, 0.5]))
        assert not torch.allclose(value, baseline)
        return
    torch.testing.assert_close(value, baseline)
    value.sum().backward()
    assert torch.isfinite(reader.power.grad).all() and (reader.power.grad != 0).all()
    if reader.first_count is not None:
        for x in reader.first_count, reader.second_count:
            assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    with torch.no_grad():
        reader.power.copy_(torch.tensor([0.73, -0.53]))
        changed, erased, _ = reader(*args, controls=True)
    torch.testing.assert_close(erased, baseline)
    assert not torch.allclose(changed, value)


def test_mixed_counts_against_explicit_marginal():
    signal = torch.tensor([0.0, 0.0, 0.3, 0.4, 13.0, 0.0], dtype=torch.float64, requires_grad=True)
    area = torch.tensor([[0.0, 2.3, 0.21]], dtype=torch.float64, requires_grad=True)
    weights = torch.tensor([[1.4, 0.67]], dtype=torch.float64)
    scans = torch.tensor([4.0], dtype=torch.float64)
    actual = model.mixed(signal, area, weights, scans)
    coefficients = torch.tensor([1, 4, 6, 4, 1], dtype=torch.float64) / 16
    multipliers = torch.tensor([0.25, 0.5, 1, 2, 4], dtype=torch.float64)[:, None]
    density = (1 + signal.view(1, 3, 2) * multipliers[:, :, None]) / (1 + area * multipliers)[:, :, None]
    likelihood = density.pow(weights).prod(-1)
    expected = (coefficients @ likelihood).log().view(1, 3) / 2
    torch.testing.assert_close(expected, actual)
    params = signal, area
    torch.testing.assert_close(
        torch.autograd.grad(actual[0, 1:].sum(), params), torch.autograd.grad(expected[0, 1:].sum(), params)
    )


def test_diagnostic_declaration_and_condition():
    event_grade.declaration(path_orbit_issue)
    assert path_orbit_issue.PRIMARY == ("resolved", "repeat")
    assert path_orbit_fit.ARMS == model.ARMS
    with pytest.raises(ValueError):
        model.Reader("unregistered")
