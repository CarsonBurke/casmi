from dataclasses import replace

import torch

from casmi.specworld.contracts import SpecAnalogState
from casmi.specworld.latent_flow import LatentFlow


def _fixture():
    model = LatentFlow(spec_dim=8, latent_dim=4, width=16, layers=2, heads=4)
    elements = torch.tensor([[6, 6, 8], [6, 8, 0]])
    formulas = torch.tensor([[2, 6, 0, 1] + [0] * 12, [1, 4, 0, 1] + [0] * 12])
    h_peak = torch.linspace(-1, 1, 48).reshape(2, 3, 8)
    h_query = h_peak.mean(1)
    spec = SpecAnalogState(
        h_peak=h_peak, h_query=h_query, phi_query=torch.empty(2, 3, 0),
        peak_shift_ev=torch.zeros(2, 3, 4), peak_valid=torch.tensor([[True, False, True], [True, True, True]]),
        peak_mz=torch.zeros(2, 3), peak_intensity=torch.zeros(2, 3), precursor_mz=torch.zeros(2),
    )
    return model, elements, formulas, spec


def test_formula_only_rows_ignore_spectra_and_peak_padding():
    model, elements, formulas, spec = _fixture()
    spectrum_valid = torch.tensor([True, False])
    condition = model.condition(elements, formulas, spec, spectrum_valid)
    formula_only = model.condition(elements, formulas)
    torch.testing.assert_close(condition.slots[1], formula_only.slots[1])
    assert not torch.allclose(condition.slots[0], formula_only.slots[0])
    h_peak = spec.h_peak.clone()
    h_peak[0, 1] = float("nan")
    h_peak[1] = float("nan")
    shift = spec.peak_shift_ev.clone()
    shift[0, 1] = float("nan")
    shift[1] = float("nan")
    actual = model.condition(elements, formulas, replace(spec, h_peak=h_peak, peak_shift_ev=shift), spectrum_valid)
    torch.testing.assert_close(condition.slots, actual.slots)
    peak_shift = torch.ones_like(spec.peak_shift_ev)
    with_shift = model.condition(elements, formulas, replace(spec, peak_shift_ev=peak_shift), spectrum_valid)
    assert not torch.allclose(condition.slots[0], with_shift.slots[0])
    torch.testing.assert_close(condition.slots[1], with_shift.slots[1])


def test_rectified_objective_masks_padding_and_detaches_graph_target():
    model, elements, formulas, spec = _fixture()
    condition = model.condition(elements, formulas, spec)
    target = torch.full((2, 3, 4), 0.5, dtype=torch.float16, requires_grad=True)
    noise = torch.zeros_like(target, dtype=torch.float)
    time = torch.tensor([0.25, 0.75])
    clean = model.objective(target, noise, time, condition)
    corrupt = target.detach().clone()
    corrupt[1, 2] = float("nan")
    torch.testing.assert_close(clean, model.objective(corrupt, noise, time, condition))
    clean.backward()
    assert target.grad is None
    assert model.velocity[1].weight.grad.abs().sum() > 0
    assert model.peak_evidence.weight.grad.abs().sum() > 0


def test_teacher_and_distilled_draws_preserve_step_budget_and_masks(monkeypatch):
    model, elements, formulas, _ = _fixture()
    condition = model.condition(elements, formulas)
    visited = []

    def unit_field(latent, time, condition):
        visited.append(time)
        return torch.ones_like(latent).masked_fill(~condition.atom_valid[..., None], 0)

    monkeypatch.setattr(model, "forward", unit_field)
    noise = torch.zeros(2, 3, 4)
    endpoint = model.integrate(noise, condition)
    assert [float(t[0]) for t in visited] == [0.0, 0.25, 0.5, 0.75]
    torch.testing.assert_close(endpoint, torch.ones_like(noise).masked_fill(~condition.atom_valid[..., None], 0))
    visited.clear()
    assert model.distill_objective(noise, endpoint, condition) == 0
    assert len(visited) == 1 and (visited[0] == 0).all()
    visited.clear()
    first = model.sample(condition, draws=3, generator=torch.Generator().manual_seed(9))
    assert first.shape == (2, 3, 3, 4)
    assert visited[0].numel() == 6 and len(visited) == 1
    torch.testing.assert_close(first, model.sample(condition, draws=3, generator=torch.Generator().manual_seed(9)))
    assert torch.count_nonzero(first[1, :, 2]) == 0
    assert not torch.equal(first[:, 0], first[:, 1])
