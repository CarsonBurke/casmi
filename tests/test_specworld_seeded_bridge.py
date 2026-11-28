from dataclasses import replace

import torch
from torch.nn import functional as F

from casmi.specworld.contracts import SpecAnalogState
from casmi.specworld.discrete_generator import MASK_BOND, MASK_CHARGE, DiscretePairformer
from casmi.specworld.seeded_bridge import SeededBridge, _macro


def _fixture():
    model = SeededBridge(width=16, pair_width=8, layers=1, heads=4, triangle_rank=2,
                         max_atoms=8, spec_dim=8, posterior_bits=8)
    elements = torch.tensor([[6, 6, 8, 0], [6, 6, 8, 0]])
    formulas = torch.zeros(2, 16)
    formulas[:, :4] = torch.tensor([2, 6, 0, 1])
    bonds = torch.zeros((2, 4, 4), dtype=torch.uint8)
    bonds[:, 0, 1] = bonds[:, 1, 0] = 1
    bonds[:, 1, 2] = bonds[:, 2, 1] = 1
    charges = torch.full((2, 4), 2, dtype=torch.uint8)
    return model, elements, formulas, bonds, charges


def _neutral_field(self, noisy_bonds, noisy_charges, time, condition):
    del self, time, condition
    return noisy_charges.new_zeros((*noisy_charges.shape, 5), dtype=torch.float32), noisy_bonds.new_zeros(
        (*noisy_bonds.shape, 4), dtype=torch.float32,
    )


def test_copy_bonus_treats_observed_absence_and_unknown_differently(monkeypatch):
    model, elements, formulas, bonds, charges = _fixture()
    observed_pairs = torch.ones_like(bonds, dtype=torch.bool)
    observed_pairs[1, 2, 0] = observed_pairs[1, 0, 2] = False
    observed_atoms = torch.ones_like(charges, dtype=torch.bool)
    observed_atoms[1, 1] = False
    condition = model.condition(elements, formulas, seed_bonds=bonds, seed_charges=charges,
                                observed_pairs=observed_pairs, observed_atoms=observed_atoms)
    assert condition.bonds[0, 0, 2] == 0 and condition.bonds[1, 0, 2] == MASK_BOND
    assert condition.charges[1, 1] == MASK_CHARGE
    monkeypatch.setattr(DiscretePairformer, "forward", _neutral_field)
    charge_logits, bond_logits = model(condition.bonds, condition.charges, torch.zeros(2), condition)
    bonus = F.softplus(torch.tensor(4.))
    torch.testing.assert_close(bond_logits[0, 0, 1], torch.tensor([0, bonus, 0, 0]))
    torch.testing.assert_close(bond_logits[0, 0, 2], torch.tensor([bonus, 0, 0, 0]))
    torch.testing.assert_close(bond_logits[1, 0, 2], torch.zeros(4))
    torch.testing.assert_close(charge_logits[0, 1], torch.tensor([0, 0, bonus, 0, 0]))
    torch.testing.assert_close(charge_logits[1, 1], torch.zeros(5))
    assert torch.count_nonzero(bond_logits[:, 3]) == 0
    assert torch.count_nonzero(charge_logits[:, 3]) == 0
    torch.testing.assert_close(bond_logits, bond_logits.transpose(1, 2))


def test_exact_seed_runs_three_learned_steps_and_allows_revision(monkeypatch):
    model, elements, formulas, bonds, charges = _fixture()
    condition = model.condition(elements, formulas, seed_bonds=bonds, seed_charges=charges)
    steps = []

    def field(self, noisy_bonds, noisy_charges, time, condition):
        steps.append(time[0].item())
        charge, scores = _neutral_field(self, noisy_bonds, noisy_charges, time, condition)
        scores[:, 0, 1, 2] = scores[:, 1, 0, 2] = 20.
        return charge, scores

    monkeypatch.setattr(DiscretePairformer, "forward", field)
    _, bond_logits = model.sample(condition, draws=3, generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(torch.tensor(steps), torch.tensor([0., 1/3, 2/3]))
    assert bond_logits.shape == (2, 3, 4, 4, 4)
    assert (bond_logits[:, :, 0, 1].argmax(-1) == 2).all()
    assert torch.isfinite(bond_logits).all()


def test_near_pair_loss_backpropagates_copy_and_all_pair_decoder():
    model, elements, formulas, bonds, charges = _fixture()
    condition = model.condition(elements, formulas, seed_bonds=bonds, seed_charges=charges)
    target = bonds.clone()
    target[1, 0, 1] = target[1, 1, 0] = 0
    target[1, 0, 2] = target[1, 2, 0] = 1
    loss, metrics = model.training_loss(target, charges, condition, distance=torch.tensor([0, 2]))
    assert loss.isfinite() and metrics.changed_nll > 0 and metrics.copy_nll > 0
    loss.backward()
    assert model.copy_bond.bias.grad[:2].abs().min() > 0
    assert model.copy_charge.bias.grad[2].abs() > 0
    assert model.bond_out[-1].weight.grad.abs().sum() > 0
    groups = F.one_hot(torch.tensor([0, 0, 8]), 9)
    torch.testing.assert_close(_macro(torch.tensor([0., 2., 8.]), groups), torch.tensor(4.5))


def test_optional_seed_residuals_respect_evidence_availability():
    model, elements, formulas, bonds, charges = _fixture()
    spec = SpecAnalogState(
        h_peak=torch.zeros(2, 3, 8), h_query=torch.zeros(2, 8), phi_query=torch.zeros(2, 3, 0),
        peak_shift_ev=torch.zeros(2, 3, 4), peak_valid=torch.tensor([[True, False, True], [True, True, True]]),
        peak_mz=torch.zeros(2, 3), peak_intensity=torch.zeros(2, 3), precursor_mz=torch.zeros(2),
    )
    kwargs = dict(seed_bonds=bonds, seed_charges=charges, spec=spec)
    baseline = model.condition(elements, formulas, **kwargs)
    peak = torch.ones(2, 3, 2)
    atom = torch.ones(2, 4)
    mass = torch.ones(2)
    validity = torch.tensor([True, False])
    corrupted_peak = peak.clone()
    corrupted_peak[0, 1] = corrupted_peak[1] = float("nan")
    actual = model.condition(
        elements, formulas, **kwargs, peak_residual=corrupted_peak, seed_atom_residual=atom,
        seed_missing_mass=mass, residual_valid=validity,
    )
    torch.testing.assert_close(actual.atoms[1], baseline.atoms[1])
    assert not torch.allclose(actual.atoms[0], baseline.atoms[0])
    clean = model.condition(
        elements, formulas, **(kwargs | {"spec": replace(spec, h_peak=spec.h_peak.clone())}),
        peak_residual=peak, seed_atom_residual=atom, seed_missing_mass=mass, residual_valid=validity,
    )
    torch.testing.assert_close(clean.atoms, actual.atoms)
