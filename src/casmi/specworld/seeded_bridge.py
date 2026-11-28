"""Learn a short all-pairs graph transition from an observed seed."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from casmi.specworld.contracts import SpecAnalogState
from casmi.specworld.discrete_generator import (
    MASK_BOND,
    MASK_CHARGE,
    BridgeCondition,
    DiscretePairformer,
    _pair_mask,
    _symmetric,
)


class SeededBridgeMetrics(NamedTuple):
    bond_nll: torch.Tensor
    charge_nll: torch.Tensor
    changed_nll: torch.Tensor
    copy_nll: torch.Tensor


class _CopyResidual(nn.Module):
    """Score preservation from the observed class and the learned field's support for it."""

    def __init__(self, classes: int, initial_logit: float):
        super().__init__()
        self.bias = nn.Parameter(torch.full((classes,), initial_logit))
        self.support_weight = nn.Parameter(torch.zeros(classes))

    def forward(self, logits: torch.Tensor, labels: torch.Tensor, observed: torch.Tensor):
        label = labels.masked_fill(~observed, 0)
        anchor = F.one_hot(label, logits.shape[-1]).bool()
        original = logits.float().gather(-1, label[..., None]).squeeze(-1)
        different = logits.float().masked_fill(anchor, -torch.inf).logsumexp(-1)
        copy_score = self.bias[label] + self.support_weight[label] * (original - different)
        bonus = F.softplus(copy_score).masked_fill(~observed, 0)
        return logits + anchor * bonus.to(logits.dtype)[..., None], copy_score


class SeededBridge(DiscretePairformer):
    """Predict the entire refined graph in three learned evaluations by default.

    Observed seed labels remain anchors at every step, including no-bond and
    neutral labels. Unknown labels have distinct input tokens and receive no
    preservation bonus. All chemical classes stay eligible on observed slots.
    """

    def __init__(self, *, initial_copy_logit: float = 4., **pairformer_kwargs):
        if not math.isfinite(initial_copy_logit):
            raise ValueError("the initial copy logit must be finite")
        super().__init__(**pairformer_kwargs)
        self.copy_bond = _CopyResidual(MASK_BOND, initial_copy_logit)
        self.copy_charge = _CopyResidual(MASK_CHARGE, initial_copy_logit)
        self.peak_residual = nn.Linear(2, self.peak.in_features, bias=False)
        self.atom_residual = nn.Linear(1, self.width, bias=False)
        self.missing_mass = nn.Linear(1, self.width, bias=False)

    def condition(
        self, elements: torch.Tensor, formulas: torch.Tensor, *,
        seed_bonds: torch.Tensor, seed_charges: torch.Tensor,
        observed_pairs: torch.Tensor | None = None, observed_atoms: torch.Tensor | None = None,
        seed_elements: torch.Tensor | None = None, seed_hydrogens: torch.Tensor | None = None,
        spec: SpecAnalogState | None = None, posterior: torch.Tensor | None = None,
        peak_residual: torch.Tensor | None = None, seed_atom_residual: torch.Tensor | None = None,
        seed_missing_mass: torch.Tensor | None = None, residual_valid: torch.Tensor | None = None,
        **pairformer_kwargs,
    ) -> BridgeCondition:
        """Read seed labels in target formula slots and optional seed-specific spectral evidence."""
        valid = elements != 0
        legal = _pair_mask(valid)
        pair_observed = seed_bonds.ne(MASK_BOND) if observed_pairs is None else observed_pairs
        pair_observed = pair_observed & legal
        reverse = pair_observed.transpose(1, 2)
        both = pair_observed & reverse
        torch._assert_async((~both | seed_bonds.eq(seed_bonds.transpose(1, 2))).all(),
                            "observed seed bond labels must be symmetric")
        aligned_bonds = torch.where(pair_observed, seed_bonds, seed_bonds.transpose(1, 2))
        aligned_bonds = aligned_bonds.masked_fill(~(pair_observed | reverse), MASK_BOND).long()
        atom_observed = seed_charges.ne(MASK_CHARGE) if observed_atoms is None else observed_atoms
        atom_observed = atom_observed & valid
        aligned_charges = seed_charges.masked_fill(~atom_observed, MASK_CHARGE).long()

        use_residual = valid.any(-1) if residual_valid is None else residual_valid
        spectrum_valid = pairformer_kwargs.get("spectrum_valid")
        if spectrum_valid is not None:
            use_residual = use_residual & spectrum_valid
        if peak_residual is not None:
            if spec is None or peak_residual.shape[:2] != spec.peak_valid.shape:
                raise ValueError("peak residuals require the matching shared spectrum slots")
            if peak_residual.ndim == 2:
                peak_residual = F.pad(peak_residual[..., None], (0, 1))
            if peak_residual.ndim != 3 or peak_residual.shape[-1] != 2:
                raise ValueError("peak residuals must have one or two channels")
            live_peak = spec.peak_valid & use_residual[:, None]
            signal = peak_residual.float().masked_fill(~live_peak[..., None], 0).asinh()
            correction = self.peak_residual(signal).to(spec.h_peak.dtype)
            spec = replace(spec, h_peak=spec.h_peak + correction)

        condition = super().condition(
            elements, formulas, spec=spec, posterior=posterior, bridge_bonds=aligned_bonds,
            bridge_charges=aligned_charges, **pairformer_kwargs,
        )
        atoms = condition.atoms
        if seed_hydrogens is not None:
            hydrogen_observed = atom_observed
            if seed_elements is not None:
                hydrogen_observed = hydrogen_observed & seed_elements.eq(elements)
            hydrogen = self.hydrogen(seed_hydrogens.masked_fill(~hydrogen_observed, 0).long())
            atoms = atoms + hydrogen.masked_fill(~hydrogen_observed[..., None], 0)
        if seed_atom_residual is not None:
            atom_signal = seed_atom_residual.float().masked_fill(~(valid & use_residual[:, None]), 0).asinh()
            atoms = atoms + self.atom_residual(atom_signal[..., None])
        if seed_missing_mass is not None:
            mass_signal = seed_missing_mass.float().masked_fill(~use_residual, 0).asinh()
            atoms = atoms + self.missing_mass(mass_signal[:, None])[:, None]
        return condition._replace(atoms=atoms.masked_fill(~valid[..., None], 0))

    def _fields(self, noisy_bonds, noisy_charges, time, condition: BridgeCondition):
        charges, bonds = super().forward(noisy_bonds, noisy_charges, time, condition)
        known_bonds = _pair_mask(condition.valid) & condition.bonds.ne(MASK_BOND)
        known_charges = condition.valid & condition.charges.ne(MASK_CHARGE)
        charges, charge_copy = self.copy_charge(charges, condition.charges, known_charges)
        bonds, bond_copy = self.copy_bond(bonds, condition.bonds, known_bonds)
        return charges, bonds, charge_copy, bond_copy

    def forward(self, noisy_bonds, noisy_charges, time, condition: BridgeCondition):
        charges, bonds, _, _ = self._fields(noisy_bonds, noisy_charges, time, condition)
        return charges, bonds

    def objective(self, target_bonds, target_charges, condition: BridgeCondition, *, distance=None):
        return self.training_loss(target_bonds, target_charges, condition, distance=distance)[0]

    def training_loss(
        self, target_bonds: torch.Tensor, target_charges: torch.Tensor, condition: BridgeCondition, *,
        distance: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, SeededBridgeMetrics]:
        """Supervise preserved and changed classes with optional macro weighting over distances 0–8."""
        target_bonds = target_bonds.long()
        target_charges = target_charges.long()
        b, n = target_charges.shape
        device = target_bonds.device
        time = torch.randint(0, 3, (b,), device=device).float() / 3
        legal = _pair_mask(condition.valid)
        reveal_bond = _symmetric(torch.rand((b, n, n), device=device)) < time[:, None, None]
        corrupt_bond = _symmetric(torch.rand((b, n, n), device=device)) < .10
        occupancy = target_bonds.ne(0)
        link_frequency = (occupancy & legal).sum((1, 2)) / legal.sum((1, 2)).clamp_min(1)
        fake_link = _symmetric(torch.rand((b, n, n), device=device)) < link_frequency[:, None, None]
        mistakes = torch.where(occupancy, 0, fake_link.long())
        revealed = torch.where(corrupt_bond, mistakes, target_bonds)
        noisy_bonds = torch.where(reveal_bond & legal, revealed, condition.bonds)
        reveal_charge = (torch.rand((b, n), device=device) < time[:, None]) & condition.valid
        noisy_charges = torch.where(reveal_charge, target_charges, condition.charges)
        charges, bonds, charge_copy, bond_copy = self._fields(noisy_bonds, noisy_charges, time, condition)

        pairs = legal & torch.ones_like(legal[0]).triu(1)
        known_bonds = pairs & condition.bonds.ne(MASK_BOND)
        known_charges = condition.valid & condition.charges.ne(MASK_CHARGE)
        same_bonds = condition.bonds.eq(target_bonds)
        same_charges = condition.charges.eq(target_charges)
        bond_nll = F.cross_entropy(bonds.float().permute(0, 3, 1, 2), target_bonds, reduction="none")
        charge_nll = F.cross_entropy(charges.float().transpose(1, 2), target_charges, reduction="none")
        bond_copy_nll = F.binary_cross_entropy_with_logits(bond_copy, same_bonds.float(), reduction="none")
        charge_copy_nll = F.binary_cross_entropy_with_logits(charge_copy, same_charges.float(), reduction="none")

        groups = None if distance is None else F.one_hot(distance.long(), 9)
        bond_term = _macro(_row_balance(bond_nll, pairs & occupancy, pairs & ~occupancy), groups)
        charge_term = _macro(_row_mean(charge_nll, condition.valid), groups)
        # A rare changed label should contribute even in a nearly identical seed.
        changed_term = _macro(_row_mean(bond_nll, known_bonds & ~same_bonds)
                              + _row_mean(charge_nll, known_charges & ~same_charges), groups)
        copy_term = _macro(_row_balance(bond_copy_nll, known_bonds & same_bonds, known_bonds & ~same_bonds)
                           + _row_balance(charge_copy_nll, known_charges & same_charges,
                                          known_charges & ~same_charges), groups)
        loss = bond_term + charge_term + .5 * changed_term + .25 * copy_term
        metrics = SeededBridgeMetrics(bond_term.detach(), charge_term.detach(), changed_term.detach(),
                                      copy_term.detach())
        return loss, metrics


def _row_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    selected = values.masked_fill(~mask, 0).flatten(1)
    counts = mask.flatten(1).sum(-1)
    return selected.sum(-1) / counts.clamp_min(1)


def _row_balance(values: torch.Tensor, first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    count = first.flatten(1).any(-1).int() + second.flatten(1).any(-1).int()
    return (_row_mean(values, first) + _row_mean(values, second)) / count.clamp_min(1)


def _macro(values: torch.Tensor, groups: torch.Tensor | None) -> torch.Tensor:
    if groups is None:
        return values.mean()
    counts = groups.sum(dim=0)
    means = (values[:, None] * groups).sum(dim=0) / counts.clamp_min(1)
    return means.sum() / counts.count_nonzero().clamp_min(1)
