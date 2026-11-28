"""One-pass seed refinement with supervised keep decisions on observed labels."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from casmi.specworld.discrete_generator import MASK_BOND, MASK_CHARGE, _pair_mask
from casmi.specworld.seeded_bridge import SeededBridge


class _Readout(NamedTuple):
    charge: torch.Tensor
    bond: torch.Tensor
    charge_change: torch.Tensor
    bond_change: torch.Tensor


class _EditHead(nn.Module):
    def __init__(self, width: int, classes: int):
        super().__init__()
        self.transform = nn.Sequential(nn.Linear(width + classes + 1, 32), nn.SiLU())
        self.change = nn.Linear(32, 1)
        self.replacement = nn.Linear(32, classes)
        nn.init.constant_(self.change.bias, -4.)
        nn.init.zeros_(self.replacement.weight)
        nn.init.zeros_(self.replacement.bias)

    def forward(self, features, base, seed):
        encoded = F.one_hot(seed, num_classes=base.shape[-1] + 1).to(features.dtype)
        state = self.transform(torch.cat((features, encoded), dim=-1))
        return self.change(state).squeeze(-1).float(), base.float() + self.replacement(state).float()


class FixedPointBridge(nn.Module):
    """Score each observed label once and preserve it unless the edit logit clears a threshold.

    Fold the frozen field's neutral stage embedding into its atom features so
    the estimator has no time input, resampled state, or forced motion.
    """

    def __init__(self, field: SeededBridge):
        super().__init__()
        self.field = field.eval().requires_grad_(False)
        with torch.no_grad():
            neutral = next(field.parameters()).new_tensor([[0., 0., 0., 1.]])
            self.register_buffer("neutral_atom_bias", field.time(neutral)[0])
        self.head = nn.ModuleDict({"charge": _EditHead(field.width, 5), "bond": _EditHead(field.pair_width, 4)})

    def train(self, mode=True):
        super().train(mode)
        self.field.eval()
        return self

    def condition(self, *args, **kwargs):
        return self.field.condition(*args, **kwargs)

    @torch.no_grad()
    def features(self, condition):
        field = self.field
        atom = condition.atoms + field.charge(condition.charges) + self.neutral_atom_bias
        pair = field.bond(condition.bonds) + field.anchor(condition.bonds)
        for block in field.blocks:
            atom, pair = block(atom, pair, condition.valid)
        charge, bond = field.charge_out[0](atom), field.bond_out[0](pair)
        return charge, bond

    def _readout(self, features, condition):
        atom, pair = features
        charge_base = self.field.charge_out[1](atom)
        bond_base = self.field.bond_out[1](pair)
        bond_base = (bond_base + bond_base.transpose(1, 2)) * .5
        # Preserve the frozen field's occupancy and conditional bond-order scaling.
        presence = bond_base[..., :1]
        order = bond_base[..., 1:].float().log_softmax(-1).to(bond_base.dtype)
        bond_base = torch.cat((torch.zeros_like(presence), presence + order), dim=-1)
        charge_change, charge = self.head["charge"](atom, charge_base, condition.charges)
        bond_change, bond = self.head["bond"](pair, bond_base, condition.bonds)
        bond_change = (bond_change + bond_change.transpose(1, 2)) * .5
        bond = (bond + bond.transpose(1, 2)) * .5
        return _Readout(charge, bond, charge_change, bond_change)

    def change_scores(self, features, condition):
        out = self._readout(features, condition)
        atom_known = condition.valid & (condition.charges != MASK_CHARGE)
        pair_known = _pair_mask(condition.valid) & (condition.bonds != MASK_BOND)
        return (out.charge_change.masked_fill(~atom_known, -torch.inf),
                out.bond_change.masked_fill(~pair_known, -torch.inf))

    def predict(self, features, condition, thresholds=None):
        """Return categorical logits for one full graph. At threshold ties, keep."""
        out = self._readout(features, condition)
        threshold = 0. if thresholds is None else thresholds
        charge = _gated(out.charge, out.charge_change, condition.charges, threshold)
        bond = _gated(out.bond, out.bond_change, condition.bonds, threshold)
        return (charge.masked_fill(~condition.valid[..., None], 0.),
                bond.masked_fill(~_pair_mask(condition.valid)[..., None], 0.))

    def loss(self, features, condition, target_bonds, target_charges):
        """Estimate natural keep odds separately from the replacement distribution."""
        out = self._readout(features, condition)
        valid = _pair_mask(condition.valid)
        upper = torch.ones_like(valid[0]).triu(1) & valid
        charge = _label_loss(out.charge, out.charge_change, condition.charges, target_charges.long(), condition.valid)
        bond = _label_loss(out.bond, out.bond_change, condition.bonds, target_bonds.long(), upper)
        return charge + bond


def _gated(replacement, score, seed, threshold):
    classes = replacement.shape[-1]
    known = seed != classes
    anchor = F.one_hot(seed, classes + 1)[..., :-1].bool()
    alternatives = replacement.masked_fill(anchor, -torch.inf)
    alternatives = alternatives - alternatives.amax(dim=-1, keepdim=True)
    # Keep an exact threshold tie. Away from the tie, retain the decision margin.
    margin = score - threshold
    eps = torch.finfo(score.dtype).eps
    move = torch.where(margin <= 0., margin.clamp_max(-eps), margin.clamp_min(eps))
    logits = torch.where(anchor, 0., alternatives + move[..., None])
    return torch.where(known[..., None], logits, replacement)


def _label_loss(replacement, score, seed, target, valid):
    classes = replacement.shape[-1]
    known = valid & (seed != classes)
    change = known & (seed != target)
    gate = F.binary_cross_entropy_with_logits(score, change.float(), reduction="none")
    gate = gate.masked_fill(~known, 0.).sum() / known.sum().clamp_min(1)

    anchor = F.one_hot(seed, classes + 1)[..., :-1].bool()
    masked = replacement.masked_fill(anchor & change[..., None], -torch.inf)
    label = F.cross_entropy(masked.movedim(-1, 1), target, reduction="none")
    missing = valid & ~known
    edit_loss = label.masked_fill(~change, 0.).sum() / change.sum().clamp_min(1)
    fill_loss = label.masked_fill(~missing, 0.).sum() / missing.sum().clamp_min(1)
    return gate + edit_loss + fill_loss
