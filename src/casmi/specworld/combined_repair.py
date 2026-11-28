"""Preserve a complete seed or repair its whole graph in three supervised calls."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from casmi.chem import ELEMENT_INDEX
from casmi.specworld.discrete_generator import (
    MASK_BOND,
    MASK_CHARGE,
    BridgeCondition,
    _gumbel,
    _pair_mask,
    _symmetric,
)
from casmi.specworld.seeded_bridge import SeededBridge, SeededBridgeMetrics, _row_balance, _row_mean


class RepairCondition(NamedTuple):
    field: BridgeCondition
    complete: torch.Tensor


class RepairDraw(NamedTuple):
    charges: torch.Tensor
    bonds: torch.Tensor
    repair_charges: torch.Tensor
    repair_bonds: torch.Tensor
    keep: torch.Tensor


class _Field(NamedTuple):
    charges: torch.Tensor
    bonds: torch.Tensor
    atoms: torch.Tensor
    pairs: torch.Tensor


class _ChangeHead(nn.Module):
    def __init__(self, width: int, classes: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width + classes + 1, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.constant_(self.net[-1].bias, -4.)
        self.classes = classes

    def forward(self, features, anchor):
        encoded = F.one_hot(anchor, self.classes + 1).to(features.dtype)
        return self.net(torch.cat((features, encoded), dim=-1)).squeeze(-1).float()


class CombinedRepair(nn.Module):
    """Use a learned preservation decision and a joint alternative graph.

    Intermediate graph states are sampled from the current field in both fit
    and inference. The feature passed to the legacy time MLP measures realized
    deviation from the seed, independently of the evaluation number.
    """

    def __init__(self, parent: SeededBridge):
        super().__init__()
        self.field = parent
        self.charge_change = _ChangeHead(parent.width, MASK_CHARGE)
        self.bond_change = _ChangeHead(parent.pair_width, MASK_BOND)
        self.graph_change = nn.Sequential(nn.Linear(parent.width + 4, 64), nn.SiLU(), nn.Linear(64, 1))
        nn.init.constant_(self.graph_change[-1].bias, -2.)

    def condition(self, elements, formulas, **kwargs):
        field = self.field.condition(elements, formulas, **kwargs)
        pairs = _pair_mask(field.valid)
        known = (~field.valid | field.charges.ne(MASK_CHARGE)).all(1)
        known = known & (~pairs | field.bonds.ne(MASK_BOND)).all((1, 2))
        hydrogens = kwargs.get("seed_hydrogens")
        seed_elements = kwargs.get("seed_elements")
        if hydrogens is None or seed_elements is None:
            return RepairCondition(field, torch.zeros_like(known))
        complete = (seed_elements.eq(elements) | ~field.valid).all(1)
        complete = complete & (hydrogens.masked_fill(~field.valid, 0).sum(1) == formulas[:, ELEMENT_INDEX["H"]])
        return RepairCondition(field, complete & known)

    def _field(self, bonds, charges, condition):
        t = _progress(bonds, charges, condition)
        phase = torch.pi * t
        bias = self.field.time(torch.stack((t, t.square(), phase.sin(), phase.cos()), dim=-1))
        atom = condition.atoms + self.field.charge(charges) + bias[:, None]
        pair = self.field.bond(bonds) + self.field.anchor(condition.bonds)
        for block in self.field.blocks:
            atom, pair = block(atom, pair, condition.valid)
        atom, pair = self.field.charge_out[0](atom), self.field.bond_out[0](pair)
        charge = self.field.charge_out[1](atom)
        edge = self.field.bond_out[1](pair)
        edge = (edge + edge.transpose(1, 2)) * .5
        presence = edge[..., :1]
        order = edge[..., 1:].float().log_softmax(-1).to(edge.dtype)
        bond = torch.cat((torch.zeros_like(presence), presence + order), dim=-1)
        live = _pair_mask(condition.valid)
        charge, _ = self.field.copy_charge(charge, condition.charges, condition.valid & condition.charges.ne(MASK_CHARGE))
        bond, _ = self.field.copy_bond(bond, condition.bonds, live & condition.bonds.ne(MASK_BOND))
        return _Field(charge, bond, atom, pair)

    def _initial(self, condition):
        return self._field(condition.bonds, condition.charges, condition)

    def _keep(self, initial, condition):
        charge = self.charge_change(initial.atoms, condition.charges)
        bond = self.bond_change(initial.pairs, condition.bonds)
        bond = (bond + bond.transpose(1, 2)) * .5
        pairs, atoms = _observed(condition)
        atom_mass = charge.sigmoid().masked_fill(~atoms, 0.)
        pair_mass = bond.sigmoid().masked_fill(~pairs, 0.)
        stats = torch.stack((atom_mass.sum(1).log1p(), atom_mass.amax(1),
                             pair_mass.sum((1, 2)).log1p(), pair_mass.amax((1, 2))), dim=-1)
        pool = initial.atoms.masked_fill(~condition.valid[..., None], 0.).sum(1)
        pool = pool / condition.valid.sum(1, keepdim=True).clamp_min(1)
        graph = self.graph_change(torch.cat((pool, stats.to(pool.dtype)), dim=-1)).squeeze(-1).float()
        return graph, charge, bond, atoms, pairs

    @torch.no_grad()
    def keep_score(self, condition):
        """Score need for repair once per owner; incomplete seeds always repair."""
        seed = condition.field
        return self._keep(self._initial(seed), seed)[0].masked_fill(~condition.complete, torch.inf)

    @torch.no_grad()
    def _intermediate(self, condition, initial_charge, initial_bond, generator):
        b, n = condition.valid.shape
        device = condition.valid.device
        edge_order = _symmetric(torch.rand((b, n, n), device=device, generator=generator))
        atom_order = torch.rand((b, n), device=device, generator=generator)
        pairs, atoms = _pair_mask(condition.valid), condition.valid

        def reveal(charge, bond, fraction):
            e = (bond.float() + _symmetric(_gumbel(bond, generator))).argmax(-1)
            c = (charge.float() + _gumbel(charge, generator)).argmax(-1)
            return (torch.where(pairs & (edge_order < fraction), e, condition.bonds),
                    torch.where(atoms & (atom_order < fraction), c, condition.charges))

        bond, charge = reveal(initial_charge, initial_bond, 1 / 3)
        middle = self._field(bond, charge, condition)
        return reveal(middle.charges, middle.bonds, 2 / 3)

    def training_loss(self, target_bonds, target_charges, condition):
        """Use the live sampled trajectory and supervise preservation on its first features."""
        target_bonds, target_charges = target_bonds.long(), target_charges.long()
        seed = condition.field
        with torch.no_grad():
            initial = self._initial(seed)
            bonds, charges = self._intermediate(seed, initial.charges, initial.bonds, None)
        graph, atom_change, bond_change, seen_atoms, seen_pairs = self._keep(initial, seed)
        atom_diff = seed.charges.ne(target_charges)
        bond_diff = seed.bonds.ne(target_bonds)
        keep_atom = F.binary_cross_entropy_with_logits(atom_change, atom_diff.float(), reduction="none")
        keep_bond = F.binary_cross_entropy_with_logits(bond_change, bond_diff.float(), reduction="none")
        requires_repair = (~condition.complete | (atom_diff & seen_atoms).any(1)
                           | (bond_diff & seen_pairs).any((1, 2)))
        graph_nll = F.binary_cross_entropy_with_logits(graph, requires_repair.float())
        copy_nll = graph_nll + .25 * (_row_mean(keep_atom, seen_atoms) + _row_mean(keep_bond, seen_pairs)).mean()

        final = self._field(bonds, charges, seed)
        legal = _upper(seed.valid)
        occupancy = target_bonds.ne(0)
        bond_nll = F.cross_entropy(final.bonds.float().movedim(-1, 1), target_bonds, reduction="none")
        charge_nll = F.cross_entropy(final.charges.float().movedim(-1, 1), target_charges, reduction="none")
        bond_term = _row_balance(bond_nll, legal & occupancy, legal & ~occupancy).mean()
        charge_term = _row_mean(charge_nll, seed.valid).mean()
        edits = seen_pairs & bond_diff
        changed = (_row_mean(bond_nll, edits) + bond_nll.masked_fill(~edits, 0.).amax((1, 2))) * .5
        changed_term = (changed + _row_mean(charge_nll, seen_atoms & atom_diff)).mean()
        loss = bond_term + charge_term + .65 * changed_term + .30 * copy_nll
        return loss, SeededBridgeMetrics(*(v.detach() for v in (bond_term, charge_term, changed_term, copy_nll)))

    @torch.no_grad()
    def sample(self, condition, *, draws=16, steps=3, generator=None, thresholds=0., return_details=False):
        if draws < 1 or steps != 3:
            raise ValueError("combined repair requires positive draws and three field evaluations")
        seed = condition.field
        b, n = seed.valid.shape
        initial = self._initial(seed)
        keep = condition.complete & self._keep(initial, seed)[0].le(thresholds)
        repeat = BridgeCondition(*(part.repeat_interleave(draws, dim=0) for part in seed))
        bonds, charges = self._intermediate(repeat, initial.charges.repeat_interleave(draws, 0),
                                            initial.bonds.repeat_interleave(draws, 0), generator)
        repaired = self._field(bonds, charges, repeat)
        repair_c = repaired.charges.reshape(b, draws, n, MASK_CHARGE)
        repair_b = repaired.bonds.reshape(b, draws, n, n, MASK_BOND)
        seed_c = _incumbent(seed.charges, MASK_CHARGE, repair_c.dtype)
        seed_b = _incumbent(seed.bonds, MASK_BOND, repair_b.dtype)
        charge = torch.where(keep[:, None, None, None], seed_c[:, None], repair_c)
        bond = torch.where(keep[:, None, None, None, None], seed_b[:, None], repair_b)
        return RepairDraw(charge, bond, repair_c, repair_b, keep) if return_details else (charge, bond)


def _upper(valid):
    return _pair_mask(valid).triu(1)


def _observed(seed):
    return (_upper(seed.valid) & seed.bonds.ne(MASK_BOND), seed.valid & seed.charges.ne(MASK_CHARGE))


def _progress(bonds, charges, seed):
    """Fold actual graph-state displacement into the archived stage input's range."""
    changed = (_upper(seed.valid) & bonds.ne(seed.bonds)).sum((1, 2))
    changed = changed + (seed.valid & charges.ne(seed.charges)).sum(1)
    return -(2 / 3) * torch.expm1(-4. * changed / seed.valid.sum(1).clamp_min(1))


def _incumbent(labels, classes, dtype):
    return F.one_hot(labels, classes + 1)[..., :classes].to(dtype)
