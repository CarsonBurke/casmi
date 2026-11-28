"""SpecWorld editor for the formula-indexed discrete graph bridge."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass, fields, replace

import numpy as np
import torch
from numba import njit
from rdkit import rdBase
from torch import nn

from casmi.chem import ELEMENTS
from casmi.specworld.contracts import EditProposal, MolState, PhysicsOut, SpecAnalogState
from casmi.specworld.discrete_generator import MASK_BOND, MASK_CHARGE, DiscretePairformer
from casmi.specworld.discrete_projection import discrete_graph_readout
from casmi.specworld.generator import GeneratorRollout, _formula_slots


@dataclass(frozen=True)
class DiscreteDonors:
    """Admitted query donors in atomic-number order, zero-padded along atoms."""

    elements: torch.Tensor
    bonds: torch.Tensor
    charges: torch.Tensor
    hydrogens: torch.Tensor


def formula_hypothesis_counts(formulas: Sequence[Sequence[str]], cap: int, device: torch.device) -> torch.Tensor:
    width = min(cap, max(map(len, formulas), default=0))
    counts = np.zeros((len(formulas), width, len(ELEMENTS)), dtype=np.int32)
    for qid, menu in enumerate(formulas):
        for slot, formula in enumerate(menu[:width]):
            counts[qid, slot] = _formula_slots(formula)[1]
    return torch.as_tensor(counts, device=device)


@njit(cache=True, nogil=True)
def align_bridge(elements, donor_elements, donor_charges, donor_bonds):
    """Align each donor to known elemental slots. Mask every pair without a transferred bond."""
    batch, width = elements.shape
    mapping = np.full(donor_elements.shape, -1, np.int16)
    charges = np.zeros((batch, width), np.uint8)
    bonds = np.zeros((batch, width, width), np.uint8)
    for i in range(batch):
        for a in range(width):
            if not elements[i, a]:
                break
            charges[i, a] = MASK_CHARGE
            for b in range(a):
                bonds[i, a, b] = bonds[i, b, a] = MASK_BOND
        seeded = False
        for k in range(donor_elements.shape[1]):
            donor = donor_elements[i, k]
            if not donor[0]:
                continue
            # Both axes group atoms by Z. Tied atoms use the donor's native drawing order.
            query_slot = 0
            for a in range(len(donor)):
                if not donor[a]:
                    break
                while query_slot < width and elements[i, query_slot] and elements[i, query_slot] < donor[a]:
                    query_slot += 1
                if query_slot < width and donor[a] == elements[i, query_slot]:
                    mapping[i, k, a] = query_slot
                    query_slot += 1
            if seeded:
                continue
            seeded = True
            for a, u in enumerate(mapping[i, k]):
                if u < 0:
                    continue
                charges[i, u] = donor_charges[i, k, a]
                for b in range(a):
                    v, order = mapping[i, k, b], donor_bonds[i, k, a, b]
                    if v >= 0 and order:
                        bonds[i, u, v] = bonds[i, v, u] = order
    return mapping, bonds, charges



class DiscreteSpecWorldGenerator(nn.Module):
    """Serve a fitted Pairformer with the shared spectrum state and optional V4 donors."""

    def __init__(self, model: DiscretePairformer, *, steps: int = 3):
        super().__init__()
        if not 2 <= steps <= 4:
            raise ValueError("discrete generation requires two to four denoising steps")
        self.model = model
        self.steps = steps

    @torch.no_grad()
    def sample(
        self, spec: SpecAnalogState, formulas: Sequence[Sequence[str]], *, draws: int,
        posterior: torch.Tensor | None = None, donors: DiscreteDonors | None = None,
        generator: torch.Generator | None = None,
    ) -> GeneratorRollout:
        batch, device = len(formulas), spec.h_query.device
        if batch != len(spec.h_query) or draws < 1:
            raise ValueError("expected a formula menu per query and positive draw count")
        smiles = [[""] * draws for _ in formulas]
        ik14 = [[""] * draws for _ in formulas]
        keys = [[""] * draws for _ in formulas]
        formula_ids = np.full((batch, draws), -1, dtype=np.int64)
        hypotheses, owners, formula_indices, positions, assignment = [], [], [], [], []
        for query, menu in enumerate(formulas):
            for formula_id, formula in enumerate(menu[:draws]):
                atoms, counts = _formula_slots(formula)
                if 0 < len(atoms) <= self.model.max_atoms:
                    hypothesis = len(hypotheses)
                    hypotheses.append((atoms, counts))
                    owners.append(query)
                    formula_indices.append(formula_id)
                    for draw in range(formula_id, draws, len(menu)):
                        positions.append((query, draw))
                        assignment.append(hypothesis)
                        formula_ids[query, draw] = formula_id
        if not positions:
            return GeneratorRollout(smiles, ik14, keys, formula_ids)

        width = max(len(atoms) for atoms, _ in hypotheses)
        owner = torch.tensor(owners, device=device)
        atom_array = np.array([atoms + (0,) * (width - len(atoms)) for atoms, _ in hypotheses])
        elements = torch.as_tensor(atom_array, device=device)
        counts = torch.tensor([counts for _, counts in hypotheses], device=device)
        state = replace(spec, **{field.name: value[owner] for field in fields(spec)
                                 if (value := getattr(spec, field.name)) is not None})
        if posterior is not None:
            posterior = posterior.to(device)
            if posterior.ndim == 2 and posterior.shape[0] == batch and max(formula_indices) == 0:
                posterior = posterior[owner]
            elif posterior.ndim == 3 and posterior.shape[0] == batch and posterior.shape[1] > max(formula_indices):
                posterior = posterior[owner, torch.tensor(formula_indices, device=device)]
            else:
                raise ValueError("provide one bit posterior per query and formula hypothesis")
        donor_kwargs = {}
        if donors is not None:
            donor_arrays = {field.name: getattr(donors, field.name).detach().cpu().numpy()[owners]
                            for field in fields(donors)}
            assignment_array, bonds, charges = align_bridge(
                atom_array, donor_arrays["elements"], donor_arrays["charges"], donor_arrays["bonds"],
            )
            donor_kwargs = {f"donor_{name}": torch.as_tensor(value, device=device, dtype=torch.long)
                            for name, value in donor_arrays.items()}
            donor_kwargs.update(donor_to_query=torch.as_tensor(assignment_array, device=device),
                                bridge_bonds=torch.as_tensor(bonds, device=device, dtype=torch.long),
                                bridge_charges=torch.as_tensor(charges, device=device, dtype=torch.long))
        condition = self.model.condition(elements, counts, spec=state, posterior=posterior, **donor_kwargs)
        order = sorted(range(len(positions)), key=positions.__getitem__)
        index = torch.tensor([assignment[i] for i in order], device=device)
        condition = type(condition)(*(part[index] for part in condition))
        charge, bond = self.model.sample(condition, draws=1, steps=self.steps, generator=generator)
        charge, bond = charge[:, 0].float().cpu().numpy(), bond[:, 0].float().cpu().numpy()
        with rdBase.BlockLogs():
            for k, i in enumerate(order):
                query, draw = positions[i]
                atoms, formula = hypotheses[assignment[i]]
                n = len(atoms)
                drawing = discrete_graph_readout(atoms, formula, charge[k, :n], bond[k, :n, :n]).projected
                smiles[query][draw], ik14[query][draw], keys[query][draw] = drawing
        return GeneratorRollout(smiles, ik14, keys, formula_ids)

    def forward(
        self, spec: SpecAnalogState, seed_mol: MolState, seed_physics: PhysicsOut, *,
        target_formulas: Sequence[Sequence[str]], k_gen: int = 24,
        incumbent_keys: Sequence[Collection[str]] | None = None, query_valid: torch.Tensor | None = None,
        generator: torch.Generator | None = None, posterior: torch.Tensor | None = None,
        donors: DiscreteDonors | None = None,
    ) -> EditProposal:
        if not 16 <= k_gen <= 24:
            raise ValueError("the generated serving cap must be between 16 and 24")
        if query_valid is not None:
            if query_valid.shape != spec.peak_valid.shape[:1] or query_valid.dtype != torch.bool:
                raise ValueError("query_valid must contain one boolean per query")
            target_formulas = [menu if eligible else () for menu, eligible in
                               zip(target_formulas, query_valid.tolist(), strict=True)]
        rollout = self.sample(spec, target_formulas, draws=k_gen, posterior=posterior, donors=donors, generator=generator)
        return rollout.proposals(k_gen, spec.h_query.device, incumbent_keys)
