"""Supervised conditional latent generation of all atom charges and bonds in one pass."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors
from torch import nn
from torch.nn import functional as F

from casmi.chem import ELEMENTS, metric_key_mol, parse_formula
from casmi.specworld.contracts import EditProposal, MolState, PhysicsOut, SpecAnalogState, SpecWorldConfig

_PERIODIC = Chem.GetPeriodicTable()
_ATOMIC = tuple(_PERIODIC.GetAtomicNumber(symbol) for symbol in ELEMENTS)
_BONDS = (None, Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC)
DEFAULT_CONFIG = SpecWorldConfig()


@lru_cache(maxsize=16384)
def _formula_slots(formula: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
    counts = parse_formula(formula)
    if not counts or set(counts).difference(ELEMENTS):
        return (), (0,) * len(ELEMENTS)
    vector = tuple(counts.get(e, 0) for e in ELEMENTS)
    atoms = tuple(z for z, count in sorted(zip(_ATOMIC, vector, strict=True)) if z != 1
                  for _ in range(count))
    return atoms, vector


def _drawing(atoms, charge, hydrogen, bonds, formula: tuple[int, ...]) -> tuple[str, str, str]:
    """Check connectivity and sanitize a full graph, then read both identity keys."""
    n = len(atoms)
    i, j = np.nonzero(np.triu(bonds, 1))
    if len(i) < n - 1:
        return "", "", ""
    graph = Chem.RWMol()
    aromatic = set()
    for left, right in zip(i, j, strict=True):
        if bonds[left, right] == 4:
            aromatic.update((left, right))
    for idx, (element, label, h) in enumerate(zip(atoms, charge, hydrogen, strict=True)):
        atom = Chem.Atom(element)
        atom.SetFormalCharge(int(label) - 2)
        if idx in aromatic:
            atom.SetIsAromatic(True)
            if element in (7, 15, 33):
                atom.SetNumExplicitHs(int(h))
        graph.AddAtom(atom)
    for left, right in zip(i, j, strict=True):
        graph.AddBond(int(left), int(right), _BONDS[bonds[left, right]])
    mol = graph.GetMol()
    if len(Chem.GetMolFrags(mol)) != 1 or Chem.SanitizeMol(mol, catchErrors=True):
        return "", "", ""
    if any(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms()):
        return "", "", ""
    counts = parse_formula(rdMolDescriptors.CalcMolFormula(mol))
    if set(counts).difference(ELEMENTS) or tuple(counts.get(e, 0) for e in ELEMENTS) != formula:
        return "", "", ""
    smiles = Chem.MolToSmiles(mol, isomericSmiles=False)
    ik14 = Chem.MolToInchiKey(mol)[:14]
    key = metric_key_mol(mol) if ik14 else None
    return (smiles, ik14, key) if key else ("", "", "")


@dataclass(frozen=True)
class GeneratorRollout:
    """Raw draw order, including failures and repeated graph identities."""

    smiles: list[list[str]]
    ik14: list[list[str]]
    keys: list[list[str]]
    formula_ids: np.ndarray
    parse_valid: np.ndarray | None = None
    formula_valid: np.ndarray | None = None
    completed: np.ndarray | None = None

    def issued_indices(self, cap: int, incumbent_keys: Sequence[Collection[str]] | None = None) -> np.ndarray:
        """Mark the first valid draw of each metric key, in sampler order."""
        if cap < 1 or (incumbent_keys is not None and len(incumbent_keys) != len(self.keys)):
            raise ValueError("invalid serving cap or incumbent keys")
        issued = np.zeros_like(self.formula_ids, dtype=bool)
        for b, row in enumerate(self.keys):
            seen = set() if incumbent_keys is None else set(incumbent_keys[b])
            slots = 0
            for draw, key in enumerate(row):
                if key and key not in seen:
                    issued[b, draw] = True
                    seen.add(key)
                    slots += 1
                    if slots == cap:
                        break
        return issued

    def proposals(self, cap: int, device: torch.device,
                  incumbent_keys: Sequence[Collection[str]] | None = None) -> EditProposal:
        smiles = []
        formula_ids = np.full((len(self.keys), cap), -1, dtype=np.int64)
        for b, draws in enumerate(self.issued_indices(cap, incumbent_keys)):
            chosen = np.flatnonzero(draws)
            smiles.append([self.smiles[b][i] for i in chosen] + [""] * (cap - len(chosen)))
            formula_ids[b, :len(chosen)] = self.formula_ids[b, chosen]
        groups = torch.from_numpy(formula_ids).to(device)
        valid = groups >= 0
        # The density of a latent draw does not give the probability of its decoded graph.
        return EditProposal(smiles, torch.full_like(groups, -1),
                            torch.zeros_like(groups, dtype=torch.float32).masked_fill(~valid, -torch.inf),
                            valid, formula_id=groups)


class _AtomBlock(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.GELU(),
                                 nn.Linear(4 * width, width))

    def forward(self, atoms: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, n, d = atoms.shape
        q, k, v = self.qkv(self.norm(atoms)).reshape(b, n, 3, self.heads, d // self.heads).permute(
            2, 0, 3, 1, 4,
        ).unbind()
        update = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None])
        atoms = atoms + self.out(update.transpose(1, 2).reshape(b, n, d))
        return atoms + self.mlp(atoms)


class SpecWorldGenerator(nn.Module):
    """Conditional graph VAE whose prior draws need one whole-graph decoder evaluation.

    The formula supplies all heavy-atom slots. Every pair of slots can bond,
    including pairs that close rings. A single continuous latent correlates
    choices across the molecule. Training uses an observed-graph posterior.
    """

    def __init__(self, cfg: SpecWorldConfig = DEFAULT_CONFIG, *, width: int = 128, layers: int = 6,
                 latent_dim: int = 64, max_atoms: int = 96):
        super().__init__()
        self.cfg, self.max_atoms, self.latent_dim = cfg, max_atoms, latent_dim
        self.atom = nn.Embedding(max(_ATOMIC) + 1, width, padding_idx=0)
        self.slot = nn.Embedding(max_atoms, width)
        self.formula = nn.Linear(len(ELEMENTS), width)
        self.query = nn.Linear(cfg.d_model, width)
        self.peak = nn.Linear(cfg.d_model, 2 * width)
        self.evidence = nn.Linear(5, 2 * width, bias=False)
        nn.init.zeros_(self.evidence.weight[:, -1])
        self.peak_query = nn.Linear(width, width)
        self.peak_read = nn.Linear(width, width)
        self.draw = nn.Linear(latent_dim, width)
        self.blocks = nn.ModuleList(_AtomBlock(width, 4) for _ in range(layers))
        self.last = nn.LayerNorm(width)
        self.atom_out = nn.Linear(width, 10)
        self.bond_out = nn.Linear(width, 2 * 5 * 16)
        self.bond_bias = nn.Parameter(torch.tensor([-2., 0., 0., 0., 0.]))
        self.posterior_atom = nn.Linear(5 * width + 10, width)
        self.posterior_block = _AtomBlock(width, 4)
        self.posterior = nn.Linear(width, 2 * latent_dim)

    def condition(self, spec: SpecAnalogState, elements: torch.Tensor, formulas: torch.Tensor,
                  residual: torch.Tensor | None = None) -> torch.Tensor:
        """Pool peak evidence into formula atom slots once, shared by all draws using the formula."""
        atoms = self.atom(elements) + self.slot.weight[:elements.shape[-1]]
        atoms = atoms + (self.formula(formulas.float().asinh()) + self.query(spec.h_query))[:, None]
        if not spec.h_peak.shape[1]:
            return atoms
        if residual is None:
            residual = torch.zeros_like(spec.peak_intensity)
        mask = spec.peak_valid[..., None]
        ev = torch.cat((spec.peak_shift_ev, residual.unsqueeze(-1)), dim=-1).masked_fill(~mask, 0)
        keys, values = (self.peak(spec.h_peak.masked_fill(~mask, 0)) + self.evidence(ev)).chunk(2, dim=-1)
        peak = F.scaled_dot_product_attention(self.peak_query(atoms)[:, None], keys[:, None], values[:, None],
                                             attn_mask=mask[:, None].transpose(-1, -2)).squeeze(1)
        return atoms + self.peak_read(peak)

    def decode(self, condition: torch.Tensor, mask: torch.Tensor, latent: torch.Tensor):
        """Predict all edges simultaneously. Bond logits are exactly symmetric."""
        atoms = condition + self.draw(latent)[:, None]
        for block in self.blocks:
            atoms = block(atoms, mask)
        atoms = self.last(atoms)
        n = atoms.shape[1]
        charge, hydrogen = self.atom_out(atoms).chunk(2, dim=-1)
        left, right = self.bond_out(atoms).reshape(-1, n, 2, 5, 16).permute(2, 0, 3, 1, 4).unbind()
        affinity = left @ right.transpose(-1, -2)
        edges = ((affinity + affinity.transpose(-1, -2)) * 0.125).permute(0, 2, 3, 1)
        edges = edges + self.bond_bias
        return charge, hydrogen, edges

    def objective(self, spec: SpecAnalogState, elements: torch.Tensor, formulas: torch.Tensor,
                  atom_labels: torch.Tensor, bonds: torch.Tensor, *, hydrogens: torch.Tensor | None = None,
                  latent_noise: torch.Tensor | None = None, kl_weight: float = 0.01,
                  residual: torch.Tensor | None = None) -> torch.Tensor:
        condition = self.condition(spec, elements, formulas, residual)
        mask = elements.ne(0)
        targets = F.one_hot(bonds.long(), len(_BONDS)).to(condition.dtype)
        real_atoms = condition.masked_fill(~mask[..., None], 0)
        neighborhood = (targets.transpose(1, -1) @ real_atoms[:, None]).transpose(1, 2).flatten(-2)
        neighborhood = neighborhood / mask.sum(-1).clamp_min(1).sqrt()[:, None, None]
        charge = F.one_hot(atom_labels.long(), 5)
        h = F.one_hot(hydrogens.long(), 5) if hydrogens is not None else torch.zeros_like(charge)
        posterior = self.posterior_atom(torch.cat((neighborhood, charge, h), dim=-1)) + condition
        posterior = self.posterior_block(posterior, mask).masked_fill(~mask[..., None], 0)
        mu, logvar = self.posterior(posterior.sum(1) / mask.sum(1, keepdim=True).clamp_min(1)).float().chunk(2, dim=-1)
        noise = torch.randn_like(mu) if latent_noise is None else latent_noise
        charge_logits, h_logits, edge_logits = self.decode(condition, mask, mu + noise * (0.5 * logvar).exp())
        n = mask.shape[-1]
        pairs = torch.ones((n, n), device=mask.device, dtype=torch.bool).triu(1)
        pairs = pairs & mask[:, :, None] & mask[:, None, :]
        bonded = bonds.ne(0)
        edge_logits = edge_logits.float()
        presence = F.binary_cross_entropy_with_logits(edge_logits[..., 0], bonded.float(), reduction="none")
        order = F.cross_entropy(edge_logits[..., 1:].permute(0, 3, 1, 2), (bonds.long() - 1).clamp_min(0),
                                reduction="none")
        connected = pairs & bonded
        loss = (presence * pairs).sum() / pairs.sum().clamp_min(1)
        loss = loss + (order * connected).sum() / connected.sum().clamp_min(1)
        charge_loss = F.cross_entropy(charge_logits.float().transpose(1, 2), atom_labels.long(), reduction="none")
        if hydrogens is not None:
            charge_loss = charge_loss + F.cross_entropy(h_logits.float().transpose(1, 2), hydrogens.long(),
                                                        reduction="none")
        kl = (mu.square() + logvar.exp() - logvar - 1).mean(0) * 0.5
        return loss + (charge_loss * mask).sum() / mask.sum().clamp_min(1) + kl_weight * kl.clamp_min(0.1).sum()

    @torch.no_grad()
    def sample(self, spec: SpecAnalogState, formulas: Sequence[Sequence[str]], *, draws: int = 48,
               residual: torch.Tensor | None = None, generator: torch.Generator | None = None) -> GeneratorRollout:
        """Assign round-robin draws to supplied formula hypotheses and decode them in one batch."""
        batch, device = spec.h_query.shape[0], spec.h_query.device
        if len(formulas) != batch or draws < 1:
            raise ValueError("expected one target formula menu per query and a positive draw budget")
        formula_ids = np.full((batch, draws), -1, dtype=np.int64)
        smiles = [[""] * draws for _ in range(batch)]
        ik14 = [[""] * draws for _ in range(batch)]
        keys = [[""] * draws for _ in range(batch)]
        hypotheses, owners, positions, slot_ids = [], [], [], []
        for b, menu in enumerate(formulas):
            for f, formula in enumerate(menu[:draws]):
                slots, counts = _formula_slots(formula)
                if 0 < len(slots) <= self.max_atoms:
                    cell = len(hypotheses)
                    hypotheses.append((slots, counts))
                    owners.append(b)
                    for draw in range(f, draws, len(menu)):
                        slot_ids.append(cell)
                        positions.append((b, draw))
                        formula_ids[b, draw] = f
        if not positions:
            return GeneratorRollout(smiles, ik14, keys, formula_ids)
        # Preserve raw draw order when assigning latent noise and when recording attempts.
        order = sorted(range(len(positions)), key=positions.__getitem__)
        assignment = torch.tensor([slot_ids[i] for i in order], device=device)
        owner = torch.tensor(owners, device=device)
        width = min(self.max_atoms, 8 * ((max(len(slots) for slots, _ in hypotheses) + 7) // 8))
        elements = torch.tensor([slots + (0,) * (width - len(slots)) for slots, _ in hypotheses], device=device)
        counts = torch.tensor([c for _, c in hypotheses], device=device)
        cond_spec = SpecAnalogState(spec.h_peak[owner], spec.h_query[owner], spec.phi_query[owner],
                                    spec.peak_shift_ev[owner], spec.peak_valid[owner], spec.peak_mz[owner],
                                    spec.peak_intensity[owner], spec.precursor_mz[owner])
        condition = self.condition(cond_spec, elements, counts, None if residual is None else residual[owner])
        noise = torch.randn(len(positions), self.latent_dim, device=device, generator=generator)
        charge, hydrogen, bonds = self.decode(condition[assignment], elements[assignment] != 0, noise)
        nodes = torch.stack((charge.argmax(-1), hydrogen.argmax(-1)), dim=1).to(torch.uint8)
        edges = (bonds[..., 1:].argmax(-1) + 1).masked_fill(bonds[..., 0] <= 0, 0)
        packed = torch.cat((nodes.flatten(1), edges.flatten(1).to(torch.uint8)), dim=1).cpu().numpy()
        checked = {}
        with rdBase.BlockLogs():
            for row, placement in zip(packed, order, strict=True):
                b, draw = positions[placement]
                atoms, formula = hypotheses[slot_ids[placement]]
                n = len(atoms)
                c, h = row[:width][:n], row[width:2 * width][:n]
                e = row[2 * width:].reshape(width, width)[:n, :n]
                signature = (formula, c.tobytes(), h.tobytes(), e.tobytes())
                found = checked.get(signature)
                if found is None:
                    found = checked[signature] = _drawing(atoms, c, h, e, formula)
                smiles[b][draw], ik14[b][draw], keys[b][draw] = found
        return GeneratorRollout(smiles, ik14, keys, formula_ids)

    def forward(self, spec: SpecAnalogState, seed_mol: MolState, seed_physics: PhysicsOut, *,
                target_formulas: Sequence[Sequence[str]], k_gen: int = 24,
                incumbent_keys: Sequence[Collection[str]] | None = None,
                query_valid: torch.Tensor | None = None, generator: torch.Generator | None = None) -> EditProposal:
        if not 16 <= k_gen <= 24:
            raise ValueError("the generated serving cap must be between 16 and 24")
        if query_valid is not None:
            if query_valid.shape != spec.peak_valid.shape[:1] or query_valid.dtype != torch.bool:
                raise ValueError("query_valid must contain one boolean per query")
            target_formulas = [
                menu if eligible else () for menu, eligible in zip(target_formulas, query_valid.tolist(), strict=True)
            ]
        scores = (seed_physics.ll_2cut + seed_physics.ll_unexplained).masked_fill(~seed_mol.cand_valid, -torch.inf)
        residual = None
        if scores.shape[1]:
            best = scores.argmax(1)
            residual = seed_physics.peak_residual[torch.arange(len(best), device=best.device), best]
            residual = residual.masked_fill(~seed_mol.cand_valid.any(1, keepdim=True), 0)
        rollout = self.sample(spec, target_formulas, residual=residual, generator=generator)
        return rollout.proposals(k_gen, spec.h_query.device, incumbent_keys)
