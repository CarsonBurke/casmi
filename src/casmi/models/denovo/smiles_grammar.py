"""Incremental connected-SMILES constraints for the Writer vocabulary.

Aromatic and explicit bond orders are tracked separately so fused carbons and
charged aromatic heteroatoms use the same local hydrogen convention as RDKit.
Full aromaticity and chemical certification still happen on completed drawings.
"""

from functools import lru_cache

import numpy as np
import torch
from rdkit import Chem

from casmi.denovo.tokens import Vocab, token_element

# Upper bounds on local bond sums for the Writer's organic-subset vocabulary.
# The extra invalid boundary lets a lookup clamp safely without allowing overflow.
_ORDINARY_CAP = 12
_AROMATIC_CAP = 8
_BONDS = {"-": 1, "=": 2, "#": 3, ":": 4}


@lru_cache(maxsize=4)
def _atom_table(vocab: Vocab) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    aromatic = np.zeros(len(vocab.tokens), dtype=np.bool_)
    hydrogen = np.full((len(vocab.tokens), _ORDINARY_CAP + 1, _AROMATIC_CAP + 1), -1, dtype=np.int8)
    for i, token in enumerate(vocab.tokens):
        if token_element(token) in (None, "H"):
            continue
        atom_mol = Chem.MolFromSmiles(token, sanitize=False)
        if atom_mol is None or atom_mol.GetNumAtoms() != 1:
            raise ValueError(f"unrecognized Writer atom token {token!r}")
        atom = atom_mol.GetAtomWithIdx(0)
        aromatic[i] = atom.GetIsAromatic()
        # Atom property-cache valence uses the incident bond orders, aromatic
        # flag, element, charge and explicit H. A star computes this local rule
        # once for each token and neighborhood, without parsing sampled strings.
        for ordinary in range(_ORDINARY_CAP):
            for arom in range(_AROMATIC_CAP if aromatic[i] else 1):
                star = Chem.RWMol()
                star.AddAtom(Chem.Atom(atom))
                for bond_type, count in ((Chem.BondType.SINGLE, ordinary), (Chem.BondType.AROMATIC, arom)):
                    for _ in range(count):
                        neighbor = Chem.Atom(6)
                        neighbor.SetIsAromatic(bond_type == Chem.BondType.AROMATIC)
                        star.AddBond(0, star.AddAtom(neighbor), bond_type)
                center = star.GetAtomWithIdx(0)
                try:
                    center.UpdatePropertyCache(strict=True)
                except (Chem.AtomValenceException, Chem.KekulizeException):
                    continue
                hydrogen[i, ordinary, arom] = center.GetTotalNumHs()
    # Some aromatic valences become valid after more bonds. Admit such prefixes
    # and require final local validity for EOS.
    feasible = (hydrogen >= 0)[:, ::-1, ::-1]
    feasible = np.maximum.accumulate(np.maximum.accumulate(feasible, axis=1), axis=2)[:, ::-1, ::-1].copy()
    return aromatic, hydrogen, feasible


class SmilesGrammar:
    """Capture-safe branch, ring and per-atom valence state for a draw batch."""

    def __init__(self, vocab: Vocab, batch: int, length: int, device):
        size = len(vocab.tokens)

        def vec(shape, dtype=torch.int32):
            return torch.zeros(shape, device=device, dtype=dtype)

        self.eos = vocab.eos
        self.length = length
        self.open_branch = vocab.index.get("(", vocab.pad)
        self.close_branch = vocab.index.get(")", vocab.pad)
        self.has_open_branch = "(" in vocab.index
        self.has_close_branch = ")" in vocab.index
        aromatic, h, feasible = _atom_table(vocab)
        self.aromatic = torch.as_tensor(aromatic, device=device)
        self.hydrogen = torch.as_tensor(h, device=device)
        self.feasible = torch.as_tensor(feasible, device=device)
        self.is_atom = self.feasible[:, 0, 0]
        self.tokens = torch.arange(size, device=device)
        self.bond_tokens = torch.as_tensor([_BONDS.get(t, 0) for t in vocab.tokens],
                                           device=device, dtype=torch.int32)
        rings = [i for i, t in enumerate(vocab.tokens) if t.isdecimal() or t.startswith("%")]
        # Slot zero is a dummy for rows that sampled a non-ring token.
        self.ring_tokens = torch.as_tensor(rings, device=device, dtype=torch.long)
        self.ring_slots = vec(size)
        self.ring_slots[self.ring_tokens] = torch.arange(1, len(rings) + 1, device=device, dtype=torch.int32)
        self.row = torch.arange(batch, device=device)
        self.atom = vec(batch)
        self.n_atoms = vec(batch)
        self.atom_token = vec((batch, length + 1), torch.int64)
        self.ordinary = vec((batch, length + 1))
        self.arom = vec((batch, length + 1))
        self.edge_bits = vec((batch, length + 1, length // 64 + 1), torch.int64)
        self.depth = vec(batch)
        self.branches = vec((batch, length + 1))
        self.need_atom = vec(batch, torch.bool)
        self.pending = vec(batch)
        self.ring_atom = vec((batch, len(rings) + 1))
        self.ring_bond = vec((batch, len(rings) + 1))
        self.total_h = vec(batch)
        self.invalid_atoms = vec(batch)
        self.target_h = vec(batch)

    def reset(self, target_h: torch.Tensor) -> None:
        # Rows are populated before their first reference. Only these running
        # registers plus the sentinel and ring slots require blanket clearing.
        self.target_h.copy_(target_h)
        for state in (self.atom, self.n_atoms, self.depth, self.need_atom, self.pending, self.ring_atom,
                      self.total_h, self.invalid_atoms):
            state.zero_()

    def _fits(self, token, ordinary, arom):
        return self.feasible[token, ordinary.clamp(max=_ORDINARY_CAP), arom.clamp(max=_AROMATIC_CAP)]

    @staticmethod
    def _bond_order(left, right, explicit, aromatic):
        default = 1 + 3 * (aromatic[left] & aromatic[right]).to(explicit.dtype)
        return torch.where(explicit > 0, explicit, default)

    def mask(self, heavy_allowed: torch.Tensor, heavy_complete: torch.Tensor) -> torch.Tensor:
        current = self.atom.long()
        left = self.atom_token[self.row, current]
        ordinary = self.ordinary[self.row, current]
        arom = self.arom[self.row, current]
        have_atom = current > 0
        orders = self._bond_order(left[:, None], self.tokens[None],
                                  self.pending[:, None], self.aromatic)
        added_ordinary = torch.where(orders == 4, 0, orders)
        added_arom = (orders == 4).int()
        left_ok = self._fits(left[:, None], ordinary[:, None] + added_ordinary, arom[:, None] + added_arom)
        right_ok = self._fits(self.tokens[None], added_ordinary, added_arom)
        can_link = left_ok & right_ok
        active_atom = have_atom & ~self.need_atom & (self.pending == 0)
        valid = heavy_allowed & self.is_atom & torch.where(have_atom[:, None], can_link, True)
        valid &= self.n_atoms[:, None] < self.length
        if self.has_open_branch:
            valid[:, self.open_branch] = active_atom & ~heavy_complete
        if self.has_close_branch:
            valid[:, self.close_branch] = active_atom & (self.depth != 0)
        if self.ring_tokens.numel():
            ring_atom = self.ring_atom[:, 1:].long()
            ring_bond = self.ring_bond[:, 1:]
            pending = self.pending[:, None]
            right = self.atom_token[self.row[:, None], ring_atom]
            orders = self._bond_order(left[:, None], right, torch.where(ring_bond != 0, ring_bond, pending),
                                      self.aromatic)
            ordinary_add = torch.where(orders == 4, 0, orders)
            arom_add = (orders == 4).int()
            left_ok = self._fits(left[:, None], ordinary[:, None] + ordinary_add, arom[:, None] + arom_add)
            right_ok = self._fits(right, self.ordinary[self.row[:, None], ring_atom] + ordinary_add,
                                  self.arom[self.row[:, None], ring_atom] + arom_add)
            word = self.edge_bits[self.row[:, None], current[:, None], ring_atom // 64]
            present = ((word >> (ring_atom % 64)) & 1) != 0
            consistent = (pending == 0) | (ring_bond == 0) | (pending == ring_bond)
            close_ring = left_ok & right_ok & ~present & (ring_atom != current[:, None]) & consistent
            open_ring = (ring_atom == 0) & (~heavy_complete | (self.depth > 0))[:, None]
            valid[:, self.ring_tokens] = (have_atom & ~self.need_atom)[:, None] & torch.where(
                ring_atom != 0, close_ring, open_ring,
            )
        else:
            ring_atom = self.ring_atom[:, 1:]
        existing_endpoint = (ring_atom != 0) & (ring_atom != current[:, None])
        can_bond = have_atom & (self.pending == 0)
        can_bond &= ~heavy_complete | (~self.need_atom & ((self.depth > 0) | existing_endpoint.any(-1)))
        bond_ord = torch.where(self.bond_tokens == 4, 0, self.bond_tokens)
        bond_arom = (self.bond_tokens == 4).int()
        valid |= can_bond[:, None] & (self.bond_tokens != 0) & self._fits(
            left[:, None], ordinary[:, None] + bond_ord, arom[:, None] + bond_arom,
        )
        valid[:, self.eos] = (
            active_atom & (self.depth == 0) & (ring_atom == 0).all(-1)
            & heavy_complete & (self.invalid_atoms == 0) & (self.total_h == self.target_h)
        )
        return valid

    def _bond_update(self, left, right, order):
        """Update one potential edge per row, with order zero as a no-op."""
        left = left.long()
        right = right.long()
        active = order > 0
        aromatic = (order == 4).int()
        ordinary = torch.where(order == 4, 0, order)
        for first, second in ((left, right), (right, left)):
            i = (self.row, first)
            t = self.atom_token[i]
            old_ord = self.ordinary[i]
            old_arom = self.arom[i]
            new_ord = old_ord + ordinary
            new_arom = old_arom + aromatic
            old_h = self.hydrogen[t, old_ord, old_arom].int()
            new_h = self.hydrogen[t, new_ord, new_arom].int()
            self.total_h.add_(new_h.clamp_min(0) - old_h.clamp_min(0))
            self.invalid_atoms.add_((new_h < 0).int() - (old_h < 0).int())
            self.ordinary[i] = new_ord
            self.arom[i] = new_arom
            k = (self.row, first, second // 64)
            bit = active.long() << (second % 64)
            self.edge_bits[k] = self.edge_bits[k] | bit

    def advance(self, token: torch.Tensor, active: torch.Tensor) -> None:
        current = self.atom.long()
        is_atom = self.is_atom[token] & active
        open_branch = (token == self.open_branch) & active & self.has_open_branch
        close_branch = (token == self.close_branch) & active & self.has_close_branch
        ring_slot = self.ring_slots[token].long()
        is_ring = (ring_slot > 0) & active
        ring_index = (self.row, ring_slot)
        ring_end = self.ring_atom[ring_index].long()
        closing = is_ring & (ring_end > 0)
        new = (self.n_atoms + 1).clamp(max=self.length).long()
        new_atom = torch.where(is_atom, new, 0)
        i = (self.row, new_atom)
        self.atom_token[i] = torch.where(is_atom, token, 0)
        self.ordinary[i] = 0
        self.arom[i] = 0
        self.edge_bits[i] = 0
        new_h = self.hydrogen[token, 0, 0].int()
        self.total_h.add_(new_h.clamp_min(0) * is_atom)
        self.invalid_atoms.add_(((new_h < 0) & is_atom).int())

        right = torch.where(is_atom, new_atom, torch.where(closing, ring_end, 0))
        left_token = self.atom_token[self.row, current]
        right_token = self.atom_token[self.row, right]
        ring_bond = self.ring_bond[ring_index]
        explicit = torch.where(closing & (ring_bond != 0), ring_bond, self.pending)
        order = self._bond_order(left_token, right_token, explicit, self.aromatic)
        order = torch.where((right != 0) & (current != 0), order, 0)
        self._bond_update(current, right, order)

        self.ring_atom[ring_index] = torch.where(is_ring, torch.where(closing, 0, current),
                                                self.ring_atom[ring_index]).int()
        self.ring_bond[ring_index] = torch.where(is_ring, torch.where(closing, 0, self.pending), ring_bond)
        # Slot zero is unused, including branch stack reads when depth is zero.
        branch_slot = torch.where(open_branch, self.depth + 1, 0).long()
        self.branches[self.row, branch_slot] = current.int()
        branch = self.branches[self.row, self.depth.long()]
        self.atom.copy_(torch.where(is_atom, new_atom, torch.where(close_branch, branch, current)))
        self.n_atoms.add_(is_atom.int())
        self.depth.add_(open_branch.int() - close_branch.int())
        self.need_atom.copy_(open_branch | (self.need_atom & ~is_atom))
        bond = self.bond_tokens[token]
        self.pending.copy_(torch.where((bond > 0) & active, bond,
                                      torch.where(is_atom | is_ring, 0, self.pending)))
