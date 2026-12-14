from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
from rdkit import Chem

from casmi.models.writer.vocab import HEAVY, HEAVY_INDEX, Vocab, token_element

_ORDINARY_CAP = 12
_AROMATIC_CAP = 8
_BONDS = {"-": 1, "=": 2, "#": 3, ":": 4}


@lru_cache(maxsize=8)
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
    feasible = (hydrogen >= 0)[:, ::-1, ::-1]
    feasible = np.maximum.accumulate(np.maximum.accumulate(feasible, axis=1), axis=2)[:, ::-1, ::-1].copy()
    return aromatic, hydrogen, feasible


@lru_cache(maxsize=8)
def _constrained_tables(vocab: Vocab) -> dict[str, np.ndarray]:
    aromatic, hydrogen, _ = _atom_table(vocab)
    hydrogen = hydrogen.copy()
    o_idx = np.arange(_ORDINARY_CAP + 1)[:, None]
    a_idx = np.arange(_AROMATIC_CAP + 1)[None, :]
    bad_arom = (a_idx == 0) | ((o_idx + a_idx) < 2)
    hydrogen[aromatic] = np.where(bad_arom, -1, hydrogen[aromatic])
    feasible = (hydrogen >= 0)[:, ::-1, ::-1]
    feasible = np.maximum.accumulate(np.maximum.accumulate(feasible, axis=1), axis=2)[:, ::-1, ::-1].copy()
    v = len(vocab.tokens)
    n_heavy = len(HEAVY)

    charge = np.zeros(v, dtype=np.int32)
    token_heavy_idx = np.full(v, -1, dtype=np.int32)
    for i, tok in enumerate(vocab.tokens):
        elem = token_element(tok)
        if elem in (None, "H"):
            continue
        token_heavy_idx[i] = HEAVY_INDEX[elem]
        mol = Chem.MolFromSmiles(tok, sanitize=False)
        if mol is None or mol.GetNumAtoms() != 1:
            raise ValueError(f"unrecognized Writer atom token {tok!r}")
        charge[i] = int(mol.GetAtomWithIdx(0).GetFormalCharge())

    o_grid = np.arange(_ORDINARY_CAP + 1, dtype=np.int32)[None, :, None]
    a_grid = np.arange(_AROMATIC_CAP + 1, dtype=np.int32)[None, None, :]
    valid_h = hydrogen >= 0

    h_pos = np.where(valid_h, hydrogen.astype(np.int32), 127)
    min_h = np.minimum.accumulate(np.minimum.accumulate(h_pos[:, ::-1, ::-1], axis=1), axis=2)[:, ::-1, ::-1]
    min_future_h = np.where(feasible, min_h, 0).astype(np.int32)

    h_abs = np.where(valid_h, hydrogen.astype(np.int32) + o_grid + a_grid, -127)
    max_abs = np.maximum.accumulate(np.maximum.accumulate(h_abs[:, ::-1, ::-1], axis=1), axis=2)[:, ::-1, ::-1]
    h_plus_d_max = np.where(feasible, max_abs - o_grid - a_grid, 0).astype(np.int32)

    elem_h_plus_d_max = np.zeros(n_heavy, dtype=np.int32)
    elem_min_h = np.full(n_heavy, 127, dtype=np.int32)
    elem_max_pos_q = np.zeros(n_heavy, dtype=np.int32)
    elem_max_neg_q = np.zeros(n_heavy, dtype=np.int32)
    for i in range(v):
        ei = token_heavy_idx[i]
        if ei < 0 or not feasible[i, 0, 0]:
            continue
        elem_h_plus_d_max[ei] = max(int(elem_h_plus_d_max[ei]), int(h_plus_d_max[i, 0, 0]))
        elem_min_h[ei] = min(int(elem_min_h[ei]), int(min_future_h[i, 0, 0]))
        if charge[i] > 0:
            elem_max_pos_q[ei] = max(int(elem_max_pos_q[ei]), int(charge[i]))
        if charge[i] < 0:
            elem_max_neg_q[ei] = max(int(elem_max_neg_q[ei]), int(-charge[i]))
    elem_min_h = np.where(elem_min_h == 127, 0, elem_min_h).astype(np.int32)

    return {
        "aromatic": aromatic,
        "hydrogen": hydrogen,
        "feasible": feasible,
        "charge": charge,
        "min_future_h": min_future_h,
        "h_plus_d_max": h_plus_d_max,
        "elem_h_plus_d_max": elem_h_plus_d_max,
        "elem_min_h": elem_min_h,
        "elem_max_pos_q": elem_max_pos_q,
        "elem_max_neg_q": elem_max_neg_q,
    }


class FormulaConstrainedGrammar:
    def __init__(
        self,
        vocab: Vocab,
        batch: int,
        length: int,
        device: torch.device | str,
        *,
        enable_h_lookahead: bool = True,
        enable_charge_lookahead: bool = True,
        enable_length_lookahead: bool = True,
    ):
        size = len(vocab.tokens)

        def vec(shape, dtype=torch.int32):
            return torch.zeros(shape, device=device, dtype=dtype)

        self.vocab = vocab
        self.eos = vocab.eos
        self.length = length
        self.enable_h_lookahead = bool(enable_h_lookahead)
        self.enable_charge_lookahead = bool(enable_charge_lookahead)
        self.enable_length_lookahead = bool(enable_length_lookahead)

        self.open_branch = vocab.index.get("(", vocab.pad)
        self.close_branch = vocab.index.get(")", vocab.pad)
        self.has_open_branch = "(" in vocab.index
        self.has_close_branch = ")" in vocab.index

        tables = _constrained_tables(vocab)
        self.aromatic = torch.as_tensor(tables["aromatic"], device=device)
        self.hydrogen = torch.as_tensor(tables["hydrogen"], device=device)
        self.feasible = torch.as_tensor(tables["feasible"], device=device)
        self.charge = torch.as_tensor(tables["charge"], device=device)
        self.min_future_h = torch.as_tensor(tables["min_future_h"], device=device)
        self.h_plus_d_max = torch.as_tensor(tables["h_plus_d_max"], device=device)
        self.elem_h_plus_d_max = torch.as_tensor(tables["elem_h_plus_d_max"], device=device)
        self.elem_min_h = torch.as_tensor(tables["elem_min_h"], device=device)
        self.elem_max_pos_q = torch.as_tensor(tables["elem_max_pos_q"], device=device)
        self.elem_max_neg_q = torch.as_tensor(tables["elem_max_neg_q"], device=device)
        self.token_atoms = torch.as_tensor(vocab.atoms(), device=device, dtype=torch.int32)

        self.is_atom = self.feasible[:, 0, 0]
        self.tokens = torch.arange(size, device=device)
        self.bond_tokens = torch.as_tensor(
            [_BONDS.get(t, 0) for t in vocab.tokens], device=device, dtype=torch.int32
        )
        rings = [i for i, t in enumerate(vocab.tokens) if t.isdecimal() or t.startswith("%")]
        self.ring_tokens = torch.as_tensor(rings, device=device, dtype=torch.long)
        self.ring_slots = vec(size)
        if rings:
            self.ring_slots[self.ring_tokens] = torch.arange(1, len(rings) + 1, device=device, dtype=torch.int32)

        self.row = torch.arange(batch, device=device)
        self.atom = vec(batch)
        self.n_atoms = vec(batch)
        self.atom_token = vec((batch, length + 1), torch.int64)
        self.ordinary = vec((batch, length + 1))
        self.arom = vec((batch, length + 1))
        self.edge_bits = vec((batch, length + 1, length // 64 + 1), torch.int64)
        self.ref_count = vec((batch, length + 1))
        self.depth = vec(batch)
        self.branches = vec((batch, length + 1))
        self.need_atom = vec(batch, torch.bool)
        self.pending = vec(batch)
        self.ring_atom = vec((batch, len(rings) + 1))
        self.ring_bond = vec((batch, len(rings) + 1))

        self.total_h = vec(batch)
        self.invalid_atoms = vec(batch)
        self.sealed_h = vec(batch)
        self.open_min_h = vec(batch)
        self.open_h_plus_d = vec(batch)
        self.open_rings = vec(batch)
        self.ring_bond_extra = vec(batch)
        self.net_charge = vec(batch)
        self.target_h = vec(batch)
        self.target_charge = vec(batch)
        self._zero_i32 = vec(())
        self._zero_i64 = vec((), torch.int64)

    def reset(self, target_h: torch.Tensor, target_charge: torch.Tensor | None = None) -> None:
        self.target_h.copy_(target_h)
        if target_charge is None:
            self.target_charge.zero_()
        else:
            self.target_charge.copy_(target_charge)
        for state in (
            self.atom,
            self.n_atoms,
            self.ref_count,
            self.depth,
            self.need_atom,
            self.pending,
            self.ring_atom,
            self.ring_bond,
            self.total_h,
            self.invalid_atoms,
            self.sealed_h,
            self.open_min_h,
            self.open_h_plus_d,
            self.open_rings,
            self.ring_bond_extra,
            self.net_charge,
        ):
            state.zero_()

    def _fits(self, token: torch.Tensor, ordinary: torch.Tensor, arom: torch.Tensor) -> torch.Tensor:
        return self.feasible[token, ordinary.clamp(max=_ORDINARY_CAP), arom.clamp(max=_AROMATIC_CAP)]

    def _h_at(self, token: torch.Tensor, ordinary: torch.Tensor, arom: torch.Tensor) -> torch.Tensor:
        return self.hydrogen[token, ordinary.clamp(max=_ORDINARY_CAP), arom.clamp(max=_AROMATIC_CAP)].int()

    def _min_h_at(self, token: torch.Tensor, ordinary: torch.Tensor, arom: torch.Tensor) -> torch.Tensor:
        return self.min_future_h[token, ordinary.clamp(max=_ORDINARY_CAP), arom.clamp(max=_AROMATIC_CAP)]

    def _hpd_at(self, token: torch.Tensor, ordinary: torch.Tensor, arom: torch.Tensor) -> torch.Tensor:
        return self.h_plus_d_max[token, ordinary.clamp(max=_ORDINARY_CAP), arom.clamp(max=_AROMATIC_CAP)]

    @staticmethod
    def _bond_order(
        left: torch.Tensor, right: torch.Tensor, explicit: torch.Tensor, aromatic: torch.Tensor
    ) -> torch.Tensor:
        default = 1 + 3 * (aromatic[left] & aromatic[right]).to(explicit.dtype)
        return torch.where(explicit > 0, explicit, default)

    @staticmethod
    def _extra_bond_deg(order: torch.Tensor) -> torch.Tensor:
        ord_part = torch.where(order == 4, 1, order)
        return 2 * (ord_part - 1).clamp_min(0)

    def mask(
        self,
        heavy_allowed: torch.Tensor,
        heavy_complete: torch.Tensor,
        remaining: torch.Tensor | None = None,
        pos: torch.Tensor | int | None = None,
    ) -> torch.Tensor:
        current = self.atom.long()
        left = self.atom_token[self.row, current]
        ordinary = self.ordinary[self.row, current]
        arom = self.arom[self.row, current]
        cur_ref = self.ref_count[self.row, current]
        have_atom = current > 0
        active_atom = have_atom & ~self.need_atom & (self.pending == 0)

        use_rem = remaining is not None
        if use_rem:
            rem_i = remaining.to(torch.int32)
            rem_heavy = rem_i.sum(-1)
            rem_hpd = (rem_i * self.elem_h_plus_d_max[None]).sum(-1)
            rem_min_h = (rem_i * self.elem_min_h[None]).sum(-1)
            rem_pos_q = (rem_i * self.elem_max_pos_q[None]).sum(-1)
            rem_neg_q = (rem_i * self.elem_max_neg_q[None]).sum(-1)
            tok_hpd = (self.token_atoms * self.elem_h_plus_d_max[None]).sum(-1)
            tok_min_h = (self.token_atoms * self.elem_min_h[None]).sum(-1)
            tok_pos_q = (self.token_atoms * self.elem_max_pos_q[None]).sum(-1)
            tok_neg_q = (self.token_atoms * self.elem_max_neg_q[None]).sum(-1)
        else:
            rem_heavy = rem_hpd = rem_min_h = rem_pos_q = rem_neg_q = None
            tok_hpd = tok_min_h = tok_pos_q = tok_neg_q = None

        cur_min_h = torch.where(have_atom, self._min_h_at(left, ordinary, arom), 0)
        cur_hpd = torch.where(have_atom, self._hpd_at(left, ordinary, arom), 0)

        orders = self._bond_order(left[:, None], self.tokens[None], self.pending[:, None], self.aromatic)
        added_ord = torch.where(orders == 4, 0, orders)
        added_arom = (orders == 4).int()
        left_ord_after = ordinary[:, None] + added_ord
        left_arom_after = arom[:, None] + added_arom
        left_ok = self._fits(left[:, None], left_ord_after, left_arom_after)
        right_ok = self._fits(self.tokens[None], added_ord, added_arom)
        can_link = left_ok & right_ok

        seals_cur = have_atom & (cur_ref == 1)
        left_h_after = self._h_at(left[:, None], left_ord_after, left_arom_after)
        seal_valid = ~seals_cur[:, None] | (left_h_after >= 0)

        valid = heavy_allowed & self.is_atom & torch.where(have_atom[:, None], can_link & seal_valid, True)
        valid &= self.n_atoms[:, None] < self.length

        if use_rem and self.enable_h_lookahead:
            right_ord = torch.where(have_atom[:, None], added_ord, 0)
            right_arom = torch.where(have_atom[:, None], added_arom, 0)
            right_h = self._h_at(self.tokens[None], right_ord, right_arom)
            right_min_h = self._min_h_at(self.tokens[None], right_ord, right_arom)
            right_hpd = self._hpd_at(self.tokens[None], right_ord, right_arom)

            left_h_old = torch.where(have_atom, self._h_at(left, ordinary, arom), 0)
            left_min_h_after = self._min_h_at(left[:, None], left_ord_after, left_arom_after)
            left_hpd_after = self._hpd_at(left[:, None], left_ord_after, left_arom_after)

            sealed_h_after = self.sealed_h[:, None] + torch.where(seals_cur[:, None], left_h_after.clamp_min(0), 0)
            open_min_h_after = (
                self.open_min_h[:, None]
                - cur_min_h[:, None]
                + torch.where(have_atom[:, None] & ~seals_cur[:, None], left_min_h_after, 0)
                + right_min_h
            )
            open_hpd_after = (
                self.open_h_plus_d[:, None]
                - cur_hpd[:, None]
                + torch.where(have_atom[:, None] & ~seals_cur[:, None], left_hpd_after, 0)
                + right_hpd
            )
            rem_heavy_after = (rem_heavy - 1).clamp_min(0)[:, None]
            rem_hpd_after = rem_hpd[:, None] - tok_hpd[None]
            rem_min_h_after = rem_min_h[:, None] - tok_min_h[None]

            h_min_atom = sealed_h_after + open_min_h_after + rem_min_h_after
            min_edges_atom = rem_heavy_after + self.open_rings[:, None]
            h_max_atom = (
                sealed_h_after + open_hpd_after + rem_hpd_after - 2 * min_edges_atom - self.ring_bond_extra[:, None]
            )
            valid &= (h_min_atom <= self.target_h[:, None]) & (h_max_atom >= self.target_h[:, None])

            is_terminal_atom = (rem_heavy == 1) & (self.open_rings == 0) & (self.depth == 0)
            atom_total_h_after = (
                self.total_h[:, None]
                + torch.where(have_atom[:, None], left_h_after.clamp_min(0) - left_h_old.clamp_min(0)[:, None], 0)
                + right_h.clamp_min(0)
            )
            atom_invalid_after = (
                self.invalid_atoms[:, None]
                + torch.where(have_atom[:, None], (left_h_after < 0).int() - (left_h_old < 0).int()[:, None], 0)
                + (right_h < 0).int()
            )
            valid &= ~is_terminal_atom[:, None] | (
                (atom_total_h_after == self.target_h[:, None]) & (atom_invalid_after == 0)
            )

        if use_rem and self.enable_charge_lookahead:
            q_after = self.net_charge[:, None] + self.charge[None]
            rem_pos_after = rem_pos_q[:, None] - tok_pos_q[None]
            rem_neg_after = rem_neg_q[:, None] - tok_neg_q[None]
            valid &= (q_after + rem_pos_after >= self.target_charge[:, None]) & (
                q_after - rem_neg_after <= self.target_charge[:, None]
            )

        if self.has_open_branch:
            open_ok = active_atom & ~heavy_complete
            if use_rem and self.enable_length_lookahead and pos is not None:
                rem_slots = (self.length - 1) - pos
                open_ok = open_ok & (rem_heavy + (self.depth + 1) + self.open_rings + 1 <= rem_slots)
            valid[:, self.open_branch] = open_ok

        if self.has_close_branch:
            cur_h = self._h_at(left, ordinary, arom)
            close_seals = cur_ref == 1
            close_ok = active_atom & (self.depth != 0) & (~close_seals | (cur_h >= 0))
            if use_rem and self.enable_h_lookahead:
                sealed_after = self.sealed_h + torch.where(close_seals, cur_h.clamp_min(0), 0)
                open_min_after = self.open_min_h - torch.where(close_seals, cur_min_h, 0)
                open_hpd_after = self.open_h_plus_d - torch.where(close_seals, cur_hpd, 0)
                h_min_close = sealed_after + open_min_after + rem_min_h
                min_edges_close = rem_heavy + self.open_rings
                h_max_close = sealed_after + open_hpd_after + rem_hpd - 2 * min_edges_close - self.ring_bond_extra
                close_ok = close_ok & (h_min_close <= self.target_h) & (h_max_close >= self.target_h)
                is_terminal_close = (rem_heavy == 0) & (self.open_rings == 0) & (self.depth == 1)
                close_ok = close_ok & (
                    ~is_terminal_close | ((self.total_h == self.target_h) & (self.invalid_atoms == 0))
                )
            valid[:, self.close_branch] = close_ok

        if self.ring_tokens.numel():
            ring_atom = self.ring_atom[:, 1:].long()
            ring_bond = self.ring_bond[:, 1:]
            pending = self.pending[:, None]
            right = self.atom_token[self.row[:, None], ring_atom]
            r_ord_old = self.ordinary[self.row[:, None], ring_atom]
            r_arom_old = self.arom[self.row[:, None], ring_atom]
            r_ref = self.ref_count[self.row[:, None], ring_atom]

            eff_explicit = torch.where(ring_bond != 0, ring_bond, pending)
            r_orders = self._bond_order(left[:, None], right, eff_explicit, self.aromatic)
            r_ord_add = torch.where(r_orders == 4, 0, r_orders)
            r_arom_add = (r_orders == 4).int()

            l_ord_new = ordinary[:, None] + r_ord_add
            l_arom_new = arom[:, None] + r_arom_add
            r_ord_new = r_ord_old + r_ord_add
            r_arom_new = r_arom_old + r_arom_add

            left_ok = self._fits(left[:, None], l_ord_new, l_arom_new)
            right_ok = self._fits(right, r_ord_new, r_arom_new)
            word = self.edge_bits[self.row[:, None], current[:, None], ring_atom // 64]
            present = ((word >> (ring_atom % 64)) & 1) != 0
            consistent = (pending == 0) | (ring_bond == 0) | (pending == ring_bond)

            seals_ring_end = (ring_atom != 0) & (r_ref == 1)
            r_h_new = self._h_at(right, r_ord_new, r_arom_new)
            close_ring = (
                left_ok
                & right_ok
                & ~present
                & (ring_atom != current[:, None])
                & consistent
                & (~seals_ring_end | (r_h_new >= 0))
            )
            open_ring = (ring_atom == 0) & (~heavy_complete | (self.depth > 0))[:, None]

            if use_rem and self.enable_h_lookahead:
                l_min_new = self._min_h_at(left[:, None], l_ord_new, l_arom_new)
                l_hpd_new = self._hpd_at(left[:, None], l_ord_new, l_arom_new)
                r_min_old = self._min_h_at(right, r_ord_old, r_arom_old)
                r_hpd_old = self._hpd_at(right, r_ord_old, r_arom_old)
                r_min_new = self._min_h_at(right, r_ord_new, r_arom_new)
                r_hpd_new = self._hpd_at(right, r_ord_new, r_arom_new)

                c_sealed = self.sealed_h[:, None] + torch.where(seals_ring_end, r_h_new.clamp_min(0), 0)
                c_open_min = (
                    self.open_min_h[:, None]
                    - cur_min_h[:, None]
                    + l_min_new
                    - r_min_old
                    + torch.where(seals_ring_end, 0, r_min_new)
                )
                c_open_hpd = (
                    self.open_h_plus_d[:, None]
                    - cur_hpd[:, None]
                    + l_hpd_new
                    - r_hpd_old
                    + torch.where(seals_ring_end, 0, r_hpd_new)
                )
                c_ring_extra = self.ring_bond_extra[:, None] - self._extra_bond_deg(ring_bond)
                c_min_edges = rem_heavy[:, None] + (self.open_rings - 1).clamp_min(0)[:, None]
                c_h_min = c_sealed + c_open_min + rem_min_h[:, None]
                c_h_max = c_sealed + c_open_hpd + rem_hpd[:, None] - 2 * c_min_edges - c_ring_extra
                close_ring = close_ring & (c_h_min <= self.target_h[:, None]) & (c_h_max >= self.target_h[:, None])

                is_terminal_ring = (rem_heavy == 0) & (self.open_rings == 1) & (self.depth == 0)
                l_h_old = self._h_at(left, ordinary, arom)[:, None]
                l_h_new = self._h_at(left[:, None], l_ord_new, l_arom_new)
                r_h_old = self._h_at(right, r_ord_old, r_arom_old)
                c_total_h = (
                    self.total_h[:, None]
                    + (l_h_new.clamp_min(0) - l_h_old.clamp_min(0))
                    + (r_h_new.clamp_min(0) - r_h_old.clamp_min(0))
                )
                c_invalid = (
                    self.invalid_atoms[:, None]
                    + ((l_h_new < 0).int() - (l_h_old < 0).int())
                    + ((r_h_new < 0).int() - (r_h_old < 0).int())
                )
                close_ring = close_ring & (
                    ~is_terminal_ring[:, None] | ((c_total_h == self.target_h[:, None]) & (c_invalid == 0))
                )

                o_ring_extra = self.ring_bond_extra[:, None] + self._extra_bond_deg(pending)
                o_min_edges = rem_heavy[:, None] + (self.open_rings + 1)[:, None]
                o_h_max = (
                    self.sealed_h[:, None]
                    + self.open_h_plus_d[:, None]
                    + rem_hpd[:, None]
                    - 2 * o_min_edges
                    - o_ring_extra
                )
                open_ring = open_ring & (o_h_max >= self.target_h[:, None])

            if use_rem and self.enable_length_lookahead and pos is not None:
                rem_slots = (self.length - 1) - pos
                open_ring = open_ring & (rem_heavy + self.depth + (self.open_rings + 1) + 1 <= rem_slots)[:, None]

            valid[:, self.ring_tokens] = (have_atom & ~self.need_atom)[:, None] & torch.where(
                ring_atom != 0,
                close_ring,
                open_ring,
            )
        else:
            ring_atom = self.ring_atom[:, 1:]

        existing_endpoint = (ring_atom != 0) & (ring_atom != current[:, None])
        can_bond = have_atom & (self.pending == 0)
        can_bond &= ~heavy_complete | (~self.need_atom & ((self.depth > 0) | existing_endpoint.any(-1)))
        bond_ord = torch.where(self.bond_tokens == 4, 0, self.bond_tokens)
        bond_arom = (self.bond_tokens == 4).int()
        bond_valid = (
            can_bond[:, None]
            & (self.bond_tokens != 0)
            & self._fits(left[:, None], ordinary[:, None] + bond_ord, arom[:, None] + bond_arom)
        )
        if use_rem and self.enable_h_lookahead:
            extra_deg = self._extra_bond_deg(self.bond_tokens)[None]
            if self.ring_tokens.numel():
                ring_bond_open = self.ring_bond[:, 1:]
                has_matching_ring_bond = (
                    existing_endpoint[:, :, None] & (ring_bond_open[:, :, None] == self.bond_tokens[None, None, :])
                ).any(dim=1)
                eff_extra_deg = torch.where(has_matching_ring_bond, 0, extra_deg)
            else:
                eff_extra_deg = extra_deg
            min_edges_b = rem_heavy[:, None] + self.open_rings[:, None]
            b_h_max = (
                self.sealed_h[:, None]
                + self.open_h_plus_d[:, None]
                + rem_hpd[:, None]
                - 2 * min_edges_b
                - self.ring_bond_extra[:, None]
                - eff_extra_deg
            )
            bond_valid &= b_h_max >= self.target_h[:, None]

            is_terminal_bond = (rem_heavy == 1) & (self.open_rings == 0) & (self.depth == 0)
            cand_atoms = heavy_allowed & self.is_atom
            l_h_old_b = torch.where(have_atom, self._h_at(left, ordinary, arom), 0)[:, None]
            order_ok = torch.ones((left.shape[0], 5), device=left.device, dtype=torch.bool)
            for b_ord in (1, 2, 3, 4):
                bo = 0 if b_ord == 4 else b_ord
                ba = 1 if b_ord == 4 else 0
                lo_new = ordinary[:, None] + bo
                la_new = arom[:, None] + ba
                lh_new = self._h_at(left[:, None], lo_new, la_new)
                rh_new = self._h_at(self.tokens[None], torch.full_like(lo_new, bo), torch.full_like(la_new, ba))
                tot_h_b = (
                    self.total_h[:, None]
                    + (lh_new.clamp_min(0) - l_h_old_b.clamp_min(0))
                    + rh_new.clamp_min(0)
                )
                inv_b = (
                    self.invalid_atoms[:, None]
                    + ((lh_new < 0).int() - (l_h_old_b < 0).int())
                    + (rh_new < 0).int()
                )
                fits_b = (
                    cand_atoms
                    & self._fits(left[:, None], lo_new, la_new)
                    & self._fits(self.tokens[None], torch.full_like(lo_new, bo), torch.full_like(la_new, ba))
                    & (~seals_cur[:, None] | (lh_new >= 0))
                    & (tot_h_b == self.target_h[:, None])
                    & (inv_b == 0)
                )
                order_ok[:, b_ord] = fits_b.any(-1)
            bond_valid &= ~is_terminal_bond[:, None] | order_ok[:, self.bond_tokens.long()]
        if use_rem and self.enable_length_lookahead and pos is not None:
            rem_slots = (self.length - 1) - pos
            bond_valid &= (rem_heavy + self.depth + self.open_rings + 1 <= rem_slots)[:, None]
        valid |= bond_valid

        eos_ok = (
            active_atom
            & (self.depth == 0)
            & (self.open_rings == 0)
            & heavy_complete
            & (self.invalid_atoms == 0)
            & (self.total_h == self.target_h)
        )
        if self.enable_charge_lookahead:
            eos_ok = eos_ok & (self.net_charge == self.target_charge)
        valid[:, self.eos] = eos_ok
        return valid

    def _bond_update(self, left: torch.Tensor, right: torch.Tensor, order: torch.Tensor) -> None:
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

            old_h = self._h_at(t, old_ord, old_arom)
            new_h = self._h_at(t, new_ord, new_arom)
            self.total_h.add_((new_h.clamp_min(0) - old_h.clamp_min(0)) * active.int())
            self.invalid_atoms.add_(((new_h < 0).int() - (old_h < 0).int()) * active.int())

            old_min = self._min_h_at(t, old_ord, old_arom)
            new_min = self._min_h_at(t, new_ord, new_arom)
            self.open_min_h.add_((new_min - old_min) * active.int())

            old_hpd = self._hpd_at(t, old_ord, old_arom)
            new_hpd = self._hpd_at(t, new_ord, new_arom)
            self.open_h_plus_d.add_((new_hpd - old_hpd) * active.int())

            self.ordinary[i] = new_ord
            self.arom[i] = new_arom
            k = (self.row, first, second // 64)
            bit = active.long() << (second % 64)
            self.edge_bits[k] = self.edge_bits[k] | bit

    def _seal_if_unreferenced(self, atom_idx: torch.Tensor, dec: torch.Tensor) -> None:
        idx = (self.row, atom_idx)
        old_ref = self.ref_count[idx]
        new_ref = old_ref - dec.int()
        self.ref_count[idx] = torch.where(dec, new_ref, old_ref)
        sealed = dec & (atom_idx > 0) & (new_ref == 0)
        t = self.atom_token[idx]
        o = self.ordinary[idx]
        a = self.arom[idx]
        h = self._h_at(t, o, a).clamp_min(0)
        mh = self._min_h_at(t, o, a)
        hpd = self._hpd_at(t, o, a)
        s = sealed.int()
        self.sealed_h.add_(h * s)
        self.open_min_h.sub_(mh * s)
        self.open_h_plus_d.sub_(hpd * s)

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
        opening = is_ring & (ring_end == 0)

        new = (self.n_atoms + 1).clamp(max=self.length).long()
        new_atom = torch.where(is_atom, new, 0)
        i = (self.row, new_atom)
        self.atom_token[i] = torch.where(is_atom, token, 0)
        self.ordinary[i] = self._zero_i32
        self.arom[i] = self._zero_i32
        self.edge_bits[i] = self._zero_i64
        self.ref_count[i] = torch.where(is_atom, 1, self.ref_count[i])

        ia = is_atom.int()
        new_h = self.hydrogen[token, 0, 0].int()
        self.total_h.add_(new_h.clamp_min(0) * ia)
        self.invalid_atoms.add_(((new_h < 0) & is_atom).int())
        self.open_min_h.add_(self.min_future_h[token, 0, 0] * ia)
        self.open_h_plus_d.add_(self.h_plus_d_max[token, 0, 0] * ia)
        self.net_charge.add_(self.charge[token] * ia)

        right = torch.where(is_atom, new_atom, torch.where(closing, ring_end, 0))
        left_token = self.atom_token[self.row, current]
        right_token = self.atom_token[self.row, right]
        ring_bond = self.ring_bond[ring_index]
        explicit = torch.where(closing & (ring_bond != 0), ring_bond, self.pending)
        order = self._bond_order(left_token, right_token, explicit, self.aromatic)
        order = torch.where((right != 0) & (current != 0), order, 0)
        self._bond_update(current, right, order)

        cur_idx = (self.row, current)
        self.ref_count[cur_idx] = self.ref_count[cur_idx] + (open_branch | opening).int()
        self._seal_if_unreferenced(current, (is_atom | close_branch) & (current > 0))
        self._seal_if_unreferenced(ring_end, closing)

        self.open_rings.add_(opening.int() - closing.int())
        self.ring_bond_extra.add_(
            self._extra_bond_deg(self.pending) * opening.int()
            - self._extra_bond_deg(ring_bond) * closing.int()
        )
        self.ring_atom[ring_index] = torch.where(
            is_ring,
            torch.where(closing, 0, current),
            self.ring_atom[ring_index],
        ).int()
        self.ring_bond[ring_index] = torch.where(
            is_ring,
            torch.where(closing, 0, self.pending),
            ring_bond,
        )

        branch_slot = torch.where(open_branch, self.depth + 1, 0).long()
        self.branches[self.row, branch_slot] = current.int()
        branch = self.branches[self.row, self.depth.long()]
        self.atom.copy_(torch.where(is_atom, new_atom, torch.where(close_branch, branch, current)))
        self.n_atoms.add_(ia)
        self.depth.add_(open_branch.int() - close_branch.int())
        self.need_atom.copy_(open_branch | (self.need_atom & ~is_atom))
        bond = self.bond_tokens[token]
        self.pending.copy_(
            torch.where(
                (bond > 0) & active,
                bond,
                torch.where(is_atom | is_ring, 0, self.pending),
            )
        )
