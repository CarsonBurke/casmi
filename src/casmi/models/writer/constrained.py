"""Incremental formula-, hydrogen-budget-, charge-, valence-, ring-, and branch-constrained SMILES decoding.

Extends the local RDKit valence / branch / ring state of `casmi.denovo.smiles_grammar` with four
mathematically sound, zero-false-veto, CUDA-graph-capture-safe lookahead constraints:

1. **Exact atom-sealing tracking (`ref_count`)**: tracks how many active references (`current`,
   open branch stack, open ring endpoints) can still attach bonds to each placed atom. Once
   `ref_count[i]` drops to `0`, atom `i` is permanently sealed:
   - Prevents sealing any locally invalid atom (e.g. dangling aromatic `c` with `< 2` aromatic
     bonds), eliminating invalid aromatic branch/chain failures at the step they occur.
   - Locks atom `i`'s final hydrogen count into `sealed_h`.
2. **Sound hydrogen-budget lookahead (`[H_min, H_max]`)**:
   - Lower bound `H_min = sealed_h + open_min_h + rem_min_h <= target_h` prevents committing
     saturated atoms whose locked hydrogens already exceed `target_h` (`wrong_h_hi`).
   - Upper bound `H_max = sealed_h + open_h_plus_d + rem_h_plus_d - 2 * min_future_edges - pending_extra >= target_h`
     (derived directly from the vocabulary's RDKit valence table, including hypervalent P/S and
     charged tokens) prevents excessive double/triple bonds, rings, or aromatic atoms that make
     `target_h` unreachable (`wrong_h_lo`).
3. **Sound net-charge lookahead**: keeps `net_charge` within the reachable range of remaining
   heavy atoms and requires `net_charge == target_charge` (default `0`) at EOS.
4. **Remaining sequence-length budget**: guarantees enough remaining token slots exist for all
   unplaced heavy atoms, open branches, open rings, and EOS (`incomplete == 0%`).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
from rdkit import Chem

from casmi.denovo.smiles_grammar import _AROMATIC_CAP, _BONDS, _ORDINARY_CAP, _atom_table
from casmi.denovo.tokens import HEAVY, HEAVY_INDEX, Vocab, token_element


@lru_cache(maxsize=4)
def _constrained_tables(vocab: Vocab) -> dict[str, np.ndarray]:
    """Precompute exact per-token and per-element lookahead tables from RDKit valence rules."""
    aromatic, hydrogen, _ = _atom_table(vocab)
    # In RDKit, every aromatic atom must participate in a ring (degree o + a >= 2 and a >= 1;
    # note explicit single/double ring closures like `c1ccccc-1` have (o=1, a=1)). Marking
    # o + a < 2 or a == 0 as locally invalid (-1) lets sealing & EOS immediately reject
    # dangling aromatic atoms without false vetoes on kekulized ring closures.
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

    # For each (token, ord, arom), compute:
    # - min_future_h[t, o, a]: min_{o'>=o, a'>=a, h>=0} h[t, o', a']
    # - h_plus_d_max[t, o, a]: max_{o'>=o, a'>=a, h>=0} (h[t, o', a'] + (o' - o) + (a' - a))
    # Both are 0 at infeasible entries (never used on legal prefixes).
    o_grid = np.arange(_ORDINARY_CAP + 1, dtype=np.int32)[None, :, None]
    a_grid = np.arange(_AROMATIC_CAP + 1, dtype=np.int32)[None, None, :]
    valid_h = hydrogen >= 0

    h_pos = np.where(valid_h, hydrogen.astype(np.int32), 127)
    min_h = np.minimum.accumulate(np.minimum.accumulate(h_pos[:, ::-1, ::-1], axis=1), axis=2)[:, ::-1, ::-1]
    min_future_h = np.where(feasible, min_h, 0).astype(np.int32)

    # h(o', a') + o' + a' maximized over o' >= o, a' >= a; then subtract (o + a).
    h_abs = np.where(valid_h, hydrogen.astype(np.int32) + o_grid + a_grid, -127)
    max_abs = np.maximum.accumulate(np.maximum.accumulate(h_abs[:, ::-1, ::-1], axis=1), axis=2)[:, ::-1, ::-1]
    h_plus_d_max = np.where(feasible, max_abs - o_grid - a_grid, 0).astype(np.int32)

    # Per-element bounds over all vocabulary tokens of element e.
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
    """CUDA-graph-capture-safe SMILES constraint engine with exact H-budget, charge, and length lookahead."""

    def __init__(self, vocab: Vocab, batch: int, length: int, device, *,
                 enable_h_lookahead: bool = True, enable_charge_lookahead: bool = True,
                 enable_length_lookahead: bool = True):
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
        self.bond_tokens = torch.as_tensor([_BONDS.get(t, 0) for t in vocab.tokens],
                                           device=device, dtype=torch.int32)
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

        # Running exact chemical accounting registers
        self.total_h = vec(batch)
        self.invalid_atoms = vec(batch)
        self.sealed_h = vec(batch)
        self.open_min_h = vec(batch)
        self.open_h_plus_d = vec(batch)
        self.open_rings = vec(batch)
        self.ring_bond_extra = vec(batch)  # sum over open rings of 2 * max(ring_bond - 1, 0) (for =/#)
        self.net_charge = vec(batch)
        self.target_h = vec(batch)
        self.target_charge = vec(batch)

    def reset(self, target_h: torch.Tensor, target_charge: torch.Tensor | None = None) -> None:
        self.target_h.copy_(target_h)
        if target_charge is None:
            self.target_charge.zero_()
        else:
            self.target_charge.copy_(target_charge)
        for state in (
            self.atom, self.n_atoms, self.depth, self.need_atom, self.pending,
            self.ring_atom, self.ring_bond, self.total_h, self.invalid_atoms,
            self.sealed_h, self.open_min_h, self.open_h_plus_d, self.open_rings,
            self.ring_bond_extra, self.net_charge,
        ):
            state.zero_()

    def _fits(self, token, ordinary, arom):
        return self.feasible[token, ordinary.clamp(max=_ORDINARY_CAP), arom.clamp(max=_AROMATIC_CAP)]

    def _h_at(self, token, ordinary, arom):
        return self.hydrogen[token, ordinary.clamp(max=_ORDINARY_CAP), arom.clamp(max=_AROMATIC_CAP)].int()

    def _min_h_at(self, token, ordinary, arom):
        return self.min_future_h[token, ordinary.clamp(max=_ORDINARY_CAP), arom.clamp(max=_AROMATIC_CAP)]

    def _hpd_at(self, token, ordinary, arom):
        return self.h_plus_d_max[token, ordinary.clamp(max=_ORDINARY_CAP), arom.clamp(max=_AROMATIC_CAP)]

    @staticmethod
    def _bond_order(left, right, explicit, aromatic):
        default = 1 + 3 * (aromatic[left] & aromatic[right]).to(explicit.dtype)
        return torch.where(explicit > 0, explicit, default)

    @staticmethod
    def _extra_bond_deg(order: torch.Tensor) -> torch.Tensor:
        """Extra heavy-bond degree sum (both endpoints) beyond a single/aromatic bond (order 1 or 4)."""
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

        # Precompute remaining-atom chemical sums when `remaining` is supplied.
        use_rem = remaining is not None
        if use_rem:
            rem_i = remaining.to(torch.int32)
            rem_heavy = rem_i.sum(-1)  # (B,)
            rem_hpd = (rem_i * self.elem_h_plus_d_max[None]).sum(-1)  # (B,)
            rem_min_h = (rem_i * self.elem_min_h[None]).sum(-1)  # (B,)
            rem_pos_q = (rem_i * self.elem_max_pos_q[None]).sum(-1)  # (B,)
            rem_neg_q = (rem_i * self.elem_max_neg_q[None]).sum(-1)  # (B,)
            tok_hpd = (self.token_atoms * self.elem_h_plus_d_max[None]).sum(-1)  # (V,)
            tok_min_h = (self.token_atoms * self.elem_min_h[None]).sum(-1)  # (V,)
            tok_pos_q = (self.token_atoms * self.elem_max_pos_q[None]).sum(-1)  # (V,)
            tok_neg_q = (self.token_atoms * self.elem_max_neg_q[None]).sum(-1)  # (V,)
        else:
            rem_heavy = rem_hpd = rem_min_h = rem_pos_q = rem_neg_q = None
            tok_hpd = tok_min_h = tok_pos_q = tok_neg_q = None

        # Current atom's existing contributions to open_min_h and open_h_plus_d.
        cur_min_h = torch.where(have_atom, self._min_h_at(left, ordinary, arom), 0)
        cur_hpd = torch.where(have_atom, self._hpd_at(left, ordinary, arom), 0)

        # --- 1. Atom tokens ---
        orders = self._bond_order(left[:, None], self.tokens[None], self.pending[:, None], self.aromatic)
        added_ord = torch.where(orders == 4, 0, orders)
        added_arom = (orders == 4).int()
        left_ord_after = ordinary[:, None] + added_ord
        left_arom_after = arom[:, None] + added_arom
        left_ok = self._fits(left[:, None], left_ord_after, left_arom_after)
        right_ok = self._fits(self.tokens[None], added_ord, added_arom)
        can_link = left_ok & right_ok

        # If cur_ref == 1, placing a new atom seals `current`: it must be locally valid (h >= 0)!
        seals_cur = have_atom & (cur_ref == 1)
        left_h_after = self._h_at(left[:, None], left_ord_after, left_arom_after)
        seal_valid = ~seals_cur[:, None] | (left_h_after >= 0)

        valid = heavy_allowed & self.is_atom & torch.where(have_atom[:, None], can_link & seal_valid, True)
        valid &= self.n_atoms[:, None] < self.length

        if use_rem and self.enable_h_lookahead:
            # Post-action H_min and H_max for placing atom token `t`.
            right_ord = torch.where(have_atom[:, None], added_ord, 0)
            right_arom = torch.where(have_atom[:, None], added_arom, 0)
            right_h = self._h_at(self.tokens[None], right_ord, right_arom)
            right_min_h = self._min_h_at(self.tokens[None], right_ord, right_arom)
            right_hpd = self._hpd_at(self.tokens[None], right_ord, right_arom)

            left_h_old = torch.where(have_atom, self._h_at(left, ordinary, arom), 0)
            left_min_h_after = self._min_h_at(left[:, None], left_ord_after, left_arom_after)
            left_hpd_after = self._hpd_at(left[:, None], left_ord_after, left_arom_after)

            # Sealed vs still-open contribution of `left` after bond.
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
            h_max_atom = sealed_h_after + open_hpd_after + rem_hpd_after - 2 * min_edges_atom - self.ring_bond_extra[:, None]
            valid &= (h_min_atom <= self.target_h[:, None]) & (h_max_atom >= self.target_h[:, None])

            # Exact terminal-atom check: when this is the LAST heavy atom with no open rings and no
            # open branches, no further bonds can ever be added, so total_h and invalid_atoms are final.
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

        # --- 2. Branch tokens ---
        if self.has_open_branch:
            open_ok = active_atom & ~heavy_complete
            if use_rem and self.enable_length_lookahead and pos is not None:
                rem_slots = (self.length - 1) - pos
                # Opening a branch adds +1 to depth (needs a future ')' token).
                open_ok = open_ok & (rem_heavy + (self.depth + 1) + self.open_rings + 1 <= rem_slots)
            valid[:, self.open_branch] = open_ok

        if self.has_close_branch:
            # Closing a branch seals `current` iff cur_ref == 1.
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
                close_ok = close_ok & (~is_terminal_close | ((self.total_h == self.target_h) & (self.invalid_atoms == 0)))
            valid[:, self.close_branch] = close_ok

        # --- 3. Ring tokens ---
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

            # Closing ring seals `ring_atom` iff r_ref == 1.
            seals_ring_end = (ring_atom != 0) & (r_ref == 1)
            r_h_new = self._h_at(right, r_ord_new, r_arom_new)
            close_ring = (
                left_ok & right_ok & ~present & (ring_atom != current[:, None]) & consistent
                & (~seals_ring_end | (r_h_new >= 0))
            )
            open_ring = (ring_atom == 0) & (~heavy_complete | (self.depth > 0))[:, None]

            if use_rem and self.enable_h_lookahead:
                # For closing ring: `current` stays open, `ring_atom` seals iff r_ref == 1, open_rings -= 1.
                l_min_new = self._min_h_at(left[:, None], l_ord_new, l_arom_new)
                l_hpd_new = self._hpd_at(left[:, None], l_ord_new, l_arom_new)
                r_min_old = self._min_h_at(right, r_ord_old, r_arom_old)
                r_hpd_old = self._hpd_at(right, r_ord_old, r_arom_old)
                r_min_new = self._min_h_at(right, r_ord_new, r_arom_new)
                r_hpd_new = self._hpd_at(right, r_ord_new, r_arom_new)

                c_sealed = self.sealed_h[:, None] + torch.where(seals_ring_end, r_h_new.clamp_min(0), 0)
                c_open_min = (
                    self.open_min_h[:, None]
                    - cur_min_h[:, None] + l_min_new
                    - r_min_old + torch.where(seals_ring_end, 0, r_min_new)
                )
                c_open_hpd = (
                    self.open_h_plus_d[:, None]
                    - cur_hpd[:, None] + l_hpd_new
                    - r_hpd_old + torch.where(seals_ring_end, 0, r_hpd_new)
                )
                c_ring_extra = self.ring_bond_extra[:, None] - self._extra_bond_deg(ring_bond)
                c_min_edges = rem_heavy[:, None] + (self.open_rings - 1).clamp_min(0)[:, None]
                c_h_min = c_sealed + c_open_min + rem_min_h[:, None]
                c_h_max = c_sealed + c_open_hpd + rem_hpd[:, None] - 2 * c_min_edges - c_ring_extra
                close_ring = close_ring & (c_h_min <= self.target_h[:, None]) & (c_h_max >= self.target_h[:, None])

                # Exact terminal ring-close check: if all heavy atoms are placed, depth == 0, and this
                # is the last open ring, no further bonds can be added after closing it.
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

                # For opening ring: open_rings += 1, and pending bond adds extra degree if =/#.
                o_ring_extra = self.ring_bond_extra[:, None] + self._extra_bond_deg(pending)
                o_min_edges = rem_heavy[:, None] + (self.open_rings + 1)[:, None]
                o_h_max = self.sealed_h[:, None] + self.open_h_plus_d[:, None] + rem_hpd[:, None] - 2 * o_min_edges - o_ring_extra
                open_ring = open_ring & (o_h_max >= self.target_h[:, None])

            if use_rem and self.enable_length_lookahead and pos is not None:
                rem_slots = (self.length - 1) - pos
                open_ring = open_ring & (rem_heavy + self.depth + (self.open_rings + 1) + 1 <= rem_slots)[:, None]

            valid[:, self.ring_tokens] = (have_atom & ~self.need_atom)[:, None] & torch.where(
                ring_atom != 0, close_ring, open_ring,
            )
        else:
            ring_atom = self.ring_atom[:, 1:]

        # --- 4. Bond tokens (-, =, #, :) ---
        existing_endpoint = (ring_atom != 0) & (ring_atom != current[:, None])
        can_bond = have_atom & (self.pending == 0)
        can_bond &= ~heavy_complete | (~self.need_atom & ((self.depth > 0) | existing_endpoint.any(-1)))
        bond_ord = torch.where(self.bond_tokens == 4, 0, self.bond_tokens)
        bond_arom = (self.bond_tokens == 4).int()
        bond_valid = can_bond[:, None] & (self.bond_tokens != 0) & self._fits(
            left[:, None], ordinary[:, None] + bond_ord, arom[:, None] + bond_arom,
        )
        if use_rem and self.enable_h_lookahead:
            extra_deg = self._extra_bond_deg(self.bond_tokens)[None]  # (1, V)
            min_edges_b = rem_heavy[:, None] + self.open_rings[:, None]
            # The pending bond will either attach to a remaining atom or a ring closure (already counted in min_edges_b),
            # adding `extra_deg` beyond a single bond.
            b_h_max = (
                self.sealed_h[:, None] + self.open_h_plus_d[:, None] + rem_hpd[:, None]
                - 2 * min_edges_b - self.ring_bond_extra[:, None] - extra_deg
            )
            bond_valid &= b_h_max >= self.target_h[:, None]

            # Exact terminal-bond check: when rem_heavy == 1, open_rings == 0, depth == 0, an explicit
            # bond token MUST attach to the final heavy atom (opening a ring on current is impossible
            # since depth == 0 and no later atom exists unless we first attach the last atom, which
            # would consume the bond). Only allow bond orders for which at least one allowed last atom
            # achieves exact target_h and zero invalid atoms!
            is_terminal_bond = (rem_heavy == 1) & (self.open_rings == 0) & (self.depth == 0)
            # Check each bond order o in {1, 2, 3, 4} against all allowed atom tokens `t`.
            cand_atoms = heavy_allowed & self.is_atom  # (B, V)
            l_h_old_b = torch.where(have_atom, self._h_at(left, ordinary, arom), 0)[:, None]  # (B, 1)
            order_ok = torch.ones((left.shape[0], 5), device=left.device, dtype=torch.bool)
            for b_ord in (1, 2, 3, 4):
                bo = 0 if b_ord == 4 else b_ord
                ba = 1 if b_ord == 4 else 0
                lo_new = ordinary[:, None] + bo
                la_new = arom[:, None] + ba
                lh_new = self._h_at(left[:, None], lo_new, la_new)
                rh_new = self._h_at(self.tokens[None], torch.full_like(lo_new, bo), torch.full_like(la_new, ba))
                tot_h_b = self.total_h[:, None] + (lh_new.clamp_min(0) - l_h_old_b.clamp_min(0)) + rh_new.clamp_min(0)
                inv_b = self.invalid_atoms[:, None] + ((lh_new < 0).int() - (l_h_old_b < 0).int()) + (rh_new < 0).int()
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
            # A bond token consumes 1 slot without reducing rem_heavy, depth, or open_rings.
            bond_valid &= (rem_heavy + self.depth + self.open_rings + 1 <= rem_slots)[:, None]
        valid |= bond_valid

        # --- 5. EOS token ---
        eos_ok = (
            active_atom & (self.depth == 0) & (self.open_rings == 0)
            & heavy_complete & (self.invalid_atoms == 0) & (self.total_h == self.target_h)
        )
        if self.enable_charge_lookahead:
            eos_ok = eos_ok & (self.net_charge == self.target_charge)
        valid[:, self.eos] = eos_ok
        return valid

    def _bond_update(self, left: torch.Tensor, right: torch.Tensor, order: torch.Tensor) -> None:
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
            self.total_h.add_((new_h.clamp_min(0) - old_h.clamp_min(0)) * active.int())
            self.invalid_atoms.add_(((new_h < 0).int() - (old_h < 0).int()) * active.int())

            old_min = self.min_future_h[t, old_ord, old_arom]
            new_min = self.min_future_h[t, new_ord, new_arom]
            self.open_min_h.add_((new_min - old_min) * active.int())

            old_hpd = self.h_plus_d_max[t, old_ord, old_arom]
            new_hpd = self.h_plus_d_max[t, new_ord, new_arom]
            self.open_h_plus_d.add_((new_hpd - old_hpd) * active.int())

            self.ordinary[i] = new_ord
            self.arom[i] = new_arom
            k = (self.row, first, second // 64)
            bit = active.long() << (second % 64)
            self.edge_bits[k] = self.edge_bits[k] | bit

    def _seal_if_unreferenced(self, atom_idx: torch.Tensor, dec: torch.Tensor) -> None:
        """Decrement `ref_count[atom_idx]` where `dec` is True; seal atom if count reaches 0."""
        idx = (self.row, atom_idx)
        old_ref = self.ref_count[idx]
        new_ref = old_ref - dec.int()
        self.ref_count[idx] = torch.where(dec, new_ref, old_ref)
        sealed = dec & (atom_idx > 0) & (new_ref == 0)
        t = self.atom_token[idx]
        o = self.ordinary[idx]
        a = self.arom[idx]
        h = self.hydrogen[t, o, a].int().clamp_min(0)
        mh = self.min_future_h[t, o, a]
        hpd = self.h_plus_d_max[t, o, a]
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

        # Initialize newly placed atom (at ref_count = 1).
        new = (self.n_atoms + 1).clamp(max=self.length).long()
        new_atom = torch.where(is_atom, new, 0)
        i = (self.row, new_atom)
        self.atom_token[i] = torch.where(is_atom, token, 0)
        self.ordinary[i] = 0
        self.arom[i] = 0
        self.edge_bits[i] = 0
        self.ref_count[i] = torch.where(is_atom, 1, self.ref_count[i])

        ia = is_atom.int()
        new_h = self.hydrogen[token, 0, 0].int()
        self.total_h.add_(new_h.clamp_min(0) * ia)
        self.invalid_atoms.add_(((new_h < 0) & is_atom).int())
        self.open_min_h.add_(self.min_future_h[token, 0, 0] * ia)
        self.open_h_plus_d.add_(self.h_plus_d_max[token, 0, 0] * ia)
        self.net_charge.add_(self.charge[token] * ia)

        # Apply new bond (to newly placed atom or closed ring endpoint) BEFORE sealing!
        right = torch.where(is_atom, new_atom, torch.where(closing, ring_end, 0))
        left_token = self.atom_token[self.row, current]
        right_token = self.atom_token[self.row, right]
        ring_bond = self.ring_bond[ring_index]
        explicit = torch.where(closing & (ring_bond != 0), ring_bond, self.pending)
        order = self._bond_order(left_token, right_token, explicit, self.aromatic)
        order = torch.where((right != 0) & (current != 0), order, 0)
        self._bond_update(current, right, order)

        # Update ref_counts and seal atoms whose ref_count reaches 0.
        # - open_branch / opening ring: +1 to current
        cur_idx = (self.row, current)
        self.ref_count[cur_idx] = self.ref_count[cur_idx] + (open_branch | opening).int()
        # - is_atom / close_branch: -1 to old current (if current > 0)
        self._seal_if_unreferenced(current, (is_atom | close_branch) & (current > 0))
        # - closing ring: -1 to ring_end
        self._seal_if_unreferenced(ring_end, closing)

        # Update ring registers.
        self.open_rings.add_(opening.int() - closing.int())
        self.ring_bond_extra.add_(
            self._extra_bond_deg(self.pending) * opening.int()
            - self._extra_bond_deg(ring_bond) * closing.int()
        )
        self.ring_atom[ring_index] = torch.where(is_ring, torch.where(closing, 0, current),
                                                 self.ring_atom[ring_index]).int()
        self.ring_bond[ring_index] = torch.where(is_ring, torch.where(closing, 0, self.pending), ring_bond)

        # Update branch stack & cursor.
        branch_slot = torch.where(open_branch, self.depth + 1, 0).long()
        self.branches[self.row, branch_slot] = current.int()
        branch = self.branches[self.row, self.depth.long()]
        self.atom.copy_(torch.where(is_atom, new_atom, torch.where(close_branch, branch, current)))
        self.n_atoms.add_(ia)
        self.depth.add_(open_branch.int() - close_branch.int())
        self.need_atom.copy_(open_branch | (self.need_atom & ~is_atom))
        bond = self.bond_tokens[token]
        self.pending.copy_(torch.where((bond > 0) & active, bond,
                                       torch.where(is_atom | is_ring, 0, self.pending)))
