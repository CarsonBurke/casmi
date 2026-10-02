"""Batches for the fragment-grounded forward model.

For a molecule M and a spectrum S measured under conditions c, the model defines a distribution
over ion "items": (fragment formula u, hydrogen shift h, water losses l, charge carrier k), plus a
noise component. An item's m/z is

    m(u, h, l, k) = mass(u) + h * m_H - l * m_H2O + carrier_k - charge * m_e

where carrier 0 is (de)protonation and carrier 1 the adduct's own ion (Na+, NH4+, Cl-, HCOO-, ...).
The collate step builds, per spectrum, the item table of its molecule, matches every peak against
item m/z values within a tolerance window, and emits the sparse (peak, item) pairs the likelihood
needs. Everything molecule-side is shared across the spectra of one molecule.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from numba import njit

from casmi.chem import ELECTRON, ELEMENT_INDEX, MONOISOTOPIC
from casmi.molstore import MolStore
from casmi.spectra import MAX_CE_VALUES, SpectrumStore

H_SHIFTS = np.arange(-3, 4)
N_H = len(H_SHIFTS)
N_LOSS = 3
N_CARRIER = 2
ITEMS = N_H * N_LOSS * N_CARRIER
M_H = MONOISOTOPIC["H"]
M_H2O = 2 * MONOISOTOPIC["H"] + MONOISOTOPIC["O"]
I_H = ELEMENT_INDEX["H"]
I_O = ELEMENT_INDEX["O"]

MATCH_PPM = 30.0
MATCH_ABS = 0.003


@njit(cache=True)
def item_table(formula_mass, formula_h, formula_o, charge, carrier_mass, carrier_h, max_water):
    """Ion m/z and validity for every (formula, h, loss, carrier) item; shape (U, ITEMS)."""
    U = len(formula_mass)
    mz = np.zeros((U, N_H * N_LOSS * N_CARRIER), np.float64)
    valid = np.zeros((U, N_H * N_LOSS * N_CARRIER), np.bool_)
    proton_delta = M_H if charge > 0 else -M_H
    proton_h = 1 if charge > 0 else -1
    has_carrier = not np.isnan(carrier_mass)
    for u in range(U):
        for hi in range(N_H):
            h = hi - 3
            for loss in range(N_LOSS):
                if loss > max_water or formula_o[u] < loss:
                    continue
                for k in range(N_CARRIER):
                    j = (hi * N_LOSS + loss) * N_CARRIER + k
                    if k == 0:
                        delta, dh = proton_delta, proton_h
                    else:
                        if not has_carrier:
                            continue
                        delta, dh = carrier_mass, carrier_h
                    n_h = formula_h[u] + h + dh - 2 * loss
                    if n_h < 0:
                        continue
                    m = formula_mass[u] + h * M_H - loss * M_H2O + delta - charge * ELECTRON
                    if m <= 1.0:
                        continue
                    mz[u, j] = m
                    valid[u, j] = True
    return mz, valid


@njit(cache=True)
def match_peaks(item_mz, item_valid, base, order, peaks, tol_ppm, tol_abs):
    """All (peak, flat item) pairs with |peak - item| within max(tol_ppm, tol_abs), per peak in ascending
    item m/z.

    An item's m/z is its formula's neutral mass `base` plus a constant per item column, so `order` (the
    argsort of `base`, shared by every spectrum of the molecule) sorts every column: each peak is a
    binary search per column, with no per-spectrum sort of the U x ITEMS table.
    """
    U, J = item_mz.shape
    sb = base[order]
    off = np.full(J, np.nan)
    for j in range(J):
        for u in range(U):
            if item_valid[u, j]:
                off[j] = item_mz[u, j] - base[u]
                break
    cap = 64 * len(peaks) + 16
    p_out = np.empty(cap, np.int64)
    i_out = np.empty(cap, np.int64)
    d_out = np.empty(cap, np.float64)
    v_out = np.empty(cap, np.float64)
    n = 0
    for p in range(len(peaks)):
        m = peaks[p]
        w = max(tol_ppm * 1e-6 * m, tol_abs)
        first = n
        for j in range(J):
            if np.isnan(off[j]):
                continue
            # The offset is exact only to rounding, so search a slightly wider window and test exactly.
            r = np.searchsorted(sb, m - w - off[j] - 1e-6)
            stop = np.searchsorted(sb, m + w - off[j] + 1e-6, side="right")
            while r < stop:
                u = order[r]
                r += 1
                v = item_mz[u, j]
                if not item_valid[u, j] or v < m - w or v > m + w:
                    continue
                if n == cap:
                    cap *= 2
                    p_out = np.concatenate((p_out, np.empty(cap - n, np.int64)))
                    i_out = np.concatenate((i_out, np.empty(cap - n, np.int64)))
                    d_out = np.concatenate((d_out, np.empty(cap - n, np.float64)))
                    v_out = np.concatenate((v_out, np.empty(cap - n, np.float64)))
                p_out[n] = p
                i_out[n] = u * J + j
                d_out[n] = m - v
                v_out[n] = v
                n += 1
        # Insertion sort of this peak's few hits by (m/z, item).
        for a in range(first + 1, n):
            i, d, v = i_out[a], d_out[a], v_out[a]
            b = a - 1
            while b >= first and (v_out[b] > v or (v_out[b] == v and i_out[b] > i)):
                i_out[b + 1], d_out[b + 1], v_out[b + 1] = i_out[b], d_out[b], v_out[b]
                b -= 1
            i_out[b + 1], d_out[b + 1], v_out[b + 1] = i, d, v
    return p_out[:n], i_out[:n], d_out[:n]


MAX_SPD = 16


@njit(cache=True)
def shortest_paths(n, bonds, out):
    """Hop distances between heavy atoms (BFS from every atom), capped at MAX_SPD + 1 = unreachable."""
    adj_off = np.zeros(n + 1, np.int64)
    for e in range(len(bonds)):
        adj_off[bonds[e, 0] + 1] += 1
        adj_off[bonds[e, 1] + 1] += 1
    for i in range(n):
        adj_off[i + 1] += adj_off[i]
    adj = np.empty(adj_off[n], np.int64)
    fill = adj_off[:-1].copy()
    for e in range(len(bonds)):
        u, v = bonds[e, 0], bonds[e, 1]
        adj[fill[u]] = v
        fill[u] += 1
        adj[fill[v]] = u
        fill[v] += 1
    queue = np.empty(n, np.int64)
    for s in range(n):
        out[s, :n] = MAX_SPD + 1
        out[s, s] = 0
        queue[0] = s
        head, tail = 0, 1
        while head < tail:
            u = queue[head]
            head += 1
            d = out[s, u]
            if d >= MAX_SPD:
                continue
            for j in range(adj_off[u], adj_off[u + 1]):
                v = adj[j]
                if out[s, v] > d + 1:
                    out[s, v] = d + 1
                    queue[tail] = v
                    tail += 1


@dataclass
class Example:
    mol: int
    spectra: list[int]


@dataclass
class MoleculeSource:
    """Where a molecule's graph and fragments live (the training corpus store or a candidate store)."""

    store: MolStore
    index: int


class Collator:
    """Turns a list of (molecule source, spectrum ids) into padded/sparse GPU-ready tensors."""

    def __init__(self, spectra: SpectrumStore, max_peaks: int = 128, intensity_power: float = 0.5,
                 tol_ppm: float = MATCH_PPM, tol_abs: float = MATCH_ABS):
        self.spectra = spectra
        self.max_peaks = max_peaks
        self.power = intensity_power
        self.tol_ppm = tol_ppm
        self.tol_abs = tol_abs
        ad = spectra.adducts
        self.carrier_h = np.zeros(len(ad), np.int64)
        from casmi.chem import adduct_carrier

        for i, n in enumerate(ad.names):
            _, carrier = adduct_carrier(n)
            self.carrier_h[i] = carrier.get("H", 0) if carrier else 0

    def peaks(self, s: int) -> tuple[np.ndarray, np.ndarray]:
        mz, it = self.spectra.peaks(s)
        if len(mz) > self.max_peaks:
            keep = np.sort(np.argpartition(-it, self.max_peaks)[: self.max_peaks])
            mz, it = mz[keep], it[keep]
        return np.asarray(mz, np.float64), np.asarray(it, np.float32)

    def __call__(self, batch: list[tuple[MoleculeSource, list[int]]]) -> dict[str, torch.Tensor]:
        sp = self.spectra
        B = len(batch)
        n_atoms = [src.store.atom_off[src.index + 1] - src.store.atom_off[src.index] for src, _ in batch]
        N = int(max(n_atoms))
        atom_feat = np.zeros((B, N, 9), np.int64)
        atom_mask = np.zeros((B, N), bool)
        bond_type = np.zeros((B, N, N), np.int64)
        spd = np.full((B, N, N), MAX_SPD + 1, np.int64)
        bond_rows, bond_feat_rows = [], []
        bond_base = 0
        frag_lo, frag_hi, frag_cuts, frag_cutb, frag_mol, frag_pos = [], [], [], [], [], []
        formula_vec, formula_rows_mol = [], []
        frag_formula_global = []
        formula_base = 0
        mol_formula_base, mol_formula_count = [], []
        mol_frag_count = []
        frag_base = 0
        mol_frag_base = []
        mol_formula_mass, mol_formula_order, mol_formula_h, mol_formula_o = [], [], [], []
        for b, (src, _) in enumerate(batch):
            st, i = src.store, src.index
            af = st.atoms(i)
            n = len(af)
            atom_feat[b, :n] = af
            atom_mask[b, :n] = True
            bonds, bfeat = st.bond_arrays(i)
            if len(bonds):
                bond_type[b, bonds[:, 0], bonds[:, 1]] = bfeat[:, 0]
                bond_type[b, bonds[:, 1], bonds[:, 0]] = bfeat[:, 0]
            shortest_paths(n, bonds.astype(np.int64), spd[b])
            bond_rows.append(np.column_stack([np.full(len(bonds), b), bonds]).astype(np.int64))
            bond_feat_rows.append(bfeat.astype(np.int64))
            lo, hi, cuts, cutb, ff = st.fragments(i)
            frag_lo.append(lo.view(np.int64))
            frag_hi.append(hi.view(np.int64))
            frag_cuts.append(cuts.astype(np.int64))
            cb = cutb.astype(np.int64)
            frag_cutb.append(np.where(cb >= 0, cb + bond_base, -1))
            frag_mol.append(np.full(len(lo), b, np.int64))
            frag_pos.append(np.arange(len(lo), dtype=np.int64))
            fv, fm = st.formula_table(i)
            formula_vec.append(fv.astype(np.float32))
            formula_rows_mol.append(np.full(len(fv), b, np.int64))
            frag_formula_global.append(ff.astype(np.int64) + formula_base)
            mol_formula_base.append(formula_base)
            mol_formula_count.append(len(fv))
            mol_frag_base.append(frag_base)
            mol_frag_count.append(len(lo))
            mol_formula_mass.append(np.asarray(fm, np.float64))
            mol_formula_order.append(np.argsort(mol_formula_mass[-1], kind="stable"))
            mol_formula_h.append(fv[:, I_H].astype(np.int64))
            mol_formula_o.append(fv[:, I_O].astype(np.int64))
            formula_base += len(fv)
            frag_base += len(lo)
            bond_base += len(bonds)

        # Spectrum-level: conditions, item tables, peaks and matches.
        spec_mol, adduct_id, lib_id, domain_id, mode, ce, prec = [], [], [], [], [], [], []
        spec_row_base = []  # offset of the spectrum's formula block in the (spectrum, formula) row space
        row_base = 0
        pair_frag, pair_row = [], []
        item_valid_rows = []
        peak_spec, peak_w, peak_mz = [], [], []
        e_peak, e_item, e_d, e_mz = [], [], [], []
        peak_base = 0
        log_range = []
        for b, (_, specs) in enumerate(batch):
            U = mol_formula_count[b]
            F = mol_frag_count[b]
            for s in specs:
                a = int(sp.adduct_id[s])
                assert a >= 0, f"spectrum {s} has an adduct outside the vocabulary"
                charge = int(sp.adducts.charge[a])
                assert abs(charge) == 1, f"spectrum {s}: only singly charged ions are modelled"
                imz, ivalid = item_table(
                    mol_formula_mass[b], mol_formula_h[b], mol_formula_o[b], charge,
                    float(sp.adducts.carrier_mass[a]), int(self.carrier_h[a]), N_LOSS - 1,
                )
                # A fragment ion cannot be heavier than its precursor (H-shifted items can be, nominally).
                p_mz = float(sp.precursor_mz[s])
                ivalid &= imz <= p_mz + max(self.tol_ppm * 1e-6 * p_mz, self.tol_abs)
                mz, it = self.peaks(s)
                pk, item, d = match_peaks(imz, ivalid, mol_formula_mass[b], mol_formula_order[b], mz, self.tol_ppm,
                                          self.tol_abs)
                w = it.astype(np.float64) ** self.power
                w = w / w.sum()
                spec_mol.append(b)
                adduct_id.append(a)
                lib_id.append(int(sp.lib_id[s]))
                domain_id.append(int(sp.domain_id[s]))
                mode.append(1 if charge > 0 else 0)
                ce.append(sp.ce[s])
                prec.append(p_mz)
                log_range.append(np.log(p_mz + 2.0))
                spec_row_base.append(row_base)
                pair_frag.append(np.arange(F, dtype=np.int64) + mol_frag_base[b])
                pair_row.append(frag_formula_global[b] - mol_formula_base[b] + row_base)
                item_valid_rows.append(ivalid)
                peak_spec.append(np.full(len(mz), len(spec_mol) - 1, np.int64))
                peak_w.append(w.astype(np.float32))
                peak_mz.append(mz)
                e_peak.append(pk + peak_base)
                e_item.append(item + row_base * ITEMS)
                e_d.append(d)
                e_mz.append(mz[pk])
                peak_base += len(mz)
                row_base += U

        def cat(xs, dtype=None):
            arr = np.concatenate(xs) if xs else np.zeros(0)
            return torch.from_numpy(arr if dtype is None else arr.astype(dtype))

        n_rows = row_base
        row_spec = np.repeat(np.arange(len(spec_mol)), [len(v) for v in item_valid_rows])
        return {
            "atom_feat": torch.from_numpy(atom_feat),
            "atom_mask": torch.from_numpy(atom_mask),
            "bond_type": torch.from_numpy(bond_type),
            "spd": torch.from_numpy(spd),
            "frag_max": int(max(mol_frag_count)),
            "bonds": cat(bond_rows),
            "bond_feat": cat(bond_feat_rows) if bond_feat_rows else torch.zeros(0, 3, dtype=torch.long),
            "frag_lo": cat(frag_lo),
            "frag_hi": cat(frag_hi),
            "frag_cuts": cat(frag_cuts),
            "frag_cut_bonds": cat(frag_cutb),
            "frag_mol": cat(frag_mol),
            "frag_pos": cat(frag_pos),
            "frag_formula": cat(frag_formula_global),
            "formula_vec": cat(formula_vec),
            "spec_mol": torch.tensor(spec_mol, dtype=torch.long),
            "adduct_id": torch.tensor(adduct_id, dtype=torch.long),
            "lib_id": torch.tensor(lib_id, dtype=torch.long),
            "domain_id": torch.tensor(domain_id, dtype=torch.long),
            "mode": torch.tensor(mode, dtype=torch.long),
            "ce": torch.from_numpy(np.stack(ce).astype(np.float32)) if ce else torch.zeros(0, MAX_CE_VALUES),
            "precursor_mz": torch.tensor(prec, dtype=torch.float32),
            "log_range": torch.tensor(log_range, dtype=torch.float32),
            "pair_frag": cat(pair_frag),
            "pair_row": cat(pair_row),
            "row_spec": torch.from_numpy(row_spec.astype(np.int64)),
            "item_valid": torch.from_numpy(np.concatenate(item_valid_rows)) if n_rows else torch.zeros(0, ITEMS, dtype=torch.bool),
            "peak_spec": cat(peak_spec),
            "peak_w": cat(peak_w),
            "e_peak": cat(e_peak),
            "e_item": cat(e_item),
            "e_dmz": cat(e_d, np.float32),
            "e_mz": cat(e_mz, np.float32),
        }
