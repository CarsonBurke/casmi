"""Batches for the fragment-grounded forward model.

For a molecule M and a spectrum S measured under conditions c, the model defines a distribution
over ion "items": (fragment formula u, hydrogen shift h, water losses l, charge carrier k), plus a
noise component. An item's m/z is

    m(u, h, l, k) = mass(u) + h * m_H - l * m_H2O + carrier_k - charge * m_e

where carrier 0 is (de)protonation and carrier 1 the adduct's own ion (Na+, NH4+, Cl-, HCOO-, ...).
The collate step builds, per spectrum, the item table of its molecule, matches every peak against
item m/z values within a tolerance window, and emits the sparse (peak, item) pairs the likelihood
needs. Everything molecule-side is shared across the spectra of one molecule.

Every batch is padded to one static `BatchShape`, so the whole train step runs as a single CUDA graph.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from numba import njit

from casmi.chem import ELECTRON, ELEMENT_INDEX, ELEMENTS, MONOISOTOPIC
from casmi.molstore import MAX_K, N_ATOM_FEAT, N_BOND_FEAT, MolStore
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
class MoleculeSource:
    """Where a molecule's graph and fragments live (the training corpus store or a candidate store)."""

    store: MolStore
    index: int


# Attention bias categories of a (query, key) token pair: hop distance 0..MAX_SPD + 1 between atoms of
# one molecule, then the molecule's global token to and from its atoms, a token with itself where no
# atom pair applies (the global token, padding), and masked (different molecules, padding).
SPD_GLOBAL_OUT = MAX_SPD + 2
SPD_GLOBAL_IN = MAX_SPD + 3
SPD_SELF = MAX_SPD + 4
SPD_MASKED = MAX_SPD + 5
N_SPD_CODES = MAX_SPD + 5  # unmasked categories
N_BOND_CODES = 6  # bond types 0..4 (0 = not bonded) and 5 = no atom pair
NO_BOND = N_BOND_CODES - 1
assert (SPD_MASKED + 1) * N_BOND_CODES <= 256 and ITEMS < 64

# Per-item batch costs, in this order: what one (molecule, spectra) item adds to a batch's dimensions.
COSTS = ("mols", "tokens", "frags", "bonds", "formulas", "spectra", "item_rows", "pairs", "peaks")


class BatchOverflow(Exception):
    """The items do not fit the static batch shape (the caller splits them)."""


@dataclass(frozen=True)
class BatchShape:
    """Static dimensions every collated batch is padded to, so the train step is one CUDA graph.

    Molecules are packed into token rows of `row_len` (a global token followed by the molecule's atoms;
    attention is block-diagonal within a row). Fragments are laid out row by row in chunks of
    `chunk_len` slots, each chunk within one token row, so fragment pooling is a batched matmul against
    the chunk's row. The last spectrum, item row and peak are an inert dummy that every padded pair,
    row, peak and edge points to: padding stays finite and gets exactly zero gradient.
    """

    rows: int
    row_len: int
    mols: int
    chunks: int
    chunk_len: int
    bonds: int
    formulas: int
    spectra: int
    item_rows: int
    pairs: int
    peaks: int
    edges: int

    @property
    def tokens(self) -> int:
        return self.rows * self.row_len

    @property
    def slots(self) -> int:
        return self.chunks * self.chunk_len

    def fields(self) -> dict[str, tuple[np.dtype, tuple[int, ...]]]:
        T, L, SL, S, R = self.tokens, self.row_len, self.slots, self.spectra, self.item_rows
        i32, u8, f32 = np.int32, np.uint8, np.float32
        return {
            "tok_feat": (u8, (T, N_ATOM_FEAT)),
            "tok_kind": (u8, (T,)),  # 0 padding, 1 global token, 2 atom
            "tok_mol": (i32, (T,)),
            "pair_code": (u8, (self.rows, L, L)),  # spd category * N_BOND_CODES + bond code
            "mol_tok": (i32, (self.mols,)),
            "mol_atoms": (i32, (self.mols,)),
            "chunk_row": (i32, (self.chunks,)),
            "frag_lo": (np.int64, (SL,)),
            "frag_hi": (np.int64, (SL,)),
            "frag_base": (i32, (SL,)),  # row position of the fragment's molecule's first atom
            "frag_mol": (i32, (SL,)),
            "frag_cuts": (u8, (SL,)),
            "frag_cut_bonds": (i32, (SL, MAX_K)),
            "frag_formula": (i32, (SL,)),
            "bond_tok": (i32, (self.bonds, 2)),
            "bond_u": (u8, (self.bonds,)),  # first endpoint's index within its molecule
            "bond_feat": (u8, (self.bonds, N_BOND_FEAT)),
            "formula_vec": (np.int16, (self.formulas, len(ELEMENTS))),
            "spec_mol": (i32, (S,)),
            "spec_valid": (np.bool_, (S,)),
            "adduct_id": (i32, (S,)),
            "lib_id": (i32, (S,)),
            "domain_id": (i32, (S,)),
            "mode": (i32, (S,)),
            "ce": (f32, (S, MAX_CE_VALUES)),
            "precursor_mz": (f32, (S,)),
            "log_range": (f32, (S,)),
            "row_spec": (i32, (R,)),
            "item_valid": (np.int64, (R,)),  # bit j: item j valid
            "pair_frag": (i32, (self.pairs,)),
            "pair_row": (i32, (self.pairs,)),
            "peak_spec": (i32, (self.peaks,)),
            "peak_w": (f32, (self.peaks,)),
            "e_peak": (i32, (self.edges,)),
            "e_item": (i32, (self.edges,)),
            "e_dmz": (f32, (self.edges,)),
            "e_mz": (f32, (self.edges,)),
        }

    def layout(self) -> tuple[dict[str, tuple[np.dtype, tuple[int, ...], int]], int]:
        """(name -> (dtype, shape, byte offset)), total bytes: every field in one flat buffer, so a batch
        moves to the GPU in one copy. Offsets are 64-byte aligned."""
        out, off = {}, 0
        for name, (dtype, shape) in self.fields().items():
            out[name] = (np.dtype(dtype), shape, off)
            off += -(-int(np.prod(shape)) * np.dtype(dtype).itemsize // 64) * 64
        return out, off

    def views(self, buf):
        """Named views into a flat uint8 buffer (numpy array or torch tensor)."""
        layout, _ = self.layout()
        if isinstance(buf, np.ndarray):
            return {k: buf[o : o + int(np.prod(s)) * d.itemsize].view(d).reshape(s) for k, (d, s, o) in layout.items()}
        return {k: buf[o : o + int(np.prod(s)) * d.itemsize].view(_TORCH_DTYPES[d]).view(s) for k, (d, s, o) in layout.items()}

    def limits(self) -> np.ndarray:
        """Largest real totals per COSTS dimension that are guaranteed to fit (tokens and fragment slots
        up to the row and chunk packing, which `Collator` checks)."""
        return np.array([self.mols, (self.rows - 1) * self.row_len, (self.chunks - self.rows) * self.chunk_len,
                         self.bonds, self.formulas, self.spectra - 1, self.item_rows - 1, self.pairs - 1, self.peaks - 1])

    @classmethod
    def fit(cls, costs: np.ndarray, pair_budget: int, quantile: float, row_len: int, chunk_len: int,
            edges_per_peak: float) -> BatchShape:
        """Shape for batches of `pair_budget` pairs drawn from items with these costs (n, len(COSTS)).

        Shuffled items are packed by pairs alone; every other dimension is capped at its `quantile` over
        those batches (and at least the largest single item), so pairs nearly always bind and the other
        dimensions waste little padding. Edges (peak-item matches) are only known after matching; their
        cap is `edges_per_peak` per peak (and at least 32 per peak of the largest item, so a single item
        fits however small the set), and the rare batch beyond it is split.
        """
        unlimited = np.full(len(COSTS), np.iinfo(np.int64).max)
        unlimited[COSTS.index("pairs")] = pair_budget
        rng = np.random.default_rng(0)
        perm = rng.permutation(len(costs))
        ends = pack_greedy(costs[perm], unlimited)
        totals = np.add.reduceat(costs[perm], np.r_[0, ends[:-1]])
        totals = totals[:-1] if len(totals) > 1 else totals  # the last batch is partial
        caps = np.maximum(np.ceil(np.quantile(totals, quantile, axis=0)), costs.max(0)).astype(np.int64)
        caps[COSTS.index("pairs")] = pair_budget
        c = dict(zip(COSTS, caps.tolist(), strict=True))
        rows = -(-c["tokens"] // row_len) + 1
        up = lambda x: -(-int(x) // 64) * 64  # noqa: E731
        return cls(rows=rows, row_len=row_len, mols=up(c["mols"]), chunks=-(-c["frags"] // chunk_len) + rows,
                   chunk_len=chunk_len, bonds=up(max(c["bonds"], 1)), formulas=up(c["formulas"]),
                   spectra=up(c["spectra"] + 1), item_rows=up(c["item_rows"] + 1), pairs=up(c["pairs"] + 1),
                   peaks=up(c["peaks"] + 1),
                   edges=up(max(edges_per_peak * c["peaks"], 32 * costs[:, COSTS.index("peaks")].max())))


_TORCH_DTYPES = {np.dtype(k): v for k, v in ((np.uint8, torch.uint8), (np.int16, torch.int16), (np.int32, torch.int32),
                                             (np.int64, torch.int64), (np.float32, torch.float32), (np.bool_, torch.bool))}


@njit(cache=True)
def pack_greedy(costs, limits):
    """End index of each batch when items are taken in order and a batch closes as soon as the next item
    would exceed a limit (that item opens the next batch)."""
    n, D = costs.shape
    ends = np.empty(n, np.int64)
    k = 0
    tot = np.zeros(D, np.int64)
    for i in range(n):
        fits = True
        for d in range(D):
            if tot[d] + costs[i, d] > limits[d]:
                fits = False
                break
        if not fits and i > 0:
            ends[k] = i
            k += 1
            tot[:] = 0
        for d in range(D):
            tot[d] += costs[i, d]
    ends[k] = n
    return ends[: k + 1]


def item_costs(store: MolStore, n_peaks: np.ndarray, items: list[tuple[int, list[int]]], max_peaks: int) -> np.ndarray:
    """(n, len(COSTS)) batch costs of (molecule, spectra) items; `n_peaks` is every spectrum's peak count."""
    mols = np.array([m for m, _ in items])
    n_spec = np.array([len(s) for _, s in items])
    peaks = np.array([int(np.minimum(n_peaks[s], max_peaks).sum()) for _, s in items])
    atoms = store.atom_off[mols + 1] - store.atom_off[mols]
    frags = store.frag_off[mols + 1] - store.frag_off[mols]
    bonds = store.bond_off[mols + 1] - store.bond_off[mols]
    formulas = store.formula_off[mols + 1] - store.formula_off[mols]
    return np.stack([np.ones_like(mols), atoms + 1, frags, bonds, formulas, n_spec, n_spec * formulas, n_spec * frags, peaks],
                    1).astype(np.int64)


def pack_rows(sizes: np.ndarray, row_len: int, rows: int) -> tuple[np.ndarray, np.ndarray]:
    """First-fit-decreasing of token blocks into rows: (row, offset) per block."""
    free = np.full(rows, row_len)
    row = np.empty(len(sizes), np.int64)
    off = np.empty(len(sizes), np.int64)
    for i in np.argsort(-sizes, kind="stable"):
        r = int(np.argmax(free >= sizes[i]))
        if free[r] < sizes[i]:
            raise BatchOverflow("token rows")
        row[i], off[i] = r, row_len - free[r]
        free[r] -= sizes[i]
    return row, off


class Collator:
    """Turns a list of (molecule source, spectrum ids) into one flat buffer of `shape` (see BatchShape):
    {"buf": uint8 tensor, "n_spectra": real spectra, in item order}. Raises BatchOverflow if the items
    do not fit."""

    def __init__(self, spectra: SpectrumStore, shape: BatchShape, max_peaks: int = 128, intensity_power: float = 0.5,
                 tol_ppm: float = MATCH_PPM, tol_abs: float = MATCH_ABS):
        self.spectra = spectra
        self.shape = shape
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

    def __call__(self, batch: list[tuple[MoleculeSource, list[int]]]) -> dict:
        sp, shape = self.spectra, self.shape
        L, K = shape.row_len, shape.chunk_len
        n_mols = len(batch)
        if n_mols > shape.mols:
            raise BatchOverflow("molecules")
        _, nbytes = shape.layout()
        buf = np.zeros(nbytes, np.uint8)
        v = shape.views(buf)
        n_atoms = np.array([src.store.atom_off[src.index + 1] - src.store.atom_off[src.index] for src, _ in batch])
        row, off = pack_rows(n_atoms + 1, L, shape.rows)

        # Token rows: global token then atoms per molecule; pair codes default to masked, self on the diagonal.
        code = v["pair_code"]
        code[:] = SPD_MASKED * N_BOND_CODES + NO_BOND
        diag = np.arange(L)
        code[:, diag, diag] = SPD_SELF * N_BOND_CODES + NO_BOND
        n_bonds = n_formulas = 0
        bond_base, formula_base = np.zeros(n_mols, np.int64), np.zeros(n_mols, np.int64)
        mol_formula_mass, mol_formula_order, mol_formula_h, mol_formula_o = [], [], [], []
        for b, (src, _) in enumerate(batch):
            st, i = src.store, src.index
            n, r, o = int(n_atoms[b]), int(row[b]), int(off[b])
            tok = r * L + o
            v["tok_kind"][tok] = 1
            v["tok_kind"][tok + 1 : tok + 1 + n] = 2
            v["tok_mol"][tok : tok + 1 + n] = b
            v["tok_feat"][tok + 1 : tok + 1 + n] = st.atoms(i)
            v["mol_tok"][b] = tok
            v["mol_atoms"][b] = n
            bonds, bfeat = st.bond_arrays(i)
            bonds = bonds.astype(np.int64)
            spd = np.empty((n, n), np.int64)
            shortest_paths(n, bonds, spd)
            bond_type = np.zeros((n, n), np.int64)
            bond_type[bonds[:, 0], bonds[:, 1]] = bfeat[:, 0]
            bond_type[bonds[:, 1], bonds[:, 0]] = bfeat[:, 0]
            code[r, o + 1 : o + 1 + n, o + 1 : o + 1 + n] = spd * N_BOND_CODES + bond_type
            code[r, o, o + 1 : o + 1 + n] = SPD_GLOBAL_OUT * N_BOND_CODES + NO_BOND
            code[r, o + 1 : o + 1 + n, o] = SPD_GLOBAL_IN * N_BOND_CODES + NO_BOND
            nb = len(bonds)
            if n_bonds + nb > shape.bonds:
                raise BatchOverflow("bonds")
            v["bond_tok"][n_bonds : n_bonds + nb] = tok + 1 + bonds
            v["bond_u"][n_bonds : n_bonds + nb] = bonds[:, 0]
            v["bond_feat"][n_bonds : n_bonds + nb] = bfeat
            bond_base[b] = n_bonds
            n_bonds += nb
            fv, fm = st.formula_table(i)
            if n_formulas + len(fv) > shape.formulas:
                raise BatchOverflow("formulas")
            v["formula_vec"][n_formulas : n_formulas + len(fv)] = fv
            formula_base[b] = n_formulas
            n_formulas += len(fv)
            mol_formula_mass.append(np.asarray(fm, np.float64))
            mol_formula_order.append(np.argsort(mol_formula_mass[-1], kind="stable"))
            mol_formula_h.append(fv[:, I_H].astype(np.int64))
            mol_formula_o.append(fv[:, I_O].astype(np.int64))

        # Fragment slots, row by row; each row's fragments padded to whole chunks.
        v["frag_cut_bonds"][:] = -1
        frag_slot = np.zeros(n_mols, np.int64)
        frag_formula = [None] * n_mols
        slot = 0
        for r in range(int(row.max()) + 1):
            start = slot
            for b in sorted(np.flatnonzero(row == r), key=lambda b: off[b]):
                src = batch[b][0]
                lo, hi, cuts, cutb, ff = src.store.fragments(src.index)
                F = len(lo)
                if slot + F > shape.slots:
                    raise BatchOverflow("fragment slots")
                s = slice(slot, slot + F)
                v["frag_lo"][s] = lo.view(np.int64)
                v["frag_hi"][s] = hi.view(np.int64)
                v["frag_base"][s] = off[b] + 1
                v["frag_mol"][s] = b
                v["frag_cuts"][s] = cuts
                v["frag_cut_bonds"][s] = np.where(cutb >= 0, cutb + bond_base[b], -1)
                v["frag_formula"][s] = ff + formula_base[b]
                frag_slot[b] = slot
                frag_formula[b] = ff.astype(np.int64)
                slot += F
            slot = start + -(-(slot - start) // K) * K
            if slot > shape.slots:
                raise BatchOverflow("fragment slots")
            v["chunk_row"][start // K : slot // K] = r

        # Spectra: conditions, item tables, peaks and matches.
        S_dummy, R_dummy, Q_dummy = shape.spectra - 1, shape.item_rows - 1, shape.peaks - 1
        n_spec = n_rows = n_pairs = n_peaks = n_edges = 0
        bits = np.int64(1) << np.arange(ITEMS, dtype=np.int64)
        for b, (_, specs) in enumerate(batch):
            U = len(mol_formula_mass[b])
            F = len(frag_formula[b])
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
                if (n_spec + 1 > S_dummy or n_rows + U > R_dummy or n_pairs + F > shape.pairs - 1
                        or n_peaks + len(mz) > Q_dummy or n_edges + len(pk) > shape.edges):
                    raise BatchOverflow("spectra")
                w = it.astype(np.float64) ** self.power
                v["spec_mol"][n_spec] = b
                v["adduct_id"][n_spec] = a
                v["lib_id"][n_spec] = int(sp.lib_id[s])
                v["domain_id"][n_spec] = int(sp.domain_id[s])
                v["mode"][n_spec] = 1 if charge > 0 else 0
                v["ce"][n_spec] = sp.ce[s]
                v["precursor_mz"][n_spec] = p_mz
                v["log_range"][n_spec] = np.log(p_mz + 2.0)
                v["row_spec"][n_rows : n_rows + U] = n_spec
                v["item_valid"][n_rows : n_rows + U] = (ivalid * bits).sum(1)
                v["pair_frag"][n_pairs : n_pairs + F] = frag_slot[b] + np.arange(F)
                v["pair_row"][n_pairs : n_pairs + F] = frag_formula[b] + n_rows
                v["peak_spec"][n_peaks : n_peaks + len(mz)] = n_spec
                v["peak_w"][n_peaks : n_peaks + len(mz)] = w / w.sum()
                e = slice(n_edges, n_edges + len(pk))
                v["e_peak"][e] = pk + n_peaks
                v["e_item"][e] = item + n_rows * ITEMS
                v["e_dmz"][e] = d
                v["e_mz"][e] = mz[pk]
                n_spec += 1
                n_rows += U
                n_pairs += F
                n_peaks += len(mz)
                n_edges += len(pk)

        # Padding: every padded element points at the dummy spectrum / row / peak, whose one valid item is
        # reached by the padded pairs (there is always at least one), so all of it stays finite; padded
        # peaks weigh zero, so none of it reaches the loss or the gradient.
        v["spec_valid"][:n_spec] = True
        v["ce"][n_spec:] = np.nan
        v["log_range"][n_spec:] = np.log(2.0)
        v["row_spec"][n_rows:] = S_dummy
        v["item_valid"][R_dummy] = 1
        v["pair_row"][n_pairs:] = R_dummy
        v["peak_spec"][n_peaks:] = S_dummy
        v["e_peak"][n_edges:] = Q_dummy
        v["e_item"][n_edges:] = R_dummy * ITEMS
        v["e_mz"][n_edges:] = 100.0
        return {"buf": torch.from_numpy(buf), "n_spectra": n_spec}
