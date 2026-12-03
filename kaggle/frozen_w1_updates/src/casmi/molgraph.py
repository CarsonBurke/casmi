"""Molecular graphs for the inverse model's graph tower: a cross-run cache of featurised structures and
their collation into packed token rows.

A structure is stored as one byte record (`encode`): heavy-atom count, bond count, then the atom
features (`casmi.molstore.atom_features`), bond endpoints and bond features. Records live in an
append-only CSR cache keyed by SMILES (`graph_cache`, the fingerprint cache's machinery), so the
training corpus, the decoys, every eval pool and the test featurise each structure once ever.
Structures RDKit cannot parse, with an element outside `casmi.chem.ELEMENTS` or more than
`MAX_ATOMS` heavy atoms have an empty graph: they enter the model as their global token alone.

`pack_graphs` lays molecules out as the forward model's encoder expects them (`casmi.forward.model.
MoleculeEncoder`): token rows of a global token followed by the atoms, with attention biased by
shortest-path distance and bond type (`casmi.forward.data` codes) and masked between molecules.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import numpy as np
from numba import njit
from rdkit import Chem

from casmi.cache import CACHE, CSRCache, FingerprintCache
from casmi.chem import ELEMENT_INDEX
from casmi.forward.data import (
    N_BOND_CODES,
    NO_BOND,
    SPD_GLOBAL_IN,
    SPD_GLOBAL_OUT,
    SPD_MASKED,
    SPD_SELF,
    shortest_paths,
)
from casmi.molstore import _HYB, N_ATOM_FEAT, N_BOND_FEAT

MAX_ATOMS = 128
HEADER = 3  # atoms (uint8), bonds (uint16, little-endian)
EMPTY = np.zeros(HEADER, np.uint8)
_BOND_TYPES = {
    Chem.BondType.SINGLE: 1,
    Chem.BondType.DOUBLE: 2,
    Chem.BondType.TRIPLE: 3,
    Chem.BondType.AROMATIC: 4,
}


def encode_mol(mol: Chem.Mol | None) -> np.ndarray:
    """One parsed molecule's byte record (`EMPTY` if it has no usable graph).

    Single-pass over ring info, atoms and bonds into one bytearray (2.6x faster than calling
    `atom_features` + `bond_features`, bit-equal output).
    """
    if mol is None:
        return EMPTY
    n = mol.GetNumAtoms()
    if n == 0 or n > MAX_ATOMS:
        return EMPTY
    ri = mol.GetRingInfo()
    num_rings = [0] * n
    min_ring = [0] * n
    for ring in ri.AtomRings():
        rlen = len(ring)
        rlen_cap = rlen if rlen < 9 else 9
        for idx in ring:
            c = num_rings[idx]
            if c < 3:
                num_rings[idx] = c + 1
            mr = min_ring[idx]
            if mr == 0 or rlen_cap < mr:
                min_ring[idx] = rlen_cap
    m = mol.GetNumBonds()
    out = bytearray(HEADER + N_ATOM_FEAT * n + (2 + N_BOND_FEAT) * m)
    out[0] = n
    out[1] = m & 0xFF
    out[2] = m >> 8
    pos = HEADER
    elem_get = ELEMENT_INDEX.get
    hyb_get = _HYB.get
    for a in mol.GetAtoms():
        el = elem_get(a.GetSymbol())
        if el is None:
            return EMPTY
        i = a.GetIdx()
        deg = a.GetDegree()
        hs = a.GetTotalNumHs()
        fc = a.GetFormalCharge()
        val = a.GetTotalValence()
        out[pos] = el
        out[pos + 1] = deg if deg < 6 else 6
        out[pos + 2] = hs if hs < 4 else 4
        out[pos + 3] = (2 if fc > 2 else (-2 if fc < -2 else fc)) + 2
        out[pos + 4] = 1 if a.GetIsAromatic() else 0
        out[pos + 5] = num_rings[i]
        out[pos + 6] = min_ring[i]
        out[pos + 7] = hyb_get(a.GetHybridization(), 0)
        out[pos + 8] = val if val < 6 else 6
        pos += N_ATOM_FEAT
    bpos = pos
    fpos = pos + 2 * m
    bt_get = _BOND_TYPES.get
    for b in mol.GetBonds():
        out[bpos] = b.GetBeginAtomIdx()
        out[bpos + 1] = b.GetEndAtomIdx()
        bpos += 2
        out[fpos] = bt_get(b.GetBondType(), 1)
        out[fpos + 1] = 1 if b.GetIsConjugated() else 0
        out[fpos + 2] = 1 if b.IsInRing() else 0
        fpos += N_BOND_FEAT
    return np.frombuffer(out, dtype=np.uint8)


def encode(smiles: str) -> np.ndarray:
    """One structure's byte record (`EMPTY` if it has no usable graph)."""
    return encode_mol(Chem.MolFromSmiles(smiles))


def _graph_chunk(smiles: list[str]) -> tuple[np.ndarray, None, np.ndarray]:
    parts = [encode(s) for s in smiles]
    return np.concatenate(parts), None, np.array([len(p) for p in parts], np.int64)


class GraphCache(FingerprintCache):
    """Legacy inverse records, packed from the shared drawn graphs once the database build is available."""

    def __init__(self, root: Path, drawn: CSRCache):
        super().__init__(root, _graph_chunk, idx_dtype=np.uint8, val_dtype=None)
        self.drawn = drawn

    def plan(self, smiles: list[str], chunk: int, workers: int):
        database = self.drawn.root / "database.json"
        if not database.is_file():
            return None, None
        import polars as pl

        names = pl.Series("smiles", smiles, dtype=pl.String)
        if database.is_symlink():
            # Kaggle mounts each shipped file through a symlink to read-only input.
            rows = (names.to_frame().join(self.drawn.found(names), on="smiles", how="left", maintain_order="left")
                    ["row"].fill_null(-1).to_numpy())
        else:
            rows = self.drawn.rows(names, workers)
        tasks = []
        for i in range(0, len(rows), chunk):
            part = rows[i : i + chunk]
            missing = [smiles[i + j] for j in np.flatnonzero(part < 0)]
            tasks.append((self.drawn.root, part, missing))
        return _drawn_chunk, tasks


def graph_cache() -> GraphCache:
    """Graph records cached across runs; the name pins the record layout and the feature definitions."""
    from casmi.structure.graph import graph_cache as drawn_cache

    return GraphCache(CACHE / f"molgraph_a{N_ATOM_FEAT}_b{N_BOND_FEAT}_max{MAX_ATOMS}", drawn_cache())


@cache
def _drawn_columns(path: Path) -> dict[str, np.ndarray]:
    """The immutable prefix for this append, mapped once per worker."""
    from casmi.structure.graph import GROUPS

    return {name: np.asarray(col) for name, col in CSRCache(path, None, GROUPS).columns().items()}


def _drawn_chunk(task: tuple[Path, np.ndarray, list[str]]) -> tuple[dict, dict]:
    from casmi.structure.graph import CHARGE, HS

    path, rows, missing = task
    data = _drawn_columns(path)
    known = rows >= 0
    records, lengths = _pack_drawn(rows if not missing else rows[known], data["atom"], data["atom_off"], data["bond"],
                                   data["bond_feat"], data["bond_off"], HS, CHARGE)
    if missing:
        new, _, new_lengths = _graph_chunk(missing)
        sizes = np.empty(len(rows), np.int64)
        sizes[known], sizes[~known] = lengths, new_lengths
        records = _interleave_graph_records(records, new, sizes, known)
        lengths = sizes
    return {"idx": records}, {"off": lengths}


@njit(cache=True)
def _interleave_graph_records(known, missing, lengths, use_known):
    output = np.empty(lengths.sum(), np.uint8)
    k = m = start = 0
    for i, length in enumerate(lengths):
        if use_known[i]:
            output[start : start + length] = known[k : k + length]
            k += length
        else:
            output[start : start + length] = missing[m : m + length]
            m += length
        start += length
    return output


@njit(cache=True)
def _pack_drawn(rows, atom, atom_off, bond, bond_feat, bond_off, hydrogens, charge):
    lengths = HEADER + N_ATOM_FEAT * (atom_off[rows + 1] - atom_off[rows])
    lengths += (2 + N_BOND_FEAT) * (bond_off[rows + 1] - bond_off[rows])
    records = np.empty(lengths.sum(), np.uint8)
    at = 0
    for row in rows:
        a0, a1 = atom_off[row], atom_off[row + 1]
        b0, b1 = bond_off[row], bond_off[row + 1]
        n, m = a1 - a0, b1 - b0
        records[at : at + HEADER] = (n, m & 0xFF, m >> 8)
        at += HEADER
        for a in range(a0, a1):
            for f in range(N_ATOM_FEAT):
                records[at + f] = atom[a, f]
            records[at + hydrogens] = min(atom[a, hydrogens], 4)
            records[at + charge] = min(max(atom[a, charge], -2), 2) + 2
            at += N_ATOM_FEAT
        for b in range(b0, b1):
            records[at : at + 2] = bond[b]
            at += 2
        for b in range(b0, b1):
            records[at : at + N_BOND_FEAT] = bond_feat[b]
            at += N_BOND_FEAT
    return records, lengths


class GraphStore:
    """Graph records as CSR rows (`data` bytes, `off` row offsets)."""

    def __init__(self, data: np.ndarray, off: np.ndarray):
        self.data, self.off = data, off

    @classmethod
    def cached(cls, cache: FingerprintCache) -> GraphStore:
        data, _, off = cache.arrays()
        return cls(data, off)

    def __len__(self) -> int:
        return len(self.off) - 1

    def atoms(self, rows: np.ndarray) -> np.ndarray:
        """Heavy atoms of each row's structure (0 for an empty graph)."""
        return np.asarray(self.data[self.off[rows]], np.int64)

    def gather(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(records concatenated, their offsets) of these rows, in order."""
        starts = self.off[rows]
        lens = self.off[rows + 1] - starts
        out_off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        pos = np.arange(int(out_off[-1]), dtype=np.int64) + np.repeat(starts - out_off[:-1], lens)
        return np.asarray(self.data[pos]), out_off


@njit(cache=True, nogil=True)
def _fill(data, off, slot, row, start, row_len, feat, kind, tok_mol, pair, mol_tok, tok, length):
    """Writes each gathered molecule i (into molecule slot slot[i], token row row[i] from position
    start[i]; skipped when row[i] < 0) into the batch arrays."""
    A = tok.shape[1]
    spd = np.empty((MAX_ATOMS, MAX_ATOMS), np.int64)
    for i in range(len(slot)):
        r = row[i]
        if r < 0:
            continue
        s, o, rec = slot[i], start[i], off[i]
        n = data[rec]
        m = data[rec + 1] + 256 * data[rec + 2]
        base = r * row_len + o
        kind[base] = 1
        tok_mol[base] = s
        mol_tok[s] = base
        length[s] = 1 + n
        for t in range(A):
            tok[s, t] = base + t if t <= n else base
        at = rec + HEADER
        for a in range(n):
            kind[base + 1 + a] = 2
            tok_mol[base + 1 + a] = s
            for f in range(N_ATOM_FEAT):
                feat[base + 1 + a, f] = data[at + a * N_ATOM_FEAT + f]
        bd = at + n * N_ATOM_FEAT
        bf = bd + 2 * m
        bonds = np.empty((m, 2), np.int64)
        for b in range(m):
            bonds[b, 0] = data[bd + 2 * b]
            bonds[b, 1] = data[bd + 2 * b + 1]
        shortest_paths(n, bonds, spd)
        for u in range(n):
            for v in range(n):
                pair[r, o + 1 + u, o + 1 + v] = spd[u, v] * N_BOND_CODES  # bond code 0: not bonded
            pair[r, o, o + 1 + u] = SPD_GLOBAL_OUT * N_BOND_CODES + NO_BOND
            pair[r, o + 1 + u, o] = SPD_GLOBAL_IN * N_BOND_CODES + NO_BOND
        for b in range(m):
            u, v = bonds[b, 0], bonds[b, 1]
            t = data[bf + b * N_BOND_FEAT]  # bond type
            pair[r, o + 1 + u, o + 1 + v] += t
            pair[r, o + 1 + v, o + 1 + u] += t


def pack_graphs(store: GraphStore, rows: np.ndarray, slots: np.ndarray, out: dict, pack) -> np.ndarray:
    """Writes the molecules of store `rows` into molecule `slots` of a batch's graph fields `out`
    (views: g_feat, g_kind, g_mol, g_pair, g_mol_tok, g_tok, g_len; already reset by `reset_graphs`),
    packed first-fit decreasing into its token rows by `pack(sizes, row_len, rows)`. Returns which
    molecules fit (the others are left out)."""
    R, L, _ = out["g_pair"].shape
    data, off = store.gather(rows)
    sizes = 1 + np.asarray(data[off[:-1]], np.int64)
    row, start = pack(sizes, L, R)
    _fill(data, off, np.asarray(slots, np.int64), row, start, L, out["g_feat"], out["g_kind"], out["g_mol"], out["g_pair"],
          out["g_mol_tok"], out["g_tok"], out["g_len"])
    return row >= 0


def reset_graphs(out: dict, dummy: int) -> None:
    """Graph fields (zeroed) made empty: every token padding (attending to itself only) owned by
    molecule slot `dummy`, and every molecule slot one token long (token 0), so that attention over
    an empty slot's tokens stays finite."""
    out["g_pair"][:] = SPD_MASKED * N_BOND_CODES + NO_BOND
    L = out["g_pair"].shape[1]
    diag = np.arange(L)
    out["g_pair"][:, diag, diag] = SPD_SELF * N_BOND_CODES + NO_BOND
    out["g_mol"][:] = dummy
    out["g_len"][:] = 1

