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
shortest-path distance and bond type (`casmi.forward.data` codes) and masked between molecules. The host
batch carries each token row's bonds (`graph_fields`: endpoints and type, ~1 MB per 4,096 molecules); the pair
codes (rows x L x L, 18 MB per 4,096 molecules) are built from them on the device (`graph_pairs`), where the
shortest paths are a few batched matrix products instead of a BFS per molecule on the host.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import numpy as np
import torch
from numba import njit
from rdkit import Chem

from casmi.cache import CACHE, CSRCache, FingerprintCache
from casmi.chem import ELEMENT_INDEX
from casmi.forward.data import (
    MAX_SPD,
    N_BOND_CODES,
    NO_BOND,
    SPD_GLOBAL_IN,
    SPD_GLOBAL_OUT,
    SPD_MASKED,
    SPD_SELF,
)
from casmi.molstore import N_ATOM_FEAT, N_BOND_FEAT, atom_features, bond_features

MAX_ATOMS = 128
HEADER = 3  # atoms (uint8), bonds (uint16, little-endian)
# Bond slots per token of a row. A row overflows only if its molecules' bonds exceed 3 per token (global tokens
# included), an average heavy-atom degree above 6: none in chemistry (ferrocene's iron has 10 bonds, its average 3.6).
BONDS_PER_TOKEN = 3
EMPTY = np.zeros(HEADER, np.uint8)


def encode(smiles: str) -> np.ndarray:
    """One structure's byte record (`EMPTY` if it has no usable graph)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not 0 < mol.GetNumAtoms() <= MAX_ATOMS or any(a.GetSymbol() not in ELEMENT_INDEX for a in mol.GetAtoms()):
        return EMPTY
    bonds, bfeat = bond_features(mol)
    n, m = mol.GetNumAtoms(), len(bonds)
    return np.concatenate([np.array([n, m & 0xFF, m >> 8], np.uint8), atom_features(mol).astype(np.uint8).ravel(),
                           bonds.astype(np.uint8).ravel(), bfeat.astype(np.uint8).ravel()])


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

    def take(self, rows: np.ndarray) -> GraphStore:
        """These rows as a store in memory (row i = rows[i])."""
        return GraphStore(*self.gather(rows))

    def gather(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(records concatenated, their offsets) of these rows, in order."""
        starts = self.off[rows]
        lens = self.off[rows + 1] - starts
        out_off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        pos = np.arange(int(out_off[-1]), dtype=np.int64) + np.repeat(starts - out_off[:-1], lens)
        return np.asarray(self.data[pos]), out_off


def graph_fields(rows: int, row_len: int, mols: int, tower_tokens: int) -> dict:
    """The batch fields of `rows` graph token rows of `row_len` for `mols` molecule slots: per token its atom
    features, kind (0 padding, 1 global, 2 atom) and molecule slot; per row its bonds (endpoints within the row,
    and type, 0 for an empty slot); per molecule its global token, its first `tower_tokens` tokens and length."""
    assert row_len <= 256, "bond endpoints are bytes"
    B = BONDS_PER_TOKEN * row_len
    return {
        "g_feat": (np.uint8, (rows * row_len, N_ATOM_FEAT)),
        "g_kind": (np.uint8, (rows * row_len,)),
        "g_mol": (np.int16, (rows * row_len,)),
        "g_bond_pos": (np.uint8, (rows, B, 2)),
        "g_bond": (np.uint8, (rows, B)),
        "g_mol_tok": (np.int32, (mols,)),
        "g_tok": (np.int32, (mols, tower_tokens)),
        "g_len": (np.int16, (mols,)),
    }


@njit(cache=True, nogil=True)
def _fill(data, off, slot, row, start, row_len, feat, kind, tok_mol, bond_pos, bond, mol_tok, tok, length):
    """Writes each gathered molecule i (into molecule slot slot[i], token row row[i] from position
    start[i]; skipped when row[i] < 0) into the batch arrays: its tokens, and its bonds after the bonds
    already in its row. Returns the first molecule whose row's bond slots overflow (-1 if none)."""
    A = tok.shape[1]
    rows, capacity = bond.shape
    used = np.zeros(rows, np.int64)
    for r in range(rows):
        while used[r] < capacity and bond[r, used[r]] != 0:
            used[r] += 1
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
        if used[r] + m > capacity:
            return i
        bd = at + n * N_ATOM_FEAT
        bf = bd + 2 * m
        for b in range(m):
            e = used[r] + b
            bond_pos[r, e, 0] = o + 1 + data[bd + 2 * b]
            bond_pos[r, e, 1] = o + 1 + data[bd + 2 * b + 1]
            bond[r, e] = data[bf + b * N_BOND_FEAT]  # bond type, 1..4
        used[r] += m
    return -1


def pack_graphs(store: GraphStore, rows: np.ndarray, slots: np.ndarray, out: dict, pack) -> np.ndarray:
    """Writes the molecules of store `rows` into molecule `slots` of a batch's graph fields `out`
    (`graph_fields` views, already reset by `reset_graphs`), packed first-fit decreasing into its token
    rows by `pack(sizes, row_len, rows)`. Returns which molecules fit (the others are left out)."""
    R = out["g_bond"].shape[0]
    L = out["g_kind"].shape[0] // R
    data, off = store.gather(rows)
    sizes = 1 + np.asarray(data[off[:-1]], np.int64)
    row, start = pack(sizes, L, R)
    over = _fill(data, off, np.asarray(slots, np.int64), row, start, L, out["g_feat"], out["g_kind"], out["g_mol"],
                 out["g_bond_pos"], out["g_bond"], out["g_mol_tok"], out["g_tok"], out["g_len"])
    if over >= 0:
        raise ValueError(f"store row {rows[over]}: a token row's bonds exceed {out['g_bond'].shape[1]} slots")
    return row >= 0


def reset_graphs(out: dict, dummy: int) -> None:
    """Graph fields made empty: every token padding (attending to itself only) owned by molecule slot
    `dummy`, no bonds, and every molecule slot one token long (token 0), so that attention over an
    empty slot's tokens stays finite."""
    out["g_kind"][:] = 0
    out["g_bond"][:] = 0
    out["g_bond_pos"][:] = 0
    out["g_mol"][:] = dummy
    out["g_len"][:] = 1


def graph_pairs(batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """The graph tower's pair codes (rows, L, L; uint8, as the host build stored them) of a batch's graph fields, built on their device: between
    two atoms of a molecule, their shortest-path distance (capped: MAX_SPD + 1 is farther or unreachable) times
    N_BOND_CODES plus their bond type (0: not bonded); between a molecule's global token and its atoms,
    SPD_GLOBAL_OUT / SPD_GLOBAL_IN; a global or padding token with itself, SPD_SELF; every other pair masked.

    Distances are breadth-first levels by batched matrix products of the reached set with the adjacency (values
    are path counts below L, exact in half precision): MAX_SPD products of rows x L x L, ~5% of the tower's
    work."""
    pos, bond = batch["g_bond_pos"].long(), batch["g_bond"].long()
    R, B = bond.shape
    L = batch["g_kind"].shape[0] // R
    kind, mol = batch["g_kind"].view(R, L), batch["g_mol"].view(R, L)
    atom, glob = kind == 2, kind == 1
    same = mol[:, :, None] == mol[:, None, :]
    base = torch.arange(R, device=bond.device)[:, None] * (L * L)
    uv = (base + pos[..., 0] * L + pos[..., 1]).view(-1)
    vu = (base + pos[..., 1] * L + pos[..., 0]).view(-1)
    dtype = torch.float16 if bond.is_cuda else torch.float32
    bonded = (bond > 0).view(-1).to(dtype)
    adj = torch.zeros(R * L * L, dtype=dtype, device=bond.device)
    adj = adj.index_add(0, uv, bonded).index_add(0, vu, bonded).view(R, L, L)
    eye = torch.eye(L, dtype=torch.bool, device=bond.device)
    seen = eye & atom[:, :, None]
    spd = torch.full((R, L, L), MAX_SPD + 1, dtype=torch.int64, device=bond.device).masked_fill(seen, 0)
    for d in range(1, MAX_SPD + 1):
        reached = (torch.bmm(seen.to(dtype), adj) > 0) | seen
        spd = spd.masked_fill(reached & ~seen, d)
        seen = reached
    code = torch.full((R, L, L), SPD_MASKED * N_BOND_CODES + NO_BOND, dtype=torch.int64, device=bond.device)
    code = torch.where(atom[:, :, None] & atom[:, None, :] & same, spd * N_BOND_CODES, code)
    code = torch.where(glob[:, :, None] & atom[:, None, :] & same, SPD_GLOBAL_OUT * N_BOND_CODES + NO_BOND, code)
    code = torch.where(atom[:, :, None] & glob[:, None, :] & same, SPD_GLOBAL_IN * N_BOND_CODES + NO_BOND, code)
    code = torch.where(eye & ~atom[:, :, None], SPD_SELF * N_BOND_CODES + NO_BOND, code)
    code = code.view(-1).index_add(0, uv, bond.view(-1)).index_add(0, vu, bond.view(-1)).view(R, L, L)
    return code.to(torch.uint8)  # what a compiled backward keeps of it, where int64 would be 8x

