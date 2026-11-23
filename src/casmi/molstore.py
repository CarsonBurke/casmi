"""Packed, memory-mapped molecule store: graph features and bond-cleavage fragments.

Candidate molecules can live in one store shared by every run (`mol_cache`, keyed by SMILES), so that a
run featurises only the molecules no earlier run has. A store of fixed molecules in a fixed order
(the training corpus, indexed by molecule id) is built at a path (`build_store`). Both hold the same records:
  atom_feat      (A, N_ATOM_FEAT) int8      atom_off   (M+1,)
  bonds          (B, 2) int16, bond_feat (B, N_BOND_FEAT) int8   bond_off (M+1,)
  frag_lo/hi     (F,) uint64 atom bitmasks; frag_cuts (F,) int8; frag_cut_bonds (F, K) int16;
  frag_formula   (F,) int32 index into the molecule's unique formulas      frag_off (M+1,)
  formulas       (U, n_elements) int16; formula_mass (U,) float64          formula_off (M+1,)
  status         (M,) int8: 0 ok, 1 fragments truncated to K-1 cuts, 2 unusable molecule
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import inspect
import math
import multiprocessing as mp
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rdkit import Chem
from tqdm import tqdm

from casmi import fragments
from casmi.cache import CACHE, CSRCache, random_access, read_ahead
from casmi.chem import ELEMENT_INDEX, ELEMENT_MASSES, ELEMENTS
from casmi.fragments import fragment, mol_graph

N_ATOM_FEAT = 9
N_BOND_FEAT = 3
MAX_K = 3
MAX_FRAGMENTS = 8192

_HYB = {
    Chem.HybridizationType.SP: 1,
    Chem.HybridizationType.SP2: 2,
    Chem.HybridizationType.SP3: 3,
    Chem.HybridizationType.SP3D: 4,
    Chem.HybridizationType.SP3D2: 4,
}


def atom_features(mol: Chem.Mol) -> np.ndarray:
    n = mol.GetNumAtoms()
    ri = mol.GetRingInfo()
    if n:
        ri.NumRings()  # preserve rejection of uninitialized ring information
    ring_count, ring_min = [0] * n, [0] * n
    for ring in ri.AtomRings():
        size = min(len(ring), 9)
        for i in ring:
            ring_count[i] += 1
            if not ring_min[i] or size < ring_min[i]:
                ring_min[i] = size
    feats = np.empty((n, N_ATOM_FEAT), np.int8)
    for i in range(n):
        a = mol.GetAtomWithIdx(i)
        feats[i] = (
            ELEMENT_INDEX[a.GetSymbol()],
            min(a.GetDegree(), 6),
            min(a.GetTotalNumHs(), 4),
            max(-2, min(2, a.GetFormalCharge())) + 2,
            int(a.GetIsAromatic()),
            min(ring_count[i], 3),
            ring_min[i],
            _HYB.get(a.GetHybridization(), 0),
            min(a.GetTotalValence(), 6),
        )
    return feats


def bond_features(mol: Chem.Mol) -> tuple[np.ndarray, np.ndarray]:
    types = {Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2, Chem.BondType.TRIPLE: 3, Chem.BondType.AROMATIC: 4}
    bonds, feats = [], []
    for i in range(mol.GetNumBonds()):
        b = mol.GetBondWithIdx(i)
        bonds.append((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
        feats.append((types.get(b.GetBondType(), 1), int(b.GetIsConjugated()), int(b.IsInRing())))
    return np.asarray(bonds, np.int16).reshape(-1, 2), np.asarray(feats, np.int8).reshape(-1, N_BOND_FEAT)


@dataclass
class MolRecord:
    status: int
    atom_feat: np.ndarray
    bonds: np.ndarray
    bond_feat: np.ndarray
    frag_lo: np.ndarray
    frag_hi: np.ndarray
    frag_cuts: np.ndarray
    frag_cut_bonds: np.ndarray
    frag_formula: np.ndarray
    formulas: np.ndarray
    formula_mass: np.ndarray


def _empty_record() -> MolRecord:
    z = np.zeros
    return MolRecord(
        2, z((0, N_ATOM_FEAT), np.int8), z((0, 2), np.int16), z((0, N_BOND_FEAT), np.int8),
        z(0, np.uint64), z(0, np.uint64), z(0, np.int8), z((0, MAX_K), np.int16), z(0, np.int32),
        z((0, len(ELEMENTS)), np.int16), z(0, np.float64),
    )


def unique_formulas(formulas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`np.unique(formulas, axis=0, return_inverse=True)`, several times faster: each row as one integer in
    mixed radix (column ranges as digits, the first column most significant) orders the rows as the
    row-wise sort does. Falls back to the row-wise sort when the ranges' product overflows int64."""
    if not len(formulas):
        return np.unique(formulas, axis=0, return_inverse=True)
    lo = formulas.min(0).astype(np.int64)
    span = formulas.max(0).astype(np.int64) - lo + 1
    if math.prod(span.tolist()) >= 1 << 63:
        return np.unique(formulas, axis=0, return_inverse=True)
    weights = np.r_[np.cumprod(span[:0:-1])[::-1], 1]
    _, first, inverse = np.unique((formulas - lo) @ weights, return_index=True, return_inverse=True)
    return formulas[first], inverse


def process_smiles(smiles: str, max_k: int = MAX_K, max_fragments: int = MAX_FRAGMENTS) -> MolRecord:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return _empty_record()
    graph = mol_graph(mol)
    if graph is None:
        return _empty_record()
    status = 0
    frags = fragment(graph, max_k, max_fragments)
    if frags.overflowed:
        frags = fragment(graph, max_k - 1, max_fragments)
        status = 1
        if frags.overflowed:
            return _empty_record()
    uniq, inverse = unique_formulas(frags.formulas)
    bonds, bfeat = bond_features(mol)
    cut_bonds = np.full((len(frags.lo), MAX_K), -1, np.int16)
    cut_bonds[:, : frags.cut_bonds.shape[1]] = frags.cut_bonds
    return MolRecord(
        status,
        atom_features(mol),
        bonds,
        bfeat,
        frags.lo,
        frags.hi,
        frags.n_cuts,
        cut_bonds,
        inverse.astype(np.int32).ravel(),
        uniq.astype(np.int16),
        uniq.astype(np.float64) @ ELEMENT_MASSES,
    )


def record_from_graph(atom_feat: np.ndarray, bonds: np.ndarray, bond_feat: np.ndarray, hydrogens: np.ndarray,
                      max_k: int = MAX_K, max_fragments: int = MAX_FRAGMENTS) -> MolRecord:
    """`process_smiles`'s record from the structure's featurised graph, without RDKit: `atom_feat` as
    `atom_features` gives it, `bonds` and `bond_feat` as `bond_features` does (RDKit's bond order, which
    `frag_cut_bonds` indexes), and the exact hydrogen counts (`atom_feat` clips them at 4). A graph of no atoms
    is an unusable molecule.

    The fragment half repeats `process_smiles`'s: that function's source names the shared store
    (`_featuriser_digest`), so it is left as it is, and `tests/test_molstore.py` holds the two equal record for
    record."""
    n = len(atom_feat)  # charges as atom_feat clips them: fragmenting reads elements, hydrogens and bonds alone
    if not 0 < n <= fragments.MAX_ATOMS:
        return _empty_record()
    graph = fragments.MolGraph(atom_feat[:, 0].astype(np.int8), np.asarray(hydrogens, np.int8),
                               (atom_feat[:, 3].astype(np.int8) - 2), np.asarray(bonds, np.int16).reshape(-1, 2),
                               bond_feat[:, 0].astype(np.int8), bond_feat[:, 2].astype(np.bool_))
    status = 0
    frags = fragment(graph, max_k, max_fragments)
    if frags.overflowed:
        frags = fragment(graph, max_k - 1, max_fragments)
        status = 1
        if frags.overflowed:
            return _empty_record()
    uniq, inverse = unique_formulas(frags.formulas)
    cut_bonds = np.full((len(frags.lo), MAX_K), -1, np.int16)
    cut_bonds[:, : frags.cut_bonds.shape[1]] = frags.cut_bonds
    return MolRecord(status, np.asarray(atom_feat, np.int8), graph.bonds, np.asarray(bond_feat, np.int8), frags.lo,
                     frags.hi, frags.n_cuts, cut_bonds, inverse.astype(np.int32).ravel(), uniq.astype(np.int16),
                     uniq.astype(np.float64) @ ELEMENT_MASSES)


# Record columns by the row offsets they share (`casmi.cache.Groups`): the store's arrays.
GROUPS = {
    "atom_off": {"atom_feat": (np.int8, (N_ATOM_FEAT,))},
    "bond_off": {"bonds": (np.int16, (2,)), "bond_feat": (np.int8, (N_BOND_FEAT,))},
    "frag_off": {"frag_lo": (np.uint64, ()), "frag_hi": (np.uint64, ()), "frag_cuts": (np.int8, ()),
                 "frag_cut_bonds": (np.int16, (MAX_K,)), "frag_formula": (np.int32, ())},
    "formula_off": {"formulas": (np.int16, (len(ELEMENTS),)), "formula_mass": (np.float64, ())},
    None: {"status": (np.int8, ())},
}
COLUMNS = {name: spec for cols in GROUPS.values() for name, spec in cols.items()}


def _record_columns(smiles: list[str]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """A chunk's records as columns (entries concatenated in order) and each group's row lengths."""
    recs = [process_smiles(s) for s in smiles]
    values = {name: np.concatenate([np.asarray(getattr(r, name), dtype).reshape(-1, *shape) for r in recs])
              for name, (dtype, shape) in COLUMNS.items()}
    lengths = {g: np.array([len(getattr(r, next(iter(cols)))) for r in recs], np.int64)
               for g, cols in GROUPS.items() if g is not None}
    return values, lengths


def build_store(smiles: list[str], out: Path, workers: int = 20, chunk: int = 256) -> None:
    """Process SMILES in parallel and stream the packed arrays to disk, molecule i being `smiles[i]`."""
    out.mkdir(parents=True, exist_ok=True)
    lengths = {g: [] for g in GROUPS if g is not None}
    chunks = [smiles[i : i + chunk] for i in range(0, len(smiles), chunk)]
    with contextlib.ExitStack() as stack, mp.get_context("forkserver").Pool(workers) as pool:
        tmp = {name: stack.enter_context(open(out / f"{name}.bin", "wb")) for name in COLUMNS}
        for values, lens in tqdm(pool.imap(_record_columns, chunks), total=len(chunks), desc=f"molstore {out.name}"):
            for name, f in tmp.items():
                f.write(values[name].tobytes())
            for g, n in lens.items():
                lengths[g].append(n)
    for name, (dtype, shape) in COLUMNS.items():
        np.save(out / f"{name}.npy", np.fromfile(out / f"{name}.bin", dtype).reshape(-1, *shape))
        (out / f"{name}.bin").unlink()
    for g, n in lengths.items():
        np.save(out / f"{g}.npy", np.r_[0, np.cumsum(np.concatenate(n))].astype(np.int64))


# Featuriser digests whose code changed but whose records did not, each to the digest of the store it reads: a
# refactor shown byte-identical on real structures keeps the store (hundreds of GB) rather than renaming it. A
# digest absent here names its own store, so any change not shown identical still never reads a stale one.
SAME_RECORDS = {
    # 4bf8d82a (atoms and bonds indexed directly, ring membership summarised once): every column of process_smiles
    # equal on 8,020 eval-pool SMILES and 20 edge cases against main 7f6b7acc
    "901c868be249": "b370d7adc364",
}


def store_digest() -> str:
    """The digest naming the shared store: the featuriser's (`_featuriser_digest`), or the one whose records it
    is shown to repeat (`SAME_RECORDS`)."""
    digest = _featuriser_digest()
    return SAME_RECORDS.get(digest, digest)


def _featuriser_digest() -> str:
    """Identity of everything a record depends on besides RDKit (whose version names `CACHE`): the
    featurising code (all of `casmi.fragments`, this module's record functions), the element table and
    the record layout. Changing any of it names a new shared store, so a stale one is never read (the
    old one is left for deletion)."""
    sources = [fragments, atom_features, bond_features, unique_formulas, _empty_record, process_smiles, _record_columns]
    code = [ast.dump(_without_docstrings(ast.parse(inspect.getsource(x)))) for x in sources]
    tables = repr((ELEMENTS, ELEMENT_MASSES.tolist(), _HYB, GROUPS, MAX_K, MAX_FRAGMENTS))
    return hashlib.sha1("\n".join([*code, tables]).encode()).hexdigest()[:12]


def _without_docstrings(tree: ast.Module) -> ast.Module:
    """`tree` without its docstrings, so that (with comments and layout, which the syntax tree drops)
    editing them keeps the featuriser's identity."""
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                and isinstance(body[0].value.value, str):
            node.body = body[1:] or [ast.Pass()]
    return tree


def mol_cache(cache: Path | None = None) -> CSRCache:
    """The candidate molecules' records shared across runs, keyed by exact SMILES (an InChIKey prefix would
    merge stereoisomers, whose atom order and so records can differ). The name pins the featuriser and
    the fragment limits, which decide a molecule's status. Records it lacks are made from the drawn-graph
    store (`GraphRecordCache`)."""
    from casmi.structure.graph import graph_cache

    root = CACHE if cache is None else cache / CACHE.name
    return GraphRecordCache(root / f"molstore_k{MAX_K}_f{MAX_FRAGMENTS}_{store_digest()}", graph_cache(cache))


class GraphRecordCache(CSRCache):
    """A shared record store whose new records are made from drawn graphs (`casmi.structure.graph`) without RDKit
    (`record_from_graph`): the graph store holds every database row already and parses only the structures it
    lacks, once for every store that reads them. Records equal `process_smiles`'s (`tests/test_molstore.py`). A
    graph store without its database rows (`database.json`; not built, or not shipped) is not used: records are
    `process_smiles`'s then, and the graph store is left for its database rows to come first."""

    def __init__(self, root: Path, graphs: CSRCache):
        super().__init__(root, _record_columns, GROUPS)
        self.graphs = graphs

    def plan(self, smiles: list[str], chunk: int, workers: int):
        database = self.graphs.root / "database.json"
        if not database.is_file():
            return None, None
        import polars as pl

        names = pl.Series("smiles", smiles, dtype=pl.String)
        if database.is_symlink():
            rows = (names.to_frame().join(self.graphs.found(names), on="smiles", how="left", maintain_order="left")
                    ["row"].fill_null(-1).to_numpy())
        else:
            rows = self.graphs.rows(names, workers)
        tasks = []
        for i in range(0, len(rows), chunk):
            part = rows[i : i + chunk]
            missing = [smiles[i + j] for j in np.flatnonzero(part < 0)]
            tasks.append((str(self.graphs.root), part, missing))
        return _graph_record_columns, tasks


def featurise(smiles: list[str], workers: int = 4, chunk: int = 256):
    """The records of `smiles`, in order, as chunks of `_record_columns` (columns, each group's row lengths), made
    as the shared cache makes those it lacks (`GraphRecordCache.plan`: from the drawn graphs, RDKit only for a
    structure the graph store lacks, which it then holds) on `workers` processes, without reading or writing the
    record cache. A record costs about 3.4 ms of CPU made again, against tens of milliseconds of wall read from a
    sparse place in the shared cache, which decompresses a whole extent of each of its column files a record
    (`kpack._Gather`; job r2-widen-prof, 2026-11-21: 31,646 made in 27 s on 4 processes, 44,887 gathered in about
    1,550 s). For `kpack.append_records`."""
    from casmi.cache import _imap_tasks

    compute, tasks = mol_cache().plan(smiles, chunk, workers)
    if compute is None:
        compute, tasks = _record_columns, [smiles[i : i + chunk] for i in range(0, len(smiles), chunk)]
    yield from _imap_tasks(compute, tasks, workers, "featurise")


_GRAPHS: dict[str, dict[str, np.ndarray]] = {}  # per worker: the graph store's columns, by root


def _graph_record_columns(task: tuple[str, np.ndarray, list[str]]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """`_record_columns` of the structures at these rows of a drawn-graph store. Packs records as
    `_record_columns` does (whose source names the store, so it is not shared)."""
    from casmi.structure.graph import GROUPS as GRAPH_GROUPS
    from casmi.structure.graph import HS, clipped

    root, rows, missing = task
    unseen = iter(missing)
    cols = _GRAPHS.get(root)
    if cols is None or len(cols["status"]) <= int(rows.max()):
        cols = _GRAPHS[root] = CSRCache(Path(root), None, GRAPH_GROUPS).columns()
    recs = []
    for r in rows.tolist():
        if r < 0:
            recs.append(process_smiles(next(unseen)))
            continue
        a = np.asarray(cols["atom"][cols["atom_off"][r]:cols["atom_off"][r + 1]])
        b = slice(cols["bond_off"][r], cols["bond_off"][r + 1])
        recs.append(record_from_graph(clipped(a), cols["bond"][b], cols["bond_feat"][b], a[:, HS]))
    values = {name: np.concatenate([np.asarray(getattr(r, name), dtype).reshape(-1, *shape) for r in recs])
              for name, (dtype, shape) in COLUMNS.items()}
    lengths = {g: np.array([len(getattr(r, next(iter(cols_)))) for r in recs], np.int64)
               for g, cols_ in GROUPS.items() if g is not None}
    return values, lengths


class MolStore:
    """Read-only view over packed records (memory-mapped): the store `build_store` wrote at a path, or the
    committed rows of a shared store (`mol_cache`), molecule i being its row i.

    Columns are plain ndarray views of their maps: slicing a `np.memmap` costs several microseconds of
    subclass bookkeeping per call, which collation does hundreds of thousands of times a batch. The maps
    themselves stay in `_mapped` for page-cache advice (`read_ahead`)."""

    def __init__(self, source: Path | CSRCache):
        if isinstance(source, CSRCache):
            arrays = source.columns()
        else:
            arrays = {n: np.load(Path(source) / f"{n}.npy", mmap_mode="r") for n in (*COLUMNS, *(g for g in GROUPS if g))}
        self._mapped = arrays
        for name, array in arrays.items():
            setattr(self, name, np.asarray(array))
        self._random = False  # whether the kernel was told the reads are random (`read_ahead`)

    def __len__(self) -> int:
        return len(self.status)

    def read_ahead(self, mols: np.ndarray) -> None:
        """Starts reading these molecules' records into the page cache (`casmi.cache.read_ahead`): call it
        for a batch's molecules before collating it (or, better, while collating the one before). A store
        read this way is read at random, and from the first call the kernel is told so
        (`casmi.cache.random_access`): its own read-ahead around each page fault, megabytes a fault on these
        files, is several times what the batch needs."""
        columns = self._record_columns()
        if not self._random:
            for column, _ in columns:
                random_access(column)
            self._random = True
        mols = np.unique(mols)
        for column, off in columns:
            read_ahead(column, off[mols], off[mols + 1])

    def column_file(self, name: str) -> tuple[Path, int] | None:
        """The file holding column `name` and the byte offset of its entry 0, for reading it with system calls
        (`kpack.append_store`'s gather); None for a column held in memory (an empty one)."""
        m = self._mapped[name]
        return (Path(m.filename), int(m.offset)) if isinstance(m, np.memmap) else None

    def _record_columns(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """(map, row offsets) of every column holding variable-length records: what `read_ahead` reads."""
        return [(self._mapped[name], getattr(self, group)) for group, cols in GROUPS.items() if group is not None for name in cols]

    def atoms(self, i: int) -> np.ndarray:
        return self.atom_feat[self.atom_off[i] : self.atom_off[i + 1]]

    def bond_arrays(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        s = slice(self.bond_off[i], self.bond_off[i + 1])
        return self.bonds[s], self.bond_feat[s]

    def fragments(self, i: int):
        s = slice(self.frag_off[i], self.frag_off[i + 1])
        return self.frag_lo[s], self.frag_hi[s], self.frag_cuts[s], self.frag_cut_bonds[s], self.frag_formula[s]

    def formula_table(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        s = slice(self.formula_off[i], self.formula_off[i + 1])
        return self.formulas[s], self.formula_mass[s]


def main() -> None:
    import argparse

    import polars as pl

    ap = argparse.ArgumentParser(description="Build a molecule store from a parquet file with a 'smiles' column.")
    ap.add_argument("structures", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()
    smiles = pl.read_parquet(args.structures, columns=["smiles"])["smiles"].to_list()
    build_store(smiles, args.out, args.workers)
    status = np.load(args.out / "status.npy")
    print({s: int((status == s).sum()) for s in (0, 1, 2)})


if __name__ == "__main__":
    main()
