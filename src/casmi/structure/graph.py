"""The drawn graph of a structure, featurised as the shared molecule store and the inverse graph tower read it.

One record a structure: its atoms in RDKit's parse order with `casmi.molstore.atom_features`'s nine features,
except that hydrogens (column 2) and formal charge (column 3) are exact, not clipped (`clipped` gives the
store's form); its bonds in RDKit's order and orientation (`frag_cut_bonds` of a store record indexes them)
with `bond_features`'s three. The graph is the SMILES as drawn: no tautomer search; stereo does not enter any
feature. From it the store's record follows without RDKit (`casmi.molstore.record_from_graph`), and so do the
element, hydrogen, charge and bond arrays every certificate and fragment enumeration reads.

`graph_cache` holds these records across runs, keyed by SMILES like every `casmi.cache` store. Its first rows are
the isomer store's (`casmi.e2s.isomers`), in the store's order, so a database row's structure id is its store row
(`build`, which records the store build it follows in `database.json`); other structures are appended after.

    python -m casmi.structure.graph build --workers 8     # the database rows (one RDKit parse a row molgraph lacks)
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import inspect
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
from rdkit import Chem, RDLogger

from casmi.cache import CACHE, CSRCache
from casmi.chem import ELEMENT_INDEX, ELEMENTS
from casmi.molstore import _HYB, N_ATOM_FEAT, N_BOND_FEAT, _without_docstrings

MAX_ATOMS = 128  # `casmi.fragments.MAX_ATOMS`: atom bitmasks are two words
HS, CHARGE = 2, 3
_BOND = {Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2, Chem.BondType.TRIPLE: 3, Chem.BondType.AROMATIC: 4}
EMPTY = (np.zeros((0, N_ATOM_FEAT), np.int8), np.zeros((0, 2), np.uint8), np.zeros((0, N_BOND_FEAT), np.int8))


def drawn_graph(mol: Chem.Mol | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(atoms (n, 9) int8, bonds (m, 2) uint8, bond features (m, 3) int8) of a parsed molecule; no atoms when it
    did not parse, has none or more than `MAX_ATOMS`, or holds an element outside `casmi.chem.ELEMENTS`."""
    if mol is None or not 0 < mol.GetNumAtoms() <= MAX_ATOMS:
        return EMPTY
    ring = mol.GetRingInfo()
    rows = []
    for a in mol.GetAtoms():
        e = ELEMENT_INDEX.get(a.GetSymbol())
        if e is None:
            return EMPTY
        i = a.GetIdx()
        rows.append((e, min(a.GetDegree(), 6), a.GetTotalNumHs(), a.GetFormalCharge(), a.GetIsAromatic(),
                     min(ring.NumAtomRings(i), 3), min(ring.MinAtomRingSize(i), 9), _HYB.get(a.GetHybridization(), 0),
                     min(a.GetTotalValence(), 6)))
    atoms = np.array(rows, np.int8)
    bonds = mol.GetBonds()
    ends = np.array([(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in bonds], np.uint8).reshape(-1, 2)
    feats = np.array([(_BOND.get(b.GetBondType(), 1), b.GetIsConjugated(), b.IsInRing()) for b in bonds],
                     np.int8).reshape(-1, N_BOND_FEAT)
    return atoms, ends, feats


def clipped(atoms: np.ndarray) -> np.ndarray:
    """The store's atom features (`atom_features`) of a record's atoms: hydrogens at most 4, charge in -2..2
    shifted to 0..4."""
    out = atoms.copy()
    out[:, HS] = np.minimum(atoms[:, HS], 4)
    out[:, CHARGE] = np.clip(atoms[:, CHARGE], -2, 2) + 2
    return out


# --- the store -------------------------------------------------------------------------------------------------

OK, NONE = 0, 1  # status: a graph; none (unparsable, an element outside the table, no atoms or > MAX_ATOMS)
GROUPS = {None: {"status": (np.uint8, ())}, "atom_off": {"atom": (np.int8, (N_ATOM_FEAT,))},
          "bond_off": {"bond": (np.uint8, (2,)), "bond_feat": (np.int8, (N_BOND_FEAT,))}}


def _columns(graphs: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> tuple[dict, dict]:
    """`CSRCache` columns and row lengths of a chunk's records."""
    return ({"status": np.array([OK if len(a) else NONE for a, _, _ in graphs], np.uint8),
             "atom": np.concatenate([a for a, _, _ in graphs]), "bond": np.concatenate([b for _, b, _ in graphs]),
             "bond_feat": np.concatenate([f for _, _, f in graphs])},
            {"atom_off": np.array([len(a) for a, _, _ in graphs], np.int64),
             "bond_off": np.array([len(b) for _, b, _ in graphs], np.int64)})


# Featuriser digests whose code changed but whose records did not, each to the digest of the store it reads (as
# `casmi.molstore.SAME_RECORDS`): a refactor shown byte-identical on real structures keeps the store (36 GB, and the
# digest stores under it) rather than renaming it. A digest absent here names its own store.
SAME_RECORDS = {
    # (fastfeat) `_graph_chunk` gone: every record is made by `casmi.structure.featurise`, whose drawn graphs are
    # `drawn_graph`'s: equal to the store's rows on 3,253 sampled real structures, 0 wrong
    # (data/tmp/gen_20261122/fastfeat/gate, job 23911)
    "93b392b73dce": "387346d8e26b",
    # (fastfeat) a parse's drawn graphs read from RDKit's pickles in numba (`casmi.structure.pickled`, now in the
    # digest): equal to the store's rows on 32,395 sampled real structures, and to `drawn_graph` on 32,866, 0
    # wrong (data/tmp/gen_20261122/fastfeat/gate, job 24089)
    "8ab37bf2f1e1": "387346d8e26b",
}


def _featuriser_digest() -> str:
    """Identity of the record: its code (`drawn_graph` and the numba reader that makes its records from RDKit's
    pickles, `casmi.structure.pickled`), the element and hybridisation tables and the layout."""
    from casmi.structure import pickled

    code = [ast.dump(_without_docstrings(ast.parse(inspect.getsource(x)))) for x in (drawn_graph, _columns, pickled)]
    return hashlib.sha1("\n".join([*code, repr((ELEMENTS, _HYB, MAX_ATOMS, GROUPS))]).encode()).hexdigest()[:12]


def store_digest() -> str:
    """The digest naming the store: the featuriser's, or the one whose records it is shown to repeat."""
    digest = _featuriser_digest()
    return SAME_RECORDS.get(digest, digest)


class DrawnCache(CSRCache):
    """The drawn-graph store: its records are made by `casmi.structure.featurise` (`rows` is its `ensure`)."""

    def __init__(self, root: Path):
        super().__init__(root, None, GROUPS)

    def rows(self, smiles: pl.Series, workers: int = 20, chunk: int | None = None, commit_rows: int = 1 << 20) -> np.ndarray:
        """Store row of every entry of `smiles`, appending the graphs it lacks (unless it is a mount)."""
        from casmi.structure import featurise

        return featurise.store_rows(self, "drawn", smiles, workers, chunk, commit_rows)


def graph_cache(cache: Path | None = None) -> DrawnCache:
    """Drawn graphs cached across runs (`drawn_graph`), keyed by SMILES; the name pins the record."""
    root = CACHE if cache is None else cache / CACHE.name
    return DrawnCache(root / f"graph_drawn_a{N_ATOM_FEAT}_b{N_BOND_FEAT}_{store_digest()}")


# --- the database rows -----------------------------------------------------------------------------------------

class HeapStrings:
    """The SMILES of a heap (bytes) and its offsets as a read-only sequence, decoded when read."""

    def __init__(self, heap: np.ndarray, off: np.ndarray):
        self.heap, self.off = heap, off

    def __len__(self) -> int:
        return len(self.off) - 1

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[k] for k in range(*i.indices(len(self)))]
        return self.heap[self.off[i]:self.off[i + 1]].tobytes().decode()

    def series(self, lo: int = 0, hi: int | None = None) -> pl.Series:
        """Rows lo:hi as a polars string column, without a Python string each."""
        hi = len(self) if hi is None else hi
        off = np.asarray(self.off[lo:hi + 1], np.int64)
        data = np.asarray(self.heap[off[0]:off[-1]])
        return pl.Series(pa.LargeStringArray.from_buffers(hi - lo, pa.py_buffer(off - off[0]), pa.py_buffer(data)))


_WORKER: dict = {}


def _molgraph_record(data: np.ndarray, off: np.ndarray, row: int) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """The drawn graph a molgraph record holds (`casmi.molgraph.encode`), H and charge unclipped; None where a
    clipped value may hide another (4 H on an atom, a charge of +-2), for RDKit to give."""
    rec = data[off[row]:off[row + 1]]
    n, m = int(rec[0]), int(rec[1]) + 256 * int(rec[2])
    if n == 0:
        return EMPTY
    at = 3 + n * N_ATOM_FEAT
    atoms = rec[3:at].astype(np.int8).reshape(n, N_ATOM_FEAT)
    if (atoms[:, HS] >= 4).any() or (atoms[:, CHARGE] == 0).any() or (atoms[:, CHARGE] == 4).any():
        return None
    atoms[:, CHARGE] -= 2
    return atoms, rec[at:at + 2 * m].reshape(m, 2).copy(), rec[at + 2 * m:at + 5 * m].astype(np.int8).reshape(m, N_BOND_FEAT)


def _database_chunk(task: tuple[str, str, int, int, np.ndarray]) -> tuple[dict, dict]:
    """Store rows lo:hi: the molgraph record where `molgraph_rows` holds one (>= 0), else RDKit's."""
    store, molgraph, lo, hi, molgraph_rows = task
    if not _WORKER:
        from casmi.molgraph import graph_cache as molgraph_cache
        RDLogger.DisableLog("rdApp.*")
        _WORKER["smiles"] = HeapStrings(np.load(Path(store) / "smiles_heap.npy", mmap_mode="r"),
                                        np.load(Path(store) / "smiles_off.npy", mmap_mode="r"))
        cache = molgraph_cache()
        assert str(cache.root) == molgraph
        data, _, off = cache.arrays()
        _WORKER["molgraph"] = (np.asarray(data), np.asarray(off))
    graphs = []
    for row, mg in zip(range(lo, hi), molgraph_rows.tolist(), strict=True):
        graph = _molgraph_record(*_WORKER["molgraph"], mg) if mg >= 0 else None
        graphs.append(graph if graph is not None else drawn_graph(Chem.MolFromSmiles(_WORKER["smiles"][row])))
    return _columns(graphs)


def _molgraph_rows(smiles: HeapStrings, molgraph: CSRCache) -> np.ndarray:
    """Per store row, the molgraph row of its exact SMILES (-1 none): joined on a 64-bit hash, every match then
    compared as strings."""
    index = molgraph.index().select(pl.col("smiles").hash(seed=0).alias("h"), "row").collect()
    out = np.full(len(smiles), -1, np.int64)
    step = 1 << 23
    for lo in range(0, len(smiles), step):
        part = smiles.series(lo, min(lo + step, len(smiles)))
        mine = pl.DataFrame({"h": part.hash(seed=0), "i": np.arange(lo, lo + len(part))})
        hit = mine.join(index, on="h", how="inner")
        out[hit["i"].to_numpy()] = hit["row"].to_numpy()
    found = np.flatnonzero(out >= 0)
    theirs = molgraph.index().select("smiles", "row").collect().sort("row")["smiles"]  # rows are 0..n-1 in order
    for lo in range(0, len(found), step):
        f = found[lo:lo + step]
        mine = pl.Series([smiles[int(i)] for i in f])
        same = (mine == theirs.gather(out[f])).to_numpy()
        out[f[~same]] = -1
    return out


def build(workers: int, chunk: int = 1 << 13, verify: int = 100_000) -> dict:
    """The graph store's database rows: the isomer store's rows, in its order, as its first rows."""
    from casmi.e2s.isomers import STORE
    from casmi.molgraph import graph_cache as molgraph_cache

    start = time.time()
    cache, molgraph = graph_cache(), molgraph_cache()
    meta = json.loads((STORE / "meta.json").read_text())
    smiles = HeapStrings(np.load(STORE / "smiles_heap.npy", mmap_mode="r"), np.load(STORE / "smiles_off.npy", mmap_mode="r"))
    assert len(cache) == 0, f"{cache.root} holds rows already: the database rows go first"
    mg = _molgraph_rows(smiles, molgraph)
    joined = time.time() - start
    tasks = [(str(STORE), str(molgraph.root), lo, min(lo + chunk, len(smiles)), mg[lo:lo + chunk])
             for lo in range(0, len(smiles), chunk)]
    cache.extend(smiles, _database_chunk, tasks, chunk, workers)
    built = time.time() - start
    # every record must be `drawn_graph`'s: a sample of rows, copied and parsed, against RDKit
    cols = cache.columns()
    rng = np.random.default_rng(0)
    sample = np.sort(np.r_[rng.choice(np.flatnonzero(mg >= 0), verify // 2, replace=False),
                           rng.choice(np.flatnonzero(mg < 0), verify // 2, replace=False)])
    wrong = []
    for r in sample.tolist():
        a, b, f = drawn_graph(Chem.MolFromSmiles(smiles[r]))
        s_a, s_b = slice(cols["atom_off"][r], cols["atom_off"][r + 1]), slice(cols["bond_off"][r], cols["bond_off"][r + 1])
        if not (np.array_equal(cols["atom"][s_a], a) and np.array_equal(cols["bond"][s_b], b)
                and np.array_equal(cols["bond_feat"][s_b], f)):
            wrong.append(r)
    report = {"store": str(STORE), "store_build": meta["build"], "rows": len(smiles), "from_molgraph": int((mg >= 0).sum()),
              "no_graph": int((cols["status"] == NONE).sum()), "atoms": int(cols["atom_off"][-1]),
              "bonds": int(cols["bond_off"][-1]), "verified": len(sample), "verify_wrong": len(wrong),
              "wrong_rows": wrong[:20], "join_s": joined, "build_s": built - joined, "wall_s": time.time() - start}
    (cache.root / "database.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["build"])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    print(json.dumps(build(args.workers), indent=1), flush=True)


if __name__ == "__main__":
    main()
