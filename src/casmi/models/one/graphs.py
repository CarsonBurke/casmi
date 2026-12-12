"""The graphs the one model reads and writes, and where they come from (no RDKit in any loader).

Representation (`casmi.e2s.graphs.MolTensors`, the drawn graph with stereo removed): per heavy atom its element,
total hydrogens and formal charge; per atom pair one of `BOND_CLASSES` (none, single, double, triple, aromatic).
Aromatic bonds stay one class rather than a Kekule form: a molecule then has one graph whatever its Kekule form, so
the trunk's states of a structure do not depend on which form was written, and the database window's drawn graphs
(`casmi.structure.graph`, by sid) are read as they are stored. A decoded graph is a molecule if RDKit sanitises it
(`casmi.e2s.graphs.to_mol`: hydrogens explicit, so its aromatic bonds kekulise one way or not at all).

The model's variables over a formula's heavy atoms: a node class per atom (`node_class`: hydrogens 0..`MAX_HS`
and charge -1..+1, `NODE_CLASSES` joint values) and a bond class per pair i < j. Elements are given by the formula
and never generated. A structure outside those ranges (more than four hydrogens or a charge beyond +-1 on an atom,
more than `MAX_ATOMS` heavy atoms) is outside the support and is counted, not trained on.

Where graphs live: `casmi.e2s.graphs.graph_cache()` (`e2s_graphs_drawn_max96`, keyed by SMILES; docs/data.md). The
pack index (`build`, `PackGraphs`) maps every pack molecule (its canonical spelling) and every prior row of the
writer pack (`casmi.aligned.pack`) to its cache row, computing what the cache lacks once (RDKit, appended to the
cache under its lock). Nothing else is stored: the arrays are the cache's.

    python -m casmi.one.graphs build [--pack data/aligned/wpack2] [--out data/one/graphs] [--workers 8]

Files (OUT): mol_rows.npy (i64, a pack molecule's cache row, -1 without a spelling), prior_rows.npy (i64), and
build.json (the pack's prior row count and digest of prior_off, cache size, status counts, CPU and memory).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

from casmi import usage

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data/one/graphs"
MAX_ATOMS = 96  # `casmi.e2s.graphs.MAX_ATOMS`
MAX_HS = 4
CHARGES = (-1, 0, 1)
NODE_CLASSES = (MAX_HS + 1) * len(CHARGES)  # 15
BOND_CLASSES = ("none", "single", "double", "triple", "aromatic")
N_BOND = len(BOND_CLASSES)
NODE_MASK, BOND_MASK = NODE_CLASSES, N_BOND  # the absorbing state of each kind of variable
AROMATIC = 4


def node_class(hs: np.ndarray, charge: np.ndarray) -> np.ndarray:
    """(hydrogens, charge) as one class, -1 where either is outside the support."""
    hs, charge = np.asarray(hs, np.int64), np.asarray(charge, np.int64)
    ok = (hs >= 0) & (hs <= MAX_HS) & (np.abs(charge) <= 1)
    return np.where(ok, (charge + 1) * (MAX_HS + 1) + hs, -1)


def node_hs(cls: np.ndarray) -> np.ndarray:
    return np.asarray(cls) % (MAX_HS + 1)


def node_charge(cls: np.ndarray) -> np.ndarray:
    return np.asarray(cls) // (MAX_HS + 1) - 1


# Per node class: its hydrogens and its charge, as tables a kernel indexes (the absorbing class: 0, 0).
CLASS_HS = np.array([c % (MAX_HS + 1) for c in range(NODE_CLASSES)] + [0], np.int64)
CLASS_CHARGE = np.array([c // (MAX_HS + 1) - 1 for c in range(NODE_CLASSES)] + [0], np.int64)


@dataclass
class Dense:
    """Padded graphs of k structures over `n` atom slots: element (k, n) int64 (-1: no atom), node (k, n) int64
    node class, edge (k, n, n) int64 bond class (symmetric, zero diagonal and padding), atoms (k,), and `ok` (k,)
    whether the structure is inside the support (else its row is empty)."""

    element: np.ndarray
    node: np.ndarray
    edge: np.ndarray
    atoms: np.ndarray
    ok: np.ndarray


@njit(cache=True, nogil=True)
def fill_dense(atom, atom_off, bond, bond_off, status, rows, n_max, element, node, edge, atoms, ok):
    """Cache rows `rows[i]` (-1: none) into row i of zeroed dense arrays (element prefilled -1); a structure not
    in the support (no tensors, more than n_max atoms, hydrogens or charge out of range) is left empty."""
    for i in range(len(rows)):
        r = rows[i]
        if r < 0 or status[r] != 0:
            continue
        lo, hi = atom_off[r], atom_off[r + 1]
        n = hi - lo
        if n == 0 or n > n_max:
            continue
        good = True
        for a in range(n):
            h, q = atom[lo + a, 1], atom[lo + a, 2]
            if h < 0 or h > MAX_HS or q < -1 or q > 1:
                good = False
        if not good:
            continue
        ok[i] = True
        atoms[i] = n
        for a in range(n):
            element[i, a] = atom[lo + a, 0]
            node[i, a] = (atom[lo + a, 2] + 1) * (MAX_HS + 1) + atom[lo + a, 1]
        for b in range(bond_off[r], bond_off[r + 1]):
            u, v, t = bond[b, 0], bond[b, 1], bond[b, 2]
            edge[i, u, v] = t
            edge[i, v, u] = t


@njit(cache=True, nogil=True)
def _supported(atom, atom_off, status, rows, n_max, out):
    for i in range(len(rows)):
        r = rows[i]
        if r < 0 or status[r] != 0:
            continue
        lo, hi = atom_off[r], atom_off[r + 1]
        if hi == lo or hi - lo > n_max:
            continue
        good = True
        for a in range(lo, hi):
            if atom[a, 1] < 0 or atom[a, 1] > MAX_HS or atom[a, 2] < -1 or atom[a, 2] > 1:
                good = False
                break
        out[i] = good


class GraphSource:
    """Graphs by cache row of `casmi.e2s.graphs.graph_cache()` (or a given cache), as `Dense` arrays."""

    def __init__(self, cache=None):
        from casmi.e2s.graphs import graph_cache

        self.cache = cache if cache is not None else graph_cache()
        self.cols = {name: np.asarray(a) for name, a in self.cache.columns().items()}

    def atoms(self, rows: np.ndarray) -> np.ndarray:
        """Heavy atoms per row (0: none or -1)."""
        rows = np.asarray(rows, np.int64)
        off = self.cols["atom_off"]
        safe = np.maximum(rows, 0)
        return np.where(rows >= 0, off[safe + 1] - off[safe], 0)

    def supported(self, rows: np.ndarray, n_max: int = MAX_ATOMS) -> np.ndarray:
        """Whether each row's structure is inside the model's support (module docstring)."""
        rows = np.asarray(rows, np.int64)
        out = np.zeros(len(rows), bool)
        c = self.cols
        _supported(c["atom"], c["atom_off"], c["status"], rows, n_max, out)
        return out

    def dense(self, rows: np.ndarray, n: int) -> Dense:
        rows = np.asarray(rows, np.int64)
        k = len(rows)
        d = Dense(np.full((k, n), -1, np.int64), np.zeros((k, n), np.int64), np.zeros((k, n, n), np.int64),
                  np.zeros(k, np.int64), np.zeros(k, bool))
        c = self.cols
        fill_dense(c["atom"], c["atom_off"], c["bond"], c["bond_off"], c["status"], rows, n, d.element, d.node, d.edge,
                   d.atoms, d.ok)
        return d


def prior_digest(prior_off: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(prior_off).tobytes()).hexdigest()[:16]


class PackGraphs:
    """The pack index (`build`): `mol_rows` and `prior_rows` (cache rows) of a writer pack, checked against it."""

    def __init__(self, pack, path: Path = OUT):
        self.path = Path(path)
        meta = json.loads((self.path / "build.json").read_text())
        if meta["prior_digest"] != prior_digest(np.asarray(pack.prior_off)):
            raise ValueError(f"{self.path}: built for another pack's prior rows")
        self.mol_rows = np.load(self.path / "mol_rows.npy")
        self.prior_rows = np.load(self.path / "prior_rows.npy")
        assert len(self.mol_rows) == len(pack.molecules) and len(self.prior_rows) == len(pack.prior_off) - 1


def _decode(task: tuple[str, int, int, str]) -> tuple[list[str], dict]:
    """SMILES of one range of a pack's token rows: ("mol", lo, hi) canonical spellings or ("prior", lo, hi)."""
    from casmi.aligned.pack import WriterPack

    kind, lo, hi, path = task
    pack = WriterPack(Path(path))
    if kind == "prior":
        off, tok, ids = np.asarray(pack.prior_off), pack.prior_tok, range(lo, hi)
    else:
        m_sp, off, tok = np.asarray(pack.m_sp), np.asarray(pack.sp_off), pack.sp_tok
        ids = [int(m_sp[m]) if m_sp[m + 1] > m_sp[m] else -1 for m in range(lo, hi)]
    out = [pack.vocab.decode(tok[off[i]:off[i + 1]]) if i >= 0 else "" for i in ids]
    return out, usage.process()


def build(pack_path: Path, out: Path, workers: int) -> None:
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    from casmi.aligned.pack import WriterPack
    from casmi.e2s.graphs import STATUS, Graphs

    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    pack = WriterPack(pack_path)
    n_mol, n_prior = len(pack.molecules), len(pack.prior_off) - 1
    pool_usage = usage.Workers()
    step = 250_000
    tasks = [("mol", lo, min(lo + step, n_mol), str(pack_path)) for lo in range(0, n_mol, step)]
    tasks += [("prior", lo, min(lo + step, n_prior), str(pack_path)) for lo in range(0, n_prior, step)]
    with usage.Scope() as scope:
        with ProcessPoolExecutor(workers, mp.get_context("forkserver")) as pool:
            smiles = []
            for part, used in pool.map(_decode, tasks):
                smiles += part
                pool_usage.add(used)
        print(f"[{time.monotonic() - start:.0f} s] decoded {len(smiles)} spellings", flush=True)
        series = pl.Series("smiles", smiles, pl.String)
        known = series != ""
        graphs = Graphs()
        before = len(graphs)
        rows = np.full(len(series), -1, np.int64)
        rows[known.to_numpy()] = graphs.rows(series.filter(known), workers)
        status = np.bincount(graphs.status(rows[rows >= 0]), minlength=len(STATUS))
        src = GraphSource(graphs.cache)
        n_atoms = src.atoms(rows)
        np.save(out / "mol_rows.npy", rows[:n_mol])
        np.save(out / "prior_rows.npy", rows[n_mol:])
    report = {"pack": str(pack_path), "prior_rows": n_prior, "molecules": n_mol,
              "prior_digest": prior_digest(np.asarray(pack.prior_off)), "cache": str(graphs.cache.root),
              "cache_rows_before": before, "cache_rows_after": len(graphs), "unspelled_molecules": int((~known[:n_mol]).sum()),
              "status": dict(zip(STATUS, status.tolist(), strict=True)),
              "atoms_over_max": int((n_atoms > MAX_ATOMS).sum()), "atoms_p99": float(np.percentile(n_atoms[n_atoms > 0], 99)),
              "seconds": time.monotonic() - start, "main": usage.process(), "pool": pool_usage.report(), "scope": scope.report()}
    (out / "build.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("build",))
    ap.add_argument("--pack", type=Path, default=ROOT / "data/aligned/wpack2")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    build(args.pack, args.out, min(args.workers, 8))


if __name__ == "__main__":
    main()
