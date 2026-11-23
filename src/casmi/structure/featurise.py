"""One RDKit parse a structure for every shared store that reads it.

The stores keyed by SMILES (`casmi.cache.CSRCache`), by name:
  drawn     the drawn graphs (`casmi.structure.graph`), which the two graph stores derive from
  fp        the inverse's count fingerprints (`casmi.inverse.fingerprint`)
  molgraph  the inverse's graph tower records (`casmi.graph_records`)
  molstore  omni's and F0's molecule records (`casmi.molstore`): a store of `STORED_GROUPS` (every new one) holds
            each record's graph, hydrogens and group lengths, its fragments computed when read; an older store of
            `GROUPS` the full records

Each store's own `rows` computes what it lacks in a pool of its own: a caller wanting several stores then parses
every new structure once a store (the fingerprints re-parse what the drawn graph parsed) and starts a pool a store
and call. `features` parses a structure once and makes every store's record from that parse: the fingerprints from
the molecule, the drawn graph from it, and the two graph stores' records from the drawn graph without RDKit (as
their caches derive them from the drawn store). Its records are each store's own (`tests/test_featurise.py`), so
a store never holds two forms of a SMILES.

`features` is what a worker runs: a process that holds the structures already (a search spelling its products)
calls it in place and hands the parent its columns to `commit`. `ensure` is the parent's whole call: the rows of a
list of SMILES in each store, featurising what any store lacks in one pass (on a held `pool` if given, so that a
server or a search does not start one a call).

The drawn store is written only when it holds its database rows (a regular `database.json`; the derived stores'
gate, `casmi.graph_records.GraphCache.plan`): its first rows are the isomer store's, in order, and a mounted
snapshot (a symlink) is read-only.

Torch-free, like every module a record worker imports (`tests/test_worker_imports.py`).
"""

from __future__ import annotations

import multiprocessing as mp
import os
from collections.abc import Iterable, Sequence
from contextlib import ExitStack

import numpy as np
from rdkit import Chem, RDLogger

from casmi.cache import CSRCache, _imap_tasks
from casmi.graph_records import record_from_drawn
from casmi.inverse.fingerprint import fingerprint_mol
from casmi.molstore import STORED_GROUPS, _empty_record, record_from_graph
from casmi.molstore import _columns as record_columns
from casmi.structure.graph import HS, _columns, clipped, drawn_graph

STORES = ("drawn", "fp", "molgraph", "molstore")
Columns = tuple[dict[str, np.ndarray], dict[str, np.ndarray]]  # a chunk's entries by column, row lengths by group
CHUNK = 1024  # structures a pool task (a few ms of RDKit each for molstore's fragments, ~0.3 ms without)
COMMIT = 1 << 17  # structures written between commits (each an fsync and an index part); the parent holds a
# window of 2 x workers chunks, not a commit's records


def caches(stores: Iterable[str] = STORES) -> dict[str, CSRCache]:
    """The shared stores by name (under `casmi.cache.CACHE`, so `CASMI_CACHE_ROOT` moves them all)."""
    from casmi.graph_records import graph_cache as molgraph_cache
    from casmi.inverse.fingerprint import fp_cache
    from casmi.molstore import mol_cache
    from casmi.structure.graph import graph_cache as drawn_cache

    make = {"drawn": drawn_cache, "fp": fp_cache, "molgraph": molgraph_cache, "molstore": mol_cache}
    stores = list(stores)
    assert set(stores) <= set(STORES), f"unknown stores {set(stores) - set(STORES)}"
    return {name: make[name]() for name in stores}


def writes_drawn(drawn: CSRCache) -> bool:
    """Whether new drawn graphs may be appended to `drawn`: its database rows are in (and it is not a mount)."""
    database = drawn.root / "database.json"
    return database.is_file() and not database.is_symlink()


def features(smiles: Sequence[str], stores: Sequence[str], full: bool = False) -> dict[str, Columns]:
    """Each named store's records of `smiles`, in order, as its cache's `compute_chunk` gives them: one parse a
    structure. Molstore's are the columns of a store of `STORED_GROUPS`, or every record column (`full`, a store
    of `GROUPS`: `molstore_full`). A worker's task (`ensure`), or a call in a process that has the structures in
    hand."""
    RDLogger.DisableLog("rdApp.*")
    want = set(stores)
    graphs, fps, graph_recs, mol_recs, mol_hs = [], [], [], [], []
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        g = drawn_graph(mol)
        if "fp" in want:
            fps.append(fingerprint_mol(mol))
        graphs.append(g)
        if "molgraph" in want:
            graph_recs.append(record_from_drawn(*g))
        if "molstore" in want:
            atoms, bonds, feats = g
            rec = record_from_graph(clipped(atoms), bonds, feats, atoms[:, HS]) if len(atoms) else _empty_record()
            mol_recs.append(rec)
            mol_hs.append(atoms[:, HS] if rec.status != 2 else np.zeros(0, np.int8))
    out = {}
    if "drawn" in want:
        out["drawn"] = _columns(graphs)
    if "fp" in want:
        out["fp"] = ({"idx": np.concatenate([i for i, _ in fps]), "val": np.concatenate([v for _, v in fps])},
                     {"off": np.array([len(i) for i, _ in fps], np.int64)})
    if "molgraph" in want:
        out["molgraph"] = ({"idx": np.concatenate(graph_recs)}, {"off": np.array([len(r) for r in graph_recs], np.int64)})
    if "molstore" in want:
        out["molstore"] = record_columns(mol_recs) if full else record_columns(mol_recs, mol_hs, STORED_GROUPS)
    return out


def _task(task: tuple[list[str], tuple[str, ...], bool]) -> dict[str, Columns]:
    return features(*task)


def molstore_full(store: CSRCache) -> bool:
    """Whether a molstore holds full records (`GROUPS`, a store from before `compact`) rather than computing
    them when read (`STORED_GROUPS`): the `full` its `features` are made with."""
    from casmi.molstore import GraphRecordCache

    assert isinstance(store, GraphRecordCache), f"a molstore is a GraphRecordCache, not {type(store).__name__}"
    return not store.computed


def _lock_order(names) -> list[str]:
    """Stores in the order their locks are taken: the derived ones first and the drawn store last, as a derived
    store's own `rows` takes them (its plan fills the drawn store under its own lock), so no two writers deadlock."""
    return sorted(names, key=lambda n: (n == "drawn", n))


def commit(stores: dict[str, CSRCache], smiles: Sequence[str], parts: dict[str, Sequence[Columns]],
           chunk: int = CHUNK) -> dict[str, int]:
    """Appends each store's records (`parts[name]`: `features`' columns of consecutive `chunk`-long slices of
    `smiles`) for the structures it does not hold (none twice, none another run committed meanwhile). Returns the
    rows each store added. The drawn graphs are dropped where the drawn store is not written (`writes_drawn`)."""
    smiles = list(smiles)
    names = [n for n in _lock_order(parts) if parts[n] and (n != "drawn" or writes_drawn(stores[n]))]
    added = dict.fromkeys(names, 0)
    with ExitStack() as stack:
        outs = {n: stack.enter_context(stores[n].appending(smiles)) for n in names}
        for n in names:
            assert len(parts[n]) == -(-len(smiles) // chunk), f"{n}: one part a {chunk}-long slice"
            for k, (values, lengths) in enumerate(parts[n]):
                added[n] += outs[n].write_new(smiles[k * chunk:(k + 1) * chunk], values, lengths)
    return added


def pool(workers: int):
    """A process pool for `ensure` to hold across calls (forkserver, as every casmi pool: no inherited state)."""
    return mp.get_context("forkserver").Pool(workers)


def ensure(smiles, stores: Sequence[str] | dict[str, CSRCache] = STORES, workers: int = 8, held=None,
           chunk: int = CHUNK, commit_rows: int = COMMIT) -> dict[str, np.ndarray]:
    """Each store's row of every entry of `smiles` (a polars string Series, or a sequence), the stores named (the
    shared ones, `caches`) or given by name (`STORES` names, for stores elsewhere), featurising what the stores to
    write lack in one pass of `features` (on `held`, a `pool` of `workers` processes, else on up to `workers`
    processes started for the call), each chunk written to every store as it comes (under the stores' locks) and
    committed every `commit_rows` structures. A structure one of them lacks is computed for each of them
    (the commit keeps a row already held): stores are filled together in practice. The drawn store's row is -1
    where it is not written (`writes_drawn`) and lacks the structure."""
    import polars as pl

    names = smiles if isinstance(smiles, pl.Series) else pl.Series("smiles", list(smiles), dtype=pl.String)
    cs = dict(stores) if isinstance(stores, dict) else caches(stores)
    assert set(cs) <= set(STORES), f"unknown stores {set(cs) - set(STORES)}"
    written = [n for n, c in cs.items() if n != "drawn" or writes_drawn(c)]
    want = names.unique()
    if os.environ.get("CASMI_INVERSE_CATALOGUE"):  # Kaggle's read-only catalogue: the stores' own plans read it
        found = {n: cs[n].found(want) for n in cs if n not in written}
        rows = {n: cs[n].rows(names, workers=workers) for n in written}
        return rows | {n: _rows(names, f) for n, f in found.items()}
    found = {name: c.found(want) for name, c in cs.items()}
    need = tuple(n for n in written if len(found[n]) < len(want))
    if need:
        missing = pl.concat([want.to_frame("smiles").join(found[n].select("smiles"), on="smiles", how="anti")
                             for n in need])
        todo = missing["smiles"].unique().sort().to_list()
        workers = max(1, min(workers, len(os.sched_getaffinity(0))))  # with `held`, its size: the window's
        full = "molstore" in need and molstore_full(cs["molstore"])
        with ExitStack() as stack:  # each chunk written to every store as it comes, while the pool computes on
            outs = {n: stack.enter_context(cs[n].appending(todo, commit_rows, workers)) for n in _lock_order(need)}
            # under the locks, what another run committed while this one waited for them is not computed again
            need = tuple(n for n in need if not set(todo) <= outs[n].held)
            todo = [s for s in todo if any(s not in outs[n].held for n in need)]
            tasks = [(todo[i:i + chunk], need, full) for i in range(0, len(todo), chunk)]
            for (part, _, _), r in zip(tasks, _imap_tasks(_task, tasks, workers, "featurise", pool=held), strict=True):
                for n in need:
                    outs[n].write_new(part, *r[n])
        found |= {n: cs[n].found(want) for n in need}
    return {name: _rows(names, f, missing_ok=name not in written) for name, f in found.items()}


def _rows(names, found, missing_ok: bool = True) -> np.ndarray:
    """The row of each of `names` in a store's `found` entries; -1 where it holds none (`missing_ok`)."""
    rows = names.to_frame("smiles").join(found, on="smiles", how="left", maintain_order="left")["row"]
    assert missing_ok or rows.null_count() == 0, "rows missing after featurising"
    return rows.fill_null(-1).to_numpy()
