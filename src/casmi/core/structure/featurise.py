"""The one path that featurises a structure into the shared stores that read it, from one RDKit parse.

The stores keyed by SMILES (`casmi.cache.CSRCache`), by name:
  drawn     the drawn graphs (`casmi.structure.graph`), which the two graph stores derive from
  fp        the inverse's count fingerprints (`casmi.inverse.fingerprint`)
  molgraph  the inverse's graph tower records (`casmi.graph_records`)
  molstore  omni's and F0's molecule records (`casmi.molstore`): a store of `STORED_GROUPS` (every new one) holds
            each record's graph, hydrogens and group lengths, its fragments computed when read; an older store of
            `GROUPS` the full records

Every record any of them gains is made here. `ensure` is the call: each store's row of a list of SMILES, featurising
what any of them lacks in one pass on one pool, each chunk written to every store as it comes. Each store's own
`rows` is `ensure` of that store alone (with the drawn store a derived one reads), so a caller asking one store and
a caller asking several take the same path, and a store never holds two forms of a SMILES.

Per structure, the records come from the cheapest source that holds them:
  - the drawn store's row of it, where the derived records (molgraph, molstore) need only the graph: no RDKit;
  - Kaggle's read-only catalogue (`casmi.inverse.catalogue`, `CASMI_INVERSE_CATALOGUE`), for fp and molgraph;
  - else one parse, from which the fingerprints, the drawn graph and the derived records are all made.
`features` is that per-structure work over a list of SMILES, all parsed: a process that holds the structures
already (a search spelling its products) calls it in place and hands the parent its columns to `commit`.

The drawn store is written only when it holds its database rows (a regular `database.json`, `writes_drawn`): its
first rows are the isomer store's, in order, and a mounted snapshot (a symlink) is read-only. A caller asking the
drawn store's own rows (`DrawnCache.rows`) writes it whenever it is not a mount.

Torch-free, like every module a record worker imports (`tests/scripts/test_worker_imports.py`).
"""

from __future__ import annotations

import multiprocessing as mp
import os
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger

from casmi.cache import Appender, CSRCache, _imap_tasks
from casmi.compile_cache import grant
from casmi.graph_records import record_from_drawn
from casmi.molstore import STORED_GROUPS, _empty_record, record_from_graph
from casmi.molstore import _columns as record_columns
from casmi.structure import pickled
from casmi.structure.graph import EMPTY, HS, _columns, clipped

STORES = ("drawn", "fp", "molgraph", "molstore")
BIT = {"drawn": 1, "fp": 2, "molgraph": 4, "molstore": 8}  # the stores a structure's records are made for
DERIVED = BIT["molgraph"] | BIT["molstore"]  # made from the drawn graph alone
GRAPH = BIT["drawn"] | DERIVED  # need the drawn graph
Columns = tuple[dict[str, np.ndarray], dict[str, np.ndarray]]  # a chunk's entries by column, row lengths by group
CHUNK = 1024  # structures a pool task (~0.4 ms of RDKit each with every store, ~0.05 from the drawn store)
PER_WORKER = 2048  # structures to make per worker a pool is started with: below 2 x this, in process (a pool's
# start, ~.5-1 s of wall for its imports, costs more than the work it would share)
MIN_CHUNK = 128  # the smallest task `ensure` cuts the work into to give each worker 4 or more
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


def mounted(drawn: CSRCache) -> bool:
    """Whether `drawn` is a read-only snapshot (Kaggle's: every shipped file a symlink)."""
    return (drawn.root / "database.json").is_symlink()


def _drawn_of(stores: dict[str, CSRCache]) -> CSRCache | None:
    """The drawn store `stores` read: the one named, or the one the derived stores were made with (one only)."""
    found = [stores["drawn"]] if "drawn" in stores else []
    found += [stores[n].drawn for n in ("molgraph", "molstore") if n in stores]
    roots = {c.root for c in found}
    assert len(roots) <= 1, f"the stores read different drawn stores: {sorted(map(str, roots))}"
    return found[0] if found else None


# --- a worker's work: records from one parse, or from the drawn store --------------------------------------------

_DRAWN: dict[str, dict[str, np.ndarray]] = {}  # per worker: a drawn store's columns, by root


def _drawn_columns(root: str, upto: int) -> dict[str, np.ndarray]:
    """The drawn store's columns at `root`, mapped once per worker and again once its rows reach past `upto`."""
    cols = _DRAWN.get(root)
    if cols is None or len(cols["status"]) <= upto:
        from casmi.structure.graph import GROUPS

        cols = _DRAWN[root] = CSRCache(Path(root), None, GROUPS).columns()
    return cols


def _stored(cols: dict[str, np.ndarray], row: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a = slice(cols["atom_off"][row], cols["atom_off"][row + 1])
    b = slice(cols["bond_off"][row], cols["bond_off"][row + 1])
    return np.asarray(cols["atom"][a]), np.asarray(cols["bond"][b]), np.asarray(cols["bond_feat"][b])


def _make(smiles: Sequence[str], need: np.ndarray, drawn_rows: np.ndarray | None = None, drawn_root: str | None = None,
          full: bool = False, catalogue: tuple[np.ndarray, int] | None = None) -> dict[str, Columns]:
    """Each store's records of the structures of `smiles` whose `need` holds its `BIT`, in order (every column of
    a molstore record where `full`, else `STORED_GROUPS`'). A structure's drawn graph is read from the drawn store
    at `drawn_root` where `drawn_rows` holds it (>= 0), the records of the stores `catalogue[1]` names (fp,
    molgraph) from Kaggle's catalogue where its rows `catalogue[0]` hold it (>= 0); the rest of its records come
    from one parse."""
    RDLogger.DisableLog("rdApp.*")
    rows = np.full(len(smiles), -1, np.int64) if drawn_rows is None else drawn_rows
    cat, copied = (np.full(len(smiles), -1, np.int64), 0) if catalogue is None else catalogue
    cols = _drawn_columns(drawn_root, int(rows.max())) if len(rows) and rows.max() >= 0 else None
    made = [bits & ~copied if c >= 0 else bits for bits, c in zip(need.tolist(), cat.tolist(), strict=True)]
    # what this worker makes, not copies; a structure is parsed for its fingerprint or a graph the store lacks,
    # and the parsed ones' graphs and fingerprints are read from their pickles in one call
    drawn_new = [bool(b & GRAPH) and r < 0 for b, r in zip(made, rows.tolist(), strict=True)]
    parse = [bool(b & BIT["fp"]) or d for b, d in zip(made, drawn_new, strict=True)]
    mols = [Chem.MolFromSmiles(s) for s, p in zip(smiles, parse, strict=True) if p]
    parsed_graphs, parsed_fps = pickled.records(mols, drawn=[d for d, p in zip(drawn_new, parse, strict=True) if p],
                                                fp=any(b & BIT["fp"] for b in made))
    graphs, fps, graph_recs, mol_recs, mol_hs = [], [], [], [], []
    j = -1  # the structure's place among the parsed
    for bits, row, p in zip(made, rows.tolist(), parse, strict=True):
        j += p
        graph = bits & GRAPH
        g = (_stored(cols, row) if row >= 0 else parsed_graphs[j]) if graph else EMPTY
        if bits & BIT["fp"]:
            fps.append(parsed_fps[j])
        if bits & BIT["drawn"]:
            graphs.append(g)
        if bits & BIT["molgraph"]:
            graph_recs.append(record_from_drawn(*g))
        if bits & BIT["molstore"]:
            atoms, bonds, feats = g
            rec = record_from_graph(clipped(atoms), bonds, feats, atoms[:, HS]) if len(atoms) else _empty_record()
            mol_recs.append(rec)
            mol_hs.append(atoms[:, HS] if rec.status != 2 else np.zeros(0, np.int8))
    out = {}
    if BIT["drawn"] & np.bitwise_or.reduce(need, initial=0):
        out["drawn"] = _columns(graphs)
    if BIT["fp"] & np.bitwise_or.reduce(need, initial=0):
        out["fp"] = ({"idx": np.concatenate([i for i, _ in fps] or [np.zeros(0, np.uint16)]),
                      "val": np.concatenate([v for _, v in fps] or [np.zeros(0, np.uint8)])},
                     {"off": np.array([len(i) for i, _ in fps], np.int64)})
    if BIT["molgraph"] & np.bitwise_or.reduce(need, initial=0):
        out["molgraph"] = ({"idx": np.concatenate(graph_recs or [np.zeros(0, np.uint8)])},
                           {"off": np.array([len(r) for r in graph_recs], np.int64)})
    if BIT["molstore"] & np.bitwise_or.reduce(need, initial=0):
        out["molstore"] = record_columns(mol_recs) if full else record_columns(mol_recs, mol_hs, STORED_GROUPS)
    if (cat >= 0).any():
        from casmi.inverse import catalogue as kaggle

        for name in ("fp", "molgraph"):  # the catalogue's records put in order among those made
            if name in out and copied & BIT[name]:
                out[name] = kaggle.interleave(name, cat[need & BIT[name] > 0], *out[name])
    return out


def features(smiles: Sequence[str], stores: Sequence[str], full: bool = False) -> dict[str, Columns]:
    """Each named store's records of `smiles`, in order, all from one parse a structure (`_make`): what a
    worker holding the structures hands `commit`. Molstore's are the columns of a store of `STORED_GROUPS`, or
    every record column (`full`, a store of `GROUPS`: `molstore_full`)."""
    bits = np.bitwise_or.reduce([BIT[n] for n in stores], initial=0)
    return _make(smiles, np.full(len(smiles), bits, np.uint8), full=full)


def _task(task: tuple) -> dict[str, Columns]:
    return _make(*task)


def molstore_full(store: CSRCache) -> bool:
    """Whether a molstore holds full records (`GROUPS`, a store from before `compact`) rather than computing
    them when read (`STORED_GROUPS`): the `full` its `features` are made with."""
    from casmi.molstore import GraphRecordCache

    assert isinstance(store, GraphRecordCache), f"a molstore is a GraphRecordCache, not {type(store).__name__}"
    return not store.computed


def _lock_order(names) -> list[str]:
    """Stores in the order their locks are taken: the derived ones first and the drawn store last, so no two
    writers deadlock."""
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


def plan(n: int, workers: int, chunk: int, held=None) -> tuple[int, int]:
    """The workers and task size for making `n` structures: `held`'s size, else at most `workers`, the `grant` and
    one per `PER_WORKER` structures (1, in process, below two); tasks of at most `chunk` structures, smaller (down
    to `MIN_CHUNK`) so each worker gets 4 or more and the last round is short."""
    workers = held._processes if held is not None else max(1, min(workers, grant(), n // PER_WORKER))
    return workers, min(chunk, max(MIN_CHUNK, -(-n // (4 * workers))))


def pool(workers: int):
    """A process pool for `ensure` to hold across calls (forkserver, as every casmi pool: no inherited state)."""
    return mp.get_context("forkserver").Pool(workers)


def ensure(smiles, stores: Sequence[str] | dict[str, CSRCache] = STORES, workers: int = 8, held=None,
           chunk: int = CHUNK, commit_rows: int = COMMIT, write_drawn: bool = False) -> dict[str, np.ndarray]:
    """Each store's row of every entry of `smiles` (a polars string Series, or a sequence), the stores named (the
    shared ones, `caches`) or given by name (`STORES` names, for stores elsewhere), featurising what they lack in
    one pass (`_make`, on `held`, a `pool` of `workers` processes, else on up to `workers` processes, at most the
    `grant`, started for the call), each chunk written to every store as it comes (under the stores' locks) and
    committed every `commit_rows` structures. A derived store's misses also fill the drawn store it reads. The
    drawn store is written where `writes_drawn` (or `write_drawn`, its own `rows`, unless it is a mount); its row
    is -1 where it is not and lacks the structure."""
    import polars as pl

    names = smiles if isinstance(smiles, pl.Series) else pl.Series("smiles", list(smiles), dtype=pl.String)
    cs = dict(stores) if isinstance(stores, dict) else caches(stores)
    assert set(cs) <= set(STORES), f"unknown stores {set(cs) - set(STORES)}"
    drawn = _drawn_of(cs)
    drawn_written = drawn is not None and (writes_drawn(drawn) or write_drawn and not mounted(drawn))
    want = names.unique()
    found = {name: c.found(want) for name, c in cs.items()}
    lacking = [n for n in cs if len(found[n]) < len(want) and (n != "drawn" or drawn_written)]
    if lacking:
        todo = (pl.concat([want.to_frame("smiles").join(found[n].select("smiles"), on="smiles", how="anti")
                           for n in lacking]).unique()["smiles"].sort().to_list())  # UTF-8 byte order: Python's
        targets = {n: cs[n] for n in lacking}
        if drawn_written and any(BIT[n] & DERIVED for n in lacking):
            targets["drawn"] = drawn
        full = "molstore" in targets and molstore_full(cs["molstore"])
        with ExitStack() as stack:  # each chunk written to every store as it comes, while the pool computes on
            outs = {n: stack.enter_context(targets[n].appending(todo, commit_rows, min(workers, grant())))
                    for n in _lock_order(targets)}
            # under the locks: what another run committed while this one waited for them is not computed again
            need = np.zeros(len(todo), np.uint8)
            for n, out in outs.items():
                if out.held:
                    need |= np.fromiter((s not in out.held for s in todo), bool, len(todo)).astype(np.uint8) * BIT[n]
                else:
                    need |= BIT[n]
            keep = need > 0
            todo, need = [s for s, k in zip(todo, keep.tolist(), strict=True) if k], need[keep]
            drawn_rows = None
            if drawn is not None and len(todo) and (need & DERIVED).any():  # a derived record needs only the graph
                drawn_rows = _rows(pl.Series("smiles", todo, dtype=pl.String), drawn.found(pl.Series(todo, dtype=pl.String)))
            cat = _catalogue(targets, todo)
            workers, chunk = plan(len(todo), workers, chunk, held)
            root = None if drawn is None else str(drawn.root)
            tasks = [(todo[i:i + chunk], need[i:i + chunk], None if drawn_rows is None else drawn_rows[i:i + chunk],
                      root, full, None if cat is None else (cat[0][i:i + chunk], cat[1])) for i in range(0, len(todo), chunk)]
            for task, r in zip(tasks, _imap_tasks(_task, tasks, workers, "featurise", pool=held), strict=True):
                part, bits = task[0], task[1].tolist()
                for n, (values, lengths) in r.items():
                    outs[n].write([s for s, b in zip(part, bits, strict=True) if b & BIT[n]], values, lengths)
            if len(outs) > 1:  # every store's last commit at once (each its fsyncs), not one after another
                with ThreadPoolExecutor(len(outs)) as threads:
                    list(threads.map(Appender.commit, outs.values()))
        found |= {n: cs[n].found(want) for n in lacking}
    # a drawn store read but not written (a mount, or before its database rows) may lack rows; asked for its own
    # rows (`write_drawn`), it may not: a mount lacking a structure fails rather than hand back -1
    return {name: _rows(names, f, missing_ok=name == "drawn" and not drawn_written and not write_drawn)
            for name, f in found.items()}


def _catalogue(targets: dict[str, CSRCache], todo: list[str]) -> tuple[np.ndarray, int] | None:
    """Where Kaggle's read-only catalogue is mounted (`CASMI_INVERSE_CATALOGUE`) and holds records of stores to
    be written (its fp and molgraph stores, by name): each of `todo`'s row in it (-1 none) and those stores' bits."""
    source = os.environ.get("CASMI_INVERSE_CATALOGUE")
    if not source or not todo:
        return None
    from casmi.inverse import catalogue

    bits = sum(BIT[n] for n in ("fp", "molgraph") if n in targets and targets[n].root.name in catalogue.KINDS)
    return (catalogue.rows_of(Path(source), todo), bits) if bits else None


def store_rows(cache: CSRCache, name: str, smiles, workers: int, chunk: int | None, commit_rows: int) -> np.ndarray:
    """A shared store's own `rows` (`DrawnCache`, `FpCache`, `GraphCache`, `GraphRecordCache`): `ensure` of it
    alone, the drawn store written when it is the one asked (unless a mount)."""
    return ensure(smiles, {name: cache}, workers, chunk=chunk or CHUNK, commit_rows=commit_rows,
                  write_drawn=name == "drawn")[name]


def records(smiles: Sequence[str], drawn: CSRCache | None = None, workers: int = 4, chunk: int = 256) -> Iterator[Columns]:
    """Every column of the molstore records of `smiles` (`GROUPS`), in order, a chunk at a time, made as `ensure`
    makes those it appends (the drawn store, `graph_cache()` unless given, filled with the graphs it lacks), without
    reading or writing a molstore: for `kpack.append_records`."""
    import polars as pl

    from casmi.structure.graph import graph_cache

    drawn = graph_cache() if drawn is None else drawn
    smiles = list(smiles)
    rows = ensure(pl.Series("smiles", smiles, dtype=pl.String), {"drawn": drawn}, workers)["drawn"]
    tasks = [(smiles[i:i + chunk], np.full(len(smiles[i:i + chunk]), BIT["molstore"], np.uint8), rows[i:i + chunk],
              str(drawn.root), True, None) for i in range(0, len(smiles), chunk)]
    for r in _imap_tasks(_task, tasks, plan(len(smiles), workers, chunk)[0], "featurise"):
        yield r["molstore"]


def _rows(names, found, missing_ok: bool = True) -> np.ndarray:
    """The row of each of `names` in a store's `found` entries; -1 where it holds none (`missing_ok`)."""
    rows = names.to_frame("smiles").join(found, on="smiles", how="left", maintain_order="left")["row"]
    assert missing_ok or rows.null_count() == 0, "rows missing after featurising"
    return rows.fill_null(-1).to_numpy()
