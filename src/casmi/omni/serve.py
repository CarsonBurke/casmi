"""omni's serve call: a candidate table scored by one omni checkpoint, packed and read in one process, every input
an argument (nothing read relative to the working directory). The molecule records are the shared molecule
cache's, featurised into it where absent (`kgroups.records`, as `evaluate.prepare` takes them), and stay there for a
later stage to find. A call's graph records are read from the cache once, in row order, into memory
(`graphtable.molstore_window`), and each count and read batch gathers its records from that table
(`kpack.GatheredStore`): no batch waits on a page fault of the store, and no copy of the records is written. A
call over a built table's rows (`--pool`, `evaluate.pack`'s: np500's, W1's) gathers them in place from that table's
own packed store (`Pool`), which holds a call's records in a few runs where the cache scatters them across its
rows: no fill at all. A pool that is not exactly the call's falls back to the window, and the log says which path
served the call.

    python -m casmi.omni.serve --table T.parquet --queries Q.parquet --spectra STORE --ckpt ema_2822.pt \
        --work DIR --out C.parquet [--precision fp16] [--workers 2] [--shapes FAMILY.json] [--pool TABLE_DIR]

The CLI is one call of `OmniServer`, the path held in a process (gen's beam holds one and calls it a round): the
network on the GPU, its graphs compiled and captured once, its tables read in one shape family
(`casmi.omni.shapes`: `--shapes`, default the cache's), so no call after the first compiles while the family holds
its table.

T: qid, ik14, smiles, one row per (qid, ik14). Q: qid, spectra (rows of the `SpectrumStore` at STORE). C: per row of
T in its order, `casmi.omni.evaluate.channels` (qid, ik14, score, ll, r_cell, r_list, prior, spec_max, spec_mean,
spec_min, n_spec), null where unscored (a structure without a record, a query without a readable spectrum).

The table is built and read exactly as the W1 evaluation's (`casmi.omni.evaluate`): each query read through its
readable spectra (`readable_spectra`: known singly charged adducts, high resolution as fwd-v2 trained), all of
them; the spectra packed with fwd-v2's peak cut and intensity power (`FWD_V2_PACKING`, fixed here so the call needs
no fwd-v2 checkpoint; a test holds them to it); the records the molecule cache's (`kgroups.records`,
`evaluate.pack`); the network rebuilt from its checkpoint alone (`evaluate.network`) and read at `--precision`
(`evaluate.TableReader`, as `evaluate.score` reads; fp16 by default, the evaluation's and the T4's). STORE's adduct vocabulary must be the network's,
whose ids the emission reads: a store that orders them otherwise is refused, not misread.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

from casmi import compile_cache
from casmi.omni import evaluate as ev

# fwd-v2's spectrum handling (`casmi.e2s.kgroups.FWD_V2`'s config), which every omni network was trained and
# evaluated under.
FWD_V2_PACKING = {"max_peaks": 128, "intensity_power": 0.5, "high_res_only": True}
NAME = "omni"


def readable_queries(queries: pl.DataFrame, spectra, qid_dtype) -> pl.DataFrame:
    """(qid, spectra): each query's readable spectra (`evaluate.readable_spectra`), sorted; empty where none."""
    usable = ev.readable_spectra(spectra, FWD_V2_PACKING["high_res_only"])
    keep = [sorted(int(s) for s in sp if usable[s]) for sp in queries["spectra"].to_list()]
    return queries.select(pl.col("qid").cast(qid_dtype), spectra=pl.Series(keep, dtype=pl.List(pl.Int64)))


def check_vocabulary(ckpt: Path, spectra) -> tuple[str, ...]:
    """The network's adduct vocabulary (its checkpoint memory-mapped, its weights unread), which `spectra`'s ids must
    index: a store that orders them otherwise is refused, not misread."""
    adducts = tuple(torch.load(ckpt, map_location="cpu", mmap=True, weights_only=False)["omni"]["adducts"])
    if tuple(spectra.adducts.names) != adducts:
        raise ValueError(f"{spectra.path if hasattr(spectra, 'path') else 'the store'}'s adduct vocabulary is not "
                         "the network's: its ids would index other adducts")
    return adducts


def checked(t: pl.DataFrame, q: pl.DataFrame, spectra, names: tuple = ("the table", "the queries")
            ) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(table, queries) as read: the table's (qid, ik14, smiles), the queries' readable spectra (`readable_queries`);
    refuses a repeated (qid, ik14) or qid, a table query without its query, and spectra outside the store. `names`:
    the two's, for the refusals."""
    t = t.select(*ev.KEYS, "smiles")
    if t.select(pl.struct(ev.KEYS).is_duplicated().any()).item():
        raise ValueError(f"{names[0]} repeats a (qid, ik14)")
    q = q.select("qid", "spectra")
    if q["qid"].is_duplicated().any():
        raise ValueError(f"{names[1]} repeats a qid")
    if missing := t["qid"].unique().filter(~t["qid"].unique().is_in(q["qid"].cast(t.schema["qid"]).implode())).len():
        raise ValueError(f"{missing} of {names[0]}'s queries are not in {names[1]}")
    ids = q["spectra"].explode(empty_as_null=False)
    if len(ids) and (ids.min() < 0 or ids.max() >= len(spectra)):
        raise ValueError(f"{names[1]} names spectra outside the store")
    return t, readable_queries(q, spectra, t.schema["qid"])


class Pool:
    """A built table (`evaluate.pack`'s directory: table.parquet's (qid, ik14) and packed `row`, its `packed/`
    store) whose records a call reads in place of the molecule cache's (`OmniServer.score`'s `pool`): gathered a
    batch at a time from its map (`kpack.GatheredStore` over its `PackedStore`), as the window's are gathered from
    memory. Opening it refuses a compact store (another layout's columns), a table built over other row ids of its
    store (`rows_id`, as `evaluate.load_table` refuses one), an empty table, a repeated (qid, ik14) (ik14 drops
    stereo: no first match is taken) and a row outside the store. Its maps are read-only and file-backed: held
    between calls, they pin no memory. `source`: each packed row's row of the cache it was copied from, where the
    store says (`kpack.source_of`), else None."""

    SAMPLE = 64  # records compared byte for byte with the cache's on each call (`rows`)
    GRAPH_CHUNK = 1 << 14  # records whose graphs `rows` reads ahead and compares at once

    def __init__(self, path: Path):
        from casmi.e2s.kpack import PackedStore, rows_id, source_of

        path = Path(path)
        self.path, self.stamp = path, Pool.stamp_of(path)  # before any read: a rewrite during it reopens the pool
        packed = path / "packed"
        if json.loads((packed / "packed.json").read_text()).get("compact"):
            raise ValueError("its packed store is compact: a gather reads a full store's columns")
        if json.loads((path / "build.json").read_text()).get("rows_id") != rows_id(packed):
            raise ValueError("its table was built over other row ids of its packed store")
        keys = pl.read_parquet(path / "table.parquet", columns=[*ev.KEYS, "row"])
        self.store = PackedStore(packed)
        if not keys.height:
            raise ValueError("its table is empty")
        if keys.select(pl.struct(ev.KEYS).is_duplicated().any()).item():
            raise ValueError("its table repeats a (qid, ik14)")
        if keys["row"].null_count() or keys["row"].min() < 0 or keys["row"].max() >= len(self.store):
            raise ValueError("its table names rows outside its packed store")
        self.source = source_of(packed)
        self.keys = keys.select(pl.col("qid").cast(pl.Int64), "ik14", pool_row="row")

    @staticmethod
    def stamp_of(path: Path) -> tuple:
        """What a held pool is reopened on a change of: its table's and its store's files (an append or a
        permute rewrites packed.json; a rebuild, table.parquet and build.json)."""
        return tuple((s.st_mtime_ns, s.st_size, s.st_ino) for s in
                     (Path(path, f).stat() for f in ("table.parquet", "build.json", "packed/packed.json")))

    def rows(self, t: pl.DataFrame, mols, rows: np.ndarray) -> tuple[np.ndarray, str]:
        """(the pool's packed row of each of the call's records, how every record was checked), or ValueError
        saying why the pool is not exactly the call's. The call's records are `ev.prepare`'s: `t`'s `row` indexes
        `rows`, their rows of the cache `mols`. Each (qid, ik14) must be the pool's, and each record one pool row.
        Then every record must be the cache's: where the pool says which cache row each of its rows was copied
        from (`source`: the same cache, its rows' generation unchanged, `kpack.is_source`), that row ("source
        rows"); else, or where that is another row, its graph arrays equal (`kpack.same_graphs`, "graphs"), which
        with the same featuriser are its record. The featuriser is checked by `SAMPLE` records
        spread over the call, byte for byte against the cache's, every packed column."""
        from casmi.cache import random_access, read_ahead
        from casmi.e2s.kpack import GatheredStore, is_source, same_graphs

        j = t.select(pl.col("qid").cast(pl.Int64), "ik14", "row").join(self.keys, on=ev.KEYS, how="left",
                                                                       maintain_order="left")
        if missing := j["pool_row"].null_count():
            raise ValueError(f"{missing} of the call's {t.height} rows are not the pool's")
        at = np.full(len(rows), -1, np.int64)
        r, got = j["row"].to_numpy(), j["pool_row"].to_numpy().astype(np.int64)
        at[r] = got
        if (at < 0).any() or not np.array_equal(at[r], got):
            raise ValueError("a record of the call is two of the pool's (its keys name other molecules)")
        check = np.arange(len(rows))  # the records whose graphs are compared
        how = "graphs"
        if is_source(self.source, mols):  # the same cache, its row numbers unchanged since the pack
            check = np.flatnonzero(self.source[2][at] != rows)
            # Another cache row may hold the same record (an enantiomer's graph arrays are its mirror's): its
            # graphs decide it, as for a pool that names no rows.
            how = "source rows" + (f", {len(check)} by graphs" if len(check) else "")
        # In cache row order, a chunk at a time: each chunk's graph columns asked for ahead, then compared, so what
        # was read is compared before a tight cap's reclaim takes it back.
        check = check[np.argsort(rows[check], kind="stable")]
        bad = 0
        for c0 in range(0, len(check), Pool.GRAPH_CHUNK):
            k = check[c0 : c0 + Pool.GRAPH_CHUNK]
            for column, off in ((mols.atom_feat, mols.atom_off), (mols.bonds, mols.bond_off),
                                (mols.bond_feat, mols.bond_off)):
                random_access(column)
                read_ahead(column, off[rows[k]], off[rows[k] + 1])
            bad += int((~same_graphs(mols, rows[k], self.store, at[k])).sum())
        if bad:
            raise ValueError(f"{bad} of the call's {len(rows)} records are other molecules than the pool's")
        if not np.array_equal(np.asarray(self.store.status)[at], np.asarray(mols.status)[rows]):
            raise ValueError("the pool's records' status is not the cache's")
        s = np.unique(np.linspace(0, len(rows) - 1, min(Pool.SAMPLE, len(rows))).astype(np.int64))
        if len(s):
            want = GatheredStore(mols, rows[s]).copy(np.arange(len(s)))
            have = GatheredStore(self.store, at[s]).copy(np.arange(len(s)))
            if any(have[k].tobytes() != want[k].tobytes() for k in want):
                raise ValueError("a sampled record of the pool is not the cache's byte for byte")
        return at, how


class OmniServer:
    """omni's serve path held in one process: the network on the GPU, its read graphs compiled and captured once and
    kept, and its shape family (`casmi.omni.shapes`), so each `score` after the first pays its tables' pack, count
    and read and no compile, as long as the family holds them (a table that it does not hold grows it, compiling
    the shapes it changed alone). What gen's beam calls once a round and the CLI (`serve`) once. `shapes`: the
    family file (default the cache's for the network's read config); `workers`: the processes featurising records
    and collating batches (`compile_cache.pool_size`)."""

    def __init__(self, ckpt: Path, store: Path, amp: torch.dtype = torch.float16, shapes: Path | None = None,
                 workers: int = compile_cache.SERVE_WORKERS, device: torch.device | None = None, log=None,
                 table: bool = True):
        # The host's rule: at most the CPU grant, and `SERVE_WORKERS` in an mlq job without the lead's approval (each
        # worker maps the molecule store and collates on its own: gen's 6 took 18.8 GiB across 7 processes).
        workers = compile_cache.pool_size(workers, most=compile_cache.SERVE_WORKERS)
        from casmi.omni import shapes as oshapes
        from casmi.omni import train as otrain
        from casmi.spectra import SpectrumStore

        self.spectra = SpectrumStore(store)
        self.adducts = check_vocabulary(ckpt, self.spectra)
        self.device = device or torch.device("cuda")
        self.amp, self.shapes_file, self.workers = amp, shapes, workers
        self.table = table  # the call's graph records read into memory first (`graphtable`); else from the map
        t0 = time.monotonic()
        self.log = log or (lambda m: print(f"[{time.monotonic() - t0:7.0f}s] {m}", flush=True))
        if amp == torch.float32:
            ev.require_fp32_matmul(self.device)
        otrain._Bypasses.installed()  # before any compile
        self.cfg, net, self.record = ev.network(ckpt, None)
        if self.cfg.emission != "kinetics":
            raise ValueError("a table's edges are counted under the kinetics emission's rows")
        self.cfg = replace(self.cfg, workers=workers)
        self.net = net.to(self.device)
        self.family = oshapes.load(self.cfg, shapes)
        self.saved = self.family
        self.pool = torch.cuda.graph_pool_handle()
        self.rows = otrain.isotope_counter(self.device, self.net.cfg.adducts)  # the count's isotope rows
        self.counter = None  # the edge count's graph, held while the family's count shape stands
        self.reader = None
        self.calls = 0
        self.pools: dict[Path, Pool] = {}  # the pools calls named, held open (`pool_of`)

    def pool_of(self, path: Path) -> Pool:
        """The pool at `path` (`Pool`), held from the call that first named it until its files change."""
        path = Path(path).resolve()
        held = self.pools.get(path)
        if held is None or held.stamp != Pool.stamp_of(path):
            self.pools.pop(path, None)
            held = self.pools[path] = Pool(path)
        return held

    def records(self, p: ev.Prepared, pool: Path | None) -> tuple:
        """Where a call's batches gather its records (`p`'s, `ev.prepare`'s) from: (store, bytes pinned, path,
        why the pool was refused or None, how a pool's records were checked (`Pool.rows`) or None). The path is "pool" (`pool`'s packed store in place, where `Pool.rows`
        finds it exactly the call's), else "window" (`graphtable.molstore_window`, `self.table`) or "map" (the
        cache's own). Logged, so a call's log says which served it."""
        from casmi.e2s.graphtable import THREADS, molstore_window, pinned_bytes
        from casmi.e2s.kpack import GatheredStore

        refused = None
        if pool is not None:
            pool = Path(pool).resolve()
            try:
                held = self.pool_of(pool)
                at, how = held.rows(p.t, p.mols, p.rows)
                store = GatheredStore(held.store, at)
            except (OSError, ValueError, KeyError, pl.exceptions.PolarsError) as e:
                refused = f"{type(e).__name__}: {e}"
            else:
                self.log(f"records: pool {pool} (every record checked: {how})")
                return store, 0, "pool", None, how
        if self.table:
            distinct, at = np.unique(p.rows, return_inverse=True)
            window = molstore_window(p.mols, distinct, threads=min(THREADS, compile_cache.grant()))
            store, pinned, served = GatheredStore(window, at), pinned_bytes(window), "window"
        else:
            store, pinned, served = GatheredStore(p.mols, p.rows), 0, "map"
        self.log(f"records: {served}" + (f"; the pool {pool} refused: {refused}" if refused else ""))
        return store, pinned, served, refused, None

    def count_graph(self, shape):
        """The edge count at `shape` (`kpack.CountShape`): the held one while the family's count shape stands, so
        a call replays its graph; a new one (compiled, captured) when the family grew."""
        from casmi.e2s.gpumatch import EdgeCount

        if self.counter is None or self.counter.shape != shape:
            self.counter = None
            self.counter = EdgeCount(shape, self.device, lambda v: self.rows)
        return self.counter

    def score(self, table: pl.DataFrame, queries: pl.DataFrame, work: Path, pool: Path | None = None, *,
              counted_pack: Path | None = None) -> pl.DataFrame:
        """`table`'s rows' channels (module docstring; T and Q as frames), in its order. Each batch's records are
        gathered (`kpack.GatheredStore`) from the built table `pool`'s packed store, in place, where it is exactly
        the call's (`Pool.rows`); else from the call's graph records read once, ascending, into memory
        (`graphtable.molstore_window`; with `self.table` false, straight from the cache's map). The log and
        `self.last["records"]` say which (pool, window or map), and `self.last["pool_refused"]` why a pool was not.
        `work` holds the call's edge count alone, deleted once read. `self.last`: the call's seconds by stage, what
        it compiled, and the window's bytes."""
        from casmi.e2s.ktrain import count_universe, keys_of
        from casmi.molstore import mol_cache
        from casmi.omni import data as odata
        from casmi.omni import shapes as oshapes
        from casmi.omni import train as otrain

        s0 = time.monotonic()
        seconds = {}

        def lap(name):
            nonlocal s0
            seconds[name] = time.monotonic() - s0
            s0 = time.monotonic()

        t, q = checked(table, queries, self.spectra)
        self.last = None  # set when the call returns
        work.mkdir(parents=True, exist_ok=True)
        layout, waited, pinned, served, refused, check = None, 0.0, 0, None, None, None
        c0 = otrain.compile_record()
        cache = mol_cache() if counted_pack is not None else None
        before = cache.generation() if cache is not None else None
        p = ev.prepare(t, q, self.spectra, SimpleNamespace(**FWD_V2_PACKING), self.workers, self.log)
        generation = cache.generation() if cache is not None else None
        if before is not None and before != generation:
            self.log("could not retain Omni's counted pack: molecule cache rebuilt while preparing candidates")
            counted_pack = None
        lap("prepare")
        cells = ev.read_cells(p.t, p.q)
        if not len(cells.cell):  # no cell to read: every row unscored
            channels = ev.channels(p.t, np.zeros(0, np.int64), ev.nothing_read())
        else:
            store, pinned, served, refused, check = self.records(p, pool)
            if served != "map":
                lap("table")
            raw = odata.store_peak_counts(p.spectra, self.spectra.path)
            rs = odata.QueryReadSet(str(work), store, p.spectra, cells, self.cfg.cands)
            keys = np.unique(keys_of(rs.i_mol, rs.i_spec))
            held = [self.family]

            def fit(costs):
                held[0], shape = oshapes.fit_count(held[0], costs, self.cfg)
                return shape

            edges = work / "edges.npz"
            try:
                counted = count_universe(store, p.spectra, keys, replace(self.cfg, count_hits=ev.COUNT_HITS), edges,
                                         self.log, self.rows, fit, self.count_graph)
                lap("count")
                sets = {"table": (rs, edges, raw)}
                if self.reader is None:
                    self.reader = ev.TableReader(self.cfg, counted["widest"], self.device, sets, held[0])
                else:
                    self.reader.retable(sets, counted["widest"], held[0])
                self.family = self.reader.family
                if self.family != self.saved:
                    self.saved = self.family = oshapes.save(self.family, self.shapes_file)
                lap("layout")
                self.reader.graphs(self.net, lambda: self.pool, self.amp)
                otrain.prewarm(self.reader.warm_inputs())
                lap("graphs")
                r = self.reader("table")
                if r["over"]:
                    raise AssertionError("a read batch overflowed")
                channels = ev.channels(p.t, rs.i_cell, r)
                lap("read")
                layout, waited = self.reader.layout, r["loader_wait_s"]
                if counted_pack is not None:
                    try:
                        prepared = replace(p, t=p.t.with_columns(table["formula"]))
                        retain_counted_pack(counted_pack, prepared, edges, raw, counted, self.net.cfg.adducts, generation)
                    except (OSError, ValueError) as error:
                        self.log(f"could not retain Omni's counted pack: {error}")
                    lap("retain")
            finally:  # a failed call leaves no stale count behind, and no table held until the next
                edges.unlink(missing_ok=True)
                if self.reader is not None:
                    self.reader.release()
        if not channels.select(ev.KEYS).equals(t.select(ev.KEYS)):
            raise AssertionError("the channels' rows are not the table's, in its order")
        self.calls += 1
        self.last = {"seconds": seconds, "compile": otrain.compile_record(c0), "rows": t.height,
                     "scored": int(channels["score"].is_not_null().sum()), "layout": layout, "loader_wait_s": waited,
                     "table_bytes": pinned, "records": served, "pool_refused": refused,
                     "pool_check": check}
        return channels


def retain_counted_pack(out: Path, prepared: ev.Prepared, edges: Path, raw: np.ndarray,
                        count: dict, adducts: tuple[str, ...], generation: str | None) -> None:
    """Retain cache row identities, raw peaks and counts in the incumbent reader's row order."""
    from casmi.cache import generation_of
    from casmi.receipt import file_digest

    root = prepared.mols.root
    if root is None or generation is None or generation_of(root) != generation:
        raise ValueError("retention needs the molecule cache generation used for preparation")
    out.mkdir(parents=True)
    refs = out / "row_refs.npy"
    np.save(refs, prepared.rows)
    prepared.t.write_parquet(out / "table.parquet")
    prepared.q.write_parquet(out / "queries.parquet")
    prepared.spectra.save(out / "spectra")
    np.save(out / "raw_peaks.npy", raw)
    source = {"root": str(root.resolve()), "generation": generation, "rows": file_digest(refs)}
    (out / "build.json").write_text(json.dumps({**prepared.summary, "graph_cache": source}) + "\n")
    edges.rename(out / "edges.npz")
    (out / "count.json").write_text(json.dumps({**count, "basis": ev.count_basis(out, adducts)}) + "\n")


def serve(table: Path, queries: Path, store: Path, ckpt: Path, work: Path, out: Path, amp: torch.dtype,
          workers: int, shapes: Path | None = None, pool: Path | None = None, counted_pack: Path | None = None) -> dict:
    """`out`: `table`'s rows' channels under `ckpt` (module docstring), by one `OmniServer` call; `work` holds its
    edge count; `pool`, a built table whose records the call may read (`OmniServer.score`). Every input is checked
    before the network is built or anything packed."""
    from casmi.spectra import SpectrumStore

    t0 = time.monotonic()
    spectra = SpectrumStore(store)
    check_vocabulary(ckpt, spectra)
    cols = [*ev.KEYS, "smiles"] + (["formula"] if counted_pack is not None else [])
    t = pl.read_parquet(table, columns=cols)
    q = pl.read_parquet(queries, columns=["qid", "spectra"])
    checked(t, q, spectra, (table, queries))
    server = OmniServer(ckpt, store, amp, shapes, workers)
    options = {"counted_pack": counted_pack} if counted_pack is not None else {}
    channels = server.score(t, q, work, pool, **options)
    out.parent.mkdir(parents=True, exist_ok=True)
    channels.write_parquet(out)
    return {"rows": t.height, "scored": server.last["scored"], "precision": str(amp).removeprefix("torch."),
            "read_seconds": server.last["seconds"], "compile": server.last["compile"],
            "records": server.last["records"], "pool_refused": server.last["pool_refused"],
            "seconds": time.monotonic() - t0}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--table", type=Path, required=True, help="qid, ik14, smiles")
    ap.add_argument("--queries", type=Path, required=True, help="qid, spectra (rows of --spectra)")
    ap.add_argument("--spectra", type=Path, required=True, dest="store", help="the queries' SpectrumStore directory")
    ap.add_argument("--ckpt", type=Path, required=True, help="an omni run's ema_<step>.pt")
    ap.add_argument("--work", type=Path, required=True, help="a directory for the call's edge count")
    ap.add_argument("--out", type=Path, required=True, help="the channels parquet")
    ap.add_argument("--precision", choices=tuple(ev.PRECISIONS), default="fp16")
    ap.add_argument("--workers", type=int, default=compile_cache.SERVE_WORKERS,
                    help="processes featurising the records: at most the CPU grant, and "
                         f"{compile_cache.SERVE_WORKERS} without the lead's approval (CASMI_LEAD_APPROVED)")
    ap.add_argument("--shapes", type=Path, help="the shape family file (`casmi.omni.shapes`; default the cache's)")
    ap.add_argument("--pool", type=Path, help="a built table (`evaluate.pack`'s) holding the call's records: read "
                                              "in place where it is exactly the call's, else the cache's (`Pool`)")
    ap.add_argument("--counted-pack", type=Path, help="retain the one-shot Omni pack and edge counts for IsoFormer")
    args = ap.parse_args()
    paths = {k: getattr(args, k).resolve() for k in ("table", "queries", "store", "ckpt", "work", "out")}
    print(json.dumps(serve(**paths, amp=ev.PRECISIONS[args.precision], workers=args.workers,
                           shapes=args.shapes.resolve() if args.shapes else None,
                           pool=args.pool.resolve() if args.pool else None,
                           counted_pack=args.counted_pack.resolve() if args.counted_pack else None), default=float))


if __name__ == "__main__":
    main()
