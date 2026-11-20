"""Fill exact missing competition keys for the frozen historical C2 W1-formula pool.

Prepare a bounded, disk-backed worklist under --work. Fill it in durable row
groups using the stock metric and the existing literal key cache. Project the
complete physical row-to-key sidecar after all worklist groups have committed.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import shutil
import time
from pathlib import Path

import duckdb
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from casmi import receipt, usage
from casmi.cache import CACHE, locked, write_part
from casmi.chem import metric_key
from scripts.bench.key_price import ISOMERS, POOL, QUERIES

WAVE = 65_536
TASK = 32
BATCH = 1 << 16
SCHEMA = {"smiles": pl.String, "key": pl.String}
SPARSE_INPUTS = tuple(
    ISOMERS / name for name in ("meta.json", "key_rows.npy", "key.npy", "smiles_off.npy", "smiles_heap.npy")
)
INPUTS = (POOL, QUERIES, *SPARSE_INPUTS)
PLAN_FILES = ("rows.duckdb", "todo.parquet")


def cache_root(data: Path) -> Path:
    return data / "cache" / CACHE.name / "metric_keys_nostereo"


def _parts(cache: Path) -> list[Path]:
    return sorted(cache.glob("*.parquet"))


def _db(path: Path, scratch: Path, *, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    db = duckdb.connect(str(path), read_only=read_only)
    scratch.mkdir(parents=True, exist_ok=True)
    db.execute("SET threads = 2")
    db.execute("SET memory_limit = '768MB'")
    db.execute("SET preserve_insertion_order = false")
    db.execute("SET temp_directory = ?", [str(scratch)])
    return db


def _write_sparse(data: Path, path: Path) -> None:
    """Use the exact physical drawings attached to the existing sparse metric keys."""
    _, rowfile, keyfile, offfile, heapfile = SPARSE_INPUTS
    rows, keys, off, heap = (np.load(data / p, mmap_mode="r") for p in (rowfile, keyfile, offfile, heapfile))
    if rows.shape != keys.shape or keys.dtype != np.dtype("S14"):
        raise ValueError("sparse key arrays do not share the registered row index")
    schema = pa.schema([("smiles", pa.string()), ("key", pa.string())])
    with pq.ParquetWriter(path, schema, compression="zstd") as writer:
        for lo in range(0, len(rows), BATCH):
            chunk = rows[lo : lo + BATCH]
            starts, ends = off[chunk].tolist(), off[chunk + 1].tolist()
            smiles = [heap[a:b].tobytes().decode() for a, b in zip(starts, ends, strict=True)]
            keys_str = [s or None for s in keys[lo : lo + BATCH].astype("U14").tolist()]
            writer.write_table(pa.Table.from_pydict({"smiles": smiles, "key": keys_str}, schema=schema))


def _signature(data: Path) -> dict:
    return receipt.receipt(
        {str(p): data / p for p in INPUTS},
        {"task": TASK, "wave": WAVE, "metric_cache": str(cache_root(data))},
    )


def _plan(data: Path, path: Path) -> dict:
    signed = json.loads((path / "binding.json").read_text())
    changed = receipt.differences(signed["source"], _signature(data))
    if changed:
        raise ValueError(f"bulk-key plan source changed: {', '.join(changed)}")
    for name, binding in signed["outputs"].items():
        if receipt.file_digest(path / name) != binding:
            raise ValueError(f"bulk-key plan file changed: {name}")
    missing = set(signed["initial_cache_parts"]) - {p.name for p in _parts(cache_root(data))}
    if missing:
        raise ValueError("literal cache parts disappeared after preparing the worklist")
    return signed


def prepare(data: Path, work: Path) -> dict:
    path = work / "plan"
    with locked(work / ".run.lock"), usage.Scope(whole=True) as scope:
        if path.exists():
            return _plan(data, path)
        staged = work / ".plan.tmp"
        shutil.rmtree(staged, ignore_errors=True)
        staged.mkdir(parents=True)
        signature = _signature(data)
        parts = _parts(cache_root(data))
        raw_sparse = staged / "sparse_candidates.parquet"
        _write_sparse(data, raw_sparse)
        with _db(staged / "rows.duckdb", work / "spill") as db:
            db.execute(
                """CREATE TABLE physical AS
                   SELECT p.file_row_number::UINTEGER AS pool_row, p.smiles AS smiles
                   FROM read_parquet(?, file_row_number=true) p
                   JOIN read_parquet(?) q USING (qid)
                   WHERE q.cls = 'C2' AND p.formula = q.w1_formula""",
                [str(data / POOL), str(data / QUERIES)],
            )
            physical, nonnull = db.execute("SELECT count(*), count(smiles) FROM physical").fetchone()
            if physical != nonnull:
                raise ValueError("the C2 pool has missing drawings")
            dup = db.execute(
                "SELECT qid FROM read_parquet(?) WHERE cls = 'C2' GROUP BY qid HAVING count(*) > 1 LIMIT 1",
                [str(data / QUERIES)],
            ).fetchone()
            if dup:
                raise ValueError("the C2 query inventory repeats a physical query")
            db.execute("CREATE TABLE wanted AS SELECT DISTINCT smiles FROM physical")
            wanted = db.execute("SELECT count(*) FROM wanted").fetchone()[0]
            if parts:
                db.execute(
                    """CREATE TEMP TABLE unresolved AS
                       SELECT w.smiles FROM wanted w ANTI JOIN read_parquet(?) c USING (smiles)""",
                    [[str(p) for p in parts]],
                )
            else:
                db.execute("CREATE TEMP TABLE unresolved AS TABLE wanted")
            unresolved = db.execute("SELECT count(*) FROM unresolved").fetchone()[0]
            db.execute(
                """CREATE TABLE sparse AS
                   SELECT DISTINCT s.smiles, s.key FROM read_parquet(?) s
                   SEMI JOIN unresolved USING (smiles)""", [str(raw_sparse)]
            )
            sparse, unique_sparse = db.execute("SELECT count(*), count(DISTINCT smiles) FROM sparse").fetchone()
            if sparse != unique_sparse:
                raise ValueError("sparse metric keys disagree for an identical drawing")
            db.execute(
                f"""COPY (SELECT smiles FROM unresolved ANTI JOIN sparse USING (smiles)
                           ORDER BY hash(smiles), smiles) TO ?
                    (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE {WAVE})""",
                [str(staged / "todo.parquet")],
            )
            db.execute("CHECKPOINT")
        raw_sparse.unlink()
        todo = pq.ParquetFile(staged / "todo.parquet").metadata.num_rows
        if todo + sparse != unresolved:
            raise ValueError("bulk-key coverage does not reconcile to the physical roster")
        signed = {
            "source": signature,
            "outputs": {name: receipt.file_digest(staged / name) for name in PLAN_FILES},
            "initial_cache_parts": [p.name for p in parts],
            "run": f"{time.time_ns():020d}-bench-{signature['inputs'][str(POOL)]['sha256'][:12]}",
            "rows": {"physical": physical, "drawings": wanted, "literal": wanted - unresolved,
                     "sparse": sparse, "todo": todo},
            "usage": scope.report(),
            "process": usage.process(),
        }
        receipt.write(staged / "binding.json", signed)
        staged.rename(path)
        return signed


def _existing(parts: list[Path], requested: list[str]) -> dict[str, str | None]:
    if not parts or not requested:
        return {}
    keys = set(requested)
    found = {}
    for path in parts:
        for batch in pq.ParquetFile(path).iter_batches(columns=list(SCHEMA), batch_size=BATCH):
            col = batch.column("smiles")
            wanted = [i for i, s in enumerate(col.to_pylist()) if s in keys]
            if wanted:
                hit = batch.take(pa.array(wanted, type=pa.int64()))
                for s, k in zip(hit.column("smiles").to_pylist(), hit.column("key").to_pylist(), strict=True):
                    found.setdefault(s, k)
    return found


def _worker(strings: list[str]) -> tuple[list[tuple[str, str | None]], dict]:
    return [(s, metric_key(s)) for s in strings], usage.process()


def _wave(
    index: int, smiles: list[str], signed: dict, cache: Path, done: Path,
    pool, workers: usage.Workers,
) -> dict:
    journal = done / f"{index:05d}.json"
    prefix = signed["run"]
    part = cache / f"{prefix}-{index:05d}.parquet"
    if journal.exists():
        saved = json.loads(journal.read_text())
        if saved["plan"] != signed["outputs"]["todo.parquet"]:
            raise ValueError(f"wave {index} belongs to a different worklist")
        if saved["part"] is not None and receipt.file_digest(part) != saved["part"]:
            raise ValueError(f"committed cache wave changed: {part.name}")
        return saved

    initial = set(signed["initial_cache_parts"])
    known_files = _parts(cache)
    outside = [p for p in known_files if p.name not in initial and (not p.name.startswith(prefix) or p == part)]
    known = _existing(outside, smiles)
    missing = [s for s in smiles if s not in known]
    computed = {}
    tasks = (missing[lo : lo + TASK] for lo in range(0, len(missing), TASK))
    for pairs, proc in pool.imap_unordered(_worker, tasks, chunksize=1):
        computed.update(pairs)
        workers.add(proc)
    with locked(cache / "lock"):
        extra = sorted(set(_parts(cache)) - set(known_files))
        concurrent = _existing(extra, list(computed))
        for s, k in concurrent.items():
            if computed[s] != k:
                raise ValueError(f"concurrently published metric key disagrees for {s!r}")
        output = [(s, computed[s]) for s in missing if s not in concurrent]
        if output:
            if part.exists():
                raise ValueError(f"partial publication of wave {index} was externally modified")
            write_part(pl.DataFrame(output, schema=SCHEMA, orient="row"), part)
    result = {
        "plan": signed["outputs"]["todo.parquet"],
        "rows": len(smiles),
        "computed": len(computed),
        "written": len(output),
        "keyless": sum(k is None for _, k in output),
        "part": receipt.file_digest(part) if part.exists() else None,
    }
    receipt.write(journal, result)
    return result


def fill(data: Path, work: Path, count: int) -> dict:
    if not 1 <= count <= 8:
        raise ValueError("use between one and eight metric workers")
    if "libjemalloc" not in Path("/proc/self/maps").read_text():
        raise ValueError("launch the metric-key fill with jemalloc preloaded")
    plan = work / "plan"
    cache = cache_root(data)
    with locked(work / ".run.lock"), usage.Scope(whole=True) as scope:
        signed = _plan(data, plan)
        source = pq.ParquetFile(plan / "todo.parquet")
        done = work / "done"
        done.mkdir(exist_ok=True)
        metrics = usage.Workers()
        with mp.get_context("forkserver").Pool(count) as pool:
            for index in range(source.num_row_groups):
                strings = source.read_row_group(index, columns=["smiles"])["smiles"].to_pylist()
                result = _wave(index, strings, signed, cache, done, pool, metrics)
                print(json.dumps({"wave": index + 1, "of": source.num_row_groups, **result,
                                  "scope": scope.report(), "workers": metrics.report()}), flush=True)
        result = {"worklist": signed["outputs"]["todo.parquet"], "groups": source.num_row_groups,
                  "todo": signed["rows"]["todo"], "usage": scope.report(),
                  "workers": metrics.report(), "process": usage.process()}
        receipt.write(work / "fill.json", result)
        return result


def project(data: Path, work: Path, out: Path) -> dict:
    """Read the native cache as it stands and encode each physical row's resolved key."""
    plan = work / "plan"
    with locked(work / ".run.lock"), locked(out.with_name(f".{out.name}.lock")), usage.Scope(whole=True) as scope:
        signed = _plan(data, plan)
        filled = json.loads((work / "fill.json").read_text())
        if filled["worklist"] != signed["outputs"]["todo.parquet"]:
            raise ValueError("the published fill does not match the prepared worklist")
        if out.exists():
            old = json.loads((out / "binding.json").read_text())
            if old["worklist"] != filled["worklist"]:
                raise ValueError("the projection belongs to a different worklist")
            return old
        staged = out.with_name(f".{out.name}.tmp")
        shutil.rmtree(staged, ignore_errors=True)
        staged.mkdir(parents=True)
        total = signed["rows"]["physical"]
        rows = np.lib.format.open_memmap(staged / "pool_rows.npy", "w+", dtype=np.uint32, shape=(total,))
        keys = np.lib.format.open_memmap(staged / "metric_keys.npy", "w+", dtype="S14", shape=(total,))
        parts = _parts(cache_root(data))
        with _db(plan / "rows.duckdb", work / "spill", read_only=True) as db:
            db.execute(
                """CREATE TEMP TABLE literal AS
                   SELECT c.smiles, arg_min_null(c.key, (c.filename, c.file_row_number)) AS key
                   FROM read_parquet(?, filename=true, file_row_number=true) c
                   SEMI JOIN wanted USING (smiles) GROUP BY c.smiles""",
                [[str(p) for p in parts]],
            )
            read = db.execute(
                """SELECT p.pool_row, CASE WHEN l.smiles IS NOT NULL THEN l.key ELSE s.key END AS key,
                          l.smiles IS NOT NULL OR s.smiles IS NOT NULL AS resolved
                   FROM physical p LEFT JOIN literal l USING (smiles) LEFT JOIN sparse s USING (smiles)
                   ORDER BY p.pool_row"""
            ).to_arrow_reader(BATCH)
            first = 0
            keyless = 0
            for block in read:
                size = block.num_rows
                resolved = block.column("resolved").to_numpy(zero_copy_only=False)
                if not np.all(resolved):
                    raise ValueError("physical rows still need exact metric keys")
                key = block.column("key").to_pylist()
                if any(k is not None and (len(k) != 14 or not k.isascii() or not k.isalpha() or not k.isupper())
                       for k in key):
                    raise ValueError("invalid metric key in the registered literal cache")
                sl = slice(first, first + size)
                rows[sl] = block.column("pool_row").to_numpy()
                keys[sl] = np.asarray([s or "" for s in key], dtype="S14")
                keyless += sum(s is None for s in key)
                first += size
        if first != total or not np.all(rows[1:] > rows[:-1]):
            raise ValueError("key projection is not the exact increasing physical roster")
        rows.flush()
        keys.flush()
        result = {
            "inputs": {str(p): signed["source"]["inputs"][str(p)] for p in (POOL, QUERIES)},
            "outputs": {p.name: receipt.file_digest(p) for p in staged.iterdir()},
            "worklist": filled["worklist"],
            "rows": total, "keyless": keyless,
            "usage": scope.report(), "process": usage.process(),
        }
        receipt.write(staged / "binding.json", result)
        staged.rename(out)
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "fill", "project"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    data, work = args.data.resolve(), args.work.resolve()
    if not work.is_relative_to(data):
        parser.error("--work must be under --data so the DuckDB spill shares the data disk")
    if args.phase == "prepare":
        result = prepare(data, work)
    elif args.phase == "fill":
        result = fill(data, work, args.workers)
    else:
        if args.out is None or not args.out.resolve().is_relative_to(data):
            parser.error("project requires --out under --data")
        result = project(data, work, args.out.resolve())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
