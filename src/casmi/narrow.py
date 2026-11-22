"""Narrow tables: a candidate table (a pool or one of its score tables, rows in (qid, ik14) order) as one uncompressed
Arrow IPC file of narrow columns, which its readers memory-map. A column read is then page cache, shared by every
process reading it and dropped under pressure, not a copy in each reader's heap; and a block of whole queries, or a
set of rows, costs only the pages holding it. eval_v2g's pool is 8 GB in polars from its parquet.

    uv run python -m casmi.narrow data/eval_v2g/pool.parquet  # writes data/eval_v2g/pool.arrow

Every column is narrowed as far as its values allow without changing one, checked as it is written:
- integers become uint32 where every value fits (counts, ids), else int32 where that holds, else stay;
- floats become float32 where every value is one (the database counts, integral below 2^24), else stay: a score
  rounded to float32 can tie with its neighbour, and a mass moves a ppm-window feature;
- strings of few distinct values (at most `DICT_MAX`, and a quarter of the rows: formula, kinds, classes) become
  dictionary columns (categoricals in polars) over their sorted values, and stay strings otherwise (SMILES);
- ik14 becomes fixed_size_binary(14): no offsets, and as numpy `S14` (`keys`) it sorts as the string does, so
  `np.searchsorted` and `np.isin` take it as it lies in the map. (Its 14 letters carry 65 bits, four 14-bit triplets
  and a 9-bit doublet, so no uint64 holds every ik14.) The writer checks that (qid, ik14) strictly increases.

Record batches end at the first query start past each multiple of the batch size, so tables of the same rows (a
pool and its score tables) share them.

`read` gives a table's columns at a slice or a set of rows; `keys` gives its (qid, ik14) as numpy arrays (views of
the map within a record batch); `blocks` gives row-aligned tables (a pool and its score tables, narrow or parquet)
side by side, a block of whole queries at a time, with nothing outside the block read. Both give each column its
source's type by default, so a narrow table reads as its parquet does (a copy of each narrowed column, in the
reader's heap); `types="narrow"` keeps the narrow types (views of the map, categoricals, ik14 a String) for a reader
that wants the memory and takes them. A reader refuses a table whose source has changed since it was written.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

KEYS = ("qid", "ik14")
DICT_MAX = 1 << 20  # distinct values up to which a string column is dictionary-encoded
BATCH = 1 << 20  # rows per record batch, about: a batch is held twice while its row groups are joined, so its size
# is the writer's peak (eval_v2g's pool: about 0.2 GB a batch)
META = b"casmi.narrow"  # schema metadata: the source and the columns' source types
IK_LEN = 14


def _plain(col: pa.Array | pa.ChunkedArray) -> pa.Array | pa.ChunkedArray:
    """A dictionary column as its values (a source written from a polars categorical); any other as it is."""
    return col.cast(col.type.value_type) if pa.types.is_dictionary(col.type) else col


def _plan(f: pq.ParquetFile) -> dict[str, pa.DataType | pa.Array]:
    """Per source column, its narrow type, or for a dictionary column its sorted values: one pass over the source."""
    schema = f.schema_arrow

    def stored(n: str) -> pa.DataType:
        t = schema.field(n).type
        return t.value_type if pa.types.is_dictionary(t) else t

    lo: dict[str, float] = {}
    hi: dict[str, float] = {}
    exact: dict[str, bool] = {}  # per 64-bit float column, whether float32 holds every value
    distinct: dict[str, set | None] = {n: set() for n in schema.names
                                       if pa.types.is_string(stored(n)) or pa.types.is_large_string(stored(n))}
    distinct.pop("ik14", None)
    ranged = [n for n in schema.names if pa.types.is_integer(stored(n)) or pa.types.is_floating(stored(n))]
    for g in range(f.num_row_groups):
        if not f.metadata.row_group(g).num_rows:
            continue
        group = f.read_row_group(g, columns=ranged + [n for n, s in distinct.items() if s is not None])
        for n in ranged:
            col = _plain(group.column(n))
            m = pc.min_max(col).as_py()
            if m["min"] is not None:
                lo[n], hi[n] = min(lo.get(n, m["min"]), m["min"]), max(hi.get(n, m["max"]), m["max"])
            if pa.types.is_floating(stored(n)) and stored(n).bit_width > 32 and exact.get(n, True):
                a = col.to_numpy()  # nulls as NaN, which float32 holds
                with np.errstate(over="ignore"):
                    exact[n] = bool(np.array_equal(a.astype(np.float32).astype(a.dtype), a, equal_nan=True))
        for n, s in distinct.items():
            if s is not None:
                s.update(v for v in pc.unique(_plain(group.column(n))).to_pylist() if v is not None)
                if len(s) > DICT_MAX:
                    distinct[n] = None
    plan: dict[str, pa.DataType | pa.Array] = {}
    for field in schema:
        n, t = field.name, stored(field.name)
        if n in distinct:
            few = distinct[n] is not None and len(distinct[n]) * 4 <= f.metadata.num_rows
            plan[n] = pa.array(sorted(distinct[n]), pa.string()) if few else pa.string()
        elif n == "ik14":
            plan[n] = pa.binary(IK_LEN)
        elif pa.types.is_integer(t):
            a, b = lo.get(n, 0), hi.get(n, 0)
            unsigned = a >= 0 and b < 1 << 32
            plan[n] = (pa.uint32() if n == "qid" and unsigned else t if t.bit_width <= 32 else pa.uint32() if unsigned
                       else pa.int32() if a >= -(1 << 31) and b < 1 << 31 else t)
        elif pa.types.is_floating(t):
            plan[n] = pa.float32() if t.bit_width > 32 and exact.get(n, True) else t
        else:
            plan[n] = t
    if "qid" in plan and plan["qid"] != pa.uint32():
        raise ValueError("qid is not a non-negative integer below 2^32")
    return plan


def _narrow(batch: pa.RecordBatch, plan: dict, schema: pa.Schema) -> pa.RecordBatch:
    cols = []
    if "qid" in schema.names and batch.column("qid").null_count:
        raise ValueError("qid has nulls")
    for field in schema:
        n = field.name
        if n == "ik14":
            ik = batch.column(n)
            if ik.null_count or pc.min_max(pc.binary_length(ik)).as_py() not in ({"min": IK_LEN, "max": IK_LEN},
                                                                                   {"min": None, "max": None}):
                raise ValueError(f"ik14 not all {IK_LEN} bytes long and present")
            cols.append(ik.cast(pa.binary()).cast(plan[n]))
        elif isinstance(plan[n], pa.Array):
            col = _plain(batch.column(n))
            codes = pc.index_in(col, value_set=plan[n]).cast(pa.uint32())
            if codes.null_count != col.null_count:  # a value the plan's pass did not see
                raise ValueError(f"{n}: a value outside its dictionary")
            cols.append(pa.DictionaryArray.from_arrays(codes, plan[n]))
        else:
            cols.append(_plain(batch.column(n)).cast(plan[n]))
    return pa.RecordBatch.from_arrays(cols, schema=schema)


def _batches(f: pq.ParquetFile, plan: dict, schema: pa.Schema, rows: int) -> Iterator[pa.RecordBatch]:
    """The source narrowed, a row group at a time, in record batches ending at the first query start at or past
    each multiple of `rows` (at the multiple itself without a qid), the last shorter: the same cuts for every
    table of the same rows, and no more than a batch's narrow columns (and a row group's) held at once."""
    held: pa.Table | None = None
    done = 0  # rows yielded

    def cut(t: pa.Table) -> int | None:
        at = (done // rows + 1) * rows - done  # the next multiple, in `t`'s rows
        if t.num_rows <= at:
            return None
        if "qid" not in t.column_names:
            return at
        q = t.column("qid").slice(at - 1).combine_chunks().to_numpy()
        starts = np.flatnonzero(q[1:] != q[:-1])
        return at + int(starts[0]) if len(starts) else None

    for g in range(f.num_row_groups):
        if not f.metadata.row_group(g).num_rows:
            continue
        group = pa.Table.from_batches([_narrow(f.read_row_group(g).combine_chunks().to_batches()[0], plan, schema)])
        held = group if held is None else pa.concat_tables([held, group])
        while (at := cut(held)) is not None:
            yield held.slice(0, at).combine_chunks().to_batches()[0]
            held, done = held.slice(at), done + at
    if held is not None and held.num_rows:
        yield held.combine_chunks().to_batches()[0]


def write(src: Path | str, dst: Path | str | None = None, rows: int = BATCH) -> Path:
    """The parquet table `src` (rows in strictly increasing (qid, ik14), when it holds both) narrowed into the IPC file
    `dst` (default: `src` with suffix .arrow), written beside it and renamed into place once checked."""
    src = Path(src)
    dst = Path(dst) if dst is not None else src.with_suffix(".arrow")
    f = pq.ParquetFile(src)
    plan = _plan(f)
    fields = []
    for field in f.schema_arrow:
        p = plan[field.name]
        t = pa.dictionary(pa.uint32(), pa.string()) if isinstance(p, pa.Array) else p
        fields.append(pa.field(field.name, t, field.nullable))
    keyed = set(KEYS) <= set(plan)
    stat = src.stat()
    meta = {"source": os.path.relpath(src.resolve(), dst.resolve().parent),  # beside it, wherever both move
            "source_bytes": stat.st_size, "source_mtime_ns": stat.st_mtime_ns,
            "source_types": {field.name: str(field.type) for field in f.schema_arrow},
            "source_schema": base64.b64encode(f.schema_arrow.remove_metadata().serialize().to_pybytes()).decode(),
            "keyed": keyed}
    schema = pa.schema(fields, metadata={META: json.dumps(meta).encode()})
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    last = None  # (qid, ik14) of the previous batch's last row
    try:
        with pa.OSFile(str(tmp), "wb") as sink, pa.ipc.new_file(sink, schema) as out:
            for narrow in _batches(f, plan, schema, rows):
                if keyed and narrow.num_rows:
                    q, k = _keys(narrow)
                    if last is not None:
                        q, k = np.r_[last[0], q], np.r_[last[1], k]
                    if not ((q[1:] > q[:-1]) | ((q[1:] == q[:-1]) & (k[1:] > k[:-1]))).all():
                        raise ValueError(f"{src}: (qid, ik14) does not strictly increase: rows out of order or a "
                                         "repeated key")
                    last = (q[-1], k[-1])
                out.write_batch(narrow)
                del narrow
                pa.default_memory_pool().release_unused()  # else the allocator keeps every batch's peak
        os.chmod(tmp, stat.st_mode & 0o777)  # readable by whom the source is
        _fsync(tmp)  # the file's bytes on disk before its name is
        os.replace(tmp, dst)
        _fsync(dst.parent)  # and then its name
    finally:
        tmp.unlink(missing_ok=True)
    return dst


def _fsync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _keys(t: pa.Table | pa.RecordBatch) -> tuple[np.ndarray, np.ndarray]:
    """(qid, ik14) of a narrow table or batch as numpy arrays (qid uint32, ik14 S14): views of its buffers when
    the rows lie in one chunk (a record batch), else a copy of the rows."""
    q, k = t.column("qid"), t.column("ik14")
    q, k = (c if not isinstance(c, pa.ChunkedArray) else c.chunk(0) if c.num_chunks == 1 else c.combine_chunks()
            for c in (q, k))
    return q.to_numpy(), np.frombuffer(k.buffers()[1], f"S{IK_LEN}")[k.offset:k.offset + len(k)]


def _meta(path: Path | str) -> dict:
    return json.loads(pa.ipc.open_file(pa.memory_map(str(path))).schema.metadata[META])


def _table(path: Path | str) -> pa.Table:
    """The narrow table at `path`, every buffer a view of its memory map. Refused if its source (when it is still
    there) has changed since it was written: its rows may have too, and positions taken from one would read
    another's."""
    reader = pa.ipc.open_file(pa.memory_map(str(path)))
    meta = json.loads(reader.schema.metadata[META])
    src = Path(path).resolve().parent / meta["source"]
    if src.is_file() and ((st := src.stat()).st_size, st.st_mtime_ns) != (meta["source_bytes"],
                                                                          meta["source_mtime_ns"]):
        raise ValueError(f"{path} is stale: {src} has changed since it was written "
                         f"(rerun python -m casmi.narrow {src})")
    return reader.read_all()


def source_types(path: Path | str) -> dict[str, str]:
    """The narrow table's columns' types in its source."""
    return _meta(path)["source_types"]


def _as_source(t: pa.Table, path: Path | str) -> pa.Table:
    """`t`'s columns cast back to their source's types: the same values (narrowing changes none), so a reader of
    the narrow table sees what a reader of its parquet does."""
    source = pa.ipc.read_schema(pa.py_buffer(base64.b64decode(_meta(path)["source_schema"])))
    cols = []
    for name, col in zip(t.column_names, t.columns, strict=True):
        want = source.field(name).type
        if pa.types.is_fixed_size_binary(col.type):
            col = col.cast(pa.binary())
        cols.append(col if col.type == want else col.cast(want))
    return pa.Table.from_arrays(cols, schema=pa.schema([source.field(n) for n in t.column_names]))


def _rows(t: pa.Table, rows: slice | np.ndarray | None) -> pa.Table:
    """`t` at `rows`: None, a slice (step 1: a view), a boolean mask over its rows or positions (in the order given).
    Positions are gathered record batch by record batch: pyarrow's `take` over a table of several chunks would join
    each column's chunks first, copying (and paging in) the whole column for a few rows."""
    if rows is None:
        return t
    if isinstance(rows, slice):
        start, stop, step = rows.indices(t.num_rows)
        if step != 1:
            raise ValueError("a slice of rows must have step 1")
        return t.slice(start, max(0, stop - start))
    rows = np.asarray(rows)
    if rows.dtype == np.bool_:
        if rows.shape != (t.num_rows,):
            raise ValueError(f"a row mask must have the table's {t.num_rows} rows, not {rows.shape}")
        rows = np.flatnonzero(rows)
    if rows.size and not np.issubdtype(rows.dtype, np.integer):
        raise ValueError(f"rows are positions or a boolean mask, not {rows.dtype}")
    rows = rows.astype(np.int64, copy=False)
    if rows.size and (rows.min() < 0 or rows.max() >= t.num_rows):
        raise IndexError(f"row positions must lie in [0, {t.num_rows})")
    if not rows.size:
        return t.slice(0, 0)
    order = np.argsort(rows, kind="stable")
    ordered = rows[order]
    ends = np.cumsum([len(c) for c in t.column(0).chunks]) if t.num_columns else np.array([t.num_rows])
    cuts = np.searchsorted(ordered, np.r_[0, ends], "left")
    start = np.r_[0, ends[:-1]]
    parts = [t.slice(int(s), int(e - s)).take(pa.array(ordered[a:b] - s))
             for s, e, a, b in zip(start, ends, cuts[:-1], cuts[1:], strict=True) if b > a]
    got = pa.concat_tables(parts).combine_chunks() if parts else t.slice(0, 0)
    return got if (order == np.arange(rows.size)).all() else got.take(pa.array(np.argsort(order)))


def _frame(t: pa.Table, path: Path | str, types: str, rechunk: bool) -> pl.DataFrame:
    if types == "source":
        return pl.from_arrow(_as_source(t, path), rechunk=rechunk)
    if types != "narrow":
        raise ValueError(f"types is 'source' or 'narrow', not {types!r}")
    frame = pl.from_arrow(t, rechunk=rechunk)
    return frame.with_columns(pl.col("ik14").cast(pl.String)) if "ik14" in frame.columns else frame


def read(path: Path | str, columns: list[str] | None = None, rows: slice | np.ndarray | None = None, *,
         types: str = "source") -> pl.DataFrame:
    """`columns` (None: all) of the narrow table at `path`, at `rows`: None for all, a slice (step 1), positions
    (gathered in the order given) or a boolean mask. Each column in its source's type (`types="source"`: a copy of
    each narrowed column's rows), or in its narrow type (`"narrow"`, ik14 a String): numeric and boolean columns
    read whole or sliced then stay views of the map (a chunk per record batch); gathered rows, strings and
    dictionary codes are copied, the rows asked for only."""
    t = _rows(_table(path) if columns is None else _table(path).select(columns), rows)
    return _frame(t, path, types, rechunk=False)


def keys(path: Path | str, rows: slice | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The narrow table's (qid, ik14) at `rows` (None: all, or a slice), as numpy arrays (uint32, S14): views of the
    map where the rows lie in one record batch, else a copy of the two columns' rows (the whole of eval_v2g's pool:
    0.75 GB; `blocks` streams it instead)."""
    return _keys(_rows(_table(path).select(list(KEYS)), rows))


def query_starts(path: Path | str) -> np.ndarray:
    """The row at which each query of a (qid-sorted) table starts, and its row count last: query i holds rows
    [s[i], s[i + 1]). A narrow table's or a parquet table's."""
    q = (_table(path).column("qid") if _is_narrow(path) else pq.read_table(path, columns=["qid"]).column("qid"))
    q = q.combine_chunks().to_numpy()
    if not len(q):
        return np.zeros(1, np.int64)
    if (q[1:] < q[:-1]).any():
        raise ValueError(f"{path}: qid is not sorted")
    return np.r_[np.flatnonzero(np.r_[True, q[1:] != q[:-1]]), len(q)].astype(np.int64)


def _is_narrow(path: Path | str) -> bool:
    return Path(path).suffix == ".arrow"


def _slice(path: Path | str, columns: list[str], start: int, n: int, narrow: pa.Table | None,
           types: str) -> pl.DataFrame:
    if narrow is None:
        return pl.scan_parquet(path).select(columns).slice(start, n).collect()
    return _frame(narrow.select(columns).slice(start, n), path, types, rechunk=True)  # a block, copied


def blocks(tables: dict[Path | str, list[str]], size: int = 1 << 21, *, types: str = "source"
           ) -> Iterator[pl.DataFrame]:
    """Row-aligned tables' `columns` side by side, a block of about `size` rows of whole queries at a time, read
    positionally (no join): the first table's (qid, ik14) and every other's must be the same rows in the same
    order, as a pool's and its score tables' are, which each block checks. Tables narrow (.arrow) or parquet; a
    column named twice is taken from the first table naming it. The first table's columns must include qid; each
    block holds the columns asked for, a narrow table's in their source's types or narrow ones (`types`, as for
    `read`)."""
    (first, cols), *rest = tables.items()
    if "qid" not in cols:
        raise ValueError(f"{first}: the first table's columns must include qid")
    maps = {p: _table(p) if _is_narrow(p) else None for p in tables}
    starts = query_starts(first)
    rows = int(starts[-1])
    for p, m in maps.items():
        n = m.num_rows if m is not None else pq.ParquetFile(p).metadata.num_rows
        if n != rows:
            raise ValueError(f"{p} holds {n} rows, {first} {rows}")
    cuts = np.unique(np.r_[starts[np.searchsorted(starts, np.arange(0, rows, size), "left")], rows])
    for lo, hi in zip(cuts[:-1].tolist(), cuts[1:].tolist(), strict=True):
        ref = _block_keys(first, lo, hi, maps[first])
        block = _slice(first, cols, lo, hi - lo, maps[first], types)
        for p, more in rest:
            q, k = _block_keys(p, lo, hi, maps[p])
            if not (np.array_equal(q, ref[0]) and np.array_equal(k, ref[1])):
                raise ValueError(f"{p} is not row-aligned with {first} at rows {lo}..{hi}")
            more = [c for c in more if c not in block.columns]
            if more:
                block = block.hstack(_slice(p, more, lo, hi - lo, maps[p], types))
        yield block


def _block_keys(path: Path | str, lo: int, hi: int, narrow: pa.Table | None) -> tuple[np.ndarray, np.ndarray]:
    """(qid, ik14) of rows lo..hi as (int64, S14) arrays, compared across a block's tables."""
    if narrow is not None:
        q, k = _keys(narrow.select(list(KEYS)).slice(lo, hi - lo))
    else:
        t = pl.scan_parquet(path).select(KEYS).slice(lo, hi - lo).collect()
        bad = t.select(pl.col("qid").null_count() + pl.col("ik14").null_count()
                       + (pl.col("ik14").str.len_bytes() != IK_LEN).sum()).item()
        if bad:  # an S14 cast would truncate a longer key and spell a null "None"
            raise ValueError(f"{path}: {bad} keys at rows {lo}..{hi} are null or not {IK_LEN}-byte ik14s")
        q = t["qid"].to_numpy()
        k = t["ik14"].cast(pl.Binary).to_numpy().astype(f"S{IK_LEN}")
    return q.astype(np.int64), k


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src", type=Path, help="a parquet candidate table")
    ap.add_argument("--out", type=Path, help="default: src with suffix .arrow")
    ap.add_argument("--rows", type=int, default=BATCH, help="rows per record batch")
    args = ap.parse_args()
    t0 = time.perf_counter()
    dst = write(args.src, args.out, args.rows)
    types, t = source_types(dst), _table(dst)
    print(f"{dst}: {t.num_rows} rows, {dst.stat().st_size / 1e9:.2f} GB in {time.perf_counter() - t0:.0f} s "
          f"(source {args.src.stat().st_size / 1e9:.2f} GB)")
    for field in t.schema:
        print(f"  {field.name:24s} {types.get(field.name, '-'):14s} -> {field.type}")


if __name__ == "__main__":
    main()
