"""Streamed reads of qid-sorted eval tables (the ranked and pool parquets are sorted by qid; row groups hold ~100k rows).

`top_k` keeps each query's k best rows by one score, one row group at a time, so peak memory is one row group plus
the kept rows, not the 41.5M-row table. `rows_for` reads only the rows whose (qid, ik14) is wanted, using row-group
qid statistics to skip groups without wanted queries.
"""

import numpy as np
import polars as pl
import pyarrow.parquet as pq


def _group_qid_ranges(f: pq.ParquetFile) -> list[tuple[int, int]]:
    out = []
    md = f.metadata
    col = f.schema_arrow.names.index("qid")
    for i in range(md.num_row_groups):
        st = md.row_group(i).column(col).statistics
        out.append((st.min, st.max))
    return out


def top_k(path: str, k: int, score: str, columns: list[str], qids: set[int] | None = None) -> pl.DataFrame:
    """Each query's k highest-`score` rows (ties broken by row order), with `columns` (qid and score included)."""
    f = pq.ParquetFile(path)
    cols = list(dict.fromkeys(["qid", score, *columns]))
    ranges = _group_qid_ranges(f)
    kept, carry = [], None
    for i, (lo, hi) in enumerate(ranges):
        if qids is not None and not any(lo <= q <= hi for q in qids):
            continue
        t = pl.from_arrow(f.read_row_group(i, columns=cols))
        if qids is not None:
            t = t.filter(pl.col("qid").is_in(list(qids)))
        if carry is not None:
            t = pl.concat([carry, t])
        if t.height == 0:
            continue
        last = t["qid"][-1]
        done, carry = t.filter(pl.col("qid") != last), t.filter(pl.col("qid") == last)
        if done.height:
            kept.append(done.group_by("qid", maintain_order=True).agg(pl.all().top_k_by(score, k))
                        .explode(pl.exclude("qid")))
        carry = carry.group_by("qid", maintain_order=True).agg(pl.all().top_k_by(score, k)).explode(pl.exclude("qid"))
    if carry is not None and carry.height:
        kept.append(carry)
    return pl.concat(kept).sort(["qid", score], descending=[False, True])


def rows_for(path: str, keys: pl.DataFrame, columns: list[str], extra: pl.Expr | None = None) -> pl.DataFrame:
    """Rows of `path` whose (qid, ik14) is in `keys` (or that satisfy `extra`, if given, within wanted queries)."""
    f = pq.ParquetFile(path)
    cols = list(dict.fromkeys(["qid", "ik14", *columns]))
    want = np.unique(keys["qid"].to_numpy())
    k = keys.select("qid", "ik14").unique()
    out = []
    for i, (lo, hi) in enumerate(_group_qid_ranges(f)):
        a, b = np.searchsorted(want, [lo, hi + 1])
        if a == b:
            continue
        arrow = f.read_row_group(i, columns=cols)
        t = pl.from_arrow(arrow).with_row_index("_row")
        sel = t.join(k, on=["qid", "ik14"], how="semi")
        if extra is not None:
            sel = pl.concat([sel, t.filter(pl.col("qid").is_in(want[a:b].tolist()) & extra)]).unique("_row")
        # take() copies the selected rows into fresh buffers; a polars filter/join result would keep the whole
        # row group's string buffers alive (zero-copy slices), which pinned ~8 MB per group (5 GB over the pool).
        out.append(pl.from_arrow(arrow.take(sel["_row"].sort().to_numpy())))
    return pl.concat(out)
