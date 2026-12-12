"""Extend a pool's score table to a grown pool: the old rows' scores plus the new rows', in the new pool's order.

A pool grown by `casmi.eval.pool --guided` keeps every old row; its new rows (`--new-rows`) are scored
alone (`casmi.inverse.score --candidates new_rows.parquet`, ...) and joined here, so the old rows are
never rescored and their scores stay bit-identical.

    python -m casmi.eval.extend --pool data/eval_v2g/pool.parquet --tables data/eval_v2/scores/inv_v3_frag.parquet \\
        data/eval_v2g/scores/new_inv_v3_frag.parquet --out data/eval_v2g/scores/inv_v3_frag.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

KEYS = ["qid", "ik14"]


def extend(pool_keys: pl.DataFrame, tables: list[pl.DataFrame]) -> pl.DataFrame:
    """The rows of `tables` (disjoint, same columns) in `pool_keys`' order; every pool row must be scored."""
    t = pl.concat([x.select(tables[0].columns).cast(tables[0].schema) for x in tables])
    assert t.select(KEYS).is_unique().all(), "the tables overlap"
    out = pool_keys.join(t, on=KEYS, how="left", maintain_order="left")
    assert out.height == pool_keys.height
    missing = out.join(t.select(KEYS), on=KEYS, how="anti").height
    assert missing == 0, f"{missing} pool rows are in none of the tables"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--tables", type=Path, nargs="+", required=True, help="the old pool's table and the new rows' tables")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    pool_keys = pl.read_parquet(args.pool, columns=KEYS)
    tables = [pl.read_parquet(p) for p in args.tables]
    # Every table's rows must be pool rows: otherwise --pool is not the pool the tables were grown into.
    kept = [t.join(pool_keys, on=KEYS, how="semi") for t in tables]
    assert all(k.height == t.height for k, t in zip(kept, tables, strict=True)), "a table holds rows the pool lacks"
    tables = kept
    out = extend(pool_keys, tables)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(args.out)
    print(f"{args.out}: {out.height} rows from {', '.join(str(t.height) for t in tables)}")


if __name__ == "__main__":
    main()
