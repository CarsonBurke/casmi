"""End-to-end cost of `casmi.eval.candidates.metric_keys`, the shared keyed-lookup entry most callers use, on reflink
copies of the key caches (so neither run's additions reach the shared stores or the other run).

  old: main's implementation, `cached_values` (unchanged on this branch) over the parquet cache
       `metric_keys_nostereo` (copy at --old-cache).
  new: this branch's, `MetricKeys` (copy at --new-store, named as the store is).

A query is `--warm` SMILES the caches hold plus every SMILES of `--cold` (a parquet of smiles neither holds).

    python scripts/keyfast/bench.py --impl new --new-store data/tmp/keyfast_20261121/bench/new ...
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi.usage import Scope


def old_metric_keys(root: Path, smiles: list[str], workers: int) -> pl.DataFrame:
    from casmi.cache import cached_values

    return cached_values(root, smiles, _old_keys, {"key": pl.String}, workers)


def _old_keys(smiles: list[str]) -> list[tuple[str | None]]:
    from casmi.chem import metric_key

    return [(metric_key(s),) for s in smiles]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", choices=["old", "new"], required=True)
    ap.add_argument("--old-cache", type=Path, required=True, help="the parquet cache, the source of warm SMILES")
    ap.add_argument("--new-store", type=Path)
    ap.add_argument("--warm", type=int, default=100_000)
    ap.add_argument("--cold", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    parts = sorted(a.old_cache.glob("*.parquet"))
    rng = np.random.default_rng(0)
    warm = pl.read_parquet([parts[i] for i in sorted(rng.choice(len(parts), 8, replace=False))], columns=["smiles"])
    query = warm["smiles"].sample(min(a.warm, warm.height), seed=0).to_list()
    if a.cold:
        query += pl.read_parquet(a.cold)["smiles"].to_list()
    t = time.time()
    with Scope() as scope:
        if a.impl == "old":
            got = old_metric_keys(a.old_cache, query, a.workers)
        else:
            import casmi.chem as chem
            from casmi.chem import MetricKeys
            from casmi.eval.candidates import metric_keys

            chem.CACHE = a.new_store.parent  # the store at CACHE / its name
            assert MetricKeys().root == a.new_store
            got = metric_keys(query, a.workers)
    wall = time.time() - t
    got.sort("smiles").write_parquet(a.out.with_suffix(".parquet"))
    report = {"impl": a.impl, "query": len(query), "distinct": got.height, "wall_s": wall, "scope": scope.report()}
    a.out.write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, default=str))


if __name__ == "__main__":
    main()
