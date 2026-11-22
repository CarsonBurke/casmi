"""Moves the parquet metric-key cache (`metric_keys_nostereo`, `casmi.cache.cached_values`: every lookup scanned all
of it) into the indexed key store (`casmi.chem.MetricKeys`), then reads every entry back through the store's
lookup and compares it with the old cache. Incremental: entries already in the store are skipped, so a rerun picks
up what main-branch runs added to the old cache since.

The old cache's values are `metric_key` under this RDKit version (the cache directory is per version, and the
function has not changed since the cache was versioned); `scripts/keyfast/parity.py --old-cache` checks a random
sample of them against `metric_key` itself.

    python scripts/keyfast/migrate.py [--batch 2000000]
"""

from __future__ import annotations

import argparse
import json
import time

import polars as pl
import pyarrow.parquet as pq

from casmi.cache import CACHE
from casmi.chem import KEY, MetricKeys
from casmi.usage import Scope, process

OLD = CACHE / "metric_keys_nostereo"


def batches(rows: int):
    """The old cache's (smiles, key) in batches of `rows`, oldest part first (a SMILES two parts hold is read from
    the oldest, as `casmi.cache._lookup` reads it). Parts range from a few rows to millions: batches cut across them."""
    for path in sorted(OLD.glob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=rows, columns=["smiles", "key"]):
            yield pl.from_arrow(batch)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=2_000_000)
    a = ap.parse_args()
    store = MetricKeys()
    report = {"old_rows": 0, "added": 0, "lengths": {}}
    t = time.time()
    with Scope() as scope:
        for df in batches(a.batch):
            report["old_rows"] += df.height
            lengths = df["key"].str.len_bytes().value_counts().rows()
            for length, count in lengths:
                report["lengths"][str(length)] = report["lengths"].get(str(length), 0) + count
            df = df.unique("smiles", keep="first", maintain_order=True)
            keys = df["key"].fill_null("").to_numpy().astype(KEY)
            report["added"] += store.add(df["smiles"].to_list(), {"key": keys})
            print(f"{time.time() - t:.0f}s: {report['old_rows']} old rows read, {report['added']} added", flush=True)
        # every old row, read back through the store's lookup, equals its value in the old cache (a SMILES two
        # parts hold with two values would show here: the old cache itself inconsistent)
        report["checked"] = report["mismatched"] = 0
        for df in batches(a.batch):
            held = store.held(df["smiles"].unique())
            got = df.join(held.rename({"key": "got"}), on="smiles", how="left")
            report["checked"] += df.height
            report["mismatched"] += int((got["got"].is_null() | (got["got"] != got["key"].fill_null("").cast(pl.Binary)))
                                        .sum())
            print(f"{time.time() - t:.0f}s: {report['checked']} checked, {report['mismatched']} mismatched", flush=True)
    report["store_rows"] = len(store)
    report["parts"] = len(list(OLD.glob("*.parquet")))
    report["scope"] = scope.report()
    report["main"] = process()
    report["wall_s"] = time.time() - t
    print(json.dumps(report, indent=1, default=str))
    assert report["mismatched"] == 0


if __name__ == "__main__":
    main()
