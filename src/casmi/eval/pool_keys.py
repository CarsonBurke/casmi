"""Precompute and bind exact metric keys for a materialized candidate tape."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import pyarrow.parquet as pq
import rdkit

from casmi import receipt
from casmi.chem import MetricKeys
from casmi.compile_cache import pool_size

BATCH_ROWS = 1 << 17


def prepare(path: Path, workers: int, *, require_cached: bool = False) -> dict:
    """Populate the shared store and return a proof for one Parquet tape's SMILES.

    The key digest covers fixed-width S14 keys in tape order, including rows
    with missing keys. Hit and miss counts cover distinct spellings per batch.
    Verification uses the same path with chemistry disabled.
    """
    started = perf_counter()
    origin = receipt.raw_file_identity(path)
    file = receipt.file_digest(path)
    store = MetricKeys()
    generation = store.generation()
    total = {"rows": 0, "hits": 0, "misses": 0, "empty_keys": 0}
    digest = hashlib.sha256()
    with pq.ParquetFile(path) as table:
        if "smiles" not in table.schema_arrow.names:
            raise ValueError(f"{path} has no smiles column")
        for batch in table.iter_batches(batch_size=BATCH_ROWS, columns=["smiles"]):
            counts = {}
            keys = store.keys(batch.column(0).to_pylist(), workers, counts=counts, require_cached=require_cached)
            digest.update(keys.view("uint8"))
            total["rows"] += len(keys)
            total["empty_keys"] += int((keys == b"").sum())
            for name in ("hits", "misses"):
                total[name] += counts[name]

    current = store.generation()
    if generation is not None and generation != current:
        raise ValueError("metric-key store generation changed during preparation")
    if origin != receipt.raw_file_identity(path):
        raise ValueError(f"candidate tape changed during key preparation: {path}")
    return {
        "format": "casmi-pool-metric-keys-v1",
        "input": file,
        "store_generation": current,
        "rdkit": rdkit.__version__,
        "keys_sha256": digest.hexdigest(),
        **total,
        "wall_s": perf_counter() - started,
    }


def verify(path: Path, expected: dict, workers: int) -> dict:
    """Recheck a full ordered key receipt without running chemistry."""
    result = prepare(path, workers, require_cached=True)
    for name in ("format", "input", "store_generation", "rdkit", "keys_sha256", "rows"):
        if result[name] != expected[name]:
            raise ValueError(f"candidate-pool key receipt mismatch: {name}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tape", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify", type=Path, help="Verify a prior receipt with cache-only lookups")
    args = parser.parse_args()
    workers = pool_size(args.workers, 4)
    result = (prepare(args.tape, workers) if args.verify is None else
              verify(args.tape, json.loads(args.verify.read_text()), workers))
    receipt.write(args.out, result)


if __name__ == "__main__":
    main()
