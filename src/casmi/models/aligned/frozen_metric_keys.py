"""Let an authenticated frozen writer replay use the current metric-key store.

Load this adapter by file path in the process that imported the frozen writer.
The cache worker runs under the current checkout. It never changes the frozen
source files or handles the frozen scorer's stereo-preserving issuance keys.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import polars as pl
import rdkit


@contextmanager
def use_shared_metric_keys(serve, metric_key, *, python: Path, source: Path, cache_root: Path, scratch: Path,
                           require_cached: bool = False):
    """Resolve the frozen metric-key calls in the current checkout, by original SMILES.

    The caller supplies the authenticated frozen module and metric-key function.
    `source` is the current checkout's src directory and `cache_root` is its
    shared data/cache directory, before the RDKit version component.
    Yields a receipt accumulated over the delegated calls. Its source digest
    binds this adapter. Wall time includes child startup and Arrow transfer.
    A hit may be a cached invalid drawing.
    """
    keyed = serve.keyed
    with Path(__file__).open("rb") as handle:
        sha = hashlib.file_digest(handle, "sha256").hexdigest()
    receipt = {"source_sha256": sha, "store_generation": None, "calls": 0,
               "hits": 0, "misses": 0, "wall_s": 0.0}
    env = {
        **os.environ,
        "CASMI_SRC": str(source.resolve()),
        "PYTHONPATH": str(source.resolve()),
        "CASMI_CACHE_ROOT": str(cache_root.resolve()),
    }

    def cached(smiles, key, workers, chunk=512):
        if key is not metric_key:
            return keyed(smiles, key, workers, chunk)
        started = perf_counter()
        want = pl.DataFrame({"smiles": sorted(set(smiles))}, schema={"smiles": pl.String})
        if want.is_empty():
            return want.with_columns(key=pl.lit(None, pl.String))
        with TemporaryDirectory(prefix="metric-keys-", dir=scratch) as folder:
            request, result, report = (Path(folder) / name for name in ("request.arrow", "result.arrow", "receipt.json"))
            want.write_ipc(request)
            subprocess.run([
                str(python), "-P", "-m", "casmi.aligned.frozen_metric_keys",
                str(request), str(result), str(workers), rdkit.__version__, "--receipt", str(report),
                *(("--require-cached",) if require_cached else ()),
            ], env=env, check=True)
            out = pl.read_ipc(result)
            batch = json.loads(report.read_text())
        if out.schema != {"smiles": pl.String, "key": pl.String} or not out["smiles"].equals(want["smiles"]):
            raise ValueError("shared metric-key worker returned an unexpected table")
        hits, misses = batch["hits"], batch["misses"]
        if min(hits, misses) < 0 or hits + misses != want.height:
            raise ValueError("shared metric-key worker returned inconsistent cache counts")
        generation = batch["store_generation"]
        if receipt["store_generation"] not in (None, generation):
            raise ValueError("shared metric-key store generation changed during replay")
        receipt["store_generation"] = generation
        receipt["calls"] += 1
        receipt["hits"] += hits
        receipt["misses"] += misses
        receipt["wall_s"] += perf_counter() - started
        return out

    with patch.object(serve, "keyed", cached):
        yield receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("workers", type=int)
    parser.add_argument("rdkit_version")
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--require-cached", action="store_true")
    args = parser.parse_args()
    if args.rdkit_version != rdkit.__version__:
        raise ValueError(f"RDKit mismatch ({args.rdkit_version} frozen, {rdkit.__version__} cache)")

    from casmi.chem import MetricKeys
    from casmi.eval.candidates import metric_keys

    want = pl.read_ipc(args.request)["smiles"]
    if args.receipt is None:
        metric_keys(want.to_list(), args.workers, require_cached=args.require_cached).sort("smiles").write_ipc(args.result)
        return
    store = MetricKeys()
    before = store.generation()
    counts = {}
    keys = metric_keys(want.to_list(), args.workers, store=store.root, counts=counts,
                       require_cached=args.require_cached)
    generation = store.generation()
    if before is not None and generation != before:
        raise ValueError("shared metric-key store generation changed during lookup")
    keys.sort("smiles").write_ipc(args.result)
    args.receipt.write_text(json.dumps({"store_generation": generation, **counts}) + "\n")


if __name__ == "__main__":
    main()
