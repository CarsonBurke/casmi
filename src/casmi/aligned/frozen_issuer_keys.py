"""By-path adapter for the frozen v7-fix final issuer's stereo-retaining key lookup."""

from __future__ import annotations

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


FROZEN_CHEM_SHA256 = "f8a53e4b1b4734155700e3a2fc301d6131af28c2d323a434b979981010da5d50"
FROZEN_CANDIDATES_SHA256 = "acfc3f5ac4917b8e6dab9c894c84fc29904bbd61fa9fd18cd4c3e03385efdcab"
SCHEMA = {"smiles": pl.String, "key": pl.String}


def source_sha(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


SOURCE_SHA256 = source_sha(Path(__file__))


@contextmanager
def use_shared_issuer_keys(candidates, *, python: Path, source: Path, cache_root: Path, scratch: Path,
                           require_cached: bool = False):
    """Replace only frozen candidates.metric_keys and yield a receipt over the calls.

    The caller imports candidates from the frozen issuer tree before loading this
    file by path. The child uses the current checkout's cache code with the
    authenticated issuer chemistry. The frozen top_answers and dedupe_tautomers
    keep their original shortlist, join, sorting, and selection.
    """
    candidates_path = Path(candidates.__file__).resolve()
    chem = candidates_path.parents[1] / "chem.py"
    if (source_sha(candidates_path) != FROZEN_CANDIDATES_SHA256
            or source_sha(chem) != FROZEN_CHEM_SHA256
            or Path(candidates.metric_key.__code__.co_filename).resolve() != chem):
        raise ValueError("issuer bridge requires the frozen v7-fix candidates and chemistry")
    source = source.resolve()
    env = {
        **os.environ,
        "CASMI_SRC": str(source),
        "PYTHONPATH": str(source),
        "CASMI_CACHE_ROOT": str(cache_root.resolve()),
        "CASMI_FROZEN_ISSUER_CHEM": str(chem),
    }
    worker = source / "casmi/aligned/frozen_issuer_cache.py"
    receipt = {"source_sha256": SOURCE_SHA256, "worker_source_sha256": source_sha(worker),
               "chem_sha256": FROZEN_CHEM_SHA256,
               "candidates_sha256": FROZEN_CANDIDATES_SHA256, "rdkit_version": rdkit.__version__,
               "store_generation": None, "calls": 0, "hits": 0, "misses": 0, "wall_s": 0.0}

    def metric_keys(smiles, workers):
        started = perf_counter()
        want = pl.DataFrame({"smiles": smiles}, schema={"smiles": pl.String}).unique().sort("smiles")
        if want.is_empty():
            return pl.DataFrame(schema=SCHEMA)
        if want["smiles"].null_count():
            raise ValueError("the frozen issuer requires non-null SMILES")
        with TemporaryDirectory(prefix="issuer-keys-", dir=scratch) as directory:
            request, result, report = (Path(directory) / name for name in ("request.arrow", "result.arrow", "receipt.json"))
            want.write_ipc(request)
            subprocess.run([
                str(python), "-P", "-m", "casmi.aligned.frozen_issuer_cache", str(request), str(result),
                str(report), str(workers), rdkit.__version__, *(("--require-cached",) if require_cached else ()),
            ], env=env, check=True)
            out = pl.read_ipc(result)
            batch = json.loads(report.read_text())
        if out.schema != SCHEMA or not out["smiles"].equals(want["smiles"]):
            raise ValueError("issuer key worker returned an unexpected table")
        if batch["source_sha256"] != receipt["worker_source_sha256"]:
            raise ValueError("issuer key worker source changed during replay")
        hits, misses, generation = batch["hits"], batch["misses"], batch["store_generation"]
        if min(hits, misses) < 0 or hits + misses != want.height or generation is None:
            raise ValueError("issuer key worker returned an invalid cache receipt")
        if receipt["store_generation"] not in (None, generation):
            raise ValueError("issuer key store generation changed during replay")
        receipt["store_generation"] = generation
        receipt["hits"] += hits
        receipt["misses"] += misses
        receipt["calls"] += 1
        receipt["wall_s"] += perf_counter() - started
        return out

    with patch.object(candidates, "metric_keys", metric_keys):
        yield receipt
