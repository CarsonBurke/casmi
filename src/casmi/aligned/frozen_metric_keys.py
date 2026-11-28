"""Let an authenticated frozen writer replay use the current metric-key store.

Load this adapter by file path in the process that imported the frozen writer.
The cache worker runs under the current checkout. It never changes the frozen
source files or handles the frozen scorer's stereo-preserving issuance keys.
"""

from __future__ import annotations

import argparse
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import polars as pl
import rdkit


@contextmanager
def use_shared_metric_keys(serve, metric_key, *, python: Path, source: Path, cache_root: Path, scratch: Path):
    """Resolve the frozen metric-key calls in the current checkout, by original SMILES.

    The caller supplies the authenticated frozen module and metric-key function.
    `source` is the current checkout's src directory and `cache_root` is its
    shared data/cache directory, before the RDKit version component.
    """
    keyed = serve.keyed
    env = {
        **os.environ,
        "CASMI_SRC": str(source.resolve()),
        "PYTHONPATH": str(source.resolve()),
        "CASMI_CACHE_ROOT": str(cache_root.resolve()),
    }

    def cached(smiles, key, workers, chunk=512):
        if key is not metric_key:
            return keyed(smiles, key, workers, chunk)
        want = pl.DataFrame({"smiles": sorted(set(smiles))}, schema={"smiles": pl.String})
        if want.is_empty():
            return want.with_columns(key=pl.lit(None, pl.String))
        with TemporaryDirectory(prefix="metric-keys-", dir=scratch) as folder:
            request, result = (Path(folder) / name for name in ("request.arrow", "result.arrow"))
            want.write_ipc(request)
            subprocess.run([
                str(python), "-P", "-m", "casmi.aligned.frozen_metric_keys",
                str(request), str(result), str(workers), rdkit.__version__,
            ], env=env, check=True)
            out = pl.read_ipc(result)
        if out.schema != {"smiles": pl.String, "key": pl.String} or not out["smiles"].equals(want["smiles"]):
            raise ValueError("shared metric-key worker returned an unexpected table")
        return out

    with patch.object(serve, "keyed", cached):
        yield


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("workers", type=int)
    parser.add_argument("rdkit_version")
    args = parser.parse_args()
    if args.rdkit_version != rdkit.__version__:
        raise ValueError(f"RDKit mismatch ({args.rdkit_version} frozen, {rdkit.__version__} cache)")

    from casmi.eval.candidates import metric_keys

    want = pl.read_ipc(args.request)["smiles"]
    metric_keys(want.to_list(), args.workers).sort("smiles").write_ipc(args.result)


if __name__ == "__main__":
    main()
