"""Current-checkout worker for the frozen v7-fix issuer's shared key table."""

from __future__ import annotations

import argparse
import json
import os
import runpy
from functools import cache
from pathlib import Path

import numpy as np
import polars as pl
import rdkit

from casmi.aligned.frozen_issuer_keys import FROZEN_CHEM_SHA256, SCHEMA, source_sha
from casmi.chem import KEY, StructureValues
from casmi.compile_cache import grant


SOURCE_SHA256 = source_sha(Path(__file__))


@cache
def frozen_metric_key():
    path = Path(os.environ["CASMI_FROZEN_ISSUER_CHEM"])
    if source_sha(path) != FROZEN_CHEM_SHA256:
        raise ValueError("issuer key worker received a different chemistry source")
    return runpy.run_path(str(path))["metric_key"]


class FrozenIssuerKeys(StructureValues):
    """The pinned issuer key by original SMILES, including cached failures."""

    NAME = f"metric_keys_issuer_s14_{FROZEN_CHEM_SHA256[:16]}"
    DTYPE = KEY
    COLUMN = "key"

    @staticmethod
    def column(smiles: list[str]) -> np.ndarray:
        key = frozen_metric_key()
        return np.array([key(s) or "" for s in smiles], dtype=KEY)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("request", "result", "receipt"):
        parser.add_argument(name, type=Path)
    parser.add_argument("workers", type=int)
    parser.add_argument("rdkit_version")
    parser.add_argument("--require-cached", action="store_true")
    args = parser.parse_args()
    if args.rdkit_version != rdkit.__version__:
        raise ValueError(f"RDKit mismatch ({args.rdkit_version} frozen, {rdkit.__version__} cache)")
    frozen_metric_key()
    smiles = pl.read_ipc(args.request)["smiles"]
    store = FrozenIssuerKeys()
    before = store.generation()
    counts = {}
    workers = max(1, min(args.workers, 8, grant()))
    keys = store.values(smiles.to_list(), workers, counts=counts, require_cached=args.require_cached)
    generation = store.generation()
    if before is not None and generation != before:
        raise ValueError("issuer key store generation changed during lookup")
    pl.DataFrame({"smiles": smiles, "key": [key.decode("ascii") if key else None for key in keys]},
                 schema=SCHEMA).write_ipc(args.result)
    report = {"source_sha256": SOURCE_SHA256, "store_generation": generation, **counts}
    args.receipt.write_text(json.dumps(report) + "\n")


if __name__ == "__main__":
    main()
