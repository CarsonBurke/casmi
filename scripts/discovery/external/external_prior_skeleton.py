"""Read heavy-atom certificates from both registered databases, extending only missing keys."""

from __future__ import annotations

import argparse
from time import perf_counter

import numpy as np
import polars as pl

from casmi import chem, usage
from casmi.compile_cache import grant
from casmi.structure.digests import DigestStore
from casmi.structure.graph import graph_cache
from scripts.discovery import external_prior as base


def certificates(smiles):
    store = DigestStore()
    store.check()
    with_graph = graph_cache().found(smiles).filter(pl.col("row") < len(store))
    rows = smiles.to_frame().join(with_graph, on="smiles", how="left", maintain_order="left", validate="m:1")[
        "row"
    ]
    result = np.zeros(len(rows), np.uint64)
    result[rows.is_not_null().to_numpy()] = store.skeleton[rows.drop_nulls().to_numpy()]
    missing = np.flatnonzero(result == 0)
    needed = smiles.gather(missing)
    extra = chem.Skeletons().held(needed)
    found = needed.to_frame().join(extra, on="smiles", how="left", maintain_order="left", validate="m:1")[
        "skeleton"
    ]
    result[missing] = found.fill_null(0).to_numpy()
    return result, missing[found.is_null().to_numpy()]


def fill(profile):
    base.verify()
    names = base.owners()["smiles"]
    stored, pending = certificates(names)
    selected = pending[::24] if profile else pending
    print(
        "Need",
        len(pending),
        "selected",
        len(selected),
        "invalid",
        int((stored == 0).sum() - len(pending)),
        usage.process(),
        flush=True,
    )
    start = perf_counter()
    if len(selected):
        cols = chem.Skeletons().values(names.gather(selected), workers=1 if profile else grant(), chunk=256)
        print(
            "Stored",
            len(cols),
            "unresolved",
            int((cols == 0).sum()),
            "elapsed",
            perf_counter() - start,
            usage.process(),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", action="store_true")
    with usage.Scope() as scope:
        fill(parser.parse_args().profile)
    print(scope.report())
