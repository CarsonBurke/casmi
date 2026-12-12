"""Cache rows of every structure a crossfit list or fit bag can hold: catalogue store rows, extension rows and corpus
molecules (library rows and positives), in the count-fingerprint cache and the graph-record cache.

    uv run python -m casmi.models.inverse.bag.rows fp|graph
"""

from __future__ import annotations

import sys
import time

import numpy as np
import polars as pl

from casmi.pipeline.crossfit import ROOT
from casmi.pipeline.crossfit.catalogue import DIR as CATALOGUE
from casmi.pipeline.crossfit.catalogue import STORE

DIR = ROOT / "data/tmp/inverse_base"
CHUNK = 1 << 21


def _cache(kind: str):
    if kind == "fp":
        from casmi.models.inverse.fingerprint import fp_cache

        return fp_cache()
    from casmi.core.molgraph import graph_cache

    return graph_cache()


def _lookup(cache, smiles: pl.Series) -> np.ndarray:
    found = cache.found(smiles)
    rows = smiles.to_frame("smiles").join(found, on="smiles", how="left", maintain_order="left")["row"]
    out = rows.fill_null(-1).to_numpy().astype(np.int64)
    if (out < 0).any():
        miss = np.flatnonzero(out < 0)
        out[miss] = cache.rows(smiles.gather(miss))
    return out


def build(kind: str) -> dict:
    from casmi.core.structure.graph import HeapStrings

    cache = _cache(kind)
    heap = HeapStrings(np.load(STORE / "smiles_heap.npy", mmap_mode="r"), np.load(STORE / "smiles_off.npy", mmap_mode="r"))
    n = len(heap)
    store = np.empty(n, np.int64)
    start = time.time()
    for lo in range(0, n, CHUNK):
        hi = min(lo + CHUNK, n)
        store[lo:hi] = _lookup(cache, heap.series(lo, hi))
        print(kind, hi, n, f"{time.time() - start:.0f}s", flush=True)
    ext = _lookup(cache, pl.read_parquet(CATALOGUE / "ext.parquet")["smiles"])
    corpus = pl.read_parquet(ROOT / "data/corpus/structures.parquet").sort("mol_id")
    assert corpus["mol_id"].to_numpy().tolist() == list(range(corpus.height))
    mol = _lookup(cache, corpus["smiles"])
    DIR.mkdir(parents=True, exist_ok=True)
    np.savez(DIR / f"rows_{kind}.npz", store=store, ext=ext, mol=mol, generation=str(cache.generation()), cache=str(cache.root))
    return {"kind": kind, "store": n, "ext": len(ext), "mol": len(mol), "seconds": time.time() - start}


if __name__ == "__main__":
    print(build(sys.argv[1]))
