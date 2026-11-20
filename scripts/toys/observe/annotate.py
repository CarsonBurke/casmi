"""Annotate (observe_parts cache) the corpus structures and the np-ex windows' DB rows."""

import time

import polars as pl

from casmi.studies import observe as ob
from casmi.usage import Scope, process

if __name__ == "__main__":
    D = "data/tmp/toys_20261119/observe/"
    with Scope() as scope:
        t0 = time.time()
        cs = pl.read_parquet("data/corpus/structures.parquet", columns=["smiles"])["smiles"]
        w = pl.read_parquet(D + "npex_windows.parquet", columns=["smiles"])["smiles"].drop_nulls()
        smi = pl.concat([cs, w]).unique().to_list()
        a = ob.annotate(smi, workers=6)
        print(len(smi), a.height, time.time() - t0)
    print(ob.annotation_cache_name(), scope.report(), process())
