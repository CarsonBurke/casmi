"""Read existing cache addresses for all requested candidates in archive order."""

import numpy as np
import polars as pl

from casmi import usage
from casmi.structure.featurise import _rows, caches

from .v13_domain_data import ROOT, check, publish, query, sha

DATA = "6ed3137a37be3b7960f6730b08e7e92b4ce5e7843cbeca4f4981adf8539e688a"


def run():
    check(ROOT / "data.json", DATA)
    with usage.Scope() as scope:
        cache = caches(["fp", "molgraph"])
        gen = {k: c.generation() for k, c in cache.items()}
        pool = pl.scan_parquet(ROOT / "pool.parquet")
        qids = pool.select("qid").collect()["qid"]
        assert qids.is_sorted() and qids.unique().equals(query()["qid"])
        rows = np.empty((2, len(qids)), dtype=np.int64)
        for start in range(0, len(qids), 380000):
            names = pool.slice(start, 380000).select("smiles").collect()["smiles"]
            lookup = names.unique()
            for i, c in enumerate(cache.values()):
                rows[i, start : start + len(names)] = _rows(names, c.found(lookup), missing_ok=False)
            print(start, flush=True)
        assert gen == {k: c.generation() for k, c in cache.items()}
        path = ROOT / "addresses.npy"
        np.save(path, rows)
    publish(ROOT / "map.json", scope, code=sha(__file__), generation=gen, addresses=sha(path), data=DATA)


if __name__ == "__main__":
    run()
