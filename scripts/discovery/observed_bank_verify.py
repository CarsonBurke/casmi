"""Verify on-the-fly observations against the signed tape, before scoring or grading."""

import hashlib
import json
from pathlib import Path

import numpy as np

from casmi import usage
from scripts.discovery import (
    inverse_live,
    observed_bank_release,
)
from scripts.discovery import (
    observed_bank as bank,
)
from scripts.discovery import (
    observed_search as search,
)
from scripts.discovery.observed_bank_codec import require
from scripts.discovery.refit_catalogue_build import Projection

PROOFS = {
    "history": (
        "3ca1f9a7650adac7c2c380bac85f925109bd1294b58ac05fbd026f04a10268f5",
        "694f2a398253390058d0d0af44fda8d1c808a4481f0981b9afe8b5dce148fb76",
    ),
    "test": (
        "cc9de80c4bc9669809bc78fcf26cdaf419cd21133ef37f9c58a91c882f4bbc1a",
        "8b3b07ac5adca3b698639982a37100b77ef385cb2c4b83e8d18979f324b1ed88",
    ),
}


def check(role, source, grid):
    pin, sid_pin = PROOFS[role]
    truth_free = search.load(role, pin)
    raw = search.from_parquet(
        search.DATA[role][0],
        grid=grid,
        banned=search.removed(role),
        vocab=inverse_live.adducts(Path("data/corpus/spectra_store/adducts.txt")),
    )
    x, y = truth_free.arrays(), raw.arrays()
    require(x.keys() == y.keys(), "different columns")
    for k in x:
        require(x[k].dtype == y[k].dtype and np.array_equal(x[k], y[k], equal_nan=False), f"changed {k}")
    table = bank.from_search(raw, grid, pin=observed_bank_release.SHA)
    require(hashlib.sha256(table.sid).hexdigest() == sid_pin, "different catalogue")
    for k in (1, 3, 5):
        first = k * len(table.sid) // 6
        take = slice(first, first + 1024)
        expected = source.project(table.sid[take].astype(np.int64), verify=True)
        require(np.array_equal(expected, table.bits[take]), "changed features")
    edges = np.arange(0, bank.ROWS + bank.TILE, bank.TILE)
    touched = np.flatnonzero(np.diff(np.searchsorted(table.bits.row, edges)))
    start, stop = table.bits.index.off[touched], table.bits.index.off[touched + 1]
    gaps = start - np.r_[0, stop[:-1]]
    chosen = int((stop - start).sum())
    sequential = int(stop[-1] - gaps[gaps > 32 * 2**20].sum())
    return dict(columns=len(x), rows=len(table.sid), direct=chosen, sequential=sequential, verified=3072)


if __name__ == "__main__":
    with usage.Scope() as scope:
        projection = Projection(profile=True)
        catalogue = search.catalogue()
        for name in PROOFS:
            print(name, json.dumps(check(name, projection, catalogue)), flush=True)
    print(scope.report(), usage.process())
