"""Verify the compact physical-grid route against the independently signed vote tape."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from casmi.compile_cache import grant
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import process
from casmi.v34 import physical_grid as grids
from scripts.v33 import issue_physical as issuer
from scripts.v33 import issue_physical_verify as verify

RECEIPT = "b35f36adcdb1962c768e3950420b917f24d5271dadffca4391751ed4beaee8b7"


def run():
    torch.set_num_threads(grant())
    root = verify.ROOT
    meta = json.loads(checked(root / "receipt.json", RECEIPT).read_bytes())
    checked(Path(issuer.__file__), meta["code"])
    checked(Path(verify.__file__), meta["issuer"])
    reader = issuer.PhysicalIssuer.load(checked(root / "conditional.json", meta["package"]))
    with np.load(checked(root / "signed.npz", meta["predictions"]), allow_pickle=False) as tape:
        scores = dict(tape)
    obs, g, off, ids, rows = verify.inputs()
    require(
        issuer.OBS == grids.OBS_CHANNELS and issuer.GLOBAL == grids.GLOBAL_CHANNELS, "wrong grid channels"
    )
    grid = grids.PhysicalGrid.from_pairs(ids, rows, off, obs, g)
    require(len(grid.rows) == meta["distinct"], "wrong distinct count")
    require(np.array_equal(grid.pair_offsets(ids, rows), off), "wrong deduplication offsets")
    t = time.perf_counter()
    prediction = reader.score_grid(grid, ids, rows)
    elapsed = time.perf_counter() - t
    check = verify.compare(scores, prediction)
    order = np.random.default_rng(36788).permutation(len(rows))
    backwards = reader.score_grid(grid, ids[order], rows[order, ::-1])
    reversed_check = verify.compare({k: -v[order] for k, v in scores.items()}, backwards)
    zero = reader.score_grid(grid, ids, np.repeat(rows[:, :1], 2, axis=1))
    require(all(np.count_nonzero(v) == 0 for v in zero.values()), "nonzero self comparison")
    print(
        "grid",
        verify.sha(Path(grids.__file__)),
        len(grid.rows),
        len(grid.obs),
        check,
        reversed_check,
        "exact self comparisons",
        len(ids),
        "seconds",
        elapsed,
        process(),
    )


if __name__ == "__main__":
    run()
