"""Publish a portable, globally masked density table with no per-structure fields."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from casmi.e2s.isomers import COCONUT, LITERATURE, LOTUS
from casmi.inverse import selection_density as density
from scripts.discovery import selection_prior as market
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_selection_admit_20261212")
TABLE = ROOT / "table"
TOTALS = (90445889, 3761895, 458377)


@njit(cache=True, nogil=True)
def _measure(off, reps, flags, denied):
    out = np.zeros((len(reps), 3), np.uint32)
    i = 0
    for g in range(len(reps)):
        n = p = t = 0
        for j in range(off[g], off[g] + reps[g]):
            while i < len(denied) and denied[i] < j:
                i += 1
            if i < len(denied) and denied[i] == j:
                continue
            n += 1
            p += int(flags[j] & LITERATURE != 0)
            t += int(flags[j] & (COCONUT | LOTUS) != 0)
        out[g, 0], out[g, 1], out[g, 2] = n, p, t
    return out


def measure(grid, flags, denied):
    require(
        grid.off.shape == (len(grid.reps) + 1,)
        and grid.off[0] == 0
        and grid.off[-1] == len(flags)
        and (grid.reps > 0).all()
        and (grid.reps <= np.diff(grid.off)).all()
        and flags.dtype == np.uint8
        and flags.ndim == 1
        and denied.ndim == 1
        and all(a.dtype.kind == "i" for a in (grid.off, grid.reps, denied))
        and (denied >= 0).all()
        and (denied < len(flags)).all()
        and (np.diff(denied) > 0).all(),
        "invalid physical census",
    )
    return density.Density(_measure(grid.off, grid.reps, flags, denied), density.axis_digest(grid))


def binding():
    return dict(
        schema="casmi.public.density.v1",
        source=digest(__file__),
        implementation=digest(density.__file__),
        inventory=market.observed_search.PINS,
        flags=market.lookup.provenance(True)["flags"],
        public_mask=market.lookup.MASK_HASH,
        totals=list(TOTALS),
        allow_promotion=False,
    )


def issue(scope):
    proof = binding()
    grid = market.observed_search.catalogue()
    denied = market.observed_search.exclusions("history")
    path = market.lookup.ISO / "flags.npy"
    require(
        digest(path) == proof["flags"] and np.isin(market.lookup.mask_rows()[0], denied).all(),
        "different public releases",
    )
    flags = np.load(path, allow_pickle=False, mmap_mode="r")
    start = perf_counter()
    table = measure(grid, flags, denied)
    require(tuple(table.totals) == TOTALS, "wrong visible exposure")
    ready = perf_counter()
    values = table.dense()
    require(
        np.isfinite(values).all()
        and np.isclose(table.counts[:, 0].astype(float) @ np.exp(values), TOTALS[0] * 3, rtol=1e-11, atol=0),
        "population normalization failed",
    )
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "table"
        stage.mkdir()
        out = stage / "density.npz"
        table.save(out)
        pin = digest(out)
        saved = perf_counter()
        received = density.load(out, pin, grid)
        require(
            np.array_equal(received.counts, table.counts) and np.array_equal(received.dense(), values),
            "changed portable counts",
        )
        result = dict(
            binding=proof,
            axis=table.axis,
            sha=pin,
            bytes=out.stat().st_size,
            totals=table.totals.tolist(),
            positive=int((values > 0).sum()),
            hash=sha(values),
            count_s=ready - start,
            pack_s=saved - ready,
            load_s=perf_counter() - saved,
            usage=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        require(not TABLE.exists(), "already issued")
        stage.rename(TABLE)
    print(digest(TABLE / "receipt.json"), {k: v for k, v in result.items() if k != "binding"})


def load(pin):
    path = TABLE / "receipt.json"
    require(path.absolute() == path.resolve() and digest(path) == pin, "wrong density release")
    doc = json.loads(path.read_bytes())
    require(doc["binding"] == binding(), "different density implementation")
    grid = market.observed_search.catalogue()
    table = density.load(TABLE / "density.npz", doc["sha"], grid)
    require(
        table.totals.tolist() == doc["totals"] and sha(table.dense()) == doc["hash"],
        "different public summary",
    )
    return table


if __name__ == "__main__":
    with usage.Scope() as scope:
        issue(scope)
