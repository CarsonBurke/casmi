"""Project alternate-only carrier hypotheses for verified FIT route cells."""

from __future__ import annotations

import argparse
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from casmi.inverse import observed_search_lattice as lattice
from scripts.discovery import fit_routes
from scripts.discovery import observed_search as obs
from scripts.discovery import observed_search_crossfit_routes as control
from scripts.discovery import observed_search_features as features
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = control.cf.ROOT / "alternate"


def binding():
    return dict(
        schema="casmi.discovery.products.incremental.v1",
        control=control.binding(),
        issuer=data.digest(__file__),
        physics=data.digest(lattice.__file__),
        context=data.digest(features.__file__),
    )


def run(table, grid, context, rows, ix, result):
    r = table.routes
    where = np.zeros(len(table.rows), np.int32)
    where[rows] = np.arange(len(rows))
    owner = where[r.owner[ix]]
    require(np.array_equal(rows[owner], r.owner[ix]), "invalid projection range")
    cuts = np.r_[0, np.bincount(owner, minlength=len(rows)).cumsum()]

    def task(sl, batch):
        start = perf_counter()
        ids = table.rows[rows[sl]]
        n = np.diff(cuts[sl.start : sl.stop + 1])
        selected = slice(cuts[sl.start], cuts[sl.stop])
        p = np.diff(batch.peak_off[batch.owner_offsets])
        require(
            np.array_equal(table.owners[rows[sl]], batch.owners)
            and np.array_equal(features.context(batch), context[ids]),
            "different measured chemistry",
        )
        evidence, counters = lattice.project(batch, grid, owner[selected] - sl.start, r.group[ix[selected]])
        result[selected] = evidence
        return np.array(
            [
                len(ids),
                len(batch),
                len(batch.mz),
                len(evidence),
                int(p @ n),
                *counters,
                perf_counter() - start,
            ]
        )

    start = perf_counter()
    units = np.zeros(9)
    pending = deque()
    workers = grant()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (sl, batch) in enumerate(fit_routes.blocks(table.rows[rows])):
            pending.append(pool.submit(task, sl, batch))
            if len(pending) >= 3 * workers:
                units += pending.popleft().result()
            if i % 40 == 39:
                print(i + 1, int(units[3]), int(units[4]), round(perf_counter() - start, 3), flush=True)
        while pending:
            units += pending.popleft().result()
    require(units[0] == len(rows) and units[3] == len(ix), "incomplete measurement projection")
    stats = dict(
        zip(
            (
                "n",
                "scans",
                "peaks",
                "edges",
                "peak_root",
                "states",
                "peak_calls",
                "events",
                "parallel_seconds",
            ),
            units.tolist(),
            strict=True,
        )
    )
    stats["elapsed"] = perf_counter() - start
    return stats


def write(scope, source, prior):
    proof = binding()
    grid = obs.catalogue()
    table = fit_routes.load(source, grid)
    covered, _ = control.previous(table, prior, grid)
    public = control.columns()
    declared, _, ix = control.known(table, covered, public)
    rows = np.flatnonzero(~covered)
    print(len(table.rows), len(rows), len(declared), len(ix), usage.process(), flush=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "matrix"
        stage.mkdir()
        path = stage / "physical.npy"
        result = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(len(ix), lattice.WIDTH))
        stats = run(table, grid, public.context, rows, ix, result)
        result.flush()
        del result
        require(proof == binding(), "changed producer")
        doc = dict(
            binding=proof,
            input=source,
            previous=prior,
            axes=control.coordinates(table),
            included=data.sha(ix),
            sha256=data.digest(path),
            bytes=path.stat().st_size,
            stats=stats,
            usage=usage.process(),
            scope=scope.report(),
        )
        header = stage / "receipt.json"
        header.write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
        pin = data.digest(header)
        stage.rename(ROOT / pin)
        print(pin, stats, doc["usage"], doc["scope"], flush=True)


def load(pin):
    require(
        isinstance(pin, str) and len(pin) == 64 and all(c in "0123456789abcdef" for c in pin),
        "invalid physical response receipt",
    )
    root = ROOT / pin
    header = root / "receipt.json"
    require(
        root.resolve() == root.absolute() and not header.is_symlink() and data.digest(header) == pin,
        "wrong physical receipt",
    )
    doc = json.loads(header.read_bytes())
    require(doc["binding"] == binding(), "different physical code")
    path = root / "physical.npy"
    require(not path.is_symlink() and data.digest(path) == doc["sha256"], "changed response bytes")
    x = np.load(path, allow_pickle=False, mmap_mode="c")
    require(
        x.dtype == np.float32 and x.shape == (doc["stats"]["edges"], lattice.WIDTH),
        "incorrect response shape",
    )
    return x, doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("--previous")
    args = parser.parse_args()
    with usage.Scope() as job:
        write(job, args.input, args.previous)
