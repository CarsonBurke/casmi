"""Issue only missing FIT carrier branches. Splice the authenticated first wave by owner."""

from __future__ import annotations

import hashlib
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import fit_routes as routes
from scripts.discovery import fit_routes_issue as source
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

WAVE = "4ac4cf7837abb3315c55b96775f9b5ba0dbedb53ae631424a718f505512a5d1e"


def weave(shape, keep, prior, live):
    """Recover raw order with two flat contiguous gathers, including unequal row widths."""
    counts = np.empty(shape, np.int32)
    counts[keep] = prior["counts"]
    counts[~keep] = live["counts"]
    output = dict(counts=counts)
    selected = np.repeat(keep, counts)
    for name, dt in routes.FIELDS.items():
        if name != "counts":
            values = np.empty(len(selected), dt)
            values[selected] = prior[name]
            values[~selected] = live[name]
            output[name] = values
    return output


def compute(keep, prior, batch, grid, banned):
    r = routes.search.enumerate_routes(batch, grid, banned)
    additional = {
        name: np.diff(r.offsets) if name == "counts" else getattr(r, name) for name in routes.FIELDS
    }
    columns = weave(len(keep), keep, prior, additional)
    visible = routes.restore(columns, grid, banned)
    return (
        columns,
        np.bincount(visible.owner, weights=visible.visible, minlength=len(keep)),
        int(visible.visible[visible.declared].sum()),
    )


def expand(old, grid):
    include = np.zeros(routes.N, bool)
    include[old.rows] = True
    missing = np.nonzero(~include)[0].astype(np.int32)
    batch = source.profile(missing)
    require(
        len(missing) + len(old.rows) == routes.N and len(batch.precursor_mz) == 424020 - 12277,
        "mixed additional role",
    )
    first = old.routes.offsets
    width = min(3, grant())
    with ThreadPoolExecutor(width) as workers:
        pending = deque()
        i = j = 0
        for start in range(0, routes.N, 128):
            keep = include[start : start + 128]
            stop = i + int(keep.sum())
            extra = j + len(keep) - (stop - i)
            require(extra > j, "empty new assignment")
            old_slots = slice(first[i], first[stop])
            prior = {
                name: np.diff(first[i : stop + 1])
                if name == "counts"
                else getattr(old.routes, name)[old_slots]
                for name in routes.FIELDS
            }
            pending.append(
                workers.submit(compute, keep, prior, source.take(batch, j, extra), grid, old.banned)
            )
            i, j = stop, extra
            if len(pending) >= 2 * width:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()
    require(i == len(old.rows) and j == len(missing), "incomplete assignment")


def publish(scope):
    start = perf_counter()
    proof = routes.binding()
    grid = routes.observed_search.catalogue()
    old = routes.load(WAVE, grid)
    coverage = np.zeros(len(grid.mass), np.int32)
    widths = []
    n = 0
    declared = 0
    with TemporaryDirectory(dir=routes.ROOT) as tmp:
        stage = Path(tmp) / "routes"
        stage.mkdir()
        with ExitStack() as files:
            output = {k: files.enter_context((stage / k).open("xb")) for k in routes.FIELDS}
            digests = {k: hashlib.sha256() for k in routes.FIELDS}
            for i, (part, total, d) in enumerate(expand(old, grid)):
                for k, x in part.items():
                    output[k].write(x)
                    digests[k].update(x)
                np.add.at(coverage, part["group"], 1)
                widths.append(total)
                declared += d
                n += len(part["group"])
                if i % 100 == 0:
                    print(i, n, perf_counter() - start, flush=True)
        width = np.concatenate(widths)
        require(
            len(width) == routes.N and (width > 0).all() and proof == routes.binding(),
            "incomplete assignment",
        )
        stats = dict(
            positions=int(width.sum()),
            declared=declared,
            unique=int(grid.reps[coverage > 0].sum()),
            groups=int((coverage > 0).sum()),
            largest=int(coverage.max()),
            quantiles=np.quantile(width, [0, 0.1, 0.5, 0.9, 0.99, 1]).tolist(),
            scan_count=424020,
            empty=int((width == 0).sum()),
        )
        doc = dict(
            binding=proof,
            extension=data.digest(__file__),
            profile=WAVE,
            size=routes.N,
            edges=n,
            ordinals=data.sha(routes.select(routes.N)),
            stats=stats,
            files={k: v.hexdigest() for k, v in digests.items()},
            seconds=perf_counter() - start,
            usage=usage.process(),
            scope=scope.report(),
        )
        receipt = stage / "receipt.json"
        receipt.write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
        pin = data.digest(receipt)
        stage.rename(routes.ROOT / pin)
        print("released", pin, n, stats, doc["seconds"])


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish(scope)
    print(usage.process(), scope.report())
