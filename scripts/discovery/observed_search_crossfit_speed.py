"""Measured exact-kernel comparison at fixed physical exposures."""

from __future__ import annotations

import json
from time import perf_counter

import numpy as np

from casmi import usage
from scripts.discovery import fit_routes
from scripts.discovery import observed_search as obs
from scripts.discovery import observed_search_crossfit_fused as fast
from scripts.discovery import observed_search_crossfit_project as projection
from scripts.discovery import observed_search_crossfit_routes as control
from scripts.discovery import observed_search_crossfit_values as compact
from scripts.discovery.refit_model_data import digest, require

SAMPLE = "7d39442beeb9de44723093e4e6aa7707956f5083861aa50b1b5cca4301f02d81"
PRICES = "f78996edc8fadbb33fa695cb6f938e6854c3740e5f1905dac35e501d8a4507b8"


def profile(scope):
    grid = obs.catalogue()
    physical, doc = projection.load(SAMPLE)
    table = fit_routes.load(doc["input"], grid)
    price = compact.load_values(PRICES, table.sha256, len(table.routes.owner))
    require(np.array_equal(price, control.load(table, PRICES)), "standalone loader differs")
    n = 128
    idx = np.flatnonzero(~table.routes.declared)
    owner = table.routes.owner[idx]
    group = table.routes.group[idx]
    statistics = np.zeros((2, 5), np.float64)
    diff = 0.0
    seen = 0
    for j, (sl, batch) in enumerate(fit_routes.blocks(table.rows[:n])):
        ix = slice(*np.searchsorted(owner, [sl.start, sl.stop]))
        seen += ix.stop - ix.start
        for k in (j % 2, 1 - j % 2):
            fn = (fast.base.project, fast.project)[k]
            t = perf_counter()
            evidence, counters = fn(batch, grid, owner[ix] - sl.start, group[ix])
            statistics[k] += np.array([perf_counter() - t, len(evidence), *counters])
            x = evidence.astype(np.float32)
            diff = max(diff, np.abs(x - physical[ix]).max(initial=0))
            if not np.array_equal(x, physical[ix]):
                err = np.abs(x - physical[ix])
                a, b = np.unravel_index(np.argmax(err), err.shape)
                print(
                    "different",
                    k,
                    ix,
                    a,
                    b,
                    "row",
                    ix.start + a,
                    "owner",
                    owner[ix][a],
                    "n",
                    np.count_nonzero(err),
                    "max",
                    err.max(),
                )
                print(x[a], physical[ix][a])
                if k == 0:
                    raise ValueError("original reference changed")
                print("channels", np.max(err, axis=0), "branches", table.routes.channels[idx[ix]][a])
                require(False, "different implementation")
    require(seen == int((owner < n).sum()), "incomplete profile")
    report = dict(
        input=SAMPLE,
        n=n,
        edges=int(seen),
        stats=statistics.tolist(),
        worst=float(diff),
        speed=float(statistics[0, 0] / statistics[1, 0]),
        implementation=digest(fast.__file__),
        issuer=digest(__file__),
        usage=usage.process(),
        scope=scope.report(),
    )
    path = control.cf.ROOT / ("speed-" + report["implementation"][:8] + ".json")
    with path.open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
    print(digest(path), report)


if __name__ == "__main__":
    with usage.Scope() as job:
        profile(job)
