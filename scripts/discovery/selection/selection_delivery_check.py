"""Verify the released competition-only adapter on the actual search inventory."""

import json
from time import perf_counter

import numpy as np

from casmi import usage
from scripts.discovery import selection_delivery as source


def verify():
    from casmi.inverse import observed_search, selection_production
    from scripts.discovery import observed_search as raw

    grid = raw.catalogue()
    excluded = observed_search.exclusions([])
    started = perf_counter()
    table = selection_production.read(source.PRODUCTION, grid, excluded)
    density = table.dense()
    elapsed = perf_counter() - started
    require_total = float(table.counts[:, 0].astype(float) @ np.exp(density)) / (3 * table.totals[0])
    if abs(require_total - 1) > 1e-11:
        raise ValueError("production normalization drift")
    return dict(
        mount_s=elapsed,
        receipt=selection_production.RECEIPT,
        production=source.digest(selection_production.__file__),
        checker=source.digest(__file__),
        mass_error=abs(require_total - 1),
    )


if __name__ == "__main__":
    source.isolate()
    with usage.Scope() as scope:
        report = verify()
    report.update(usage=usage.process(), scope=scope.report())
    path = source.ROOT / "check.json"
    with path.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(source.digest(path), report)
