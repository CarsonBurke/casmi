"""Profile the exact fit path on 1/32 of the fit roster. No evaluation data."""

import json
from time import process_time

import numpy as np
import polars as pl

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import natural_incidence as ni
from scripts.discovery.natural_incidence_fit import CENSUS, fit_scope, physical


def main():
    scope = usage.Scope()
    plan = json.loads(checked(ni.ROOT / "census.json", CENSUS).read_bytes())
    table = pl.read_parquet(checked(ni.ROOT / "eligible.parquet", plan["eligibility"]["sha256"]))
    sample = table.filter(~pl.col("ambiguous")).gather_every(32)
    data, _ = physical(sample, plan["meta"])
    db = ni.catalogue()
    mass, formula, _, _ = db
    neutral, sign = ni.measured_masses(data.pmz, data.adducts)
    sigma = np.maximum(neutral * 5e-6, 0.005 / 3)
    count = np.searchsorted(mass, neutral + 3 * sigma) - np.searchsorted(mass, neutral - 3 * sigma)
    print(
        "projection",
        usage.process(),
        "scans",
        len(data.rows),
        "formula_max",
        formula.max(0),
        "counts",
        count.sum(),
        np.quantile(count, [0, 0.1, 0.5, 0.9, 0.99, 1]),
        flush=True,
    )
    start = process_time()
    x = ni.transform(db, data)
    print("transform", process_time() - start, flush=True)
    start = process_time()
    for s in ni.SCOPES:
        fit_scope(x, sample, s)
    print("fits", process_time() - start, usage.process(), scope.report(), flush=True)


if __name__ == "__main__":
    main()
