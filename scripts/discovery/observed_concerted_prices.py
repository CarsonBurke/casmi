"""Freeze common-state and marginal prices on the same two raw policies."""

from __future__ import annotations

import argparse
import json

from casmi import usage
from scripts.discovery.observed_scalar_policy import Study
from scripts.discovery.refit_model_data import digest

TRAINED = ("bonds", "products")
PAIRS = (
    ("products", "scalar"),
    ("bonds", "scalar"),
    ("products", "bonds"),
    ("products", "products_erased"),
    ("bonds", "bonds_erased"),
    ("products_erased", "scalar"),
    ("bonds_erased", "scalar"),
    ("products_erased", "bonds_erased"),
)
STUDY = Study(
    name="concerted_fragmentation_issue",
    trained=TRAINED,
    readers=(
        ("bonds", "bonds"),
        ("products", "products"),
        ("bonds_erased", "bonds"),
        ("products_erased", "products"),
        ("scalar", "scalar"),
    ),
    pairs=PAIRS
    + tuple((name, b) for a in TRAINED for name in (a + "_scalar", "scalar_" + a) for b in ("scalar", a)),
    driver=__file__,
)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit")
    parser.add_argument("raw")
    args = parser.parse_args()
    with usage.Scope() as scope:
        _, proof = STUDY.prepare(args.fit, args.raw)
    report = dict(proof=proof, usage=usage.process(), scope=scope.report())
    path = STUDY.root / "prices.json"
    with path.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(digest(path), proof["coefficients"], report["scope"], report["usage"])
