"""Reapply the independent, complete historical recipe on production-only visible addresses."""

from __future__ import annotations

import csv
import json
import sys

import numpy as np

from casmi import usage
from casmi.inverse import selection_density, selection_production
from scripts.discovery import (
    observed_bank,
    observed_bundle,
    observed_early_issue,
    observed_early_rank,
    observed_early_release,
    observed_early_table,
    observed_geometry_isolated,
    observed_issue,
    observed_issue_release,
    observed_product_inputs,
    observed_search,
    observed_search_release,
    observed_upgrade_stage,
)
from scripts.discovery import observed_product_mount as mounted
from scripts.discovery.refit_model_data import digest, require


def prior(key):
    """Read exactly the two query-independent public and query-dependent visible tapes."""
    sweep = observed_early_issue
    signature = observed_early_release.SWEEP
    require(digest(sweep.ROOT / "receipt.json") == signature, "unverified public prices")
    doc = json.loads((sweep.ROOT / "receipt.json").read_bytes())
    require(doc["binding"]["raw"]["test"] == list(observed_issue_release.PINS["test"]), "wrong release")
    path = sweep.ROOT / (key + ".npy")
    field = doc["files"][key]
    require(key in ("test", "public") and digest(path) == field["sha256"], "different public inputs")
    prices = np.load(path, allow_pickle=False, mmap_mode="r")
    require(prices.shape == (field["length"],) and prices.dtype == np.float32, "wrong tape type")
    return prices


def gate(doc, supplied):
    bank = observed_bank.open_bank("test", observed_issue_release.PINS["test"][0])
    layout = observed_issue.Layout(bank)
    prices = np.load(observed_product_inputs.file(doc, "native.npy"), mmap_mode="r", allow_pickle=False)
    require(
        np.array_equal(bank.ids, supplied["ids"])
        and prices.shape == (1, 53_840_157)
        and prices.dtype == np.float32
        and np.isfinite(prices).all(),
        "wrong measured bank",
    )
    root = observed_geometry_isolated.CATALOGUE / "identity"
    pin = observed_early_issue.PINS["identity"]
    certs = observed_bundle.Certificates(root, pin)
    adjustment = observed_search_release.adjustments("test", bank.search.routes)["products"]
    coeff = float(observed_early_table.load_weights()[0])
    arrays, audit = observed_early_rank.order(
        bank,
        layout,
        prices,
        prior("test"),
        prior("public"),
        coeff,
        certs,
        certs.resolve,
        arms=("products",),
        adjustment={"products": adjustment},
    )
    for k in ("positions", "groups", "sid", "native"):
        require(np.array_equal(arrays[k][0], supplied[k]), "different physical gate " + k)
    gap = max(float(np.max(np.abs(arrays[k][0] - supplied[k]))) for k in ("scores", "gate"))
    require(gap <= 1e-6, "different unadjusted energy")
    grid = observed_search.catalogue()
    dense = selection_production.read(observed_upgrade_stage.DENSITY, grid, bank.search.banned).dense()
    correction = selection_density.project(dense, arrays["groups"][0])
    base = arrays["scores"][0] + correction
    require(np.array_equal(base, supplied["base"]), "different deployment-only prior")
    energy = base + supplied["absolute"]
    require(np.array_equal(energy, supplied["prices"]), "different restored prices")
    slot = np.argsort(-np.where(arrays["sid"][0] >= 0, energy, -np.inf), kind="stable", axis=-1)[:, :25]
    chosen = np.take_along_axis(arrays["sid"][0], slot, axis=-1)
    lines = observed_bundle.read_smiles(root, chosen, pin)
    mapping = dict(zip(bank.ids, lines.tolist(), strict=True))
    with (mounted.RAW / "sample_submission.csv").open() as f:
        wanted = [s["molecule_id"] for s in csv.DictReader(f)]
    with observed_product_inputs.file(doc, "submission.csv").open() as f:
        rows = list(csv.DictReader(f))
    require(
        len(rows) == 400
        and wanted == [s["molecule_id"] for s in rows]
        and all(s["smiles"].split(";") == mapping[s["molecule_id"]] for s in rows),
        "submission changed",
    )
    return dict(
        slots=prices.shape[1],
        measurements=len(bank.ids),
        gate=arrays["sid"][0].size,
        strings=chosen.size,
        unadjusted_gap=gap,
        coefficient=coeff,
        audit=audit,
    )


def run(pin, scope):
    path = mounted.ROOT / "gate.json"
    require(not path.exists(), "existing publication")
    doc = observed_product_inputs.receipt(pin)
    measured = gate(doc, observed_product_inputs.arrays(doc, "prices.npz"))
    doc = dict(
        producer=digest(__file__), source=pin, measured=measured, usage=usage.process(), scope=scope.report()
    )
    with path.open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)
    print(digest(path), measured, doc["usage"], doc["scope"])


if __name__ == "__main__":
    with usage.Scope() as resources:
        run(sys.argv[1], resources)
