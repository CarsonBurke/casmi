"""Projected B4 capacity. No assignment access or release of intermediate owner masks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from scripts.discovery import fit_projection as fit
from scripts.discovery import nitrogen_coverage as report
from scripts.discovery import prospective_families as groups
from scripts.discovery import prospective_policy_cover as policy
from scripts.discovery import prospective_public_controls as controls
from scripts.discovery.prospective_frame import require, sha
from scripts.discovery.prospective_public_controls import BASE, N, custody, relation

OUTPUT = Path("data/tmp/discovery_prospective_b4_guard_20261212")
OPAQUE = "9acac67a126bd932b38c13783831b4ae4a16eec5a790d9d76bf94ceb8b5e8a95"


def provenance():
    return dict(
        **controls.provenance(),
        producer=sha(__file__),
        fit=fit.PAIRS_SHA,
        opaque=OPAQUE,
        fit_reader=sha(fit.__file__),
        report=sha(report.__file__),
    )


def aggregate():
    b = pl.read_parquet(relation.B4 / "scan_meta.parquet", columns=["mol_id", "scan_id"])
    ids = b["mol_id"].to_numpy()
    axis = b["scan_id"].to_numpy()
    meta = pl.read_parquet(BASE.LIB / "meta.parquet", columns=["mol_id"])["mol_id"].to_numpy()
    require(
        len(ids) == len(np.unique(axis)) == 1547387
        and len(np.unique(ids)) == 242552
        and np.array_equal(meta[axis], ids),
        "wrong B4 physical axis",
    )
    raw = pl.read_parquet(BASE.panel_spectra.STRUCTURES, columns=["mol_id", "formula"]).sort("mol_id")
    values, ix = np.unique(raw["formula"].to_numpy(), return_inverse=True)
    n, o = np.array([report.no_formula(f) for f in values]).T
    free = n[ix] == 0
    rich = free & (o[ix] >= 4)
    return lambda denied: report.metrics(ids, free, rich, ~denied[ids])


def ancestry(public, canonical, cert):
    """A historical drawing is a denied virtual vertex, including its aliases."""
    ids = relation.static(public, canonical, cert, pl.Series([""] * len(public)))
    return ids[:N], np.isin(ids[:N], ids[N:])


def stages():
    table, canonical, cert = controls.public()
    labels, historical = ancestry(table, canonical, cert)
    require(sha(policy.INFERENCE) == OPAQUE, "changed role-only union")
    broad = np.load(BASE.COVER, allow_pickle=False)
    prev = np.load(policy.INFERENCE, allow_pickle=False)
    deny = np.load(custody.H2, allow_pickle=False)
    require(
        deny.shape == prev.shape == (N,)
        and deny.dtype == prev.dtype == broad.dtype == bool
        and broad.shape == (custody.N,)
        and prev[deny].all()
        and prev[: custody.N][broad].all(),
        "incomplete public veto",
    )
    deny[: custody.N] |= broad
    deny |= historical
    deny[np.load(custody.HISTORICAL, allow_pickle=False)] = True
    deny[np.unique(fit.fit_rows()[:, 1])] = True
    pre = pl.read_parquet(custody.PRETRAIN, columns=["mol_id"])["mol_id"].to_numpy()
    require(prev[pre].all(), "pretraining missing from veto")
    audit = aggregate()
    out = {
        "b4": audit(np.zeros(N, bool)),
        "without_role_or_pretraining_union": audit(groups.touches(labels, deny)),
    }
    # The intermediate counts have no authority. Neither partial Boolean leaves the issuer.
    deny[pre] = True
    out["before_nonfit_union"] = audit(groups.touches(labels, deny))
    final = groups.touches(labels, deny | prev)
    out["chemistry"] = audit(final)
    require(final[prev | deny].all(), "open contact")
    return labels, final, out


def run(scope):
    OUTPUT.mkdir(exist_ok=True)
    target = OUTPUT / "chemistry.json"
    require(not target.exists(), "already measured")
    before = provenance()
    _, _, summary = stages()
    require(provenance() == before, "changed chemistry")
    receipt = dict(binding=before, counts=summary, process=usage.process(), scope=scope.report())
    with target.open("x") as f:
        json.dump(receipt, f, indent=2, allow_nan=False)
    print(sha(target), summary, receipt["process"], receipt["scope"])


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
