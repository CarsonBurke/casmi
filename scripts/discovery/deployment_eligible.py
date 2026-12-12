"""Price the authorized subset of 39544 under the extra pre-clipping veto."""

from __future__ import annotations

import json

import numpy as np
import polars as pl

from scripts.discovery import deployment_census as census
from scripts.discovery import external_prior as base
from scripts.discovery import nitrogen_coverage as nitrogen
from scripts.discovery.prospective_frame import require, sha

CAPACITY = "99fa32eefdb1e1da2a749d1104d2741607f0dc1a193cb6e5605341cfda9f4fb4"
INVENTORY = "37c4ae101d31baa67bcc456112e83eb9911195da57e4c130b80a6ec9f04082d0"
EXTENDED = None
SOURCES = {
    "enveda-180",
    "enveda-180_ext",
    "gnps",
    "gnps_ext",
    "hmdb-mona_ext",
    "masaryk",
    "massbank",
    "massbank_ext",
    "massspecgym_ext",
    "mona",
    "msdial",
    "pluskal_ms2",
    "riken",
    "spectraverse",
}
LICENSES = {"CC0-1.0", "CC-BY-4.0", "MIT", "CC-BY-SA-4.0", "CC-BY-NC-SA-4.0", "CC0", "CC-BY"}


def authority():
    record = census.cap.multiplex.file
    doc = json.loads(record(census.OUTPUT, CAPACITY).read_text())
    require(
        all(doc[k] is False for k in ("allow_training", "allow_evaluation", "allow_promotion"))
        and doc["role"] == "deployment_capacity"
        and doc["binding"]["control"] == census.CONTROL,
        "wrong initial review",
    )
    require(type(EXTENDED) is str and len(EXTENDED) == 64, "no additional recording guard")
    return doc


def guard():
    root = census.GUARD / "extended"
    record = census.cap.multiplex.file
    extra = json.loads(record(root / "receipt.json", EXTENDED).read_text())
    require(
        extra["binding"]["previous"] == census.CONTROL
        and extra["binding"]["both_modes"]
        and extra["binding"]["all_cross_owner_original_contacts"]
        and all(
            extra["binding"][k] is False for k in ("allow_training", "allow_evaluation", "allow_promotion")
        ),
        "incomplete custody review",
    )
    veto = np.load(record(root / "veto.npy", extra["veto"]), allow_pickle=False)
    require(
        veto.shape == (base.SIZE,) and veto.dtype == bool and veto[census.custody()].all(),
        "lost initial veto",
    )
    return veto


def source_check(rows):
    # The authoritative library release excludes proprietary and restricted
    # origins before deposition. Bind the original approval and allowed names.
    source = census.cap.multiplex
    require(
        set(rows["lib"].unique()) <= SOURCES
        and rows["high_res"].all()
        and rows["scan"].n_unique() == len(rows),
        "unapproved measured source",
    )
    path = source.file(source.ADDED, source.PINS[source.ADDED])
    extension = (
        pl.scan_parquet(path)
        .select(
            pl.col("store_row").cast(pl.UInt32).alias("scan"),
            "mol_id",
            "lib",
            "domain",
            "mode",
            "adduct",
            "license",
        )
        .collect()
    )
    added = rows.filter(pl.col("scan") >= base.ROW)
    tagged = added.join(
        extension, on=["scan", "mol_id", "lib", "domain", "mode", "adduct"], how="inner", validate="1:1"
    )
    require(len(added) == len(tagged) and set(tagged["license"].unique()) <= LICENSES, "licence mismatch")
    return dict(
        extended=source.PINS[source.ADDED],
        prefix=int(len(rows) - len(added)),
        issued_licenses=dict(tagged.group_by("license").len().sort("license").iter_rows()),
    )


def corrected():
    """Count the pre-neutral stages on actual source formulas, including charges."""
    record = census.cap.multiplex.file
    material = json.loads(record(nitrogen.OUT, INVENTORY).read_text())["census"]
    custody = json.loads(record(census.GUARD / "release/receipt.json", census.CONTROL).read_text())["counts"][
        "mandatory"
    ]
    base_total = material["b4"]["total"]
    fit = material["fit"]["total"]
    no_fit = {k: base_total[k] - fit[k] for k in ("owners", "no_n", "no_n_ge4o")}
    no_fit["scans"] = authority()["counts"]["nonfit"]["scans"]
    require(no_fit["owners"] == authority()["counts"]["nonfit"]["owners"], "FIT owner coverage changed")
    return dict(b4=base_total, nonfit=no_fit, custody=custody)


def restrict(frame, ngroup, veto):
    require(ngroup.shape == veto.shape and veto.dtype == bool, "different control axis")
    veto = census.cap.graph.touches(ngroup, veto)
    owner = frame["mol_id"].to_numpy()
    output = frame.filter(pl.Series(~veto[owner]))
    approved = output["mol_id"].to_numpy()
    require(len(approved) and not np.isin(ngroup[approved], ngroup[veto]).any(), "transitive control contact")
    return output


def stage():
    doc = authority()
    rows, table, keys, vectors, groups, report, binding = census.stage()
    require(
        report == doc["counts"] and binding == doc["binding"] and report["graphs_missing"] == 0,
        "changed proposed population",
    )
    selected = restrict(rows, groups, guard())
    source = source_check(selected)
    ids = selected["mol_id"].to_numpy()
    complete = census.cap.counts(ids, np.ones(base.SIZE, bool), keys, vectors)
    require(complete["owners"] == complete["keys"], "ambiguous approved owners")
    proof = dict(
        capacity=CAPACITY,
        control=census.CONTROL,
        raw_original=EXTENDED,
        census=sha(census.__file__),
        producer=sha(__file__),
        inventory=INVENTORY,
        sources=source,
        eligible=complete,
        components=len(np.unique(groups[ids])),
        roster=base.digest(np.column_stack((selected["scan"].to_numpy(), ids))),
    )
    return selected, table, keys, vectors, groups, proof
