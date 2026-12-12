"""A fixed donor veto for an external-source diagnostic, independent of the evaluation draw.

No model should import this module. The only inference inputs from custody
are full-library Boolean bitmaps that do not depend on the sampled queries.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from casmi import usage
from scripts.discovery import panel_spectra
from scripts.discovery import prospective_capacity as capacity
from scripts.discovery import prospective_custody as custody
from scripts.discovery import prospective_export as issuer
from scripts.discovery import prospective_families as family
from scripts.discovery import prospective_judge as judge
from scripts.discovery.prospective_frame import require, sha

OUT = capacity.ROOT.with_name("discovery_prospective_c1_cover_20261212.npy")
META = panel_spectra.LIBRARY / "meta.parquet"
PREFIX = 2_184_776


def identities():
    require(sha(family.LIB) == custody.panel_allowlist.STRUCTURES_SHA, "wrong library structures")
    require(sha(custody.CORRECTED) == custody.PINS[custody.CORRECTED], "wrong metric keys")
    table = pl.read_parquet(family.LIB, columns=["mol_id", "key", "train_ik14s", "formula"]).sort("mol_id")
    keys = pl.read_parquet(custody.CORRECTED, columns=["mol_id", "key", "metric_key"]).sort("mol_id")
    require(
        np.array_equal(table["mol_id"].to_numpy(), np.arange(len(table)))
        and len(keys) == custody.N
        and keys["key"].equals(table["key"].head(custody.N))
        and np.array_equal(keys["mol_id"].to_numpy(), np.arange(custody.N)),
        "incompatible prefix",
    )
    return table, keys


def aliases(table, keys):
    links = pl.concat(
        [
            table.select("mol_id", alias="key"),
            table.select("mol_id", alias="train_ik14s").explode("alias", empty_as_null=False),
            keys.select("mol_id", alias="metric_key"),
        ],
        how="vertical_relaxed",
    ).drop_nulls()
    require(links["alias"].str.len_bytes().eq(14).all(), "unresolved alias")
    labels = links["alias"].cast(pl.Categorical).to_physical().to_numpy()
    return family.closure(len(table), [family.links(links["mol_id"].to_numpy(), labels)])


def transport_guard(label, candidates, formula, training):
    """Deny all potential GNPS/MB units before touching any experimental assignment."""
    blocked = label < 0
    blocked[candidates[~np.isin(formula[candidates], formula[training])]] = True
    return family.touches(label, blocked)


def guard():
    for path in (custody.H2, custody.PRETRAIN, custody.cohort.ROLES):
        require(sha(path) == custody.PINS[path], "wrong custody")
    table, corrected = identities()
    veto = np.load(custody.H2, allow_pickle=False)
    require(veto.dtype == bool and veto.shape == (len(table),), "bad protected membership")
    source = issuer.roles()
    a = custody.panel_inner_folds.Allocation()
    _, origin = custody.frame(rehash=False)
    external = origin[source["acquisition_index"]] >= 2
    available = np.unique(source["owner"][external])
    require(source["eligible"][available].all(), "ineligible source frame")
    neutral = table["formula"][: custody.N].str.replace(r"[+-]\d*$", "")
    require(not neutral.null_count(), "unresolved chemical formula")
    formula = neutral.cast(pl.Categorical).to_physical().to_numpy()
    veto[: custody.N] |= transport_guard(source["family"], available, formula, a.owners)
    veto[pl.read_parquet(custody.PRETRAIN, columns=["mol_id"])["mol_id"].to_numpy()] = True
    with np.load(custody.cohort.ROLES) as roles:
        veto[np.setdiff1d(roles["mol_id"], a.owners[a.fold != 0])] = True
    veto[: custody.N] |= source["historical"]
    veto |= capacity.history(table)
    closure = aliases(table, corrected)
    return family.touches(closure, veto)


def provenance(veto, scans=None):
    """A post-lock capacity check. No roster or identity-specific result enters a released veto."""
    owners, _ = judge.private(judge.PIN)
    require(sha(META) == panel_spectra.LIBRARY_META, "wrong library meta")
    subset = (
        pl.scan_parquet(META)
        .with_row_index("scan")
        .filter(
            pl.col("mol_id").is_in(owners["mol_id"].implode()), pl.col("high_res"), pl.col("adduct_id") >= 0
        )
        .select("scan", "mol_id", "lib")
        .collect()
        .join(owners.select("mol_id", "source"), on="mol_id", validate="m:1")
        .filter(pl.col("lib") != pl.col("source"))
    )
    available = subset.filter(~veto[subset["mol_id"].to_numpy()])
    external = available.filter(pl.col("scan") >= PREFIX)
    panels = dict(unrestricted=subset, permitted=available, external=external)
    if scans is not None:
        panels["after_screen"] = external.filter(~scans[external["scan"].to_numpy()])
    for name, values in panels.items():
        np_rows = values.filter(pl.col("source") == "enveda-np-examples")
        counts = values.group_by("source").agg(pl.col("mol_id").n_unique()).sort("source")
        by_lib = np_rows.group_by("lib").agg(pl.col("mol_id").n_unique()).sort("lib")
        print(name, len(values), dict(counts.iter_rows()), dict(by_lib.iter_rows()))


def run():
    veto = guard()
    from scripts.discovery import prospective_contacts as contacts

    require(veto[contacts.pool()["parent"]].all(), "incomplete control veto")
    with OUT.open("xb") as stream:
        np.save(stream, veto, allow_pickle=False)
    print("Cover", sha(OUT), int(veto.sum()), len(veto), OUT.stat().st_size, flush=True)
    provenance(veto)


if __name__ == "__main__":
    with usage.Scope() as scope:
        run()
    print(usage.process(), scope.report())
