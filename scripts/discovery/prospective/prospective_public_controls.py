"""Public identities and prior exposed challenges, independent of any later allocation."""

from __future__ import annotations

import numpy as np
import polars as pl

from scripts.discovery import external_prior_family as relation
from scripts.discovery import prospective_c1_cover as cover
from scripts.discovery import prospective_capacity as capacity
from scripts.discovery import prospective_custody as custody
from scripts.discovery import prospective_history_contact as historical
from scripts.discovery.prospective_frame import require, sha
from scripts.v33 import masked_policy

BASE = relation.base
N = BASE.SIZE
DENY = {"allow_training": False, "allow_evaluation": False, "allow_promotion": False}


def provenance():
    return dict(
        **DENY,
        sources=relation.sources(),
        corrected=custody.PINS[custody.CORRECTED],
        history=capacity.HISTORICAL_SHA,
        roster=masked_policy.PANEL,
        helpers={
            m.__name__: sha(m.__file__)
            for m in (historical, cover, capacity, custody, masked_policy, relation.chem)
        },
        control=sha(__file__),
    )


def public():
    """Extend the public table with all historical identities, including physical aliases."""
    relation.verify()
    require(sha(capacity.HISTORICAL) == capacity.HISTORICAL_SHA, "changed history")
    table = BASE.owners()
    _, corrected = cover.identities()
    old = masked_policy.population(custody.DATA)
    ledger = pl.read_parquet(capacity.HISTORICAL, columns=["uid", "truth_key", "key", "truth_ik14"])
    require(old.select(ledger.columns).sort("uid").equals(ledger.sort("uid")), "changed exposed axis")
    virtual = old.select(
        key="truth_key",
        train_ik14s=pl.concat_list("key", "truth_ik14"),
        smiles="smiles",
    ).with_row_index("mol_id", offset=N)
    expanded = pl.concat([table.select(virtual.columns), virtual], how="vertical_relaxed")
    canonical = relation.chem._held_keys(table["smiles"])
    require((canonical != b"").all(), "missing public metric")
    canonical = np.r_[canonical, masked_policy.as_keys(old["truth_key"])]
    legacy = corrected.select("mol_id", other="metric_key")
    expanded = expanded.join(legacy, on="mol_id", how="left", maintain_order="left", validate="1:1")
    expanded = expanded.with_columns(
        train_ik14s=pl.concat_list("train_ik14s", "other").list.drop_nulls()
    ).drop("other")
    cert, missing = relation.skeleton.certificates(expanded["smiles"])
    require(not len(missing) and (cert > 0).all(), "unresolved public skeleton")
    return expanded, canonical, cert


def aliases(expanded, canonical):
    values = (
        pl.concat(
            [
                expanded["key"],
                expanded["train_ik14s"].explode(empty_as_null=False),
                pl.Series(canonical, dtype=pl.Binary).cast(pl.String),
            ]
        )
        .drop_nulls()
        .unique()
    )
    require(values.str.len_bytes().eq(14).all(), "bad public aliases")
    return values


def public_features(names):
    cores = historical.query_cores(names.head(custody.N), names.slice(custody.N))
    bits = relation.cohort._bits(names)
    require(not cores.null_count() and bits.any(1).all(), "missing public feature")
    return cores, bits
