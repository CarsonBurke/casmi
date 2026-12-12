"""Export a single combined identity exclusion for open-library donor construction."""

import numpy as np
import polars as pl

from casmi import usage
from scripts.discovery import prospective_capacity as capacity
from scripts.discovery import prospective_cover_issue as broad
from scripts.discovery import prospective_custody as custody
from scripts.discovery import prospective_export as issuer
from scripts.discovery import prospective_families as family
from scripts.discovery.prospective_frame import require, sha

OUTPUT = broad.OUTPUT.with_name("discovery_prospective_library_cover_20261212.npy")
BROAD = "518cb14ddd0901c30a54f9efbb67a2b404866cb63672ecddccd1c57e9fedf7b4"


def closed(table, deny):
    index = pl.concat(
        [
            table.select("mol_id", alias="key"),
            table.select("mol_id", alias="train_ik14s").explode("alias", empty_as_null=False),
        ]
    ).drop_nulls()
    labels = index["alias"].cast(pl.Categorical).to_physical().to_numpy()
    roots = family.closure(len(table), [family.links(index["mol_id"].to_numpy(), labels)])
    return family.touches(roots, deny)


def run():
    require(sha(broad.OUTPUT) == BROAD, "invalid upstream shield")
    for path in (custody.H2, custody.PRETRAIN, custody.cohort.ROLES):
        require(sha(path) == custody.PINS[path], "wrong custody")
    require(sha(family.LIB) == custody.panel_allowlist.STRUCTURES_SHA, "changed library")
    table = pl.read_parquet(family.LIB, columns=["mol_id", "key", "train_ik14s"]).sort("mol_id")
    veto = np.load(custody.H2, allow_pickle=False)
    require(
        veto.dtype == bool
        and len(veto) == len(table)
        and np.array_equal(table["mol_id"].to_numpy(), np.arange(len(table))),
        "changed open-library namespace",
    )
    veto[: custody.N] |= np.load(broad.OUTPUT, allow_pickle=False)
    veto[pl.read_parquet(custody.PRETRAIN, columns=["mol_id"])["mol_id"].to_numpy()] = True
    a = custody.panel_inner_folds.Allocation()
    with np.load(custody.cohort.ROLES) as roles:
        veto[np.setdiff1d(roles["mol_id"], a.owners[a.fold != 0])] = True
    source = issuer.roles()
    veto |= capacity.history(table)
    veto[: custody.N] |= source["historical_family"]
    veto[: custody.N] |= family.touches(source["family"], veto[: custody.N])
    out = closed(table, veto)
    require(out[veto].all(), "unclosed library veto")
    with OUTPUT.open("xb") as stream:
        np.save(stream, out, allow_pickle=False)
    print(sha(OUTPUT), int(out.sum()), len(out), OUTPUT.stat().st_size)


if __name__ == "__main__":
    with usage.Scope() as scope:
        run()
    print(usage.process(), scope.report())
