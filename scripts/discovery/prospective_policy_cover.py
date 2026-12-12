"""Reference diagnostic shields. Retain every potentially reserved control."""

import numpy as np
import polars as pl

from casmi import usage
from scripts.discovery import prospective_custody as custody
from scripts.discovery import prospective_export as issuer
from scripts.discovery import prospective_families as family
from scripts.discovery import prospective_library_cover as cover
from scripts.discovery.prospective_frame import require, sha

INFERENCE = cover.OUTPUT.with_name("discovery_prospective_inference_cover_20261212.npy")
EXTRA = cover.OUTPUT.with_name("discovery_prospective_all_nonfit_cover_20261212.npy")
BASELINE = "7ebaa3e973ac62241dffe2da38fa42eef7f1abce7fc06df40167aa02d24fa111"


def run():
    require(sha(cover.broad.OUTPUT) == cover.BROAD and sha(cover.OUTPUT) == BASELINE, "wrong scope")
    for path in (custody.H2, custody.PRETRAIN, custody.cohort.ROLES):
        require(sha(path) == custody.PINS[path], "wrong custody")
    require(sha(family.LIB) == custody.panel_allowlist.STRUCTURES_SHA, "unknown library")
    table = pl.read_parquet(family.LIB, columns=["mol_id", "key", "train_ik14s"]).sort("mol_id")
    veto = np.load(custody.H2, allow_pickle=False)
    veto[: custody.N] |= np.load(cover.broad.OUTPUT, allow_pickle=False)
    veto[pl.read_parquet(custody.PRETRAIN, columns=["mol_id"])["mol_id"].to_numpy()] = True
    a = custody.panel_inner_folds.Allocation()
    fit = a.owners[a.fold != 0]
    with np.load(custody.cohort.ROLES) as roles:
        veto[np.setdiff1d(roles["mol_id"], fit)] = True
    inference = cover.closed(table, veto)
    require(not (inference & ~np.load(cover.OUTPUT, allow_pickle=False)).any(), "wrong inference cover")
    seed = np.ones(custody.N, bool)
    seed[fit] = False
    strict = family.touches(
        issuer.roles()["family"], seed | np.load(cover.OUTPUT, allow_pickle=False)[: custody.N]
    )
    require(inference[veto].all() and strict[seed].all(), "incomplete cover")
    for output, mask in [(INFERENCE, inference), (EXTRA, strict)]:
        with output.open("xb") as stream:
            np.save(stream, mask, allow_pickle=False)
        print(output, sha(output), len(mask), int(mask.sum()), output.stat().st_size)


if __name__ == "__main__":
    with usage.Scope() as scope:
        run()
    print(usage.process(), scope.report())
