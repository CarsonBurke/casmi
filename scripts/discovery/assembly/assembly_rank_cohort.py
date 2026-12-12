"""Compact supervision eligibility independent of all evaluation outcomes."""

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import attachment_rank_build as sites
from scripts.discovery.far_proposer_grammar import require
from scripts.discovery.parent_rank_witness import cohorts

ROOT = Path("data/tmp/discovery_assembly_rank_20261211")


def cohort():
    owners, scans, idx, disjoint, training, deploy = cohorts()
    doc = json.loads(checked(sites.split.RECEIPT, sites.ROLES).read_bytes())
    checked(Path(sites.split.__file__), doc["split_source"])
    with np.load(checked(sites.split.INDEX, doc["index"])) as f:
        fold = f["fold"]
    require(fold.shape == training.shape and fold.dtype.kind in "iu", "unregistered control")
    eligible = deploy & training & (fold != 0)
    return owners, scans, idx, disjoint, eligible, deploy


def pair_rows(formula, idx, disjoint, keep):
    grouped = {}
    for i in np.flatnonzero(keep):
        if formula[i]:
            grouped.setdefault(formula[i], []).append(i)
    rows = []
    for members in grouped.values():
        for a in members:
            peers = [b for b in members if disjoint[idx[a], b]]
            if peers:
                rows.extend([(a, a), *((a, b) for b in peers)])
    return np.asarray(rows, dtype=np.int64).reshape(-1, 2)


def list_names(frame):
    from scripts.discovery.assembly_union import ROLES

    names = pl.concat([frame[k].explode(empty_as_null=True) for k in ROLES]).drop_nulls()
    return names.filter(names != "").unique().sort().alias("smiles")


def census():
    from casmi.molstore import mol_cache
    from scripts.discovery.assembly_union_judge import DEST, lock

    scope = usage.Scope()
    owners, _, idx, disjoint, eligible, _ = cohort()
    formula = owners["truth_formula"].to_list()
    print("formula", owners["truth_formula"].dtype, "available", owners["truth_formula"].n_unique())
    for k, keep in enumerate(eligible):
        rows = pair_rows(formula, idx, disjoint, keep)
        qs = np.unique(rows[:, 0])
        print(k, int(keep.sum()), len(qs), len(rows) - len(qs), len({formula[i] for i in qs}))
    originals, _, _ = lock(DEST)
    store = mol_cache()
    for arm, frame in originals.items():
        names = list_names(frame)
        print(arm, len(names), "drawn", len(store.drawn.found(names)), "molstore", len(store.found(names)))
    print(usage.process(), scope.report())


if __name__ == "__main__":
    census()
