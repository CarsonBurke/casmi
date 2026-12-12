"""Five label-blind folds over the positive TRAIN roster. Emit only aggregates."""

from __future__ import annotations

import heapq
import json
from functools import cached_property

import numpy as np
import polars as pl

from casmi import receipt
from scripts.discovery import panel_allowlist as train
from scripts.discovery import panel_capacity_cohort as source

COUNT = 5


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _families(approved):
    # Components were closed across acquisition copies, scaffolds, skeletons
    # and Morgan neighbours before filtering. Never reclose on a subset.
    with np.load(source.ROLES, allow_pickle=False) as archive:
        ids = archive["mol_id"]
        groups = archive["family"]
    _require(
        ids.dtype == groups.dtype == np.dtype("<u4")
        and ids.ndim == 1
        and ids.shape == groups.shape
        and np.all(ids[1:] > ids[:-1]),
        "invalid family axes",
    )
    table = pl.DataFrame(dict(mol_id=ids, family=groups.astype(np.int64)))
    _require(receipt.frame_digest(table) == source.FAMILY_SHA, "changed family projection")
    index = np.searchsorted(ids, approved)
    _require(np.all(index < len(ids)) and np.array_equal(ids[index], approved), "unknown TRAIN owner")
    return groups[index]


def _assign(scans, owners):
    """Largest family first. Inputs follow ascending preclosed family ID."""
    _require(len(scans) >= COUNT, "too few families")
    heap = [(0, 0, i) for i in range(COUNT)]
    fold = np.empty(len(scans), dtype=np.uint8)
    for i in np.lexsort((-owners, -scans)):
        load, count, dest = heap[0]
        fold[i] = dest
        heapq.heapreplace(heap, (load + int(scans[i]), count + int(owners[i]), dest))
    return fold


class Allocation:
    def __init__(self):
        self.pairs = train.Allowlist().pairs
        self.owners, self.scans = np.unique(self.pairs[:, 1], return_counts=True)
        raw = _families(self.owners)
        groups, self.family, self.size = np.unique(raw, return_inverse=True, return_counts=True)
        self.load = np.bincount(self.family, weights=self.scans).astype(np.int64)
        self.assignment = _assign(self.load, self.size)
        self.fold = self.assignment[self.family]
        self.sha256 = receipt.frame_digest(pl.DataFrame(dict(mol_id=self.owners, family=raw, fold=self.fold)))
        _require(
            self.scans.sum() == train.SCANS
            and self.size.sum() == train.OWNERS
            and len(groups) == self.assignment.size
            and np.unique(self.fold).size == COUNT,
            "incomplete role projection",
        )

    @cached_property
    def scan_fold(self):
        return self.fold[np.searchsorted(self.owners, self.pairs[:, 1])]

    def rows(self, selected_folds):
        return self.pairs[np.isin(self.scan_fold, selected_folds)]


def census():
    a = Allocation()
    multi = a.size > 1
    memberships = np.bincount(np.unique(a.family * COUNT + a.fold) // COUNT)

    def risk(excluded):
        chance = 1.0 - (excluded / COUNT) ** (a.size - 1)
        return dict(
            expected_owners=float(chance @ a.size),
            owner_share=float(chance @ a.size / a.size.sum()),
            expected_scans=float(chance @ a.load),
            scan_share=float(chance @ a.load / a.load.sum()),
        )

    return dict(
        pairs_sha256=train.PAIRS_SHA,
        family_sha256=source.FAMILY_SHA,
        assignment_sha256=a.sha256,
        scans=int(a.load.sum()),
        owners=int(a.size.sum()),
        families=len(a.size),
        multi_families=int(multi.sum()),
        multi_owners=int(a.size[multi].sum()),
        multi_scans=int(a.load[multi].sum()),
        largest_owners=int(a.size.max()),
        largest_scans=int(a.load.max()),
        owner_only=risk(1),
        owner_only_with_selection=risk(2),
        folds=[
            dict(families=int(mask.sum()), owners=int(a.size[mask].sum()), scans=int(a.load[mask].sum()))
            for i in range(COUNT)
            if (mask := a.assignment == i).any()
        ],
        crossing_families=int(np.sum(memberships > 1)),
    )


if __name__ == "__main__":
    from casmi import usage

    print(json.dumps(census(), sort_keys=True))
    print(usage.process())
