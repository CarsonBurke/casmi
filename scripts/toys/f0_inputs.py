"""Frozen f0 checkpoint identity and stable formula ordering for the shared fragment store."""

import hashlib

import numpy as np

CHECKPOINT = "ade3f2e6a8b3c2e3d7491496bea0b04353027cc58c554c66e313a7c55a7dfb35"


def file_sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


class SortedRecords:
    """Shared fragment columns in the exact stable mass order of the original packed reader."""

    def __init__(self, store):
        self.store = store
        self.status = store.status
        self.atoms = store.atoms
        self.bond_arrays = store.bond_arrays
        self.cached_row = -1

    def sort_table(self, row):
        if row != self.cached_row:
            formulas, mass = self.store.formula_table(row)
            order = np.argsort(mass, kind="stable")
            rank = np.empty(len(order), np.int32)
            rank[order] = np.arange(len(order))
            self.rank = rank
            self.formulas, self.mass = formulas[order], mass[order]
            self.cached_row = row

    def formula_table(self, row):
        self.sort_table(row)
        return self.formulas, self.mass

    def fragments(self, row):
        self.sort_table(row)
        lo, hi, cuts, bonds, formula = self.store.fragments(row)
        return lo, hi, cuts, bonds, self.rank[formula]
