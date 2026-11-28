"""Attach canonical per-atom WL radii to the existing packed graph batches."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from casmi.e2s.kpack import PackedStore
from casmi.forward.reference import wl_hashes
from scripts.specworld.physics_data import Caps, GraphFragments


class WLGraphFragments(GraphFragments):
    """Use immutable graph rows and cache WL labels across repeated candidates."""

    def __init__(
        self, store: PackedStore, capacity: int = 1024, wl_capacity: int = 65_536, *, max_cuts: int = 2,
    ):
        # The original two-cut reader has no configurable geometry argument.
        cut_config = {"max_cuts": max_cuts} if max_cuts != 2 else {}
        super().__init__(store, capacity, **cut_config)
        self.wl_record = lru_cache(maxsize=wl_capacity)(self._wl_record)

    def store_row(self, row: int) -> tuple[PackedStore, int]:
        """Resolve a bag row to one immutable native packed row."""
        return self.store, row

    def _wl_record(self, row: int, radii: int) -> np.ndarray:
        store, native = self.store_row(row)
        bonds, bond_features = store.bond_arrays(native)
        wl = wl_hashes(
            np.asarray(store.atoms(native)), np.asarray(bonds, np.int64),
            np.asarray(bond_features[:, 0], np.int64), radii - 1,
        )
        return wl.view(np.int64)

    def batch(self, rows, formula_id, cand_valid, caps: Caps):
        batch, counts = super().batch(rows, formula_id, cand_valid, caps)
        wl = batch.wl_hash.numpy()
        for b, k in np.argwhere(cand_valid):
            label = self.wl_record(int(rows[b, k]), caps.wl_radii)
            wl[b, k, :len(label)] = label
        return batch, counts
