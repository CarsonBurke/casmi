from types import SimpleNamespace

import numpy as np
import polars as pl

from casmi.chem import MORGAN_BITS
from scripts.specworld import pack_substructure_v5 as roles


def test_wide_rivals_fill_across_groups_of_the_same_formula():
    members = pl.DataFrame({
        "mol_id": [10, 11, 12],
        "key": ["truth-a", "measured-a", "truth-b"],
        "formula": ["C2H6O", "C2H6O", "C3H8O"],
        "group": [0, 1, 2],
    })
    rivals = pl.DataFrame({
        "group": [0, 0, 1, 1, 1, 2],
        "formula": ["C2H6O", "C2H6O", "C2H6O", "C2H6O", "C2H6O", "C3H8O"],
        "row": [40, 41, 42, 43, 44, 45],
        "key": ["near-a", "truth-a", "other-a", "near-a", "measured-a", "rival-b"],
        "near": [10, -1, -1, -1, -1, 12],
    })
    regular = roles.rival_roles(members, rivals)
    wide = roles.rival_roles(members, rivals, 32)
    assert regular.shape == (3, roles.K)
    assert wide.shape == (3, 32)
    assert list(regular[0, regular[0] >= 0]) == [0, 1, 43]
    assert list(wide[0, wide[0] >= 0]) == [0, 1, 43, 45]
    assert list(wide[2, wide[2] >= 0]) == [2, 48]


def test_cache_ordered_reads_preserve_signed_candidate_ordinals(monkeypatch):
    def cache(*bits):
        return SimpleNamespace(arrays=lambda: (np.asarray(bits, dtype=np.uint16), None, np.arange(4)))

    monkeypatch.setattr(roles, "morgan_cache", lambda: cache(10, 20, 30))
    monkeypatch.setattr(roles, "fp_cache", lambda: cache(4, 6, 8))
    bits = np.unpackbits(roles.pack_mined(np.array([2, 0, 1]), np.array([1, 2, 0]), np.full(3, -1), None),
                         axis=1)
    assert [np.flatnonzero(b).tolist() for b in bits] == [
        [30, MORGAN_BITS + 6], [10, MORGAN_BITS + 8], [20, MORGAN_BITS + 4],
    ]
