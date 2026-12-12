from types import SimpleNamespace

import numpy as np
import polars as pl

from scripts.discovery import external_prior_attribution as audit


def test_alias_neighbour_and_transitive_bridge_are_distinct():
    st = pl.DataFrame(
        dict(
            mol_id=range(7),
            key=list("ABCDXYZ"),
            train_ik14s=[["A"], ["A"], ["C"], ["D"], ["X"], ["Y"], ["Z"]],
        )
    )
    # 0 denied, 1 touches by raw alias, 2 shares a core with 1, 3 and 4 are direct.
    canonical = np.array(list("ABCDXYZ"), dtype="S14")
    cert = np.array([1, 2, 3, 1, 4, 5, 6])
    core = pl.Series(["p", "q", "q", "", "p", "", ""])
    flags = audit.masks(st, canonical, cert, core, np.arange(7) == 0)
    flags.update(morgan_on_residual=np.arange(7) == 5, all_chemistry=np.arange(7) != 6)
    masks = audit.terms(flags)
    assert [next(k for k, v in masks.items() if v[i]) for i in range(7)] == [
        "raw_hard",
        "raw_alias",
        "static_bridge",
        "skeleton",
        "scaffold",
        "morgan_direct",
        "strict",
    ]


def test_native_identical_lists_only_once_even_when_aliases_repeat():
    x = SimpleNamespace(
        peak_off=np.arange(5) * 2,
        mz=np.tile(np.array([1.0, 2.0]), 4),
        intensity=np.array([1, 2, 1, 2, 1, 2, 1, 3], dtype=np.float32),
    )
    peaks = audit.physical_ids(np.arange(4), x)
    assert peaks[0] == peaks[1] == peaks[2] != peaks[3]
    rows = pl.DataFrame(dict(mol_id=range(4), peaks=peaks, precursor_mz=[5.0, 5.0, 5.01, 5.0]))
    values = audit.deposited(
        rows,
        np.array(list("AABC"), dtype="S14"),
        np.array([1, 1, 2, 3]),
        pl.Series(["C"] * 4),
        pl.Series(["a", "a", "b", "b"]),
        np.array([[3], [3], [5], [2]], np.uint64),
    )
    assert values["physical"] == 2 and values["multi_owner"] == values["same_formula"] == 1
    assert values["different_skeleton"] == 1 and values["same_pmz"] == 0
    assert values["consensus"]["shared_bits"] == 1
    assert values["consensus"]["consensus_over_union"] == 1.0 / 3.0
