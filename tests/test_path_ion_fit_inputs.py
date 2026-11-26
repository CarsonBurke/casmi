import numpy as np
import polars as pl
import pytest

from casmi.omni.data import QueryReadSet
from scripts.path_ion_fit.inputs import _cells


def test_eval_tiles_split_oversize_scans_without_dropping_physical_instances():
    rows = pl.DataFrame({
        "bag_id": [1, 1, 1, 3], "qid": [12, 12, 12, 13], "ik14": ["a", "b", "c", "d"],
        "key": ["e", "f", "g", "h"], "row": [2, 0, 1, 3], "cell_index": [0, 1, 2, 3],
    })
    bags = pl.DataFrame({"bag_id": [1, 2, 3], "spectra": [[6, 1, 4], [], [1, 9]]})
    counts = np.array([9, 2, 8, 2])
    cells = _cells(rows, bags, np.ones(10, dtype=bool), counts, 3, 12, 4)
    read = QueryReadSet("fixture", None, None, cells, cands=3)
    actual = list(zip(read.i_cell, read.i_spec, strict=True))
    assert sorted(actual) == [(c, s) for c in range(4) for s in ([1, 4, 6] if c < 3 else [1, 9])]
    assert max(np.diff(read.item_off)) <= 4
    assert max(np.add.reduceat(counts[read.i_mol], read.item_off[:-1])) <= 12


def test_eval_tiles_refuse_unkept_scan():
    rows = pl.DataFrame({
        "bag_id": [1], "qid": [12], "ik14": ["a"], "key": ["b"], "row": [0], "cell_index": [0],
    })
    bags = pl.DataFrame({"bag_id": [1], "spectra": [[0, 1]]})
    with pytest.raises(ValueError, match="packed retained set"):
        _cells(rows, bags, np.array([True, False]), np.array([8]), 3, 12, 4)
