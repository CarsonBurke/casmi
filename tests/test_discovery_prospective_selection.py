import numpy as np
import polars as pl
import pytest

from scripts.discovery import prospective_selection_guard as guard


def test_veto_either_alias_or_skeleton_unknown():
    key = [bytes([65 + i]) * 14 for i in range(6)]
    raw = np.array([key[0], key[2], key[2], key[2], key[3], key[5]], "S14")
    metric = np.array([key[1], key[0], key[2], b"", key[4], key[5]], "S14")
    previous = np.array([key[0]], "S14")
    cert = np.array([4, 5, 2, 1, 0, 7])
    hits = guard.base_veto(raw, metric, cert, previous, np.array([2]))
    assert hits.tolist() == [True, True, True, True, True, False]
    with pytest.raises(ValueError):
        guard.base_veto(raw[:-1], metric, cert, previous, np.array([2]))


def test_empty_murcko_distinct_from_uncertified():
    sample = pl.Series(["", "a", "b", None])
    previous = pl.Series(["a", ""])
    assert guard.scaffold_hits(sample, previous).tolist() == [False, True, False, True]
    with pytest.raises(ValueError):
        guard.scaffold_hits(sample, sample)
