import numpy as np
import polars as pl
import pytest

from scripts.w1_autopsy import refit


def test_projection_keeps_order_and_bounds_temporary(monkeypatch):
    names = ["a", "b", "c", "d"]
    columns = refit._ordered_selector(names, ("b", "d"))
    for invalid in ((), ("d", "b"), ("b", "b"), ("x",)):
        with pytest.raises(ValueError, match="ordered subset"):
            refit._ordered_selector(names, invalid)
    source = np.arange(28, dtype=np.float32).reshape(7, 4)
    rows = np.array([3, 1, 6, 0])
    target = np.empty((len(rows), len(columns)), dtype=source.dtype)
    monkeypatch.setattr(refit, "GATHER_TEMP_BYTES", 16)
    refit._gather(target, source, rows, columns)
    np.testing.assert_array_equal(target, source[rows][:, [1, 3]])


def test_slate_checks_physical_ordinal_and_exact_metric_key():
    parent = pl.DataFrame({"qid": [1, 1, 3], "ik14": ["a", "b", "c"], "mkey": ["m1", "m2", "m3"],
                           "formula": ["C", "C", "CO"]})
    roster = parent[[2, 0]].rename({"mkey": "key"}).with_columns(rank=pl.Series([1, 1]))
    planned = roster.with_columns(full_row=pl.Series([2, 0]))
    np.testing.assert_array_equal(refit._validate_candidates(planned, parent, roster.reverse()), [2, 0])
    with pytest.raises(ValueError, match="exact archived physical drawings"):
        refit._validate_candidates(planned.with_columns(key=pl.lit("other")), parent, roster)
    with pytest.raises(ValueError, match="not the signed frozen"):
        refit._validate_candidates(planned.with_columns(rank=pl.lit(2)), parent, roster)
