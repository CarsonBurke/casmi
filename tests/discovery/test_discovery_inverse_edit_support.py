from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import inverse_edit_support as s


def test_physical_queries_keep_own_fold_and_source_rows(monkeypatch):
    grid = SimpleNamespace(
        off=np.array([0, 9, 17]), reps=np.array([4, 8]), formula=np.full((2, 16), 8, np.int32)
    )
    owners = np.array([4, 7, 11, 18])
    routing = np.array([1, 0, 1, 0])
    shifts = np.array([3, 4, 5, 5])
    rows = dict(
        who=np.array([3, 0]),
        identities=owners[[3, 0]],
        owner=np.array([3, 3, 0, 0]),
        group=np.array([0, 1, 0, 0]),
        sid=np.array([2, 13, 2, 3]),
        shift=shifts,
        formula=grid.formula[0] + s.local_parent.DELTA[shifts],
        target=np.arange(4),
        native=np.zeros(4, np.float32),
    )
    monkeypatch.setattr(s.observed_search, "exclusions", lambda _: np.empty(0, np.int32))
    x = s.index(rows, grid, owners, routing)
    assert x["first"].tolist() == [0, 3]
    assert x["route"][x["owner"]].tolist() == [0, 0, 1, 1]
    assert x["logical"][x["draw"]].tolist() == [2, 8, 2, 3]
    assert x["query"].tolist() == [1, 2, 0, 0]
    rows["sid"][1] = 8
    with pytest.raises(ValueError, match="representative"):
        s.index(rows, grid, owners, routing)
    rows["identities"][0] = 4
    with pytest.raises(ValueError, match="owners"):
        s.index(rows, grid, owners, routing)
