import numpy as np
import pytest

from scripts.discovery import atom_contest_grade as grade


def test_prefix_mask_and_spoil(monkeypatch):
    n = 4
    before = np.array([1.0, 0.5, 1 / 20, 0.0])
    positions = np.arange(n * 15).reshape(n, 15)
    positions[3] = -1
    score = np.tile(-np.arange(15, dtype=float), (n, 1))
    response = np.zeros((len(grade.issue.NAMES), n, 15))
    response[2, :3, 1] = 10.0
    args = (positions, np.array([0, 1, -1, -1]), before, np.arange(n), {}, score, before.mean())
    monkeypatch.setattr(
        grade.common,
        "intervals",
        lambda role, fam, cells, values, pairs: ({k: v.mean() for k, v in values.items()}, {}),
    )
    result = grade.measure("h1", response, *args)
    assert result["hits"] == 2 and result["changes"]["joint"] == {"spoil": 1, "rescue": 1}
    assert result["points"]["joint"] == before.mean()
    response[0, 3, 0] = 1.0
    with pytest.raises((RuntimeError, ValueError, AssertionError)):
        grade.measure("h1", response, *args)


def test_no_cross_owner_credit():
    hits = np.array([1, 2, 25, 0])
    scores = np.tile(np.array([-8.0, 0.0, 1.0]), (4, 1))
    assert grade.local.rerank(hits, scores).tolist() == [3, 2, 25, 0]
