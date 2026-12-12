import numpy as np
import pytest

from scripts.discovery import observed_search_condition_targets as targets


def test_reuse_sorted_sources_gaps_and_misses():
    counts = np.array([1, 0, 3, 3])
    groups = np.array([1, 0, 1, 2, 1, 2, 3], np.int32)
    owners = np.array([0, 0, 1, 3, 3, 3, 3])
    q = np.array([2, 1, 1, 0, 3, 2, -1])
    assert targets.indexed(counts, groups, owners, q).tolist() == [-1, 0, -1, -1, 6, 5, -1]
    with pytest.raises(ValueError, match="unordered"):
        targets.indexed(counts, groups, owners[::-1], q)


def setup():
    x = dict(
        who=np.array([3, 2]),
        fold=np.array([2, 3]),
        owner=np.array([3, 3, 2]),
        formula=np.arange(48).reshape(3, 16),
        terms=np.arange(12).reshape(3, 4),
    )
    h = {k: v.copy() for k, v in x.items() if k in {"who", "fold", "formula"}}
    idx = np.array([1, 2, 1, 0, 2])
    h.update(
        target=idx,
        owner=x["owner"][idx],
        evidence=np.column_stack((x["terms"][idx, 0], x["terms"][idx, :3].sum(1))),
    )
    return x, h


def test_unverified_fold_assignment():
    x, h = setup()
    targets.validate(h, x)
    h["fold"] = h["fold"][::-1]
    with pytest.raises(ValueError, match="sponsor"):
        targets.validate(h, x)


def test_unverified_source_association():
    x, h = setup()
    h["target"][2] = 2
    with pytest.raises(ValueError, match="target"):
        targets.validate(h, x)
