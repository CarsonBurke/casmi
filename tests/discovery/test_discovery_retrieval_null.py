import numpy as np
import polars as pl

from scripts.discovery import retrieval_null_grade as grade
from scripts.discovery.retrieval_agree_grade import Positions


def test_held_fold_does_not_read_own_choice():
    group = np.repeat(np.arange(16), 2)
    x = np.column_stack((np.tile([1.0, 0.0], 16), np.tile([0.0, -0.69], 16), group % 2))
    labels = np.tile([True, False], 16)
    scores, _ = grade.crossfit(x, group, labels, group)
    altered = labels.copy()
    altered[:2] = ~labels[:2]
    other, _ = grade.crossfit(x, group, altered, group)
    assert np.array_equal(other[group % 8 == 0], scores[group % 8 == 0])
    assert np.any(other[group % 8 != 0] != scores[group % 8 != 0])


def test_only_nominated_positions_swap():
    n = 60
    slots = pl.DataFrame(
        dict(qid=np.repeat([2, 1], 30), ik14=[str(i) for i in range(n)], formula=["a", "b"] * 30)
    )
    z = -np.arange(n, dtype=float)
    terms = {k: z.copy() for k in ("bits", "learned", "mean_bits", "mean_learned", "partition")}
    base = Positions(slots, z)
    window = grade.Window(base, terms)
    assert np.array_equal(window.swap(np.zeros(len(window.rows))), -base.rank)
    moved = window.swap(-window.x[:, 0])
    assert moved[0] == -base.rank[24] and moved[1] == -base.rank[23]
    assert moved[25] == -base.rank[25] and moved[59] == -base.rank[59]
