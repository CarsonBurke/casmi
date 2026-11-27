import numpy as np
import polars as pl

from scripts.forward_v3.c3 import reciprocal_rank


def test_c3_rank_preserves_tied_truth_and_both_kinds_of_miss():
    meta = pl.DataFrame({"qid": [1, 2, 3, 4], "truth_key": ["A", "B", "C", "D"]})
    table = pl.DataFrame({
        "qid": [4, 1, 3, 1, 4],
        "key": ["other 4", "A", "other 3", "other 1", "D"],
        "writer": [6., 4., 3., 4., 1.],
    })
    np.testing.assert_array_equal(reciprocal_rank(table, meta, "writer"), [0.75, 0., 0., 0.5])
    np.testing.assert_array_equal(reciprocal_rank(table.head(0), meta, "writer"), [0., 0., 0., 0.])
