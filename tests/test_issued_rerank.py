import numpy as np
import polars as pl

from scripts.rerank.hierarchical import log_conditional, split_origins
from scripts.rerank.reader import Lists, held_out


def test_fixed_slots_keep_interleaved_ties_and_cutoff():
    rows = pl.DataFrame({
        "qid": [0, 0, 0, 0, 1, 1],
        "slot": [1, 3, 26, 2, 1, 2],
        "is_true": [False, True, False, False, True, False],
        "formula": ["A", "A", "A", "B", "A", "A"],
    })
    lists = Lists.from_rows(rows)
    scores = np.array([0, 0, 0, 100, np.nan, 1])
    np.testing.assert_allclose(lists.rr(scores, 3), [4 / 9, 0, 0])
    scores[1] = 1
    np.testing.assert_allclose(lists.rr(scores, 3), [1, 0, 0])


def test_source_holdout_purges_shared_formulas_from_other_sources():
    q = pl.DataFrame({"formula": ["A", "A", "B", "C"], "pool": ["np", "pub", "pub", "e180"]})
    folds, assignments = held_out(q)
    assert folds[0] == folds[1]
    np_fold = next(x for x in assignments["source_formula"] if x[0] == "np")
    np.testing.assert_array_equal(np_fold[1], [False, False, True, True])
    np.testing.assert_array_equal(np_fold[2], [True, False, False, False])


def test_origin_groups_split_only_inside_formulas():
    rows = pl.DataFrame({
        "qid": [0, 0, 0, 0, 1, 1],
        "slot": [1, 2, 4, 3, 1, 2],
        "is_true": [False, True, False, False, True, False],
        "formula": ["A", "A", "A", "B", "A", "A"],
        "origin": ["pubchem", "generated", "generated", "other", "pubchem", "pubchem"],
    })
    order, candidates, origins, _ = split_origins(rows, Lists.from_rows(rows))
    score = np.array([2., 1., 1., 3., 0., 2.])[order]
    normalized = log_conditional(score, candidates)
    np.testing.assert_allclose(np.add.reduceat(np.exp(normalized), candidates.start), 1)
    np.testing.assert_array_equal(origins.size, [2, 1, 1])
    np.testing.assert_array_equal(np.add.reduceat(origins.truth, origins.start), [1, 0, 1])
