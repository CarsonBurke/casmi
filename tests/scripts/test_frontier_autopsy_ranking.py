import numpy as np
import polars as pl

from casmi.metric import grouped_rr
from scripts.frontier_autopsy.ranking import Layout, WEIGHTS, choose


def test_factorized_ranking_is_exact_for_aliases_and_missing_scores():
    rows = pl.DataFrame({
        "qid": [1, 1, 1, 1, 3, 3],
        "ik14": ["a", "b", "c", "d", "e", "f"],
        "key": ["truth", "alias", "alias", None, "truth", "false"],
        "is_true": [True, False, False, False, True, False],
    })
    queries = pl.DataFrame({"qid": [1, 2, 3]})
    values = np.array([1., 2., 1., 1., np.nan, 5.])
    expected = np.nan_to_num(grouped_rr(np.array([0, 4]), rows["is_true"].to_numpy(), values, rows["key"].to_list()))
    actual, lo, hi, covered = Layout.from_rows(rows, queries).read(values)
    np.testing.assert_array_equal(actual, [expected[0], 0., expected[1]])
    np.testing.assert_array_equal(lo, [2, -1, -1])
    np.testing.assert_array_equal(hi, [3, -1, -1])
    np.testing.assert_array_equal(covered, [True, False, False])


def test_strict_permutation_uses_only_training_families():
    right = np.array([[1., 1., 1.], [.5, .5, .5]])
    swap = np.array([[.2, .2, 0.], [.1, .1, .99]])
    train = np.array([True, True, False])
    assert choose(right, train, swap) == (1, 1, .100)
    assert choose(right, train, swap + .1) == (1, 0, .200)
    assert len(WEIGHTS) == 35 and (WEIGHTS > 0.).all()
    np.testing.assert_array_equal(WEIGHTS.sum(axis=1), np.ones(35))
