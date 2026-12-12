import numpy as np
import pytest

from scripts.discovery import choice_model
from scripts.discovery import inverse_live_mean as mean


def test_all_seven_accumulates_before_rounding():
    costs = np.array(
        [[1e8, 1, 1], [1, 2, 1], [-1e8, 3, 1], [1, 4, 1], [1, 5, 1], [1, 6, 1], [1, 7, 1]], np.float32
    )
    rows = dict(zip(mean.base.ARMS, costs, strict=True))
    np.testing.assert_array_equal(
        mean.all_seven(rows), costs.mean(axis=0, dtype=np.float64).astype(np.float32)
    )
    with pytest.raises(ValueError):
        mean.all_seven(dict(reversed(list(rows.items()))))


def test_identical_retrieval_preserves_scalar_and_interactions():
    owners = np.array([0, 0, 1, 1, 1])
    start = np.array([0, 2])
    scores = np.array([10, 9, 0, 1, 2], float)
    physical = np.ones((5, 3))
    support = np.zeros((5, 6))
    support[[0, 4], 2] = 1
    support[[1, 2], 4] = 1
    values = np.repeat(scores[:, None], 4, axis=1)
    terms = np.vstack(
        [choice_model.direct(values[s], physical[s], support[s]) for s in (slice(2), slice(2, 5))]
    )
    x = np.column_stack((support, terms))
    original = choice_model.Menu(
        owners, start, dict(direct=x), dict(direct=np.zeros((2, 1))), np.full(5, np.nan)
    )
    out = mean.substitute(original, scores)
    np.testing.assert_array_equal(out.x["replacement"], out.x["old_scalar"])
    shifted = mean.substitute(original, scores + np.array([200, 200, 80, 80, 80]))
    np.testing.assert_array_equal(out.x["replacement"], shifted.x["replacement"])
    np.testing.assert_array_equal(out.x["direct"], shifted.x["augmented"][:, :16])
