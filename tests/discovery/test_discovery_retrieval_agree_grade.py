import numpy as np
import polars as pl

from scripts.discovery.retrieval_agree_grade import Positions


def test_duplicate_formula_ties_and_unknowns_preserve_exact_positions():
    slots = pl.DataFrame(
        {
            "qid": [0, 0, 0, 0, 1, 1, 1],
            "ik14": list("abcdefg"),
            "formula": ["x", "y", "x", "y", "x", None, None],
        }
    )
    z = np.array([3, 3, 2, 2, 4, 3, 1], float)
    raw = np.array([0, 1, 7, 0, 0, 1, 5], float)
    model = Positions(slots, z)
    assert np.argsort(-model.adjust(raw, 0)).tolist() == list(range(7))
    assert np.argsort(-model.adjust(raw, 1)).tolist() == [2, 1, 0, 3, 4, 5, 6]
