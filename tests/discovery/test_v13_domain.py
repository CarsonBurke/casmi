"""Pre-guided domain replay invariants."""

import numpy as np
import polars as pl

from scripts.discovery.v13_domain_data import INV
from scripts.discovery.v13_domain_features import replacement
from scripts.discovery.v13_domain_grade import owner, paired, samples
from scripts.discovery.v13_domain_guided import same_references


def test_owner_held_alias_and_empty_support():
    s = np.arange(28, dtype=float)
    y = np.zeros(28, bool)
    formula = np.zeros_like(y)
    formula[25] = True
    assert owner(s, y, formula)["rr"] == 0
    y[0] = True
    tail = owner(s, y, formula)
    assert (tail["rank"], tail["hit500"], tail["rr"]) == (28, 1, 0)
    y[26] = True
    first = owner(s, y, formula)
    assert (first["rr"], first["hit5"], first["formula1"], first["formula5"]) == (0.5, 1, 0, 1)
    assert owner(np.ones_like(s), y, formula)["tie5"] == 1


def test_same_reference_multiset():
    refs = pl.DataFrame({"qid": [1, 1, 2, 2, 3, 3], "smiles": ["A", "B", "A", "B", "A", "A"]})
    other = refs.with_columns(smiles=pl.Series(["B", "A", "B", "B", "A", "B"]))
    assert same_references(refs, other).to_list() == [1]


def test_inverse_translation_preserves_cross_and_max_minus_mean():
    t = pl.DataFrame(
        {
            k + suffix: np.array([i + shift], np.float32)
            for suffix, shift in [("_own", 0), ("_qtof", 5)]
            for i, k in enumerate(INV)
        }
    )
    assert replacement(t, "translation").row(0) == (5, 6, 2, 3, 9, 10)
    assert replacement(t, "mid").row(0) == (2.5, 3.5, 4.5, 5.5, 6.5, 7.5)


def test_paired_draws_keep_family_and_identical_scores_together():
    w = samples(np.array([1, 1, 2, 4]))
    np.testing.assert_array_equal(w[:, 0], w[:, 1])
    y = np.array([0.5, 0.25, 0, 1])
    out = paired(y, y, w)
    assert out["lo"] == out["hi"] == out["delta"] == 0
