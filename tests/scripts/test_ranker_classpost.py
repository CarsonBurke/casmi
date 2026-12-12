"""scripts/ranker/classpost.py: the list aggregates and the out-of-fold contract."""

import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/ranker"))
import classpost  # noqa: E402


def rows():
    cols = {c: [0.0] * 5 for c in (*classpost.SPECTRAL, *classpost.LIBRARY, *classpost.PRIOR, *classpost.LIST)}
    cols["fwd_ll"] = [1.0, 3.0, 2.0, np.nan, 5.0]
    cols["log_pc_literature"] = [4.0, 9.0, 1.0, 2.0, 7.0]
    return pl.DataFrame({"qid": [1, 1, 1, 2, 2], "novel": [False, True, False, False, True], **cols})


def test_list_features_split_by_novelty():
    f = classpost.list_features(rows()).to_dicts()
    a, b = f
    assert (a["qid"], a["n_novel"], a["n_cat"]) == (1, 1, 2)
    assert (a["fwd_ll_nov"], a["fwd_ll_cat"], a["fwd_ll_dnov"]) == (3.0, 2.0, 1.0)
    assert a["log_pc_literature_cat"] == 4.0  # the novel row's 9 is not a catalogued popularity
    assert b["fwd_ll_cat"] is None and b["fwd_ll_dnov"] is None  # NaN is missing, not a maximum


def test_oof_logit_never_predicts_a_query_with_a_model_that_trained_on_it():
    rng = np.random.default_rng(0)
    n = 400
    label = rng.integers(0, 2, n)
    folds = np.repeat(np.arange(5), n // 5)
    feats = np.c_[label + 0.01 * rng.normal(size=n), rng.normal(size=n)]
    feats[folds == 2, 0] = 1 - label[folds == 2]  # fold 2's feature is inverted: only an in-fold model would know
    params = classpost.PARAMS | {"num_threads": 1, "min_data_in_leaf": 5}
    s = classpost.oof_logit(feats, label, folds, np.ones(n, bool), params, 20)
    assert classpost.auc(s[folds != 2], label[folds != 2]) > 0.95
    assert classpost.auc(s[folds == 2], label[folds == 2]) < 0.05
