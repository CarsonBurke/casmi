from dataclasses import replace

import numpy as np
import pytest

from scripts.discovery import multiplex_inputs as weak


def test_one_acquisition_many_labels_and_no_formula_crossing():
    ions = np.zeros((6, 96, 16), np.float32)
    ions[:, 0, 0] = 121.0
    ions[:, 0, 9] = 1.0
    ids = np.arange(6)
    formula = np.zeros((7, 16), np.int16)
    formula[:, 0] = [2, 2, 3, 3, 4, 5, 6]
    groups = np.array([0, 1, 1, 2, 3, 4])
    x = weak.Inputs(
        np.arange(7),
        ids,
        np.ones(6),
        ions,
        np.ones((7, 1152), np.uint8),
        formula,
        np.arange(7),
        np.r_[0, np.arange(2, 8)],
        ids,
        groups,
        weak.balanced(groups),
    )
    x.validate()
    assert x.width.tolist() == [2, 1, 1, 1, 1, 1]
    assert x.fold[1] == x.fold[2]
    for i in range(5):
        tr, ev = x.sets(i)
        assert not np.isin(groups[tr], groups[ev]).any()
    with pytest.raises(ValueError):
        replace(x, labels=np.array([0, 0, 2, 3, 4, 5, 6])).validate()
    with pytest.raises(ValueError):
        replace(x, units=ids, fold=weak.balanced(ids)).validate()
    with pytest.raises(ValueError):
        replace(x, formula=formula[::-1]).validate()
