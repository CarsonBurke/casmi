import numpy as np
import pytest

from scripts.discovery import observed_scan_constant_grade as grade


def test_kish_size_accounts_for_clusters_and_sparse_cells():
    family = np.array([1, 1, 1, 2, 3])
    weights = np.array([1, 2, 0, 4, 0])
    result = grade.size(family, weights)
    assert result["families"] == 2
    assert result["effective_owners"] == pytest.approx(49 / 21)
    assert result["effective_families"] == pytest.approx(49 / 25)
    with pytest.raises(ValueError, match="population"):
        grade.size(family, weights * 0)


def test_raw_scalar_checks_both_fits_and_empty_rows():
    groups = {
        k: dict(moments={m: dict(scale=i) for m, *_ in grade.SCALARS})
        for i, k in enumerate(("all", *grade.issue.constants.CELLS), 1)
    }
    n = np.array([0, 1, 2, 3, 4, 7, 8, 9, 11])
    raw = np.ones((len(grade.issue.ARMS), len(n), 2), np.float32)
    raw[:, 0] = 0
    for _, _, _, by_n in grade.SCALARS:
        raw[grade.issue.ARMS.index(by_n)] *= np.array([0, 2, 3, 3, 4, 4, 4, 5, 5])[:, None]
    grade.verify_scales(raw, n, groups)
    raw[grade.issue.ARMS.index("quality_scaled"), 4, 1] = 0
    with pytest.raises(ValueError, match="attenuation"):
        grade.verify_scales(raw, n, groups)
    trial = grade.event.trial(grade.TRIAL)
    assert len(grade.common.comparisons(trial, grade.issue.PAIRS)) == 44
    with pytest.raises(ValueError, match="unexpected"):
        grade.assess(trial, "test")
