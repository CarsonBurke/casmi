import numpy as np
import pytest

from scripts.v34.slate_response import combine


def example():
    values = np.array([3.0, 2.0, -4.0, 7.0, 1.0, 1.0, 8.0, 2.0])
    prior = dict(
        owner=np.array([0] * 5 + [1] * 3),
        formula_id=np.array([0, 0, 0, 1, 1, 0, 0, 1]),
        generated=np.array([0, 1, 1, 0, 0, 0, 1, 1], bool),
        direct=values,
        direct_clear=values * 2,
        direct_library=-values,
    )
    p = np.array([-8.0, 9.0, 8.0, 1.0, np.nan, 1000.0, -1000.0, 2.0])
    return prior, dict(raw=p - 1.0, conditional=p, shared=p.copy()), np.isfinite(p)


def test_mass_retention_and_odds():
    prior, physical, valid = example()
    arms = combine(prior, physical, valid)
    for key, x in arms.items():
        base = prior["direct_clear" if "clear" in key else "direct_library" if "library" in key else "direct"]
        assert np.isnan(x[4]) and np.isfinite(x[valid]).all()
        assert x[3] == base[3] and x[7] == base[7]
        for sl in (slice(0, 3), slice(5, 7)):
            np.testing.assert_allclose(np.exp(x[sl]).sum(), np.exp(base[sl]).sum())
    np.testing.assert_allclose(arms["residual"][valid], prior["direct"][valid])
    assert arms["by_origin"][0] == 3.0
    np.testing.assert_allclose(arms["pool"][0] - arms["pool"][1], -8.0)
    np.testing.assert_allclose(arms["conditional_only"][0] - arms["conditional_only"][1], -17.0)
    np.testing.assert_allclose(arms["independent"][0] - arms["independent"][1], -16.0)


def test_permutation_and_group_shifts_do_not_change_ranks():
    prior, physical, valid = example()
    ref = combine(prior, physical, valid)
    order = [7, 0, 6, 5, 1, 4, 2, 3]
    a = {k: v[order] for k, v in prior.items()}
    b = {k: (v + np.array([7] * 3 + [10] * 2 + [3] * 3))[order] for k, v in physical.items()}
    for k, x in combine(a, b, valid[order]).items():
        np.testing.assert_allclose(x, ref[k][order], equal_nan=True, atol=1e-12)


def test_exact_abstention_and_invalid_inputs():
    prior, physical, valid = example()
    with pytest.raises(ValueError, match="coverage"):
        combine(prior, physical, valid.astype(int))
    for v in physical.values():
        v[:] = np.nan
    with pytest.raises(ValueError, match="physical coverage"):
        combine(prior, physical, valid)
    assert all(np.isnan(v).all() for v in combine(prior, physical, np.zeros_like(valid)).values())
