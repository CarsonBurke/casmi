import numpy as np
import pytest
from scipy.special import logsumexp

from scripts.discovery import fit_rare as rare


def example():
    flags = np.array([[0, 3, 1, 3], [0, 2, 1, 0], [5, 5, 2, 0], [16, 16, 0, 0]], np.uint8)
    logits = np.array(
        [[1.0, 0.0, 0.0, 2.0], [0.0, 1.0, 3.0, 8.0], [4.0, 1.0, 1.0, 1.0], [0.0, 1.0, 2.0, 3.0]]
    )
    live = np.array([[1, 1, 1, 1], [1, 1, 1, 0], [1, 1, 1, 1], [1, 1, 0, 0]], bool)
    target = np.array([1, 0, 4, 1])
    return logits, live, flags, target


def test_exact_marginals_with_duplicated_flags_overlaps_and_misses():
    z, x, f, t = example()
    base, y = rare.collapse(z, x, f, t)
    np.testing.assert_array_equal(y, [3, 0, 16])
    assert np.isclose(base[0, 3], np.logaddexp(0, 2))
    assert np.isclose(base[1, 0], 0)
    p = rare.support(base, y)
    assert p["informative"] == [2, 2, 0, 0, 0, 0]
    assert p["information"][4] == 0
    assert p["truth"] == [1, 1, 0, 0, 1, 0]
    assert np.isclose(p["expected"][0] + p["expected"][1] + 1 - p["any"], p["overlap"][0][1])


@pytest.mark.parametrize("arm", rare.CONTROLS)
def test_curvature_matches_full_competition_and_finite_differences(arm):
    z, x, f, t = example()
    base, y = rare.collapse(z, x, f, t)
    d, r = rare.design(arm)
    b = np.arange(len(r)) * 0.15 + 0.01
    val, g, h = rare.objective(base, y, d, r, b)
    live = t < z.shape[1]
    corrected = (z + (d @ b)[f])[live]
    naive = (
        logsumexp(np.where(x[live], corrected, -np.inf), 1) - corrected[np.arange(len(y)), t[live]]
    ).sum()
    naive += 0.5 * b @ (r @ b)
    # Grouping drops a parameter-independent term for the known answer's category.
    constant = (base[np.arange(len(y)), y] - z[live, t[live]]).sum()
    assert val + constant == pytest.approx(naive)
    for j, e in enumerate(1.0e-5 * np.eye(len(b))):
        parts = [rare.objective(base, y, d, r, b + sign * e) for sign in (-1, 1)]
        assert (parts[1][0] - parts[0][0]) / 2.0e-5 == pytest.approx(g[j], abs=1.0e-7)
        np.testing.assert_allclose((parts[1][1] - parts[0][1]) / 2.0e-5, h[j], atol=1.0e-7)


def test_nested_update_does_not_see_misses_and_corrects_separation():
    z, x, f, t = example()
    alpha = np.array([0.1, -0.3, 1.0, 2.0, -15.0, 0.0])
    step, report = rare.calibrate(z, x, f, t, alpha)
    assert not step[0].any()
    assert report["hit"] == 3 and report["varying"] == 2
    assert report["fitted"]["independent"][4] == 0
    assert step[rare.ARMS.index("lipid_zero"), 16] == 15
    assert report["penalty"][0] == 4 / 12
    z[2, :] = 500
    np.testing.assert_array_equal(rare.calibrate(z, x, f, t, alpha)[0], step)
    t[1] = 3
    with pytest.raises(ValueError):
        rare.calibrate(z, x, f, t, alpha)


def test_different_shared_and_any_indicator_model():
    logits = np.array([[0.0, 0.0, 0.0, 0.0]] * 20)
    flags = np.array([[0, 1, 3, 0]] * 20, np.uint8)
    t = np.full(len(logits), 2)
    v, _ = rare.calibrate(logits, np.ones_like(logits, bool), flags, t, np.zeros(6))
    pooled = v[rare.ARMS.index("common")]
    any_flag = v[rare.ARMS.index("any")]
    assert pooled[3] == 2 * pooled[1] and pooled[1] > 0
    assert any_flag[3] == any_flag[1] and any_flag[1] > 0
