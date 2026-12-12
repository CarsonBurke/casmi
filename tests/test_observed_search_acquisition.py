from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import observed_search_acquisition as transfer


def test_shift_changes_relative_peak_only_once():
    values = np.zeros((2, 11))
    values[0, 2] = 0.5
    context = transfer.obs.Measurements(np.array([2]), np.array([0, 1]), np.array([200.0, 300.0]), values)
    changed = transfer.perturb(context, -1.75)
    np.testing.assert_allclose(changed.mz, np.array([199.99965, 299.999475]), atol=1e-12)
    np.testing.assert_allclose(changed.values[:, 3], [0.00035, 0])
    assert not context.values[:, 3].any()


def test_density_and_acquisition_applied_once_before_integration():
    groups = np.array([[2, 2, 1, -1], [-1, -1, -1, -1]])
    menu = SimpleNamespace(groups=groups, valid=groups >= 0, scores=np.where(groups >= 0, 8.0, 0.0))
    d = np.where(groups >= 0, -0.5, 0.0)
    nominal = np.array([[4, 1, 0.1, 0], [0, 0, 0, 0]], np.float32)
    integrated = nominal + np.array([[0, 0.2, 3.0, 0], [0, 0, 0, 0]], np.float32)
    effects = dict(cross=nominal, separated=nominal, integrated=integrated)
    changes = {k: np.where(groups >= 0, 0.5 * groups, 0) for k in (*transfer.RAW, *transfer.SHIFTS)}
    changes["control"] = np.zeros_like(menu.scores)
    mixed = np.stack([nominal, integrated - nominal])
    out = transfer.prices(menu, effects, mixed, d, changes)
    assert len(out) == 46
    np.testing.assert_allclose(out["mixed_int.density.signed"], out["hierarchy.density.signed"], atol=1e-7)
    np.testing.assert_array_equal(out["mixed.density.signed"], menu.scores + d + changes["signed"] + nominal)
    g = transfer.path_gradient.geometry(groups)
    np.testing.assert_array_equal(transfer.lift(g, 0.5 * g.fkey, groups.shape), changes["signed"])
    with pytest.raises(ValueError, match="wrong adjustment"):
        transfer.lift(g, np.array([1]), groups.shape)
