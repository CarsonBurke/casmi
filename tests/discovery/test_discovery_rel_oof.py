"""Protect family routes, owner-local moments and the unchanged alternative address axis."""

import numpy as np
import pytest

from scripts.discovery import refit_model_data as data
from scripts.discovery import refit_spectra, rel_oof, rel_oof_train


def test_complete_family_routes_have_disjoint_opposite_teachers():
    owners = np.arange(6)
    family = np.array([3, 5, 8, 3, 7, 5])
    fold = np.array([4, 1, 2, 4, 3, 1])
    route = rel_oof._routes(owners, family, fold)
    np.testing.assert_array_equal(route, [1, 0, 0, 1, 1, 0])
    for i, teacher in enumerate(rel_oof.TEACHERS):
        assert 0 in teacher
        np.testing.assert_array_equal(np.isin(fold, teacher), route == i)
    with pytest.raises(ValueError, match="crossing family"):
        rel_oof._routes(owners, np.array([3, 3, 8, 3, 7, 5]), fold)
    with pytest.raises(ValueError, match="invalid FIT"):
        rel_oof._routes(owners, family, np.array([4, 1, 2, 4, 3, 0]))


def _inputs():
    values = ([1, 7, 9], [0, 1, 3, 4], [14, 15, 18, 11], [0, 1, 3, 4], [10, 20, 30, 40], [1.0, 0.6, 0.8, 1.0])
    sparse = refit_spectra.Spectra(
        *(np.array(x, dtype=t).tobytes() for x, t in zip(values, refit_spectra.TYPES.values(), strict=True)),
        "synthetic",
    )
    return data.Inputs(sparse, np.array([[192], [12], [17]], np.uint8), np.array([1, 3, 5]), {})


def test_projection_precedes_prior_and_all_schedules():
    role = np.array([[11, 9], [14, 1]], np.uint32)
    inputs = _inputs()
    held = rel_oof_train.project(inputs, role)
    inputs.bits[1, 0] = 255
    inputs.groups[1] = 14
    changed = rel_oof_train.project(inputs, role)
    assert held.binding == changed.binding
    np.testing.assert_array_equal(held.bits, [[192], [17]])
    np.testing.assert_array_equal(held.groups, [1, 5])
    np.testing.assert_array_equal(held.spectra.owners, [1, 9])
    np.testing.assert_array_equal(held.spectra.indices, [10, 40])
    # Recompute independently from local rows. This test would catch a
    # full-population prior leaking information about unseen molecules.
    device = data.Device(held, device="cpu")
    counts = np.unpackbits(held.bits, axis=1).sum(0)
    np.testing.assert_allclose(device.prior().sigmoid().numpy(), (counts + 0.5) / 3, rtol=1e-6)


@pytest.mark.parametrize(
    "role", [[[15, 7]], [[11, 9], [14, 1], [15, 7], [18, 7]], [[11, 1]], [[15, 7], [15, 7]]]
)
def test_reject_partial_full_and_swapped_owners(role):
    with pytest.raises(ValueError):
        rel_oof_train.project(_inputs(), np.array(role, np.uint32))


def test_global_alternative_positions_preserved_and_never_read_padding():
    groups = np.array([1, 1, 3, 5, 3, 1])
    off = np.array([0, 3, 4, 9, 13, 19, 22])
    ids, live, neg, widths, stats = rel_oof_train.schedule(groups, off)
    assert stats["real_owners"] == len(groups) * 24
    for step in range(24):
        np.testing.assert_array_equal(np.sort(ids[step][live]), np.arange(len(groups)))
        row = neg[step, 0, : widths[step, 0]]
        np.testing.assert_array_equal(row[row < off[-1]], [3, 9, 10, 11, 12, 19, 20, 21])


def test_prevent_tape_reassignment_and_truncated_training():
    role = np.array([[11, 9], [14, 1]], np.uint32)
    binding = rel_oof_train.project(_inputs(), role).binding
    stats = dict(
        binding=binding, steps=24, loss=[0.0] * 24, parameters=99640320, schedule=dict(real_owners=48)
    )
    rel_oof._check(stats, role)
    for incorrect in [dict(stats, steps=23), dict(stats, schedule=dict(real_owners=47))]:
        with pytest.raises(ValueError, match="invalid trained complement"):
            rel_oof._check(incorrect, role)
    with pytest.raises(ValueError, match="invalid trained complement"):
        rel_oof._check(stats, role[::-1])
