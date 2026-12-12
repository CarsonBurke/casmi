"""Offset correction invariants on synthetic competitor lists."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import approx_fprime
from scipy.special import log_softmax

from casmi import usage
from scripts.discovery import rival_order
from scripts.discovery import rival_order_offset as model
from scripts.discovery.rival_order_offset_grade import no_prior


def fixture(n=12):
    start = np.arange(n) * 3
    owner = np.repeat(np.arange(n), 3)
    x = np.zeros((3 * n, 16))
    x[:, 6] = np.tile([-1.0, 0.0, -0.2], n)
    x[:, 0] = np.tile([0.0, -0.7, -1.0], n)
    menu = SimpleNamespace(
        start=start,
        owner=owner,
        x={"direct": x},
        outside={"direct": np.ones((n, 3))},
        fallback=np.full(3 * n, np.nan),
    )
    tape = dict(
        native=np.tile([-1.0, -3.0, -7.0], n), free=np.tile([-1.0, -3.0, -2.0], n), length=np.full(3 * n, 20)
    )
    gen = np.tile([True, False, True], n)
    return menu, tape, gen


def test_full_generated_edges_align_and_projection_is_exact():
    menu, tape, route = fixture(2)
    tape["native"][5] = tape["free"][5] = np.nan
    tape["length"][5] = 0
    full = model.build(menu, tape)
    left, right = full.left, full.right
    small = full.take(route[left] & route[right])
    tape["prior"] = tape["native"]
    old = rival_order.design(menu.start, route, menu.x["direct"], tape)
    np.testing.assert_array_equal(old.x[:, 16:20], small.x)
    direct = np.array([0.6, -0.8, 1.2, 1.5, -0.5, 10.0])
    manual = np.array([0.3, -1.0, 0.5, 0, 0, 0])
    restored, base, updated = model.predict(full, direct, manual[left] - manual[right])
    np.testing.assert_allclose(base.reshape(2, 3), log_softmax(direct.reshape(2, 3), axis=1))
    np.testing.assert_allclose(updated.reshape(2, 3), log_softmax((direct + manual).reshape(2, 3), axis=1))
    np.testing.assert_allclose(restored, direct - base + updated)
    projected = model.predict(full, direct, full.x[:, 0])[0]
    assert projected[-1] == direct[-1]  # invalid uses the exact old strength
    assert np.array_equal(direct, model.predict(full, direct, np.zeros(len(left)))[0])


def test_offset_list_loss_including_self_and_tail():
    offset = np.array([1.0, -0.3, 1.1, -1e3])
    x = np.arange(8).reshape(4, 2) / 3 - 0.8
    beta = np.array([0.3, 0.7])
    args = x, offset, np.array([0, 2]), np.array([0, 0, 1, 1])
    loss, grad = model.objective(beta, *args)
    assert loss > 990 and np.isfinite(grad).all()
    np.testing.assert_allclose(
        grad, approx_fprime(beta, lambda b: model.objective(b, *args)[0], 1.0e-6), atol=2.0e-6
    )


def test_inner_and_outer_exclusions_are_independent():
    menu, tape, route = fixture()
    active = np.ones(12, bool)
    axis = np.arange(12) // 4
    inner = np.arange(12) % 3
    family = np.arange(12)
    family[4] = 0
    family[8] = 7
    y = np.arange(36) % 3 == np.repeat(np.arange(12) % 2, 3)
    y[5 * 3 : 6 * 3] = False
    direct = np.sin(np.arange(36))
    train = np.arange(12) >= 5
    initial, roles = model.inner_offsets(menu, y, family, inner, train, {})
    poison = y.copy()
    poison[np.isin(menu.owner, [7, 8])] = False
    again, _ = model.inner_offsets(menu, poison, family, inner, train, {})
    assert roles["1"]["purged"] == 1
    np.testing.assert_array_equal(initial[menu.owner == 7], again[menu.owner == 7])
    assert np.isnan(initial[:15]).all()
    full = model.build(menu, tape)
    gen = full.take(route[full.left] & route[full.right])

    def score(truth, base):
        return model.crossfit(menu, full, gen, base, truth, family, inner, axis, active)

    result, _, record = score(y, direct)
    # Held labels and sibling labels and outer prices on training observations
    # must not change any learned weight delivered to this receiving fold.
    poison = y.copy()
    poison[:15] = False
    base = np.where(menu.owner < 4, direct, -20 * direct)
    changed, _, fresh = score(poison, base)
    assert fresh["0"] == record["0"]
    assert record["0"]["outer"]["purged"] == 1
    for arm in result:
        np.testing.assert_array_equal(result[arm][:12], changed[arm][:12])


def test_prior_ablation_is_exact_retraining_and_old_replays():
    menu, tape, route = fixture()
    tape["prior"] = np.tile([-3.0, -2.0, -0.5], 12)
    direct = np.sin(np.arange(36))
    family = np.arange(12)
    active = np.ones(12, bool)
    axis = np.arange(12) // 4
    truth = np.arange(36) % 3 == 2
    edges = rival_order.design(menu.start, route, menu.x["direct"], tape)
    old, archive = rival_order.crossfit(edges, truth, family, axis, active, direct)
    replay, _ = no_prior(edges, truth, family, axis, active, direct, archive)
    tape["prior"][:] = 0
    neutral = rival_order.design(menu.start, route, menu.x["direct"], tape)
    refit, _ = rival_order.crossfit(neutral, truth, family, axis, active, direct)
    np.testing.assert_allclose(replay["rival"], old["rival"], atol=1.0e-12)
    np.testing.assert_allclose(replay["no_prior"], refit["rival"], atol=1.0e-12)
    assert np.max(abs(replay["rival"] - replay["no_prior"])) > 0.01


def test_missing_targets_and_bad_support():
    menu, tape, _ = fixture(2)
    full = model.build(menu, tape)
    w, n = model.estimate(full, np.zeros(6), np.zeros(6, bool), np.ones(2, bool), model.ARMS)
    assert n == 0 and all(not v.any() for v in w.values())
    tape["native"][0] = np.nan
    with pytest.raises(ValueError, match="spectrum score"):
        model.build(menu, tape)
    print(usage.process())
