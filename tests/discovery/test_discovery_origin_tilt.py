"""Fabricated evidence only. No archive, answer ledger, chemistry or GPU."""

import json
from dataclasses import asdict

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import log_softmax, logsumexp, softmax

from scripts.discovery import choice_model, density_grade
from scripts.discovery import origin_tilt as tilt


def _joint_reference(base, x, y):
    """Same offsets, shared slopes, deviations, intercepts and penalties as tilt."""
    p = x.shape[1]
    index = np.arange(len(x)) % 4
    design = np.column_stack((x, x * (index < 2)[:, None], x * (index >= 2)[:, None]))
    penalty = np.repeat([1, 4, 4], p)

    def objective(w):
        logits = (base + design @ w).reshape(-1, 4)
        logp = log_softmax(logits, axis=1).ravel()
        return (
            -logp[y].sum() + (w * w * penalty).sum() / 2,
            design.T @ (np.exp(logp) - y) + w * penalty,
        )

    result = minimize(objective, np.zeros(3 * p), jac=True, method="L-BFGS-B", options={"ftol": 1e-12})
    assert result.success
    return result.x[1] + result.x[2 * p + 1], base[:4] + design[:4] @ result.x


def _reversal(offset):
    origin = np.tile([0, 0, 1, 1], 24)
    logit = np.tile([0.0, 0.0, 0.2, 0.2], 24)
    start = np.arange(0, len(logit), 4)
    evidence = np.column_stack((np.ones(len(logit)), np.tile([-1.0, 1.0], 48) + origin * offset))
    y = np.zeros(len(logit), bool)
    y[start + np.array([1] * 14 + [0] * 9 + [3])] = True
    model = tilt.fit(start, origin, logit, evidence, y)
    assert model.comparisons == (23, 1)
    predicted = tilt.apply(model, np.array([0]), origin[:4], logit[:4], evidence[:4])
    joint_slope, joint = _joint_reference(logit, evidence, y)
    labels = np.array([3] * 6 + [1] * 2)
    result = {}
    for name, slope, z in (
        ("conditional", model.shared[1] + model.deviations[1][1], predicted),
        ("joint", joint_slope, joint),
    ):
        result[name] = dict(
            slope=float(slope),
            writer_mass=float(softmax(z)[2:].sum()),
            nll=float(-log_softmax(z)[labels].mean()),
            first=int((z.argmax() == labels).sum()),
        )
    print("synthetic", offset, json.dumps(result))
    return result


def test_shift_inverts_joint_preference_but_leaves_conditional_fixed():
    unshifted, shifted = _reversal(0), _reversal(6)
    assert unshifted["conditional"] == shifted["conditional"]
    cond, joint = shifted["conditional"], shifted["joint"]
    assert unshifted["joint"]["slope"] > 0 > joint["slope"]
    assert cond["slope"] > 0
    assert cond["writer_mass"] == pytest.approx(softmax([0.0, 0.2])[1])
    assert joint["writer_mass"] < cond["writer_mass"]
    assert cond["nll"] < joint["nll"] and cond["first"] == 6 and joint["first"] == 2


def _ragged():
    # Noncontiguous groups with sparse origin IDs, partial and empty support,
    # one absent answer, and a singleton. Numerical range exceeds exp(float64).
    start = np.array([0, 6, 10, 13, 15])
    origin = np.array([9999, 4, 9999, 4, 9999, 4, 4, 5, 4, 4, 4, 4, 4, 9, 9, 9])
    logits = np.array(
        [
            995.0,
            1001.0,
            998.0,
            1001.0,
            1002.0,
            1000.0,
            -1000.0,
            -1001.0,
            -999.0,
            -998.0,
            -3.0,
            -4.0,
            -3.0,
            1.0,
            5.0,
            -0.1,
        ]
    )
    x = np.column_stack((np.arange(16) % 4, np.arange(16) % 5)).astype(float)
    valid = np.ones(16, bool)
    valid[[4, 12, 13, 14]] = False
    x[~valid] = np.nan
    y = np.zeros(16, bool)
    y[[2, 6, 12, 15]] = True
    return start, origin, logits, x, y, valid


def test_conservation_all_origins_outside_and_unsupported():
    start, origin, logits, x, y, valid = _ragged()
    model = tilt.fit(start, origin, logits, x, y, valid)
    assert model.origins == (4, 9999) and model.comparisons == (1, 1)
    assert np.linalg.norm(model.shared) > 0 and np.linalg.norm(model.deviations) > 0
    before = logits.copy()
    out = tilt.apply(model, start, origin, logits, x, valid)
    np.testing.assert_array_equal(logits, before)
    np.testing.assert_array_equal(out[~valid], before[~valid])
    assert out[7] == before[7] and out[15] == before[15]
    assert (out != logits).any()
    for a, b in zip(start, np.r_[start[1:], len(logits)], strict=True):
        idx = np.arange(a, b)
        for code in np.unique(origin[idx]):
            local = idx[origin[idx] == code]
            assert logsumexp(out[local]) == pytest.approx(logsumexp(logits[local]), abs=2e-12)
        outside = logits[idx].max() + 0.5
        old = softmax(np.r_[logits[idx], outside])
        new = softmax(np.r_[out[idx], outside])
        assert old[-1] == pytest.approx(new[-1], abs=2e-13)
    reloaded = tilt.Tilt(**json.loads(json.dumps(asdict(model))))
    assert reloaded == model
    np.testing.assert_array_equal(tilt.apply(reloaded, start, origin, logits, x, valid), out)
    np.testing.assert_array_equal(tilt.apply(None, start, origin, logits, x, valid), before)


def test_analytic_gradient_and_explicit_conditional_log_loss():
    start, origin, logits, x, y, valid = _ragged()
    groups = tilt._groups(start, origin, logits, x, valid)
    objective, codes, comparisons = tilt._objective(groups, y, 1.5, 5.0)
    np.testing.assert_array_equal(codes, [4, 9999])
    np.testing.assert_array_equal(comparisons, [1, 1])
    theta = np.array([0.12, -0.34, 0.56, -0.78, 0.91, -0.012])
    loss, grad = objective(theta)
    terms = 0.5 * np.sum(np.repeat([1.5, 5.0, 5.0], 2) * theta**2)
    for indices, answer, offset in (([0, 2], 1, 4), ([6, 8, 9], 0, 2)):
        z = logits[indices] + x[indices] @ (theta[:2] + theta[offset : offset + 2])
        terms -= log_softmax(z)[answer]
    assert loss == pytest.approx(terms, abs=1e-12)
    h = 1e-5
    fd = [(objective(theta + d)[0] - objective(theta - d)[0]) / (2 * h) for d in h * np.eye(len(theta))]
    np.testing.assert_allclose(grad, fd, atol=2e-9, rtol=0)


def test_permutations_and_owner_local_origin_offsets():
    start, origin, logits, x, y, valid = _ragged()
    model = tilt.fit(start, origin, logits, x, y, valid)
    expected = tilt.apply(model, start, origin, logits, x, valid)
    ix = np.array([11, 10, 12, 15, 5, 2, 3, 0, 4, 1, 14, 13, 9, 8, 6, 7])
    first = np.array([0, 3, 4, 10, 12])
    shift = np.repeat(np.arange(5), np.diff(np.r_[first, 16])) + origin[ix]
    moved = x[ix] + shift[:, None] * [10.0, -20.0]
    args = (first, origin[ix], logits[ix], moved)
    np.testing.assert_allclose(tilt.apply(model, *args, valid[ix]), expected[ix], atol=1e-12, rtol=0)
    refit = tilt.fit(*args, y[ix], valid[ix])
    np.testing.assert_allclose(refit.shared, model.shared, atol=1e-10)
    np.testing.assert_allclose(refit.deviations, model.deviations, atol=1e-10)


def test_missing_labels_constant_and_new_origin_policy():
    start, origin, logits, x, y, valid = _ragged()
    for labels, features, active in (
        (np.zeros_like(y), x, valid),
        (y, np.ones_like(x), valid),
        (y, x, np.zeros_like(valid)),
        (y & ~valid, x, valid),
    ):
        silent = tilt.fit(start, origin, logits, features, labels, active)
        assert not silent.origins
        np.testing.assert_array_equal(
            tilt.apply(silent, start, origin, logits, x, valid, unseen="shared"), logits
        )
    model = tilt.fit(start, origin, logits, x, y, valid)
    unknown = np.full_like(origin, 22)
    np.testing.assert_array_equal(tilt.apply(model, start, unknown, logits, x, valid), logits)
    borrowed = tilt.apply(model, start, unknown, logits, x, valid, unseen="shared")
    assert (borrowed != logits).any()
    np.testing.assert_array_equal(borrowed[~valid], logits[~valid])
    np.testing.assert_array_equal(tilt.apply(model, start, origin, logits, np.zeros_like(x), valid), logits)


def test_empty_slate():
    empty = np.array([], int)
    args = (empty, empty, np.array([], float), np.empty((0, 3)))
    model = tilt.fit(*args, np.array([], bool))
    assert model.shared == (0.0, 0.0, 0.0) and not tilt.apply(model, *args).size


def test_malformed_inputs_refused():
    start, origin, logits, x, y, valid = _ragged()
    for a, b, c, d, e in (
        (np.array([0, 3, 3]), origin, logits, x, valid),
        (np.array([0, 4, 1], np.uint64), origin, logits, x, valid),
        (start, -origin, logits, x, valid),
        (start, origin.astype(float), logits, x, valid),
        (start, origin, logits[:-1], x, valid),
        (start, origin, logits, x, np.ones_like(valid)),
        (start, origin, logits, x, valid.astype(int)),
    ):
        with pytest.raises(ValueError):
            tilt.fit(a, b, c, d, y, e)
    duplicate = y.copy()
    duplicate[1] = True
    with pytest.raises(ValueError, match="answer"):
        tilt.fit(start, origin, logits, x, duplicate, valid)
    with pytest.raises(ValueError, match="shrinkage"):
        tilt.fit(start, origin, logits, x, y, valid, deviation_penalty=0)
    with pytest.raises(ValueError, match="width"):
        tilt.apply(tilt.Tilt((0.0,), (), (), ()), start, origin, logits, x, valid)
    with pytest.raises(ValueError, match="coefficients"):
        tilt.Tilt((np.nan,), (), (), ())


def test_synthetic_density_projection_and_original_fallback():
    direct = np.zeros((6, 16))
    direct[[0, 1], 2] = 1
    direct[2, 4] = 1
    menu = choice_model.Menu(
        np.repeat([0, 1], [4, 2]),
        np.array([0, 4]),
        {"direct": direct},
        {"direct": np.zeros((2, 3))},
        np.array([np.nan] * 4 + [2.0, 1.0]),
    )
    tape = {k: np.array([-4.0, -3.0, -1.0, np.nan, -2.0, -1.0], np.float32) for k in density_grade.SOURCES}
    tape["length"] = np.array([4, 4, 4, 0, 4, 4], np.int64)
    tape["native"][0] = -1.0
    design = density_grade.design(menu, tape)
    origin, x, valid = tilt.density_inputs(design, "native")
    np.testing.assert_array_equal(origin, [2, 2, 1, 0, 0, 0])
    np.testing.assert_array_equal(valid, [1, 1, 1, 0, 0, 0])
    assert x.shape == (6, 4)
    np.testing.assert_array_equal(x, design.menu.x["native"][:, 17:])
    z = np.array([0.0, 0.0, 0.0, 0.0, 2.0, 1.0])
    y = np.array([1, 0, 0, 0, 0, 1], bool)
    model = tilt.fit(menu.start, origin, z, x, y, valid)
    assert model.comparisons == (1,)
    out = tilt.apply(model, menu.start, origin, z, x, valid)
    assert out[0] > out[1]
    np.testing.assert_array_equal(out[2:], z[2:])
    with pytest.raises(ValueError, match="density"):
        tilt.density_inputs(design, "direct")
