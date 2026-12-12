"""Literal per-owner likelihoods independent of the ragged training reductions."""

import math

import numpy as np
import pytest

from scripts.v35 import retrieved_reader as reader

# Leading, middle and terminal empty groups. One singleton hit, one singleton
# miss, one two-candidate miss and two hits in different noninitial positions.
START = np.array([0, 0, 3, 3, 4, 6, 6, 7, 11, 11], dtype=np.int64)
TARGET = np.array([-1, 1, -1, 0, -1, -1, -1, 3, -1], dtype=np.int64)


def literal_choice(w, x, start, target):
    loss, grad = 0.0, np.zeros_like(w)
    for i, truth in enumerate(target):
        if truth < 0:
            continue
        # Each logit is relative to the correct key. This also eliminates
        # the unidentifiable per-owner intercept from the gradient exactly.
        options = x[start[i] : start[i + 1]]
        diffs = options - options[truth]
        gaps = [math.sumprod(v, w) for v in diffs]
        peak = max(gaps)
        mass = [math.exp(t - peak) for t in gaps]
        norm = math.fsum(mass)
        loss += peak + math.log(norm)
        for row, p in zip(diffs, mass, strict=True):
            grad += row * (p / norm)
    n = np.count_nonzero(np.diff(start))
    return loss / n, grad / n


def literal_missing(w, x, miss):
    loss, grad = 0.0, np.zeros_like(w)
    for row, outside in zip(x, miss, strict=True):
        sign = -1 if outside else 1
        a = sign * math.sumprod(row, w)
        cost = max(a, 0) + math.log1p(math.exp(-abs(a)))
        loss += cost
        grad += math.exp(a - cost) * sign * row
    return loss / len(x), grad / len(x)


def check_gradient(fun, oracle, w, *args):
    loss, grad = fun(w, *args)
    expected, deriv = oracle(w, *args)
    assert loss == pytest.approx(expected, rel=1e-13, abs=1e-14)
    np.testing.assert_allclose(grad, deriv, rtol=1e-12, atol=1e-14)
    h = 2.0**-17
    numeric = [(fun(w + step, *args)[0] - fun(w - step, *args)[0]) / (2 * h) for step in h * np.eye(len(w))]
    np.testing.assert_allclose(grad, numeric, rtol=1e-8, atol=1e-10)
    return loss


def test_two_losses_reconstruct_owner_likelihood_and_gradients():
    x = ((np.arange(44).reshape(11, 4) ** 2 % 19) - 9) / 4
    gate = np.column_stack([np.ones(5), np.arange(5) / 2, [0, -1, 1, 1, 0]])
    w, u = np.array([0.3, -0.4, 0.6, -0.1]), np.array([-0.7, 0.1, 0.9])
    active = np.flatnonzero(np.diff(START))
    choice = check_gradient(reader.choice_loss, literal_choice, w, x, START, TARGET)
    outside = check_gradient(reader.missing_loss, literal_missing, u, gate, TARGET[active] < 0)
    nll = 0.0
    for i, row in zip(active, gate, strict=True):
        missing = 1 / (1 + math.exp(-math.sumprod(u, row)))
        p = missing
        if TARGET[i] != -1:
            values = np.exp(x[START[i] : START[i + 1]] @ w)
            p = (1 - missing) * values[TARGET[i]] / values.sum()
        nll -= math.log(p)
    assert choice + outside == pytest.approx(nll / len(active), abs=1e-13)


def test_large_equal_logits_and_wrong_confident_signs():
    w = np.array([1.0])
    # logsumexp(s) - s[target] loses log(3) at the first offset in float64.
    x = np.array([[2.0**55], [2.0**55], [2.0**55], [-2000.0], [2000.0]])
    start = np.array([0, 3, 3, 5, 5])
    target = np.array([1, -1, 0, -1])
    cost, g = reader.choice_loss(w, x, start, target)
    assert cost == pytest.approx((math.log(3) + 4000) / 2, abs=1e-11, rel=0)
    # Subtracting a constant feature within each group is legitimate for CE.
    _, centered_g = reader.choice_loss(w, x - np.array([[2.0**55]] * 3 + [[0.0]] * 2), start, target)
    np.testing.assert_allclose(g, centered_g, rtol=0, atol=1e-10)
    logits = np.column_stack([np.ones(4), [-2000.0, 2000.0, -2000.0, 2000.0]])
    miss = np.array([True, False, False, True])
    nll, grad = reader.missing_loss(np.array([0.0, 1.0]), logits, miss)
    assert nll == pytest.approx(1000.0)
    np.testing.assert_allclose(grad, [0.0, 1000.0])


def test_missing_choices_have_no_gradient_and_empty_batches_are_not_estimable():
    w = np.array([0.5])
    x = np.arange(11.0)[:, None]
    loss, grad = reader.choice_loss(w, x, START, np.full_like(TARGET, -1))
    assert loss == 0
    np.testing.assert_array_equal(grad, np.zeros_like(w))
    with pytest.raises(ValueError):
        reader.choice_loss(w, x[:0], np.array([0, 0, 0]), np.array([-1, -1]))
    with pytest.raises(ValueError):
        reader.missing_loss(w, x[:0], np.zeros(0, dtype=bool))


@pytest.mark.parametrize("intercept", [False, True])
def test_fitted_penalty_and_half_event_match_scalar_objective(monkeypatch, intercept):
    from types import SimpleNamespace

    w = np.array([0.75, -0.45])
    n = 13

    def exact(v):
        penalty = 0.5 * reader.RIDGE * sum(a * a for a in v[int(intercept) :])
        if intercept:
            penalty += math.log(2 * math.cosh(v[0] / 2)) / n
        return penalty

    def capture(loss, initial, **options):
        assert options["jac"] is True
        cost, grad = loss(w)
        assert cost == pytest.approx(exact(w), abs=1e-14)
        h = 2.0**-17
        expected = [(exact(w + dx) - exact(w - dx)) / (2 * h) for dx in h * np.eye(len(w))]
        np.testing.assert_allclose(grad, expected, rtol=1e-8, atol=1e-11)
        return SimpleNamespace(x=w, success=True, message="fixture")

    monkeypatch.setattr(reader, "minimize", capture)
    result = reader._fit(lambda v: (0.0, np.zeros_like(v)), 2, n, intercept=intercept)
    np.testing.assert_array_equal(result, w)


def test_only_within_owner_released_evidence_enters_candidate_and_gate():
    names = (
        "s_ret",
        "is_c3",
        "log_p_ppm",
        "log_p_iso",
        "s_analog_mode_a",
        "s_analog_mode_b",
        "s_analog_max_mode_a",
        "s_analog_max_mode_b",
        "max_sim_mode_a",
        "max_sim_mode_b",
        "is_true",
        "owner",
        "pc_lit",
        "c1_score",
        "proposal_route",
    )
    x = ((np.arange(11 * len(names)).reshape(11, -1) ** 2 % 23) - 12) / 16
    x[:, 1] = np.arange(len(x)) % 2
    baseline = reader.features(START, x.copy(), names)
    changed = x.copy()
    # Historical analogue donors were filtered using the answer fingerprint.
    # All six analogue columns must stay out even if present in older input.
    changed[:, 4:] = np.arange(121).reshape(11, 11) * 1e9
    owner = np.repeat(np.arange(len(TARGET)), np.diff(START))
    # Independent shifts of every released continuous channel per owner.
    delta = np.arange(len(TARGET) * 4).reshape(-1, 4)
    delta[:, 1] = 0
    changed[:, :4] += delta[owner]
    after = reader.features(START, changed, names)
    for key in ("key", "outside"):
        observed = getattr(after, key)
        assert np.isfinite(observed).all()
        np.testing.assert_allclose(observed, getattr(baseline, key), atol=1e-12, rtol=1e-12)
    # Changing a single scan's evidence cannot alter any other scan's design.
    changed[1, 0] += 10
    edited = reader.features(START, changed, names)
    np.testing.assert_array_equal(edited.key[owner != 1], after.key[owner != 1])
    keep = np.arange(len(TARGET)) != 1
    np.testing.assert_array_equal(edited.outside[keep], after.outside[keep])
    assert np.any(edited.key[owner == 1] != after.key[owner == 1])
