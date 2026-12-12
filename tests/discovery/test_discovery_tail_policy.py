"""Generated Direct menus with known conditional frequencies. No external assets."""

import hashlib
from dataclasses import replace
from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from casmi import metric
from scripts.discovery import decision_calibration as dc
from scripts.discovery import tail_policy as tail
from scripts.v35 import route_value as rv

SOURCE = hashlib.sha256(b"constructed source receipt").hexdigest()


def key(i):
    return "P" * 12 + chr(65 + i // 26) + chr(65 + i % 26)


def model():
    source = np.zeros((2, len(dc.CONTEXT)))
    source[0, 0] = np.log(2.0)
    outside = np.zeros(len(dc.CONTEXT))
    outside[0] = np.log(4.0)
    packet = dc.pack_weights(dc.Calibrator(source, outside, np.zeros((3, len(dc.LOCAL)))))
    return dc.load_weights(packet, hashlib.sha256(packet).hexdigest())


def menu(n=1):
    primary = [(key(i), -i) for i in range(25 + n)]
    writer = [key(200 + i) for i in range(n)]
    union = dict.fromkeys([k for k, _ in primary] + writer)
    return dc.prepare(primary, writer, union, primary_count=len(primary))


def plans(forecasts, costs, budgets):
    digest = tail.fingerprint(forecasts, costs, budgets, source_sha256=SOURCE)
    return tail.allocate(forecasts, costs, budgets, source_sha256=SOURCE, expected_sha256=digest)


def labels(f):
    # Exactly 200 trials each. Truth frequencies stay fixed if forecasts change.
    _, w, t = f.widths
    return f.keys[:25] * 4 + f.keys[25 : 25 + w] * (50 // w) + f.keys[-t:] * (40 // t) + (key(500),) * 10


def grade(f, wide):
    answers = labels(f)
    n = len(f.keys) if wide else sum(f.widths[:2])
    truth = (np.asarray(answers)[:, None] == f.keys[:n]).ravel()
    result = metric.grouped_rr(
        np.arange(len(answers)) * n,
        truth,
        np.tile(f.log_key[:n], len(answers)),
        keys=f.keys[:n] * len(answers),
    )
    assert len(answers) == 200
    return np.nan_to_num(result).mean()


def test_known_frequencies_against_every_purchase_and_paid_rr(capsys):
    forecasts = model().predict({"C": menu(2), "A": menu(), "B": menu(2)})
    costs = {"A": 3, "B": 2, "C": 2}
    values = np.array([[grade(forecasts[k], wide) for wide in (False, True)] for k in "ABC"])
    np.testing.assert_allclose(values[:, 1] - values[:, 0], [0.09, 7 / 150, 7 / 150], atol=1e-14)
    alternatives = [
        (values[np.arange(3), actions].mean(), np.dot(tuple(costs.values()), actions), actions)
        for actions in product((0, 1), repeat=3)
    ]
    result = plans(forecasts, costs, (0, 2, 3, 4, 5, 7))
    for plan in result:
        assert plan.owners == tuple("ABC")
        expected = max(rr for rr, price, _ in alternatives if price <= plan.budget)
        assert plan.selection.spend == np.dot(tuple(costs.values()), plan.selection.actions) <= plan.budget
        assert abs(float(plan.selection.expected_rr) - expected) <= plan.value_error
        literal = []
        for owner, action, issued in zip(plan.owners, plan.selection.actions, plan.emitted, strict=True):
            f = forecasts[owner]
            np.testing.assert_allclose(np.exp(f.log_event), [0.5, 0.25, 0.2, 0.05])
            assert issued == f.rank(wide=bool(action))
            assert len(issued) == len(set(issued)) == 25
            known = {k: k for k in issued}
            literal.extend(metric.reciprocal_rank(issued, answer, known) for answer in labels(f))
        assert np.mean(literal) == pytest.approx(expected, abs=1e-14)
    assert result[0].conversion_regret == 0
    assert result[1].selection.actions == (0, 1, 0)
    assert result[3].selection.actions == (0, 1, 1)
    # Preserve constructed outcomes. Understate the recoverable outside mass
    # for B and C, which makes A look like the sole worthwhile purchase.
    wrong = dict(forecasts)
    for k in "BC":
        wrong[k] = replace(forecasts[k], log_event=np.log([0.50, 0.25, 0.001, 0.249]))
    (mistake,) = plans(wrong, costs, (4,))
    assert mistake.selection.actions == (1, 0, 0)
    paid = np.mean(
        [grade(wrong[k], a) for k, a in zip(mistake.owners, mistake.selection.actions, strict=True)]
    )
    assert float(result[3].selection.expected_rr) - paid == pytest.approx(1 / 900, abs=1e-11)
    with capsys.disabled():
        print(
            "budget, spend, forecast, gain",
            [
                (p.budget, p.selection.spend, float(p.selection.expected_rr), float(p.selection.gain))
                for p in result
            ],
        )
        print(
            "value error and regret caps",
            float(result[3].value_error),
            float(result[3].conversion_regret),
            "wrong allocation paid",
            paid,
        )


def raw_value(f, wide):
    """Exact binary64 expectation from all per-answer positions under metric.place."""
    n = len(f.keys) if wide else sum(f.widths[:2])
    scores = f.log_key[:n]
    value = Fraction(0)
    for score, probability in zip(scores, np.exp(scores), strict=True):
        above, tied = metric.place(scores, score)
        first, count = int(above.sum()) + 1, int(tied.sum())
        credit = sum(Fraction(1, r * count) for r in range(first, min(26, first + count)))
        value += Fraction(float(probability)) * credit
    return value


def test_regret_certificate_when_rounding_changes_decision(capsys):
    a = model().predict({"A": menu()})["A"]
    b = replace(a, log_event=np.log([0.50, 0.25, 0.20 + 1e-14, 0.05 - 1e-14]))
    (plan,) = plans({"B": b, "A": a}, {"A": 1, "B": 1}, (1,))
    assert plan.selection.actions == (1, 0)
    chosen = (raw_value(a, True) + raw_value(b, False)) / 2
    optimum = (raw_value(a, False) + raw_value(b, True)) / 2
    assert 0 < optimum - chosen <= plan.conversion_regret < Fraction(1, 10**10)
    assert abs(chosen - plan.selection.expected_rr) <= plan.value_error
    with capsys.disabled():
        print(
            "near-indifference regret actual, bound", float(optimum - chosen), float(plan.conversion_regret)
        )


def test_cutoff_ties_shared_key_and_preservation_of_missing_mass():
    primary = [(key(i), -min(24, i) if i < 27 else -i) for i in range(30)]
    writer = [key(29), key(200)]
    evidence = dict.fromkeys([k for k, _ in primary] + writer)
    m = dc.prepare(primary * 2, writer * 2, evidence, primary_count=30)
    f = model().predict({"owner": m})["owner"]
    assert f.widths == (28, 1, 2)
    q, err, _ = tail._query(f, 12)
    assert len(q.actions) == 1 and q.actions[0].cost == 12
    (event,) = q.actions[0].events
    assert event.probability == 1
    after = event.after
    assert q.visible.candidates == after.candidates[:29]
    assert [c.key for c in after.candidates[-2:]] == [key(27), key(28)]
    assert q.visible.missing == after.missing + sum(c.probability for c in after.candidates[-2:])
    assert after.missing + sum(c.probability for c in after.candidates) == 1
    assert all(tail.TICKS % c.probability.denominator == 0 for c in after.candidates)
    assert all(c.score == s for c, s in zip(after.candidates, f.log_key, strict=True))
    before, (_, action) = rv.values(q)
    assert action.displacement > 0 and action.promotion == 0
    assert abs(before - raw_value(f, False)) <= Fraction(err, tail.TICKS)
    assert abs(before + action.delta - raw_value(f, True)) <= Fraction(err, tail.TICKS)


def test_subnormal_masses_empty_owners_and_zero_price():
    menus = {
        "a": dc.prepare([], [], {}, primary_count=0),
        "b": dc.prepare([], [key(0)], {key(0): None}, primary_count=0),
        "c": menu(),
    }
    forecasts = model().predict(menus)
    forecasts["b"] = replace(forecasts["b"], log_event=np.array([-np.inf, -744.0, -np.inf, 0.0]))
    assert 0 < np.exp(forecasts["b"].log_key[0]) < np.finfo(float).tiny
    (plan,) = plans(forecasts, dict.fromkeys(menus, 0), (0,))
    assert plan.selection.actions == (0, 0, 1)
    assert plan.emitted[:2] == ((), (key(0),))
    assert plan.selection.spend == 0
    assert (
        abs(plan.selection.expected_rr - sum(raw_value(f, True) for f in forecasts.values()) / 3)
        <= plan.value_error
    )
    forecasts["b"] = replace(forecasts["b"], log_event=np.array([-np.inf, -4000.0, -np.inf, 0.0]))
    assert plans(forecasts, dict.fromkeys(menus, 0), (0,))[0].emitted == plan.emitted


def test_receipt_binds_source_owners_prices_budgets_forecasts_and_order():
    fs = model().predict({"A": menu()})
    f, prices, budgets = fs["A"], {"A": 2}, (5, 3)
    digest = tail.fingerprint(fs, prices, budgets, source_sha256=SOURCE)
    for pred, cost, limits, receipt in [
        (fs, prices, budgets, "a" * 64),
        (fs, prices, budgets[::-1], SOURCE),
        (fs, {"A": 1}, budgets, SOURCE),
        ({"B": f}, {"B": 2}, budgets, SOURCE),
        ({"A": replace(f, keys=f.keys[::-1])}, prices, budgets, SOURCE),
        ({"A": replace(f, log_event=np.log([0.1, 0.4, 0.3, 0.2]))}, prices, budgets, SOURCE),
    ]:
        with pytest.raises(ValueError, match="digest"):
            tail.allocate(pred, cost, limits, source_sha256=receipt, expected_sha256=digest)
    with pytest.raises(TypeError):
        tail.allocate(fs, prices, budgets, source_sha256=SOURCE, expected_sha256=digest, truth=key(0))


def test_untrusted_or_incomplete_forecast_fails_before_allocation():
    f = model().predict({"A": menu()})["A"]
    for bad in [
        replace(f, keys=(f.keys[0],) * len(f.keys)),
        replace(f, keys=("invalid", *f.keys[1:])),
        replace(f, widths=(24, 2, 1)),
        replace(f, widths=(25, 2, 0)),
        replace(f, widths=(26, 0, 1), log_event=np.log([0.3, 0.1, 0.3, 0.3])),
        replace(f, log_event=np.array([0.0, -np.inf, -np.inf, -np.inf])),
        replace(f, log_event=np.full(4, np.nan)),
        replace(f, log_event=f.log_event * 2),
        replace(f, log_given=f.log_given.astype(np.float32)),
        replace(f, log_given=np.zeros(len(f.keys))),
        replace(f, log_given=f.log_given[:-1]),
        (f, key(0)),
    ]:
        with pytest.raises(ValueError):
            plans({"A": bad}, {"A": 1}, (1,))
    for costs in ({}, {"A": 1, "other": 1}, {"A": True}, {"A": -1}, {"A": 0.5}):
        with pytest.raises(ValueError):
            plans({"A": f}, costs, (1,))
    for budgets in ((), (False,), (-1,), (2.0,)):
        with pytest.raises(ValueError):
            plans({"A": f}, {"A": 1}, budgets)
