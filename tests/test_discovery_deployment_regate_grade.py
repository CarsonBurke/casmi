"""Check the observed gate comparison on exact ties, missing positions and replicated prices."""

import itertools

import numpy as np
import pytest

from casmi.inverse import path_marginal
from scripts.discovery import deployment_regate as gate
from scripts.discovery import deployment_regate_grade as grade
from scripts.discovery import deployment_regate_issue as issue


def fixture():
    m = gate.menu(
        dict(
            sid=np.array([[2, 3, 4, -1], [1, 2, 5, 3]], np.int32),
            groups=np.array([[1, 5, 1, -1], [8, 7, 7, 8]], np.int32),
            positions=np.array([[0, 3, 5, -1], [6, 9, 12, 13]], np.int64),
            native=np.array([[5.0, 4.0, 3.0, 0.0], [7.0, 7.0, 7.0, 3.0]], np.float32),
            scores=np.array([[0.8, 0.7, 0.6, 0.0], [0.5, 0.5, 0.5, 0.2]], np.float64),
        )
    )
    slots = np.array([0, 1])
    return m, slots


def test_bounds_enclose_all_unknown_assignments_including_ties():
    m, slot = fixture()
    ix = np.array([[0, -1, 2, -1], [1, -1, -1, 3]])
    given = np.zeros_like(m.scores)
    expected = grade.bounds(m, slot, ix, given)
    assert expected.tolist() == [[0.5, 1.0], [0.25, 1.0]]
    missing = (ix < 0) & m.valid
    all_prices = []
    for x in itertools.product((-3.0, 0.5, 2.0), repeat=3):
        z = m.scores.copy()
        z[missing] = x
        all_prices.append(grade.judge.grade.outcome(m, slot, z)["rr"])
    np.testing.assert_allclose(np.min(all_prices, axis=0), expected[:, 0])
    np.testing.assert_allclose(np.max(all_prices, axis=0), expected[:, 1])
    collapse = grade.bounds(m, slot, gate.overlap(m, m), given)
    point = grade.judge.grade.outcome(m, slot, m.scores)["rr"]
    np.testing.assert_allclose(collapse, np.column_stack((point, point)))
    none = grade.bounds(m, np.array([4, 4]), ix, given)
    assert not none.any()


def test_weight_gradient_is_correct_even_when_activity_changes_the_bonus():
    m, slot = fixture()
    g = grade.pg.geometry(m.groups)
    t = grade.pg.answers(g, slot)
    rng = np.random.default_rng(22)
    change = rng.normal(size=(2, *m.sid.shape)).astype(np.float32)
    change[:, ~m.valid] = 0
    term = m.native.astype(float) * 0.91

    def price(b):
        return path_marginal.prices(m.groups, m.scores + b * term, change)

    score = price(1)
    loss, analytical = grade.cost(g, t, score, term, m.scores + term + change[0] + change[1])

    def value(b):
        return grade.pg.loss(grade.pg.probabilities(g, price(b)), t)

    np.testing.assert_allclose(loss, value(1.0))
    np.testing.assert_allclose(analytical, (value(1.0001) - value(0.9999)) / 2e-4, atol=1e-8)


def test_pack_keeps_response_association_and_frozen_native_price():
    m, _ = fixture()
    base = dict(joint=m.scores, transfer=m.scores * 2, chemical=m.scores * 0.5, physical=m.scores * 0)
    changes = np.zeros((6, 2, *m.sid.shape), np.float32)
    old = {k: (m, base, changes) for k in gate.physical.inputs.POLICIES}
    coeffs = {"joint": 0.5, "transfer": 0.7}
    prices = np.arange(14, dtype=np.float32)
    fixed = issue.project(prices, old, coeffs)
    f = fixed["full"][0]
    np.testing.assert_array_equal(f.native[f.valid], prices[m.positions[m.valid]])
    orders = {k: f for k in gate.ORDERS}
    packed = issue.pack(orders, fixed)
    restored = issue.unpack(packed, old, coeffs)
    assert gate.lock(*restored) == gate.lock(orders, fixed)
    assert issue.shared_control(*restored)["full"] == dict(n=7, error=0.0)
    restored[0]["products"].scores[1, 1] += 0.8
    with pytest.raises(ValueError, match="disagree"):
        issue.shared_control(*restored)


def test_paid_clipped_tie_raises():
    n = 128
    x = np.arange(n)[None].astype(np.int32)
    m = gate.menu(
        dict(
            sid=x,
            groups=x,
            positions=x.astype(np.int64),
            scores=x.astype(float) * 0,
            native=x.astype(np.float32),
        )
    )
    issue.boundary({"native": m}, np.array([0, n]))
    with pytest.raises(ValueError, match="paid tie"):
        issue.boundary({"native": m}, np.array([0, n + 1]))
    m.scores[0, :25] = 1.5e-5
    m.scores[0, 25] = 0.7e-5
    with pytest.raises(ValueError, match="paid tie"):
        issue.boundary({"native": m}, np.array([0, n + 1]))
    m.scores[0, 25] = 0
    issue.boundary({"native": m}, np.array([0, n + 1]))
    m.scores[0, :25] = 0
    m.valid[0, -1] = False
    issue.boundary({"native": m}, np.array([0, n + 1]))


def test_native_channel_addresses_and_derivatives():
    m, slot = fixture()
    raw = np.zeros((3, m.positions.max() + 1), np.float32)
    raw[0, m.positions[m.valid]] = m.native[m.valid]
    raw[1] = np.arange(raw.shape[1])
    raw[2] = raw[0] - raw[1]
    m.contractions = issue.channels(m, issue.split_channels(m, raw))
    g = grade.pg.geometry(m.groups)
    truth = grade.pg.answers(g, slot)
    mask = {"all": np.ones(len(slot), bool)}
    values = grade.channels(g, truth, m.scores, m, 0.9, mask)["all"]
    expected = grade.cost(g, truth, m.scores, m.native.astype(float) * 0.9)[1].mean(0)
    np.testing.assert_allclose(values[3], expected)
    np.testing.assert_allclose(values[2], np.zeros(3))
    m.contractions[0, 0, 0] += 1
    with pytest.raises(ValueError, match="reconstruction"):
        issue.channels(m, m.contractions)
