from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import observed_cross as cross
from scripts.discovery import observed_cross_grade as grade


def geometry():
    groups = np.array([[7, 2, 7, -1], [9, 9, -1, -1], [-1] * 4], np.int32)
    base = np.array([[1.2, 1.3, -1.1, 0], [-7, -9, 0, 0], [0] * 4], float)
    d = np.array([[2, 0.6, 2, 0], [2.5, 5, 0, 0], [0] * 4], np.float32)
    a = np.array([[-0.7, 4.1, -12, 0], [8, 0, 0, 0], [0] * 4], np.float32)
    return groups, base, d, a


def test_probability_factorization():
    groups, base, d, a = geometry()
    z = cross.hierarchy(groups, base, d, a)
    first = np.exp((base + d)[0, :3])
    other = np.exp((base + a)[0, :3])
    prob = other[[0, 2]].sum() / other.sum()
    expected = np.array([prob, 1 - prob, prob])
    expected[[0, 2]] *= first[[0, 2]] / first[[0, 2]].sum()
    np.testing.assert_allclose(z[0, :3], np.log(expected * first.sum()), rtol=0, atol=1e-12)
    np.testing.assert_allclose(z[1:], (base + d)[1:], rtol=0, atol=1e-12)
    assert not z[groups < 0].any()
    assert z[0, :3].argmax() == 1
    assert (base + d)[0, :3].argmax() == 0


def test_bad_virtual_and_native_routing():
    groups, base, d, a = geometry()
    with pytest.raises(ValueError, match="wrong raw score"):
        cross.hierarchy(groups, base, d, a.astype(float))
    with pytest.raises(ValueError, match="padding"):
        cross.hierarchy(groups, base, d, a + 1)
    with pytest.raises(ValueError, match="incoherent"):
        cross.validate(groups, base + d, base + d, base + a)
    with pytest.raises(ValueError, match="incoherent"):
        cross.validate(groups, base + a, base + d, base + a)


def test_each_physical_role_and_anchor_is_required():
    groups, base, d, a = geometry()
    run = SimpleNamespace(name=cross.TRIAL, ARMS=cross.MODELS, PRIMARY=cross.PRIMARY)
    delta = np.stack([a if arm == "integrated" else d for arm in cross.MODELS])
    menus, effects, prices = {}, {}, {}
    for r in cross.event.ROLES:
        menus[r], effects[r], prices[r] = {}, {}, {}
        for p in cross.direct.POLICIES:
            menus[r][p] = SimpleNamespace(groups=groups, sid=groups, scores=base)
            effects[r][p] = delta
            prices[r][p] = {arm: base + (a if arm == "integrated" else d) for arm in cross.ARMS[:-1]}
    result = cross.compose(run, prices, menus, effects)
    assert "hierarchy" not in prices["history"]["full"]
    assert tuple(result["prospective"]["products"]) == cross.ARMS
    prices["history"]["products"]["separated"][0, 1] += 1e-12
    with pytest.raises(ValueError, match="mismatched"):
        cross.compose(run, prices, menus, effects)
    del menus["prospective"]
    with pytest.raises(ValueError, match="incomplete"):
        cross.compose(run, prices, menus, effects)


def test_contrasts_and_exclusion():
    comparisons = grade.comparisons()
    assert len(comparisons) == 62
    for policy in cross.direct.POLICIES:
        for a, b in (
            cross.PRIMARY,
            ("hierarchy", "separated"),
            ("hierarchy", "cross"),
            ("cross", "restricted"),
        ):
            assert (f"{policy}.{a}", f"{policy}.{b}") in comparisons
    with pytest.raises(ValueError, match="wrong development"):
        grade.assess(None, "", "", "test")


def test_conditional_losses_and_charged_miss():
    groups, base, d, a = geometry()
    sid = np.where(groups >= 0, np.arange(4), -1)
    table = SimpleNamespace(groups=groups, sid=sid, positions=sid)
    offers = tuple(np.array(x, dtype=int) for x in ([0], [1], []))
    labels = SimpleNamespace(offered=offers, positions=offers, groups=([7], [9], []))
    z = cross.hierarchy(groups, base, d, a)
    values = {k: base + d for k in cross.ARMS}
    values.update(integrated=base + a, hierarchy=z)
    rows, losses, competing = grade.outcomes(table, labels, values)
    np.testing.assert_array_equal(competing, [True, False, False])
    score = grade.describe(np.ones(3, bool), rows, losses)
    assert score["retained"] == 2
    dec = score["decisions"]["hierarchy - separated"]
    assert dec["rr"] == pytest.approx(-1 / 6)
    assert dec["conditional_nll"] == pytest.approx(0)
    assert dec["group_losses"] == dec["cross_losses"] == 1
    intervals = grade.conditional_intervals(np.array([0, 1, 0]), rows, losses, draws=64)
    pair = intervals["hierarchy - separated"]
    assert pair["total"]["delta"] == pytest.approx(dec["formula_nll"])
    assert pair["structure"]["delta"] == pytest.approx(0)
    assert pair["formula"]["simultaneous95"][1] >= pair["formula"]["delta"]
