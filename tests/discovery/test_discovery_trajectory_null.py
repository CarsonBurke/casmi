from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import trajectory_null as t


def test_representative_order_ignores_gaps():
    x, n = t.priorities(1, 17, 8, np.array([0, 17, 19, 20, 22, 24, 25]), 2)
    assert sorted(x) == [18, 21, 23] and n == 3
    np.testing.assert_array_equal(x, t.priorities(1, 17, 8, np.array([17, 19, 20, 22, 24]), 2)[0])


def test_exact_tail_and_selected_exclusion():
    m = SimpleNamespace(sid=np.array([[12, 10, -1], [12, 21, 20]]), groups=np.array([[3, 3, -1], [3, 4, 4]]))
    r = SimpleNamespace(
        group=np.array([3, 3, 4]),
        owner=np.array([0, 1, 1]),
        active=np.ones(3, bool),
        start=np.array([10, 10, 20]),
        size=np.array([6, 6, 2]),
        visible=np.array([5, 5, 2]),
    )
    x = t.draw(m, SimpleNamespace(ids=np.arange(2), routes=r, banned=np.array([11])), {})
    assert sorted(x["sample"][0, :3]) == [13, 14, 15]
    assert sorted(x["sample"][1, :4]) == [10, 13, 14, 15]
    assert np.all(x["sample"][2] == -1)
    m.groups[0, 0] = 2
    with pytest.raises(ValueError):
        t.draw(m, SimpleNamespace(ids=np.arange(2), routes=r, banned=np.array([11])), {})


def test_pack_distinguishes_owners_and_priorities():
    controls = np.array([[1, -1, 6, 1], [9, 7, 8, 4], [1, -1, -1, -1]], np.int32)
    q = np.array([0, 0, 0, 1, 1, 1, 1, 1, 1, 2])
    sid = np.array([1, 2, 6, 1, 3, 5, 8, 9, 14, 1])
    pairs = t.key(q, sid)
    got = t.pack(pairs, controls, 3, 3)
    assert got["q"].tolist() == [0, 1, 1]
    assert got["sid"].tolist() == [[2, 1, -1], [1, 3, 5], [14, 9, -1]]
    assert got["route"][0] == -1 and got["route"][-1] == -9
    assert got["copied"].tolist() == [0, 4]
    assert got["check"].tolist() == [1, 7]


def test_signed_overlap_and_numerical_control():
    from scripts.discovery import trajectory_null_issue as issue

    p = dict(
        check=np.array([1]), copied=np.array([2]), route=np.array([-1, 0, -4]), sid=np.array([44, 30, -1])
    )
    prior = np.array([1, 2, 3, 4], np.float32)
    fresh = np.array([5, 3, 0], np.float32)
    out, stats = issue.restore(p, prior, fresh)
    assert out.tolist() == [1, 5, 4] and stats["known"] == 2
    fresh[1] += 1
    with pytest.raises(ValueError, match="pair controls"):
        issue.restore(p, prior, fresh)


def test_full_inventory_reference_estimators_and_invariance():
    from scripts.discovery import trajectory_null_prices as p

    m = SimpleNamespace(
        sid=np.array([[1, 4, 2, -1], [5, -1, -1, -1]], np.int32),
        groups=np.array([[1, 2, 1, -1], [3, -1, -1, -1]], np.int32),
        scores=np.zeros((2, 4)),
    )
    v = np.array([[1.0, 10.0, 3.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    slot = np.full((3, 16), -1, np.int32)
    slot[0, :2] = [0, 1]
    slot[1] = np.arange(2, 18)
    plan = dict(
        a_owner=np.array([0, 0, 1]), a_group=np.array([1, 2, 3]), a_n=np.array([4, 41, 1]), a_slot=slot
    )
    peer = np.r_[5.0, 7.0, np.ones(16) * 2]
    off = p.references(m, v, plan, "a", peer)
    np.testing.assert_allclose(off["center"], [4.0, 90 / 41, 1.0])
    np.testing.assert_allclose(off["selected"], [2.0, 10.0, 1.0])
    np.testing.assert_allclose(off["unused"], [6.0, 2.0, 1.0])
    assert np.isclose(off["arithmetic"][1], np.log((np.exp(10) + 40 * np.exp(2)) / 41))
    rows, _ = p.prices(m, v, plan, "a", peer)
    z = v.copy()
    z[0, [0, 2]] += 80
    peer[:2] += 80
    other, _ = p.prices(m, z, plan, "a", peer)
    for k in ("center", "arithmetic", "unused", "selected", "four"):
        np.testing.assert_allclose(np.diff(rows[k][0, :3]), np.diff(other[k][0, :3]), atol=1e-10)
