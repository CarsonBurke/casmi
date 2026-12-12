from types import SimpleNamespace

import numpy as np

from scripts.discovery import cross_grounded_build as build
from scripts.discovery import cross_grounded_issue as issue


def test_crossed_roundtrip():
    owners = np.array(["a", "b", "c"])
    sid = np.array([[2, 1, -1], [2, -1, -1], [7, 9, 3]], np.int32)
    menu = SimpleNamespace(owners=owners, sid=sid, valid=sid >= 0)
    x = SimpleNamespace(
        owners=owners,
        sid=np.array([3, 8, -1, 7, 2, 2, 2, 8, 9], np.int32),
        owner=np.array([2, 0, 1, 2, 0, 2, 1, 0, 1], np.int32),
        slot=np.array([0, 0, 0, 1, 1, 2, 1, 2, 2], np.int32),
        member=np.array([1, 1, 1, 1, 1, 1, 0, 1, 1], bool),
        allowed=np.array([1, 1, 0, 1, 1, 1, 1, 1, 1], bool),
    )
    p = build.plan(x, menu)
    assert len(p.sid) == 5
    old = np.tile((sid + np.arange(3)[:, None] * 100).ravel(), (6, 1)).astype(np.float32)
    y = np.tile(p.sid + p.owner * 100, (6, 1)).astype(np.float32)
    y[:, p.sid == 3] += 1e-3
    out, diagnostic = issue.restore(x, p, old, y)
    assert diagnostic["n"] == 2
    assert out.joint.tolist() == [203, 8, 0, 207, 2, 202, 0, 8, 109]


def test_sparse_ranges_and_sentinel():
    off = np.array([0, 0, 3, 4, 4, 6], np.int32)
    e, loc = build.rows(off, np.array([1, 3, 4]))
    assert e.tolist() == [3, 3, 5]
    assert loc.tolist() == [0, 1, 2, 4, 5]
    d = build.combine([dict(atom_off=e, atom=loc)] * 2)
    assert d["atom_off"].tolist() == [0, 3, 3, 5, 8, 8, 10]
    assert d["atom"].tolist() == loc.tolist() * 2


def test_bridge_address_after_join():
    import pytest

    graph = dict(
        atom_off=np.array([0, 0, 3], np.int32),
        atom=np.zeros(3, np.int32),
        bond_off=np.array([0, 0, 2], np.int32),
        bond=np.array([1 << 8, (2 << 8) + 1], np.int32),
        offsets=np.array([0, 0, 2], np.int32),
        u=np.array([0, 1], np.uint8),
        v=np.array([1, 2], np.uint8),
        mass=np.array([[1.0, 2.0], [2.0, 1.0]], np.float32),
        total=np.array([0.0, 3.0], np.float32),
    )
    build.validate(graph, [8])
    graph["u"][1] = 0
    with pytest.raises(ValueError, match="missing bridge bond"):
        build.validate(graph, [8])


def test_exclusion_reuse_prefers_original_and_preserves_drawings():
    owners = np.array(["a", "b"])
    sid = np.array([[5, -1], [7, 2]], np.int32)
    native = SimpleNamespace(owners=owners, sid=sid, valid=sid >= 0)
    prior = SimpleNamespace(
        owners=owners,
        owner=np.array([1, 0, 0, 0]),
        sid=np.array([4, 5, 6, 8], np.int32),
        valid=np.array([1, 1, 1, 0], bool),
    )
    x = SimpleNamespace(
        owners=owners,
        owner=np.array([0, 0, 0, 1, 1, 1]),
        sid=np.array([5, 6, 8, 4, 6, 2], np.int32),
        member=np.ones(6, bool),
        allowed=np.ones(6, bool),
    )
    plan = build.plan(x, native, prior)
    assert plan.original[plan.restore].tolist() == [0, 6, -1, 4, -1, 3]
    assert list(zip(plan.owner, plan.sid, strict=True)) == [(0, 5), (0, 8), (1, 2), (1, 6)]
    previous = SimpleNamespace(
        names=np.array([9, 5]),
        atom_off=np.array([0, 0, 1, 3], np.int32),
        atom=np.array([7, 8, 9], np.int32),
        bond_off=np.array([0, 0, 0, 1], np.int32),
        bond=np.array([256], np.int32),
        offsets=np.array([0, 0, 0, 1], np.int32),
        u=np.array([0], np.uint8),
        v=np.array([1], np.uint8),
        mass=np.array([[1, 2]], np.float32),
        total=np.array([0, 7, 3], np.float32),
    )
    graph, names, counts = build.inputs(np.array([5]), {}, previous)
    assert graph["atom"].tolist() == [8, 9] and counts["literal"] == 1
    build.validate(graph, names)
