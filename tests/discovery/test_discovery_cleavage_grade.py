"""Validate exact coverage diagnostics, negative controls and physical position locking."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import cleavage_grade as g


def physical():
    # Each row is a candidate and each triple is (physical peak, cut, direction).
    events = [
        [(0, 0, 0), (0, 0, 1), (31, 1, 1), (32, 2, 0), (63, 2, 1), (64, 3, 0), (95, 3, 0)],
        [(0, 0, 0), (31, 1, 0), (32, 2, 0), (63, 3, 0), (64, 4, 0), (95, 5, 0)],
        [(0, 0, 0), (0, 0, 1)],
        [],
        [(1, 0, 0), (2, 0, 1)],
        [(1, 0, 0)],
        [(2, 0, 1)],
        [(3, 0, 0)],
        [],
        [],
        [(0, 0, 0), (0, 0, 0)],
        [(0, 0, 0), (2, 0, 1)],
    ]
    off = np.r_[0, np.cumsum([len(x) for x in events])].astype(np.int32)
    hits = np.zeros((off[-1], 8), np.uint8)
    hits[:, :3] = [event for row in events for event in row]
    hits[0, 4:6] = [255, 127]
    index = np.ones((3, 4), np.int32)
    index[0, 3] = 0
    values = np.ones((3, 96, 16), np.float32)
    values[0, :, 5] = np.arange(96) + 500
    values[2, 2, 5] = 0
    return SimpleNamespace(index=index, values=values, hit_off=off, hits=hits)


def test_all_96_bits_cross_scan_multiplicity_and_ambiguity():
    b = physical()
    valid = b.index > 0
    w, f = g.signatures(b, valid)
    assert w[0, 0].tolist() == [0x80000001, 0x80000001, 0x80000001]
    assert np.array_equal(w[0, 0], w[0, 1])
    assert f[0, 0] == g.NONEMPTY | g.MULTIPLE | g.BOTH | g.RAIL | g.REPEATED | g.SELF_CROSS
    assert f[0, 1] == g.NONEMPTY
    assert f[0, 2] == g.NONEMPTY | g.REPEATED | g.SELF_CROSS
    assert f[0, 3] == 0
    assert f[1, 0] == g.NONEMPTY | g.MULTIPLE | g.BOTH | g.COSCAN
    assert f[2, 2] == g.NONEMPTY | g.REPEATED
    assert f[2, 3] == g.NONEMPTY | g.MULTIPLE | g.BOTH
    p = g.population(b, valid, w, f)
    assert p["positions"] == 11 and p["aliases"] == 4
    assert p["opposite_sides_same_scan"] == 1 and p["residual_rail"] == 1


def test_coverage_partition_keeps_empty_and_missing_separate():
    b = physical()
    valid = b.index > 0
    w, f = g.signatures(b, valid)
    peers, cells = g.support(w, f, valid, np.array([0, 0, 0]))
    assert peers[0].tolist() == [False, True, False, False]
    assert cells["equal"].tolist() == [True, False, True]
    assert cells["equal_empty"].tolist() == [False, False, True]
    assert cells["no_private_unique"].tolist() == [False, True, False]
    assert not cells["private"].any()
    _, different = g.support(w, f, valid, np.array([4, 3, 4]))
    assert not different["equal"].any()
    assert different["private"].tolist() == [False, True, False]
    assert not different["no_support"].any()


@pytest.mark.parametrize("bad", ["peak", "scan", "direction", "order", "offset", "padding"])
def test_corrupt_events_rejected(bad):
    b = physical()
    if bad == "peak":
        b.hits[1, 0] = 96
    if bad == "scan":
        b.values[0, 31, 0] = 0
    if bad == "direction":
        b.hits[0, 2] = 2
    if bad == "order":
        b.hits[0, 1] = 1
    if bad == "offset":
        b.hit_off[-1] -= 1
    if bad == "padding":
        b.index[0, 0] = 0
    with pytest.raises(ValueError):
        g.signatures(b, b.index > 0)


def fixture():
    base = g.cleavage_base.Energies(
        "m",
        g.cleavage_base.RECEIVER,
        np.array([[2, 1, 0], [3, -np.inf, -np.inf]], np.float32),
        np.array([[1, -1, 2], [5, -np.inf, -np.inf]], np.float32),
        np.array([0, 2], np.float32),
        np.array([-1, 5], np.float32),
    )
    valid = np.isfinite(base.transfer)
    arms = tuple(reversed(g.ARMS))
    z, o = [], []
    for name in arms:
        original = "joint" if name.endswith("_joint") else "transfer"
        price = getattr(base, original)
        increment = (
            np.array([[0, -5, 1], [1, 0, 0]], np.float32)
            if "paired" in name
            else np.array([[0, 3, 1], [1, 0, 0]], np.float32)
        )
        out = price + increment
        z.append(out)
        odds = g.null_odds(price, getattr(base, original + "_miss"))
        o.append((odds + np.logaddexp.reduce(out.astype(float), axis=1)).astype(np.float32))
    new = SimpleNamespace(menu="m", sha256="p", arms=arms, logits=np.stack(z), miss=np.stack(o))
    return base, new, valid


def test_issuer_order_respected_and_odds_remain_fixed():
    b, t, v = fixture()
    p = g.merge(b, t, "p", "receiver", "m", v)
    fixed = v.copy()
    fixed[0, 1] = False
    assert p.arms == (*t.arms, "transfer", "joint")
    assert np.array_equal(p.logits[-1], b.joint)
    report = g.invariants(p, v, fixed)
    assert report["fixed_rows"] == 1 and report["paired_offset"] == 0
    m = g.stats.evaluate(p, np.array([1, 3]), b.transfer)
    for key in g.ARMS:
        old = "joint" if key.endswith("_joint") else "transfer"
        assert np.allclose(m.probability[:, p.arms.index(key)], m.probability[:, p.arms.index(old)])


@pytest.mark.parametrize("issue", ["support", "reference", "arm", "missing", "odds", "correction", "control"])
def test_no_silent_change_in_base_scores_or_correction_contract(issue):
    b, t, v = fixture()
    paired = t.arms.index("paired")
    fixed = v.copy()
    fixed[0, 1] = False
    if issue == "support":
        t.logits[0, 1, 1] = 1
    if issue == "reference":
        b = SimpleNamespace(menu="changed")
    if issue == "arm":
        t.arms = ("other", *t.arms[1:])
    if issue == "missing":
        t.miss[paired, 1] = np.inf
    if issue == "odds":
        t.miss[paired, 0] += 1
    if issue == "correction":
        t.logits[paired, 0, 1] += 1
    if issue == "control":
        fixed = v
    with pytest.raises(ValueError):
        p = g.merge(b, t, "p", "receiver", "m", v)
        g.invariants(p, v, fixed)


def test_refusal_precedes_any_label_read(monkeypatch):
    b, t, v = fixture()
    monkeypatch.setattr(g.rel_issue, "load_receiver", lambda: SimpleNamespace(sha256="m", valid=v))
    monkeypatch.setattr(g.rel_issue_grade, "attach", lambda _: pytest.fail("opened before validation"))
    with pytest.raises(ValueError):
        g.receiver(t, b, "wrong")
