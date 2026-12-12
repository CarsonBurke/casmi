from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import fragment_lineage_issue as trial
from scripts.discovery import observed_fragment_lineage_grade as app


def test_roles_and_contrasts_are_sealed_before_opening(monkeypatch):
    run = app.event.trial(app.TRIAL)
    assert len(app.grade.comparisons(run, app.ARMS, app.PAIRS)) == 14
    assert tuple(p for p in trial.COMPARISONS if not p[0].endswith("_joint")) == app.PAIRS
    monkeypatch.setattr(app.grade, "replay", lambda *a: pytest.fail("opened before closure"))
    with pytest.raises(ValueError, match="development"):
        app.assess(run, "test", "")


@pytest.mark.parametrize("which,arm", [(0, "geometry"), (0, "like"), (0, "factor"), (1, "factor")])
def test_signed_zero_fails_control(monkeypatch, which, arm):
    def load(run, fit, pin):
        n = len(app.event.arms(run))
        doc = {role: dict(owners=role, rows={}) for role in app.event.ROLES}
        x = {
            role: {p: np.zeros((n, 1, 2), np.float32) for p in app.grade.direct.POLICIES}
            for role in app.event.ROLES
        }
        if run.name == app.ANCHORS[which].name:
            x["history"]["full"][app.event.arms(run).index(arm), 0, 0] = -0.0
        return x, dict(reports=doc)

    monkeypatch.setattr(app.grade.direct, "load", load)
    monkeypatch.setattr(app.grade.direct, "prices", lambda *a: pytest.fail("prices before controls"))
    with pytest.raises(ValueError, match="effects"):
        app.grade.replay(app.event.trial(app.TRIAL), app.FIT, "", app.ANCHORS)


def test_secondary_membership_splits_chain_and_ring_on_same_peak():
    hits = np.array([[31, 0], [31, 64], [31, 0], [32, 32], [95, 96], [95, 64]], np.uint8)
    off = np.array([0, 3, 6], np.int32)
    split = app.separated(off, hits)
    assert split.tolist() == [[[2**31, 0], [0, 1], [0, 0]], [[2**31, 0], [0, 0], [0, 2**31]]]
    hits[0, 0] = 96
    with pytest.raises(ValueError, match="invalid secondary"):
        app.separated(off, hits)


def test_recover_ordered_adjacency_with_duplicates_gaps_and_tiles():
    selected = np.array([1, 0, -1, 2], np.int32)
    off = np.array([0, 2, 2, 3, 4], np.int32)
    first = np.array([[3, 0], [55, 0], [10, 0], [95, 0]], np.uint8)
    extra = np.array([0, 1, 3, 3, 5], np.int32)
    second = np.array([[40, 0], [42, 0], [26, 0], [91, 0], [11, 0]], np.uint8)
    starts = np.array([0, 5, 7], np.int32)
    pairs = np.array([[0, 1], [0, 1], [2, 0], [0, 2], [4, 3], [1, 2], [3, 2]], np.uint16)

    def actual():
        return app.signatures(selected, 2, starts, pairs, off, first, extra, second)

    out = actual()
    expected = np.zeros_like(out)
    for row, kind, a, b in (
        (1, 0, 3, 55),
        (1, 2, 40, 3),
        (1, 1, 3, 40),
        (0, 3, 26, 42),
        (2, 1, 95, 91),
        (2, 3, 11, 91),
    ):
        code = 96 * a + b
        expected[row, kind, code // 64] |= np.uint64(1 << (code % 64))
    np.testing.assert_array_equal(out, expected)
    pairs[-1, 1] = 0
    with pytest.raises(ValueError, match="different primary"):
        actual()
    pairs[-1, 1] = 5
    with pytest.raises(ValueError, match="outside tile"):
        actual()


def test_membership_partitions_firsts_and_ties():
    ids = np.array([[1, 1, 1, 1, 2], [1, 1, 2, -1, -1]])
    menu = SimpleNamespace(sid=ids, groups=ids, scores=np.zeros_like(ids, dtype=float))
    target = np.array([0, 5])
    first = np.zeros((3, 2, 5), np.uint32)
    first[0, 0, 1] = 1
    split = np.zeros((2, 3, 2, 5), np.uint32)
    split[0, 0, 0, [0, 2]] = 1
    split[1, 0, 0, 3] = 1
    masks = app.subsets(menu, target, first, split)
    assert masks["both"].sum() == 2 and masks["matched"].sum() == 1
    assert masks["chain_ring_different"][0, 3] and masks["different_k1"][0, 1]
    scores = {k: menu.scores.copy() for k in app.ARMS}
    scores["lineage"][0, 0] = 1
    scores["geometry"][0, 2] = 1
    rows = {k: dict(top=v.argmax(1)) for k, v in scores.items()}
    report = app.compare(masks["matched"], menu, scores, target, rows)
    assert report["first"]["geometry"] == dict(rescues=1, losses=0)
    assert report["posterior"]["geometry"]["lineage_wins"] == 1
    assert report["physical"]["erased"]["preference"] == 0.5


def test_named_reference_without_cross():
    sid = np.array([[4, 1], [2, 1]])
    menu = SimpleNamespace(sid=sid, groups=np.zeros_like(sid))
    z = {
        "paired": np.array([[2.0, 1.0], [1.0, 2.0]]),
        "geometry": np.array([[1.0, 2.0], [1.0, 2.0]]),
        "lineage": np.array([[2.0, -2.0], [1.0, 2.0]]),
    }
    rows = app.grade.common.outcomes(z, menu, np.array([0, 1]))
    loss = {k: (v["nll"], np.zeros(2)) for k, v in rows.items()}
    report = app.protocol.describe(np.ones(2, bool), rows, loss, (("lineage", "geometry"),))
    assert report["scores"]["lineage"]["vs_geometry"]["first_rescues"] == 1
    assert report["decisions"]["lineage - geometry"]["first_rescues"] == 1
