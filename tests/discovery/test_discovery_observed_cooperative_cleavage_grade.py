from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import cooperative_cleavage_issue as issue
from scripts.discovery import observed_cooperative_cleavage_grade as app
from scripts.discovery import observed_matched_grade as grade


def test_sealed_contrasts_and_role_guard(monkeypatch):
    run = app.event.trial(app.TRIAL)
    assert tuple(app.PAIRS[:9]) == tuple(x for x in issue.COMPARISONS if not x[0].endswith("_joint"))
    assert len(grade.comparisons(run, app.ARMS, app.PAIRS)) == 24
    with pytest.raises(ValueError, match="duplicate"):
        grade.comparisons(run, app.ARMS, app.PAIRS + (app.PAIRS[0][::-1],))
    monkeypatch.setattr(grade, "replay", lambda *a: pytest.fail("opened before closure"))
    with pytest.raises(ValueError, match="development"):
        app.assess(run, "test")


@pytest.mark.parametrize("which,key", [(0, "factor"), (0, "cross"), (1, "cross")])
def test_single_bit_control_failure_before_prices(monkeypatch, which, key):
    def load(run, fit, pin):
        n = len(app.event.arms(run))
        rows = {role: dict(owners=role, rows={}) for role in app.event.ROLES}
        effects = {
            role: {p: np.zeros((n, 1, 3), np.float32) for p in grade.direct.POLICIES}
            for role in app.event.ROLES
        }
        if run.name == app.ANCHORS[which].name:
            effects["prospective"]["products"][app.event.arms(run).index(key), 0, 1] = -0.0
        return effects, dict(reports=rows)

    monkeypatch.setattr(grade.direct, "load", load)
    monkeypatch.setattr(grade.direct, "prices", lambda *a: pytest.fail("prices"))
    with pytest.raises(ValueError, match="effects"):
        grade.replay(app.event.trial(app.TRIAL), app.FIT, app.PIN, app.ANCHORS)


def toy():
    groups = np.array([[2, 4, 2, 2], [9, 9, 4, -1], [2, 4, 2, 2]])
    z = np.array([[2.0, 0.0, -1.0, 1.0], [1.0, 1.0, 2.0, 0.0], [0.0, 2.0, 1.0, 2.0]])
    menu = SimpleNamespace(groups=groups, sid=groups.copy(), scores=z)
    scores = {k: z.copy() for k in app.ARMS}
    scores["affinity"][:, 0] += 1
    scores["local"][:, 0] -= 1
    return menu, scores, np.array([0, 0, 4])


def test_owner_weight_occupancy_excludes_misses_and_other_groups():
    m, s, t = toy()
    first = np.zeros((3, *m.sid.shape), np.uint32)
    second = first.copy()
    first[1, 0, 2] = 2
    second[2, 0, 3] = 4
    out = app.coverage(m, s, t, first, second)
    assert all(v["pairs"] == v["owners"] == 1 for v in out.values())
    assert out["both"]["preference"]["physical"]["geometry"] == 0.5
    assert out["same_k1_different_k2"]["preference"]["physical"]["local"] == 0.0
    assert out["different_k1"]["preference"]["physical"]["affinity"] == 1.0


def test_symmetric_rival_and_all_owner_effects_have_identical_magnitude_on_reversal():
    m, s, t = toy()
    pairs = app.PAIRS + (("geometry", "affinity"),)
    out = grade.competition(m, s, t, np.arange(3), pairs, draws=32)
    assert out["formula"]["pairs"] == 2
    assert out["structure"]["pairs"] == 3 and out["structure"]["owners"] == 2
    scores = out["structure"]["contrasts"]
    for term in ("all", "symmetric"):
        assert scores["affinity - geometry"]["physical"][term]["simultaneous95"] == [0.5, 0.5]
        assert scores["geometry - affinity"]["physical"][term]["delta"] == -0.5
        assert scores["affinity - local"]["physical"][term]["delta"] == 1.0
