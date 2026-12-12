from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import conditional_cleavage_issue as issue
from scripts.discovery import observed_conditional_cleavage_grade as grade


def test_unissued_roles_and_wrong_contract_fail_before_open(monkeypatch):
    run = grade.event.trial(grade.TRIAL)
    assert len(grade.comparisons(run)) == 30
    assert tuple(grade.PAIRS[:12]) == tuple(x for x in issue.COMPARISONS if not x[0].endswith("_joint"))
    monkeypatch.setattr(grade, "replay", lambda *x: pytest.fail("forbidden"))
    with pytest.raises(ValueError, match="development"):
        grade.assess(run, "test")
    run.PRIMARY = ("posterior", "cross")
    with pytest.raises(ValueError, match="activation"):
        grade.assess(run, "history")


@pytest.mark.parametrize(
    "source,key",
    [(grade.marks.TRIAL, "quality"), (grade.marks.TRIAL, "cross"), (grade.objective.cross.TRIAL, "cross")],
)
def test_direct_replay_rejects_single_bit_and_negative_zero(monkeypatch, source, key):
    def load(run, fit, pin):
        n = len(grade.event.arms(run))
        reports = {r: dict(owners=r, rows={}) for r in grade.event.ROLES}
        effects = {
            r: {p: np.zeros((n, 1, 2), np.float32) for p in grade.direct.POLICIES} for r in grade.event.ROLES
        }
        if run.name == source:
            effects["prospective"]["products"][grade.event.arms(run).index(key), 0, 1] = -0.0
        return effects, dict(reports=reports)

    monkeypatch.setattr(grade.direct, "load", load)
    monkeypatch.setattr(grade.direct, "prices", lambda *x: pytest.fail("before controls"))
    with pytest.raises(ValueError, match="effects"):
        grade.replay(grade.event.trial(grade.TRIAL))


def test_shared_carrier_requires_both_parent_and_declared_adduct():
    batch = SimpleNamespace(
        adduct_id=np.array([1, 1, 2, 1, 1, 1, 1, 2, 1]),
        precursor_mz=np.array([200, 200, 200, 201, 201.003, 300, 300.002, 300, 400]),
        owner_offsets=np.array([0, 1, 3, 5, 8, 9]),
    )
    b = SimpleNamespace(observed=np.array([1, 2, 0, 2, 3, 1]), batch=batch)
    assert grade.shared_carrier(b).tolist() == [False, False, False, False, True, False]
    batch.owner_offsets[-1] = 11
    with pytest.raises(ValueError, match="layout"):
        grade.shared_carrier(b)


def test_empty_missed_and_half_tied_pairs():
    groups = np.array([[2, 4, 2, 2], [9, 9, 4, -1], [2, 4, 2, 2]])
    z = np.array([[2.0, 0.0, -1.0, 1.0], [1.0, 1.0, 2.0, 0.0], [0.0, 2.0, 1.0, 2.0]])
    m = SimpleNamespace(groups=groups, sid=groups.copy(), scores=z)
    scores = {k: z.copy() for k in grade.ARMS}
    scores["posterior"][:, 0] += 1
    scores["reverse"][:, 0] -= 1
    r = grade.preference(m, scores, np.array([0, 0, 4]), np.arange(3), draws=32)
    assert r["formula"]["owners"] == r["structure"]["owners"] == 2
    assert r["structure"]["pairs"] == 3
    for term in ("formula", "structure"):
        arms = r[term]["contrasts"]
        assert arms["reverse"]["physical"]["all"]["delta"] == 1.0
        assert arms["quality"]["physical"]["symmetric"]["delta"] == 0.5
        assert arms["quality"]["physical"]["all"]["simultaneous95"] == [0.5, 0.5]
