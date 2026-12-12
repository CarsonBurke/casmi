import numpy as np
import pytest

from scripts.discovery import observed_scan_mean_grade as grade


@pytest.mark.parametrize("arm", grade.REPEATS)
def test_complete_ledger_before_opening_labels(monkeypatch, arm):
    current = grade.event.trial(grade.TRIAL)
    reference = grade.event.trial(grade.previous.TRIAL)
    reports = {r: dict(owners=r, rows=[r]) for r in grade.event.ROLES}

    def scores(trial):
        return {
            r: {p: np.zeros((len(grade.event.arms(trial)), 2, 4), np.float32) for p in grade.direct.POLICIES}
            for r in grade.event.ROLES
        }

    old, new = scores(reference), scores(current)
    monkeypatch.setattr(
        grade.direct,
        "load",
        lambda trial, *_: (new if trial is current else old, dict(reports=reports)),
    )
    grade.check(current)
    new["history"]["products"][grade.issue.MODELS.index(arm), 1, 3] = -0.0
    with pytest.raises(ValueError, match="misaligned path"):
        grade.check(current)
    with pytest.raises(ValueError, match="unexpected"):
        grade.assess(current, "test")


def test_attribution_exact_with_interactions_and_two_outcomes_per_query():
    rng = np.random.default_rng(4532)
    values = {k: rng.uniform(size=(2, 8)) for k in grade.issue.MODELS}
    results = grade.attribute(values)
    for k, (s, q, a, f) in grade.STAGES.items():
        u, v = results[k + ".quality"]
        y, z = results[k + ".assignments"]
        assert np.allclose(u - v + y - z, values[f] - values[s])
        assert np.allclose(u - v, (values[q] - values[s] + values[f] - values[a]) / 2)
    assert len(grade.common.comparisons(grade.event.trial(grade.TRIAL), grade.issue.PAIRS)) == 36
