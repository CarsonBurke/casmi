from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import observed_innovation_grade as grade
from scripts.discovery import observed_innovation_prices as issue


def test_pairs_respect_formula_support_and_skip_misses():
    g = np.array([[1, 1, 2, -1], [1, 1, 1, 1], [1, 1, 1, 1], [1, 2, 2, -1], [1, 1, 2, 2], [1, 1, 1, 1]])
    scores = np.array(
        [[0.0, 0.0, 1.0, 0.0], [1, 0, 2, 3], [3, 2, 1, 0], [1, 2, 4, 0], [3, 2, 1, 0], [3, 2, 1, 0]]
    )
    u = np.zeros_like(scores)
    u[0, 1] = 2.0
    u[2, 0] = 1.0
    m = SimpleNamespace(groups=g, sid=np.where(g < 0, -1, 0), scores=scores, weighted=u, valid=g >= 0)
    response = np.zeros_like(scores)
    response[0, 0] = 2.0
    response[2, 0] = -0.2
    prices = {k: scores + response for k in ("angular", "conditional", "conditional_off")}
    target = np.array([0, 1, 0, 0, 4, 1])
    classes = np.arange(g.size).reshape(g.shape)
    classes[0, 1] = classes[0, 0]
    results = grade.pair_effects(m, prices, target, classes, (0.5, 0.5, 1.0), "angular")
    assert results["all"]["n"] == 3
    assert results["same"]["n"] == 1
    assert results["same_conflict"]["n"] == 1
    assert results["different_conflict"]["n"] == 1
    assert results["exact"]["n"] == 1
    assert results["all"]["residual_slope"] == pytest.approx(1.0)
    assert results["all"]["comparisons"]["angular"]["favorable"] == 2


def test_unchanged_matched_event_contract():
    run = issue.event.trial(issue.TRIAL)
    assert issue.event.arms(run) == issue.ARMS
    assert run.PRIMARY == issue.PRIMARY and issue.PAIRS[0] == issue.PRIMARY
    arms = tuple(dict.fromkeys(k for pair in issue.PAIRS for k in pair))
    # The raw correction release has five arms. The decision release also
    # contains restored, post-fit interventions of those same weights.
    post = SimpleNamespace(ARMS=arms, PRIMARY=run.PRIMARY)
    assert grade.matched.comparisons(post, arms, issue.PAIRS) == issue.COMPARISONS
    with pytest.raises(ValueError):
        grade.grade("blocked", "0" * 64)
