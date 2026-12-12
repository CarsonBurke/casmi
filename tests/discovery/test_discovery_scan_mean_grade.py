"""The two measurement branches must add to the exact issued outcome contrast."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import scan_mean_grade as audit


def test_context_interaction_uses_both_paths():
    effects = audit.attribution(0.1, 0.2, 0.3, 0.6)
    result = {key: (plus - minus) * factor for key, (plus, minus, factor) in effects.items()}
    assert result == pytest.approx(dict(quality=0.2, assignments=0.3, interaction=0.2))


@pytest.mark.parametrize("mixed", (False, True))
def test_alignment_adds_to_weighted_credit_and_owner_nll(mixed):
    n = 80
    c3 = np.arange(n) >= 40
    arms = audit.trial.ARMS
    rank = np.zeros((n, len(arms) + 1, 1))
    risk = np.ones((n, len(arms), 1))
    for arm, mult in (("complete", 1.0), ("quality_aligned", 0.4), ("assignments_aligned", 0.2)):
        i = arms.index(arm)
        rank[:, i, 0] = np.where(c3, 0.8, 0.1) * mult
        risk[:, i, 0] -= rank[:, i, 0]
    weights = np.where(c3, 0.15, 0.85) / 40 if mixed else np.full(n, 1 / n)
    population = SimpleNamespace(
        metrics=SimpleNamespace(names=(*arms, "structure"), rank=rank, risk=risk),
        masks=dict(c3=c3, v13_C1C2=~c3),
        draws=128,
        family=np.arange(n),
        weight=weights,
    )
    result = audit.effects(population, "", mixed)
    expected = 0.205 if mixed else 0.45
    assert result["alignment_quality"]["rr"][0] == pytest.approx(0.6 * expected)
    assert result["alignment_assignments"]["rr"][0] == pytest.approx(0.4 * expected)
    assert result["alignment_interaction"]["rr"][0] == pytest.approx(0.4 * expected)
    assert result["alignment_quality"]["nll"][0] == pytest.approx(-0.27)
