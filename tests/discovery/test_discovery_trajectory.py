"""Ensure paired effects retain both owner and arm axes under family weighting."""

import numpy as np
import pytest

from scripts.discovery import trajectory_grade as catalogue
from scripts.discovery import trajectory_live_grade as history


def test_contrasts_share_one_hidden_control():
    shifts = np.array([0, 0.01, 0.03, 0.035])
    n = 64
    values = np.stack([0.02 * np.arange(n)[:, None] + shifts * j for j in (1, 2, -1)], axis=-1)
    out = catalogue.primary(np.arange(n) // 2, values, draws=96)
    for key, scale in zip(catalogue.lab.judge.METRICS, (1, 2, -1), strict=True):
        for name, coef in catalogue.DELTA.items():
            target = scale * (shifts @ coef)
            assert out[key][name]["delta"] == pytest.approx(target)
            np.testing.assert_allclose(out[key][name]["simultaneous95"], target, atol=1e-14)
    assert out["rr25"]["interaction"]["delta"] == pytest.approx(-0.005)


def test_family_pair_is_shared_across_menus_and_strata():
    # Two distinct responses per family, with retained and expanded inverses.
    n = 80
    family = np.arange(n) // 2
    masked = np.arange(n) % 2 == 0
    active = family < 37
    values = {
        "polar": np.full(n, 0.2),
        "joint": 0.1 + 0.2 * masked,
        "structure": 0.1 + 0.1 * (family % 2),
        "support": 0.2 * masked,
    }
    rr = {"retained": values, "expanded": {k: 1 - v for k, v in values.items()}}
    docs = history.summarize(family, masked, active, rr, {"near": masked}, draws=128)
    main, alt = docs["retained"], docs["expanded"]
    assert main["mixed"]["joint"] == pytest.approx(0.13)
    assert main["mixed"]["support"] == pytest.approx(0.03)
    assert main["effects"]["joint - support"]["delta"] == pytest.approx(0.1)
    assert main["retained_cohorts"]["near"]["n"] == 37
    for k, v in main["effects"].items():
        assert v["delta"] == pytest.approx(-alt["effects"][k]["delta"])
        np.testing.assert_allclose(
            v["simultaneous95"], -np.asarray(alt["effects"][k]["simultaneous95"])[::-1], atol=1e-14
        )
