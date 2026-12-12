"""Check attested inference bindings and conditioning on answer availability."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import atom_transport_grade as assay


def test_signed_recipe_and_menu_contract():
    spec = assay.produce.binding("a" * 64)
    assert json.loads(json.dumps(spec)) == spec
    assert spec["spec"] == assay.train.binding()
    assert spec["controls"] == {"atom": "pre_update", "ion": "no_relative_phase", "joint": "self_edges"}


def test_within_formula_denominators(monkeypatch):
    n = 700
    scores = np.tile([0.0, 1.0, 5.0], (n, 1))
    truth = np.zeros_like(scores, bool)
    truth[:649, 0] = True
    ref = assay.grade.Reference(scores, truth, np.arange(n), {"enveda-180": np.ones(n, bool)}, 0.0)
    menu = SimpleNamespace(valid=np.ones_like(truth), groups=np.tile([0, 0, 1], (n, 1)))

    def summarize(role, family, cells, values, pairs):
        assert len(family) == 649
        assert ("joint", "no_relative_phase") in pairs
        return {k: v.mean() for k, v in values.items()}, {}

    monkeypatch.setattr(assay.common, "intervals", summarize)
    updates = dict.fromkeys(assay.issue.ARMS, -8 * scores)
    report = assay.e180(menu, ref, updates, updates, scores)
    assert report["points"]["joint_added"] == 1
    assert report["points"]["council"] == 0.5
    assert report["unconditional"]["joint"] == pytest.approx(649 / 700)
    truth[649, 0] = True
    with pytest.raises(ValueError, match="E180"):
        assay.e180(menu, ref, updates, updates, scores)
