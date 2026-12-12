from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import observed_withheld_grade as grade


def test_primary_diagnostic_and_objective_contrasts():
    run = grade.event.trial("withheld_ion_issue")
    assert run.PRIMARY == ("topology", "repeat")
    keys = ("paired", "hazard", *grade.event.arms(run))
    pairs = grade.comparisons(keys)
    assert len(pairs) == len(set(pairs)) == 42
    for k in grade.direct.POLICIES:
        for a, b in (
            ("topology", "repeat"),
            ("smooth", "sharp"),
            ("sharp", "repeat"),
            ("topology", "erased"),
        ):
            assert (k + "." + a, k + "." + b) in pairs
    with pytest.raises(ValueError):
        grade.comparisons(keys[:-1])
    with pytest.raises(ValueError, match="development"):
        grade.assess(run, None, None, "test")


def test_changes_against_repeat_ignore_unsupported_rows():
    menu = SimpleNamespace(sid=np.array([[5, 7, 9]] * 3), groups=np.array([[2, 3, 2]] * 3))
    ref = np.array([[0.0, 10.0, 0.0], [10.0, 0.0, 0.0], [0.0, 8.0, 0.0]])
    new = np.array([[10.0, 0.0, 0.0], [0.0, 0.0, 10.0], [10.0, 0.0, 0.0]])
    scores = dict(paired=new, repeat=ref, topology=new)
    slot = np.array([0, 0, 3])
    rows = grade.common.outcomes(scores, menu, slot)
    losses = grade.audit.costs(menu, scores, slot, rows)
    result = grade.describe(np.ones(3, bool), rows, losses, "repeat")
    assert result["retained"] == 2
    base = result["scores"]["topology"]
    assert base["rescued"] == 0
    d = base["vs_repeat"]
    assert d["first_rescues"] == d["first_losses"] == d["cross_rescues"] == 1
    assert d["cross_losses"] == 0
    assert d["within_worse_5"] == d["formula_better_5"] == 1
    assert base["nll"] == pytest.approx(base["formula_nll"] + base["structure_nll"])
    empty = grade.describe(np.array([False, False, True]), rows, losses, "repeat")
    assert empty["scores"]["topology"]["formula_nll"] is None
