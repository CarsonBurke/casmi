"""Only actual displaced leaders count, even when multiple witnesses share an owner."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import path_alias_grade as audit


def fixture():
    panel = SimpleNamespace(
        width=4,
        target=np.array([0, 1, 2, 4]),
        left=np.array([0, 0, 5, 5, 10]),
        right=np.array([1, 2, 4, 6, 9]),
        groups={
            "same": np.ones(5, bool),
            "exact": np.array([False, True, True, True, False]),
        },
        criteria={
            k: np.zeros(5, bool)
            for k in ("chain_only", "ring_only", "typed_only", "truth_only", "rival_only", "both")
        },
    )
    panel.criteria["split"] = np.array([False, True, True, False, False])
    panel.criteria["equal"] = ~panel.criteria["split"]
    panel.criteria["truth_only"] = np.array([False, True, False, False, False])
    panel.criteria["rival_only"] = np.array([False, False, True, False, False])
    panel.criteria["ring_only"] = panel.criteria["split"]
    m = SimpleNamespace(names=("x", "y"), first=np.array([[0, 2], [2, 1], [2, 3], [0, 1]]))
    return panel, m


def test_reversals_only_for_actual_leader():
    panel, m = fixture()
    result = audit.changes(m, panel, (("x", "y"), ("y", "x")))
    xy, yx = result["x - y"], result["y - x"]
    assert xy["all"] == [2, 1]
    assert xy["same"] == xy["exact"] == [1, 1]
    assert xy["exact_split"] == xy["exact_truth_only"] == [1, 0]
    assert xy["exact_equal"] == [0, 1]
    assert xy["exact_rival_only"] == [0, 0]
    assert all(yx[k] == v[::-1] for k, v in xy.items())


@pytest.mark.parametrize("case", ["same", "repeat", "owner", "invalid", "outside"])
def test_refuse_invalid_positions(case):
    panel, m = fixture()
    if case == "same":
        panel.right[0] = 0
    if case == "repeat":
        panel.right[0] = 2
    if case == "owner":
        panel.left[0] = 4
    if case == "invalid":
        m.first[-1, 1] = 4
    if case == "outside":
        panel.right[-1], panel.left[-1] = 13, 16
    with pytest.raises(ValueError, match="invalid physical rivals"):
        audit.changes(m, panel, (("x", "y"),))


def test_class_metrics_omit_unavailable_answers_and_keep_ties():
    panel, _ = fixture()
    logits = np.array([[3, 4, 3, 2], [4, 3, 2, 1], [1, 2, 3, 4], [0, 1, 2, 3]], float)
    use = dict(audit.groups(panel))["exact_split"]
    result = audit.grade.comparisons(
        {"x": logits, "y": -logits},
        np.arange(4),
        panel.left[use],
        panel.right[use],
        (("x", "y"),),
        0,
    )
    assert result["owners"] == result["pairs"] == 2
    assert result["scores"]["x"]["pair_auc"] == 0.25
    assert result["scores"]["y"]["pair_auc"] == 0.75
    assert result["turnover"]["x - y"] == dict(wins=0, losses=1, ties=1, changed=1)
