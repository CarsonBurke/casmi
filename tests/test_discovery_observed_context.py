import numpy as np
import pytest
import torch

from scripts.discovery import observed_context as core
from scripts.discovery import observed_context_physical as driver


def test_conservation_original_candidate_axis():
    nets = {name: core.TRAIN.make(name) for name in core.TRAIN.ARMS}
    channels = core.TRAIN.model.CHANNELS
    support = torch.zeros((3, 5, channels))
    support[0, 2] = torch.linspace(0, 1, channels)
    z = torch.arange(len(core.ARMS) * 15, dtype=torch.float32).view(-1, 3, 5)
    y = core.add(nets, z, support)
    assert y.shape == (6, 3, 5)
    assert torch.equal(y[0], z[0]) and torch.equal(y[-1], z[2])
    for i, arm in ((1, "donor"), (2, "context"), (3, "conditional"), (4, "context")):
        exact = nets[arm].conservation(support)
        assert torch.equal(y[i], z[i] + exact)
        assert (exact > 0).sum() == 1
    with pytest.raises(ValueError, match="axes"):
        core.add(nets, z, support[:, :, :-1])


@pytest.fixture
def inputs():
    old = np.arange(16, dtype=np.float32).reshape(2, 2, 4)
    idx = np.array([[0, 3, 4, 0], [0, 0, 0, 0]])
    new = np.ones_like(old) * (idx != 0)
    prior = np.array([[2, 1, -1, -1], [-1, -1, -1, -1]])
    keep = (prior >= 0) | (idx > 0)
    return old, new, prior, keep, idx


def test_exact_reuse_audited_control_and_empty_owner(inputs):
    result, audit = driver.merge(*inputs)
    assert audit["reuse"] == 2 and audit["new"] == 1 and audit["audited"] == 1
    np.testing.assert_array_equal(result[0], [[2, 1, 1, 0], [0, 0, 0, 0]])
    np.testing.assert_array_equal(result[1], [[10, 9, 1, 0], [0, 0, 0, 0]])
    assert audit["maximum"] == [0.0, 8.0]


@pytest.mark.parametrize("bad", ["source", "double", "missing", "padding"])
def test_invalid_virtual_alignment_rejected(inputs, bad):
    old, new, prior, valid, index = inputs
    if bad == "source":
        prior[0, 1] = 7
    if bad == "double":
        index[0, 0] = 1
    if bad == "missing":
        index[0, 2] = 0
    if bad == "padding":
        new[1, 1, 0] = np.nan
    with pytest.raises(ValueError):
        driver.merge(*inputs)


def test_controls_and_matched_base_increments():
    from types import SimpleNamespace

    from scripts.discovery import observed_context_issue as issue

    values = np.arange(12, dtype=float).reshape(2, 2, 3)
    groups = np.array([[3, 4, 5], [2, 2, 1]], dtype=np.int32)
    late = SimpleNamespace(base=values, effects=np.full((3, 3, 2, 3), 0.5, np.float32), groups=groups)
    old = SimpleNamespace(groups=groups)
    new = SimpleNamespace(scores=values[0])
    full = dict(
        base=values[0],
        effects=np.full((3, 2, 3), 1.0, np.float32),
        old=values[1] + 0.5,
        paired=values[0] + 1.0,
    )
    b, c = issue.controls("test", old, new, late, full)
    x = np.ones((3, 2, 3), np.float32)
    prices = issue.decisions(b, c, dict(evidence=x * 2, full=x * 3))
    np.testing.assert_array_equal(prices["joint"][1], values[1] + 2)
    np.testing.assert_array_equal(prices["full"][1], values[0] + 3)
    np.testing.assert_array_equal(prices["transfer"][0], values[0] + 0.5)
    full["old"] = values[0]
    with pytest.raises(ValueError):
        issue.controls("test", old, new, late, full)


def test_crossed_donor_owners_fail():
    from types import SimpleNamespace

    from scripts.discovery import observed_context_issue as issue

    channel = SimpleNamespace(role="history", owners=np.array(["a", "b"]))
    menu = SimpleNamespace(sid=np.ones((2, 3), np.int32))
    channel.values = np.ones((2, 3, 21), np.float32)
    with pytest.raises(ValueError, match="channel"):
        issue.project(
            {}, channel, np.zeros((5, 2, 3), np.float32), "history", "evidence", menu, dict(owners="bad")
        )


def test_grade_matched_contrasts_no_visible_or_missing_credit():
    from types import SimpleNamespace

    from scripts.discovery import observed_context_grade as grade

    pairs = grade.pairs()
    assert len(set(pairs)) == len(pairs) == 40
    with pytest.raises(ValueError):
        grade.run("test")
    menu = SimpleNamespace(
        sid=np.array([[3, 4], [4, 5], [-1, -1]]), groups=np.array([[1, 1], [1, 1], [-1, -1]])
    )
    prices = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
    outcomes = grade.outcomes({"paired": prices}, menu, np.array([1, 2, 2]))
    result = grade.summarize(outcomes, np.ones(3, bool))
    assert result["n"] == 3 and result["retained"] == 1
    assert result["scores"]["paired"]["rr"] == pytest.approx(1 / 6)
    assert result["scores"]["paired"]["nll"] == pytest.approx(np.logaddexp(1, 0))
