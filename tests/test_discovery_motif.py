"""Tiny exact checks for conditioning the FIT reader on its own composition."""

import numpy as np
import pytest

from scripts.discovery import motif_bank


@pytest.mark.parametrize("block", [1, 3, 16, 200])
def test_intervals_exhaust_all_groups(block):
    off = np.array([0, 1, 10, 11, 14, 40, 120])
    spans = list(motif_bank.cuts(off, block))
    groups = [i for lo, hi in spans for i in range(lo, hi)]
    assert groups == list(range(len(off) - 1))
    assert all(off[b] - off[a] <= block + np.diff(off).max() for a, b in spans)


def test_certificate_alias_requires_both_physical_rows(monkeypatch):
    from types import SimpleNamespace

    bank = SimpleNamespace(off=np.array([0, 3, 7]), rep_start=np.array([222, 360]))
    monkeypatch.setattr(motif_bank, "ALIASES", ((222, 224), (360, 361)))
    np.testing.assert_array_equal(motif_bank.exceptions(bank), [2, 4])
    monkeypatch.setattr(motif_bank, "ALIASES", ((222, 225),))
    with pytest.raises(ValueError):
        motif_bank.exceptions(bank)


def test_conditional_gradient_matches_inventory_mean_and_ignores_constant_bits():
    import torch

    from casmi.inverse import motif

    prior = torch.tensor([-2.0, 1.0, 0.0, -0.4, 0.7])
    z = prior.repeat(3, 1).requires_grad_()
    y = torch.tensor([[0.0, 1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0, 0.0]])
    k = torch.tensor([[0.0, 0.0, 2.0, 3.0, 4.0], [1.0, 1.0, 0.0, 0.0, 0.0], [3.0, 2.0, 1.0, 0.0, 4.0]])
    n = torch.tensor([4.0, 1.0, 4.0])
    live = torch.tensor([True, True, False])
    result = motif.reference(z, y, prior, k, n, live, balanced=False)
    grad = torch.autograd.grad(result, z)[0]
    expected = torch.zeros_like(grad)
    expected[0, 2:4] = torch.tensor([0.50, -0.25]) / 5
    torch.testing.assert_close(grad, expected)
    assert result.item() == pytest.approx((-np.log(0.5) - np.log(0.75)) / 5)


def test_balanced_keeps_global_supervision_and_normalizes_fisher_budget():
    import torch

    from casmi.inverse import motif

    prior = torch.zeros(4)
    y = torch.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 1.0]])
    k = torch.tensor([[1.0, 1.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    n = torch.tensor([2.0, 1.0])
    z = prior.repeat(2, 1).requires_grad_()
    live = torch.ones(2, dtype=torch.bool)
    scale = motif.weights(k, n, prior, (2, 2))
    expected = 0.5 * torch.sqrt(0.5 / torch.tensor([1.5, 1.25]))
    torch.testing.assert_close(scale[0], expected)
    assert not scale[1].any()
    loss = motif.reference(z, y, prior, k, n, live, balanced=True, channels=(2, 2))
    grad = torch.autograd.grad(loss, z)[0]
    baseline = (0.5 - y) / 8.0
    baseline[0, :3] *= 1 + expected[[0, 0, 1]]
    torch.testing.assert_close(grad, baseline)


def test_composition_controls_are_independent_of_molecular_membership():
    from casmi.chem import ELEMENT_INDEX
    from scripts.discovery import motif_grade as grade

    formula = np.zeros((4, len(ELEMENT_INDEX)), np.int16)
    formula[:, ELEMENT_INDEX["N"]] = [1, 0, 1, 0]
    formula[:, ELEMENT_INDEX["O"]] = [3, 3, 4, 5]
    masks = grade.chemistry(formula)
    np.testing.assert_array_equal(masks["oxygen_rich"], [0, 0, 1, 1])
    np.testing.assert_array_equal(masks["no_nitrogen"], [0, 1, 0, 1])
    np.testing.assert_array_equal(masks["both"], [0, 0, 0, 1])


def test_matched_three_contrasts_keep_missing_owners():
    from scripts.discovery import motif_grade as grade

    family = np.array([3, 3, 6, 8, 18, 18])
    credits = np.zeros((6, 3, 3))
    credits[0, 1] = 1
    credits[1, 2] = 1
    credits[2, 2] = 1
    row = grade.summarize(family, credits)
    assert row["owners"] == 6 and row["families"] == 4
    assert set(row["matched"]) == {
        "conditional - structure",
        "balanced - structure",
        "balanced - conditional",
    }
    for a, b in grade.PAIRS:
        delta = (credits[:, grade.ARMS.index(a)] - credits[:, grade.ARMS.index(b)]).mean(0)
        assert row["matched"][f"{a} - {b}"]["rr25"]["delta"] == pytest.approx(delta[0])
