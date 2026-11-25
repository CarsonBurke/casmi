"""Intensity marks use the assigned peaks, physical acquisition and fragment states."""

import math

import torch

from casmi.omni.contracts import EdgeTable
from casmi.omni.intensity import IntensityHead, relative_intensity


def case():
    """Two candidate instances of one scan, then one dummy instance. One structure reverses the marks."""
    batch = {
        "peak_spec": torch.tensor([0, 0, 0, 1, 1, 1, 2, 2]),
        "peak_w": torch.tensor([0.6, 0.3, 0.1, 0.6, 0.3, 0.1, math.nan, math.inf]),
        "inst_spec": torch.tensor([0, 0, 1]),
        "spec_valid": torch.tensor([True, True, False]),
        "u_adduct": torch.tensor([0, 0]),
        "u_ce": torch.tensor([[20.0, 30.0], [math.nan, math.nan]]),
        "u_pmz": torch.tensor([500.0, math.nan], dtype=torch.float64),
    }
    bad = torch.full((8,), math.nan, requires_grad=True)
    table = EdgeTable(peak=torch.tensor([0, 1, 2, 3, 4, 5, 88, 99]),
                      table_row=torch.tensor([0, 1, 2, 2, 1, 0, 99, 99]), iso=torch.tensor([0, 0, 0, 0, 0, 0, 99, 99]),
                      col=torch.tensor([1, 1, 1, 1, 1, 1, 99, 99]), dmz=bad, ppm=bad, gate=bad, log_share=bad,
                      n=torch.tensor(6))
    rows = torch.tensor([[3.0], [1.0], [0.0], [math.nan]], requires_grad=True)
    head = IntensityHead(1, 1, hidden=1)
    with torch.no_grad():
        for p in head.parameters():
            p.zero_()
        head.row[0].weight[0, 0] = 1.0
        head.row[2].weight[0, 0] = 1.0
    return head, rows, table, batch


def test_prediction_precedes_observation_and_prefers_agreed_marks():
    head, rows, table, batch = case()
    initial = head(rows, table, batch)
    order = torch.tensor([2, 1, 0, 5, 4, 3, 6, 7])
    swapped = head(rows, table, batch | {"peak_w": batch["peak_w"][order]})
    torch.testing.assert_close(initial.log_probability, swapped.log_probability, rtol=0, atol=0)
    torch.testing.assert_close(initial.reached, torch.tensor([3.0, 3.0, 0.0]))
    assert initial.score[0] > 0 > initial.score[1]
    assert initial.nll[0] < initial.nll[1]
    torch.testing.assert_close(swapped.score[:2], initial.score[:2].flip(0))
    torch.testing.assert_close(initial.log_probability[:6].view(2, 3).exp().sum(1), torch.ones(2))
    initial.nll[0].backward()
    assert rows.grad is None and table.log_share.grad is None
    assert all(p.grad is not None and p.grad.isfinite().all() for p in head.parameters())
    assert (head.row[2].weight.grad != 0).any()


def test_sparse_support_uniform_baseline_and_translation_invariance():
    peak_spec = torch.tensor([0, 0, 0, 0, 1, 1])
    spec_valid = torch.tensor([True, False])
    support = torch.tensor([True, False, True, False, False, False])
    observed = torch.tensor([0.55, 0.1, 0.25, 0.1, math.nan, math.inf])
    log_height = torch.tensor([4.0, math.nan, 2.0, math.nan, math.nan, math.nan], requires_grad=True)
    score = relative_intensity(log_height, support, peak_spec, spec_valid, observed)
    translated = relative_intensity(log_height + 64.0, support, peak_spec, spec_valid, observed)
    torch.testing.assert_close(score.log_probability, translated.log_probability, rtol=0, atol=0)
    torch.testing.assert_close(score.score, translated.score, rtol=0, atol=0)
    assert score.log_probability[0].exp() > 0.25 > score.log_probability[2].exp()
    torch.testing.assert_close(score.log_probability[:4].exp().sum(), torch.tensor(1.0))
    torch.testing.assert_close(score.log_probability[[1, 3]], torch.full((2,), -math.log(4)))
    score.nll.sum().backward()
    assert log_height.grad.isfinite().all()
    assert (log_height.grad[~support] == 0).all()
    torch.testing.assert_close(log_height.grad.sum(), torch.tensor(0.0), atol=1e-7, rtol=0)


def test_no_credit_for_uniform_marks_or_edge_multiplicity():
    head, rows, table, batch = case()
    with torch.no_grad():
        for p in head.parameters():
            p.zero_()
    # Three real edges for peak 0, two for peak 4, and one for peak 5. First candidate has only one reached peak.
    table = table._replace(peak=torch.tensor([0, 0, 0, 4, 4, 5, 88, 99]))
    out = head(rows, table, batch)
    torch.testing.assert_close(out.reached, torch.tensor([1.0, 2.0, 0.0]))
    torch.testing.assert_close(out.score, torch.zeros(3), rtol=0, atol=0)
    torch.testing.assert_close(out.log_probability[:6], torch.full((6,), -math.log(3)), rtol=0, atol=0)
    torch.testing.assert_close(out.nll, torch.tensor([0.0, math.log(3), 0.0]))


def test_empty_and_one_reached_peak_have_zero_finite_gradient():
    for actual_edges in (0, 1):
        head, rows, table, batch = case()
        out = head(rows, table._replace(n=torch.tensor(actual_edges)), batch)
        torch.testing.assert_close(out.score, torch.zeros(3), rtol=0, atol=0)
        torch.testing.assert_close(out.nll, torch.zeros(3), rtol=0, atol=0)
        torch.testing.assert_close(out.log_probability[:6], torch.full((6,), -math.log(3)), rtol=0, atol=0)
        out.nll.sum().backward()
        assert all(p.grad is not None and torch.equal(p.grad, torch.zeros_like(p.grad)) for p in head.parameters())
