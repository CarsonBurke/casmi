import numpy as np
import torch

from casmi.inverse import peak_graph_competition as pg
from scripts.discovery.reader_fit_gap_grade import compare


def test_rank_within_formula_ties_and_missing():
    menu = type(
        "Menu", (), dict(sid=np.array([[2, 1, 4], [3, 4, -1]]), groups=np.array([[1, 1, 2], [4, 4, -1]]))
    )
    out = compare(menu, np.array([[1.0, 1.0, 2.0], [2.0, 1.0, 0.0]]), np.array([1, 3]), np.ones(2, bool))
    assert out["retained"]["n"] == 1
    assert out["retained"]["rr"] == 0.75
    assert out["zero_missing"] == 0.375
    np.testing.assert_allclose(out["retained"]["nll"], np.log(2))


def test_mark_alignment_and_unavailable():
    marks = torch.tensor([[[1.0, 2.0, 5.0], [3.0, 2.0, 6.0], [8.0, 1.0, 0.0]]])
    prices = torch.tensor([[0.0, 0.0, 99.0]])
    diff, summary, logp = pg.competition(
        marks, torch.tensor([[True, True, False]]), prices, torch.tensor([[True, True, False]])
    )
    torch.testing.assert_close(diff, torch.tensor([[[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]))
    torch.testing.assert_close(summary[0, 0], torch.tensor([2.0, 1.0, 2.0, 3.0]))
    torch.testing.assert_close(logp.exp(), torch.tensor([[0.5, 0.5, 0.0]]))


def test_full_model_equivariance_and_gradients():
    torch.manual_seed(20)
    net = pg.Reader(width=64, depth=2)
    peaks = torch.rand(2, 5, 16)
    peaks[..., 5] = torch.tensor([0, 1, 0, 1, 2])
    peaks[:, -1] = 0
    active = torch.tensor([[True, True, True, False], [True, False, True, True]])
    sites = torch.randint(1, 100, (2, 4, 5, 4), dtype=torch.int16)
    prices, mass = torch.randn(2, 4), torch.rand(2, 4, 5)
    assert not net(peaks, sites, mass, prices, active).any()
    with torch.no_grad():
        net.read[-1].weight.normal_(0, 0.1)
    first = net(peaks, sites, mass, prices, active)
    assert not first[~active].any()
    p, q = torch.tensor([3, 1, 0, 2]), torch.tensor([3, 1, 0, 4, 2])
    second = net(peaks[:, q], sites[:, p], mass[:, p][:, :, q], prices[:, p] + 5, active[:, p])
    torch.testing.assert_close(first[:, p], second, atol=3e-6, rtol=3e-6)
    first.sum().backward()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in net.parameters())


def test_blank_observations_remain_in_denominator():
    from scripts.discovery import peak_graph_issue as issue
    from scripts.discovery.peak_graph_inputs import Table

    ions = torch.tensor([[[0.0]], [[1.0]], [[1.0]]])
    index = torch.tensor([[1, 2], [0, 0], [1, 2]])
    assert issue.supported(ions, index).tolist() == [False, False, True]
    table = Table(None, index[:2], ions[:2], None, torch.ones(2, 2))
    deltas, skipped = issue.corrections(pg.Reader(width=64, depth=1), table)
    assert skipped == 2 and all(d.shape == (2, 2) and not d.any() for d in deltas)
