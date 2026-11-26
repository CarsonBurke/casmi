import torch

from casmi.omni.contracts import Scores, Units
from scripts.path_ion_fit.network import ConditionedPathLaw, hard_slate_loss, parent_formula


def test_hard_slate_mines_served_rivals_and_cancels_gradient_of_static_offsets():
    live = torch.ones(1, 2, 64, dtype=torch.bool)
    unit = Units(torch.tensor([2]), torch.tensor([64]), torch.tensor([[0, 1]]),
                 torch.arange(64)[None], torch.ones(1, 2, dtype=torch.bool),
                 live, live, torch.zeros(1, 64), None)
    ll = torch.zeros(1, 2, 64)
    ll[0, 0, 42:50] = 3.
    ll[0, 1, 50:58] = 3.
    ll.requires_grad_()
    score = Scores(ll, torch.ones_like(ll), None)
    value = hard_slate_loss(score, unit, torch.tensor([[610., 420.]]))
    grad, = torch.autograd.grad(value, ll)
    assert torch.all(grad[0, 0, 42:50] > 0)
    assert torch.all(grad[0, 1, 50:58] > 0)
    assert grad[0, 0, 42] > grad[0, 1, 50] * 7
    assert torch.allclose(grad.sum(1), torch.zeros(1, 64))
    assert grad[0, 0, 60] == 0


def test_conditioned_path_law_keeps_transitions_and_padding_separate():
    model = ConditionedPathLaw(4, 8)
    frag = torch.randn(2, 4)
    acq = torch.randn(2, 4)
    index = torch.tensor([0, 1, 0, 0])
    pair_row = torch.arange(4)
    row_scan = torch.tensor([0, 0, 1, 1])
    transition = torch.randn(model.items.out_features, 5)
    with torch.no_grad():
        model.film.weight.copy_(torch.full_like(model.film.weight, .1))
    out = model.packed_rates(frag, acq, transition, index, pair_row, row_scan)
    assert not torch.allclose(out[0], out[2])
    assert out[0].std() > 0 and (out[-1] == 0).all()
    out[:-1].mean().backward()
    assert torch.isfinite(model.film.weight.grad).all()
    assert model.film.weight.grad.abs().sum() > 0


def test_parent_formula_follows_packed_lengths():
    assert parent_formula({"m_formulas": torch.tensor([3, 2, 4, 0])}).tolist() == [2, 4, 8, 8]
