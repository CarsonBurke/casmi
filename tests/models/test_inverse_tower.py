"""The extra spectral coordinates must reach scoring, with no candidate-side change."""

import pytest
import torch
from torch.nn import functional as F

from casmi.inverse import isomer, pair_objective, refit, tower


def fixture(spectral=16):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(22)
        control = isomer.Isomer("catalogue", width=24, hidden=8, channels=(8, 8)).eval()
        torch.manual_seed(22)
        model = tower.Tower(width=24, hidden=8, spectral=spectral, channels=(8, 8)).eval()
        bits = (torch.rand(9, 16) > 0.5).float()
        bits[-1].zero_()
    ids = torch.tensor([[0, 2, 22], [15, 17, 24], [1, 22, 24], [10, 24, 24]])
    weights = torch.tensor([[0.5, 0.6, 0.7], [0.1, 0.9, 0], [0.8, 0.1, 0], [0.9, 0, 0]])
    return model, control, ids, weights, bits


def test_real_shape_and_no_candidate_cache_growth():
    with torch.device("meta"):
        model = tower.make()
    assert model.mass.shape == (refit.WIDTH, 1024)
    assert model.log_odds.weight.shape == (refit.BITS, 1024)
    assert model.query.weight.shape == (refit.HIDDEN, 1024)
    assert model.structure[0].weight.shape == (refit.HIDDEN, refit.BITS)
    assert model.prior.shape == (refit.BITS,)
    assert model.policy == "catalogue"
    assert type(model).candidate is isomer.Isomer.candidate
    assert type(model)._structure_parts is isomer.Isomer._structure_parts
    with pytest.raises(ValueError):
        tower.Tower(spectral=0)


def test_equal_width_recovers_control_and_widening_preserves_candidate():
    small, ref, ids, weights, bits = fixture(spectral=8)
    torch.testing.assert_close(small.state_dict(), ref.state_dict(), rtol=0, atol=0)
    wide, _, _, _, _ = fixture()
    torch.testing.assert_close(wide.candidate(bits), ref.candidate(bits), rtol=0, atol=0)
    q, logits = wide.spectrum(ids, weights)
    torch.testing.assert_close(wide.spectrum(ids, weights, kernel="bag"), (q, logits))
    torch.testing.assert_close(q[:, :16], 40 * F.normalize(logits - wide.prior))
    torch.testing.assert_close(q[:, 16:].norm(dim=1), torch.full((len(ids),), 24.0))


def test_new_coordinates_separate_a_projected_collision():
    model, _, _, _, bits = fixture()
    # The same first eight coordinates can describe both observations.
    # Route the extra evidence only through the explicit scoring readout.
    ids = torch.tensor([[0], [1]])
    w = torch.ones(2, 1)
    with torch.no_grad():
        model.mass[:2].zero_()
        model.mass[:, 0] = 1
        model.mass[1, -1] = 1
        model.query.weight.zero_()
    shared = model.project(ids, w)[:, :8]
    torch.testing.assert_close(shared[0], shared[1], atol=0, rtol=0)
    rank = model(ids, w, bits)
    assert (rank[0] - rank[1]).std() > 0.1


@pytest.mark.parametrize("amp", [False, True])
def test_sparse_negative_scores_and_gradients_match_reference(amp):
    model, _, ids, w, bits = fixture()
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        q, _ = model.spectrum(ids, w)
        ref = q @ model.candidate(bits).T
        fast = model.negative_scores(q, bits)
    torch.testing.assert_close(fast, ref, atol=0, rtol=0)
    params = (q, *model.structure.parameters())
    upstream = torch.arange(ref.numel(), dtype=torch.float32).view_as(ref) / ref.numel()
    expected = torch.autograd.grad(ref, params, upstream)
    actual = torch.autograd.grad(fast, params, upstream)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=3e-6)


def test_autocast_paired_objective_updates_expanded_directions_and_structure():
    model, _, ids, weights, bits = fixture()
    with torch.random.fork_rng(devices=[]), torch.autocast("cpu", dtype=torch.bfloat16):
        torch.manual_seed(19)
        loss = pair_objective.objective(
            model.train(),
            ids,
            weights,
            bits[:4],
            torch.tensor([1, 1, 2, 1]),
            torch.tensor([True, True, True, False]),
            bits[4:],
            torch.tensor([1, 1, 2, 2, -1]),
            torch.zeros(5),
        )
    assert torch.isfinite(loss).all()
    loss[0].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert all(p.grad[:, 8:].norm() > 0 for p in (model.mass, model.query.weight, model.log_odds.weight))
    assert model.structure[0].weight.grad.norm() > 0
