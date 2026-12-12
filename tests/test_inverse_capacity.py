"""One spectral energy, independently variable hidden and learned candidate widths."""

import pytest
import torch
from torch.nn import functional as F

from casmi.inverse import capacity, isomer, pair_objective, refit, tower


@pytest.mark.parametrize(
    "arm,width,spectral,latent,count",
    [
        ("replay", 65536, 1024, 256, 87835392),
        ("recurrence", 69632, 1024, 256, 92029696),
        ("wide", 65536, 2048, 256, 189823744),
        ("structure", 65536, 1024, 1024, 99640320),
        ("adaptive", 69632, 2048, 1024, 210803712),
    ],
)
def test_independent_dimensions_and_checkpoint_layout(arm, width, spectral, latent, count):
    with torch.device("meta"):
        model = capacity.make(arm, width)
        clone = capacity.make(arm, width)
        clone.load_state_dict(model.state_dict(), strict=True)
    assert model.mass.shape == (width, spectral)
    assert model.query.weight.shape == (latent, spectral)
    assert model.log_odds.weight.shape == (refit.BITS, spectral)
    assert model.structure[0].weight.shape == (latent, refit.BITS)
    assert sum(p.numel() for p in model.parameters()) == count
    assert type(model).candidate is isomer.Isomer.candidate
    assert type(model)._structure_parts is isomer.Isomer._structure_parts
    assert type(model).negative_scores is isomer.Isomer.negative_scores
    with pytest.raises(ValueError):
        capacity.make(arm, width + 1)
    with pytest.raises(ValueError):
        capacity.make("unexpected", width)


@pytest.mark.parametrize("amp", [False, True])
def test_candidate_width_only_preserves_explicit_score_and_optimized_gradients(amp):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(52)
        model = tower.Tower(width=16, spectral=24, hidden=8, channels=(8, 8)).eval()
        ids = torch.tensor([[1, 6, 16], [5, 16, 16], [7, 10, 11], [12, 16, 16]])
        w = torch.tensor([[0.2, 0.5, 0], [0.7, 0, 0], [0.4, 0.5, 0.6], [0.9, 0, 0]])
        bits = (torch.rand(8, 16) > 0.5).float()
        bits[-1].zero_()
        q0, logits0 = model.spectrum(ids, w)
        model = capacity._expand(model, 16).eval()
        q1, logits1 = model.spectrum(ids, w)
    torch.testing.assert_close(q0[:, :16], q1[:, :16], atol=0, rtol=0)
    torch.testing.assert_close(logits0, logits1, atol=0, rtol=0)
    torch.testing.assert_close(q1[:, 16:].norm(dim=1), torch.full((4,), 24.0))
    torch.testing.assert_close(model.candidate(bits)[:, :16], F.normalize(bits))
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        q, _ = model.spectrum(ids, w)
        direct = q @ model.candidate(bits).T
        fast = model.negative_scores(q, bits)
    torch.testing.assert_close(fast, direct, atol=0, rtol=0)
    params = (q, *model.structure.parameters())
    grad = torch.arange(fast.numel()).view_as(fast) / fast.numel()
    expected = torch.autograd.grad(direct, params, grad)
    actual = torch.autograd.grad(fast, params, grad)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=3e-6)
    with torch.random.fork_rng(devices=[]), torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        torch.manual_seed(27)
        losses = pair_objective.objective(
            model.train(),
            ids,
            w,
            bits[:4],
            torch.tensor([0, 0, 1, 1]),
            torch.tensor([True, True, True, False]),
            bits[4:],
            torch.tensor([0, 0, 1, -1]),
            torch.zeros(4),
        )
    losses[0].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.structure[0].weight.grad[8:].norm() > 0
    assert model.query.weight.grad[8:].norm() > 0
