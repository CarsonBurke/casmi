from types import SimpleNamespace

import pytest
import torch

from casmi.training import EMA, GraphedUpdate, anchored_l2, make_optimizers, set_lr_scale


def test_anchored_l2_preserves_loss_and_gradient_to_rounding():
    a = (torch.linspace(-1, 1, 35).reshape(7, 5).requires_grad_(), torch.zeros(5).requires_grad_())
    b = (a[0].detach().mul(0.97).requires_grad_(), a[1].detach().clone().requires_grad_())
    original = torch.stack(torch._foreach_norm(torch._foreach_sub(a, b))).square().sum().mul(0.5)
    new = anchored_l2(a, b)
    assert torch.equal(original, new)
    old_grad = torch.autograd.grad(original * 0.01, (*a, *b))
    new_grad = torch.autograd.grad(new * 0.01, (*a, *b), create_graph=True)
    for actual, expected in zip(new_grad, old_grad, strict=True):
        torch.testing.assert_close(actual, expected, atol=0.0, rtol=2e-7)
    second = torch.autograd.grad(new_grad[0].sum(), a[0])[0]
    torch.testing.assert_close(second, torch.full_like(second, 0.01), atol=0.0, rtol=0.0)


def _optimizer_pair(device: str):
    cfg = SimpleNamespace(optimizer="normuon", muon_lr=0.02, muon_wd=0.05, lr=1e-3, weight_decay=0.01)
    models = [
        torch.nn.Sequential(torch.nn.Linear(24, 16), torch.nn.Linear(16, 8), torch.nn.Linear(8, 1)).to(device)
        for _ in range(2)
    ]
    models[1].load_state_dict(models[0].state_dict())
    runs = []
    for model in models:
        params = list(model.parameters())
        # Include distinct NorMuon rates, decay groups and a conditional AdamW parameter.
        hidden = [model[0].weight, model[1].weight] if device == "cuda" else []
        opts = make_optimizers(model, hidden or [model[0].weight], cfg,
                               lr_scale={id(model[1].weight): 0.5})
        if device == "cpu":
            # The test also exercises Eager behavior with capturable AdamW in
            # the CPU-only runner, where that flag's CUDA assertion is unused.
            from casmi.optim import _normuon_update
            opts[0]._normuon_step = _normuon_update
            for g in opts[1].param_groups:
                g["capturable"] = False
        runs.append((params, opts, EMA(params, decay=0.995)))
    return runs


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_update_matches_original_optimizer_states_and_skipped_gradient(device):
    (old_p, old_opts, old_ema), (new_p, new_opts, new_ema) = _optimizer_pair(device)
    step = GraphedUpdate(new_p, new_opts, new_ema, 0.15)
    norm_snapshot = []
    for i in range(6):
        grads = [torch.cos(torch.arange(p.numel(), device=device) + i).reshape_as(p) for p in old_p]
        if i == 4:
            grads[-1] = None
        for a, b, g in zip(old_p, new_p, grads, strict=True):
            a.grad = None if g is None else g.clone()
            b.grad = None if g is None else g.clone()
        scale = (i + 1.0) / 6.0
        expected = torch.nn.utils.clip_grad_norm_(old_p, 0.15)
        set_lr_scale(old_opts, scale)
        for opt in old_opts:
            opt.step()
            opt.zero_grad(set_to_none=True)
        old_ema.update()
        actual = step(scale)
        norm_snapshot.append((actual, expected))
        assert all(p.grad is None for p in new_p)
        for a, b in zip(old_p, new_p, strict=True):
            torch.testing.assert_close(a, b, atol=0.0, rtol=0.0)
    if device == "cuda":
        assert step._graph is not None
    for actual, expected in norm_snapshot:
        torch.testing.assert_close(actual, expected, atol=0.0, rtol=0.0)
    for a, b in zip(old_ema.avg, new_ema.avg, strict=True):
        torch.testing.assert_close(a, b, atol=0.0, rtol=0.0)
    assert torch.equal(old_ema.n, new_ema.n)
    for a, b in zip(old_opts, new_opts, strict=True):
        old_state, new_state = a.state_dict()["state"], b.state_dict()["state"]
        assert old_state.keys() == new_state.keys()
        for key in old_state:
            torch.testing.assert_close(old_state[key], new_state[key], atol=0.0, rtol=0.0)
