"""Enumerate every possible single-tail draw on a fixed slate."""

from dataclasses import replace

import pytest
import torch
from test_joint_forward_pairformer_v33 import _make_joint_model
from test_joint_forward_pairformer_v33 import toy_world as toy_world

from casmi.v33.bilateral_pairformer import _loo_same_formula_max
from casmi.v33.joint_forward_pairformer import (
    JointForwardPairformerConfig,
    _sample_k_grad_rows,
    joint_v33_loss,
    select_k_grad_indices,
)


def test_same_formula_rival_gradients_exclude_self_even_at_ties():
    x = torch.tensor(
        [[[3, 2], [3, 1], [5, 7], [5, 3], [5, 3], [99, 99], [6, 7]]],
        dtype=torch.float32, requires_grad=True,
    )
    valid = torch.tensor([[True, True, True, True, True, False, True]])
    formula = torch.tensor([[1, 1, 2, 2, 2, 2, 3]])
    same = formula[:, None, :] == formula[:, :, None]
    actual, has = _loo_same_formula_max(x, valid, same)
    # With two equal candidates the leave-one-out maximum is just the other
    # value. It has derivative zero to self even when the values coincide.
    pair = torch.autograd.grad(actual[0, 0, 0], x, retain_graph=True)[0]
    assert pair[0, :2, 0].tolist() == [0.0, 1.0]

    rivals = same & valid[:, :, None] & valid[:, None, :] & ~torch.eye(7, dtype=torch.bool)
    ref = x[:, None].masked_fill(~rivals[..., None], -torch.inf).amax(2)
    ref = torch.where(rivals.any(-1, keepdim=True), ref, x)
    assert torch.equal(ref, actual) and torch.equal(has, rivals.any(-1, keepdim=True))
    probe = torch.arange(x.numel(), dtype=x.dtype).view_as(x)
    torch.testing.assert_close(torch.autograd.grad(actual, x, probe)[0], torch.autograd.grad(ref, x, probe)[0])


def test_weights_follow_per_bag_support_and_default_selection():
    score = torch.tensor([[1, 7, 0, 8, 7, 6, 9], [1, 5, 3, 8, 4, 0, 2]], dtype=torch.float32)
    valid = torch.tensor([[1, 1, 1, 1, 1, 1, 0], [0, 1, 0, 1, 0, 0, 0]], dtype=torch.bool)
    mask, weight = _sample_k_grad_rows(
        score, valid, k_grad=3, k_top_frac=2 / 3, generator=torch.Generator().manual_seed(12), importance=True,
    )
    baseline = select_k_grad_indices(
        score, valid, k_grad=3, k_top_frac=2 / 3, generator=torch.Generator().manual_seed(12),
    )
    assert torch.equal(mask, baseline) and torch.equal(mask, weight > 0)
    assert weight[0, 1] == weight[0, 3] == 1  # stable top-2 even at ties
    assert weight[0].max() == 4 and weight[0, 6] == 0
    assert torch.equal(weight[1], valid[1].float())
    assert torch.equal(weight.sum(-1), valid.sum(-1).float())

    # A two-candidate parity probe may override k_grad to one. Even then
    # every candidate must have positive inclusion probability.
    _, single = _sample_k_grad_rows(
        score, valid, k_grad=1, k_top_frac=1, generator=torch.Generator().manual_seed(12), importance=True,
    )
    assert torch.equal(single.amax(-1), valid.sum(-1).float())

    assert JointForwardPairformerConfig().k_grad_estimator == "subset"
    with pytest.raises(ValueError, match="identical_numerics"):
        JointForwardPairformerConfig(k_grad_estimator="importance_cv", identical_numerics=False)
    with pytest.raises(ValueError, match="k_grad_estimator"):
        JointForwardPairformerConfig(k_grad_estimator="unrecognized")


def _draws(size):
    """Return generators whose first randperm puts every tail row first once."""
    seen = set()
    for i in range(64):
        first = int(torch.randperm(size, generator=torch.Generator().manual_seed(i))[0])
        if first not in seen:
            seen.add(first)
            yield i
        if len(seen) == size:
            return
    raise AssertionError("Missing sampling outcome")


def _grad(module):
    return torch.cat([p.grad.flatten() if p.grad is not None else torch.zeros_like(p).flatten()
                      for p in module.parameters()])


def test_expected_gradient_and_control_variance(toy_world):
    ms, spectra = toy_world["ms"], toy_world["packed"]
    # Enumerate three equiprobable tails for each estimator. Preserve the
    # six-candidate mixed-formula slate and its auxiliary missed-truth pass.
    model = _make_joint_model(len(toy_world["adducts"]), k_total=6, k_grad=4).train()
    model.joint_cfg = replace(model.joint_cfg, k_top_frac=3 / 4)
    bag = toy_world["bags"][0]
    with torch.no_grad():
        low = int(model([bag], ms, spectra)["ll_fwd"].argmin())
    bag = replace(bag, target=low)

    def draw(mode, seed, k=4):
        model.joint_cfg = replace(model.joint_cfg, k_grad_estimator=mode)
        model.zero_grad(set_to_none=True)
        result = model([bag], ms, spectra, k_grad_override=k, generator=torch.Generator().manual_seed(seed))
        loss, _ = joint_v33_loss(result, temperature=0.7)
        loss.backward()
        assert torch.isfinite(loss)
        with torch.no_grad():
            return (result["ll_total"].detach(), loss.detach(), _grad(model.forward_model),
                    _grad(model.pairformer), _grad(model.frag_post_proj))

    full = draw("subset", 0, k=6)
    variances = {}
    for mode in ("subset", "importance", "importance_cv"):
        values = [draw(mode, seed) for seed in _draws(3)]
        for item in values:
            assert torch.equal(item[0], full[0])
            torch.testing.assert_close(item[1], full[1])
            # The judge and bridge train on every row with unit weight.
            assert torch.equal(item[3], full[3])
            assert torch.equal(item[4], full[4])
        grads = torch.stack([item[2] for item in values])
        error = (grads.mean(0) - full[2]).norm() / full[2].norm()
        variances[mode] = grads.var(0, correction=0).sum() / full[2].square().sum()
        if mode == "subset":
            assert error > 0.01
        else:
            assert error < 2e-5
    assert variances["importance_cv"] < variances["importance"]


@pytest.mark.parametrize("context_mode", ["dual_stream", "posthoc_pi_only"])
def test_control_changes_only_the_supervised_backward_path(toy_world, context_mode):
    ms, spectra = toy_world["ms"], toy_world["packed"]
    model = _make_joint_model(len(toy_world["adducts"]), k_grad=2, context_mode=context_mode).train()
    model.joint_cfg = replace(model.joint_cfg, k_grad_estimator="importance_cv", w_aux_nll=0.0)
    bags = toy_world["bags"][:2]
    first = model(bags, ms, spectra, generator=torch.Generator().manual_seed(5))
    t = int(torch.where(~first["is_in_k_grad"][1])[0][0])
    changed = [replace(bags[0], target=-1), replace(bags[1], target=t)]
    second = model(changed, ms, spectra, generator=torch.Generator().manual_seed(5))
    for key in ("ll_phys", "ll_total", "ll_fwd", "is_in_k_grad"):
        assert torch.equal(first[key], second[key])
    assert torch.count_nonzero(second["truth_ll_control"]) == 0
    loss, _ = joint_v33_loss(second, w_aux_nll=0, w_occ_bce=0)
    loss.backward()
    assert 0 < _grad(model.forward_model).norm() < torch.inf
