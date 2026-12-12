from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from test_joint_forward_pairformer_v33 import _make_joint_model
from test_joint_forward_pairformer_v33 import toy_world as toy_world

from casmi.v33 import joint_forward_pairformer as joint
from casmi.v33.grad_budget import GradBudget
from scripts.v33 import train_joint_v33 as trainer


def test_activation_policy_handles_real_shape_tail_and_charges_shared_budget():
    def cascade(budget, slots, flex=True):
        return budget.cascade(3, slots=slots, width=256, heads=8, ffn_mult=4, mixed=True, flex=flex)

    def energy(budget, pairs):
        return budget.energies(4, pairs=pairs, width=256, items=64, mixed=True)

    typical = GradBudget(1024 << 20)
    assert cascade(typical, 16384) == 3
    assert energy(typical, 32768) == 0
    # Splitting the gradient pass never creates a fresh allowance.
    assert cascade(typical, 16384) == 0
    tail = GradBudget(1024 << 20)
    assert cascade(tail, 262144) == energy(tail, 524288) == 0
    assert cascade(tail, 16384, flex=False) == 0
    partial = GradBudget(512 << 20)
    assert cascade(partial, 16384) == 1
    assert energy(partial, 24576) == 1
    assert 0 <= partial.remaining < (512 << 20)
    with pytest.raises(ValueError, match="nonnegative"):
        GradBudget(-1)


def test_activation_cli_is_opt_in(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    base = [
        "--forward-ckpt",
        "unused",
        "--spectra-store",
        "unused",
        "--train-bags",
        "unused",
        "--out-dir",
        "unused",
    ]
    parser = trainer.build_arg_parser()
    assert trainer.build_configs_from_args(parser.parse_args(base))[1].grad_reuse_bytes == 0
    for value in (512, 2048):
        cfg = trainer.build_configs_from_args(parser.parse_args([*base, "--grad-reuse-mib", str(value)]))[1]
        assert cfg.grad_reuse_bytes == value << 20
    with pytest.raises(ValueError, match="grad_reuse_bytes"):
        trainer.build_configs_from_args(parser.parse_args([*base, "--grad-reuse-mib", "-1"]))


@pytest.mark.parametrize("mode", ["full", "hybrid_miss", "hybrid_no_truth"])
@pytest.mark.parametrize("bf16", [False, True])
def test_dynamic_retention_preserves_every_joint_gradient_and_releases_between_calls(
    toy_world, monkeypatch, mode, bf16
):
    k = 6 if mode == "full" else 1
    model = _make_joint_model(len(toy_world["adducts"]), k_grad=k, dropout=0.07)
    fwd = model.forward_model
    fwd.cfg = replace(fwd.cfg, checkpoint_energies=True, checkpoint_cascade=True)
    bag = toy_world["bags"][0]
    if mode == "hybrid_no_truth":
        bag = replace(bag, target=-1)

    # Keep the real sampler and its weights. Give slot one a strictly higher
    # selection score to exercise the missed-target pass on either precision.
    sample = joint._sample_k_grad_rows

    def select(scores, valid, **kwargs):
        forced = torch.zeros_like(scores)
        forced[:, 1] = 1
        chosen, weights = sample(forced, valid, **kwargs)
        assert chosen[:, 1].all() and chosen.sum() == valid.shape[0]
        return chosen, weights

    monkeypatch.setattr(joint, "_sample_k_grad_rows", select)
    scoring = joint.score_bag_candidates_differentiable
    calls = []

    def note(*args, **kwargs):
        calls.append(
            (torch.is_grad_enabled(), kwargs.get("grad_budget"), kwargs.get("likelihood_only", False))
        )
        return scoring(*args, **kwargs)

    monkeypatch.setattr(joint, "score_bag_candidates_differentiable", note)
    replays = []

    def visit(module, inputs):
        replays.append(torch.is_grad_enabled())

    def run(mib):
        model.zero_grad(set_to_none=True)
        model.joint_cfg = replace(model.joint_cfg, grad_reuse_bytes=mib << 20)
        calls.clear()
        replays.clear()
        torch.manual_seed(77)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
            out = model([bag], toy_world["ms"], toy_world["packed"], return_debug=True)
            loss, metrics = joint.joint_v33_loss(out)
        loss.backward()
        grads = {k: v.grad.clone() if v.grad is not None else None for k, v in model.named_parameters()}
        return out, metrics, grads, torch.random.get_rng_state()

    with fwd.frag_set[0].register_forward_pre_hook(visit):
        baseline = run(0)
        assert all(b is None for _, b, _ in calls)
        before = len(replays)
        actual = run(4096)
        assert len(replays) < before
        plans = [b for grad, b, _ in calls if grad]
        assert len(plans) == (2 if mode == "hybrid_miss" else 1)
        assert plans[0] is not None and all(b is plans[0] for b in plans)
        assert all(b is None for grad, b, _ in calls if not grad)
        assert sum(int(aux) for _, _, aux in calls) == int(mode == "hybrid_miss")
        assert 0 < plans[0].remaining < (4096 << 20)
    assert baseline[1] == actual[1] and torch.equal(baseline[3], actual[3])
    for expected, observed in ((baseline[0], actual[0]), (baseline[2], actual[2])):
        assert expected.keys() == observed.keys()
        for name in expected:
            if expected[name] is None:
                assert observed[name] is None
            else:
                assert torch.equal(expected[name], observed[name]), name


def test_partial_energy_retention_replays_only_unkept_heads(toy_world):
    model = _make_joint_model(len(toy_world["adducts"]), k_grad=6)
    fwd = model.forward_model
    fwd.cfg = replace(fwd.cfg, checkpoint_energies=True, checkpoint_cascade=True)
    bag = toy_world["bags"][0]
    spectra = toy_world["packed"]
    # Missing energies activate the full quadrature, independently of lottery
    # draws or the synthetic spectrum's original collision setting.
    spectra = replace(spectra, ce=spectra.ce.copy())
    spectra.ce[bag.scan_ids] = float("nan")
    calls = []

    def visit(module, args):
        calls.append(args[0].shape)

    def run(mib):
        model.zero_grad(set_to_none=True)
        model.joint_cfg = replace(model.joint_cfg, grad_reuse_bytes=mib << 20)
        calls.clear()
        output = model([bag], toy_world["ms"], spectra, return_debug=True)
        loss, _ = joint.joint_v33_loss(output)
        loss.backward()
        grads = {k: x.grad.clone() for k, x in model.named_parameters() if x.grad is not None}
        return loss.detach(), grads, len(calls)

    with fwd.item_hidden_pre[0].register_forward_pre_hook(visit):
        loss, grads, first = run(0)
        selected_loss, selected_grads, second = run(2)
    assert first == 2 * fwd.cfg.n_energies and second == first - 1
    assert torch.equal(loss, selected_loss)
    assert grads.keys() == selected_grads.keys()
    for name, grad in grads.items():
        assert torch.equal(grad, selected_grads[name]), name
