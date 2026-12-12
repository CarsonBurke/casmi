"""Host metadata and gradient support on mixed-size, partially supervised batches."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from test_joint_forward_pairformer_v33 import _make_joint_model
from test_joint_forward_pairformer_v33 import toy_world as toy_world

from casmi.v33 import bilateral_pairformer as pf
from casmi.v33 import joint_forward_pairformer as joint
from casmi.v33.async_pack import prepare_joint_inputs
from casmi.v33.sampled_grid import SampledGrid
from casmi.v33.static_batch import candidate_labels, judge_inputs


def test_two_payloads_keep_acquisition_context_and_template_padding_separate(toy_world):
    model = _make_joint_model(len(toy_world["adducts"]))
    jc = model.joint_cfg
    pc = replace(model.pairformer.cfg, ctx_dim=24)
    x, y = toy_world["bags"][:2]
    rich = np.arange(6 * 24, dtype=np.float32).reshape(6, 24)
    x = replace(x, ctx_feat=rich.copy())
    y = replace(joint.take_bag_candidates(y, np.arange(2)), target=-1, ctx_feat=None, templates=None)
    inputs = prepare_joint_inputs([x, y], toy_world["packed"], jc, pc, training=True)
    dev = torch.device("cpu")
    targets, valid, same_formula, cpu_valid = candidate_labels(inputs, 6, dev)
    assert targets.tolist() == [0, -1]
    assert valid.sum(1).tolist() == [6, 2]
    assert torch.equal(valid, cpu_valid) and same_formula[1].sum() == 4
    assert not same_formula[1, 2:].any() and not same_formula[1, :, 2:].any()
    assert targets.untyped_storage().data_ptr() == valid.untyped_storage().data_ptr()
    obs, other = inputs.obs_infos
    # Reuse one measured column as the template for a deliberately distinct
    # proposed absent mass. Its survey precursor and scan must travel with it.
    absent = {
        "abs_" + k: obs["obs_" + k][:1]
        for k in ("mz", "feat", "adduct", "instrument", "ce_norm", "has_ce", "scan_idx", "scan_pmz")
    }
    absent.update(n_abs=1, abs_mz=np.array([179.314159265359]), abs_scan_idx=np.array([1]))
    width = max(obs["n_obs"] + 1, other["n_obs"]) + 2
    packet = judge_inputs(inputs, [absent, {"n_abs": 0}], 6, width, jc, pc, dev)
    assert len({t.untyped_storage().data_ptr() for t in packet.values()}) == 1
    assert all(t.is_contiguous() for t in packet.values())
    assert packet["peak_valid"].sum(1).tolist() == [obs["n_obs"] + 1, other["n_obs"]]
    assert packet["peak_is_absent"].sum() == 1
    i = obs["n_obs"]
    assert packet["peak_scan_id"][0, i] == 1
    assert packet["peak_mz"][0, i] == torch.tensor(absent["abs_mz"][0], dtype=torch.float32)
    assert packet["peak_w_safe"][0, i] == 0
    assert not packet["tmpl_valid"][1].any()
    assert packet["tmpl_valid"][0].any()
    assert torch.equal(packet["extra_phys"][0, :, :2], torch.from_numpy(x.cand_phys_extra[:, :2]))
    assert torch.count_nonzero(packet["extra_phys"][:, :, 2:]) == 0
    assert np.array_equal(x.ctx_feat, rich)
    rich[:, 12:19] = rich[:, 23:24] = 0
    assert torch.equal(packet["ctx_feat"][0], torch.from_numpy(rich))
    assert torch.count_nonzero(packet["ctx_feat"][1]) == 0


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("tail", [(), (5,), (5, 7), (5, 0)])
def test_compact_backward_skips_unselected_rows_and_preserves_importance(weighted, tail):
    mask = torch.tensor([[1, 0, 1, 0, 1], [0, 0, 1, 0, 0], [0] * 5], dtype=torch.bool)
    weight = torch.arange(1, 16).reshape(3, 5).float() * mask if weighted else None
    grid = SampledGrid.from_mask(mask.numpy(), weight, mask.device)
    assert grid.width == 3
    value = torch.randn(3, 5, *tail)
    sampled = torch.full((3, 3, *tail), torch.nan)
    sampled.flatten(0, 1).index_copy_(0, grid.compact, value[mask])
    sampled.requires_grad_()
    assert joint._check_hybrid_grid({"x": value}, {"x": sampled}, mask.numpy(), grid) == (0, 0)
    routed = grid.route(value, sampled)
    assert torch.equal(routed, value)
    adjoint = torch.randn_like(value)
    routed.backward(adjoint)
    expected = adjoint[mask]
    if weighted:
        expected *= weight[mask].view(-1, *([1] * len(tail)))
    assert torch.equal(grid.active(sampled.grad), expected)
    assert sampled.grad[2].count_nonzero() == sampled.grad[1, 1:].count_nonzero() == 0
    if sampled.numel():
        broken = sampled.detach().clone()
        broken[1, 0] += 0.1
        with pytest.raises(RuntimeError, match="divergence"):
            joint._check_hybrid_grid({"x": value}, {"x": broken.requires_grad_()}, mask.numpy(), grid)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_exact_foreach_ema_and_decoupled_decay_with_nonzero_drift(dtype):
    model = torch.nn.ModuleDict({"mol": torch.nn.Linear(13, 11), "head": torch.nn.Linear(11, 5)}).to(dtype)
    model.register_buffer("saved", torch.ones(4))
    anchor = joint.ForwardL2SPAnchor(model, gnn_mult=5.0)
    ema = pf.ModelEMA(model)
    with torch.no_grad():
        for param in model.parameters():
            param.add_(torch.randn_like(param) * 0.3)
        model.saved.add_(2.0)
    reference = {k: v.clone().lerp_(model.state_dict()[k], 1 - 2 / 11) for k, v in ema.shadow.items()}
    ema.update(model)
    assert all(torch.equal(v, reference[k]) for k, v in ema.shadow.items())
    # Freeze a parameter *after* capture. Neither additive nor decoupled
    # anchoring may modify it.
    anchor.params[1].requires_grad_(False)
    expected = []
    for frozen, param, gnn in zip(anchor.refs, anchor.params, anchor.is_gnn, strict=True):
        x = param.detach().clone()
        rate = 1e-5 * 2 * 5 if gnn else 3e-5 * 2
        if param.requires_grad:
            x.add_(frozen.to(x) - x, alpha=rate)
        expected.append(x)
    anchor.decoupled_step(w_l2sp=2, lr_gnn=1e-5, lr_head=3e-5)
    assert all(torch.equal(p, x) for p, x in zip(anchor.params, expected, strict=True))
    assert anchor.relative_drift()["rel_l2_drift_total"] > 0


def test_rival_features_share_groups_without_sharing_gradients_at_ties(monkeypatch):
    B, C, P = 3, 7, 9
    valid = torch.arange(C)[None, :] < torch.tensor([[7], [4], [1]])
    same = torch.ones(B, C, C, dtype=torch.bool)
    same[:, :4, 4:] = same[:, 4:, :4] = False
    x = torch.randint(0, 3, (B, C, P)).float().requires_grad_()
    pp = (x.detach() / 2).clone().requires_grad_()
    matched = (pp > 0.5).float()
    data = (
        x,
        pp,
        x,
        matched,
        pp,
        torch.rand(B, P),
        torch.zeros(B, P, dtype=torch.bool),
        valid,
        torch.ones(B, P, dtype=torch.bool),
        same,
    )

    actual, summary = pf.compute_bilateral_cp_features(*data)
    # Repeat without reusing candidate counts or formula IDs. Keep the full
    # clamp graph and all output fields in the autograd comparison.
    top, sf = pf._loo_max_and_mean, pf._loo_same_formula_max
    counted = []

    def independent(t, cv, formulas, groups=None):
        counted.append(t.shape)
        return sf(t, cv, formulas)

    monkeypatch.setattr(pf, "_loo_max_and_mean", lambda t, cv, count=None: top(t, cv))
    monkeypatch.setattr(pf, "_loo_same_formula_max", independent)
    ref, ref_summary = pf.compute_bilateral_cp_features(*data)
    assert counted == [x.shape] * 3
    probe = torch.randn_like(ref)
    weights = torch.randn_like(summary)
    assert torch.equal(ref, actual)
    assert torch.equal(ref_summary, summary)
    grads = torch.autograd.grad((actual, summary), (x, pp), (probe, weights))
    expected = torch.autograd.grad((ref, ref_summary), (x, pp), (probe, weights))
    for a, b in zip(grads, expected, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_nonempty_and_missed_targets_share_labels_without_cross_stream_gradients():
    model = torch.nn.Linear(2, 4)
    anchor = joint.ForwardL2SPAnchor(model)
    with torch.no_grad():
        model.weight.add_(0.1)
    x = torch.randn(4, 3, requires_grad=True)
    y = torch.randn_like(x, requires_grad=True)
    cv = torch.tensor([[1, 1, 1], [1, 1, 0], [1, 1, 1], [1, 0, 0]], dtype=torch.bool)
    sf = torch.ones_like(cv)[:, :, None].expand(4, 3, 3).clone()
    sf[1, 1, 0] = False
    outputs = dict(
        ll_phys=x,
        delta_phys=x,
        delta_ctx=y,
        ll_total=x + y,
        cand_valid=cv,
        same_formula=sf,
        target=torch.tensor([0, 1, -1, 1]),
    )
    loss, metrics = joint.joint_v33_loss(
        outputs,
        l2sp_anchor=anchor,
        l2sp_mode="additive",
        temperature=0.7,
        residual_l2=0,
    )

    def ref(z):
        union = -torch.nn.functional.log_softmax((z / 0.7).masked_fill(~cv, -1e9), 1)
        return (union[0, 0] + union[1, 1]) / 2 + 0.5 * union[0, 0]

    reference = ref(x.detach() + y) + ref(x) + 2 * anchor.loss()
    assert metrics["loss"] == float(loss.detach())
    assert metrics["l_l2sp"] == float(anchor.loss().detach())
    assert torch.equal(reference, loss)
    fields = (x, y, model.weight)
    torch.testing.assert_close(torch.autograd.grad(loss, fields), torch.autograd.grad(reference, fields))
