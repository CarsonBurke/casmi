"""The outside event uses physical evidence and verified misses, never target positions."""

import hashlib
import json
from dataclasses import replace

import pytest
import torch
from test_joint_forward_pairformer_v33 import _make_joint_model, toy_world  # noqa: F401

from casmi.v33.joint_forward_pairformer import (
    JointForwardPairformerV33,
    build_joint_v33_optimizers,
    joint_v33_loss,
)
from casmi.v33.outside import OutsideHead, outside_loss, outside_metrics
from scripts.v33.reach_audit import ReachAudit
from scripts.v33.train_joint_v33 import load_joint_bags


def test_normalization_and_order_identity():
    head = OutsideHead(6)
    z = torch.tensor([[1.0, -1.0, -4.0], [0.2, 0.1, -2.0]])
    mask = torch.ones_like(z, dtype=torch.bool)
    h = torch.randn(2, 3, 6)
    residual = torch.rand(2, 4)
    g = head(h, z, mask, residual)
    joint = z.softmax(-1) * (-g[:, None]).sigmoid()
    torch.testing.assert_close(joint.sum(-1) + g.sigmoid(), torch.ones(2))
    torch.testing.assert_close(head(h.flip(1), z.flip(1) + 10, mask, residual), g)
    h[:, -1] = float("nan")
    z[:, -1] = float("nan")
    mask[:, -1] = False
    torch.testing.assert_close(head(h, z, mask, residual), head(h[:, :2], z[:, :2], mask[:, :2], residual))


@pytest.mark.parametrize("detach", [True, False])
def test_backprop_to_physical_states_in_joint_mode_only(detach):
    h = torch.randn(3, 4, 6, requires_grad=True)
    s = torch.randn(3, 4, requires_grad=True)
    valid = torch.ones_like(s, dtype=torch.bool)
    valid[2] = False
    residual = torch.rand(3, 4, requires_grad=True)
    g = OutsideHead(6, detach=detach)(h, s, valid, residual)
    assert g[2].sigmoid() == 1
    g.retain_grad()
    outside_loss(g, torch.tensor([0, -1, -1]), valid).backward()
    assert g.grad[0] > 0 and g.grad[1] < 0 and g.grad[2] == 0
    for x in [h, s, residual]:
        if detach:
            assert x.grad is None
        else:
            assert torch.isfinite(x.grad).all() and x.grad[:2].abs().sum() > 0 and not x.grad[2].any()


def test_open_joint_log_likelihood_uses_all_bags():
    phys = torch.tensor([[0.1, 0.2], [0.3, 0.4]])
    context = torch.zeros_like(phys, requires_grad=True)
    outside = torch.tensor([1.0, -1.0], requires_grad=True)
    out = dict(
        ll_phys=phys,
        ll_total=phys + context,
        delta_phys=phys * 0,
        delta_ctx=context,
        cand_valid=torch.ones_like(phys, dtype=torch.bool),
        same_formula=torch.ones((2, 2, 2), dtype=torch.bool),
        target=torch.tensor([1, -1]),
        outside_logit=outside,
    )
    loss, stats = joint_v33_loss(out, w_outside=1.0, w_phys=0.0, w_sf=0.0, residual_l2=0.0)
    expected = -torch.log(
        torch.stack([(1 - outside[0].sigmoid()) * phys[0].softmax(-1)[1], outside[1].sigmoid()])
    ).mean()
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert stats["l_outside"] > 0 and not context.grad[1].any()
    assert outside.grad[0] > 0 and outside.grad[1] < 0
    report = outside_metrics(outside.detach().numpy(), out["target"].numpy())
    assert report["n_misses"] == 1 and report["prevalence_brier"] == 0.25


def test_real_model_label_and_context_isolation(toy_world):  # noqa: F811
    base = _make_joint_model(len(toy_world["adducts"]))
    model = JointForwardPairformerV33(
        base.forward_model, base.pairformer.cfg, replace(base.joint_cfg, w_outside=1.0)
    ).eval()
    ms, scans = toy_world["ms"], toy_world["packed"]
    b = toy_world["bags"][0]
    other = replace(b, target=-1, ctx_feat=b.ctx_feat * 3)
    with torch.no_grad():
        a = model([b], ms, scans)
        c = model([other], ms, scans)
    torch.testing.assert_close(a["outside_logit"], c["outside_logit"], rtol=0, atol=0)
    head = model.pairformer.outside_head
    opt = build_joint_v33_optimizers(model, compile_muon=False)
    param_ids = {id(p) for o in opt.optimizers for group in o.param_groups for p in group["params"]}
    assert all(id(p) in param_ids for p in head.parameters())
    model.train()
    out = model([other], ms, scans, generator=torch.Generator().manual_seed(4))
    loss, _ = joint_v33_loss(out, w_outside=1.0, residual_l2=0.0)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in head.parameters())
    assert model.pairformer.head_fc1.weight.grad.abs().sum() > 0
    assert all(p.grad is None or not p.grad.any() for p in model.pairformer.stream_b.parameters())


def test_membership_and_training_shard_binding(tmp_path, toy_world):  # noqa: F811
    bags = toy_world["bags"][:2]
    bags[1] = replace(bags[1], target=-1)
    issued = [x * 14 for x in "ABCDEF"]
    meta = [dict(query_id=b.owner_id, issued_keys=issued, cand_ik14=list(b.cand_ik14)) for b in bags]
    p = tmp_path / "train.pt"
    m = tmp_path / "manifest.json"
    torch.save({"bags": bags, "bag_meta": meta}, p)
    m.write_text(
        json.dumps(
            dict(
                version=1,
                shards={p.name: hashlib.sha256(p.read_bytes()).hexdigest()},
                truth_keys={bags[0].owner_id: issued[0], bags[1].owner_id: "Z" * 14},
            )
        )
    )
    audit = ReachAudit(m, [p], 6)
    load_joint_bags(p, reach_audit=audit)
    assert audit.finish()["n_misses"] == 1
    with pytest.raises(ValueError, match="nonempty full"):
        load_joint_bags(p, reach_audit=ReachAudit(m, [p], 5))
    with pytest.raises(ValueError, match="marked missing"):
        ReachAudit(m, [p], 6).observe(p, [replace(bags[0], target=-1), bags[1]], meta)
    p.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        ReachAudit(m, [p], 6)
