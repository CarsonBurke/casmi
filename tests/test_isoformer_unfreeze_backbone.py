"""Native Omni differentiation through an IsoFormer candidate-list loss."""

from dataclasses import replace

import torch
from test_e2s_kpack import packed, setup  # noqa: F401 (fixtures for units_case)
from test_omni_data import kg  # noqa: F401 (fixture for units_case)
from test_omni_readout import omni, perturb, units_case  # noqa: F401 (fixture)

from casmi.isoformer.backbone import backbone_trainable_parameters, configure_unfreeze, extract_backbone
from casmi.isoformer.data import build_peak_bag
from casmi.isoformer.loss import isoformer_loss
from casmi.isoformer.model import IsoFormer, IsoFormerConfig
from casmi.omni.model import OmniModel

ATOM = "structure.encoder.mol."


def test_backbone_groups_are_nested_and_exclude_unused_native_readout(units_case):  # noqa: F811
    names, _, _ = units_case
    cfg = omni(names).cfg
    net = OmniModel(replace(cfg, model=replace(cfg.model, n_layers=3)))
    heads, top, full = ({name for name, _ in backbone_trainable_parameters(net, mode)}
                        for mode in ("heads", "top-gnn", "full"))
    assert heads < top < full
    assert any(name.startswith("emission.acquisition.") for name in heads)
    assert any(name.startswith("structure.encoder.cut_mlp.") for name in heads)
    assert any(name.startswith("structure.rows.") for name in heads)
    assert any(name.startswith(f"{ATOM}layers.1.") for name in top - heads)
    assert any(name.startswith(f"{ATOM}layers.2.") for name in top - heads)
    assert not any(name.startswith(f"{ATOM}layers.0.") for name in top)
    assert any(name.startswith("query.") for name in full - top)
    assert not any(name.startswith(("readout.", "query.state_out.")) for name in full)
    assert all(p.requires_grad for p in net.parameters())  # the selector does not mutate
    active = configure_unfreeze(net, "top-gnn", checkpoint=True)
    assert {name for name, p in net.named_parameters() if p.requires_grad} == top
    assert set(name for name, _ in active) == top
    assert all(not module.training for module in net.modules())
    assert configure_unfreeze(net, "none") == []
    assert not any(p.requires_grad for p in net.parameters())


def test_checkpoint_matches_native_list_gradients_and_frozen_values(units_case):  # noqa: F811
    names, shape, views = units_case
    net = omni(names).eval()
    perturb(net)
    cfg = IsoFormerConfig(d_model=32, n_heads=4, cross_heads=4, q_layers=1, ax_layers=1,
                          d_mol=32, d_row=net.cfg.d_row, n_adducts=len(names), comparative=True,
                          ctx_k=4, p_max=16, s_max=4, dropout=0.0)
    axial = IsoFormer(cfg).eval()
    with torch.no_grad():
        axial.readout_head[-1].weight.fill_(0.01)

    # The default call remains frozen even when given a plain OmniModel.
    baseline = extract_backbone(net, views, shape, 16)
    assert not baseline.tok_h.requires_grad and not baseline.spec_ll.requires_grad
    assert int(baseline.table.n) > 0

    def run(checkpoint):
        active = configure_unfreeze(net, "top-gnn", checkpoint=checkpoint)
        bb = extract_backbone(net, views, shape, 16)
        for name in ("tok_h", "row_state", "spec_ll", "mol_formula_vec"):
            torch.testing.assert_close(getattr(bb, name), getattr(baseline, name), rtol=0, atol=0)
        torch.testing.assert_close(bb.table.log_share, baseline.table.log_share, rtol=0, atol=0)
        assert bb.table.log_share.requires_grad
        bag, unit = build_peak_bag(views, bb, shape, p_max=cfg.p_max, s_max=cfg.s_max, ctx_k=cfg.ctx_k)
        out = axial(bb, bag)
        dims = shape.units, shape.members, shape.cands
        loss = isoformer_loss(out.ll_weighted.reshape(dims), out.w_eff.reshape(dims), out.r_iso.reshape(dims), unit)
        assert bool(torch.isfinite(loss.total)) and int(loss.units) > 0
        if not checkpoint:
            # The residual read alone can teach both graph states and predicted kinetic intensities.
            residual = isoformer_loss(torch.zeros(dims), out.w_eff.reshape(dims).detach(), out.r_iso.reshape(dims), unit)
            residual_grads = torch.autograd.grad(residual.total, (net.structure.encoder.mol.ln.weight,
                                                                  net.structure.rows.out.weight), retain_graph=True)
            assert all(bool(grad.count_nonzero()) and bool(torch.isfinite(grad).all()) for grad in residual_grads)
        grad = dict(zip((name for name, _ in active),
                        torch.autograd.grad(loss.total, [p for _, p in active], allow_unused=True), strict=True))
        return out.score, grad

    expected, plain = run(False)
    actual, checked = run(True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for name, grad in plain.items():
        torch.testing.assert_close(checked[name], grad, rtol=0, atol=0)
        assert grad is None or bool(torch.isfinite(grad).all()), name
    for stage in (f"{ATOM}layers.", "structure.encoder.cut_mlp.", "structure.rows.", "emission."):
        assert any(grad is not None and bool(grad.count_nonzero()) for name, grad in checked.items()
                   if name.startswith(stage)), stage
    with torch.no_grad():
        assert not extract_backbone(net, views, shape, 16).spec_ll.requires_grad
