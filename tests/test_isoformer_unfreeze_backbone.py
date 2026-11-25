"""Native Omni differentiation through an IsoFormer candidate-list loss."""

from dataclasses import asdict, replace

import numpy as np
import torch
from test_e2s_kpack import packed, setup  # noqa: F401 (fixtures for units_case)
from test_e2s_ktrain import holding_shape
from test_omni_data import kg  # noqa: F401 (fixture for units_case)
from test_omni_readout import omni, perturb, units_case  # noqa: F401 (fixture)

from casmi.e2s.ktrain import CostTables
from casmi.isoformer.backbone import backbone_trainable_parameters, configure_unfreeze, extract_backbone
from casmi.isoformer.data import build_peak_bag
from casmi.isoformer.loss import isoformer_loss
from casmi.isoformer.model import IsoFormer, IsoFormerConfig
from casmi.omni.contracts import OmniShape
from casmi.omni.data import OmniCollator, UnitConfig, unit_epoch, unit_instances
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


def test_checkpointed_row_context_is_equivariant_when_batch_molecule_zero_changes(kg, packed):  # noqa: F811
    _, store, spectra, groups, lists, _ = kg
    names = tuple(packed[1].adducts.names)
    units, _ = unit_epoch(groups, lists, CostTables(store, spectra, None),
                          UnitConfig(members=3, cands=8, delete_share=0.0, spectra_per_mol=2), 0)
    unit = units.slice(0, 1)
    n_members, n_cands = int(unit.k[0]), int(unit.n[0])
    assert n_members >= 2 and n_cands >= 2
    reversal = np.arange(n_cands - 1, -1, -1)
    swapped = replace(unit, col=unit.col[reversal], truth=reversal[unit.truth])
    assert lists.row[unit.col[0]] != lists.row[swapped.col[0]]
    mol, spec, *_ = unit_instances(unit, lists)
    base = holding_shape(store, spectra, mol, spec)
    shape = OmniShape(**(asdict(base) | {"units": 1, "members": n_members, "cands": n_cands, "queries": 8,
                                         "formulas": base.formulas + 64, "edges": base.edges * 4, "raw_peaks": True,
                                         "uspectra": 2 * base.uspectra, "upeaks": 2 * base.upeaks}))
    collator = OmniCollator(store, spectra, shape, groups, lists, raw_peaks=np.diff(spectra.off).astype(np.int32))
    empty = np.empty(0, np.int64), np.zeros(1, np.int64), np.empty(0, np.int64)
    net = omni(names).eval()
    perturb(net)
    configure_unfreeze(net, "top-gnn", checkpoint=True)
    cfg = IsoFormerConfig(d_model=32, n_heads=4, cross_heads=4, q_layers=1, ax_layers=1,
                          d_mol=32, d_row=net.cfg.d_row, n_adducts=len(names), comparative=True,
                          ctx_k=n_cands, p_max=16, s_max=4, dropout=0.0, row_context=True, frag_atom_bind=True)
    axial = IsoFormer(cfg).eval()
    perturb(axial)
    parameters = (net.structure.encoder.mol.ln.weight, net.structure.encoder.cut_mlp[0].weight,
                  net.structure.rows.out.weight, net.emission.acquisition.log_detect)

    def read(stream):
        views = shape.views(collator(empty, stream)["buf"])
        assert views["q_mol"][0].item() == 0
        bb = extract_backbone(net, views, shape, 16)
        assert int(bb.edge_overflow) == 0 and int(bb.table.n) > 0
        padding = ~bb.formula_valid
        assert padding.sum() >= 64 and (bb.formula_mol[padding] == 0).all()
        bag, target = build_peak_bag(views, bb, shape, p_max=cfg.p_max, s_max=cfg.s_max, ctx_k=cfg.ctx_k)
        out = axial(bb, bag)
        dims = shape.units, shape.members, shape.cands
        loss = isoformer_loss(out.ll_weighted.reshape(dims), out.w_eff.reshape(dims), out.r_iso.reshape(dims), target)
        gradients = torch.autograd.grad(loss.total, parameters)
        assert all(g.isfinite().all() and g.count_nonzero() for g in gradients)
        return out.score.detach(), out.r_iso.detach(), bag.cand_valid, gradients

    score, residual, live, gradients = read(unit)
    swap_score, swap_residual, swap_live, swap_gradients = read(swapped)
    assert live.any() and torch.equal(live, swap_live.flip(-1))
    torch.testing.assert_close(score[live], swap_score.flip(-1)[live], rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(residual[live], swap_residual.flip(-1)[live], rtol=2e-5, atol=2e-6)
    for want, got in zip(gradients, swap_gradients, strict=True):
        torch.testing.assert_close(want, got, rtol=2e-5, atol=2e-6)


def test_native_physics_uses_one_live_emission_on_the_signed_truths(units_case):  # noqa: F811
    from casmi.isoformer.backbone import attach_energy_pathways
    from casmi.isoformer.train_s3 import _native_truth_instances

    names, shape, views = units_case
    model = omni(names).eval()
    perturb(model)
    initial = extract_backbone(model, views, shape, 16)
    truth = _native_truth_instances(views, shape, None)
    assert truth.any() and not truth[(views["i_cell"] >= shape.cells)].any()
    attach_energy_pathways(model)
    configure_unfreeze(model, "full", checkpoint=True)
    with_head = extract_backbone(model, views, shape, 16, physics_mask=truth)
    torch.testing.assert_close(with_head.spec_ll, initial.spec_ll, rtol=5e-7, atol=1e-6)
    torch.testing.assert_close(with_head.table.log_share, initial.table.log_share, rtol=5e-7, atol=1e-6)
    assert with_head.native_gen_loss is not None and with_head.native_gen_loss.isfinite()
    gnn = model.structure.encoder.mol.ln.weight
    energy = model.emission.energy_pathways.value
    for grad in torch.autograd.grad(with_head.native_gen_loss, (gnn, energy)):
        assert grad.isfinite().all() and grad.count_nonzero()


def test_native_truth_mask_respects_owner_active_roles_and_padding():
    from types import SimpleNamespace

    from casmi.isoformer.train_s3 import _native_truth_instances

    shape = SimpleNamespace(cells=6, cands=2, spectra=9, uspectra=4)
    v = {
        "i_cell": torch.tensor([0, 1, 0, 2, 3, 4, 5, 6, 0]),
        "i_spec": torch.tensor([0, 0, 1, 1, 1, 2, 2, 0, 0]),
        "s_query": torch.tensor([8, 3, 5, 0]),
        "n": torch.tensor([3, 8]),
        "q_query": torch.tensor([8, 3, 5]),
    }
    meta = SimpleNamespace(truth_idx=torch.tensor([0, 1, 0]),
                           bag_has_truth=torch.tensor([True, True, False]),
                           active=torch.tensor([True, False, True]))
    truth = _native_truth_instances(v, shape, meta)
    assert truth.tolist() == [True, False, False, False, False, False, False, False, False]
