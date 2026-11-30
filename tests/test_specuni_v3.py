"""Focused unit tests for SpecUni v3 upgrades (4L cross, 3L duel, freeze_bottom_gnn=2, warm-start, TTA)."""

from __future__ import annotations

import torch

from casmi.specuni.config import SpecUniConfig
from casmi.specuni.losses import build_specuni_param_groups
from casmi.specuni.model import SpecUni


def _tiny_v3_cfg() -> SpecUniConfig:
    return SpecUniConfig(
        d_mol=64,
        mol_layers=6,
        mol_heads=4,
        mol_ffn_mult=2,
        d_pair=32,
        frag_layers=1,
        frag_heads=2,
        noise_dim=32,
        noise_layers=1,
        noise_ffn=2,
        d_ion_phys=32,
        d_ion_trunk=64,
        ion_attn_heads=2,
        d_spec=64,
        spec_layers=2,
        spec_heads=4,
        spec_ffn_mult=2,
        n_fourier=16,
        s_max=4,
        p_max=16,
        a_max=16,
        d_cross=64,
        cross_layers=4,
        cross_heads=4,
        cross_ffn_mult=2,
        d_duel=32,
        d_frag_emb=16,
        d_h_proj=16,
        duel_axial_layers=3,
        duel_heads=2,
        top_ions=8,
        max_absent_channels=8,
        grad_checkpoint_layers=True,
    )


def test_v3_architecture_depth_and_freeze_bottom_gnn_2() -> None:
    cfg = _tiny_v3_cfg()
    model = SpecUni(cfg)
    assert len(model.cross_layers) == 4
    assert len(model.duel_head.obs_axial) == 3
    assert len(model.duel_head.abs_axial) == 3

    groups = build_specuni_param_groups(
        model,
        base_lr=3e-4,
        backbone_lr_scale=0.10,
        cascade_lr_scale=0.05,
        freeze_bottom_gnn_layers=2,
    )
    # Layers 0 and 1 frozen; layers 2, 3, 4, 5 trainable!
    for idx, layer in enumerate(model.forward_v5.mol.layers):
        expected = idx >= 2
        for p in layer.parameters():
            assert p.requires_grad is expected, f"layer {idx} requires_grad={p.requires_grad}, expected {expected}"

    # Verify backbone_lr_scale=0.10 is applied to unfrozen GNN params
    lrs = sorted({round(g["lr"], 7) for g in groups})
    assert round(3e-4 * 0.10, 7) in lrs
    assert round(3e-4 * 0.05, 7) in lrs
    assert round(3e-4, 7) in lrs


def test_v3_warm_start_from_v1_stage1_state_dict() -> None:
    """Loading a 3L-cross / 2L-duel Stage-1 checkpoint into 4L-cross / 3L-duel v3 loads trunk+Head1 cleanly."""
    cfg_v1 = _tiny_v3_cfg()
    cfg_v1.cross_layers = 3
    cfg_v1.duel_axial_layers = 2
    m_v1 = SpecUni(cfg_v1)

    cfg_v3 = _tiny_v3_cfg()
    m_v3 = SpecUni(cfg_v3)

    missing, unexpected = m_v3.load_state_dict(m_v1.state_dict(), strict=False)
    assert len(unexpected) == 0
    assert len(missing) > 0
    # Every missing key must belong strictly to cross_layers.{2,3} (layer 2 gains interior atom-update)
    # or duel_head.{obs,abs}_axial.2
    for k in missing:
        assert (
            k.startswith("cross_layers.2.")
            or k.startswith("cross_layers.3.")
            or k.startswith("duel_head.obs_axial.2.")
            or k.startswith("duel_head.abs_axial.2.")
        ), f"Unexpected missing key on v1->v3 warm-start: {k}"
    # Trunk & IonizeSubHead weights must be bit-exact copies
    for k, v in m_v1.forward_v5.state_dict().items():
        assert torch.equal(v, m_v3.forward_v5.state_dict()[k])
    for k, v in m_v1.ionize_head.state_dict().items():
        assert torch.equal(v, m_v3.ionize_head.state_dict()[k])
