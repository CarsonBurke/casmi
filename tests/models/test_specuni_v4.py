"""Focused unit tests for SpecUni v4 upgrades:
- 5L TreeCrossAxialLayer + 4L SpecDuel CandidateAxisBlock
- Full GNN unfreeze (freeze_bottom_gnn=0) with layer-wise LR (0.05x bottom / 0.10x top)
- Domain-rebalanced Stage-2a sampling weights & low-variance residual epoch resampling
- Clean warm-start from v1 Stage-1 checkpoint (bit-exact trunk & IonizeSubHead)
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from casmi.specuni.config import SpecUniConfig
from casmi.specuni.data import (
    DOMAIN_REBALANCE_WEIGHTS,
    compute_domain_bag_weights,
    sample_weighted_epoch_order,
)
from casmi.specuni.losses import build_specuni_param_groups
from casmi.specuni.model import SpecUni
from casmi.specuni.train import _parse_domain_weights


def _tiny_v4_cfg() -> SpecUniConfig:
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
        cross_layers=5,
        cross_heads=4,
        cross_ffn_mult=2,
        d_duel=32,
        d_frag_emb=16,
        d_h_proj=16,
        duel_axial_layers=4,
        duel_heads=2,
        top_ions=8,
        max_absent_channels=8,
        grad_checkpoint_layers=True,
    )


def test_v4_architecture_depth_and_layerwise_gnn_lr() -> None:
    cfg = _tiny_v4_cfg()
    model = SpecUni(cfg)
    assert len(model.cross_layers) == 5
    assert len(model.duel_head.obs_axial) == 4
    assert len(model.duel_head.abs_axial) == 4

    groups = build_specuni_param_groups(
        model,
        base_lr=3e-4,
        backbone_lr_scale=0.10,
        bottom_gnn_lr_scale=0.05,
        bottom_gnn_layers=3,
        cascade_lr_scale=0.05,
        freeze_bottom_gnn_layers=0,
    )
    # Every GNN layer must be unfrozen
    for idx, layer in enumerate(model.forward_v5.mol.layers):
        for p in layer.parameters():
            assert p.requires_grad is True, f"layer {idx} should be trainable"

    # Build param -> lr lookup
    p_lr = {}
    for g in groups:
        for p in g["params"]:
            p_lr[id(p)] = round(float(g["lr"]), 8)

    # Bottom GNN layers (0, 1, 2) + atom_emb get 0.05x
    for idx in (0, 1, 2):
        for p in model.forward_v5.mol.layers[idx].parameters():
            assert p_lr[id(p)] == round(3e-4 * 0.05, 8)
    for p in model.forward_v5.mol.atom_emb.parameters():
        assert p_lr[id(p)] == round(3e-4 * 0.05, 8)

    # Top GNN layers (3, 4, 5) get 0.10x
    for idx in (3, 4, 5):
        for p in model.forward_v5.mol.layers[idx].parameters():
            assert p_lr[id(p)] == round(3e-4 * 0.10, 8)

    # Cross & Duel heads get 1.0x
    for p in model.cross_layers[4].parameters():
        assert p_lr[id(p)] == round(3e-4, 8)
    for p in model.duel_head.obs_axial[3].parameters():
        assert p_lr[id(p)] == round(3e-4, 8)


def test_v4_domain_rebalance_weights_and_residual_resampling() -> None:
    # DOMAINS: 0=timstof, 1=qtof, 2=orbitrap, 3=itft
    spectra = SimpleNamespace(domain_id=np.array([0, 1, 2, 3], dtype=np.int64))
    bags = (
        [{"spectra": [0]} for _ in range(225)]
        + [{"spectra": [1]} for _ in range(195)]
        + [{"spectra": [2]} for _ in range(575)]
        + [{"spectra": [3]} for _ in range(5)]
    )
    w, summary = compute_domain_bag_weights(bags, spectra, DOMAIN_REBALANCE_WEIGHTS)
    assert abs(float(w.mean()) - 1.0) < 1e-6
    assert summary["qtof"]["eff_share"] > summary["qtof"]["raw_share"]
    assert summary["timstof"]["eff_share"] < summary["timstof"]["raw_share"]
    assert summary["orbitrap"]["eff_share"] > summary["orbitrap"]["raw_share"]

    # Check residual resampling over 40 epochs hits expected domain ratios accurately
    rng = np.random.default_rng(123)
    counts = np.zeros(len(bags), dtype=np.int64)
    for _ in range(40):
        order = sample_weighted_epoch_order(w, rng)
        np.add.at(counts, order, 1)
    mean_qtof = counts[225:420].mean()
    mean_timstof = counts[0:225].mean()
    ratio = mean_qtof / mean_timstof
    expected_ratio = DOMAIN_REBALANCE_WEIGHTS["qtof"] / DOMAIN_REBALANCE_WEIGHTS["timstof"]
    assert abs(ratio - expected_ratio) < 0.05

    parsed = _parse_domain_weights("qtof=1.5,timstof=0.8")
    assert parsed["qtof"] == 1.5
    assert parsed["timstof"] == 0.8
    assert parsed["orbitrap"] == DOMAIN_REBALANCE_WEIGHTS["orbitrap"]


def test_v4_warm_start_from_v1_stage1_state_dict() -> None:
    cfg_v1 = _tiny_v4_cfg()
    cfg_v1.cross_layers = 3
    cfg_v1.duel_axial_layers = 2
    m_v1 = SpecUni(cfg_v1)

    m_v4 = SpecUni(_tiny_v4_cfg())
    missing, unexpected = m_v4.load_state_dict(m_v1.state_dict(), strict=False)
    assert len(unexpected) == 0
    assert len(missing) > 0
    for k in missing:
        assert (
            k.startswith("cross_layers.2.")
            or k.startswith("cross_layers.3.")
            or k.startswith("cross_layers.4.")
            or k.startswith("duel_head.obs_axial.2.")
            or k.startswith("duel_head.obs_axial.3.")
            or k.startswith("duel_head.abs_axial.2.")
            or k.startswith("duel_head.abs_axial.3.")
        ), f"Unexpected missing key on v1->v4 warm-start: {k}"
    for k, v in m_v1.forward_v5.state_dict().items():
        assert torch.equal(v, m_v4.forward_v5.state_dict()[k])
    for k, v in m_v1.ionize_head.state_dict().items():
        assert torch.equal(v, m_v4.ionize_head.state_dict()[k])
