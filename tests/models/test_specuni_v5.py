"""Focused unit tests for SpecUni v5 upgrades:
- 6L TreeCrossAxialLayer + 4L SpecDuel CandidateAxisBlock with per-channel learnable LayerScale
- Exact backward compatibility when `layerscale_init=0.0` (v1..v4 checkpoints have zero extra keys)
- LayerScale params receive zero weight decay (`ndim <= 1`) and full head LR
- Strictly V4-clean writer-hard-negative bag loader & `_PrefetchBatches` mixed sampling
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.specduel.model import CandidateAxisBlock
from casmi.specuni.config import SpecUniConfig
from casmi.specuni.losses import build_specuni_param_groups
from casmi.specuni.model import SpecUni
from casmi.specuni.train import _load_writer_hn_bags
from casmi.treecross.model import BondNeighborAttn, TreeCrossAxialLayer


def _tiny_v5_cfg(*, layerscale_init: float = 0.1) -> SpecUniConfig:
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
        cross_layers=6,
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
        layerscale_init=layerscale_init,
    )


def test_v5_layerscale_6l4l_params_and_zero_wd() -> None:
    cfg = _tiny_v5_cfg(layerscale_init=0.1)
    model = SpecUni(cfg)
    assert len(model.cross_layers) == 6
    assert len(model.duel_head.obs_axial) == 4
    assert len(model.duel_head.abs_axial) == 4

    # Every TreeCrossAxialLayer has learnable per-channel LayerScale initialized to 0.1
    for i, layer in enumerate(model.cross_layers):
        assert isinstance(layer, TreeCrossAxialLayer)
        for attr in ("ls_p2a", "ls_p_attn", "ls_p_ffn"):
            p = getattr(layer, attr)
            assert isinstance(p, torch.nn.Parameter)
            assert p.shape == (cfg.d_cross,)
            assert torch.allclose(p.detach(), torch.full((cfg.d_cross,), 0.1))
        if i < cfg.cross_layers - 1:
            assert layer.ls_a2p is not None and layer.ls_a_ffn is not None
            assert isinstance(layer.bond_prop, BondNeighborAttn)
            assert layer.bond_prop.ls is not None
            assert torch.allclose(layer.bond_prop.ls.detach(), torch.full((cfg.d_cross,), 0.1))
        else:
            assert layer.ls_a2p is None and layer.ls_a_ffn is None

    # Every SpecDuel CandidateAxisBlock has learnable per-channel LayerScale initialized to 0.1
    for blk in (*model.duel_head.obs_axial, *model.duel_head.abs_axial):
        assert isinstance(blk, CandidateAxisBlock)
        assert blk.ls_attn is not None and blk.ls_ffn is not None
        assert blk.ls_attn.shape == (cfg.d_duel,)
        assert torch.allclose(blk.ls_attn.detach(), torch.full((cfg.d_duel,), 0.1))
        assert torch.allclose(blk.ls_ffn.detach(), torch.full((cfg.d_duel,), 0.1))

    # LayerScale parameters must have weight_decay=0.0 and full head LR
    groups = build_specuni_param_groups(
        model,
        base_lr=3e-4,
        backbone_lr_scale=0.10,
        freeze_bottom_gnn_layers=2,
    )
    p_info = {}
    for g in groups:
        for p in g["params"]:
            p_info[id(p)] = (round(float(g["lr"]), 8), float(g["weight_decay"]))
    assert p_info[id(model.cross_layers[0].ls_p2a)] == (round(3e-4, 8), 0.0)
    assert p_info[id(model.cross_layers[0].bond_prop.ls)] == (round(3e-4, 8), 0.0)
    assert p_info[id(model.duel_head.obs_axial[0].ls_attn)] == (round(3e-4, 8), 0.0)


def test_v5_backward_compat_layerscale_zero_no_extra_keys() -> None:
    cfg0 = _tiny_v5_cfg(layerscale_init=0.0)
    cfg0.cross_layers = 4
    cfg0.duel_axial_layers = 3
    m0 = SpecUni(cfg0)
    ls_keys = [k for k in m0.state_dict() if ".ls_" in k or k.endswith(".ls")]
    assert ls_keys == [], f"layerscale_init=0.0 must not add state_dict keys, got {ls_keys}"

    # Verify CandidateAxisBlock exact forward equivalence at layerscale_init=0.0 vs 1.0
    blk0 = CandidateAxisBlock(32, 2, layerscale_init=0.0)
    blk1 = CandidateAxisBlock(32, 2, layerscale_init=1.0)
    blk1.load_state_dict(blk0.state_dict(), strict=False)
    torch.manual_seed(0)
    x = torch.randn(3, 5, 32)
    valid = torch.tensor([[True, True, True, False, False], [True, True, True, True, True], [True, True, False, False, False]])
    with torch.no_grad():
        y0 = blk0(x, valid)
        y1 = blk1(x, valid)
    assert torch.allclose(y0, y1, atol=1e-6)


def test_v5_writer_hn_bag_loader_shuffles_truth_slot(tmp_path: Path) -> None:
    rows = []
    for i in range(20):
        rows.append(
            {
                "bag_id": i,
                "qid": 1000 + i,
                "rows": [i * 10 + j for j in range(7)],
                "formula_ids": [0] * 7,
                "spectra": [i, i + 100],
                "truth_idx": 0,
                "bag_has_truth": True,
            }
        )
    pl.DataFrame(rows).write_parquet(tmp_path / "bags.parquet")
    bags = _load_writer_hn_bags(tmp_path, max_cands=24, max_scans=6, seed=42)
    assert len(bags) == 20
    t_slots = [b["truth_idx"] for b in bags]
    # Truth must be shuffled away from fixed slot 0 while pointing to the original truth row
    assert len(set(t_slots)) > 1
    for b in bags:
        assert b["bag_has_truth"] is True
        assert b["rows"][b["truth_idx"]] == b["bag_id"] * 10
        assert len(b["formula_ids"]) == 7 and all(f == 0 for f in b["formula_ids"])
        assert np.all(np.isfinite(b["spectra"]))
