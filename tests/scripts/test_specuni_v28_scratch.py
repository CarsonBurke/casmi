"""Unit tests for SpecUni v28-ScratchHead1-Physics (custom v5_run_dir, scratch Head-1, v26 physics lock, seed independence)."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from casmi.specuni.config import SpecUniConfig
from casmi.specuni.model import SpecUni
from casmi.specuni.train import V5_RUN_DIR


def test_v5_run_dir_propagates_custom_physics_config(tmp_path: Path) -> None:
    """Custom scratch ForwardPhysicsV5 config.json (`absence_weight=0.35`, `grass_tau=0.003`) propagates cleanly."""
    base_cfg = json.loads((V5_RUN_DIR / "config.json").read_text())
    base_cfg["model"]["absence_weight"] = 0.35
    base_cfg["model"]["grass_tau"] = 0.003
    base_cfg["seed"] = 7777
    run_dir = tmp_path / "v5-scratch-v28"
    run_dir.mkdir()
    (run_dir / "config.json").write_text(json.dumps(base_cfg))

    cfg = SpecUniConfig.from_v5_run_dir(
        run_dir,
        d_cross=256,
        cross_layers=2,
        duel_axial_layers=2,
        use_bilat_unmatched=True,
        use_frag_tree_pair_bias=True,
        use_peak_residual_duel=True,
        use_zeroce_multice_head1=False,
        use_latent_ce=True,
        ce_drop_prob=0.45,
        denoise_mode="ABC",
    )
    assert cfg.absence_weight == 0.35
    assert cfg.fwd_grass_tau == 0.003
    assert cfg.use_zeroce_multice_head1 is False
    phys = cfg.to_physics_v5_config()
    assert phys.absence_weight == 0.35
    assert phys.grass_tau == 0.003
    m = SpecUni(cfg)
    assert m.forward_v5.cfg.absence_weight == 0.35
    assert m.forward_v5.cfg.grass_tau == 0.003


def test_scratch_head1_transfer_and_freeze_lock(tmp_path: Path) -> None:
    """Bit-identical `forward_v5.*` + `latent_ce_est.*` transfer from scratch Stage-1 into frozen Stage-2a v26 physics."""
    cfg_s1 = SpecUniConfig(
        d_mol=64,
        mol_layers=2,
        mol_heads=4,
        d_pair=32,
        frag_layers=1,
        frag_heads=2,
        d_spec=64,
        spec_layers=1,
        spec_heads=4,
        d_cross=64,
        cross_layers=1,
        cross_heads=4,
        d_duel=32,
        duel_axial_layers=1,
        duel_heads=2,
        noise_dim=32,
        noise_layers=1,
        absence_weight=0.35,
        fwd_grass_tau=0.003,
        use_latent_ce=True,
        use_bilat_unmatched=True,
        use_atom_peak=True,
        atom_peak_dim=32,
        atom_peak_heads=2,
        use_peak_duel=True,
        peak_duel_dim=16,
        denoise_mode="ABC",
    )
    torch.manual_seed(7777)
    m_s1 = SpecUni(cfg_s1)
    s1_path = tmp_path / "ema_stage2a.pt"
    torch.save({"config": asdict(cfg_s1), "step": 4000, "model": m_s1.state_dict()}, s1_path)

    cfg_s2a = SpecUniConfig(
        d_mol=64,
        mol_layers=2,
        mol_heads=4,
        d_pair=32,
        frag_layers=1,
        frag_heads=2,
        d_spec=64,
        spec_layers=1,
        spec_heads=4,
        d_cross=64,
        cross_layers=1,
        cross_heads=4,
        d_duel=32,
        duel_axial_layers=1,
        duel_heads=2,
        noise_dim=32,
        noise_layers=1,
        absence_weight=0.35,
        fwd_grass_tau=0.003,
        use_latent_ce=True,
        use_bilat_unmatched=True,
        use_frag_tree_pair_bias=True,
        use_peak_residual_duel=True,
        use_zeroce_multice_head1=False,
        use_atom_peak=True,
        atom_peak_dim=32,
        atom_peak_heads=2,
        denoise_mode="ABC",
    )
    torch.manual_seed(9999)
    m_s2a = SpecUni(cfg_s2a)
    n_loaded = m_s2a.load_head1_from_specuni_ckpt(s1_path, include_latent_ce=True)
    assert n_loaded > 0
    m_s2a.freeze_head1()

    sd1 = m_s1.state_dict()
    sd2 = m_s2a.state_dict()
    fwd_keys = [k for k in sd1 if k.startswith("forward_v5.")]
    lce_keys = [k for k in sd1 if k.startswith("latent_ce_est.")]
    assert all(torch.equal(sd1[k], sd2[k]) for k in fwd_keys)
    assert all(torch.equal(sd1[k], sd2[k]) for k in lce_keys)
    assert all(not p.requires_grad for p in m_s2a.forward_v5.parameters())
    assert any(p.requires_grad for p in m_s2a.frag_tree_bias.parameters())
    assert any(p.requires_grad for p in m_s2a.duel_head.peak_residual_duel.parameters())


def test_forward_v5_seed_changes_epoch_schedule() -> None:
    """Passing a different seed offset into `order_for` produces an independent permutation order."""
    import sys
    from types import SimpleNamespace

    repo_root = str(Path(__file__).resolve().parents[2])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from scripts.forward_v3.train import SEED, order_for

    steps = 40
    buckets = np.array([i % 2 for i in range(steps)], dtype=np.int64)
    fake_epoch = SimpleNamespace(
        step_scan_count=np.ones(steps, dtype=np.int64),
        steps=SimpleNamespace(bucket=buckets),
        shapes=[object(), object()],
    )
    o_default = order_for(fake_epoch, 0, offset=0)
    o_v28 = order_for(fake_epoch, 0, offset=7777 - SEED)
    assert len(o_default) == len(o_v28) == steps
    assert set(o_default.tolist()) == set(range(steps))
    assert set(o_v28.tolist()) == set(range(steps))
    assert not np.array_equal(o_default, o_v28)
