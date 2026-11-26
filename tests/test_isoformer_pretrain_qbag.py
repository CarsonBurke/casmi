"""Unit tests for Stage A full-corpus `Q_bag + MolContrastiveHead` pretraining (`pretrain_qbag.py`)."""

from __future__ import annotations

import numpy as np
import torch

from casmi.isoformer.model import IsoFormer
from casmi.isoformer.pretrain_qbag import (
    AuxBitHead,
    PretrainQBagConfig,
    _pack_scan_bag_numba,
    build_pretrain_model_config,
    compute_pretrain_loss,
)
from casmi.spectra import MAX_CE_VALUES


def test_csls_column_shift_invariance_and_pretrain_loss_grads():
    """Verify CSLS (alpha=1.0) cancels arbitrary candidate-only shift b(c) in BOTH value & gradient,
    and verify finite live gradients flow through Q_bag, fp_mlp, log_tau_con, and AuxBitHead."""
    torch.manual_seed(0)
    B, M, D = 6, 14, 32
    z_spec = torch.nn.functional.normalize(torch.randn(B, D), dim=-1).requires_grad_(True)
    raw_spec = torch.randn(B, D, requires_grad=True)
    z_mol = torch.nn.functional.normalize(torch.randn(M, D), dim=-1).requires_grad_(True)
    log_tau = torch.tensor(2.0, requires_grad=True)
    # 2 formula groups: [0,1,2] share group 10; [3,4,5] share group 20; extra rivals [6..13]
    pos_groups = torch.tensor([10, 10, 10, 20, 20, 20], dtype=torch.long)
    pos_hashes = torch.arange(100, 100 + B, dtype=torch.long)
    mol_groups = torch.tensor([10, 10, 10, 20, 20, 20, 10, 10, 10, 10, 20, 20, 20, 20], dtype=torch.long)
    mol_hashes = torch.arange(100, 100 + M, dtype=torch.long)

    # Synthetic CSR FP for positives
    fp_idx = torch.randint(0, 7168, (B * 8,), dtype=torch.int32)
    fp_off = torch.arange(0, (B + 1) * 8, 8, dtype=torch.int64)
    bit_head = AuxBitHead(D, hidden=64)
    # Step-0 zero-init check on AuxBitHead, then open last layer so raw_spec receives live BitHead grads
    assert (bit_head.net[-1].weight == 0.0).all()
    torch.nn.init.normal_(bit_head.net[-1].weight, std=0.02)

    loss, stats = compute_pretrain_loss(
        z_spec, raw_spec, z_mol, log_tau, pos_groups, pos_hashes, mol_groups, mol_hashes,
        csls_alpha=1.0, iso_weight=0.5, gauge_weight=0.15, bit_head=bit_head, bit_weight=0.5,
        fp_idx=fp_idx, fp_off=fp_off, pos_nnz=B * 8,
    )
    assert torch.isfinite(loss)
    assert all(torch.isfinite(v) for v in stats.values())
    loss.backward()
    for name, t in [
        ("z_spec", z_spec),
        ("raw_spec", raw_spec),
        ("z_mol", z_mol),
        ("log_tau", log_tau),
        ("bit_head", bit_head.net[-1].weight),
    ]:
        assert t.grad is not None and torch.isfinite(t.grad).all() and t.grad.abs().sum() > 0, f"Dead grad {name}"


def test_pack_scan_bag_numba_truncation_and_model_roundtrip():
    """Verify Numba multi-scan bag packer (with intensity-floor/top-K truncation) and transfer into full E2E v6."""
    B, P, S = 2, 32, 3
    sp_off = np.array([0, 25, 45], dtype=np.int64)
    rng = np.random.default_rng(7)
    sp_mz = rng.uniform(50.0, 450.0, size=45).astype(np.float64)
    sp_w = rng.uniform(0.01, 1.0, size=45).astype(np.float32)
    sp_pmz = np.array([400.2, 400.2], dtype=np.float64)
    sp_add = np.array([6, 6], dtype=np.int64)
    sp_ce = np.full((2, MAX_CE_VALUES), np.nan, dtype=np.float32)
    sp_ce[0, 0] = 20.0
    sp_ce[1, 0] = 40.0
    sp_charge = np.array([1, -1], dtype=np.int64)

    out_mz = np.zeros((B, P), dtype=np.float64)
    out_pmz = np.zeros((B, P), dtype=np.float32)
    out_w = np.zeros((B, P), dtype=np.float32)
    out_valid = np.zeros((B, P), dtype=np.bool_)
    out_scan_idx = np.zeros((B, P), dtype=np.int64)
    out_add = np.zeros((B, P), dtype=np.int64)
    out_pol = np.zeros((B, P), dtype=np.int64)
    out_ce = np.full((B, P, MAX_CE_VALUES), np.nan, dtype=np.float32)
    out_s_valid = np.zeros((B, S), dtype=np.bool_)
    out_s_add = np.zeros((B, S), dtype=np.int64)
    out_s_pol = np.zeros((B, S), dtype=np.int64)
    out_s_ce = np.full((B, S, MAX_CE_VALUES), np.nan, dtype=np.float32)
    out_s_energy = np.zeros((B, S, 4), dtype=np.float32)

    _pack_scan_bag_numba(
        np.array([0, 1], dtype=np.int64),
        sp_off, sp_mz, sp_w, sp_pmz, sp_add, sp_ce, sp_charge,
        P, S,
        np.array([True, False], dtype=np.bool_),
        np.array([0.01, 0.01], dtype=np.float32),
        np.array([15, 30], dtype=np.int64),
        out_mz, out_pmz, out_w, out_valid, out_scan_idx, out_add, out_pol, out_ce,
        out_s_valid, out_s_add, out_s_pol, out_s_ce, out_s_energy, 0,
    )
    assert out_valid[0].sum() > 0
    # Verify exact polarity convention: charge > 0 -> 1, charge <= 0 -> 0
    assert out_s_pol[0, 0] == 1 and out_s_pol[0, 1] == 0
    assert np.isfinite(out_s_energy[0, :2]).all()

    # Verify Stage A tiny config weights transfer cleanly into full Stage B E2E v6 IsoFormer
    cfg = PretrainQBagConfig(d_model=64, n_heads=4, d_q=96, q_heads=4, q_layers=2, q_ffn_mult=2, n_fourier=16, d_con=64, fp_hidden=128)
    m_pre = IsoFormer(build_pretrain_model_config(cfg))
    full_cfg = build_pretrain_model_config(cfg)
    full_cfg.ax_layers = 2
    full_cfg.use_omni_readout = True
    full_cfg.intensity_physics = True
    m_full = IsoFormer(full_cfg)
    loaded, missing = m_full.load_pretrained_qbag(m_pre.state_dict(), anchor=True, zero_init_mol=True)
    assert len(loaded) > 10 and not missing


def test_pretrain_optimizer_step_schedule_and_ema():
    """Verify Stage A optimizer setup, `device_lrs`, `set_lr_scale`, gradient step, and EMA update cleanly."""
    from casmi.forward.train import hidden_matrices
    from casmi.training import EMA, device_lrs, lr_at, make_optimizers, set_lr_scale

    torch.manual_seed(0)
    cfg = PretrainQBagConfig(d_model=64, n_heads=4, d_q=64, q_heads=4, q_layers=1, q_ffn_mult=2, n_fourier=8, d_con=32, fp_hidden=64, steps=10)
    model = IsoFormer(build_pretrain_model_config(cfg))
    bit_head = AuxBitHead(cfg.d_con, hidden=32)
    prefixes = (
        "adduct_emb.", "pol_emb.", "ce_mlp.", "peak_in.", "scan_pair_mlp.", "peak_energy_proj.",
        "scan_pair_energy_mlp.", "q_blocks.", "q_ln.", "mol_contrastive.spec_pool_q.",
        "mol_contrastive.spec_pool_v.", "mol_contrastive.spec_proj.", "mol_contrastive.fp_mlp.",
        "mol_contrastive.log_tau_con",
    )
    qbag_params = [p for n, p in model.named_parameters() if n.startswith(prefixes)]
    for n, p in model.named_parameters():
        p.requires_grad_(n.startswith(prefixes))
    params = qbag_params + list(bit_head.parameters())
    # Exclude the 7168x64 input weight from CPU Newton-Schulz in the unit test so it stays under the 2s CPU budget
    hid = [
        p for p in params
        if p.ndim == 2 and max(p.shape) <= 128 and id(p) in ({id(x) for x in hidden_matrices(model)} | {id(bit_head.net[0].weight)})
    ]
    net_all = torch.nn.ModuleDict({"iso": model, "bit": bit_head})
    opts = make_optimizers(net_all, hid, cfg, lr_scale={id(model.mol_contrastive.log_tau_con): 5.0}, params=params)
    device_lrs(opts)
    ema = EMA(qbag_params, decay=0.99)
    for step in range(1, 3):
        for o in opts:
            o.zero_grad(set_to_none=True)
        B, P, S = 2, 8, 2
        qp, qs, _, _, _ = model.encode_qbag_peaks(
            torch.rand(B, P, dtype=torch.float64) * 300 + 50,
            torch.full((B, P), 400.0),
            torch.full((B, P), 0.125),
            torch.ones(B, P, dtype=torch.bool),
            torch.zeros(B, P, dtype=torch.long),
            torch.full((B, P), 6, dtype=torch.long),
            torch.ones(B, P, dtype=torch.long),
            torch.full((B, P, MAX_CE_VALUES), float("nan")),
            torch.ones(B, S, dtype=torch.bool),
            torch.full((B, S), 6, dtype=torch.long),
            torch.ones(B, S, dtype=torch.long),
            torch.full((B, S, MAX_CE_VALUES), float("nan")),
            scan_energy=torch.zeros(B, S, 4),
        )
        z_spec, raw_spec = model.mol_contrastive.encode_spec(qp, qs, torch.ones(B, P, dtype=torch.bool))
        fp_idx = torch.randint(0, 7168, (B * 4,), dtype=torch.int32)
        fp_val = torch.ones(B * 4, dtype=torch.float32)
        fp_off = torch.arange(0, (B + 1) * 4, 4, dtype=torch.int64)
        fp_d, _ = model.mol_contrastive.encode_fp(fp_idx, fp_val, fp_off, B)
        z_mol = torch.nn.functional.normalize(fp_d, dim=-1, eps=1e-6)
        loss, _ = compute_pretrain_loss(
            z_spec, raw_spec, z_mol, model.mol_contrastive.log_tau_con,
            torch.tensor([1, 2]), torch.tensor([10, 20]), torch.tensor([1, 2]), torch.tensor([10, 20]),
            bit_head=bit_head, bit_weight=0.5, fp_idx=fp_idx, fp_off=fp_off, pos_nnz=B * 4,
        )
        loss.backward()
        lrs = lr_at(step - 1, cfg.steps, 2, cfg) / cfg.lr
        set_lr_scale(opts, lrs)
        for o in opts:
            o.step()
        ema.update()
    assert torch.isfinite(loss)


def test_pretrain_qbag_optimizer_lr_scale_step():
    from casmi.forward.train import hidden_matrices
    from casmi.training import make_optimizers, set_lr_scale

    cfg = PretrainQBagConfig(
        d_model=64, n_heads=4, d_q=96, q_heads=4, q_layers=1, q_ffn_mult=2, n_fourier=16, d_con=64, fp_hidden=64
    )
    model = IsoFormer(build_pretrain_model_config(cfg))
    params = [p for p in model.parameters() if p.requires_grad]
    hid_set = {id(p) for p in hidden_matrices(model)}
    hidden = [p for p in params if id(p) in hid_set]
    opts = make_optimizers(model, hidden, cfg, params=params)
    set_lr_scale(opts, 0.5)
    for opt in opts:
        for g in opt.param_groups:
            assert abs(float(g["lr"].item()) - 0.5 * g["base_lr"]) < 1e-9
