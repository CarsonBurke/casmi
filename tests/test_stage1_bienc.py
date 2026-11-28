"""Fast CPU unit tests for Stage1-BiEnc (`casmi.treecross.bienc`)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from casmi.inverse.data import FingerprintStore
from casmi.molgraph import GraphStore, encode
from casmi.spectra import MAX_CE_VALUES
from casmi.treecross.bienc import (
    BiEncModelConfig,
    GpuFpStore,
    Stage1BiEncoder,
    compute_bienc_loss,
    pack_bienc_molecules,
)
from casmi.treecross.model import TreeCrossConfig, TreeCrossFormer


def _tiny_configs() -> tuple[TreeCrossConfig, BiEncModelConfig]:
    tc_cfg = TreeCrossConfig(
        d_spec=32,
        spec_layers=1,
        spec_heads=4,
        spec_ffn_mult=2,
        n_fourier=8,
        p_max=16,
        s_max=2,
        d_mol=32,
        mol_layers=1,
        mol_heads=4,
        mol_ffn_mult=2,
        mol_hidden=32,
        d_embed=16,
        a_max=16,
        d_cross=32,
        cross_layers=1,
        cross_heads=4,
        cross_ffn_mult=2,
        fp_bit_dropout=0.0,
        dropout=0.0,
    )
    bi_cfg = BiEncModelConfig(
        d_spec=32,
        spec_layers=1,
        spec_heads=4,
        spec_ffn_mult=2,
        n_fourier=8,
        p_max=16,
        s_max=2,
        d_mol=32,
        mol_layers=1,
        mol_heads=4,
        mol_ffn_mult=2,
        mol_hidden=32,
        d_embed=16,
        fp_bit_dropout=0.0,
        dropout=0.0,
    )
    return tc_cfg, bi_cfg


def test_warm_start_parity_and_grads() -> None:
    torch.manual_seed(0)
    tc_cfg, bi_cfg = _tiny_configs()
    tc = TreeCrossFormer(tc_cfg).eval()
    bi = Stage1BiEncoder(bi_cfg).eval()
    bi.load_from_treecross_state(tc.state_dict())

    # Encode 4 tiny real molecules into synthetic FingerprintStore + GraphStore
    smiles = ["CCO", "CC(=O)O", "c1ccccc1", "CC(C)O"]
    recs = [encode(s) for s in smiles]
    g_data = np.concatenate(recs)
    g_off = np.concatenate([[0], np.cumsum([len(r) for r in recs])]).astype(np.int64)
    graphs = GraphStore(g_data, g_off)

    fp_idx = np.array([1, 5, 10, 2, 5, 12, 3, 8, 15, 1, 7, 11], dtype=np.uint16)
    fp_val = np.array([1, 2, 1, 1, 1, 3, 2, 1, 1, 1, 2, 1], dtype=np.uint8)
    fp_off = np.array([0, 3, 6, 9, 12], dtype=np.int64)
    fps = FingerprintStore(fp_idx, fp_val, fp_off)

    packed, fitted = pack_bienc_molecules(
        np.arange(4, dtype=np.int64), fps, graphs, mols_cap=8, graph_rows=4, graph_row_len=32
    )
    assert fitted.all()

    # Verify exact numerical parity of z_mol between TreeCrossFormer.mol and Stage1BiEncoder
    t_packed = {k: torch.from_numpy(v) for k, v in packed.items()}
    z_bi = bi.encode_mol(
        t_packed["g_feat"],
        t_packed["g_kind"],
        t_packed["g_mol"],
        t_packed["g_bond_pos"],
        t_packed["g_bond"],
        t_packed["g_mol_tok"],
        t_packed["fp_idx"],
        t_packed["fp_val"],
        t_packed["fp_row"],
        n_mols=4,
    )
    # Run TreeCross graph tower directly on same packed batch
    glob_tc = tc.mol.fp(t_packed["fp_idx"], t_packed["fp_val"], t_packed["fp_row"], 4)
    glob_pad = torch.zeros((8, 32))
    glob_pad[:4] = glob_tc
    from casmi.molgraph import graph_pairs

    pair = graph_pairs(t_packed).long()
    _, g_tc = tc.mol.graph(
        t_packed["g_feat"].long(),
        t_packed["g_kind"].long(),
        pair,
        t_packed["g_mol_tok"].long(),
        glob_pad,
        t_packed["g_mol"].long().clamp(0, 7),
    )
    z_tc = F.normalize(tc.mol.embed_out(g_tc[:4].float()), dim=-1, eps=1e-6)
    assert torch.allclose(z_bi, z_tc, atol=1e-5), f"max diff={(z_bi - z_tc).abs().max().item()}"

    # Verify full forward + backward produces finite gradients on spec, fp, graph, embed_out, log_tau
    bi.train()
    B, P, S = 2, 16, 2
    mz = torch.linspace(50.0, 200.0, P, dtype=torch.float64)[None, :].expand(B, P).clone()
    pmz = torch.full((B, P), 250.0, dtype=torch.float32)
    w = torch.full((B, P), 1.0 / P, dtype=torch.float32)
    valid = torch.ones((B, P), dtype=torch.bool)
    scan_idx = torch.zeros((B, P), dtype=torch.long)
    adduct = torch.ones((B, P), dtype=torch.long)
    polarity = torch.ones((B, P), dtype=torch.long)
    ce = torch.full((B, P, MAX_CE_VALUES), float("nan"), dtype=torch.float32)  # 0%-CE robustness!
    s_valid = torch.tensor([[True, False], [True, False]])
    s_add = torch.ones((B, S), dtype=torch.long)
    s_pol = torch.ones((B, S), dtype=torch.long)
    s_ce = torch.full((B, S, MAX_CE_VALUES), float("nan"), dtype=torch.float32)
    s_energy = torch.zeros((B, S, 4), dtype=torch.float32)

    z_spec = bi.encode_spec(mz, pmz, w, valid, scan_idx, adduct, polarity, ce, s_valid, s_add, s_pol, s_ce, s_energy)
    z_mol = bi.encode_mol(
        t_packed["g_feat"],
        t_packed["g_kind"],
        t_packed["g_mol"],
        t_packed["g_bond_pos"],
        t_packed["g_bond"],
        t_packed["g_mol_tok"],
        t_packed["fp_idx"],
        t_packed["fp_val"],
        t_packed["fp_row"],
        n_mols=4,
    )
    cand_slot = torch.tensor([[0, 2, 3], [1, 2, 3]], dtype=torch.long)
    cand_valid = torch.ones((2, 3), dtype=torch.bool)
    mol_hash = torch.tensor([101, 202, 303, 404], dtype=torch.long)
    cand_hash = mol_hash[cand_slot]
    truth_hash = torch.tensor([101, 202], dtype=torch.long)

    loss, metrics = compute_bienc_loss(
        z_spec, z_mol, cand_slot, cand_valid, cand_hash, mol_hash, truth_hash, bi.tau()
    )
    assert math.isfinite(loss.item())
    loss.backward()
    for prefix in ("spec.", "fp.", "graph.", "embed_out.", "log_tau"):
        matched = [p for n, p in bi.named_parameters() if n == prefix or n.startswith(prefix)]
        assert matched, f"no params matching {prefix}"
        has_grad = any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0.0 for p in matched)
        assert has_grad, f"no nonzero finite grad for {prefix}"
    assert 0.0 <= metrics["top1_loc"] <= 1.0


def test_key_collision_masking_and_perm_penalty() -> None:
    torch.manual_seed(1)
    # Construct z_spec and z_mol where column 2 is an exact duplicate key of query 0's truth (slot 0)
    z_spec = F.normalize(torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]), dim=-1)
    z_mol = F.normalize(
        torch.tensor(
            [
                [1.0, 0.0, 0.0, 0.0],  # truth 0 (hash 10)
                [0.0, 1.0, 0.0, 0.0],  # truth 1 (hash 20)
                [1.0, 0.0, 0.0, 0.0],  # duplicate of truth 0 (hash 10!)
                [0.0, 0.0, 1.0, 0.0],  # true negative (hash 30)
            ]
        ),
        dim=-1,
    )
    cand_slot = torch.tensor([[0, 2, 3], [1, 2, 3]], dtype=torch.long)
    cand_valid = torch.ones((2, 3), dtype=torch.bool)
    mol_hash = torch.tensor([10, 20, 10, 30], dtype=torch.long)
    cand_hash = mol_hash[cand_slot]
    truth_hash = torch.tensor([10, 20], dtype=torch.long)
    tau = torch.tensor(10.0)

    # Because duplicate key (slot 2, hash 10) is masked for query 0, query 0 achieves ~0 loss (not log(2)!)
    loss, m = compute_bienc_loss(
        z_spec, z_mol, cand_slot, cand_valid, cand_hash, mol_hash, truth_hash, tau, w_perm=0.0
    )
    assert m["l_local"] < 0.01 and m["l_global"] < 0.01, m
    assert m["top1_loc"] == 1.0 and m["top1_glob"] == 1.0

    # Verify perm anti-prior penalty is > 0 when truths share a constant bias direction aligned with all spectra
    z_spec_b = F.normalize(torch.tensor([[1.0, 0.3, 0.0, 0.0], [1.0, -0.3, 0.0, 0.0]]), dim=-1)
    z_mol_b = F.normalize(
        torch.tensor(
            [
                [1.0, 0.3, 0.0, 0.0],
                [1.0, -0.3, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        ),
        dim=-1,
    )
    _, m_perm = compute_bienc_loss(
        z_spec_b,
        z_mol_b,
        torch.tensor([[0, 2, 3], [1, 2, 3]]),
        torch.ones((2, 3), dtype=torch.bool),
        torch.tensor([[10, 30, 40], [20, 30, 40]]),
        torch.tensor([10, 20, 30, 40]),
        torch.tensor([10, 20]),
        tau,
        w_perm=0.1,
    )
    assert m_perm["l_perm"] > 10.0 and m_perm["perm_margin"] > 0.5, m_perm


def test_gpu_fp_store_gather_parity(tmp_path: Path) -> None:
    idx = np.array([1, 40000, 65000, 7, 12, 300, 999], dtype=np.uint16)
    val = np.array([1, 5, 2, 3, 1, 9, 4], dtype=np.uint8)
    off = np.array([0, 3, 3, 5, 7], dtype=np.int64)
    np.save(tmp_path / "idx.npy", idx)
    np.save(tmp_path / "val.npy", val)
    np.save(tmp_path / "off.npy", off)

    gfp = GpuFpStore(tmp_path, torch.device("cpu"), chunk_elems=3)
    fps = FingerprintStore.load(tmp_path)
    uids = np.array([3, 1, 0, 2], dtype=np.int64)
    gi, gv, gr = gfp.gather(torch.from_numpy(uids))
    part = fps.take(uids)
    ref_r = np.repeat(np.arange(len(uids), dtype=np.int64), np.diff(part.off))
    assert torch.equal(gi, torch.from_numpy(part.idx.astype(np.int64)))
    assert torch.equal(gv, torch.from_numpy(part.val))
    assert torch.equal(gr, torch.from_numpy(ref_r))


def test_ema_applied_checkpoint_roundtrip(tmp_path: Path) -> None:
    from casmi.training import EMA

    _, bi_cfg = _tiny_configs()
    model = Stage1BiEncoder(bi_cfg)
    ema = EMA(list(model.parameters()), decay=0.99)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.1)
    ema.update()
    ck_path = tmp_path / "ema.pt"
    with ema.applied():
        torch.save({"model_config": bi_cfg.__dict__, "model": model.state_dict()}, ck_path)
    st = torch.load(ck_path, map_location="cpu", weights_only=False)
    reloaded = Stage1BiEncoder(BiEncModelConfig(**st["model_config"]))
    reloaded.load_state_dict(st["model"], strict=True)
