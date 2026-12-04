"""Exact numerical parity and regression tests for Make-Fast v3 Stage-B optimizations."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
import torch

from casmi.e2s.kpack import PackedSpectra, PackedStore, pack_store
from casmi.forward.cascade import supports_triton_run_attn
from casmi.spectra import MAX_CE_VALUES
from casmi.specuni.config import SpecUniConfig
from casmi.specuni.data import FastBagPacker, prepare_shared_chunk_gpu
from casmi.specuni.eval import build_panel_bags_meta
from casmi.specuni.model import SpecUni
from casmi.specuni.train import _build_adduct_map
from casmi.specuni.tta import SpecUniTTAConfig, run_specuni_tta_from_raw
from casmi.treecross.model import (
    MassRoPE,
    NeutralLossPairBias,
    TreeCrossAxialLayer,
)


def _tiny_specuni_v3_cfg() -> SpecUniConfig:
    return SpecUniConfig(
        d_mol=16,
        mol_layers=1,
        mol_heads=2,
        mol_ffn_mult=2,
        d_pair=16,
        frag_layers=1,
        frag_heads=4,
        n_adducts=8,
        noise_dim=16,
        noise_layers=1,
        noise_ffn=2,
        d_ion_phys=16,
        d_ion_trunk=16,
        ion_attn_heads=2,
        d_spec=16,
        spec_layers=1,
        spec_heads=2,
        spec_ffn_mult=2,
        n_fourier=8,
        s_max=2,
        p_max=12,
        a_max=16,
        d_cross=16,
        cross_layers=2,
        cross_heads=2,
        cross_ffn_mult=2,
        d_duel=16,
        d_frag_emb=8,
        d_h_proj=8,
        duel_axial_layers=1,
        duel_heads=2,
        top_ions=4,
        max_absent_channels=4,
        grad_checkpoint_layers=False,
        use_mol_graphormer=False,
        use_real_frag_atoms=True,
        use_p2a_hit_bias=True,
        use_cleaved_bond=True,
        use_attn_pooling=True,
        use_nl_pair_bias=True,
        use_mist_bias=True,
        use_frag_tree_pair_bias=True,
        censored_floor=False,
    )


def test_neutral_loss_static_features_exact_parity() -> None:
    """`NeutralLossPairBias.compute_static_features` + `forward(static_feat=...)` is 0.0 ULP exact."""
    torch.manual_seed(7)
    mod = NeutralLossPairBias(n_heads=4, use_triangle=False).eval()
    # Non-zero init on final linear so bias output is non-trivial
    with torch.no_grad():
        for p in mod.parameters():
            p.normal_(std=0.1)

    B, P = 3, 14
    mz = torch.rand(B, P, dtype=torch.float64) * 400.0 + 40.0
    pmz = torch.tensor([450.21, 312.15, 210.08], dtype=torch.float64)[:, None].expand(B, P).contiguous()
    w1 = torch.rand(B, P, dtype=torch.float32)
    w2 = torch.rand(B, P, dtype=torch.float32) * 0.5  # perturbed TTA weights
    pv = torch.ones(B, P, dtype=torch.bool)
    pv[0, 9:] = False
    pv[1, 1:] = False  # single valid peak
    pv[2, :] = False  # all invalid edge case

    with torch.no_grad():
        static_feat = NeutralLossPairBias.compute_static_features(mz, pmz, pv)
        assert static_feat.shape == (B, P, P, 54)
        for w in (w1, w2):
            ref = mod(mz, pmz, w, pv)
            got = mod(mz, pmz, w, pv, static_feat=static_feat)
            assert torch.equal(got, ref), f"max_diff={(got - ref).abs().max().item()}"


def test_treecross_layer_cache_exact_parity_and_invalidation() -> None:
    """`TreeCrossAxialLayer` with `layer_cache` + `cand_attn_bias` matches uncached forward to 0.0 ULP."""
    torch.manual_seed(11)
    B, C, P, A, d, H = 2, 4, 8, 6, 16, 2
    N = B * C
    layer = TreeCrossAxialLayer(
        d,
        H,
        ffn_mult=2,
        dropout=0.0,
        atom_update=True,
        comparative=True,
        comp_same_formula_only=True,
        use_p2a_hit_bias=True,
    ).eval()
    with torch.no_grad():
        for p in layer.parameters():
            p.normal_(std=0.05)

    rope = MassRoPE(H, d // H)
    mz = torch.rand(B, P) * 300.0 + 50.0
    cos_p, sin_p = rope.angles(mz)
    cos_n = cos_p[:, None, :, :, :].expand(B, C, H, P, -1).reshape(N, H, P, -1)
    sin_n = sin_p[:, None, :, :, :].expand(B, C, H, P, -1).reshape(N, H, P, -1)
    x_v1 = torch.randn(N, P, d)
    x_v2 = torch.randn(N, P, d)  # different TTA peak representations
    a_in = torch.randn(N, A, d)
    pv = torch.ones(B, P, dtype=torch.bool)
    pv[0, 6:] = False
    pv_n = pv[:, None, :].expand(B, C, P).reshape(N, P)
    cv = torch.ones(B, C, dtype=torch.bool)
    cv[1, 3:] = False
    av = torch.ones(N, A, dtype=torch.bool)
    av[:C, 4:] = False
    fmask = torch.rand(N, P, A) > 0.4
    fmask_t = fmask.transpose(-1, -2)
    bond_adj = torch.randint(0, 5, (N, A, A))
    peak_pair_bias = torch.randn(N, H, P, P) * 0.1
    cand_fid = torch.tensor([[0, 0, 1, 2], [0, 1, 1, -1]], dtype=torch.long)
    same_f = (cand_fid[:, :, None] == cand_fid[:, None, :]) & (cand_fid[:, :, None] >= 0)
    eye = torch.eye(C, dtype=torch.bool).unsqueeze(0)
    cand_mask = (same_f & cv[:, :, None] & cv[:, None, :]) | eye
    mask_bp = cand_mask[:, None].repeat_interleave(P, dim=0)
    cand_bias = torch.zeros(mask_bp.shape, dtype=x_v1.dtype).masked_fill(~mask_bp, -1e9).contiguous()

    layer_cache: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        # View 1: populates cache
        ref_x1, ref_a1 = layer(
            x_v1, a_in, pv_n, av, bond_adj, fmask, peak_pair_bias, rope, cos_n, sin_n,
            B, C, cv, cand_attn_mask=cand_mask, frag_mask_t=fmask_t,
        )
        got_x1, got_a1 = layer(
            x_v1, a_in, pv_n, av, bond_adj, fmask, peak_pair_bias, rope, cos_n, sin_n,
            B, C, cv, cand_attn_mask=cand_mask, frag_mask_t=fmask_t,
            layer_cache=layer_cache, cand_attn_bias=cand_bias,
        )
        assert torch.equal(got_x1, ref_x1)
        assert torch.equal(got_a1, ref_a1)
        assert "p2a_bias" in layer_cache and "a2p_bias" in layer_cache and "bond_bias" in layer_cache

        # View 2: reuses cache with perturbed peak tensor x_v2
        ref_x2, ref_a2 = layer(
            x_v2, a_in, pv_n, av, bond_adj, fmask, peak_pair_bias, rope, cos_n, sin_n,
            B, C, cv, cand_attn_mask=cand_mask, frag_mask_t=fmask_t,
        )
        got_x2, got_a2 = layer(
            x_v2, a_in, pv_n, av, bond_adj, fmask, peak_pair_bias, rope, cos_n, sin_n,
            B, C, cv, cand_attn_mask=cand_mask, frag_mask_t=fmask_t,
            layer_cache=layer_cache, cand_attn_bias=cand_bias,
        )
        assert torch.equal(got_x2, ref_x2)
        assert torch.equal(got_a2, ref_a2)

        # Verify cache invalidation on autocast dtype change (FP32 -> BF16) without RuntimeError
        with torch.autocast("cpu", dtype=torch.bfloat16):
            got_x_bf16, got_a_bf16 = layer(
                x_v2, a_in, pv_n, av, bond_adj, fmask, peak_pair_bias,
                rope, cos_n, sin_n, B, C, cv, cand_attn_mask=cand_mask, frag_mask_t=fmask_t,
                layer_cache=layer_cache, cand_attn_bias=cand_bias,
            )
        assert layer_cache["p2a_bias"].dtype == torch.bfloat16
        assert torch.isfinite(got_x_bf16).all() and torch.isfinite(got_a_bf16).all()


def test_specuni_tta_h2_cache_and_nl_static_exact_parity(tmp_path) -> None:
    """End-to-end `run_specuni_tta_from_raw` with `tta_h2_cache` + `nl_static_feat` matches uncached to 0.0 ULP."""
    from casmi.e2s.kgroups import records
    from casmi.molstore import MolStore, mol_cache

    torch.manual_seed(17)
    smiles = ["CCO", "CCCO", "CC(=O)O", "c1ccccc1O"]
    rec = records(pl.Series(smiles, dtype=pl.String), workers=1, log=lambda _m: None)
    mols = MolStore(mol_cache())
    refs = [(mols, int(idx)) for idx in rec["idx"].to_list()]
    packed_dir = tmp_path / "packed"
    pack_store(refs, packed_dir)

    mz = np.array([45.0335, 61.0284, 73.0284, 95.0491, 43.0178, 59.0491], dtype=np.float64)
    w = np.array([0.5, 0.3, 0.2, 0.4, 0.35, 0.25], dtype=np.float32)
    off = np.array([0, 3, 6], dtype=np.int64)
    ce = np.full((2, MAX_CE_VALUES), np.nan, dtype=np.float32)
    ce[0, 0] = 20.0
    spec_dir = tmp_path / "spectra"
    spec_dir.mkdir(parents=True, exist_ok=True)
    np.save(spec_dir / "mz.npy", mz)
    np.save(spec_dir / "w.npy", w)
    np.save(spec_dir / "off.npy", off)
    np.save(spec_dir / "adduct_id.npy", np.array([0, 0], dtype=np.int32))
    np.save(spec_dir / "lib_id.npy", np.array([0, 0], dtype=np.int32))
    np.save(spec_dir / "domain_id.npy", np.array([0, 0], dtype=np.int32))
    np.save(spec_dir / "precursor_mz.npy", np.array([95.0491, 61.0284], dtype=np.float64))
    np.save(spec_dir / "ce.npy", ce)
    np.save(spec_dir / "charge.npy", np.array([1, 1], dtype=np.int32))
    np.save(spec_dir / "carrier_mass.npy", np.array([np.nan, np.nan], dtype=np.float64))
    np.save(spec_dir / "carrier_h.npy", np.array([0, 0], dtype=np.int32))
    np.save(spec_dir / "kept.npy", np.array([True, True], dtype=np.bool_))
    (spec_dir / "adducts.txt").write_text("[M+H]+\n")

    qdf = pl.DataFrame({"qid": [101], "spectra": [[0, 1]]})
    cdf = pl.DataFrame(
        {
            "qid": [101, 101, 101, 101],
            "ik14": ["A", "B", "C", "D"],
            "row": [0, 1, 2, 3],
            "formula": ["C2H6O", "C3H8O", "C2H4O2", "C6H6O"],
        }
    )

    cfg = _tiny_specuni_v3_cfg()
    model = SpecUni(cfg).eval()
    # Perturb zero-initialized residual projections (NeutralLossPairBias, PeakCompHead, TreeCrossAxialLayer)
    # so 0.0 ULP parity is genuinely verified on active trained-like weights!
    with torch.no_grad():
        for name, p in model.named_parameters():
            if any(k in name for k in ("nl_bias", "peak_comp", "cross_layers", "mist_bias", "frag_tree_bias")) and (
                p.abs().max().item() == 0.0
            ):
                p.normal_(std=0.05)
    store = PackedStore(packed_dir)
    spectra = PackedSpectra.load(spec_dir)
    adduct_map = _build_adduct_map(spectra, cfg.adducts)
    bags_meta = build_panel_bags_meta(qdf, cdf, spectra, id_col="qid", s_max=cfg.s_max)
    packer = FastBagPacker(store, spectra, adduct_map=adduct_map, p_max=cfg.p_max)
    raw, shape, meta = packer.pack(bags_meta, c_max=4, s_max=cfg.s_max, perm_b=0, pin=False)

    sctx_cached = prepare_shared_chunk_gpu(
        raw, shape, meta, a_max=cfg.a_max, p_max=cfg.p_max, s_max=cfg.s_max,
        need_form_atoms=True, need_mol_spd_arom=False, need_nl_static=True,
    )
    assert sctx_cached.nl_static_feat is not None

    sctx_uncached = prepare_shared_chunk_gpu(
        raw, shape, meta, a_max=cfg.a_max, p_max=cfg.p_max, s_max=cfg.s_max,
        need_form_atoms=True, need_mol_spd_arom=False, need_nl_static=False,
    )
    assert sctx_uncached.nl_static_feat is None

    tta_cfg = SpecUniTTAConfig()
    with torch.no_grad():
        got = run_specuni_tta_from_raw(
            model, raw, shape, meta, chunk_k=4, tta_cfg=tta_cfg, shared_ctx=sctx_cached,
        )
        # Reference with tta_h2_cache and nl_static_feat forcefully bypassed
        orig_fu = model.forward_unified
        orig_h2 = model.run_head2_cross

        def _fu_no_cache(*a, **kw):
            kw["tta_h2_cache"] = None
            kw["nl_static_feat"] = None
            return orig_fu(*a, **kw)

        def _h2_no_cache(*a, **kw):
            kw["tta_h2_cache"] = None
            kw["nl_static_feat"] = None
            return orig_h2(*a, **kw)

        model.forward_unified = _fu_no_cache  # type: ignore[method-assign]
        model.run_head2_cross = _h2_no_cache  # type: ignore[method-assign]
        try:
            ref = run_specuni_tta_from_raw(
                model, raw, shape, meta, chunk_k=4, tta_cfg=tta_cfg, shared_ctx=sctx_uncached,
            )
        finally:
            model.forward_unified = orig_fu  # type: ignore[method-assign]
            model.run_head2_cross = orig_h2  # type: ignore[method-assign]

    for field in (
        "score_stock_norag",
        "score_tta_norag",
        "ll_fwd_stock",
        "ll_fwd_tta",
        "r_cross_stock",
        "r_cross_tta_norag",
        "p_absent_stock",
        "p_absent_tta",
    ):
        g_t = getattr(got, field)
        r_t = getattr(ref, field)
        assert torch.equal(g_t, r_t), f"{field} mismatch: max_diff={(g_t - r_t).abs().max().item()}"


def test_supports_triton_run_attn_gating(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `supports_triton_run_attn` gates on device, head_dim, dtype (SM75 FP16 / SM80+ BF16), and env."""
    assert not supports_triton_run_attn(torch.device("cpu"), 64, torch.float16)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (7, 5))
    monkeypatch.delenv("CASMI_CASCADE_TRITON_RUN", raising=False)
    cuda_dev = torch.device("cuda", 0)
    assert supports_triton_run_attn(cuda_dev, 64, torch.float16)
    assert not supports_triton_run_attn(cuda_dev, 32, torch.bfloat16)  # SM75 has no native BF16 tensor cores
    assert not supports_triton_run_attn(cuda_dev, 64, torch.float32)
    assert not supports_triton_run_attn(cuda_dev, 48, torch.float16)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (8, 0))
    assert supports_triton_run_attn(cuda_dev, 32, torch.bfloat16)  # SM80+ supports BF16
    monkeypatch.setenv("CASMI_CASCADE_TRITON_RUN", "0")
    assert not supports_triton_run_attn(cuda_dev, 64, torch.float16)
    monkeypatch.setenv("CASMI_CASCADE_TRITON_RUN", "1")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (7, 0))
    assert not supports_triton_run_attn(cuda_dev, 64, torch.float16)
