"""Comprehensive unit tests for SpecMaster-Physics v1 (data embargo, invariants, losses, chunked FP16)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from casmi.spectra import MAX_CE_VALUES
from casmi.specworld.specmaster_physics import (
    SpecMasterPhysicsConfig,
    SpecMasterPhysicsV1,
    compute_specmaster_loss,
)
from casmi.specworld.specmaster_physics_data import (
    build_permuted_swap_bags,
    canonical_embargo_key,
    filter_embargoed_smiles,
    mine_topk_same_formula_tanimoto,
    pack_morgan_bits_big_endian,
    popcount_fp_u64,
)


def _tiny_cfg() -> SpecMasterPhysicsConfig:
    return SpecMasterPhysicsConfig(
        d_mol=64,
        mol_layers=2,
        mol_heads=4,
        d_pair=64,
        frag_layers=1,
        frag_heads=4,
        d_spec=64,
        spec_layers=2,
        spec_heads=4,
        n_fourier=16,
        s_max=4,
        p_max=24,
        a_max=16,
        d_cross=64,
        cross_layers=2,
        cross_heads=4,
        d_frag_peak=16,
        d_peak_duel=32,
        peak_duel_heads=4,
        d_slate=64,
        slate_layers=2,
        slate_heads=4,
        dropout=0.0,
        grad_checkpoint=False,
    )


def _make_synthetic_inputs(
    cfg: SpecMasterPhysicsConfig,
    *,
    B: int = 3,
    K: int = 8,
    null_bag_idx: int | None = None,
    ce_val: float = 35.0,
    seed: int = 42,
):
    g = torch.Generator().manual_seed(seed)
    P, S, A = cfg.p_max, cfg.s_max, cfg.a_max
    mz = torch.rand((B, P), generator=g) * 400.0 + 50.0
    pmz = torch.full((B, P), 480.2, dtype=torch.float32)
    w = torch.rand((B, P), generator=g)
    peak_valid = (torch.arange(P)[None, :] < (P - 4)).expand(B, P).clone()
    if null_bag_idx is not None:
        peak_valid[null_bag_idx] = False
        w[null_bag_idx] = 0.0
    w = w * peak_valid.float()
    w = w / w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    scan_idx = (torch.arange(P)[None, :] % S).expand(B, P).clone()
    adduct = torch.full((B, P), 6, dtype=torch.long)
    polarity = torch.full((B, P), 2, dtype=torch.long)
    ce = torch.full((B, P, MAX_CE_VALUES), float("nan"), dtype=torch.float32)
    ce[:, :, 0] = ce_val
    s_ce = torch.full((B, S, MAX_CE_VALUES), float("nan"), dtype=torch.float32)
    s_ce[:, :, 0] = ce_val
    s_valid = torch.ones((B, S), dtype=torch.bool)
    if null_bag_idx is not None:
        s_valid[null_bag_idx] = False
    spec_bag = {
        "mz": mz,
        "pmz": pmz,
        "w": w,
        "peak_valid": peak_valid,
        "scan_idx": scan_idx,
        "adduct": adduct,
        "polarity": polarity,
        "ce": ce,
        "s_ce": s_ce,
        "s_pmz": torch.full((B, S), 480.2, dtype=torch.float32),
        "s_valid": s_valid,
    }
    atom_states = torch.randn((B, K, A, cfg.d_mol), generator=g)
    atom_valid = torch.arange(A)[None, None, :] < (A - 2)
    atom_valid = atom_valid.expand(B, K, A).clone()
    cand_valid = torch.ones((B, K), dtype=torch.bool)
    ll_fwd = torch.randn((B, K), generator=g)
    e_peak = torch.rand((B, K, P), generator=g)
    gain_peak = torch.randn((B, K, P), generator=g)
    peak_phys = torch.randn((B, K, P, 4 + cfg.d_frag_peak), generator=g)
    phys_sum = torch.randn((B, K, 4), generator=g)
    return spec_bag, atom_states, atom_valid, cand_valid, ll_fwd, e_peak, gain_peak, peak_phys, phys_sum


def test_tautomer_canonical_acetone_enol_embargo():
    k_acetone = canonical_embargo_key("CC(=O)C")
    k_enol = canonical_embargo_key("CC(=C)O")
    assert k_acetone == k_enol == "CSCPPACGZOOCGX"
    kept, dropped = filter_embargoed_smiles(["CC(=C)O", "CC(=O)C", "CCO"], {k_acetone})
    assert dropped == 2
    assert kept == [2]


def test_big_endian_morgan_tanimoto_mining():
    rng = np.random.default_rng(123)
    bits_own = rng.integers(0, 2, size=(2, 2048), dtype=np.uint8)
    bits_cand = np.zeros((4, 2048), dtype=np.uint8)
    bits_cand[0] = bits_own[0]  # identical to owner 0 (different key -> tan=1.0)
    bits_cand[1] = bits_own[0].copy()
    bits_cand[1, :500] = 0  # partial overlap
    bits_cand[2] = 1 - bits_own[0]  # disjoint -> tan=0.0
    bits_cand[3] = bits_own[1]  # identical to owner 1

    fp_own = pack_morgan_bits_big_endian(bits_own)
    fp_cand = pack_morgan_bits_big_endian(bits_cand)
    pop_own = popcount_fp_u64(fp_own)
    pop_cand = popcount_fp_u64(fp_cand)
    assert np.array_equal(pop_own, bits_own.sum(axis=1))
    assert np.array_equal(pop_cand, bits_cand.sum(axis=1))

    # Verify big-endian MSB matches bit 0
    one_bit = np.zeros((1, 2048), dtype=np.uint8)
    one_bit[0, 0] = 1
    assert int(pack_morgan_bits_big_endian(one_bit)[0, 0]) == (1 << 63)

    rows, tans = mine_topk_same_formula_tanimoto(
        owner_mc_row=np.array([100, 200], dtype=np.int64),
        owner_kh=np.array([10, 20], dtype=np.int64),
        owner_grp=np.array([0, 0], dtype=np.int64),
        owner_fp=fp_own,
        owner_pop=pop_own,
        cand_grp_off=np.array([0, 4], dtype=np.int64),
        cand_mc_row=np.array([101, 102, 103, 104], dtype=np.int64),
        cand_kh=np.array([11, 12, 13, 14], dtype=np.int64),
        cand_fp=fp_cand,
        cand_pop=pop_cand,
        k=3,
    )
    assert rows[0, 0] == 101 and np.isclose(tans[0, 0], 1.0, atol=1e-6)
    assert rows[0, 1] == 102 and tans[0, 1] > tans[0, 2]
    assert rows[1, 0] == 104 and np.isclose(tans[1, 0], 1.0, atol=1e-6)


def test_skipped_swap_preserves_orig_target_idx():
    # Case 1: all same formula -> swaps must be skipped, carrying exact orig_target_idx
    same_bags = [
        {"formula": "C10H12O2", "precursor_mz": 165.09, "spectra": [1], "mol_rows": [10, 11], "truth_idx": 1},
        {"formula": "C10H12O2", "precursor_mz": 165.09, "spectra": [2], "mol_rows": [12, 13], "truth_idx": 0},
    ]
    perm_same, swapped_same = build_permuted_swap_bags(same_bags, b_perm=2, rng=np.random.default_rng(0))
    assert len(perm_same) == 2
    assert not swapped_same.any()
    for p in perm_same:
        assert p["orig_target_idx"] == p["truth_idx"]
        assert p["is_swapped"] is False

    # Case 2: distinct formulas -> genuinely swapped, carrying exact orig_target_idx
    diff_bags = [
        {"formula": "C10H12O2", "precursor_mz": 165.09, "spectra": [1], "mol_rows": [10, 11], "truth_idx": 1},
        {"formula": "C15H20O4", "precursor_mz": 265.14, "spectra": [2], "mol_rows": [12, 13], "truth_idx": 0},
    ]
    perm_diff, swapped_diff = build_permuted_swap_bags(diff_bags, b_perm=2, rng=np.random.default_rng(1))
    assert swapped_diff.all()
    for p in perm_diff:
        assert p["orig_target_idx"] == p["truth_idx"]
        assert p["is_swapped"] is True


def test_s_null_exact_zero_vanishing():
    cfg = _tiny_cfg()
    model = SpecMasterPhysicsV1(cfg).eval()
    # Give non-zero weights to score_out so any un-gated bias would show up!
    with torch.no_grad():
        model.slate_duel.score_out.weight.fill_(0.25)

    inputs = _make_synthetic_inputs(cfg, B=3, K=6, null_bag_idx=1)
    with torch.no_grad():
        out = model.forward_from_precomputed_physics(*inputs, chunk_k=3)

    assert float(out.s_total[1].abs().max()) == 0.0
    assert float(out.s_flip[1].abs().max()) == 0.0
    assert float(out.ll_fwd[1].abs().max()) == 0.0
    assert float(out.r_cross[1].abs().max()) == 0.0
    assert float(out.s_slate[1].abs().max()) == 0.0
    assert torch.isfinite(out.s_total).all()


def test_zero_ce_bit_exact_parity_and_q_e_slate_invariance():
    cfg = _tiny_cfg()
    model = SpecMasterPhysicsV1(cfg).eval()
    in_zero = _make_synthetic_inputs(cfg, B=2, K=6, ce_val=0.0, seed=7)
    in_nan = _make_synthetic_inputs(cfg, B=2, K=6, ce_val=float("nan"), seed=7)
    with torch.no_grad():
        out_zero = model.forward_from_precomputed_physics(*in_zero, chunk_k=6)
        out_nan = model.forward_from_precomputed_physics(*in_nan, chunk_k=6)

    assert float((out_zero.s_total - out_nan.s_total).abs().max()) == 0.0
    assert float((out_zero.ce_hat - out_nan.ce_hat).abs().max()) == 0.0
    assert float((out_zero.ce_latent - out_nan.ce_latent).abs().max()) == 0.0
    assert float((out_zero.log_pi_latent - out_nan.log_pi_latent).abs().max()) == 0.0

    # Slate invariance of q(e | S): replace candidate tensors with completely different random tensors
    spec_bag, a, av, cv, ll, ep, gp, pp, ps = in_zero
    in_diff_slate = (spec_bag, a * -2.0 + 1.0, av, cv, ll * 0.1, ep * 0.5, gp * -1.0, pp * 0.3, ps * 2.0)
    with torch.no_grad():
        out_diff = model.forward_from_precomputed_physics(*in_diff_slate, chunk_k=6)
    assert float((out_zero.ce_hat - out_diff.ce_hat).abs().max()) == 0.0
    assert float((out_zero.ce_latent - out_diff.ce_latent).abs().max()) == 0.0
    assert float((out_zero.log_pi_latent - out_diff.log_pi_latent).abs().max()) == 0.0


def test_reciprocal_flip_detach_and_loss_gradients():
    cfg = _tiny_cfg()
    model = SpecMasterPhysicsV1(cfg).train()
    with torch.no_grad():
        model.slate_duel.score_out.weight.normal_(0.0, 0.05)
    spec_bag, a, av, cv, ll, ep, gp, pp, ps = _make_synthetic_inputs(cfg, B=4, K=6, seed=9)
    ll = ll.clone().requires_grad_(True)
    out = model.forward_from_precomputed_physics(spec_bag, a, av, cv, ll, ep, gp, pp, ps, chunk_k=6)

    # Check reciprocal flip detaches ll_fwd before beta_fwd
    grad_ll_from_flip = torch.autograd.grad(out.s_flip.sum(), ll, retain_graph=True, allow_unused=True)[0]
    assert grad_ll_from_flip is None or float(grad_ll_from_flip.abs().max()) == 0.0

    meta = {
        "bag_c_valid": cv,
        "bag_is_perm": torch.tensor([False, False, True, True]),
        "bag_is_swapped": torch.tensor([False, False, True, False]),  # 1 swapped, 1 skipped!
        "bag_truth": torch.tensor([0, 1, 2, 3]),
        "bag_orig_target": torch.tensor([0, 1, 2, 3]),
        "bag_recip_pid": torch.tensor([0, 0, -1, -1]),
        "bag_recip_partner": torch.tensor([1, 0, -1, -1]),
    }
    losses = compute_specmaster_loss(out, meta, spec_bag, model.log_temp, anchor_nll_active=True)
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()

    # Check freeze/unfreeze + L2-SP
    snap = model.head1_snapshot()
    assert float(model.l2_sp_loss(snap).detach()) == 0.0
    model.freeze_head1()
    assert all(not p.requires_grad for p in model.forward_v5.parameters())
    model.unfreeze_head1()
    assert all(p.requires_grad for p in model.forward_v5.parameters())


def test_chunked_inference_parity_and_full_param_count():
    cfg = _tiny_cfg()
    model = SpecMasterPhysicsV1(cfg).eval()
    with torch.no_grad():
        model.slate_duel.score_out.weight.normal_(0.0, 0.05)
    inputs = _make_synthetic_inputs(cfg, B=2, K=12, seed=11)
    with torch.no_grad():
        o_full = model.forward_from_precomputed_physics(*inputs, chunk_k=12)
        o_chunk = model.forward_from_precomputed_physics(*inputs, chunk_k=4)
    assert torch.allclose(o_full.s_total, o_chunk.s_total, atol=1e-5, rtol=1e-4)

    # Full default config parameter count in 35-55M range
    full_cfg = SpecMasterPhysicsConfig()
    full_model = SpecMasterPhysicsV1(full_cfg)
    n_p = full_model.param_count()
    assert 35_000_000 <= n_p <= 55_000_000, f"Unexpected param count: {n_p:,}"
    ckpt = Path("runs/forward/v6b_9p6m_libopen2_zeroce/ema_best.pt")
    if ckpt.is_file():
        full_model.load_forward_v6b_warm_start(ckpt)


@pytest.mark.slow(reason="Loads Forward-v6b checkpoint and real H1 bags for exact CPU parity check")
def test_head1_matches_native_forward_v6b_and_edge_cap_invariance():
    """MANDATORY P0 GATE:
    1. Frozen SpecMasterPhysicsV1 Head-1 `ll_fwd` matches native `ForwardPhysicsV5` (`Forward-v6b`) to <= 1e-4 on real bags.
    2. Real scores & gradients are 0.0 invariant to edge capacity (`edges` vs `edges * 2`).
    3. `frag_to_peak` receives non-zero gradient in Stage 1 when `freeze_head1()` is active.
    """
    from dataclasses import replace

    import polars as pl

    from casmi.e2s.gpumatch import expand, segments
    from casmi.e2s.kpack import PackedSpectra, PackedStore
    from casmi.forward.kinetics import peak_features as gpu_peak_features
    from casmi.specworld.specmaster_physics_data import pack_specmaster_bags

    data_root = Path("/home/marvin/Documents/repositories/casmi/data")
    ckpt = Path("/home/marvin/Documents/repositories/casmi/runs/forward/v6b_9p6m_libopen2_zeroce/ema_best.pt")
    h1_in = data_root / "tmp/iso_rag_20261125/wide-donors/h1-k128-input"
    if not (ckpt.is_file() and h1_in.is_dir()):
        pytest.skip("Real H1/Forward-v6b assets not present")

    h1_b = pl.read_parquet(h1_in / "bags.parquet").head(2)
    h1_c = pl.read_parquet(h1_in / "lists_s3.parquet")
    ms = PackedStore(h1_in / "read-table/packed", sort_formulas=True)
    sp = PackedSpectra.load(h1_in / "read-table/spectra")
    bags = []
    for row in h1_b.select("bag_id", "spectra").iter_rows():
        bid = int(row[0])
        c_rows = [int(x) for x in h1_c.filter(pl.col("bag_id") == bid)["row"].to_list()][:3]
        scans = [int(s) for s in row[1]][:2]
        bags.append({"bag_id": bid, "spectra": scans, "mol_rows": c_rows, "truth_idx": 0})

    packed = pack_specmaster_bags(bags, ms, sp, c_max=3, s_max=2, p_max=64, hits=8, b_perm=0, denoise_mode="ABC")

    # Warm-start SpecMasterPhysicsV1 from Forward-v6b
    cfg = SpecMasterPhysicsConfig(d_spec=64, spec_layers=1, spec_heads=4, d_cross=64, cross_layers=1, cross_heads=4, d_slate=64, slate_layers=1, slate_heads=4, s_max=2, p_max=64, dropout=0.0, grad_checkpoint=False)
    model = SpecMasterPhysicsV1(cfg).eval()
    model.load_forward_v6b_warm_start(ckpt)
    model.freeze_head1()

    # 1. Compare SpecMasterPhysicsV1 Head-1 ll_fwd vs native ForwardPhysicsV5.forward_matched
    with torch.no_grad():
        spec_out = model.spec_enc(packed.spec_bag, apply_ce_dropout=False)
        meta_ext = dict(packed.meta)
        meta_ext["peak_scan_local"] = packed.spec_bag["peak_scan_local"]
        _, _, ll_sm, e_pk_1, _, pk_phys_1, _ = model._score_head1_and_extract_peak_phys(
            packed.raw, packed.shape, spec_out, meta_ext, n_real_pairs=packed.n_real_pairs
        )

        # Native ForwardPhysicsV5.forward_matched on identical expanded batch
        batch_d, match_d = expand(packed.raw, packed.shape)
        s_peaks = packed.raw["s_peaks"].long()
        up_spec, _, up_valid, _ = segments(s_peaks, int(packed.shape.upeaks))
        up_spec_pad = torch.where(up_valid, up_spec, int(s_peaks.shape[0]))
        up_feat = gpu_peak_features(
            packed.raw["p_mz"].double(), packed.raw["p_w"].float(), up_spec_pad, packed.raw["s_pmz"].double(), s_peaks
        )
        up_feat = torch.where(up_valid[:, None], up_feat, torch.zeros_like(up_feat))
        batch_d["peak_feat"] = up_feat[match_d["peak_u"].long()]
        nat_out = model.forward_v5.forward_matched(batch_d, match_d, edges=packed.shape.edges, hits=8, presorted=True)
        nat_bilat = nat_out["bilateral_ll"]

        pidx = packed.meta["bag_pair_idx"].long()
        cv = packed.meta["bag_c_valid"].bool()
        sv = packed.meta["bag_s_valid"].bool()
        p_valid = (pidx >= 0) & cv[:, :, None] & sv[:, None, :]
        nat_ll_bk = (nat_bilat[pidx.clamp(min=0)] * p_valid.float()).sum(dim=-1) / p_valid.float().sum(dim=-1).clamp(min=1.0)
        nat_ll_bk = nat_ll_bk * (spec_out.has_peaks[:, None] & cv).float()

    max_diff = float((ll_sm - nat_ll_bk).abs().max())
    assert max_diff <= 1e-4, f"Head-1 ll_fwd diverged from native Forward-v6b: max_diff={max_diff}"

    # 2. Edge-capacity invariance (edges vs edges * 2) AND Stage-1 frag_to_peak gradient check!
    shape_2x = replace(packed.shape, edges=packed.shape.edges * 2)
    model.train()
    model.freeze_head1()
    model.zero_grad(set_to_none=True)
    out1 = model(packed.raw, packed.shape, packed.spec_bag, packed.meta, apply_ce_dropout=False, n_real_pairs=packed.n_real_pairs)
    out1.r_cross.sum().backward()
    g1 = model.frag_to_peak.weight.grad.detach().clone()
    assert float(g1.abs().max()) > 0.0, "frag_to_peak received ZERO gradient in Stage 1!"

    model.zero_grad(set_to_none=True)
    out2 = model(packed.raw, shape_2x, packed.spec_bag, packed.meta, apply_ce_dropout=False, n_real_pairs=packed.n_real_pairs)
    out2.r_cross.sum().backward()
    g2 = model.frag_to_peak.weight.grad.detach().clone()

    assert float((out1.ll_fwd - out2.ll_fwd).detach().abs().max()) == 0.0
    assert float((out1.r_cross - out2.r_cross).detach().abs().max()) == 0.0
    assert float((g1 - g2).abs().max()) == 0.0
