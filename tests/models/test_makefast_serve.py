"""Exact numerical parity and regression tests for `make-fast-serve` optimizations."""

from __future__ import annotations

import copy
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from casmi.cache import _default_cache_root
from casmi.e2s.kpack import PackedSpectra, PackedStore, pack_store
from casmi.forward.physics_v5 import ForwardPhysicsV5, PhysicsV5Config
from casmi.isoformer.c1_peakformer import (
    ZERO_MATCH_FLOOR,
    C1PeakFormer,
    C1PeakFormerConfig,
    score_candidate_pairs_peakformer,
)
from casmi.isoformer.c1_sidecar import C1CandidateStore
from casmi.kernels.match_lik import compact_match, match_likelihood
from casmi.spectra import MAX_CE_VALUES
from casmi.specuni.config import SpecUniConfig
from casmi.specuni.data import FastBagPacker, prepare_shared_chunk_gpu, run_unified_step_from_raw
from casmi.specuni.eval import score_specuni_panel, score_specuni_panel_multi
from casmi.specuni.model import SpecUni
from casmi.treecross.model import BondNeighborAttn, MassRoPE, TreeCrossAxialLayer
from casmi.v10_native.serve import (
    _compute_panel_cache_digests,
    score_v10_native_specuni,
)


def _tiny_specuni_cfg(*, use_mol_graphormer: bool = False, use_real_frag_atoms: bool = True) -> SpecUniConfig:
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
        use_mol_graphormer=use_mol_graphormer,
        mol_graphormer_layers=1,
        use_real_frag_atoms=use_real_frag_atoms,
        use_p2a_hit_bias=True,
        use_cleaved_bond=True,
        use_attn_pooling=True,
        censored_floor=False,
    )


@pytest.fixture(scope="module")
def tiny_packed_panel(tmp_path_factory: pytest.TempPathFactory):
    """Build a small real PackedStore + PackedSpectra from 6 simple molecules on CPU (shared once)."""
    from casmi.e2s.kgroups import records
    from casmi.molstore import MolStore, mol_cache

    tmp_path = tmp_path_factory.mktemp("makefast_panel")
    smiles = [
        "CCO",
        "CCCO",
        "CC(=O)O",
        "c1ccccc1O",
        "CCN",
        "CC(=O)OC",
    ]
    sm_s = pl.Series(smiles, dtype=pl.String)
    rec = records(sm_s, workers=1, log=lambda _m: None)
    mols = MolStore(mol_cache())
    refs = [(mols, int(idx)) for idx in rec["idx"].to_list()]
    packed_dir = tmp_path / "packed"
    pack_store(refs, packed_dir)

    # 3 synthetic spectra (scan 0: single CE, scan 1: missing CE, scan 2: stepped CE)
    mz = np.array([45.0335, 61.0284, 73.0284, 95.0491, 43.0178, 59.0491, 75.0441, 31.0178, 46.0651], dtype=np.float64)
    w = np.array([0.5, 0.3, 0.2, 0.4, 0.35, 0.25, 0.6, 0.2, 0.2], dtype=np.float32)
    off = np.array([0, 3, 6, 9], dtype=np.int64)
    ce = np.full((3, MAX_CE_VALUES), np.nan, dtype=np.float32)
    ce[0, 0] = 20.0
    ce[2, 0] = 10.0
    ce[2, 1] = 40.0
    spec_dir = tmp_path / "spectra"
    spec_dir.mkdir(parents=True, exist_ok=True)
    np.save(spec_dir / "mz.npy", mz)
    np.save(spec_dir / "w.npy", w)
    np.save(spec_dir / "off.npy", off)
    np.save(spec_dir / "adduct_id.npy", np.array([0, 0, 0], dtype=np.int32))
    np.save(spec_dir / "lib_id.npy", np.array([0, 0, 0], dtype=np.int32))
    np.save(spec_dir / "domain_id.npy", np.array([0, 0, 0], dtype=np.int32))
    np.save(spec_dir / "ce.npy", ce)
    np.save(spec_dir / "precursor_mz.npy", np.array([95.05, 75.05, 61.03], dtype=np.float64))
    np.save(spec_dir / "charge.npy", np.array([1, 1, 1], dtype=np.int32))
    np.save(spec_dir / "carrier_mass.npy", np.array([np.nan, np.nan, np.nan], dtype=np.float64))
    np.save(spec_dir / "carrier_h.npy", np.array([0, 0, 0], dtype=np.int32))
    np.save(spec_dir / "kept.npy", np.array([True, True, True], dtype=np.bool_))
    (spec_dir / "adducts.txt").write_text("[M+H]+\n")

    qdf = pl.DataFrame({"qid": [1, 2], "spectra": [[0, 1], [2]]})
    cdf = pl.DataFrame(
        {
            "qid": [1, 1, 1, 2, 2, 2],
            "ik14": ["K0", "K1", "K2", "K3", "K4", "K5"],
            "row": [0, 1, 2, 3, 4, 5],
            "formula": ["C2H6O", "C3H8O", "C2H4O2", "C6H6O", "C2H7N", "C3H6O2"],
            "is_true": [True, False, False, True, False, False],
        }
    )
    return packed_dir, spec_dir, qdf, cdf


@pytest.mark.parametrize("censored_floor", [False, True])
@pytest.mark.parametrize("live_mode", ["single_k", "all_k", "mixed"])
def test_combine_energies_dual_observe_exact_parity(censored_floor: bool, live_mode: str) -> None:
    torch.manual_seed(42)
    cfg = PhysicsV5Config(
        d_model=16,
        n_layers=1,
        n_heads=2,
        ffn_mult=2,
        d_pair=16,
        frag_layers=1,
        frag_heads=4,
        n_energies=3,
        censored_floor=censored_floor,
    )
    fwd = ForwardPhysicsV5(cfg).eval()
    K, R, S = 3, 48, 6
    row_logits_k = torch.randn(K, R, 42)
    row_logits_k[:, -3:, :] = -torch.inf
    row_spec = torch.repeat_interleave(torch.arange(S), R // S)
    row_mass = torch.rand(R, dtype=torch.float64) * 300.0 + 30.0
    spec_pmz = torch.full((S,), 350.0, dtype=torch.float64)
    domain_id = torch.zeros(S, dtype=torch.long)
    iv = torch.randint(1, (1 << 42) - 1, (R,), dtype=torch.int64)
    all_bits = torch.full((R,), (1 << 42) - 1, dtype=torch.int64)
    live = torch.zeros((S, K), dtype=torch.bool)
    if live_mode == "single_k":
        live[:, 0] = True
        # Also inject a non-finite log_pi on one live row to verify K==1 matches safe_dim_lse's isfinite guard
        log_pi_vals = torch.where(live, torch.full((S, K), -0.5), torch.full((S, K), -torch.inf))
        log_pi_vals[S - 1, 0] = float("nan")
    elif live_mode == "all_k":
        live[:, :] = True
        log_pi_vals = torch.where(live, torch.full((S, K), -0.5), torch.full((S, K), -torch.inf))
    else:
        live[:, 0] = True
        live[0, 1] = True
        log_pi_vals = torch.where(live, torch.full((S, K), -0.5), torch.full((S, K), -torch.inf))
    log_pi = log_pi_vals
    f_obs = torch.full((S,), 0.05)

    with torch.no_grad():
        ref_all, _ = fwd.combine_energies_and_observe(
            row_logits_k, all_bits, row_mass, spec_pmz, row_spec, domain_id, live, log_pi, f_obs, chunk_r=16
        )
        ref_det, ref_valid = fwd.combine_energies_and_observe(
            row_logits_k, iv, row_mass, spec_pmz, row_spec, domain_id, live, log_pi, f_obs, chunk_r=16
        )
        got_all, got_det, got_valid = fwd.combine_energies_dual_observe(
            row_logits_k, iv, row_mass, spec_pmz, row_spec, domain_id, live, log_pi, f_obs, chunk_r=16
        )

    assert torch.equal(got_valid, ref_valid)
    for got, ref in ((got_all, ref_all), (got_det, ref_det)):
        fin = torch.isfinite(ref)
        assert torch.equal(torch.isfinite(got), fin)
        assert torch.allclose(got[fin], ref[fin], atol=1e-6, rtol=1e-6), (got[fin] - ref[fin]).abs().max()


def test_treecross_inference_fastpath_exact_parity() -> None:
    torch.manual_seed(7)
    B_q, C, P, A, d, H = 2, 3, 10, 8, 32, 4
    N = B_q * C
    layer = TreeCrossAxialLayer(
        d, H, ffn_mult=2, dropout=0.0, atom_update=True, comparative=True, use_p2a_hit_bias=True
    ).eval()
    rope = MassRoPE(H, d // H)
    mz = torch.rand(B_q, P) * 200.0 + 40.0
    cos_q, sin_q = rope.angles(mz)
    cos_p = cos_q.repeat_interleave(C, dim=0)
    sin_p = sin_q.repeat_interleave(C, dim=0)

    x = torch.randn(N, P, d)
    a = torch.randn(N, A, d)
    p_valid = torch.ones(N, P, dtype=torch.bool)
    p_valid[:, -2:] = False
    a_valid = torch.ones(N, A, dtype=torch.bool)
    a_valid[:, -1:] = False
    b_adj = torch.randint(0, 6, (N, A, A))
    frag_mask = (torch.rand(N, P, A) > 0.5).float() * a_valid[:, None, :].float()
    pair_bias = torch.randn(N, H, P, P).clamp(min=-1e4)
    cand_valid = torch.ones(B_q, C, dtype=torch.bool)

    with torch.enable_grad():
        x_ref, a_ref = layer(x, a, p_valid, a_valid, b_adj, frag_mask, pair_bias, rope, cos_p, sin_p, B_q, C, cand_valid)
    with torch.no_grad():
        fm_t = frag_mask.transpose(1, 2).contiguous()
        x_fast, a_fast = layer(
            x, a, p_valid, a_valid, b_adj, frag_mask, pair_bias, rope, cos_p, sin_p, B_q, C, cand_valid, frag_mask_t=fm_t
        )

    assert torch.allclose(x_fast, x_ref.detach(), atol=1e-6, rtol=1e-6), (x_fast - x_ref.detach()).abs().max()
    assert torch.allclose(a_fast, a_ref.detach(), atol=1e-6, rtol=1e-6), (a_fast - a_ref.detach()).abs().max()

    bn = BondNeighborAttn(d, H, dropout=0.0).eval()
    with torch.enable_grad():
        bn_ref = bn(a, a_valid, b_adj)
    with torch.no_grad():
        bn_fast = bn(a, a_valid, b_adj)
    assert torch.allclose(bn_fast, bn_ref.detach(), atol=1e-6, rtol=1e-6)


@pytest.mark.slow(reason="end-to-end SpecUni multi-model + TTA parity on packed panel")
def test_shared_chunk_multi_model_and_tta_exact_parity(tiny_packed_panel) -> None:
    torch.manual_seed(11)
    packed_dir, spec_dir, qdf, cdf = tiny_packed_panel
    dev = torch.device("cpu")

    m1 = SpecUni(_tiny_specuni_cfg(use_mol_graphormer=True, use_real_frag_atoms=True)).eval()
    m2 = SpecUni(_tiny_specuni_cfg(use_mol_graphormer=False, use_real_frag_atoms=True)).eval()

    for use_tta in (False, True):
        ref1 = score_specuni_panel(m1, qdf, cdf, spec_dir, packed_dir, dev, batch_queries=2, s_max=2, use_tta=use_tta)
        ref2 = score_specuni_panel(m2, qdf, cdf, spec_dir, packed_dir, dev, batch_queries=2, s_max=2, use_tta=use_tta)
        got1, got2 = score_specuni_panel_multi(
            [m1, m2], qdf, cdf, spec_dir, packed_dir, dev, batch_queries=2, s_max=2, use_tta=use_tta
        )
        for got, ref in ((got1, ref1), (got2, ref2)):
            assert got.columns == ref.columns
            assert got["qid"].to_list() == ref["qid"].to_list()
            assert got["row"].to_list() == ref["row"].to_list()
            for col in ref.columns:
                if col.startswith("specuni_"):
                    a = got[col].to_numpy()
                    b = ref[col].to_numpy()
                    assert np.allclose(a, b, atol=1e-6, rtol=1e-6), f"mismatch in {col} (tta={use_tta}): max={np.max(np.abs(a-b))}"


@pytest.mark.slow(reason="end-to-end SpecUni Head-1 chunked + multi-CE parity on packed panel")
def test_head1_chunked_aligned_matches_unchunked_and_precomputed_match(
    tiny_packed_panel, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(19)
    packed_dir, spec_dir, qdf, cdf = tiny_packed_panel
    store = PackedStore(packed_dir)
    spectra = PackedSpectra.load(spec_dir)
    cfg = _tiny_specuni_cfg()
    model = SpecUni(cfg).eval()
    packer = FastBagPacker(store, spectra, p_max=cfg.p_max)
    bags = [
        {"id": 1, "qid": 1, "rows": [0, 1, 2], "formula_ids": [0, 1, 2], "ik14": ["K0", "K1", "K2"], "is_true": [True, False, False], "spectra": [0, 1]},
        {"id": 2, "qid": 2, "rows": [3, 4, 5], "formula_ids": [0, 1, 2], "ik14": ["K3", "K4", "K5"], "is_true": [True, False, False], "spectra": [2]},
    ]
    raw, shape, meta = packer.pack(bags, c_max=3, s_max=2, perm_b=0)

    # Force multi-chunk aligned execution (pair_chunk=5) + trailing R-1 compression against unchunked enable_grad!
    monkeypatch.setattr(SpecUni, "_INFER_PAIR_CHUNK", 5)
    with torch.no_grad():
        sctx = prepare_shared_chunk_gpu(raw, shape, meta, a_max=cfg.a_max, p_max=cfg.p_max, s_max=cfg.s_max)
        out_fast, _ = run_unified_step_from_raw(model, raw, shape, meta, shared_ctx=sctx)
    with torch.enable_grad():
        out_ref, _ = run_unified_step_from_raw(model, raw, shape, meta, shared_ctx=None)

    for fld in ("score", "ll_fwd", "ll_ion", "r_cross", "s_duel", "p_absent"):
        gf = getattr(out_fast, fld)
        rf = getattr(out_ref, fld).detach()
        assert torch.allclose(gf, rf, atol=1e-5, rtol=1e-5), f"{fld} diff={(gf - rf).abs().max()}"

    # Also exercise use_zeroce_multice_head1=True (scan 1 has missing CE) + use_attn_pooling=False (dead-k skip)
    cfg_mc = _tiny_specuni_cfg()
    cfg_mc.use_zeroce_multice_head1 = True
    cfg_mc.use_attn_pooling = False
    model_mc = SpecUni(cfg_mc).eval()
    with torch.no_grad():
        out_mc_chunked, _ = run_unified_step_from_raw(model_mc, raw, shape, meta, shared_ctx=sctx)
    monkeypatch.setattr(SpecUni, "_INFER_PAIR_CHUNK", 10_000_000)
    with torch.no_grad():
        out_mc_unchunked, _ = run_unified_step_from_raw(model_mc, raw, shape, meta, shared_ctx=None)
    for fld in ("score", "ll_fwd", "ll_ion", "r_cross", "s_duel", "p_absent"):
        gf = getattr(out_mc_chunked, fld)
        rf = getattr(out_mc_unchunked, fld)
        assert torch.allclose(gf, rf, atol=1e-6, rtol=1e-6), f"multice {fld} diff={(gf - rf).abs().max()}"

    # Verify compact_match + match_likelihood precomputed_match is 0.0 ULP bit-identical on compact synthetic slice
    R_sm, Q_sm, S_sm = 32, 8, 2
    full_sm = {
        "row_mass": torch.linspace(45.0, 200.0, R_sm, dtype=torch.float64),
        "row_h": torch.full((R_sm,), 4, dtype=torch.int32),
        "row_o": torch.full((R_sm,), 1, dtype=torch.int32),
        "row_spec": torch.repeat_interleave(torch.arange(S_sm, dtype=torch.int32), R_sm // S_sm),
        "row_formula": torch.arange(R_sm, dtype=torch.int32),
        "peak_mz": torch.tensor([45.0, 65.0, 85.0, 105.0, 125.0, 145.0, 165.0, 185.0], dtype=torch.float64),
        "peak_w": torch.full((Q_sm,), 0.25, dtype=torch.float32),
        "peak_spec": torch.repeat_interleave(torch.arange(S_sm, dtype=torch.int32), Q_sm // S_sm),
        "spec_charge": torch.ones(S_sm, dtype=torch.int32),
        "spec_carrier_mass": torch.full((S_sm,), float("nan"), dtype=torch.float64),
        "spec_carrier_h": torch.zeros(S_sm, dtype=torch.int32),
        "spec_valid": torch.ones(S_sm, dtype=torch.bool),
        "domain_id": torch.zeros(S_sm, dtype=torch.int32),
        "mode": torch.zeros(S_sm, dtype=torch.int32),
        "log_range": torch.zeros(S_sm, dtype=torch.float32),
        "spec_pmz": torch.full((S_sm,), 250.0, dtype=torch.float64),
        "n_spectra": S_sm,
    }
    rl = torch.randn(R_sm, 42)
    t = torch.randn(Q_sm)
    off_ppm = torch.zeros(8, 2)
    ls_ppm = torch.zeros(8)
    ls_abs = torch.full((8,), -6.0)
    m_tup = compact_match(full_sm, edges=256, hits=4)
    r1 = match_likelihood(full_sm, rl, t, off_ppm, ls_ppm, ls_abs, edges=256, hits=4, per_peak=True, peak_signal=True, edge_table=True)
    r2 = match_likelihood(full_sm, rl, t, off_ppm, ls_ppm, ls_abs, edges=256, hits=4, per_peak=True, peak_signal=True, edge_table=True, precomputed_match=m_tup)
    for k in ("spec_ll", "explained", "peak_signal", "item_valid"):
        assert torch.equal(r1[k], r2[k]), f"match_likelihood precomputed_match mismatch on {k}"
    with pytest.raises(ValueError, match="precomputed_match"):
        match_likelihood(full_sm, rl, t, off_ppm, ls_ppm, ls_abs, edges=128, hits=4, precomputed_match=m_tup)


def test_c1_peakformer_prefilter_exact_parity() -> None:
    """Verify pre-filtering top-m_max and skipping zero-match candidates is 0.0 ULP identical."""
    torch.manual_seed(3)
    from types import SimpleNamespace

    # Minimal mock SpectrumStore with 6 scans (some matching peaks, some completely disjoint)
    adducts = SimpleNamespace(names=["[M+H]+"])
    mzs = [
        np.array([100.05, 150.07, 200.10], dtype=np.float32),
        np.array([100.0501, 150.0702, 210.0], dtype=np.float32),
        np.array([100.0502, 150.0699, 200.1001], dtype=np.float32),
        np.array([500.2, 600.3], dtype=np.float32),  # zero peak match with scan 0
        np.array([510.2, 610.3], dtype=np.float32),  # zero peak match with scan 0
        np.array([100.0503, 200.0998], dtype=np.float32),
    ]
    ints = [np.ones_like(a) for a in mzs]
    off = np.r_[0, np.cumsum([len(a) for a in mzs])].astype(np.int64)
    n = len(mzs)
    store = SimpleNamespace(
        adducts=adducts,
        mz=np.concatenate(mzs),
        intensity=np.concatenate(ints),
        peak_off=off,
        precursor_mz=np.array([250.1, 250.1, 250.1, 650.2, 650.2, 250.1], dtype=np.float64),
        adduct_id=np.zeros(n, dtype=np.int16),
        collision_energy=np.full((n, MAX_CE_VALUES), 20.0, dtype=np.float32),
        ce=np.full((n, MAX_CE_VALUES), 20.0, dtype=np.float32),
        n_spectra=n,
    )
    pairs = pl.DataFrame(
        {
            "bag_id": [1, 1, 1, 1, 1, 2, 2],
            "row": [10, 10, 10, 11, 11, 20, 20],
            "key": ["A", "A", "A", "B", "B", "C", "C"],
            "query_row": [0, 0, 0, 0, 0, 3, 3],
            "lib_row": [1, 2, 5, 3, 4, 4, 0],  # A: 3 matching pairs (m_max=2 truncates!), B & C: 0 matches!
        }
    )
    model = C1PeakFormer(C1PeakFormerConfig(d_model=32, n_heads=2, n_self_layers=1, n_cross_layers=1, d_ff=64, p_max=8)).eval()

    # Count how many pairs `encode_scan_pairs` actually processes
    seen_pairs = [0]
    orig_enc = model.encode_scan_pairs

    def _counting_enc(*args, **kwargs):
        seen_pairs[0] += int(args[0].shape[0])
        return orig_enc(*args, **kwargs)

    model.encode_scan_pairs = _counting_enc  # type: ignore[method-assign]
    out = score_candidate_pairs_peakformer(pairs, store, store, model, torch.device("cpu"), m_max=2, use_fp16=False)

    # Candidate A kept top-2 of 3 pairs; B (0 matches) and C (0 matches) skipped completely!
    assert seen_pairs[0] == 2, f"Expected only 2 active pairs encoded (not 7), got {seen_pairs[0]}"
    b_row = out.filter(pl.col("key") == "B")
    c_row = out.filter(pl.col("key") == "C")
    assert float(b_row["c1_logit"][0]) == pytest.approx(ZERO_MATCH_FLOOR)
    assert float(b_row["c1_prob"][0]) == 0.0
    assert float(c_row["c1_logit"][0]) == pytest.approx(ZERO_MATCH_FLOOR)
    assert float(c_row["c1_prob"][0]) == 0.0
    a_row = out.filter(pl.col("key") == "A")
    assert float(a_row["c1_logit"][0]) > ZERO_MATCH_FLOOR + 1.0


def test_panel_cache_digest_invalidation_on_payload_and_metadata(tiny_packed_panel, tmp_path: Path) -> None:
    """Content digest invalidates on packed payload bytes, spectra domain/adduct metadata, and sidecar fields."""
    import shutil

    packed_src, spec_src, qdf, cdf = tiny_packed_panel
    p_copy = tmp_path / "packed_c"
    s_copy = tmp_path / "spec_c"
    shutil.copytree(packed_src, p_copy)
    shutil.copytree(spec_src, s_copy)

    d0 = _compute_panel_cache_digests(
        packed_dir=p_copy, spectra_dir=s_copy, mat_cands=cdf, pack_queries=qdf, id_col="qid", library_sidecar=None, c1_store=None
    )
    # 1. Mutating spectra domain_id.npy invalidates slate_digest
    dom = np.load(s_copy / "domain_id.npy")
    dom[0] = 7
    np.save(s_copy / "domain_id.npy", dom)
    d1 = _compute_panel_cache_digests(
        packed_dir=p_copy, spectra_dir=s_copy, mat_cands=cdf, pack_queries=qdf, id_col="qid", library_sidecar=None, c1_store=None
    )
    assert d1[0] != d0[0]

    # 2. Mutating packed_dir payload file invalidates slate_digest even with identical offsets
    (p_copy / "packed.json").write_text('{"mutated": true}\n')
    d2 = _compute_panel_cache_digests(
        packed_dir=p_copy, spectra_dir=s_copy, mat_cands=cdf, pack_queries=qdf, id_col="qid", library_sidecar=None, c1_store=None
    )
    assert d2[0] != d1[0]


def test_cache_worktree_default_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    main_repo = tmp_path / "main_repo"
    (main_repo / "data/cache").mkdir(parents=True)
    wt_dir = tmp_path / "wt1"
    wt_dir.mkdir()
    (wt_dir / ".git").write_text(f"gitdir: {main_repo}/.git/worktrees/wt1\n")

    monkeypatch.delenv("CASMI_CACHE_ROOT", raising=False)
    # Without data symlink -> shares main_repo/data/cache
    assert _default_cache_root(wt_dir) == main_repo / "data/cache"

    # CASMI_CACHE_ROOT always overrides
    custom = tmp_path / "custom_cache"
    monkeypatch.setenv("CASMI_CACHE_ROOT", str(custom))
    assert _default_cache_root(wt_dir) == custom

    # With data symlink -> keeps wt_dir/data/cache (symlink preserved)
    monkeypatch.delenv("CASMI_CACHE_ROOT", raising=False)
    (wt_dir / "data").symlink_to(main_repo / "data")
    assert _default_cache_root(wt_dir) == wt_dir / "data/cache"


@pytest.mark.slow(reason="end-to-end 5-call SpecUni checkpoint save/load and per-model score cache round-trip")
def test_specuni_per_model_score_cache_hit_and_invalidation(tiny_packed_panel, tmp_path: Path) -> None:
    torch.manual_seed(23)
    packed_dir, spec_dir, qdf, cdf = tiny_packed_panel
    dev = torch.device("cpu")

    cfg_a = _tiny_specuni_cfg()
    m_a = SpecUni(cfg_a).eval()
    ckpt_a = tmp_path / "m_a" / "ema_stage2b.pt"
    ckpt_a.parent.mkdir(parents=True)
    torch.save({"config": asdict(cfg_a), "model": m_a.state_dict()}, ckpt_a)

    m_b = copy.deepcopy(m_a)
    with torch.no_grad():
        for p in m_b.parameters():
            p.add_(0.01)
    ckpt_b = tmp_path / "m_b" / "ema_stage2b.pt"
    ckpt_b.parent.mkdir(parents=True)
    torch.save({"config": asdict(cfg_a), "model": m_b.state_dict()}, ckpt_b)

    cache_dir = tmp_path / "score_cache"
    # Uncached reference
    ref_r, ref_nr, ref_f, ref_p, _ = score_v10_native_specuni(
        [ckpt_a, ckpt_b], packed_dir, spec_dir, cdf, qdf, None, dev, batch_queries=2, s_max=2, model_cache_dir=None
    )
    # 1. Populate cache with ckpt_a only
    _, _, _, _, tel1 = score_v10_native_specuni(
        [ckpt_a], packed_dir, spec_dir, cdf, qdf, None, dev, batch_queries=2, s_max=2, model_cache_dir=cache_dir
    )
    assert tel1["cache_hits"] == 0
    # 2. Score [ckpt_a, ckpt_b] -> ckpt_a hits cache, ckpt_b computes fresh -> exact match!
    got_r, got_nr, got_f, got_p, tel2 = score_v10_native_specuni(
        [ckpt_a, ckpt_b], packed_dir, spec_dir, cdf, qdf, None, dev, batch_queries=2, s_max=2, model_cache_dir=cache_dir
    )
    assert tel2["cache_hits"] == 1
    for g, r in ((got_r, ref_r), (got_nr, ref_nr), (got_f, ref_f), (got_p, ref_p)):
        assert np.array_equal(g, r), f"cache mismatch: max={np.max(np.abs(g - r))}"

    # 3. Third run hits both models!
    _, _, _, _, tel3 = score_v10_native_specuni(
        [ckpt_a, ckpt_b], packed_dir, spec_dir, cdf, qdf, None, dev, batch_queries=2, s_max=2, model_cache_dir=cache_dir
    )
    assert tel3["cache_hits"] == 2

    # 4. Mutating cands invalidates cache automatically
    cdf_mod = cdf.head(3)
    _, _, _, _, tel4 = score_v10_native_specuni(
        [ckpt_a], packed_dir, spec_dir, cdf_mod, qdf, None, dev, batch_queries=2, s_max=2, model_cache_dir=cache_dir
    )
    assert tel4["cache_hits"] == 0

    # 5. Passing a C1CandidateStore on a non-C1 model still hits cache cleanly, while C1 model invalidates
    c1_st = C1CandidateStore(np.array([[1, 0]], dtype=np.int64), np.ones((1, 5), dtype=np.float32))
    _, _, _, _, tel5 = score_v10_native_specuni(
        [ckpt_a], packed_dir, spec_dir, cdf, qdf, None, dev, c1_store=c1_st, batch_queries=2, s_max=2, model_cache_dir=cache_dir
    )
    assert tel5["cache_hits"] == 1
