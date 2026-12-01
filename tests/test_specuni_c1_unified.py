"""Unit tests for SpecUni-C1-Unified (`use_exact_flash_feat` + `use_c1_readout` + `C1CandidateStore`)."""

from __future__ import annotations

import numpy as np
import polars as pl
import torch

from casmi.isoformer.c1_sidecar import (
    C1CandidateStore,
    V4LibraryGuard,
    attach_c1_features,
    build_s3_fit_c1_pairs,
)
from casmi.isoformer.library import (
    C1_FEATURES,
    DONOR_FEATURES,
    PAIR_FEATURES,
    PEAK_FEATURES,
    LibraryDonorReadout,
    LibraryEvidence,
)
from casmi.specuni.config import SpecUniConfig
from casmi.specuni.model import SpecUni


def _make_dummy_evidence(B: int = 2, K: int = 5, P: int = 8, R_peak: int = 2, R: int = 4, *, with_c1: bool = True) -> tuple:
    g = torch.Generator().manual_seed(123)
    peak = torch.rand((B, P, R_peak, PEAK_FEATURES), generator=g)
    peak_valid = torch.rand((B, P, R_peak), generator=g) > 0.3
    direct = peak_valid & (torch.rand((B, P, R_peak), generator=g) > 0.4)
    donor = torch.rand((B, R, DONOR_FEATURES), generator=g)
    pair = torch.rand((B, K, R, PAIR_FEATURES), generator=g)
    same_key = torch.zeros((B, K, R), dtype=torch.bool)
    same_key[:, 0, 0] = True
    donor_valid = torch.ones((B, R), dtype=torch.bool)
    flash_entropy = torch.rand((B, R), generator=g)
    same_metric_key = same_key.clone()
    c1_feat = None
    if with_c1:
        c1_feat = torch.zeros((B, K, C1_FEATURES), dtype=torch.float32)
        # Candidate 0: strong C1 hit; Candidate 1: weak C1 hit; others: no match
        c1_feat[:, 0, :] = torch.tensor([6.5, 0.96, np.log1p(8) / 3.0, 0.90, 1.0])
        c1_feat[:, 1, :] = torch.tensor([-2.0, 0.15, np.log1p(2) / 3.0, 0.25, 1.0])
    ev = LibraryEvidence(
        peak=peak,
        peak_valid=peak_valid,
        direct=direct,
        donor=donor,
        pair=pair,
        same_key=same_key,
        donor_valid=donor_valid,
        flash_entropy=flash_entropy,
        same_metric_key=same_metric_key,
        c1_feat=c1_feat,
    )
    pv = torch.ones((B, P), dtype=torch.bool)
    cv = torch.ones((B, K), dtype=torch.bool)
    cv[1, -1] = False
    w = torch.rand((B, P), generator=g)
    cfid = torch.zeros((B, K), dtype=torch.int64)
    score_0 = torch.randn((B, K), generator=g)
    expl = torch.rand((B, K), generator=g)
    gate = torch.rand((B,), generator=g)
    return ev, pv, cv, w, cfid, (score_0, expl, gate)


def test_backward_compat_and_zero_init_step0_parity() -> None:
    """Default flags match legacy v1..v17 state_dict; enabled flags give exact step-0 parity."""
    ev, pv, cv, w, cfid, ctx = _make_dummy_evidence()

    torch.manual_seed(7)
    legacy = LibraryDonorReadout(d_model=32, d_lib=16, n_heads=4, dropout=0.0, flash_analog=True, direct_logit=True, direct_gate_scale=2.0)
    assert legacy.exact_flash_proj is None
    assert legacy.c1_readout_net is None

    torch.manual_seed(7)
    unified = LibraryDonorReadout(
        d_model=32, d_lib=16, n_heads=4, dropout=0.0, flash_analog=True, direct_logit=True, direct_gate_scale=2.0,
        use_exact_flash_feat=True, use_c1_readout=True, c1_dropout=0.0, c1_gate_scale=5.0,
    )
    # Shared legacy parameter keys must be bit-identical at init (thanks to fork_rng)
    leg_sd = legacy.state_dict()
    uni_sd = unified.state_dict()
    for k, v in leg_sd.items():
        assert torch.equal(v, uni_sd[k]), f"shared param {k} differed at init"

    legacy.eval()
    unified.eval()
    out_leg = legacy.forward_detailed(ev, pv, cv, cv, w, cand_formula_id=cfid)
    out_uni = unified.forward_detailed(ev, pv, cv, cv, w, cand_formula_id=cfid, specuni_ctx=ctx)

    assert torch.allclose(out_leg.pooled, out_uni.pooled, atol=0.0)
    assert torch.allclose(out_leg.r_lib, out_uni.r_lib, atol=0.0)
    assert out_uni.r_lib_c1 is not None
    assert torch.all(out_uni.r_lib_c1 == 0.0)


def test_exact_flash_feat_gradient_flow() -> None:
    """`exact_flash_proj` receives nonzero gradient when `same_key=True` and `flash_entropy > 0`."""
    ev, pv, cv, w, cfid, ctx = _make_dummy_evidence()
    ro = LibraryDonorReadout(
        d_model=32, d_lib=16, n_heads=4, dropout=0.0, flash_analog=True, direct_logit=True,
        use_exact_flash_feat=True, use_c1_readout=False,
    )
    # Unfreeze exact_out / direct_gate from zero so gradient propagates back through vec_exact
    with torch.no_grad():
        ro.exact_out.weight.fill_(0.1)
    out = ro.forward_detailed(ev, pv, cv, cv, w, cand_formula_id=cfid)
    loss = out.pooled.sum() + out.s_exact.sum()
    loss.backward()
    assert ro.exact_flash_proj is not None and ro.exact_flash_proj.weight.grad is not None
    assert ro.exact_flash_proj.weight.grad.abs().sum().item() > 0.0


def test_swapguard_zero_fp_and_k_equivariance() -> None:
    """SwapGuard perm bags (`c1_has_match=False` or `c1_prob=0`) get exact 0.0; K-permutation equivariant."""
    ev, pv, cv, w, cfid, ctx = _make_dummy_evidence()
    ro = LibraryDonorReadout(
        d_model=32, d_lib=16, n_heads=4, dropout=0.0, flash_analog=True, direct_logit=True,
        use_exact_flash_feat=True, use_c1_readout=True, c1_dropout=0.0, c1_gate_scale=5.0,
    ).eval()
    # Give c1_readout_net large nonzero weights & bias to stress-test structural zero-FP guard
    with torch.no_grad():
        ro.c1_readout_net[-1].weight.fill_(1.5)
        ro.c1_readout_net[-1].bias.fill_(2.0)

    # 1. SwapGuard: c1_has_match=False -> exact 0.0 even if c1_logit/c1_prob are large
    cf_sg = ev.c1_feat.clone()
    cf_sg[..., 4] = 0.0
    out_sg = ro.forward_detailed(attach_c1_features(ev, cf_sg), pv, cv, cv, w, cand_formula_id=cfid, specuni_ctx=ctx)
    assert out_sg.r_lib_c1 is not None
    assert torch.all(out_sg.r_lib_c1 == 0.0)

    # 2. Zero-prob guard: c1_has_match=True but c1_prob=0.0 -> exact 0.0
    cf_zp = ev.c1_feat.clone()
    cf_zp[..., 1] = 0.0
    out_zp = ro.forward_detailed(attach_c1_features(ev, cf_zp), pv, cv, cv, w, cand_formula_id=cfid, specuni_ctx=ctx)
    assert out_zp.r_lib_c1 is not None
    assert torch.all(out_zp.r_lib_c1 == 0.0)

    # 3. K-permutation equivariance
    perm = torch.tensor([3, 0, 4, 1, 2])
    out_orig = ro.forward_detailed(ev, pv, cv, cv, w, cand_formula_id=cfid, specuni_ctx=ctx)
    ev_perm = ev._replace(
        pair=ev.pair[:, perm],
        same_key=ev.same_key[:, perm],
        same_metric_key=ev.same_metric_key[:, perm],
        c1_feat=ev.c1_feat[:, perm],
    )
    ctx_perm = (ctx[0][:, perm], ctx[1][:, perm], ctx[2])
    out_perm = ro.forward_detailed(ev_perm, pv, cv[:, perm], cv[:, perm], w, cand_formula_id=cfid[:, perm], specuni_ctx=ctx_perm)
    assert torch.allclose(out_orig.r_lib_c1[:, perm], out_perm.r_lib_c1, atol=1e-5)

    # 4. R == 0 (no analog donors, still has C1 evidence)
    ev_r0 = ev._replace(
        peak=ev.peak[:, :, :0],
        peak_valid=ev.peak_valid[:, :, :0],
        direct=ev.direct[:, :, :0],
        donor=ev.donor[:, :0],
        pair=ev.pair[:, :, :0],
        same_key=ev.same_key[:, :, :0],
        donor_valid=ev.donor_valid[:, :0],
        flash_entropy=ev.flash_entropy[:, :0],
        same_metric_key=ev.same_metric_key[:, :, :0],
    )
    out_r0 = ro.forward_detailed(ev_r0, pv, cv, cv, w, cand_formula_id=cfid, specuni_ctx=ctx)
    assert out_r0.r_lib_c1 is not None
    assert torch.allclose(out_r0.r_lib_c1, out_orig.r_lib_c1, atol=1e-5)


def test_c1_candidate_store_dedup_and_zero_floor() -> None:
    """`C1CandidateStore` deduplicates by max `c1_prob`, floors zero-matched rows to exact 0, and pads missing."""
    df = pl.DataFrame(
        {
            "bag_id": [10, 10, 10, 20],
            "row": [100, 100, 101, 200],
            "c1_logit": [2.0, 5.0, -15.0, 3.0],
            "c1_prob": [0.70, 0.95, 0.0, 0.80],
            "c1_max_n_matched": [4, 7, 0, 5],
            "c1_compat_pol_match_frac": [0.5, 0.9, 0.0, 0.8],
        }
    )
    store = C1CandidateStore.from_dataframe(df)
    out = store.assemble(np.array([10, 20], dtype=np.int64), np.array([[100, 101, -1], [200, 999, -1]], dtype=np.int64))
    assert out.shape == (2, 3, C1_FEATURES)
    # (10, 100) picked max prob 0.95
    assert np.isclose(out[0, 0, 1].item(), 0.95, atol=1e-5)
    assert out[0, 0, 4].item() == 1.0
    # (10, 101) had 0 matched peaks -> exact 0.0 across all 5 dims
    assert torch.all(out[0, 1] == 0.0)
    # Missing & padded -> exact 0.0
    assert torch.all(out[0, 2] == 0.0)
    assert torch.all(out[1, 1] == 0.0)


def test_specuni_forward_rag_from_base_unified() -> None:
    """`SpecUni.forward_rag_from_base` integrates `use_exact_flash_feat` + `use_c1_readout` cleanly."""
    cfg = SpecUniConfig(
        d_mol=32, mol_layers=1, mol_heads=4, d_pair=16, frag_layers=1, frag_heads=2,
        d_spec=32, spec_layers=1, spec_heads=4, d_cross=32, cross_layers=1, cross_heads=4,
        d_duel=16, duel_axial_layers=1, duel_heads=2, n_fourier=8,
        use_library_rag=False, use_exact_flash_feat=True, use_c1_readout=True,
        c1_dropout=0.0, c1_gate_scale=5.0,
    )
    model = SpecUni(cfg).eval()
    model.enable_library_rag()
    assert model.lib_readout is not None
    assert model.lib_readout.use_exact_flash_feat is True
    assert model.lib_readout.use_c1_readout is True

    ev, pv, cv, w, cfid, (score_0, expl, gate) = _make_dummy_evidence(B=2, K=5, P=8)
    h_base = torch.randn((2, 5, 32))
    qp = torch.randn((2, 8, 32))
    ll_fwd = torch.randn((2, 5))
    ll_ion = torch.randn((2, 5))
    s_duel = torch.randn((2, 5))
    unm = torch.rand((2, 5))

    out_nr = model.forward_rag_from_base(
        h_base=h_base, qp=qp, w=w, peak_valid=pv, cand_valid=cv, cand_formula_id=cfid,
        ll_fwd=ll_fwd, ll_ion=ll_ion, s_duel=s_duel, explained_bag=expl, unmatched_bag=unm,
        bag_spec_gate=gate, library=None,
    )
    out_rg = model.forward_rag_from_base(
        h_base=h_base, qp=qp, w=w, peak_valid=pv, cand_valid=cv, cand_formula_id=cfid,
        ll_fwd=ll_fwd, ll_ion=ll_ion, s_duel=s_duel, explained_bag=expl, unmatched_bag=unm,
        bag_spec_gate=gate, library=ev, score_0=out_nr.score,
    )
    # Zero-init step-0 parity: score with RAG+C1 == norag score
    assert torch.allclose(out_nr.score, out_rg.score, atol=1e-5)
    assert out_rg.lib_out is not None and out_rg.lib_out.r_lib_c1 is not None
    assert torch.all(out_rg.lib_out.r_lib_c1 == 0.0)


def test_v4_zero_leakage_s3_fit_pairing(tmp_path) -> None:
    """`build_s3_fit_c1_pairs` strictly excludes blocked keys, held owners, same-lib, and copy-components."""
    # 5 synthetic spectra in meta:
    # row 0: query scan (libA, key K1, mol 1, comp 10)
    # row 1: VALID independent ref (libB, key K1, mol 1, comp 20)
    # row 2: SAME-LIB ref (libA, key K1, mol 1, comp 30) -> MUST BE EXCLUDED
    # row 3: COPY-COMPONENT ref (libB, key K1, mol 1, comp 10) -> MUST BE EXCLUDED
    # row 4: BLOCKED-KEY ref (libB, key K_BLK, mol 2, comp 40) -> MUST BE EXCLUDED
    # row 5: HELD-OWNER ref (libB, key K2, mol 99, comp 50) -> MUST BE EXCLUDED
    k1 = "AAAAAAAAAAAAAA"
    k_blk = "BBBBBBBBBBBBBB"
    k2 = "CCCCCCCCCCCCCC"
    meta = pl.DataFrame(
        {
            "spec_row": [0, 1, 2, 3, 4, 5],
            "mol_id": [1, 1, 1, 1, 2, 99],
            "lib": ["libA", "libB", "libA", "libB", "libB", "libB"],
            "high_res": [True] * 6,
            "mode": ["+"] * 6,
            "adduct": ["[M+H]+"] * 6,
            "precursor_mz": [300.1] * 6,
            "n_peaks": [10] * 6,
            "key": [k1, k1, k1, k1, k_blk, k2],
        }
    )
    guard = V4LibraryGuard(
        store=None,  # type: ignore[arg-type]
        meta=meta,
        components=np.array([10, 20, 30, 10, 40, 50], dtype=np.int64),
        fit_scans=np.array([0, 1, 2, 3, 4, 5], dtype=np.int64),
        held_owners=np.array([99], dtype=np.int64),
        fit_blocked={k_blk},
        eval_blocked={k_blk},
    )
    pl.DataFrame(
        {"bag_id": [1], "spectra": [[0]], "split": ["fit"]}
    ).write_parquet(tmp_path / "bags.parquet")
    pl.DataFrame(
        {
            "bag_id": [1, 1, 1],
            "row": [10, 11, 12],
            "key": [k1, k_blk, k2],
            "is_true": [True, False, False],
            "rank": [1, 2, 3],
        }
    ).write_parquet(tmp_path / "lists_s3.parquet")

    pairs = build_s3_fit_c1_pairs(guard, tmp_path)
    # ONLY (bag_id=1, row=10, key=k1, query_row=0, lib_row=1) should survive!
    assert pairs.height == 1
    assert pairs["lib_row"].to_list() == [1]
    assert pairs["key"].to_list() == [k1]

