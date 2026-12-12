"""Unit tests for IsoFormer invariants (CPU, < 2s budget):
  1. Permutation equivariance in candidate axis K (Arm 1A & Arm 1B).
  2. Exact tail-decoy immunity of Arm 1B when K_ctx hard-context candidates are unchanged.
  3. Exact algebraic cancellation of additive candidate-only prior b(c) and per-spectrum f_spec(c) in loss.
  4. Exact zero-shrinkage property of offdiag_gauge on true (X_i, t_i) margins vs omni gauge.
  5. Exact step-0 identity (r_iso == 0, w_ll == 1.0).
  6. NaN-safe CE handling and large molecule (A=98 atoms) dynamic unpacking.
"""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
import torch

from casmi.forward.train import hidden_matrices
from casmi.isoformer.backbone import BackboneOut
from casmi.isoformer.library import DONOR_FEATURES, PAIR_FEATURES, PEAK_FEATURES, LibraryEvidence
from casmi.isoformer.loss import isoformer_loss, offdiag_gauge
from casmi.isoformer.model import IsoFormer, IsoFormerConfig, PeakBag
from casmi.omni.contracts import EdgeTable, Units
from casmi.training import EMA, ema_decay, lr_at, make_optimizers, set_lr_scale


def _toy_inputs(
    *,
    B_q: int = 4,
    K: int = 8,
    P: int = 12,
    S_bag: int = 3,
    S_all: int = 4,
    M: int = 10,
    d_mol: int = 32,
    d_row: int = 16,
    max_atoms: int = 12,
    seed: int = 0,
) -> tuple[BackboneOut, PeakBag]:
    g = torch.Generator().manual_seed(seed)
    L = max(32, max_atoms + 4)
    rows = M  # 1 molecule per token row for clean toy layout
    T = rows * L
    tok_h = torch.randn(T, d_mol, generator=g)
    mol_tok = torch.arange(M, dtype=torch.int64) * L
    mol_atoms = torch.randint(4, max_atoms + 1, (M,), generator=g, dtype=torch.int64)
    pair_code = torch.zeros(rows, L, L, dtype=torch.uint8)
    F_rows = 24
    row_state = torch.randn(F_rows, d_row, generator=g)

    P_inst = B_q * K * P
    E = 64
    ep = torch.sort(torch.randint(0, P_inst, (E,), generator=g)).values
    table = EdgeTable(
        peak=ep,
        table_row=torch.randint(0, F_rows, (E,), generator=g),
        iso=torch.randint(0, 3, (E,), generator=g),
        col=torch.randint(0, 4, (E,), generator=g),
        log_share=torch.randn(E, generator=g) - 3.0,
        dmz=torch.randn(E, generator=g) * 0.5,
        ppm=torch.randn(E, generator=g) * 2.0,
        gate=torch.randn(E, generator=g),
        n=torch.tensor(E, dtype=torch.int64),
    )
    bb = BackboneOut(
        tok_h=tok_h,
        glob=tok_h[mol_tok],
        pair_code=pair_code,
        mol_tok=mol_tok,
        mol_atoms=mol_atoms,
        n_mols=torch.tensor(M, dtype=torch.int64),
        row_state=row_state,
        spec_ll=torch.randn(B_q * K * S_all, generator=g),
        gate=torch.randn(B_q * P, generator=g),
        log_rho=torch.zeros(B_q * S_all),
        table=table,
        peak_u=torch.arange(P_inst, dtype=torch.int64) % (B_q * P),
        peak_w=torch.rand(P_inst, generator=g).clamp(min=0.01),
        peak_spec=torch.zeros(P_inst, dtype=torch.int64),
        inst_spec=torch.zeros(B_q * K * S_all, dtype=torch.int64),
        u_valid=torch.ones(B_q * S_all, dtype=torch.bool),
        up_spec=torch.zeros(B_q * P, dtype=torch.int64),
        up_valid=torch.ones(B_q * P, dtype=torch.bool),
    )

    mz = torch.rand(B_q, P, generator=g, dtype=torch.float64) * 500.0 + 50.0
    pmz = torch.full((B_q, P), 550.0)
    w = torch.rand(B_q, P, generator=g).clamp(min=0.01)
    w = w / w.sum(dim=-1, keepdim=True)
    scan_idx = torch.randint(0, S_bag, (B_q, P), generator=g)
    # Include deliberate NaNs in CE to verify NaN-safe handling
    ce = torch.full((B_q, P, 4), float("nan"))
    ce[:, :, 0] = 20.0
    ce[0, 0, 0] = float("nan")
    scan_ce = torch.full((B_q, S_bag, 4), float("nan"))
    scan_ce[:, :, 0] = torch.tensor([10.0, 20.0, 40.0])[:S_bag]
    scan_ce[0, 0, 0] = float("nan")
    all_scan_ce = torch.full((B_q, S_all, 4), float("nan"))
    all_scan_ce[:, :, 0] = 25.0

    cand_mol = torch.randint(0, M, (B_q, K), generator=g)
    cand_valid = torch.ones(B_q, K, dtype=torch.bool)
    cand_valid[:, -1] = False  # test masked trailing candidate
    ctx_mask = torch.zeros(B_q, K, dtype=torch.bool)
    ctx_mask[:, : min(4, K - 1)] = True

    inst_peak = torch.arange(P_inst, dtype=torch.int64).view(B_q, K, P)
    bag = PeakBag(
        mz=mz,
        pmz=pmz,
        w=w,
        rank_frac=torch.rand(B_q, P, generator=g),
        log_rank=torch.rand(B_q, P, generator=g),
        raw_peaks=torch.full((B_q, P), 50.0),
        valid=torch.ones(B_q, P, dtype=torch.bool),
        scan_idx=scan_idx,
        adduct=torch.zeros(B_q, P, dtype=torch.int64),
        polarity=torch.ones(B_q, P, dtype=torch.int64),
        ce=ce,
        gate=torch.randn(B_q, P, generator=g),
        scan_valid=torch.ones(B_q, S_bag, dtype=torch.bool),
        scan_adduct=torch.zeros(B_q, S_bag, dtype=torch.int64),
        scan_polarity=torch.ones(B_q, S_bag, dtype=torch.int64),
        scan_ce=scan_ce,
        scan_pmz=torch.full((B_q, S_bag), 550.0),
        scan_raw_peaks=torch.full((B_q, S_bag), 50.0),
        scan_n_peaks=torch.full((B_q, S_bag), 12.0),
        inst_peak=inst_peak,
        all_scan_valid=torch.ones(B_q, S_all, dtype=torch.bool),
        all_scan_adduct=torch.zeros(B_q, S_all, dtype=torch.int64),
        all_scan_polarity=torch.ones(B_q, S_all, dtype=torch.int64),
        all_scan_ce=all_scan_ce,
        all_scan_pmz=torch.full((B_q, S_all), 550.0),
        all_scan_raw_peaks=torch.full((B_q, S_all), 50.0),
        all_scan_n_peaks=torch.full((B_q, S_all), 12.0),
        all_scan_ll=torch.randn(B_q, K, S_all, generator=g) - 2.0,
        cand_mol=cand_mol,
        cand_valid=cand_valid,
        ctx_mask=ctx_mask,
        n_scans_total=torch.full((B_q,), float(S_all)),
    )
    return bb, bag


def _tiny_cfg(comparative: bool) -> IsoFormerConfig:
    return IsoFormerConfig(
        d_model=32,
        n_heads=4,
        q_layers=1,
        ax_layers=2,
        ffn_mult=2,
        d_mol=32,
        d_row=16,
        n_adducts=8,
        graph_adapter_layers=1,
        graph_adapter_heads=4,
        cross_heads=4,
        comparative=comparative,
        ctx_k=4,
        dropout=0.0,
    )


@torch.no_grad()
def test_library_fusion_preserves_old_checkpoint_and_compacts_evidence():
    cfg = replace(_tiny_cfg(comparative=True), use_absent_head=True)
    legacy = IsoFormer(cfg).eval()
    _randomize_zero_inits(legacy)
    model = IsoFormer(replace(cfg, library_analog=True)).eval()
    status = model.load_state_dict(legacy.state_dict(), strict=False)
    assert status.missing_keys and all(key.startswith("library.") for key in status.missing_keys)
    assert not status.unexpected_keys
    bb, bag = _toy_inputs(B_q=3, K=4, P=5)
    bag.cand_valid[1] = False
    base = legacy(bb, bag, return_grounding=True)
    without = model(bb, bag, return_grounding=True)
    for actual, expected in zip(without, base, strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    peak = torch.full((3, 5, 2, PEAK_FEATURES), .4)
    valid = torch.ones((3, 5, 2), dtype=torch.bool)
    donor = torch.zeros((3, 2, DONOR_FEATURES))
    pair = torch.zeros((3, 4, 2, PAIR_FEATURES))
    same_key = torch.zeros((3, 4, 2), dtype=torch.bool)
    same_key[2, 0, 0] = True
    evidence = LibraryEvidence(peak, valid, valid, donor, pair, same_key)
    initial = model(bb, bag, library_features=evidence)
    torch.testing.assert_close(initial.r_iso, base.r_iso, atol=0, rtol=0)

    _randomize_zero_inits(model)
    # No reference aligns for the first active query. Its candidates and the
    # inactive middle query must be identical to the ablated read.
    valid[0] = False
    peak[0] = torch.nan
    reference = model(bb, bag)
    measured = model(bb, bag, library_features=evidence)
    torch.testing.assert_close(measured.score[:2], reference.score[:2], atol=0, rtol=0)
    torch.testing.assert_close(measured.ll_weighted, reference.ll_weighted, atol=0, rtol=0)
    torch.testing.assert_close(measured.z_absent[:2], reference.z_absent[:2], atol=0, rtol=0)
    assert torch.isfinite(measured.r_iso).all()
    assert not torch.equal(measured.r_iso[2], reference.r_iso[2])
    assert not torch.equal(measured.z_absent[2], reference.z_absent[2])


@torch.no_grad()
def test_library_donor_readout_stage2_warmstart_parity_and_effect():
    cfg = replace(_tiny_cfg(comparative=True), use_absent_head=True)
    s2 = IsoFormer(cfg).eval()
    _randomize_zero_inits(s2)
    s3 = IsoFormer(
        replace(cfg, library_analog=True, library_separate_alignments=True, library_donor_readout=True)
    ).eval()
    missing, unexpected = s3.load_stage2_weights(s2.state_dict(), anchor_trunk=True)
    assert not unexpected
    assert any(k.startswith("library_donor.") for k in missing)

    bb, bag = _toy_inputs(B_q=2, K=4, P=5)
    peak = torch.full((2, 5, 2, PEAK_FEATURES), 0.4)
    valid = torch.ones((2, 5, 2), dtype=torch.bool)
    donor = torch.full((2, 2, DONOR_FEATURES), 0.6)
    pair = torch.zeros((2, 4, 2, PAIR_FEATURES))
    pair[:, 0, :, 0] = 0.85
    pair[:, 1, :, 0] = 0.20
    same_key = torch.zeros((2, 4, 2), dtype=torch.bool)
    evidence = LibraryEvidence(peak, valid, valid, donor, pair, same_key)

    # Zero-init step-0 parity with Stage 2
    base = s2(bb, bag)
    step0 = s3(bb, bag, library_features=evidence)
    torch.testing.assert_close(step0.score, base.score, atol=0, rtol=0)
    torch.testing.assert_close(step0.z_absent, base.z_absent, atol=0, rtol=0)

    # Non-zero library_donor weights strictly affect pure-analog score and z_absent even with peak library zeroed
    _randomize_zero_inits(s3)
    s3.library.out.weight.zero_()
    ablated = s3(bb, bag)
    with_lib = s3(bb, bag, library_features=evidence)
    assert torch.isfinite(with_lib.score).all()
    assert not torch.allclose(with_lib.score, ablated.score)
    assert not torch.allclose(with_lib.z_absent, ablated.z_absent)


def test_score_table_rejects_unpermuted_proposal_on_perm_table(tmp_path):
    from casmi.isoformer.eval import score_table

    with pytest.raises(ValueError, match="non-permuted proposal"):
        score_table(
            tmp_path / "ckpt.pt",
            tmp_path / "table_perm",
            tmp_path / "out.parquet",
            mode="topk",
            proposal_path=tmp_path / "table/scores/kin2.parquet",
        )


def test_axial_peak_atom_refresh_zero_init_equivariance_and_warmstart():
    cfg = replace(_tiny_cfg(comparative=True), use_absent_head=True)
    s2 = IsoFormer(cfg).eval()
    _randomize_zero_inits(s2)
    s3 = IsoFormer(replace(cfg, axial_peak_atom=True)).eval()
    missing, unexpected = s3.load_stage2_weights(s2.state_dict(), anchor_trunk=True)
    assert not unexpected
    assert any(".atom_cross." in k for k in missing)

    bb, bag = _toy_inputs(B_q=2, K=6, P=8)
    with torch.no_grad():
        base = s2(bb, bag)
        step0 = s3(bb, bag)
    torch.testing.assert_close(step0.score, base.score, atol=0.0, rtol=0.0)
    torch.testing.assert_close(step0.z_absent, base.z_absent, atol=0.0, rtol=0.0)

    # Non-zero atom_cross weights preserve exact K-equivariance, tail-decoy immunity, and finite grads
    _randomize_zero_inits(s3)
    out1 = s3(bb, bag)
    assert torch.isfinite(out1.score).all()
    assert not torch.allclose(out1.score, base.score)
    out1.score.sum().backward()
    assert all(
        torch.isfinite(p.grad).all()
        for n, p in s3.named_parameters()
        if ".atom_cross." in n and p.grad is not None
    )

    perm = torch.tensor([3, 1, 4, 0, 2, 5])
    bag_p = bag._replace(
        inst_peak=bag.inst_peak[:, perm],
        all_scan_ll=bag.all_scan_ll[:, perm],
        cand_mol=bag.cand_mol[:, perm],
        cand_valid=bag.cand_valid[:, perm],
        ctx_mask=bag.ctx_mask[:, perm],
    )
    with torch.no_grad():
        out_p = s3(bb, bag_p)
    torch.testing.assert_close(out_p.score, out1.score.detach()[:, perm], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_p.z_absent, out1.z_absent.detach(), atol=1e-5, rtol=1e-5)


def _randomize_zero_inits(model: IsoFormer) -> None:
    """Perturb zero-init residual projections so equivariance & invariance tests exercise non-trivial weights."""
    g = torch.Generator().manual_seed(42)
    with torch.no_grad():
        for p in model.parameters():
            if p.abs().max().item() == 0.0:
                p.copy_(torch.randn(p.shape, generator=g) * 0.1)


@pytest.mark.parametrize("comparative", [False, True])
def test_zero_init_identity_and_nan_safety(comparative: bool):
    bb, bag = _toy_inputs()
    model = IsoFormer(_tiny_cfg(comparative)).eval()
    out = model(bb, bag)
    assert torch.isfinite(out.score).all()
    assert torch.allclose(out.r_iso, torch.zeros_like(out.r_iso), atol=1e-6)
    assert torch.allclose(out.w_ll, torch.ones_like(out.w_ll), atol=1e-6)
    assert (out.score[:, -1] == 0.0).all()  # invalid candidate masked to 0


@pytest.mark.parametrize("comparative", [False, True])
def test_candidate_permutation_equivariance(comparative: bool):
    bb, bag = _toy_inputs(B_q=2, K=8, P=10)
    model = IsoFormer(_tiny_cfg(comparative)).eval()
    _randomize_zero_inits(model)
    out1 = model(bb, bag)

    perm = torch.tensor([3, 0, 6, 1, 7, 2, 5, 4], dtype=torch.int64)
    bag_p = bag._replace(
        inst_peak=bag.inst_peak[:, perm, :],
        all_scan_ll=bag.all_scan_ll[:, perm, :],
        cand_mol=bag.cand_mol[:, perm],
        cand_valid=bag.cand_valid[:, perm],
        ctx_mask=bag.ctx_mask[:, perm],
    )
    out2 = model(bb, bag_p)
    assert torch.allclose(out1.r_iso[:, perm], out2.r_iso, atol=1e-5)
    assert torch.allclose(out1.score[:, perm], out2.score, atol=1e-5)


def test_arm1b_tail_decoy_immunity():
    """Adding extra non-context tail decoys MUST NOT change Arm 1B scores of existing candidates."""
    bb, bag = _toy_inputs(B_q=2, K=12, P=10)
    model = IsoFormer(_tiny_cfg(comparative=True)).eval()
    _randomize_zero_inits(model)

    # First 4 candidates are ctx_mask=True; candidates 4..7 are extra valid; 8..11 are tail decoys
    bag_small = bag._replace(
        inst_peak=bag.inst_peak[:, :8, :],
        all_scan_ll=bag.all_scan_ll[:, :8, :],
        cand_mol=bag.cand_mol[:, :8],
        cand_valid=torch.ones(2, 8, dtype=torch.bool),
        ctx_mask=torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0]] * 2, dtype=torch.bool),
    )
    bag_big = bag._replace(
        cand_valid=torch.ones(2, 12, dtype=torch.bool),
        ctx_mask=torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]] * 2, dtype=torch.bool),
    )
    out_small = model(bb, bag_small)
    out_big = model(bb, bag_big)
    assert torch.allclose(out_small.r_iso, out_big.r_iso[:, :8], atol=1e-5)


def test_large_molecule_98_atoms_no_truncation():
    """Verify dynamic A_batch handles W1's max 98 heavy atoms without truncation or NaN."""
    bb, bag = _toy_inputs(B_q=1, K=4, P=8, M=4, max_atoms=98)
    bb = bb._replace(mol_atoms=torch.tensor([98, 50, 20, 97], dtype=torch.int64))
    model = IsoFormer(_tiny_cfg(comparative=True)).eval()
    _randomize_zero_inits(model)
    out = model(bb, bag)
    assert torch.isfinite(out.score).all()


def test_loss_gauge_and_prior_cancellation():
    """Verify donor-centred CE + QCE cancel both b(c) and w_eff * f_spec(c), and offdiag_gauge has zero truth bias."""
    U, K, C = 2, 3, 6
    g = torch.Generator().manual_seed(7)
    ll_per_w = torch.randn(U, K, C, generator=g)
    w_eff = torch.tensor([[[1.5], [2.5], [3.0]], [[1.0], [4.0], [2.0]]]).expand(U, K, C)
    ll = ll_per_w * w_eff
    r = torch.randn(U, K, C, generator=g)
    u = Units(
        k=torch.tensor([3, 2]),
        n=torch.tensor([6, 5]),
        truth=torch.tensor([[0, 1, 2], [0, 1, 0]]),
        mol=torch.arange(U * C).view(U, C),
        member=torch.tensor([[True, True, True], [True, True, False]]),
        live=torch.tensor([[[True] * 6] * 3, [[True] * 5 + [False], [True] * 5 + [False], [False] * 6]]),
        prior_den=torch.ones(U, K, C, dtype=torch.bool),
        logw=torch.zeros(U, C),
        query=None,
    )
    base = isoformer_loss(ll, w_eff, r, u, gauge_weight=0.0)

    # Add arbitrary candidate-only prior b(c) to r AND per-spectrum bias w_eff * f_spec(c) to ll
    b_c = torch.randn(U, 1, C, generator=g) * 5.0
    f_c = torch.randn(U, 1, C, generator=g) * 3.0
    shifted = isoformer_loss(ll + w_eff * f_c, w_eff, r + b_c, u, gauge_weight=0.0)
    assert math.isclose(base.ce.item(), shifted.ce.item(), rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(base.qce.item(), shifted.qce.item(), rel_tol=1e-5, abs_tol=1e-5)

    # Off-diagonal gauge must be 0 when all non-matching cells are 0 even if matching truth cells are +10!
    r_ideal = torch.zeros(U, K, C)
    r_ideal[0, 0, 0] = 10.0
    r_ideal[0, 1, 1] = 10.0
    r_ideal[0, 2, 2] = 10.0
    r_ideal[1, 0, 0] = 10.0
    r_ideal[1, 1, 1] = 10.0
    og = offdiag_gauge(r_ideal, u)
    assert og["gauge"].item() == 0.0
    assert og["gauge_spread"].item() == 0.0
    assert og["truth_gauge"].item() == 0.0

    # Sparse prior on truth columns (c in {0, 1} on a 64-col unit): truth_gauge must NOT be diluted by 62 decoys,
    # while preserving exact zero gradient on matching diagonal (i, truth[i]) cells!
    C_wide = 64
    u_wide = Units(
        k=torch.tensor([2], dtype=torch.long),
        n=torch.tensor([C_wide], dtype=torch.long),
        truth=torch.tensor([[0, 1]], dtype=torch.long),
        mol=torch.arange(C_wide).view(1, C_wide),
        member=torch.tensor([[True, True]]),
        live=torch.ones(1, 2, C_wide, dtype=torch.bool),
        prior_den=torch.ones(1, 2, C_wide, dtype=torch.bool),
        logw=torch.zeros(1, C_wide),
        query=None,
    )
    r_sparse = torch.zeros(1, 2, C_wide, requires_grad=True)
    with torch.no_grad():
        # Sparse NP-like prior +3.0 on truth columns 0 and 1 across both donors
        r_sparse[:, :, 0] = 3.0
        r_sparse[:, :, 1] = 3.0
    og_w = offdiag_gauge(r_sparse, u_wide)
    assert math.isclose(og_w["truth_gauge"].item(), 2.0 * 9.0, rel_tol=1e-5)
    # Diluted gauge is ~63x smaller than truth_gauge on a 64-col unit
    assert og_w["truth_gauge"].item() > 50.0 * og_w["gauge"].item()
    og_w["truth_gauge"].backward()
    # Zero gradient on diagonal truth cells (0, 0) and (1, 1); non-zero on off-diagonal truth cells (0, 1) and (1, 0)!
    assert r_sparse.grad[0, 0, 0].item() == 0.0
    assert r_sparse.grad[0, 1, 1].item() == 0.0
    assert r_sparse.grad[0, 0, 1].item() > 1.0
    assert r_sparse.grad[0, 1, 0].item() > 1.0

    # isoformer_loss with truth_gauge_weight=0.0 matches default; >0 strictly adds truth_gauge / denom
    ll_w = torch.zeros(1, 2, C_wide)
    we_w = torch.ones(1, 2, C_wide)
    r_d = r_sparse.detach()
    l_base = isoformer_loss(ll_w, we_w, r_d, u_wide, gauge_weight=0.2)
    l_zero = isoformer_loss(ll_w, we_w, r_d, u_wide, gauge_weight=0.2, truth_gauge_weight=0.0)
    l_tg = isoformer_loss(ll_w, we_w, r_d, u_wide, gauge_weight=0.2, truth_gauge_weight=0.25)
    assert math.isclose(l_base.total.item(), l_zero.total.item(), rel_tol=1e-7)
    assert math.isclose(l_tg.total.item() - l_base.total.item(), 0.25 * 9.0, rel_tol=1e-5)

    # Stage3TrainConfig defaults keep single-query s3_r_only_weight=0.0 separate from donor-centred S2 r_only_weight
    from casmi.isoformer.train_s3 import Stage3TrainConfig

    s3_cfg = Stage3TrainConfig(r_only_weight=0.5, truth_gauge_weight=0.25)
    assert s3_cfg.r_only_weight == 0.5
    assert s3_cfg.s3_r_only_weight == 0.0
    assert s3_cfg.truth_gauge_weight == 0.25


def test_active_query_compaction_exact():
    """Verify active-query compaction skips dead queries with bit-exact parity on active queries."""
    bb, bag = _toy_inputs(B_q=3, K=6, P=8)
    model = IsoFormer(_tiny_cfg(comparative=True)).eval()
    _randomize_zero_inits(model)
    out_full = model(bb, bag)

    # Mark query 1 completely dead (padded)
    cv = bag.cand_valid.clone()
    cv[1] = False
    bag_pad = bag._replace(cand_valid=cv)
    out_pad = model(bb, bag_pad)
    assert (out_pad.score[1] == 0.0).all()
    assert torch.allclose(out_pad.score[0], out_full.score[0], atol=1e-5)
    assert torch.allclose(out_pad.score[2], out_full.score[2], atol=1e-5)


def test_optimizer_ema_and_grounding():
    """Exercise full training step APIs (hidden_matrices, NorMuon+AdamW, lr_at, EMA, return_grounding)."""
    from types import SimpleNamespace

    bb, bag = _toy_inputs(B_q=4, K=6, P=8)
    model = IsoFormer(_tiny_cfg(comparative=True))
    cfg = SimpleNamespace(
        optimizer="normuon", lr=3e-4, muon_lr=3e-3, weight_decay=0.02, muon_wd=0.02,
        ema_epochs=0.25, min_lr_frac=0.05, schedule="cosine",
    )
    opts = make_optimizers(model, hidden_matrices(model), cfg)
    ema = EMA(list(model.parameters()), decay=ema_decay(cfg, 100))

    out = model(bb, bag, return_grounding=True)
    assert out.peak_grounding is not None and out.peak_grounding.shape == (4, 6, 8)
    U, K_m, C = 2, 2, 6
    u = Units(
        k=torch.tensor([2, 2]),
        n=torch.tensor([5, 5]),
        truth=torch.tensor([[0, 1], [2, 3]]),
        mol=torch.zeros(U, C, dtype=torch.int64),
        member=torch.ones(U, K_m, dtype=torch.bool),
        live=torch.tensor([[[True] * 5 + [False]] * 2] * 2),
        prior_den=torch.ones(U, K_m, C, dtype=torch.bool),
        logw=torch.zeros(U, C),
        query=None,
    )
    loss = isoformer_loss(
        out.ll_weighted.view(U, K_m, C), out.w_eff.view(U, K_m, C), out.r_iso.view(U, K_m, C), u, gauge_weight=0.05
    )
    loss.total.backward()
    scale = lr_at(5, 100, 10, cfg) / cfg.lr
    set_lr_scale(opts, scale)
    for o in opts:
        o.step()
        o.zero_grad(set_to_none=True)
    ema.update()
    with ema.applied():
        out2 = model(bb, bag)
        assert torch.isfinite(out2.score).all()


@pytest.mark.parametrize("comparative", [False, True])
def test_bf16_autocast_with_active_compaction(comparative: bool):
    """Under bf16 autocast with dead padding queries, forward/backward/grounding must stay fp32 at outputs & finite."""
    torch.manual_seed(11)
    U, K_m, C, P = 2, 3, 6, 8
    bb, bag = _toy_inputs(B_q=U * K_m, K=C, P=P)
    # Mark query 2 (unit 0 member 2) and query 5 (unit 1 member 2) as dead padding so compaction runs
    cv = bag.cand_valid.clone()
    vl = bag.valid.clone()
    cv[[2, 5]] = False
    vl[[2, 5]] = False
    bag_pad = bag._replace(cand_valid=cv, valid=vl)

    model = IsoFormer(_tiny_cfg(comparative=comparative))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = model(bb, bag_pad, return_grounding=True)

    for t in (out.score, out.ll_weighted, out.w_eff, out.r_iso, out.w_ll, out.peak_grounding):
        assert t is not None
        assert t.dtype == torch.float32
        assert torch.isfinite(t).all()
        _ = t.detach().cpu().numpy()  # verifies eval.py numpy export safety

    u = Units(
        k=torch.tensor([2, 2]),
        n=torch.tensor([5, 5]),
        truth=torch.tensor([[0, 1, 0], [2, 3, 0]]),
        mol=torch.zeros(U, C, dtype=torch.int64),
        member=torch.tensor([[True, True, False], [True, True, False]]),
        live=torch.tensor([[[True] * 5 + [False]] * 2 + [[False] * 6]] * 2),
        prior_den=torch.ones(U, K_m, C, dtype=torch.bool),
        logw=torch.zeros(U, C),
        query=None,
    )
    loss = isoformer_loss(
        out.ll_weighted.view(U, K_m, C), out.w_eff.view(U, K_m, C), out.r_iso.view(U, K_m, C), u, gauge_weight=0.05
    )
    assert torch.isfinite(loss.total)
    loss.total.backward()


def test_full_ctx_selection_exact_coverage():
    """`_build_full_ctx_selection` must cover every ok row once as primary with exact top-32 anchors in every chunk."""
    import numpy as np
    import polars as pl

    from casmi.isoformer.eval import _build_full_ctx_selection

    # Query 0: 100 ok rows + 2 not-ok rows; Query 1: 20 ok rows (<=64 single chunk)
    q0 = pl.DataFrame({
        "orig_idx": np.arange(102, dtype=np.uint32),
        "qid": np.zeros(102, dtype=np.uint32),
        "row": np.arange(1000, 1102, dtype=np.int64),
        "ok": [True] * 100 + [False] * 2,
        "_rk": np.arange(1, 103, dtype=np.float64),
    })
    q1 = pl.DataFrame({
        "orig_idx": np.arange(102, 122, dtype=np.uint32),
        "qid": np.ones(20, dtype=np.uint32),
        "row": np.arange(2000, 2020, dtype=np.int64),
        "ok": [True] * 20,
        "_rk": np.arange(1, 21, dtype=np.float64),
    })
    sel = _build_full_ctx_selection(pl.concat([q0, q1]), ctx_k=32, cands=64)
    pri = sel.filter(pl.col("is_primary"))
    # Every ok row (100 + 20 = 120) appears exactly once as primary
    assert pri.height == 120
    assert pri["orig_idx"].n_unique() == 120
    # Query 0 has 3 chunks: [0..31 + 32..63], [0..31 + 64..95], [0..31 + 96..99] -> all <= 64
    q0_chunks = sel.filter(pl.col("qid") == 0).group_by("unit_q").len()
    assert q0_chunks.height == 3
    assert q0_chunks["len"].max() <= 64
    # Every chunk of query 0 starts with the exact top-32 anchors (orig_idx 0..31)
    for uq in q0_chunks["unit_q"].to_list():
        sub = sel.filter(pl.col("unit_q") == uq)
        assert (sub["orig_idx"].to_numpy()[:32] == np.arange(32)).all()


def _toy_stage2_inputs(
    *,
    B_q: int = 4,
    K: int = 8,
    P: int = 10,
    S_bag: int = 3,
    S_all: int = 4,
    M: int = 8,
    d_mol: int = 32,
    d_row: int = 16,
    seed: int = 5,
) -> tuple[BackboneOut, PeakBag]:
    """Extend `_toy_inputs` with all Stage 2 fields (frag masks, formula rows, ann_table, bb_log_rho, hard_cols)."""
    from casmi.inverse.annotate import N_ANN, N_ELEMENTS

    bb, bag = _toy_inputs(B_q=B_q, K=K, P=P, S_bag=S_bag, S_all=S_all, M=M, d_mol=d_mol, d_row=d_row, seed=seed)
    g = torch.Generator().manual_seed(seed + 100)
    rows, L, _ = bb.pair_code.shape
    T = rows * L
    F_rows = bb.row_state.shape[0]
    SL = M * 4  # 4 fragment slots per molecule (1 chunk per molecule)

    tok_mol = torch.arange(M, dtype=torch.int64).repeat_interleave(L)
    tok_kind = torch.zeros(T, dtype=torch.int64)
    for m in range(M):
        base = m * L
        tok_kind[base] = 1  # glob
        tok_kind[base + 1 : base + 1 + int(bb.mol_atoms[m].item())] = 2  # atoms

    frag_mol = torch.arange(M, dtype=torch.int64).repeat_interleave(4)
    frag_base = frag_mol * 0 + 1  # atom tokens start at offset 1 within each molecule row
    frag_lo = torch.randint(1, 31, (SL,), generator=g, dtype=torch.int64)
    frag_hi = torch.zeros(SL, dtype=torch.int64)
    chunk_row = torch.arange(M, dtype=torch.int64)
    slot_formula = torch.randint(0, F_rows, (SL,), generator=g, dtype=torch.int64)
    formula_mol = torch.randint(0, M, (F_rows,), generator=g, dtype=torch.int64)
    formula_vec = torch.randint(0, 6, (F_rows, N_ELEMENTS), generator=g, dtype=torch.int16)

    bb2 = bb._replace(
        formula_mol=formula_mol,
        formula_vec=formula_vec,
        slot_formula=slot_formula,
        frag_lo=frag_lo,
        frag_hi=frag_hi,
        frag_base=frag_base,
        chunk_row=chunk_row,
        frag_mol=frag_mol,
        tok_mol=tok_mol,
        tok_kind=tok_kind,
        edge_overflow=torch.tensor(0, dtype=torch.int64),
    )

    N_ann = 32
    ann_table = torch.zeros((N_ann, N_ANN + 2), dtype=torch.int16)
    ann_table[1:, : 2 * N_ELEMENTS] = torch.randint(0, 8, (N_ann - 1, 2 * N_ELEMENTS), generator=g, dtype=torch.int16)
    ann_table[1:, N_ANN - 4] = 1  # matched
    ann_table[1:, N_ANN - 3] = 2  # ambiguity
    ann_table[1:, N_ANN - 2] = 0  # kind
    ann_table[1:, N_ANN - 1] = 15  # 1.5 ppm
    ann_table[1:, N_ANN] = 1  # prec matched
    ann_table[1:, N_ANN + 1] = -10  # -1.0 ppm

    cand_ann_idx = torch.randint(0, N_ann, (B_q, K, P), generator=g, dtype=torch.int64)
    bb_log_rho = torch.randn(B_q, S_all, generator=g) * 0.5
    hard_cols = torch.zeros(B_q, K, dtype=torch.bool)
    hard_cols[:, : min(3, K - 1)] = True

    bag2 = bag._replace(
        all_scan_bb_log_rho=bb_log_rho,
        ann_table=ann_table,
        cand_ann_idx=cand_ann_idx,
        hard_cols=hard_cols,
    )
    return bb2, bag2


def _tiny_stage2_cfg() -> IsoFormerConfig:
    return IsoFormerConfig(
        d_model=32,
        n_heads=4,
        q_layers=1,
        ax_layers=2,
        ffn_mult=2,
        d_mol=32,
        d_row=16,
        n_adducts=8,
        graph_adapter_layers=2,
        graph_adapter_heads=4,
        graph_adapter_ffn_mult=4,
        cross_heads=4,
        comparative=True,
        ctx_k=4,
        dropout=0.0,
        frag_atom_bind=True,
        row_context=True,
        anchor_bb_log_rho=True,
        use_subformula_ann=True,
        cand_struct_bias=True,
    )


def test_stage2_zero_init_bf16_and_active_compaction():
    """All Stage 2 modules active: step-0 identity, bf16 autocast with dead queries (ann_table preserved), finite grads."""
    U, K_m, C, P = 2, 3, 8, 10
    bb, bag = _toy_stage2_inputs(B_q=U * K_m, K=C, P=P)
    # Mark dead queries so active-query compaction runs AND verify shared ann_table is NOT sliced!
    cv = bag.cand_valid.clone()
    vl = bag.valid.clone()
    cv[[2, 5]] = False
    vl[[2, 5]] = False
    bag_pad = bag._replace(cand_valid=cv, valid=vl)

    model = IsoFormer(_tiny_stage2_cfg())
    out0 = model.eval()(bb, bag_pad)
    assert torch.allclose(out0.r_iso, torch.zeros_like(out0.r_iso), atol=1e-6)
    assert torch.allclose(out0.w_ll, torch.ones_like(out0.w_ll), atol=1e-6)
    assert (out0.score[[2, 5]] == 0.0).all()

    # Perturb zero-inits & verify bf16 autocast forward + backward + hard_aux_weight
    _randomize_zero_inits(model)
    model.train()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = model(bb, bag_pad, return_grounding=True)
    for t in (out.score, out.ll_weighted, out.w_eff, out.r_iso, out.w_ll, out.peak_grounding):
        assert t is not None and t.dtype == torch.float32 and torch.isfinite(t).all()

    u = Units(
        k=torch.tensor([2, 2]),
        n=torch.tensor([7, 7]),
        truth=torch.tensor([[0, 1, 0], [2, 3, 0]]),
        mol=torch.zeros(U, C, dtype=torch.int64),
        member=torch.tensor([[True, True, False], [True, True, False]]),
        live=torch.tensor([[[True] * 7 + [False]] * 2 + [[False] * 8]] * 2),
        prior_den=torch.ones(U, K_m, C, dtype=torch.bool),
        logw=torch.zeros(U, C),
        query=None,
    )
    hc = bag_pad.hard_cols.view(U, K_m, C)[:, 0, :]
    loss = isoformer_loss(
        out.ll_weighted.view(U, K_m, C), out.w_eff.view(U, K_m, C), out.r_iso.view(U, K_m, C), u,
        gauge_weight=0.05, hard_cols=hc, hard_aux_weight=0.5,
    )
    assert loss.hard_ce is not None and torch.isfinite(loss.total)
    loss.total.backward()
    # Every Stage 2 submodule must receive finite non-empty gradients
    for mod in (model.frag_row_binder, model.row_context, model.ann_proj, model.cand_struct_proj):
        assert mod is not None
        grads = [p.grad for p in mod.parameters() if p.grad is not None]
        assert len(grads) > 0 and all(torch.isfinite(g).all() for g in grads)


def test_stage2_equivariance_and_tail_decoy_immunity():
    """All Stage 2 modules active (incl. ann_proj & cand_struct_bias): exact K-equivariance & tail-decoy immunity."""
    bb, bag = _toy_stage2_inputs(B_q=2, K=10, P=8)
    model = IsoFormer(_tiny_stage2_cfg()).eval()
    _randomize_zero_inits(model)

    # 1. Candidate permutation equivariance
    out1 = model(bb, bag)
    perm = torch.tensor([4, 0, 7, 1, 9, 2, 6, 3, 8, 5], dtype=torch.int64)
    bag_p = bag._replace(
        inst_peak=bag.inst_peak[:, perm, :],
        all_scan_ll=bag.all_scan_ll[:, perm, :],
        cand_mol=bag.cand_mol[:, perm],
        cand_valid=bag.cand_valid[:, perm],
        ctx_mask=bag.ctx_mask[:, perm],
        cand_ann_idx=bag.cand_ann_idx[:, perm, :],
    )
    out2 = model(bb, bag_p)
    assert torch.allclose(out1.r_iso[:, perm], out2.r_iso, atol=1e-5)
    assert torch.allclose(out1.score[:, perm], out2.score, atol=1e-5)

    # 2. Exact tail-decoy immunity when K_ctx hard-context candidates are unchanged
    bag_small = bag._replace(
        inst_peak=bag.inst_peak[:, :6, :],
        all_scan_ll=bag.all_scan_ll[:, :6, :],
        cand_mol=bag.cand_mol[:, :6],
        cand_valid=torch.ones(2, 6, dtype=torch.bool),
        ctx_mask=torch.tensor([[1, 1, 1, 1, 0, 0]] * 2, dtype=torch.bool),
        cand_ann_idx=bag.cand_ann_idx[:, :6, :],
    )
    bag_big = bag._replace(
        cand_valid=torch.ones(2, 10, dtype=torch.bool),
        ctx_mask=torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0, 0, 0]] * 2, dtype=torch.bool),
    )
    assert torch.allclose(model(bb, bag_small).r_iso, model(bb, bag_big).r_iso[:, :6], atol=1e-5)


def test_graph_adapter_bias_parity_and_l2sp():
    """Direct-index `_attention_bias` matches one-hot reference exactly, and `l2_sp_loss` tracks anchor drift."""
    from types import SimpleNamespace

    from casmi.forward.data import N_BOND_CODES, N_SPD_CODES, SPD_MASKED, SPD_SELF
    from casmi.isoformer.model import GraphAdapter

    g = torch.Generator().manual_seed(13)
    ga = GraphAdapter(d_mol=32, heads=4, layers=2, ffn_mult=4, dropout=0.0)
    with torch.no_grad():
        ga.spd_bias.weight.normal_(generator=g)
        ga.bond_bias.weight.normal_(generator=g)
        ga.virtual_bias.normal_(generator=g)
    rows, L = 2, 12
    spd = torch.randint(0, N_SPD_CODES + 1, (rows, L, L), generator=g)  # includes SPD_MASKED = N_SPD_CODES
    bond = torch.randint(0, N_BOND_CODES, (rows, L, L), generator=g)
    pair_code = (spd * N_BOND_CODES + bond).to(torch.uint8)

    fast = ga._attention_bias(pair_code, torch.float32)
    # Reference one-hot implementation
    zero = ga.virtual_bias.new_zeros(1, ga.heads)
    table = torch.cat([ga.spd_bias.weight, ga.virtual_bias, zero, ga.bond_bias.weight, zero])
    codes = torch.arange(N_SPD_CODES + N_BOND_CODES)[:, None, None]
    masked = spd == SPD_MASKED
    spd_s = torch.where(masked, SPD_SELF, spd)
    onehot = ((spd_s[:, None] == codes) | (bond[:, None] + N_SPD_CODES == codes)).float()
    ref = torch.bmm(table.T.expand(rows, -1, -1), onehot.flatten(2)).view(rows, ga.heads, L, L).masked_fill(masked[:, None], -torch.inf)
    assert torch.equal(fast.isinf(), ref.isinf())
    fin = torch.isfinite(ref)
    assert torch.allclose(fast[fin], ref[fin], atol=1e-6)

    # Verify load_from_omni + l2_sp_loss
    src = GraphAdapter(d_mol=32, heads=4, layers=3, ffn_mult=4, dropout=0.0)
    fake_bb = SimpleNamespace(structure=SimpleNamespace(encoder=SimpleNamespace(mol=src)))
    ga.load_from_omni(fake_bb)
    assert ga.l2_sp_loss().item() == 0.0
    with torch.no_grad():
        ga.virtual_bias.add_(1.0)
    assert ga.l2_sp_loss().item() > 0.0


def test_hard_aux_loss_exact_c1_invariance():
    """Adding `hard_cols` + `hard_aux_weight` must preserve exact cancellation of `b(c)` and `w_eff * f_spec(c)`."""
    U, K, C = 2, 3, 8
    g = torch.Generator().manual_seed(19)
    w_eff = torch.tensor([[[1.5], [2.5], [3.0]], [[1.0], [4.0], [2.0]]]).expand(U, K, C)
    ll = torch.randn(U, K, C, generator=g) * w_eff
    r = torch.randn(U, K, C, generator=g)
    u = Units(
        k=torch.tensor([3, 2]),
        n=torch.tensor([8, 7]),
        truth=torch.tensor([[0, 1, 2], [0, 1, 0]]),
        mol=torch.arange(U * C).view(U, C),
        member=torch.tensor([[True, True, True], [True, True, False]]),
        live=torch.tensor([[[True] * 8] * 3, [[True] * 7 + [False], [True] * 7 + [False], [False] * 8]]),
        prior_den=torch.ones(U, K, C, dtype=torch.bool),
        logw=torch.zeros(U, C),
        query=None,
    )
    hard_cols = torch.tensor([[True, True, True, True, True, False, False, False],
                              [True, True, True, True, False, False, False, False]])
    base = isoformer_loss(ll, w_eff, r, u, gauge_weight=0.0, hard_cols=hard_cols, hard_aux_weight=0.5)
    b_c = torch.randn(U, 1, C, generator=g) * 4.0
    f_c = torch.randn(U, 1, C, generator=g) * 2.5
    shifted = isoformer_loss(ll + w_eff * f_c, w_eff, r + b_c, u, gauge_weight=0.0, hard_cols=hard_cols, hard_aux_weight=0.5)
    assert base.hard_ce is not None and shifted.hard_ce is not None
    assert math.isclose(base.hard_ce.item(), shifted.hard_ce.item(), rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(base.total.item(), shifted.total.item(), rel_tol=1e-5, abs_tol=1e-5)


def test_adduct_carrier_array_is_1d_scalar_mass():
    """`adduct_carrier_array` must return 1D float64 scalar carrier masses compatible with `ion_deltas`."""
    from types import SimpleNamespace

    import numpy as np

    from casmi.inverse.annotate import ion_deltas
    from casmi.isoformer.data import adduct_carrier_array

    fake_bb = SimpleNamespace(cfg=SimpleNamespace(adducts=("[M+H]+", "[M+Na]+", "[M-H]-", "[M+NH4]+")))
    arr = adduct_carrier_array(fake_bb)
    assert arr.ndim == 1 and arr.shape == (4,) and arr.dtype == np.float64
    assert np.isnan(arr[0])  # [M+H]+ has no non-proton carrier
    assert abs(float(arr[1]) - 22.98977) < 1e-3  # Na mass
    assert np.isnan(arr[2])  # [M-H]- has no carrier
    assert abs(float(arr[3]) - 18.03437) < 1e-3  # NH4 mass
    deltas = ion_deltas(1, float(arr[1]))
    assert deltas.shape == (2,) and np.isfinite(deltas).all()


def test_stage2_fp16_no_overflow_and_sm75_fallback():
    """Kaggle T4 (SM75 + fp16) safety: `_neg_mask` avoids fp16 `-1e9` overflow and dense SDPA fallback matches fp32."""
    from casmi.isoformer.model import _can_flex, _neg_mask

    assert _neg_mask(torch.float16) == -1e4
    assert _neg_mask(torch.bfloat16) == -1e9
    assert _neg_mask(torch.float32) == -1e9
    assert not _can_flex(torch.zeros(1))

    bb, bag = _toy_stage2_inputs(B_q=3, K=8, P=10)
    # Include a dead query and padded molecules to catch any all-masked softmax NaN under fp16
    cv = bag.cand_valid.clone()
    vl = bag.valid.clone()
    cv[2] = False
    vl[2] = False
    bag = bag._replace(cand_valid=cv, valid=vl)

    model = IsoFormer(_tiny_stage2_cfg()).eval()
    _randomize_zero_inits(model)

    with torch.no_grad():
        out_fp32 = model(bb, bag)
        with torch.autocast("cpu", dtype=torch.float16):
            out_fp16 = model(bb, bag)

    for a, b in (
        (out_fp32.score, out_fp16.score),
        (out_fp32.r_iso, out_fp16.r_iso),
        (out_fp32.ll_weighted, out_fp16.ll_weighted),
        (out_fp32.w_ll, out_fp16.w_ll),
    ):
        assert b.dtype == torch.float32 and torch.isfinite(b).all()
        assert torch.allclose(a, b, atol=5e-2, rtol=5e-2)
    assert (out_fp16.score[2] == 0.0).all()


def test_stage3_warmstart_parity_invariances_and_loss():
    """Stage 3 (`z_absent`, `cand_ev`, `fit_summary`, `same_formula_bias`):
    1. Bit-exact Stage 2 warm-start parity at step 0 (`r_iso`/`score` match Stage 2 identically, `z_absent == lse_ctx`).
    2. Exact K-permutation equivariance (`score`, `r_iso`) + K-invariance (`z_absent`) + tail-decoy immunity!
    3. `stage3_bag_loss` + `trunk_l2_sp_loss` + fp16/bf16 finite gradients across all Stage 3 heads.
    """
    from dataclasses import replace as dc_replace

    from casmi.isoformer.loss import stage3_bag_loss
    from casmi.isoformer.model import p_absent_from_scores

    bb, bag = _toy_stage2_inputs(B_q=3, K=10, P=8)
    g = torch.Generator().manual_seed(77)
    ev = torch.rand(3, 10, 4, generator=g)
    ev_v = torch.rand(3, 10, 4, generator=g) > 0.5
    fids = torch.randint(0, 3, (3, 10), generator=g)
    bag3 = bag._replace(cand_ev=ev, cand_ev_valid=ev_v, cand_formula_id=fids)

    cfg2 = _tiny_stage2_cfg()
    cfg3 = dc_replace(cfg2, use_absent_head=True, use_cand_ev=True, n_ev_channels=4, ev_dropout=0.25, use_fit_summary=True)
    m2 = IsoFormer(cfg2).eval()
    _randomize_zero_inits(m2)
    m3 = IsoFormer(cfg3).eval()
    m3.load_stage2_weights(m2.state_dict(), anchor_trunk=True)
    assert m3.trunk_l2_sp_loss().item() == 0.0

    # 1. Exact step-0 warm-start parity with Stage 2!
    with torch.no_grad():
        o2 = m2(bb, bag)
        o3 = m3(bb, bag3)
    assert torch.allclose(o2.score, o3.score, atol=1e-6)
    assert torch.allclose(o2.r_iso, o3.r_iso, atol=1e-6)
    assert o3.z_absent is not None and torch.isfinite(o3.z_absent).all()

    # 2. Perturb new Stage 3 heads & verify K-equivariance, z_absent K-invariance, and exact tail-decoy immunity!
    _randomize_zero_inits(m3)
    with torch.no_grad():
        o_a = m3(bb, bag3)
        perm = torch.tensor([4, 0, 7, 1, 9, 2, 6, 3, 8, 5], dtype=torch.int64)
        bag3_p = bag3._replace(
            inst_peak=bag3.inst_peak[:, perm, :],
            all_scan_ll=bag3.all_scan_ll[:, perm, :],
            cand_mol=bag3.cand_mol[:, perm],
            cand_valid=bag3.cand_valid[:, perm],
            ctx_mask=bag3.ctx_mask[:, perm],
            cand_ann_idx=bag3.cand_ann_idx[:, perm, :],
            cand_ev=bag3.cand_ev[:, perm, :],
            cand_ev_valid=bag3.cand_ev_valid[:, perm, :],
            cand_formula_id=bag3.cand_formula_id[:, perm],
        )
        o_b = m3(bb, bag3_p)
        assert torch.allclose(o_a.score[:, perm], o_b.score, atol=1e-5)
        assert torch.allclose(o_a.z_absent, o_b.z_absent, atol=1e-5)

        # Tail-decoy immunity: adding non-ctx tail candidates must NOT alter top-ctx scores or z_absent!
        bag_s = bag3._replace(
            inst_peak=bag3.inst_peak[:, :6, :],
            all_scan_ll=bag3.all_scan_ll[:, :6, :],
            cand_mol=bag3.cand_mol[:, :6],
            cand_valid=torch.ones(3, 6, dtype=torch.bool),
            ctx_mask=torch.tensor([[1, 1, 1, 1, 0, 0]] * 3, dtype=torch.bool),
            cand_ann_idx=bag3.cand_ann_idx[:, :6, :],
            cand_ev=bag3.cand_ev[:, :6, :],
            cand_ev_valid=bag3.cand_ev_valid[:, :6, :],
            cand_formula_id=bag3.cand_formula_id[:, :6],
        )
        bag_l = bag3._replace(
            cand_valid=torch.ones(3, 10, dtype=torch.bool),
            ctx_mask=torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0, 0, 0]] * 3, dtype=torch.bool),
        )
        os_ = m3(bb, bag_s)
        ol_ = m3(bb, bag_l)
        assert torch.allclose(os_.score, ol_.score[:, :6], atol=1e-5)
        assert torch.allclose(os_.z_absent, ol_.z_absent, atol=1e-5)

    # 3. Stage 3 loss + backward + fp16 finite check
    m3.train()
    with torch.autocast("cpu", dtype=torch.float16):
        o_tr = m3(bb, bag3)
    p_abs = p_absent_from_scores(o_tr.score, o_tr.z_absent, bag3.cand_valid)
    assert ((p_abs >= 0.0) & (p_abs <= 1.0)).all()
    loss3 = stage3_bag_loss(
        o_tr.score,
        o_tr.z_absent,
        bag3.cand_valid,
        truth_idx=torch.tensor([1, 2, -1], dtype=torch.int64),
        bag_has_truth=torch.tensor([True, True, False]),
        active=torch.tensor([True, True, True]),
        absent_bce_weight=0.5,
    )
    assert torch.isfinite(loss3.total) and loss3.n_present.item() == 2.0 and loss3.n_absent.item() == 1.0
    (loss3.total + 0.01 * m3.trunk_l2_sp_loss()).backward()
    for mod in (m3.same_formula_bias, m3.fit_summary_proj, m3.ev_proj, m3.absent_head):
        assert mod is not None
        grads = [p.grad for p in mod.parameters() if p.grad is not None]
        assert len(grads) > 0 and all(torch.isfinite(g).all() for g in grads)


def test_stage3_audit_ev_channels_blocks_degenerate_lib():
    """`audit_ev_channels` must disable channels with 0% positive coverage (e.g. self-excluded `lib_sim_max`)."""
    import polars as pl

    from casmi.isoformer.stage3_data import audit_ev_channels

    df = pl.DataFrame({
        "is_true": [True] * 10 + [False] * 100,
        "ana_wmean": [0.4, 0.5] + [None] * 8 + [0.2] * 20 + [None] * 80,
        "lib_sim_max": [None] * 10 + [0.9] * 5 + [None] * 95,
        "writer_pmi": [None] * 110,
    })
    en = audit_ev_channels(df)
    assert "ana_wmean" in en
    assert "lib_sim_max" not in en
    assert "writer_pmi" not in en


def test_row_context_ignores_zero_padded_formula_mol():
    """Regression test for the gpumatch `formula_mol == 0` padding leak in `RowContextBlock`.

    `gpumatch._rows` sets `formula_mol = 0` and `formula_vec = 0` on all padding formula rows.
    Adding arbitrary numbers of zero-padded formula rows with `formula_mol == 0` must NEVER alter
    molecule 0's `RowContextBlock` output or break molecule/candidate permutation equivariance.
    """
    from casmi.isoformer.model import RowContextBlock

    torch.manual_seed(123)
    M, F_live, F_pad, d = 6, 18, 200, 32
    rc = RowContextBlock(d, heads=4, n_slots=4, dropout=0.0).eval()
    _randomize_zero_inits(rc)

    live_fmol = torch.arange(F_live) % M
    live_h = torch.randn(F_live, d)
    # Exact gpumatch._rows layout: padding rows have formula_mol == 0 and non-zero/constant row_state!
    pad_fmol = torch.zeros(F_pad, dtype=torch.int64)
    pad_h = torch.randn(F_pad, d) * 2.0 + 1.5

    fmol_full = torch.cat([live_fmol, pad_fmol], dim=0)
    row_h_full = torch.cat([live_h, pad_h], dim=0)
    fvalid_full = torch.cat([torch.ones(F_live, dtype=torch.bool), torch.zeros(F_pad, dtype=torch.bool)], dim=0)

    with torch.no_grad():
        out_live = rc(live_h, live_fmol, M, formula_valid=torch.ones(F_live, dtype=torch.bool))
        out_padded = rc(row_h_full, fmol_full, M, formula_valid=fvalid_full)
        # Molecule 0 rows must be bit-identical regardless of 200 padding rows with formula_mol == 0!
        assert torch.allclose(out_live, out_padded[:F_live], atol=1e-6)
        # Padding rows must remain untouched (masked residual = 0).
        assert torch.allclose(out_padded[F_live:], pad_h, atol=1e-6)

        # Also test full IsoFormer fallback (when bb.formula_valid is None, derived from bb.formula_vec > 0):
        bb, bag = _toy_stage2_inputs(B_q=2, K=6, P=8)
        F_extra = 64
        pad_rs = torch.randn(F_extra, bb.row_state.shape[1]) * 3.0 + 2.0
        bb_pad = bb._replace(
            row_state=torch.cat([bb.row_state, pad_rs], dim=0),
            formula_mol=torch.cat([bb.formula_mol, torch.zeros(F_extra, dtype=torch.int64)], dim=0),
            formula_vec=torch.cat([bb.formula_vec, torch.zeros(F_extra, bb.formula_vec.shape[1])], dim=0),
            formula_valid=None,
        )
        m = IsoFormer(_tiny_stage2_cfg()).eval()
        _randomize_zero_inits(m)
        o_base = m(bb, bag)
        o_pad = m(bb_pad, bag)
        assert torch.allclose(o_base.r_iso, o_pad.r_iso, atol=1e-5)
        assert torch.allclose(o_base.score, o_pad.score, atol=1e-5)


def test_kaggle_union_ranks_all_readers_by_distinct_metric_keys():
    import polars as pl

    from casmi.isoformer.kaggle_serve import READERS, slate

    names = list("abcdefg")
    metric = ["A" * 14, "A" * 14, "C" * 14, "D" * 14, "E" * 14, "F" * 14, "G" * 14]
    rows = pl.DataFrame({"qid": [1] * 7, "ik14": names, "mkey": metric,
                         **{channel: [0., 0., 0., 0., 0., 0., 20.] for channel in READERS}})
    rows = rows.with_columns(*(pl.when(pl.col("ik14") == key).then(10.).otherwise(pl.col(channel)).alias(channel)
                               for key, channel in zip("bcdef", READERS, strict=True)))
    pack = rows.select("qid", "ik14").with_columns(ok=pl.col("ik14") != "g").cast({"qid": pl.UInt32})
    answer = slate(rows, pack, workers=1, limit=5)
    assert set(answer["ik14"]) == set("bcdef")
    assert answer["nomination_rank"].to_list() == [1, 2, 3, 4, 5]
    assert answer.equals(slate(rows.reverse(), pack.reverse(), workers=1, limit=5))


def test_kaggle_union_canonicalizes_only_drawings_within_a_shared_skeleton(monkeypatch):
    import numpy as np
    import polars as pl

    from casmi import chem
    from casmi.isoformer.kaggle_serve import READERS, slate

    rows = pl.DataFrame({"qid": [1, 1, 1, 1], "ik14": list("abcd"), "smiles": ["A", "B", "C", "D"],
                         **{channel: [4., 3., 2., 1.] for channel in READERS}})
    pack = rows.select("qid", "ik14").with_columns(ok=pl.lit(True))
    monkeypatch.setattr(chem, "skeletons", lambda *args: np.array([1, 1, 2, 3], np.uint64))

    def metrics(smiles, workers):
        assert smiles.to_list() == ["A", "B"]
        return np.asarray([b"A" * 14] * 2, dtype="S14")

    monkeypatch.setattr(chem, "metric_keys", metrics)
    result = slate(rows, pack, workers=1)
    assert result["ik14"].to_list() == list("acd")
    assert result["ambiguous_draw"].to_list() == [True, False, False]
    assert result["draws"].to_list() == [["a", "b"], ["c"], ["d"]]


def test_gpumatch_to_isoformer_mol_swap_equivariance():
    """End-to-end molecule-swap equivariance test through REAL `gpumatch._rows` -> `IsoFormer` (including `RowContextBlock`)
    under heavy formula-row padding where `gpumatch._rows` writes `formula_mol == 0` on padded rows."""
    from types import SimpleNamespace

    from casmi.e2s.gpumatch import _rows as gpumatch_rows

    torch.manual_seed(7)
    U, S, R, Q = 64, 4, 32, 16  # 64 formula slots vs only 7 live formulas -> 57 padded rows with formula_mol==0!
    shape = SimpleNamespace(spectra=S, item_rows=R, peaks=Q, upeaks=Q, formulas=U)
    E_el = 16
    # Two distinct molecules: mol A has 3 formulas, mol B has 4 formulas
    f_a = torch.tensor([[6, 12, 0, 1] + [0] * 12, [5, 10, 0, 1] + [0] * 12, [4, 8, 0, 0] + [0] * 12], dtype=torch.int16)
    f_b = torch.tensor([[7, 14, 1, 2] + [0] * 12, [6, 10, 1, 1] + [0] * 12, [5, 8, 0, 1] + [0] * 12, [3, 6, 0, 1] + [0] * 12], dtype=torch.int16)
    fm_a = torch.tensor([100.1, 86.1, 56.1], dtype=torch.float32)
    fm_b = torch.tensor([144.1, 112.1, 84.1, 58.1], dtype=torch.float32)
    d_row = 32
    rs_a = torch.randn(3, d_row)
    rs_b = torch.randn(4, d_row)
    rs_pad = torch.randn(U - 7, d_row) * 4.0 + 3.0  # hostile non-zero padding row_state!

    def _run_pair(swapped: bool):
        if not swapped:
            mf = torch.tensor([3, 4, 0, 0], dtype=torch.int32)
            fvec = torch.cat([f_a, f_b, torch.zeros((U - 7, E_el), dtype=torch.int16)], dim=0)
            fmass = torch.cat([fm_a, fm_b, torch.zeros(U - 7)], dim=0)
            rs = torch.cat([rs_a, rs_b, rs_pad], dim=0)
            i_mol = torch.tensor([0, 1, 0, 0], dtype=torch.int32)
        else:
            mf = torch.tensor([4, 3, 0, 0], dtype=torch.int32)
            fvec = torch.cat([f_b, f_a, torch.zeros((U - 7, E_el), dtype=torch.int16)], dim=0)
            fmass = torch.cat([fm_b, fm_a, torch.zeros(U - 7)], dim=0)
            rs = torch.cat([rs_b, rs_a, rs_pad], dim=0)
            i_mol = torch.tensor([1, 0, 0, 0], dtype=torch.int32)
        v = {
            "n": torch.tensor([2, 2, 1, 0], dtype=torch.int64),
            "m_formulas": mf,
            "formulas": fvec,
            "formula_mass": fmass,
            "i_mol": i_mol,
            "i_spec": torch.tensor([0, 0, 0, 0], dtype=torch.int32),
            "s_adduct": torch.zeros(2, dtype=torch.int32),
            "s_charge": torch.ones(2, dtype=torch.int32),
            "s_carrier_mass": torch.full((2,), 1.007276),
            "s_carrier_h": torch.ones(2, dtype=torch.int32),
            "s_pmz": torch.full((2,), 150.0),
            "s_peaks": torch.tensor([4, 0], dtype=torch.int32),
            "p_mz": torch.tensor([56.1, 86.1, 100.1, 144.1] + [0.0] * (Q - 4)),
            "p_w": torch.tensor([0.25, 0.25, 0.25, 0.25] + [0.0] * (Q - 4)),
        }
        b, x, _ = gpumatch_rows(v, shape)
        return b, x, rs

    b0, x0, rs0 = _run_pair(False)
    b1, x1, rs1 = _run_pair(True)
    # Confirm gpumatch._rows actually wrote sentinel 0 on the 57 padded rows AND exposed formula_valid!
    assert int(x0["formula_valid"].sum().item()) == 7
    assert (x0["formula_mol"][7:] == 0).all()

    from casmi.isoformer.model import RowContextBlock

    rc = RowContextBlock(d_row, heads=4, n_slots=4, dropout=0.0).eval()
    _randomize_zero_inits(rc)
    with torch.no_grad():
        y0 = rc(rs0, x0["formula_mol"].long(), 2, formula_valid=x0["formula_valid"].bool())
        y1 = rc(rs1, x1["formula_mol"].long(), 2, formula_valid=x1["formula_valid"].bool())
    # Mol A rows are [0:3] in y0 and [4:7] in y1; Mol B rows are [3:7] in y0 and [0:4] in y1
    assert torch.allclose(y0[:3], y1[4:7], atol=1e-5)
    assert torch.allclose(y0[3:7], y1[:4], atol=1e-5)


def test_shuffle_unit_stream_candidates_preserves_truth():
    """Per-unit candidate shuffling moves truth off column 0 while preserving exact truth column IDs."""
    import numpy as np

    from casmi.isoformer.train import shuffle_unit_stream_candidates
    from casmi.omni.data import UnitStream

    # 8 units, each with 2 members and 16 candidates, truths initially pinned at cols 0 and 1
    n_u, K_m, C = 8, 2, 16
    group = np.arange(n_u, dtype=np.int64)
    m_off = np.arange(0, (n_u + 1) * K_m, K_m, dtype=np.int64)
    member = np.arange(n_u * K_m, dtype=np.int64)
    truth = np.tile(np.array([0, 1], dtype=np.int64), n_u)
    deleted = np.zeros(n_u * K_m, dtype=bool)
    spec_off = np.arange(0, n_u * K_m + 1, dtype=np.int64)
    spec = np.arange(n_u * K_m, dtype=np.int64)
    c_off = np.arange(0, (n_u + 1) * C, C, dtype=np.int64)
    col = np.arange(n_u * C, dtype=np.int64)
    us = UnitStream(group, m_off, member, truth, deleted, spec_off, spec, c_off, col, np.arange(1, n_u + 1))

    shuf = shuffle_unit_stream_candidates(us, np.random.default_rng(42))
    # Every member's truth column ID must be preserved verbatim!
    for u in range(n_u):
        c0 = int(us.c_off[u])
        for m in range(int(us.m_off[u]), int(us.m_off[u + 1])):
            assert int(us.col[c0 + us.truth[m]]) == int(shuf.col[c0 + shuf.truth[m]])
    # Truths must no longer be pinned at [0, 1]
    assert not np.array_equal(shuf.truth, us.truth)
    assert len(set(shuf.truth.tolist())) > 4


def test_h1_report_counts_fully_and_partly_unscored_truths_as_misses(tmp_path, capsys):
    import json

    import polars as pl

    from casmi.isoformer.eval import report_h1

    candidates = pl.DataFrame({
        "bag_id": [0, 0, 1, 1], "qid": [1, 1, 2, 2],
        "ik14": ["A", "B", "C", "D"], "key": ["A", "B", "C", "D"],
        "is_true": [True, False, True, False],
    })
    candidates.write_parquet(tmp_path / "lists_s3.parquet")
    scores = candidates.select("bag_id", "ik14").with_columns(
        score=pl.Series([None, None, None, 1.]), r_iso=pl.Series([None, None, None, 1.]),
    )
    scores.write_parquet(tmp_path / "scores.parquet")
    scores.rename({"score": "omni_total", "r_iso": "stage2_score"}).with_columns(
        h1_release_stage2_2q=pl.col("omni_total"),
    ).write_parquet(tmp_path / "baselines.parquet")
    pl.DataFrame({
        "bag_id": [0, 1], "variant": ["primary", "primary"],
        "mass": [550., 551.], "minor_adduct": [True, False], "nn_tanimoto": [.5, .5],
    }).write_parquet(tmp_path / "bags.parquet")

    report_h1(tmp_path / "scores.parquet", tmp_path)

    result = json.loads(capsys.readouterr().out)["primary"]["overall"]
    assert result["n"] == 2
    assert result["iso_mrr25"] == result["r_only_mrr25"] == 0.0


def test_r_only_weight_gauge_invariance_and_gradient_under_saturated_ll():
    """Standalone `r_only_weight` eliminates in-sample `ll_weighted` gradient starvation while preserving exact prior cancellation."""
    from casmi.isoformer.loss import stage3_bag_loss

    U, K, C = 2, 3, 6
    g = torch.Generator().manual_seed(13)
    w_eff = torch.tensor([[[1.5], [2.5], [3.0]], [[1.0], [4.0], [2.0]]]).expand(U, K, C)
    # Saturated in-sample backbone: truth column gets +50.0 logit margin over all rivals
    ll = torch.zeros(U, K, C)
    truth = torch.tensor([[0, 1, 2], [0, 1, 0]])
    for ui in range(U):
        for ki in range(K):
            ll[ui, ki, truth[ui, ki]] = 50.0
    u = Units(
        k=torch.tensor([3, 2]),
        n=torch.tensor([6, 5]),
        truth=truth,
        mol=torch.arange(U * C).view(U, C),
        member=torch.tensor([[True, True, True], [True, True, False]]),
        live=torch.tensor([[[True] * 6] * 3, [[True] * 5 + [False], [True] * 5 + [False], [False] * 6]]),
        prior_den=torch.ones(U, K, C, dtype=torch.bool),
        logw=torch.zeros(U, C),
        query=None,
    )

    # 1. Exact candidate-prior invariance with r_only_weight > 0
    r0 = torch.randn(U, K, C, generator=g) * 0.1
    b_c = torch.randn(U, 1, C, generator=g) * 7.0
    f_c = torch.randn(U, 1, C, generator=g) * 3.0
    base = isoformer_loss(ll, w_eff, r0, u, gauge_weight=0.0, r_only_weight=0.5)
    shifted = isoformer_loss(ll + w_eff * f_c, w_eff, r0 + b_c, u, gauge_weight=0.0, r_only_weight=0.5)
    assert base.r_only_ce is not None and shifted.r_only_ce is not None
    assert math.isclose(base.r_only_ce.item(), shifted.r_only_ce.item(), rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(base.total.item(), shifted.total.item(), rel_tol=1e-5, abs_tol=1e-5)

    # 2. Non-vanishing gradient under saturated ll_weighted
    r_starved = torch.zeros(U, K, C, requires_grad=True)
    isoformer_loss(ll, w_eff, r_starved, u, gauge_weight=0.0, r_only_weight=0.0).total.backward()
    assert float(r_starved.grad.abs().max().item()) < 1e-10

    r_fed = torch.zeros(U, K, C, requires_grad=True)
    isoformer_loss(ll, w_eff, r_fed, u, gauge_weight=0.0, r_only_weight=0.5).total.backward()
    assert torch.isfinite(r_fed.grad).all()
    assert float(r_fed.grad.abs().max().item()) > 0.1

    # 3. Stage 3 bag loss: r_only_weight feeds present-bag r_iso gradient despite saturated ll_weighted
    cand_valid = torch.ones(2, 6, dtype=torch.bool)
    truth_idx = torch.tensor([2, -1], dtype=torch.int64)
    has_truth = torch.tensor([True, False])
    active = torch.tensor([True, True])
    ll3 = torch.zeros(2, 6)
    ll3[0, 2] = 50.0
    z_abs = torch.tensor([0.0, 5.0])

    r3_starved = torch.zeros(2, 6, requires_grad=True)
    l3_0 = stage3_bag_loss(ll3 + r3_starved, z_abs, cand_valid, truth_idx, has_truth, active, r_iso=r3_starved, r_only_weight=0.0)
    assert l3_0.r_only_rank_ce is None
    l3_0.total.backward()
    assert float(r3_starved.grad[0].abs().max().item()) < 1e-10

    r3_fed = torch.zeros(2, 6, requires_grad=True)
    l3_1 = stage3_bag_loss(ll3 + r3_fed, z_abs, cand_valid, truth_idx, has_truth, active, r_iso=r3_fed, r_only_weight=0.5)
    assert l3_1.r_only_rank_ce is not None and torch.isfinite(l3_1.total)
    l3_1.total.backward()
    assert torch.isfinite(r3_fed.grad).all()
    assert float(r3_fed.grad[0].abs().max().item()) > 0.1


def test_unit_batch_dataset_accepts_shuffle_cands():
    """Guard against signature/attribute drift in UnitBatchDataset.__init__ (`shuffle_cands`)."""
    import inspect

    from casmi.isoformer.train import UnitBatchDataset

    sig = inspect.signature(UnitBatchDataset.__init__)
    assert "shuffle_cands" in sig.parameters
    assert sig.parameters["shuffle_cands"].default is True
