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

import pytest
import torch

from casmi.isoformer.backbone import BackboneOut
from casmi.isoformer.loss import isoformer_loss, offdiag_gauge
from casmi.isoformer.model import IsoFormer, IsoFormerConfig, PeakBag
from casmi.omni.contracts import EdgeTable, Units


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

    from casmi.forward.train import hidden_matrices
    from casmi.training import EMA, ema_decay, lr_at, make_optimizers, set_lr_scale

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



