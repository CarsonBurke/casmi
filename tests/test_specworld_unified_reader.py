"""Unit tests for SpecWorld Unified Shared Spectrum Reader & Exact-Key Arbiter."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from casmi.chem import ELEMENT_INDEX, ELEMENT_MASSES
from casmi.forward.data import N_PEAK_FEATURES
from casmi.spectra import MAX_CE_VALUES
from casmi.specworld.unified_reader import (
    FRAG_CHUNK,
    N_BREAKDOWN,
    N_ELEMENTS,
    SpecWorldUnifiedReaderArbiter,
    UnifiedBatch,
    UnifiedReaderConfig,
    unified_reader_loss,
)
from casmi.specworld.unified_serve import load_unified_reader_checkpoint, save_unified_reader_checkpoint


def _make_synthetic_batch(
    b: int = 2,
    k: int = 4,
    a_width: int = 16,
    p_width: int = 24,
    scans_per_bag: int = 2,
    *,
    ce_val: float = 30.0,
    seed: int = 123,
    dense_collisions: bool = False,
) -> tuple[UnifiedBatch, torch.Tensor]:
    rng = np.random.default_rng(seed)
    m = b * k
    atom_feat = np.zeros((m, a_width, 9), dtype=np.int64)
    atom_mask = np.zeros((m, a_width), dtype=np.bool_)
    pair_code = np.zeros((m, a_width, a_width), dtype=np.int64)

    frag_lo_l, frag_hi_l, frag_val_l, frag_mol_l, frag_form_l, frag_cuts_l, frag_cf_l, chunk_row_l = (
        [], [], [], [], [], [], [], []
    )
    f_mol_l, f_cnt_l, f_mass_l = [], [], []
    formula_off = np.zeros(m + 1, dtype=np.int64)
    u_cur = 0
    c_idx = ELEMENT_INDEX["C"]
    h_idx = ELEMENT_INDEX["H"]
    o_idx = ELEMENT_INDEX["O"]
    n_idx = ELEMENT_INDEX["N"]

    for mi in range(m):
        na = int(rng.integers(6, min(13, a_width)))
        atom_mask[mi, :na] = True
        atom_feat[mi, :na, 0] = rng.choice([c_idx, o_idx, n_idx], size=na)
        atom_feat[mi, :na, 1] = rng.integers(0, 4, size=na)
        pair_code[mi, :na, :na] = rng.integers(0, 32, size=(na, na))

        n_u = 40 if dense_collisions else 6
        counts = np.zeros((n_u, N_ELEMENTS), dtype=np.int16)
        masses = np.zeros(n_u, dtype=np.float64)
        for ui in range(n_u):
            if dense_collisions:
                # 40 formulas with identical mass -> forces >32 hits in one peak window!
                nc = 8
                nh = 10
                no = 2
            else:
                nc = 4 + ui
                nh = 6 + 2 * ui
                no = 1 + (ui % 2)
            counts[ui, c_idx] = nc
            counts[ui, h_idx] = nh
            counts[ui, o_idx] = no
            masses[ui] = nc * ELEMENT_MASSES[c_idx] + nh * ELEMENT_MASSES[h_idx] + no * ELEMENT_MASSES[o_idx]
        ord_u = np.argsort(masses, kind="stable")
        counts = counts[ord_u]
        masses = masses[ord_u]
        f_mol_l.append(np.full(n_u, mi, dtype=np.int64))
        f_cnt_l.append(counts)
        f_mass_l.append(masses)
        formula_off[mi] = u_cur

        n_f = n_u
        n_ch = max(1, (n_f + FRAG_CHUNK - 1) // FRAG_CHUNK)
        n_sl = n_ch * FRAG_CHUNK
        lo = np.zeros(n_sl, dtype=np.int64)
        hi = np.zeros(n_sl, dtype=np.int64)
        val = np.zeros(n_sl, dtype=np.bool_)
        ff = np.full(n_sl, u_cur, dtype=np.int64)
        cuts = np.zeros(n_sl, dtype=np.int64)
        cf = np.zeros((n_sl, 4), dtype=np.float32)
        for fi in range(n_f):
            lo[fi] = int((1 << min(na, 3 + (fi % max(1, na - 2)))) - 1)
            val[fi] = True
            ff[fi] = u_cur + fi
            cuts[fi] = fi % 3
            cf[fi] = rng.uniform(0, 1, size=4).astype(np.float32)
        frag_lo_l.append(lo)
        frag_hi_l.append(hi)
        frag_val_l.append(val)
        frag_mol_l.append(np.full(n_sl, mi, dtype=np.int64))
        frag_form_l.append(ff)
        frag_cuts_l.append(cuts)
        frag_cf_l.append(cf)
        chunk_row_l.append(np.full(n_ch, mi, dtype=np.int64))
        u_cur += n_u
    formula_off[m] = u_cur

    u_scans = b * scans_per_bag
    bag_scan_off = np.arange(0, u_scans + 1, scans_per_bag, dtype=np.int64)
    scan_bag = np.repeat(np.arange(b, dtype=np.int64), scans_per_bag)
    base_mass = 8 * ELEMENT_MASSES[c_idx] + 10 * ELEMENT_MASSES[h_idx] + 2 * ELEMENT_MASSES[o_idx]
    scan_pmz = np.full(u_scans, base_mass + 60.0, dtype=np.float64)
    scan_charge = np.ones(u_scans, dtype=np.int32)
    scan_cmass = np.full(u_scans, np.nan, dtype=np.float64)
    scan_ch = np.zeros(u_scans, dtype=np.int32)
    scan_add = np.zeros(u_scans, dtype=np.int64)
    scan_dom = np.ones(u_scans, dtype=np.int64)
    scan_ce = np.full((u_scans, MAX_CE_VALUES), np.nan, dtype=np.float32)
    scan_ce[:, 0] = ce_val
    scan_lr = np.log(scan_pmz + 2.0).astype(np.float32)
    scan_valid = np.ones(u_scans, dtype=np.bool_)
    scan_bd = rng.uniform(0.0, 1.0, size=(u_scans, N_BREAKDOWN)).astype(np.float32)
    scan_bd[:, 8] = -5.0

    bp_mz = np.zeros((b, p_width), dtype=np.float64)
    bp_w = np.zeros((b, p_width), dtype=np.float32)
    bp_val = np.zeros((b, p_width), dtype=np.bool_)
    bp_scan = np.zeros((b, p_width), dtype=np.int64)
    bp_lscan = np.zeros((b, p_width), dtype=np.int64)
    bp_feat = np.zeros((b, p_width, N_PEAK_FEATURES), dtype=np.float32)

    for bi in range(b):
        pos = 0
        for ls in range(scans_per_bag):
            sid = bi * scans_per_bag + ls
            mzs = [base_mass + ELEMENT_MASSES[h_idx], base_mass + ELEMENT_MASSES[h_idx] + 1.003355, 85.05, 115.07]
            if not dense_collisions:
                mzs = sorted(
                    [
                        (4 + ui) * ELEMENT_MASSES[c_idx]
                        + (6 + 2 * ui) * ELEMENT_MASSES[h_idx]
                        + (1 + (ui % 2)) * ELEMENT_MASSES[o_idx]
                        + ELEMENT_MASSES[h_idx]
                        for ui in range(4)
                    ]
                    + [99.1234]  # unmatched rearrangement-like peak
                )
            ws = np.ones(len(mzs), dtype=np.float32) / float(len(mzs))
            for j, (mv, wv) in enumerate(zip(mzs, ws, strict=True)):
                bp_mz[bi, pos] = mv
                bp_w[bi, pos] = wv
                bp_val[bi, pos] = True
                bp_scan[bi, pos] = sid
                bp_lscan[bi, pos] = ls
                bp_feat[bi, pos, 0] = mv / scan_pmz[sid]
                bp_feat[bi, pos, 8] = wv
                pos += 1

    cand_mol = np.arange(m, dtype=np.int64).reshape(b, k)
    cand_valid = np.ones((b, k), dtype=np.bool_)
    cand_fid = np.zeros((b, k), dtype=np.int64)
    target = np.zeros(b, dtype=np.int64)

    batch = UnifiedBatch(
        atom_feat=torch.from_numpy(atom_feat),
        atom_mask=torch.from_numpy(atom_mask),
        pair_code=torch.from_numpy(pair_code),
        frag_lo=torch.from_numpy(np.concatenate(frag_lo_l)),
        frag_hi=torch.from_numpy(np.concatenate(frag_hi_l)),
        frag_valid=torch.from_numpy(np.concatenate(frag_val_l)),
        frag_mol=torch.from_numpy(np.concatenate(frag_mol_l)),
        frag_formula=torch.from_numpy(np.concatenate(frag_form_l)),
        frag_cuts=torch.from_numpy(np.concatenate(frag_cuts_l)),
        frag_cut_feat=torch.from_numpy(np.concatenate(frag_cf_l, axis=0)),
        chunk_row=torch.from_numpy(np.concatenate(chunk_row_l)),
        formula_mol=torch.from_numpy(np.concatenate(f_mol_l)),
        formula_counts=torch.from_numpy(np.concatenate(f_cnt_l, axis=0)),
        formula_mass=torch.from_numpy(np.concatenate(f_mass_l)),
        formula_off=torch.from_numpy(formula_off),
        bag_peak_mz=torch.from_numpy(bp_mz),
        bag_peak_w=torch.from_numpy(bp_w),
        bag_peak_valid=torch.from_numpy(bp_val),
        bag_peak_scan=torch.from_numpy(bp_scan),
        bag_peak_local_scan=torch.from_numpy(bp_lscan),
        bag_peak_feat=torch.from_numpy(bp_feat),
        scan_bag=torch.from_numpy(scan_bag),
        scan_pmz=torch.from_numpy(scan_pmz),
        scan_charge=torch.from_numpy(scan_charge),
        scan_carrier_mass=torch.from_numpy(scan_cmass),
        scan_carrier_h=torch.from_numpy(scan_ch),
        scan_adduct_id=torch.from_numpy(scan_add),
        scan_domain_id=torch.from_numpy(scan_dom),
        scan_ce=torch.from_numpy(scan_ce),
        scan_log_range=torch.from_numpy(scan_lr),
        scan_valid=torch.from_numpy(scan_valid),
        scan_breakdown=torch.from_numpy(scan_bd),
        bag_scan_off=torch.from_numpy(bag_scan_off),
        cand_mol=torch.from_numpy(cand_mol),
        cand_valid=torch.from_numpy(cand_valid),
        cand_formula_id=torch.from_numpy(cand_fid),
    )
    return batch, torch.from_numpy(target)


def _tiny_cfg(**kw) -> UnifiedReaderConfig:
    defaults = dict(
        d_model=32,
        n_heads=4,
        graph_layers=2,
        peak_layers=2,
        sparse_layers=2,
        arbiter_layers=2,
        ffn_mult=2,
        rearr_dim=16,
        n_rearr_quad=8,
        fourier_freqs=4,
    )
    defaults.update(kw)
    return UnifiedReaderConfig(**defaults)


def test_forward_backward_shapes_and_zero_nans():
    torch.manual_seed(0)
    model = SpecWorldUnifiedReaderArbiter(_tiny_cfg())
    batch, target = _make_synthetic_batch(b=3, k=5)
    # Mix present, OUT_DB (k), and OUT_ABSENT (k+1) targets plus masked candidate slot
    batch.cand_valid[0, 4] = False
    target[1] = 5  # OUT_DB
    target[2] = 6  # OUT_ABSENT

    swap_perm = torch.tensor([1, 2, 0], dtype=torch.long)
    real, swapped = model(batch, rearrangement_branch=True, swap_bag_perm=swap_perm)

    assert real.likelihood_score.shape == (3, 5)
    assert real.arbiter_logit.shape == (3, 5)
    assert real.p_outside_db.shape == (3,)
    assert real.p_outside_absent.shape == (3,)
    assert real.observed_support.shape == (3, 5)
    assert math.isinf(float(real.likelihood_score[0, 4].detach())) and real.likelihood_score[0, 4].detach() < 0
    assert math.isinf(float(real.arbiter_logit[0, 4].detach())) and real.arbiter_logit[0, 4].detach() < 0

    # Probabilities over K + 2 sum to 1
    joint = torch.cat(
        (real.arbiter_logit, real.outside_db_logit[:, None], real.outside_absent_logit[:, None]), dim=-1
    ).softmax(-1)
    assert torch.allclose(joint[:, -2], real.p_outside_db, atol=1e-5)
    assert torch.allclose(joint[:, -1], real.p_outside_absent, atol=1e-5)
    assert torch.isfinite(real.p_outside_db).all() and torch.isfinite(real.p_outside_absent).all()

    losses = unified_reader_loss(real, batch, target, swapped=swapped)
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()

    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)


def test_candidate_order_invariance():
    torch.manual_seed(7)
    model = SpecWorldUnifiedReaderArbiter(_tiny_cfg()).eval()
    batch, _ = _make_synthetic_batch(b=2, k=5, seed=42)
    batch.cand_valid[1, 4] = False

    with torch.no_grad():
        out1 = model(batch, rearrangement_branch=True, apply_training_dropout=False)

    # Permute candidates in both bags differently
    perm = torch.tensor([[3, 0, 4, 1, 2], [4, 2, 0, 3, 1]], dtype=torch.long)
    batch2 = UnifiedBatch(**batch.__dict__)
    batch2.cand_mol = batch.cand_mol.gather(1, perm)
    batch2.cand_valid = batch.cand_valid.gather(1, perm)
    batch2.cand_formula_id = batch.cand_formula_id.gather(1, perm)

    with torch.no_grad():
        out2 = model(batch2, rearrangement_branch=True, apply_training_dropout=False)

    for b_i in range(2):
        for new_j in range(5):
            old_j = int(perm[b_i, new_j])
            if batch.cand_valid[b_i, old_j]:
                assert torch.allclose(out1.likelihood_score[b_i, old_j], out2.likelihood_score[b_i, new_j], atol=1e-4)
                assert torch.allclose(out1.arbiter_logit[b_i, old_j], out2.arbiter_logit[b_i, new_j], atol=1e-4)
                assert torch.allclose(out1.observed_support[b_i, old_j], out2.observed_support[b_i, new_j], atol=1e-4)
    assert torch.allclose(out1.p_outside_db, out2.p_outside_db, atol=1e-4)
    assert torch.allclose(out1.p_outside_absent, out2.p_outside_absent, atol=1e-4)


def test_rearrangement_branch_toggle():
    torch.manual_seed(3)
    model = SpecWorldUnifiedReaderArbiter(_tiny_cfg()).eval()
    batch, _ = _make_synthetic_batch(b=2, k=4)

    with torch.no_grad():
        off = model(batch, rearrangement_branch=False, apply_training_dropout=False)
        on = model(batch, rearrangement_branch=True, apply_training_dropout=False)

    assert (off.rearr_share == 0.0).all()
    assert (off.rearr_delta == 0.0).all()
    assert torch.equal(off.likelihood_score, off.ll_cut_only)
    assert (on.rearr_share > 0.0).all()
    assert not torch.allclose(on.likelihood_score, on.ll_cut_only)


def test_zero_ce_bit_exact_parity():
    torch.manual_seed(5)
    model = SpecWorldUnifiedReaderArbiter(_tiny_cfg()).eval()
    b_nan, _ = _make_synthetic_batch(b=2, k=3, ce_val=float("nan"), seed=99)
    b_zero, _ = _make_synthetic_batch(b=2, k=3, ce_val=0.0, seed=99)
    b_neg, _ = _make_synthetic_batch(b=2, k=3, ce_val=-5.0, seed=99)

    with torch.no_grad():
        o_nan = model(b_nan, apply_training_dropout=False)
        o_zero = model(b_zero, apply_training_dropout=False)
        o_neg = model(b_neg, apply_training_dropout=False)

    assert torch.equal(o_nan.likelihood_score, o_zero.likelihood_score)
    assert torch.equal(o_nan.arbiter_logit, o_zero.arbiter_logit)
    assert torch.equal(o_nan.likelihood_score, o_neg.likelihood_score)
    assert torch.equal(o_nan.arbiter_logit, o_neg.arbiter_logit)


def test_zero_padding_leak():
    torch.manual_seed(11)
    model = SpecWorldUnifiedReaderArbiter(_tiny_cfg()).eval()
    b1, _ = _make_synthetic_batch(b=2, k=3, seed=77)
    b2 = UnifiedBatch(**{k: v.clone() for k, v in b1.__dict__.items()})
    # Corrupt all padded peaks and padded atoms with extreme finite values
    b2.bag_peak_feat[~b2.bag_peak_valid] = 999.0
    b2.bag_peak_mz[~b2.bag_peak_valid] = 12345.0
    b2.bag_peak_w[~b2.bag_peak_valid] = 99.0
    b2.atom_feat[~b2.atom_mask] = 3
    b2.pair_code[~(b2.atom_mask[:, :, None] & b2.atom_mask[:, None, :])] = 17

    with torch.no_grad():
        o1 = model(b1, apply_training_dropout=False)
        o2 = model(b2, apply_training_dropout=False)

    assert torch.allclose(o1.likelihood_score, o2.likelihood_score, atol=1e-6)
    assert torch.allclose(o1.arbiter_logit, o2.arbiter_logit, atol=1e-6)
    assert torch.allclose(o1.p_outside_db, o2.p_outside_db, atol=1e-6)
    assert torch.allclose(o1.p_outside_absent, o2.p_outside_absent, atol=1e-6)


def test_overflow_safety_over_32_hits():
    torch.manual_seed(13)
    model = SpecWorldUnifiedReaderArbiter(_tiny_cfg(use_isotopes=False)).eval()
    batch, _ = _make_synthetic_batch(b=1, k=2, dense_collisions=True, seed=55)

    with torch.no_grad():
        out = model(batch, apply_training_dropout=False)

    assert out.match_stats["edge_overflow_remaining"] == 0
    assert out.match_stats["hit_overflow_remaining"] == 0
    assert torch.isfinite(out.likelihood_score).all()
    assert torch.isfinite(out.arbiter_logit).all()


def test_checkpoint_roundtrip_and_fp16_parity(tmp_path):
    torch.manual_seed(17)
    model = SpecWorldUnifiedReaderArbiter(_tiny_cfg()).eval()
    batch, _ = _make_synthetic_batch(b=2, k=3, seed=21)
    ckpt = tmp_path / "unified.pt"
    save_unified_reader_checkpoint(ckpt, model, meta={"step": 42})
    loaded, payload = load_unified_reader_checkpoint(ckpt, device="cpu", use_ema=False)
    assert payload["meta"]["step"] == 42

    with torch.no_grad():
        o_orig = model(batch, apply_training_dropout=False)
        o_load = loaded(batch, apply_training_dropout=False)
    assert torch.equal(o_orig.likelihood_score, o_load.likelihood_score)
    assert torch.equal(o_orig.arbiter_logit, o_load.arbiter_logit)

    # BF16/FP16 autocast parity check (CPU uses bfloat16; CUDA tests float16 if available)
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        m_gpu = loaded.to(dev)
        b_gpu = batch.to(dev)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            o_fp16 = m_gpu(b_gpu, apply_training_dropout=False)
        assert torch.isfinite(o_fp16.likelihood_score).all()
        assert torch.isfinite(o_fp16.arbiter_logit).all()
        assert torch.allclose(o_orig.likelihood_score, o_fp16.likelihood_score.cpu(), atol=5e-2, rtol=5e-2)
    else:
        with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
            o_bf16 = loaded(batch, apply_training_dropout=False)
        assert torch.isfinite(o_bf16.likelihood_score).all()
        assert torch.isfinite(o_bf16.arbiter_logit).all()
        assert torch.allclose(o_orig.likelihood_score, o_bf16.likelihood_score, atol=5e-2, rtol=5e-2)


def test_wide_roster_k24_inference_and_invariance():
    """Verify exact-key arbiter scales cleanly to K=24 (additive-union roster) with order invariance."""
    torch.manual_seed(29)
    model = SpecWorldUnifiedReaderArbiter(_tiny_cfg()).eval()
    batch, _ = _make_synthetic_batch(b=1, k=24, a_width=16, p_width=24, scans_per_bag=2, seed=29)
    with torch.no_grad():
        out1 = model(batch, rearrangement_branch=True, apply_training_dropout=False)
    assert out1.arbiter_logit.shape == (1, 24)
    assert torch.isfinite(out1.arbiter_logit).all()
    assert torch.isfinite(out1.p_outside_db).all() and torch.isfinite(out1.p_outside_absent).all()

    perm = torch.randperm(24).unsqueeze(0)
    b2 = UnifiedBatch(**batch.__dict__)
    b2.cand_mol = batch.cand_mol.gather(1, perm)
    b2.cand_valid = batch.cand_valid.gather(1, perm)
    b2.cand_formula_id = batch.cand_formula_id.gather(1, perm)
    with torch.no_grad():
        out2 = model(b2, rearrangement_branch=True, apply_training_dropout=False)
    assert torch.allclose(out1.arbiter_logit.gather(1, perm), out2.arbiter_logit, atol=1e-4)
    assert torch.allclose(out1.p_outside_db, out2.p_outside_db, atol=1e-4)
    assert torch.allclose(out1.p_outside_absent, out2.p_outside_absent, atol=1e-4)
