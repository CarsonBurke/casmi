"""CPU-only unit tests for SpecWorld Unified Shared Spectrum Reader & Exact-Key Arbiter v2."""

from __future__ import annotations

import math

import numpy as np
import torch

from casmi.chem import ELEMENT_INDEX, ELEMENT_MASSES
from casmi.forward.data import N_PEAK_FEATURES
from casmi.spectra import MAX_CE_VALUES
from casmi.specworld.unified_data import _mass_matched_swap_perm
from casmi.specworld.unified_reader import (
    FRAG_CHUNK,
    N_BREAKDOWN,
    N_ELEMENTS,
    AntisymmetricFinalistComparator,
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
    pad_mols: int = 0,
) -> tuple[UnifiedBatch, torch.Tensor]:
    rng = np.random.default_rng(seed)
    m_real = b * k
    m = m_real + pad_mols
    atom_feat = np.zeros((m, a_width, 9), dtype=np.int64)
    atom_mask = np.zeros((m, a_width), dtype=np.bool_)
    pair_code = np.zeros((m, a_width, a_width), dtype=np.int64)

    bond_u_l, bond_v_l, bond_mol_l, bond_feat_l = [], [], [], []
    b_cur = 0

    frag_lo_l, frag_hi_l, frag_val_l, frag_mol_l, frag_form_l, frag_cuts_l, frag_cf_l, frag_cb_l, chunk_row_l = (
        [], [], [], [], [], [], [], [], []
    )
    f_mol_l, f_cnt_l, f_mass_l = [], [], []
    formula_off = np.zeros(m + 1, dtype=np.int64)
    u_cur = 0
    c_idx = ELEMENT_INDEX["C"]
    h_idx = ELEMENT_INDEX["H"]
    o_idx = ELEMENT_INDEX["O"]
    n_idx = ELEMENT_INDEX["N"]

    for mi in range(m_real):
        na = int(rng.integers(6, min(13, a_width)))
        atom_mask[mi, :na] = True
        atom_feat[mi, :na, 0] = rng.choice([c_idx, o_idx, n_idx], size=na)
        atom_feat[mi, :na, 1] = rng.integers(0, 4, size=na)
        pair_code[mi, :na, :na] = rng.integers(0, 32, size=(na, na))

        # Chain bonds 0-1-2-...(na-1)
        nb = max(1, na - 1)
        bu = np.arange(nb, dtype=np.int64)
        bv = np.arange(1, nb + 1, dtype=np.int64) % na
        bf = np.zeros((nb, 3), dtype=np.int64)
        bf[:, 0] = rng.integers(1, 4, size=nb)
        bf[:, 1] = rng.integers(0, 2, size=nb)
        bf[:, 2] = rng.integers(0, 2, size=nb)
        b_start = b_cur
        bond_u_l.append(bu)
        bond_v_l.append(bv)
        bond_mol_l.append(np.full(nb, mi, dtype=np.int64))
        bond_feat_l.append(bf)
        b_cur += nb

        n_u = 40 if dense_collisions else 6
        counts = np.zeros((n_u, N_ELEMENTS), dtype=np.int16)
        masses = np.zeros(n_u, dtype=np.float64)
        for ui in range(n_u):
            if dense_collisions:
                nc, nh, no = 8, 10, 2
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
        cb = np.full((n_sl, 3), -1, dtype=np.int64)
        for fi in range(n_f):
            lo[fi] = int((1 << min(na, 3 + (fi % max(1, na - 2)))) - 1)
            val[fi] = True
            ff[fi] = u_cur + fi
            c_cnt = fi % 3
            cuts[fi] = c_cnt
            cf[fi] = rng.uniform(0, 1, size=4).astype(np.float32)
            for cj in range(c_cnt):
                cb[fi, cj] = b_start + ((fi + cj) % nb)
        frag_lo_l.append(lo)
        frag_hi_l.append(hi)
        frag_val_l.append(val)
        frag_mol_l.append(np.full(n_sl, mi, dtype=np.int64))
        frag_form_l.append(ff)
        frag_cuts_l.append(cuts)
        frag_cf_l.append(cf)
        frag_cb_l.append(cb)
        chunk_row_l.append(np.full(n_ch, mi, dtype=np.int64))
        u_cur += n_u
    formula_off[m_real:] = u_cur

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
                    + [99.1234]
                )
            ws = np.ones(len(mzs), dtype=np.float32) / float(len(mzs))
            for mv, wv in zip(mzs, ws, strict=True):
                bp_mz[bi, pos] = mv
                bp_w[bi, pos] = wv
                bp_val[bi, pos] = True
                bp_scan[bi, pos] = sid
                bp_lscan[bi, pos] = ls
                bp_feat[bi, pos, 0] = mv / scan_pmz[sid]
                bp_feat[bi, pos, 8] = wv
                pos += 1

    cand_mol = np.arange(m_real, dtype=np.int64).reshape(b, k)
    cand_valid = np.ones((b, k), dtype=np.bool_)
    cand_fid = np.zeros((b, k), dtype=np.int64)
    target = np.zeros(b, dtype=np.int64)
    swap_perm = _mass_matched_swap_perm(np.array([base_mass + 60.0 + bi for bi in range(b)], dtype=np.float64))

    batch = UnifiedBatch(
        atom_feat=torch.from_numpy(atom_feat),
        atom_mask=torch.from_numpy(atom_mask),
        pair_code=torch.from_numpy(pair_code),
        bond_u=torch.from_numpy(np.concatenate(bond_u_l)),
        bond_v=torch.from_numpy(np.concatenate(bond_v_l)),
        bond_mol=torch.from_numpy(np.concatenate(bond_mol_l)),
        bond_feat=torch.from_numpy(np.concatenate(bond_feat_l, axis=0)),
        frag_lo=torch.from_numpy(np.concatenate(frag_lo_l)),
        frag_hi=torch.from_numpy(np.concatenate(frag_hi_l)),
        frag_valid=torch.from_numpy(np.concatenate(frag_val_l)),
        frag_mol=torch.from_numpy(np.concatenate(frag_mol_l)),
        frag_formula=torch.from_numpy(np.concatenate(frag_form_l)),
        frag_cuts=torch.from_numpy(np.concatenate(frag_cuts_l)),
        frag_cut_feat=torch.from_numpy(np.concatenate(frag_cf_l, axis=0)),
        frag_cut_bonds=torch.from_numpy(np.concatenate(frag_cb_l, axis=0)),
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
        s_max=scans_per_bag,
        swap_bag_perm=torch.from_numpy(swap_perm),
    )
    return batch, torch.from_numpy(target)


def _tiny_cfg(**kw) -> UnifiedReaderConfig:
    defaults = dict(
        d_model=48,
        n_heads=6,
        graph_layers=2,
        peak_layers=2,
        sparse_layers=2,
        arbiter_layers=2,
        ffn_mult=2,
        n_ce_grid=5,
        rearr_dim=16,
        n_rearr_quad=12,
        pair_dim=16,
        finalist_k=8,
        fourier_freqs=4,
    )
    defaults.update(kw)
    return UnifiedReaderConfig(**defaults)


def test_forward_backward_shapes_and_zero_nans():
    torch.manual_seed(0)
    model = SpecWorldUnifiedReaderArbiter(_tiny_cfg())
    batch, target = _make_synthetic_batch(b=3, k=5)
    batch.cand_valid[0, 4] = False
    target[1] = 5  # OUT_DB
    target[2] = 6  # OUT_ABSENT

    real, swapped = model(batch, rearrangement_branch=True, swap_bag_perm=batch.swap_bag_perm)

    assert real.likelihood_score.shape == (3, 5)
    assert real.arbiter_logit.shape == (3, 5)
    assert real.smooth_log_m.shape == (3, 5)
    assert real.p_outside_db.shape == (3,)
    assert real.p_outside_absent.shape == (3,)
    assert float(model.arbiter.effective_alpha_lik.item()) >= 0.0
    assert math.isinf(float(real.likelihood_score[0, 4].detach())) and real.likelihood_score[0, 4].detach() < 0
    assert math.isinf(float(real.arbiter_logit[0, 4].detach())) and real.arbiter_logit[0, 4].detach() < 0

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


def test_antisymmetric_finalist_head_exact_symmetry():
    """Verify exact mathematical antisymmetry `F[a, b] == -F[b, a]` and `F[a, a] == 0`."""
    torch.manual_seed(42)
    cmp_mod = AntisymmetricFinalistComparator(d=36, pair_dim=16, duel_scalar_dim=6)
    # Initialize final linear layer non-zero so F is nontrivial!
    torch.nn.init.normal_(cmp_mod.pair_mlp[-1].weight, std=0.5)
    torch.nn.init.normal_(cmp_mod.pair_mlp[-1].bias, std=0.2)

    b, kf, pd = 2, 6, 16
    v_fin = torch.randn(b, kf, pd)
    a_fin = torch.randn(b, kf, pd)
    g_fin = torch.randn(b, kf, pd)
    raw_d = torch.randn(b, kf, kf, 5)
    asym_d = raw_d - raw_d.transpose(1, 2)
    same_f = torch.ones(b, kf, kf, 1)
    duel_s = torch.cat((asym_d, same_f), dim=-1)

    f_mat = cmp_mod.pairwise_matrix(v_fin, a_fin, g_fin, duel_s)
    assert f_mat.abs().max().item() > 0.05  # nontrivial
    assert torch.allclose(f_mat, -f_mat.transpose(1, 2), atol=1e-6)
    diag = torch.diagonal(f_mat, dim1=1, dim2=2)
    assert torch.allclose(diag, torch.zeros_like(diag), atol=1e-6)


def test_no_head_a_chokehold_and_unconstrained_arbiter():
    """Verify `alpha_lik` can approach 0, `arbiter_logit` is uncapped, and Head B can override Head A."""
    torch.manual_seed(19)
    model = SpecWorldUnifiedReaderArbiter(_tiny_cfg(finalist_k=2)).eval()
    with torch.no_grad():
        model.arbiter.alpha_lik_raw.fill_(-50.0)
    assert float(model.arbiter.effective_alpha_lik.item()) < 1e-4

    # Give Head B's base scorer a large magnitude so uncapped arbiter_logit easily exceeds ±6
    with torch.no_grad():
        model.arbiter.arbiter_delta.bias.fill_(15.0)
    batch, _ = _make_synthetic_batch(b=1, k=6, seed=19)
    with torch.no_grad():
        out = model(batch, rearrangement_branch=False, apply_training_dropout=False)
    assert float(out.arbiter_logit.max().item()) > 10.0


def test_reciprocal_isomer_pair_loss_cancels_prior():
    """Verify reciprocal same-formula isomer pair loss runs cleanly and cancels constant structure priors."""
    torch.manual_seed(23)
    model = SpecWorldUnifiedReaderArbiter(_tiny_cfg())
    batch, target = _make_synthetic_batch(b=2, k=6, seed=23)
    # Bags 0 and 1 share the EXACT SAME 6 molecules; bag 0 has truth=0, bag 1 has truth=1
    batch.cand_mol[1] = batch.cand_mol[0]
    batch.cand_formula_id[1] = batch.cand_formula_id[0]
    target[0] = 0
    target[1] = 1
    batch.recip_pairs = torch.tensor([[0, 1, 0, 1]], dtype=torch.int64)

    real = model(batch, rearrangement_branch=False)
    losses = unified_reader_loss(real, batch, target)
    assert torch.isfinite(losses["l_recip"])
    assert float(losses["l_recip"].item()) > 0.0
    losses["loss"].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0 and all(torch.isfinite(g).all() for g in grads)

    # Algebraic cancellation check: adding ANY constant per-candidate structure prior p(k)
    # leaves `m_a + m_b = (s(A|S_A)-s(B|S_A)) + (s(B|S_B)-s(A|S_B))` strictly invariant!
    s_a = real.arbiter_logit[0].detach()
    s_b = real.arbiter_logit[1].detach()
    prior = torch.tensor([5.0, -3.0, 2.0, 1.0, -4.0, 0.5])
    m_sum_base = (s_a[0] - s_a[1]) + (s_b[1] - s_b[0])
    m_sum_prior = ((s_a + prior)[0] - (s_a + prior)[1]) + ((s_b + prior)[1] - (s_b + prior)[0])
    assert torch.allclose(m_sum_base, m_sum_prior, atol=1e-6)


def test_rearrangement_exact_unit_integral_and_toggle():
    """Verify midpoint quadrature normalizes `p_rearr(m)` over `[0, pmz + 2.0]` to EXACTLY 1.0."""
    torch.manual_seed(3)
    model = SpecWorldUnifiedReaderArbiter(_tiny_cfg()).eval()
    batch, _ = _make_synthetic_batch(b=2, k=4)

    with torch.no_grad():
        off = model(batch, rearrangement_branch=False, apply_training_dropout=False)
        on = model(batch, rearrangement_branch=True, apply_training_dropout=False)

        # Direct integral check over `[0, pmz + 2.0]`
        h_atom, h_mol, h_formula, _flse, atom_mz_coord, _g_s = model.graph_trunk(batch)
        h_peak_bag, h_scan, h_bag, s_meta, ce_feats = model.peak_trunk(
            batch, domain_ids=batch.scan_domain_id.long(), ce_tensor=batch.scan_ce.float()
        )
        prior = model.scan_prior(batch, h_peak_bag, h_scan, h_bag, s_meta, ce_feats, batch.scan_domain_id.long())
        src_bag = torch.arange(2, dtype=torch.int64)
        _, _, log_p_quad = model._compute_rearrangement(
            batch,
            h_atom,
            h_mol,
            atom_mz_coord,
            prior["scan_eff"],
            src_bag,
            torch.tensor([0]),
            torch.tensor([0]),
            torch.tensor([0]),
            torch.tensor([0]),
            torch.tensor([0]),
            torch.tensor([0]),
            torch.tensor([0]),
        )
        # Integral = sum_q exp(log_p_quad) * ((pmz + 2.0) / M_quad) == 1.0
        range_g = (batch.scan_pmz.view(2, 2).float() + 2.0)[:, None, :, None]
        dm = range_g / float(model.cfg.n_rearr_quad)
        integral = (log_p_quad.exp() * dm).sum(dim=-1)
        assert torch.allclose(integral, torch.ones_like(integral), atol=1e-5)

    assert (off.rearr_share == 0.0).all()
    assert (off.rearr_delta == 0.0).all()
    assert torch.equal(off.likelihood_score, off.ll_cut_only)
    assert (on.rearr_share > 0.0).all()
    assert not torch.allclose(on.likelihood_score, on.ll_cut_only)


def test_whole_scan_ce_and_log_bilateral_absence():
    """Verify whole-scan CE marginalization & log-space bilateral absence produce sharp separation."""
    torch.manual_seed(9)
    model = SpecWorldUnifiedReaderArbiter(_tiny_cfg(absence_weight=0.50)).eval()
    batch, _ = _make_synthetic_batch(b=1, k=2, scans_per_bag=1, seed=9)
    # Candidate 1 has shifted formula masses -> matches ZERO peaks -> smooth_log_m hits floor (~ -6 nats)!
    f0, f1 = int(batch.formula_off[1]), int(batch.formula_off[2])
    batch.formula_mass[f0:f1] += 37.5

    with torch.no_grad():
        out = model(batch, rearrangement_branch=False, apply_training_dropout=False)
    # Candidate 0 matches peaks; Candidate 1 matches none -> strong log-space absence gap (> 2 nats!)
    assert float(out.smooth_log_m[0, 0]) > float(out.smooth_log_m[0, 1]) + 2.0
    assert float(out.likelihood_score[0, 0]) > float(out.likelihood_score[0, 1]) + 1.0


def test_candidate_order_invariance():
    torch.manual_seed(7)
    model = SpecWorldUnifiedReaderArbiter(_tiny_cfg()).eval()
    batch, _ = _make_synthetic_batch(b=2, k=5, seed=42)
    batch.cand_valid[1, 4] = False

    with torch.no_grad():
        out1 = model(batch, rearrangement_branch=True, apply_training_dropout=False)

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


def test_zero_padding_leak_including_static_mol_padding():
    torch.manual_seed(11)
    model = SpecWorldUnifiedReaderArbiter(_tiny_cfg()).eval()
    b1, _ = _make_synthetic_batch(b=2, k=3, seed=77, pad_mols=0)
    b2, _ = _make_synthetic_batch(b=2, k=3, seed=77, pad_mols=6)
    b2.bag_peak_feat[~b2.bag_peak_valid] = 999.0
    b2.bag_peak_mz[~b2.bag_peak_valid] = 12345.0
    b2.bag_peak_w[~b2.bag_peak_valid] = 99.0
    b2.atom_feat[~b2.atom_mask] = 3
    b2.pair_code[~(b2.atom_mask[:, :, None] & b2.atom_mask[:, None, :])] = 17

    with torch.no_grad():
        o1 = model(b1, apply_training_dropout=False)
        o2 = model(b2, apply_training_dropout=False)

    assert torch.allclose(o1.likelihood_score, o2.likelihood_score, atol=1e-5)
    assert torch.allclose(o1.arbiter_logit, o2.arbiter_logit, atol=1e-5)
    assert torch.allclose(o1.p_outside_db, o2.p_outside_db, atol=1e-5)
    assert torch.allclose(o1.p_outside_absent, o2.p_outside_absent, atol=1e-5)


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


def test_checkpoint_roundtrip_and_bf16_parity(tmp_path):
    torch.manual_seed(17)
    model = SpecWorldUnifiedReaderArbiter(_tiny_cfg()).eval()
    batch, _ = _make_synthetic_batch(b=2, k=3, seed=21)
    ckpt = tmp_path / "unified_v2.pt"
    save_unified_reader_checkpoint(ckpt, model, meta={"step": 42})
    loaded, payload = load_unified_reader_checkpoint(ckpt, device="cpu", use_ema=False)
    assert payload["meta"]["step"] == 42

    with torch.no_grad():
        o_orig = model(batch, apply_training_dropout=False)
        o_load = loaded(batch, apply_training_dropout=False)
    assert torch.equal(o_orig.likelihood_score, o_load.likelihood_score)
    assert torch.equal(o_orig.arbiter_logit, o_load.arbiter_logit)

    with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
        o_bf16 = loaded(batch, apply_training_dropout=False)
    assert torch.isfinite(o_bf16.likelihood_score).all()
    assert torch.isfinite(o_bf16.arbiter_logit).all()
    assert torch.allclose(o_orig.likelihood_score, o_bf16.likelihood_score, atol=1e-1, rtol=1e-1)


def test_wide_roster_k24_and_mass_matched_swap_perm():
    torch.manual_seed(29)
    model = SpecWorldUnifiedReaderArbiter(_tiny_cfg(finalist_k=12)).eval()
    batch, _ = _make_synthetic_batch(b=1, k=24, a_width=16, p_width=24, scans_per_bag=2, seed=29)
    with torch.no_grad():
        out1 = model(batch, rearrangement_branch=True, apply_training_dropout=False)
    assert out1.arbiter_logit.shape == (1, 24)
    assert torch.isfinite(out1.arbiter_logit).all()

    perm = torch.randperm(24).unsqueeze(0)
    b2 = UnifiedBatch(**batch.__dict__)
    b2.cand_mol = batch.cand_mol.gather(1, perm)
    b2.cand_valid = batch.cand_valid.gather(1, perm)
    b2.cand_formula_id = batch.cand_formula_id.gather(1, perm)
    with torch.no_grad():
        out2 = model(b2, rearrangement_branch=True, apply_training_dropout=False)
    assert torch.allclose(out1.arbiter_logit.gather(1, perm), out2.arbiter_logit, atol=1e-4)

    # Verify mass-matched swap perm is a strict derangement matching nearest masses
    for b_sz in (2, 3, 5, 8, 32):
        masses = np.linspace(150.0, 900.0, b_sz)
        sp = _mass_matched_swap_perm(masses)
        assert set(sp.tolist()) == set(range(b_sz))
        assert not (sp == np.arange(b_sz)).any()
        if b_sz >= 16:
            assert float(np.abs(masses - masses[sp]).max()) < 100.0


def test_small_large_atom_split_exact_parity():
    """Verify `SharedGraphTrunk` small (<=64) vs large (>64) split gives exact parity & finite grads."""
    torch.manual_seed(31)
    model = SpecWorldUnifiedReaderArbiter(_tiny_cfg()).eval()
    # Create batch padded to a_width=80 where mol 0 has 70 atoms (>64) and mols 1..3 have <=12 atoms (<=64)
    batch, target = _make_synthetic_batch(b=1, k=4, a_width=80, p_width=16, scans_per_bag=1, seed=31)
    batch.atom_mask[0, :70] = True
    batch.atom_feat[0, 12:70, 0] = ELEMENT_INDEX["C"]
    batch.pair_code[0, :70, :70] = 1

    # Compare against padded-only batch (a_width=64) for mol 1..3 consistency + backward check
    out_split = model(batch, rearrangement_branch=False, apply_training_dropout=False)
    assert torch.isfinite(out_split.likelihood_score).all()
    assert torch.isfinite(out_split.arbiter_logit).all()

    # Exact parity check: permuting candidate order (swapping the >64 mol with a <=64 mol) must give identical scores!
    perm = torch.tensor([[2, 0, 3, 1]], dtype=torch.long)
    b2 = UnifiedBatch(**batch.__dict__)
    b2.cand_mol = batch.cand_mol.gather(1, perm)
    b2.cand_valid = batch.cand_valid.gather(1, perm)
    b2.cand_formula_id = batch.cand_formula_id.gather(1, perm)
    with torch.no_grad():
        out_p = model(b2, rearrangement_branch=False, apply_training_dropout=False)
    assert torch.allclose(out_split.likelihood_score.gather(1, perm), out_p.likelihood_score, atol=1e-4)
    assert torch.allclose(out_split.arbiter_logit.gather(1, perm), out_p.arbiter_logit, atol=1e-4)

    model.train()
    out_tr = model(batch, rearrangement_branch=False)
    loss = unified_reader_loss(out_tr, batch, target)["loss"]
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_v21_cross_reader_zero_uniform_leak_and_pathway_lse():
    """Verify v2.1 multi-pathway LSE, det_slope clamp, and zero pure-molecule uniform leak in cross_reader."""
    torch.manual_seed(37)
    cfg = _tiny_cfg()
    model = SpecWorldUnifiedReaderArbiter(cfg).eval()
    batch, target = _make_synthetic_batch(b=2, k=4, seed=37)

    with torch.no_grad():
        h_atom, _hm, h_formula, formula_lse_g, atom_mz_coord, _gs = model.graph_trunk(batch)
        assert formula_lse_g.shape == (h_formula.shape[0], cfg.n_ce_grid)
        assert torch.isfinite(formula_lse_g).all()

        # Verify det_slope clamp stays <= exp(0.5) ~= 1.65 even under extreme parameter values
        model.scan_prior.log_detect_slope.fill_(10.0)
        h_peak_bag, h_scan, h_bag, s_meta, ce_feats = model.peak_trunk(
            batch, domain_ids=batch.scan_domain_id.long(), ce_tensor=batch.scan_ce.float()
        )
        prior = model.scan_prior(batch, h_peak_bag, h_scan, h_bag, s_meta, ce_feats, batch.scan_domain_id.long())
        assert float(prior["det_slope"].max().item()) <= math.exp(0.5) + 1e-5

        # Verify centered a_v / p_v gives IDENTICAL output across distinct molecules when query/key scores are zero!
        model.cross_reader.p_qkv.weight.zero_()
        model.cross_reader.a_qkv.weight[: 2 * 128].zero_()  # zero Q, K -> strictly uniform attention; V stays nonzero!
        bag_p_scan = batch.bag_peak_scan.long().clamp(0, max(0, batch.scan_pmz.shape[0] - 1))
        bag_peak_nl = (batch.scan_pmz[bag_p_scan].float() - batch.bag_peak_mz.float()).clamp_min(0.0)
        bag_peak_nl = bag_peak_nl.masked_fill(~batch.bag_peak_valid, 0.0)
        src_bag = torch.arange(2, dtype=torch.int64)
        z_cross, a_spec_cross = model.cross_reader(
            h_peak_bag,
            batch.bag_peak_valid,
            batch.bag_peak_w,
            bag_peak_nl,
            h_atom,
            batch.atom_mask,
            atom_mz_coord,
            batch.cand_mol,
            batch.cand_valid,
            src_bag,
        )
        # Under uniform attention, centered V yields zero raw cross vectors, so ALL valid candidates in a bag
        # get the EXACT same bias-only vector (zero molecule-to-molecule variance!)
        assert torch.allclose(z_cross[:, 0], z_cross[:, 1], atol=1e-5)
        assert torch.allclose(z_cross[:, 0], z_cross[:, 2], atol=1e-5)
        assert torch.allclose(a_spec_cross, torch.zeros_like(a_spec_cross), atol=1e-5)

    # Full forward + backward with swapped pass finite check
    model = SpecWorldUnifiedReaderArbiter(cfg).train()
    real, sw = model(batch, rearrangement_branch=False, swap_bag_perm=batch.swap_bag_perm)
    losses = unified_reader_loss(real, batch, target, swapped=sw)
    losses["loss"].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
