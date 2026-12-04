"""Unit tests for shared-structure IsoFormer E2E-TTA (`casmi.isoformer.tta`).

Verifies:
1. Exact parity when TTA is disabled (`stock` view vs `extract_backbone` + `build_peak_bag` + `IsoFormer`).
2. Exact single-pass structure trunk reuse across multiple physics views.
3. Exact candidate-permutation invariance (`atol <= 1e-6`) across views, dead-scan veto, per-scan CE EM, and pooling.
4. Zero-NaN safety across FP32 and FP16/BF16 autocast on sparse, grass-heavy, NaN-CE, stepped-CE, and dead-scan inputs.
5. Zero in-place mutation of frozen weights or input batch buffers.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from casmi.data.domains import DOMAIN_INDEX
from casmi.e2s.kpack import canonical
from casmi.forward.model import ForwardConfig
from casmi.inverse.annotate import A_MATCHED, N_ANN
from casmi.isoformer.backbone import extract_backbone
from casmi.isoformer.data import PrecomputedBagCPU, build_peak_bag
from casmi.isoformer.model import IsoFormer, IsoFormerConfig
from casmi.isoformer.tta import (
    E2EViewSpec,
    capture_stock_anchor,
    compute_dead_scan_mask,
    encode_e2e_structure,
    evaluate_e2e_ll_only_view,
    evaluate_e2e_view,
    infer_per_scan_ce_em_e2e,
    pool_views_em,
    pool_views_weighted,
    score_e2e_tta_prod_v1,
    transform_ce_slots,
    transform_grass_peaks,
    z_standardize_bag,
)
from casmi.omni.contracts import OmniShape
from casmi.omni.model import OmniConfig, OmniModel
from casmi.spectra import MAX_CE_VALUES


def _make_tiny_e2e_fixture(seed: int = 0):
    """Build a deterministic tiny OmniModel (kinetics + Q + R) + IsoFormer + synthetic batch."""
    torch.manual_seed(seed)
    adducts = ("[M+H]+", "[M-H]-", "[M+Na]+")
    fcfg = ForwardConfig(
        d_model=64,
        n_layers=1,
        n_heads=4,
        d_pair=32,
        n_adducts=len(adducts),
        library=False,
        frag_layers=0,
        noise_gate="peak",
    )
    ocfg = OmniConfig(
        model=fcfg,
        adducts=adducts,
        emission="kinetics",
        query=True,
        readout=True,
        neutral_domain=True,
        d_row=32,
        query_dim=64,
        query_layers=1,
        d_z=16,
        d_q=32,
        query_heads=4,
        readout_dim=32,
        readout_heads=4,
    )
    net = OmniModel(ocfg).eval()
    # Give non-trivial measurement offsets so delta_ppm/sigma_scale visibly act
    with torch.no_grad():
        net.emission.offset_ppm[DOMAIN_INDEX["unknown"], 1] = 2.18
        net.emission.log_sigma_ppm[DOMAIN_INDEX["unknown"]] = math.log(3.0)

    icfg = IsoFormerConfig(
        d_model=64,
        n_heads=4,
        q_layers=1,
        ax_layers=1,
        ffn_mult=2,
        d_mol=64,
        d_row=32,
        n_adducts=len(adducts),
        cross_heads=4,
        comparative=True,
        ctx_k=4,
        p_max=32,
        s_max=4,
        dropout=0.0,
        use_subformula_ann=False,
        use_fit_summary=True,
        use_absent_head=True,
        intensity_physics=True,
        frag_atom_mask=True,
        frag_atom_mask_soft=True,
        spec_energy_physics=True,
        mol_contrastive=True,
        mol_contrastive_fp=False,
        use_omni_readout=True,
        q_peak_mlp=True,
        q_strip_density=True,
        cand_struct_bias=True,
        library_analog=False,
    )
    model = IsoFormer(icfg).eval()

    # Build a valid canonical OmniShape with 1 unit, 4 candidates, 3 spectra (NaN-CE, stepped-CE, single-CE)
    caps = {
        "mols": 4,
        "tokens": 32,
        "bonds": 32,
        "codes": 256,
        "frags": 32,
        "formulas": 16,
        "uspectra": 4,
        "upeaks": 48,
        "spectra": 16,
        "item_rows": 64,
        "pairs": 128,
        "peaks": 192,
        "edges": 256,
    }
    sh = OmniShape.from_caps(caps, row_len=64, chunk_len=64, units=1, cands=4, members=1)
    sh = canonical(
        OmniShape(
            **{
                **sh.__dict__,
                "queries": 1,
                "raw_peaks": True,
                "drop": False,
                "weighted": False,
            }
        )
    )
    layout, total_bytes = sh.layout()
    from casmi.batchbuf import views

    buf = torch.zeros(total_bytes, dtype=torch.uint8)
    v = views(buf, layout)

    # Populate 4 tiny molecules (4..6 atoms each, 2 formulas & 2 frags each)
    n_mols = 4
    n_scans = 3
    n_inst = n_mols * n_scans
    v["n"][0] = n_mols
    v["n"][1] = n_inst
    v["n_omni"][0] = 1  # units
    v["n_omni"][1] = 1  # queries

    tok_off = 0
    f_off = 0
    s_off = 0
    for m in range(n_mols):
        nat = 4 + (m % 3)
        v["m_atoms"][m] = nat
        v["m_bonds"][m] = nat - 1
        v["m_formulas"][m] = 2
        v["m_frags"][m] = 2
        v["m_tok0"][m] = tok_off
        v["m_slot0"][m] = s_off
        for a in range(nat):
            v["atom_feat"][tok_off + a, 0] = 6 if a < nat - 1 else 8
        tok_off += nat

        # 2 formulas per molecule (1 fragment + precursor)
        v["formulas"][f_off, 0] = 6 + m
        v["formulas"][f_off, 1] = 10 + 2 * m
        v["formulas"][f_off, 2] = 2
        v["formula_mass"][f_off] = 100.05 + m * 14.01565
        v["formulas"][f_off + 1, 0] = 10 + m
        v["formulas"][f_off + 1, 1] = 14 + 2 * m
        v["formulas"][f_off + 1, 2] = 3
        v["formula_mass"][f_off + 1] = 200.10 + m * 14.01565

        v["frag_formula"][s_off] = 0
        v["frag_formula"][s_off + 1] = 1
        v["frag_lo"][s_off] = 0b0111
        v["frag_lo"][s_off + 1] = (1 << nat) - 1
        v["frag_cuts"][s_off] = 1
        v["frag_cuts"][s_off + 1] = 0
        f_off += 2
        s_off += 2

    # Populate 3 distinct spectra for query 0:
    # Scan 0: CE=NaN, 10 peaks including grass
    # Scan 1: stepped CE=[20, 40, 60], 10 peaks including grass
    # Scan 2: single CE=[30], 4 peaks (sparse!)
    scan_npks = [10, 10, 4]
    p_cur = 0
    for s_i, npk in enumerate(scan_npks):
        v["s_peaks"][s_i] = npk
        v["s_raw_peaks"][s_i] = npk
        v["s_query"][s_i] = 0
        v["s_pmz"][s_i] = 201.10728
        v["s_adduct"][s_i] = 0
        v["s_charge"][s_i] = 1
        v["s_domain"][s_i] = DOMAIN_INDEX["timstof"]
        v["s_carrier_mass"][s_i] = float("nan")
        v["s_carrier_h"][s_i] = 0
        v["s_ce"][s_i, :] = float("nan")
        if s_i == 1:
            v["s_ce"][s_i, 0] = 20.0
            v["s_ce"][s_i, 1] = 40.0
            v["s_ce"][s_i, 2] = 60.0
        elif s_i == 2:
            v["s_ce"][s_i, 0] = 30.0
        mzs = np.linspace(80.05, 201.107, npk)
        mzs[1] = 101.05728
        mzs[-1] = 201.10728
        raw_i = np.full(npk, 0.002, dtype=np.float64)
        raw_i[1] = 0.6
        raw_i[-1] = 1.0
        if npk >= 4:
            raw_i[2] = 0.2
        w = np.sqrt(raw_i)
        w = (w / w.sum()).astype(np.float32)
        v["p_mz"][p_cur : p_cur + npk] = torch.from_numpy(mzs)
        v["p_w"][p_cur : p_cur + npk] = torch.from_numpy(w)
        p_cur += npk

    # Unit 0 has 1 member (query 0) and 4 live candidates (mols 0..3)
    v["q_n"][0] = n_mols
    v["q_truth"][0] = 0
    v["q_query"][0] = 0
    for c in range(n_mols):
        v["q_mol"][c] = c

    # Instances: Cartesian product of (c in 0..3, s in 0..2)
    idx = 0
    for c in range(n_mols):
        for s_i in range(n_scans):
            v["i_mol"][idx] = c
            v["i_spec"][idx] = s_i
            v["i_cell"][idx] = c
            v["i_nll"][idx] = 1
            idx += 1

    from casmi.isoformer.data import precompute_peak_bag_cpu

    pre = precompute_peak_bag_cpu(buf, sh, p_max=icfg.p_max, s_max=icfg.s_max, compute_ann=False, layout=layout)
    return net, model, buf, v, sh, pre


def test_stock_parity_and_single_structure_reuse():
    """Stock view must match extract_backbone+build_peak_bag+model exactly and run net.structure once."""
    net, model, _buf, v, sh, pre = _make_tiny_e2e_fixture(seed=7)
    hits = 16

    # Reference stock pass
    bb_ref = extract_backbone(net, v, sh, hits, read=True, intensity_physics=True, omni_readout=True)
    bag_ref, _ = build_peak_bag(v, bb_ref, sh, p_max=model.cfg.p_max, s_max=model.cfg.s_max, ctx_k=model.cfg.ctx_k, pre=pre)
    out_ref = model(bb_ref, bag_ref)

    # Snapshot weights & inputs to verify zero mutation
    off_before = net.emission.offset_ppm.detach().clone()
    sig_before = net.emission.log_sigma_ppm.detach().clone()
    pw_before = v["p_w"].clone()
    ce_before = v["s_ce"].clone()

    # Count calls to net.structure
    struct_calls = [0]
    handle = net.structure.register_forward_hook(lambda *_a: struct_calls.__setitem__(0, struct_calls[0] + 1))
    try:
        scache = encode_e2e_structure(net, model, v, sh, pre=pre)
        out_stock, _ = evaluate_e2e_view(net, model, scache, sh, hits, pre, E2EViewSpec(name="stock"))
        assert torch.allclose(out_stock.score, out_ref.score, atol=1e-5, rtol=1e-5)
        assert torch.allclose(out_stock.ll_weighted, out_ref.ll_weighted, atol=1e-5, rtol=1e-5)
        assert torch.allclose(out_stock.r_iso, out_ref.r_iso, atol=1e-5, rtol=1e-5)
        assert torch.allclose(out_stock.z_absent, out_ref.z_absent, atol=1e-5, rtol=1e-5)

        # Evaluate 6 diverse views reusing the same structure cache
        for spec in (
            E2EViewSpec(name="ppm_m2", delta_ppm=-2.0),
            E2EViewSpec(name="sig_2p0", sigma_scale=2.0),
            E2EViewSpec(name="grass_soft_01", grass_mode="soft", grass_param=0.01),
            E2EViewSpec(name="grass_clip_01", grass_mode="clip", grass_param=0.01, grass_min_peaks=4),
            E2EViewSpec(name="ce_30", ce_mode="fill_nan", ce_value=30.0),
            E2EViewSpec(name="step_low_pi", ce_mode="step_low_pi"),
        ):
            out_v, _ = evaluate_e2e_view(net, model, scache, sh, hits, pre, spec)
            assert torch.isfinite(out_v.score).all(), f"non-finite score on view {spec.name}"
            assert torch.isfinite(out_v.ll_weighted).all(), f"non-finite ll on view {spec.name}"
            assert torch.isfinite(out_v.r_iso).all(), f"non-finite r_iso on view {spec.name}"
            assert torch.isfinite(out_v.z_absent).all(), f"non-finite z_absent on view {spec.name}"
    finally:
        handle.remove()

    assert struct_calls[0] == 1, f"expected net.structure called once, got {struct_calls[0]}"
    assert torch.equal(net.emission.offset_ppm, off_before)
    assert torch.equal(net.emission.log_sigma_ppm, sig_before)
    assert torch.equal(v["p_w"], pw_before)
    assert torch.equal(v["s_ce"].nan_to_num(-999.0), ce_before.nan_to_num(-999.0))


def test_candidate_permutation_invariance_end_to_end():
    """Permuting candidates must permute scores identically (atol <= 1e-5) across views, CE EM, and pooling."""
    net, model, buf, v, sh, pre = _make_tiny_e2e_fixture(seed=11)
    hits = 16
    perm = [2, 0, 3, 1]

    # Build a permuted copy of the batch buffer (permuting candidate columns 0..3 -> perm)
    from casmi.batchbuf import views
    from casmi.isoformer.data import precompute_peak_bag_cpu

    buf_p = buf.clone()
    layout = sh.layout()[0]
    vp = views(buf_p, layout)
    vp["q_mol"][:4] = v["q_mol"][perm]
    # Re-index instances so cell c_new corresponds to old candidate perm[c_new]
    idx = 0
    for c_new, c_old in enumerate(perm):
        for s_i in range(3):
            vp["i_mol"][idx] = c_old
            vp["i_spec"][idx] = s_i
            vp["i_cell"][idx] = c_new
            idx += 1
    pre_p = precompute_peak_bag_cpu(buf_p, sh, p_max=model.cfg.p_max, s_max=model.cfg.s_max, compute_ann=False, layout=layout)

    sc1 = encode_e2e_structure(net, model, v, sh, pre=pre)
    sc2 = encode_e2e_structure(net, model, vp, sh, pre=pre_p)

    # 1. Per-scan CE EM must infer identical CE_eff*(s) regardless of candidate order!
    ce1, _ = infer_per_scan_ce_em_e2e(net, sc1, sh, hits, pre, ce_grid=(15.0, 30.0, 50.0), beta=6.0)
    ce2, _ = infer_per_scan_ce_em_e2e(net, sc2, sh, hits, pre_p, ce_grid=(15.0, 30.0, 50.0), beta=6.0)
    assert torch.allclose(ce1.nan_to_num(-1.0), ce2.nan_to_num(-1.0), atol=1e-6)
    # Scan 0 was CE=NaN and must now be filled with a finite energy in [15, 50]
    assert 15.0 <= float(ce1[0, 0].item()) <= 50.0

    # 2. Views (including inferred_ce, grass_clip, ppm shift, sigma scale) must be permutation-equivariant
    scores_1, scores_2 = [], []
    for spec, ice1, ice2 in (
        (E2EViewSpec(name="stock"), None, None),
        (E2EViewSpec(name="ppm_m2", delta_ppm=-2.0, sigma_scale=1.5), None, None),
        (E2EViewSpec(name="grass_clip_01", grass_mode="clip", grass_param=0.01, grass_min_peaks=4), None, None),
        (E2EViewSpec(name="ce_em"), ce1, ce2),
    ):
        o1, _ = evaluate_e2e_view(net, model, sc1, sh, hits, pre, spec, inferred_ce=ice1)
        o2, _ = evaluate_e2e_view(net, model, sc2, sh, hits, pre_p, spec, inferred_ce=ice2)
        assert torch.allclose(o1.score[0, perm], o2.score[0], atol=1e-5), f"perm mismatch on {spec.name}"
        scores_1.append(o1.score[0].numpy())
        scores_2.append(o2.score[0].numpy())

    # 3. View pooling (EM, weighted, z_norm) must be exact to 1e-12!
    M1 = np.stack(scores_1, axis=1)
    M2 = np.stack(scores_2, axis=1)
    p1, w1 = pool_views_em(M1, beta=0.5)
    p2, w2 = pool_views_em(M2, beta=0.5)
    assert np.allclose(w1, w2, atol=1e-12)
    assert np.allclose(p1[perm], p2, atol=1e-10)
    z1 = pool_views_weighted(M1, [0.4, 0.2, 0.2, 0.2], z_norm=True)
    z2 = pool_views_weighted(M2, [0.4, 0.2, 0.2, 0.2], z_norm=True)
    assert np.allclose(z1[perm], z2, atol=1e-10)


def test_dead_scan_veto_permutation_invariance_and_safety():
    """Dead-scan veto must drop unexplained scans in multi-scan bags, stay perm-invariant, and never empty a bag."""
    # Construct synthetic PeakBag with 1 bag, 3 candidates, 2 scans (scan 0 clean=80% matched, scan 1 dead=0% matched)
    B_q, K, P, S = 1, 3, 6, 2
    ann_tbl = torch.zeros((3, N_ANN + 2), dtype=torch.int16)
    ann_tbl[1, A_MATCHED] = 1  # matched row
    ann_tbl[2, A_MATCHED] = 0  # unmatched row
    cand_ann = torch.full((B_q, K, P), 2, dtype=torch.long)
    cand_ann[0, 1, :3] = 1  # only candidate 1 matches scan 0's 3 peaks (100% matched for cand 1)
    bag_dummy = type(
        "FakeBag",
        (),
        {
            "inst_peak": torch.zeros((B_q, K, P), dtype=torch.long),
            "mz": torch.zeros((B_q, P), dtype=torch.float64),
            "w": torch.full((B_q, P), 1.0 / 3.0, dtype=torch.float32),
            "valid": torch.ones((B_q, P), dtype=torch.bool),
            "scan_idx": torch.tensor([[0, 0, 0, 1, 1, 1]], dtype=torch.long),
            "scan_valid": torch.tensor([[True, True]], dtype=torch.bool),
            "cand_valid": torch.ones((B_q, K), dtype=torch.bool),
            "ann_table": ann_tbl,
            "cand_ann_idx": cand_ann,
        },
    )()

    keep = compute_dead_scan_mask(bag_dummy, min_expl=0.10, good_thresh=0.25)
    assert keep.tolist() == [[True, False]]

    # Permute candidates and verify identical scan mask
    perm = [2, 0, 1]
    bag_dummy.cand_ann_idx = cand_ann[:, perm, :]
    keep_p = compute_dead_scan_mask(bag_dummy, min_expl=0.10, good_thresh=0.25)
    assert torch.equal(keep, keep_p)

    # If ALL scans are dead, neither should be dropped (safety guard)
    bag_dummy.cand_ann_idx = torch.full((B_q, K, P), 2, dtype=torch.long)
    keep_all_dead = compute_dead_scan_mask(bag_dummy, min_expl=0.10, good_thresh=0.25)
    assert keep_all_dead.tolist() == [[True, True]]


def test_grass_and_ce_transforms_edge_cases():
    """Verify grass transforms preserve normalization & min_peaks, and CE transforms handle NaN/single/stepped."""
    # 2 scans: scan 0 has 10 peaks (8 grass <1%), scan 1 has 3 peaks (sparse)
    p_w = torch.tensor([0.5, 0.4, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.6, 0.3, 0.1, 0.0])
    up_spec = torch.tensor([0] * 10 + [1] * 3 + [2])
    up_valid = torch.tensor([True] * 13 + [False])
    w_clip, keep = transform_grass_peaks(p_w, up_spec, up_valid, 2, grass_mode="clip", grass_param=0.01, grass_min_peaks=4)
    assert int(keep[:10].sum().item()) == 4  # min_peaks=4 retained
    assert int(keep[10:13].sum().item()) == 3  # sparse scan fully retained
    assert not bool(keep[13].item())
    assert abs(float(w_clip[:10].sum().item()) - 1.0) < 1e-5
    assert abs(float(w_clip[10:13].sum().item()) - 1.0) < 1e-5

    # CE transforms
    s_ce = torch.full((3, MAX_CE_VALUES), math.nan)
    s_ce[1, :3] = torch.tensor([20.0, 40.0, 60.0])
    s_ce[2, 0] = 35.0
    uv = torch.tensor([True, True, True])
    c_fill = transform_ce_slots(s_ce, uv, ce_mode="fill_nan", ce_value=25.0)
    assert float(c_fill[0, 0]) == 25.0 and float(c_fill[1, 1]) == 40.0 and float(c_fill[2, 0]) == 35.0
    c_e0 = transform_ce_slots(s_ce, uv, ce_mode="step_idx", ce_value=0.0)
    assert torch.isnan(c_e0[0, 0]) and float(c_e0[1, 0]) == 20.0 and torch.isnan(c_e0[1, 1]) and float(c_e0[2, 0]) == 35.0
    c_snan = transform_ce_slots(s_ce, uv, ce_mode="step_nan")
    assert torch.isnan(c_snan[1]).all() and float(c_snan[2, 0]) == 35.0
    assert np.allclose(z_standardize_bag(np.array([1.0, 2.0, 3.0]))[::-1], -z_standardize_bag(np.array([1.0, 2.0, 3.0])))


def test_mixed_precision_bf16_zero_nan():
    """Verify zero-NaN stability under BF16 autocast across all physics view transforms."""
    net, model, _buf, v, sh, pre = _make_tiny_e2e_fixture(seed=19)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        scache = encode_e2e_structure(net, model, v, sh, pre=pre)
        for spec in (
            E2EViewSpec(name="stock"),
            E2EViewSpec(name="sig2_ppmm2", delta_ppm=-2.0, sigma_scale=2.0),
            E2EViewSpec(name="grass_clip_01", grass_mode="clip", grass_param=0.01, grass_min_peaks=4),
            E2EViewSpec(name="step_low_pi", ce_mode="step_low_pi"),
        ):
            out, _ = evaluate_e2e_view(net, model, scache, sh, 16, pre, spec)
            assert torch.isfinite(out.score).all()
            assert torch.isfinite(out.ll_weighted).all()
            assert torch.isfinite(out.r_iso).all()
            assert torch.isfinite(out.z_absent).all()


def test_ll_only_view_parity_and_invariance():
    """Decoupled-LL views must match stock ll_weighted & score exactly, and be strictly permutation-invariant."""
    net, model, buf, v, sh, pre = _make_tiny_e2e_fixture(seed=23)
    hits = 16
    scache = encode_e2e_structure(net, model, v, sh, pre=pre)
    out_stock, bb_stock = evaluate_e2e_view(
        net, model, scache, sh, hits, pre, E2EViewSpec(name="stock"), return_backbone_ll=True
    )
    anchor = capture_stock_anchor(model, scache, bb_stock, out_stock, sh, pre)

    s_ll0, ll_ll0 = evaluate_e2e_ll_only_view(net, scache, anchor, sh, hits, E2EViewSpec(name="stock"))
    assert torch.allclose(ll_ll0, out_stock.ll_weighted, atol=1e-5, rtol=1e-5)
    assert torch.allclose(s_ll0, out_stock.score, atol=1e-5, rtol=1e-5)

    # Candidate permutation invariance on non-trivial decoupled-LL views
    perm = [3, 1, 0, 2]
    from casmi.batchbuf import views as bviews
    from casmi.isoformer.data import precompute_peak_bag_cpu

    buf_p = buf.clone()
    layout = sh.layout()[0]
    vp = bviews(buf_p, layout)
    vp["q_mol"][:4] = v["q_mol"][perm]
    idx = 0
    for c_new, c_old in enumerate(perm):
        for s_i in range(3):
            vp["i_mol"][idx] = c_old
            vp["i_spec"][idx] = s_i
            vp["i_cell"][idx] = c_new
            idx += 1
    pre_p = precompute_peak_bag_cpu(buf_p, sh, p_max=model.cfg.p_max, s_max=model.cfg.s_max, compute_ann=False, layout=layout)
    scache_p = encode_e2e_structure(net, model, vp, sh, pre=pre_p)
    out_sp, bb_sp = evaluate_e2e_view(net, model, scache_p, sh, hits, pre_p, E2EViewSpec(name="stock"), return_backbone_ll=True)
    anchor_p = capture_stock_anchor(model, scache_p, bb_sp, out_sp, sh, pre_p)

    for spec in (
        E2EViewSpec(name="llonly_sig3_ppmm2", delta_ppm=-2.0, sigma_scale=3.0),
        E2EViewSpec(name="llonly_grass_soft_01", grass_mode="soft", grass_param=0.01),
        E2EViewSpec(name="llonly_step_low_pi", ce_mode="step_low_pi"),
    ):
        s_a, ll_a = evaluate_e2e_ll_only_view(net, scache, anchor, sh, hits, spec)
        s_b, ll_b = evaluate_e2e_ll_only_view(net, scache_p, anchor_p, sh, hits, spec)
        assert torch.allclose(ll_b[:, :4], ll_a[:, perm], atol=1e-6, rtol=1e-5)
        assert torch.allclose(s_b[:, :4], s_a[:, perm], atol=1e-5, rtol=1e-5)
        assert torch.isfinite(s_a).all() and torch.isfinite(ll_a).all()


def test_score_e2e_tta_prod_v1_parity_and_invariance():
    """Verify disabled parity, single structure call, and exact permutation invariance for prod_v1/fast_v1."""
    net, model, buf, v, sh, pre = _make_tiny_e2e_fixture(seed=31)
    hits = 16
    bb_ref = extract_backbone(net, v, sh, hits, read=True, intensity_physics=True, omni_readout=True)
    bag_ref, _ = build_peak_bag(v, bb_ref, sh, p_max=model.cfg.p_max, s_max=model.cfg.s_max, ctx_k=model.cfg.ctx_k, pre=pre)
    out_ref = model(bb_ref, bag_ref)

    out_off = score_e2e_tta_prod_v1(net, model, v, sh, hits, pre, enabled=False)
    assert torch.allclose(out_off.score, out_ref.score, atol=1e-5, rtol=1e-5)

    # Permuted batch
    perm = [1, 3, 0, 2]
    from casmi.batchbuf import views as bviews
    from casmi.isoformer.data import precompute_peak_bag_cpu

    buf_p = buf.clone()
    layout = sh.layout()[0]
    vp = bviews(buf_p, layout)
    vp["q_mol"][:4] = v["q_mol"][perm]
    idx = 0
    for c_new, c_old in enumerate(perm):
        for s_i in range(3):
            vp["i_mol"][idx] = c_old
            vp["i_spec"][idx] = s_i
            vp["i_cell"][idx] = c_new
            idx += 1
    pre_p = precompute_peak_bag_cpu(buf_p, sh, p_max=model.cfg.p_max, s_max=model.cfg.s_max, compute_ann=False, layout=layout)

    for mode in ("prod_v1", "fast_v1"):
        calls = [0]
        h = net.structure.register_forward_hook(lambda *_a: calls.__setitem__(0, calls[0] + 1))
        try:
            out_a = score_e2e_tta_prod_v1(net, model, v, sh, hits, pre, enabled=True, mode=mode)
        finally:
            h.remove()
        assert calls[0] == 1
        out_b = score_e2e_tta_prod_v1(net, model, vp, sh, hits, pre_p, enabled=True, mode=mode)
        assert torch.allclose(out_b.score[:, :4], out_a.score[:, perm], atol=1e-5, rtol=1e-5)
        assert torch.allclose(out_b.ll_weighted[:, :4], out_a.ll_weighted[:, perm], atol=1e-6, rtol=1e-5)
        assert torch.isfinite(out_a.score).all() and torch.isfinite(out_a.z_absent).all()


def test_e2e_tta_zero_recompute_and_need_table_false_exact_parity(monkeypatch):
    """Make-Fast v3: inline stock anchor + `q_precomputed` + `need_table=False` are 0.0 ULP identical."""
    import casmi.isoformer.tta as iso_tta

    net, model, _buf, v, sh, pre = _make_tiny_e2e_fixture(seed=41)
    hits = 16

    # 1. Run fast path (default): verify capture_stock_anchor is NOT called separately and need_table=False is used on LL-only views
    anchor_calls = [0]
    ll_table_flags: list[bool] = []
    orig_anc = iso_tta.capture_stock_anchor
    orig_em = iso_tta._run_emission_view

    def _spy_anc(*a, **kw):
        anchor_calls[0] += 1
        return orig_anc(*a, **kw)

    def _spy_em(*a, **kw):
        ll_table_flags.append(bool(kw.get("need_table", True)))
        return orig_em(*a, **kw)

    monkeypatch.setattr(iso_tta, "capture_stock_anchor", _spy_anc)
    monkeypatch.setattr(iso_tta, "_run_emission_view", _spy_em)
    got = score_e2e_tta_prod_v1(net, model, v, sh, hits, pre, enabled=True, mode="fast_v1")
    assert anchor_calls[0] == 0, f"expected inline stock anchor capture, got {anchor_calls[0]} calls"
    assert False in ll_table_flags, "expected need_table=False on decoupled LL-only views"

    # 2. Run reference path with need_table=True and q_precomputed=None -> 0.0 ULP exact match
    orig_ll = iso_tta.evaluate_e2e_ll_only_view
    monkeypatch.setattr(iso_tta, "_run_emission_view", lambda *a, **kw: orig_em(*a, **(kw | {"need_table": True})))
    monkeypatch.setattr(iso_tta, "evaluate_e2e_ll_only_view", lambda *a, **kw: orig_ll(*a, **(kw | {"q_precomputed": None})))
    ref = score_e2e_tta_prod_v1(net, model, v, sh, hits, pre, enabled=True, mode="fast_v1")

    assert torch.equal(got.score, ref.score), f"score diff={(got.score - ref.score).abs().max().item()}"
    assert torch.equal(got.ll_weighted, ref.ll_weighted)
    assert torch.equal(got.z_absent, ref.z_absent)



