"""Unit tests for Forward-TTA (`casmi.forward.tta`)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from casmi.chem import ELEMENTS
from casmi.data.domains import DOMAIN_INDEX
from casmi.forward.data import ITEMS, N_BOND_CODES, N_PEAK_FEATURES, SPD_MASKED, SPD_SELF
from casmi.forward.model import ForwardConfig, ForwardModel
from casmi.forward.tta import (
    decode_condition,
    encode_trunk,
    evaluate_edges,
    fit_stepped_ce_em_np,
    grass_reweight_peak_w,
    infer_hierarchical_em,
    infer_query_shared_em,
    infer_scan_shared_em,
    marginalize_lse,
    peak_level_superposition,
    score_bag_unified_tta,
    stepped_ce_superposition,
)
from casmi.spectra import MAX_CE_VALUES


def _make_toy_model(*, frag_layers: int = 2, noise_gate: str = "peak") -> ForwardModel:
    torch.manual_seed(42)
    cfg = ForwardConfig(
        d_model=32,
        n_layers=2,
        n_heads=4,
        ffn_mult=2,
        n_adducts=8,
        attn_pool_heads=4,
        d_pair=16,
        frag_layers=frag_layers,
        frag_heads=4,
        frag_cascade=frag_layers > 0,
        noise_gate=noise_gate,
        noise_dim=16,
        noise_layers=1,
        noise_ffn=2,
        library=False,
    )
    model = ForwardModel(cfg).eval()
    # Non-zero film/item/noise weights so CE and domain changes produce distinct logits.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if any(k in name for k in ("film", "local_out", "frag_set", "peak_noise.out")):
                p.normal_(std=0.25)
        model.offset_ppm.normal_(std=1.0)
        model.log_sigma_ppm.copy_(torch.log(torch.tensor([9.0, 11.0, 2.0, 2.0, 4.0, 4.0, 4.0, 4.0])))
    return model


def _make_toy_batch(ce_rows: list[list[float]], *, device: str = "cpu") -> dict[str, torch.Tensor]:
    """Build a valid BatchShape-compatible synthetic batch with 2 molecules and S spectra (last is dummy)."""
    # 1 token row of length L=12:
    # mol 0: tok 0 (global), toks 1..4 (4 atoms); mol 1: tok 5 (global), toks 6..8 (3 atoms); toks 9..11 pad
    rows, L = 1, 12
    T = rows * L
    tok_feat = torch.zeros((T, 9), dtype=torch.int64, device=device)
    tok_feat[1:5, 0] = torch.tensor([0, 0, 1, 2], device=device)  # C, C, N, O
    tok_feat[6:9, 0] = torch.tensor([0, 0, 2], device=device)
    tok_kind = torch.tensor([1, 2, 2, 2, 2, 1, 2, 2, 2, 0, 0, 0], dtype=torch.int64, device=device)
    tok_mol = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0], dtype=torch.int64, device=device)
    pair_code = torch.full((rows, L, L), SPD_MASKED * N_BOND_CODES + 4, dtype=torch.int64, device=device)
    for i in range(L):
        pair_code[0, i, i] = SPD_SELF * N_BOND_CODES + 4
    for a, b in ((0, 5), (5, 9)):
        for i in range(a, b):
            for j in range(a, b):
                if i != j:
                    pair_code[0, i, j] = 1 * N_BOND_CODES + 0
    mol_tok = torch.tensor([0, 5], dtype=torch.int64, device=device)
    mol_atoms = torch.tensor([4, 3], dtype=torch.int64, device=device)

    # 1 chunk of 8 fragment slots: mol 0 gets slots 0..3, mol 1 gets slots 4..5, pad 6..7
    chunk_row = torch.tensor([0], dtype=torch.int64, device=device)
    frag_lo = torch.tensor([0b1111, 0b0011, 0b1100, 0b0110, 0b111, 0b011, 0, 0], dtype=torch.int64, device=device)
    frag_hi = torch.zeros_like(frag_lo)
    frag_base = torch.tensor([1, 1, 1, 1, 6, 6, 1, 1], dtype=torch.int64, device=device)
    frag_mol = torch.tensor([0, 0, 0, 0, 1, 1, 0, 0], dtype=torch.int64, device=device)
    frag_cuts = torch.tensor([0, 1, 1, 2, 0, 1, 0, 0], dtype=torch.int64, device=device)
    frag_cut_bonds = torch.tensor(
        [[-1, -1, -1], [0, -1, -1], [0, -1, -1], [0, 1, -1], [-1, -1, -1], [2, -1, -1], [-1, -1, -1], [-1, -1, -1]],
        dtype=torch.int64,
        device=device,
    )
    frag_formula = torch.tensor([0, 1, 2, 2, 3, 4, 0, 0], dtype=torch.int64, device=device)
    bond_tok = torch.tensor([[1, 2], [2, 3], [6, 7]], dtype=torch.int64, device=device)
    bond_u = torch.tensor([0, 1, 0], dtype=torch.int64, device=device)
    bond_feat = torch.zeros((3, 3), dtype=torch.int64, device=device)
    formula_vec = torch.zeros((5, len(ELEMENTS)), dtype=torch.int64, device=device)
    formula_vec[:, 0] = torch.tensor([4, 2, 2, 3, 2], device=device)  # C

    n_real = len(ce_rows)
    S = n_real + 1  # last spectrum is dummy padding
    spec_mol = torch.tensor([i % 2 for i in range(n_real)] + [0], dtype=torch.int64, device=device)
    spec_valid = torch.tensor([True] * n_real + [False], dtype=torch.bool, device=device)
    adduct_id = torch.tensor([1] * n_real + [0], dtype=torch.int64, device=device)
    lib_id = torch.zeros(S, dtype=torch.int64, device=device)
    domain_id = torch.tensor([DOMAIN_INDEX["timstof"]] * n_real + [0], dtype=torch.int64, device=device)
    mode = torch.tensor([1] * n_real + [0], dtype=torch.int64, device=device)
    ce = torch.full((S, MAX_CE_VALUES), math.nan, dtype=torch.float32, device=device)
    for s, vals in enumerate(ce_rows):
        for j, v in enumerate(vals):
            ce[s, j] = v
    precursor_mz = torch.tensor([250.1] * n_real + [0.0], dtype=torch.float32, device=device)
    log_range = torch.log(precursor_mz + 2.0)

    # Item rows: 3 rows per mol 0 spectrum, 2 rows per mol 1 spectrum, + 1 dummy row
    row_spec_list, pair_frag_list, pair_row_list = [], [], []
    row_idx = 0
    for s in range(n_real):
        m = int(spec_mol[s])
        if m == 0:
            for frags in ([0], [1], [2, 3]):
                row_spec_list.append(s)
                for f in frags:
                    pair_frag_list.append(f)
                    pair_row_list.append(row_idx)
                row_idx += 1
        else:
            for frags in ([4], [5]):
                row_spec_list.append(s)
                for f in frags:
                    pair_frag_list.append(f)
                    pair_row_list.append(row_idx)
                row_idx += 1
    row_spec_list.append(S - 1)  # dummy row
    R = len(row_spec_list)
    row_spec = torch.tensor(row_spec_list, dtype=torch.int64, device=device)
    pair_frag = torch.tensor(pair_frag_list, dtype=torch.int64, device=device)
    pair_row = torch.tensor(pair_row_list, dtype=torch.int64, device=device)
    item_valid = torch.full((R,), (1 << 12) - 1, dtype=torch.int64, device=device)
    item_valid[-1] = 1

    # 4 peaks per real spectrum (peak 3 has ZERO matched edges to test -inf safety!) + 1 dummy peak
    peak_spec_list, peak_w_list, e_peak_list, e_item_list, e_dmz_list, e_mz_list = [], [], [], [], [], []
    p_idx = 0
    row_starts = [row_spec_list.index(s) for s in range(n_real)]
    for s in range(n_real):
        weights = [0.55, 0.30, 0.10, 0.05]  # includes <1% relative intensity peak (0.05/0.55)^2 = 0.0083 < 0.01
        for k, pw in enumerate(weights):
            peak_spec_list.append(s)
            peak_w_list.append(pw)
            if k < 3:  # k==3 intentionally unmatched (u = -inf)
                r = row_starts[s] + (k % (3 if int(spec_mol[s]) == 0 else 2))
                e_peak_list.append(p_idx)
                e_item_list.append(r * ITEMS + k)
                e_dmz_list.append(0.0005 * (k - 1))
                e_mz_list.append(100.0 + 40.0 * k)
            p_idx += 1
    peak_spec_list.append(S - 1)
    peak_w_list.append(0.0)
    Q = len(peak_spec_list)
    torch.manual_seed(7)
    peak_feat = torch.randn((Q, N_PEAK_FEATURES), dtype=torch.float32, device=device)

    return {
        "tok_feat": tok_feat,
        "tok_kind": tok_kind,
        "tok_mol": tok_mol,
        "pair_code": pair_code,
        "mol_tok": mol_tok,
        "mol_atoms": mol_atoms,
        "chunk_row": chunk_row,
        "frag_lo": frag_lo,
        "frag_hi": frag_hi,
        "frag_base": frag_base,
        "frag_mol": frag_mol,
        "frag_cuts": frag_cuts,
        "frag_cut_bonds": frag_cut_bonds,
        "frag_formula": frag_formula,
        "bond_tok": bond_tok,
        "bond_u": bond_u,
        "bond_feat": bond_feat,
        "formula_vec": formula_vec,
        "spec_mol": spec_mol,
        "spec_valid": spec_valid,
        "adduct_id": adduct_id,
        "lib_id": lib_id,
        "domain_id": domain_id,
        "mode": mode,
        "ce": ce,
        "precursor_mz": precursor_mz,
        "log_range": log_range,
        "row_spec": row_spec,
        "pair_frag": pair_frag,
        "pair_row": pair_row,
        "item_valid": item_valid,
        "peak_spec": torch.tensor(peak_spec_list, dtype=torch.int64, device=device),
        "peak_w": torch.tensor(peak_w_list, dtype=torch.float32, device=device),
        "peak_feat": peak_feat,
        "e_peak": torch.tensor(e_peak_list, dtype=torch.int64, device=device),
        "e_item": torch.tensor(e_item_list, dtype=torch.int64, device=device),
        "e_dmz": torch.tensor(e_dmz_list, dtype=torch.float32, device=device),
        "e_mz": torch.tensor(e_mz_list, dtype=torch.float32, device=device),
    }


def test_trunk_reuse_and_exact_stock_parity():
    model = _make_toy_model(frag_layers=2, noise_gate="peak")
    batch = _make_toy_batch([[20.0], [20.0, 40.0, 60.0], [math.nan]])

    ref = model(batch)

    calls = {"mol": 0, "cascade": 0}
    h1 = model.mol.register_forward_hook(lambda *_: calls.__setitem__("mol", calls["mol"] + 1))
    h2 = model.frag_set[0].register_forward_hook(lambda *_: calls.__setitem__("cascade", calls["cascade"] + 1))
    try:
        trunk = encode_trunk(model, batch)
        stock = decode_condition(model, trunk, batch, return_peak_signal=True, return_peak_ll=True)
        # Evaluate 6 additional (domain, ce) grid points reusing the exact same trunk.
        for dom_name in ("timstof", "qtof", "orbitrap"):
            dom = torch.full_like(batch["domain_id"], DOMAIN_INDEX[dom_name])
            for e in (15.0, 45.0):
                ce_e = torch.full_like(batch["ce"], math.nan)
                ce_e[:, 0] = e
                out = decode_condition(model, trunk, batch, cond_domain_id=dom, ce=ce_e)
                assert torch.isfinite(out["spec_ll"][:3]).all()
    finally:
        h1.remove()
        h2.remove()

    assert calls["mol"] == 1, f"MoleculeEncoder ran {calls['mol']} times instead of 1"
    assert calls["cascade"] == 1, f"FragmentCascadeBlock ran {calls['cascade']} times instead of 1"
    torch.testing.assert_close(stock["spec_ll"], ref["spec_ll"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(stock["explained"], ref["explained"], atol=1e-5, rtol=1e-5)
    # Check delta_ppm reuse on cached edges changes likelihood without NaNs.
    shifted = evaluate_edges(
        model,
        trunk,
        batch,
        decode_condition(model, trunk, batch, return_row_logits=True)["row_logits"],
        stock["noise_gate"],
        delta_ppm=5.0,
    )
    assert torch.isfinite(shifted["spec_ll"][:3]).all()
    assert not torch.allclose(shifted["spec_ll"][:3], stock["spec_ll"][:3])


@pytest.mark.parametrize("mix_mode", ["signal", "full"])
def test_stepped_ce_reduces_identically_when_m_equals_1(mix_mode: str):
    model = _make_toy_model(frag_layers=2, noise_gate="peak")
    batch_single = _make_toy_batch([[40.0], [20.0], [math.nan]])
    trunk = encode_trunk(model, batch_single)
    ref = decode_condition(model, trunk, batch_single, return_peak_ll=True)
    step = stepped_ce_superposition(model, trunk, batch_single, mix_mode=mix_mode, include_stock=False)
    torch.testing.assert_close(step["spec_ll"], ref["spec_ll"], atol=1e-5, rtol=1e-5)

    # Also test a mixed batch containing BOTH single-CE (s=0) and stepped-CE (s=1,2):
    # single-CE row s=0 must still match stock identically!
    batch_mixed = _make_toy_batch([[40.0], [20.0, 40.0, 60.0], [10.0, 30.0]])
    trunk_m = encode_trunk(model, batch_mixed)
    ref_m = decode_condition(model, trunk_m, batch_mixed)
    step_m = stepped_ce_superposition(model, trunk_m, batch_mixed, mix_mode=mix_mode, include_stock=False)
    torch.testing.assert_close(step_m["spec_ll"][0], ref_m["spec_ll"][0], atol=1e-5, rtol=1e-5)
    assert torch.isfinite(step_m["spec_ll"][:3]).all()
    # Stepped-CE rows should differ from stock collapsed-mean prediction.
    assert not torch.allclose(step_m["spec_ll"][1:3], ref_m["spec_ll"][1:3])

    # Direct peak_level_superposition with M=1 must match exact single-component likelihood.
    out_sig = decode_condition(model, trunk, batch_single, return_peak_signal=True, return_peak_ll=True)
    w1 = torch.ones((1, batch_single["spec_valid"].shape[0]))
    spec_ll_1, _ = peak_level_superposition(
        out_sig["peak_signal"][None],
        out_sig["noise_gate"][None],
        batch_single["log_range"],
        batch_single["peak_spec"],
        batch_single["peak_w"],
        batch_single["spec_valid"],
        w1,
        per_peak=True,
        mix_mode=mix_mode,
    )
    torch.testing.assert_close(spec_ll_1, ref["spec_ll"], atol=1e-5, rtol=1e-5)


def test_exact_candidate_permutation_invariance():
    rng = np.random.default_rng(123)
    K, S, D, C, P = 32, 5, 3, 6, 15
    perm = rng.permutation(K)

    # 1. Per-scan shared EM (both expected & lse score modes)
    L_flat = rng.normal(loc=-4.0, scale=1.2, size=(K, S, D * C))
    valid_flat = np.ones((S, D * C), dtype=bool)
    valid_flat[0, -2:] = False
    for mode in ("expected", "lse"):
        sc1, pi1 = infer_scan_shared_em(L_flat, valid=valid_flat, beta=2.0, prior_alpha=0.3, n_iters=4, score_mode=mode)
        sc2, pi2 = infer_scan_shared_em(
            L_flat[perm], valid=valid_flat, beta=2.0, prior_alpha=0.3, n_iters=4, score_mode=mode
        )
        np.testing.assert_allclose(pi1, pi2, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(sc1[perm], sc2, atol=1e-12, rtol=1e-12)

    # 2. Query-shared EM (domain or delta_ppm pooled across all scans)
    sc_q1, pi_q1 = infer_query_shared_em(L_flat, beta=1.5, prior_alpha=0.5, n_iters=3)
    sc_q2, pi_q2 = infer_query_shared_em(L_flat[perm], beta=1.5, prior_alpha=0.5, n_iters=3)
    np.testing.assert_allclose(pi_q1, pi_q2, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(sc_q1[perm], sc_q2, atol=1e-12, rtol=1e-12)

    # 3. Hierarchical EM (query-shared domain alpha_q + per-scan energy pi_s)
    L_4d = L_flat.reshape(K, S, D, C)
    valid_sc = np.ones((S, C), dtype=bool)
    valid_sc[1, -1] = False
    for mode in ("expected", "lse"):
        h1, a1, p1 = infer_hierarchical_em(
            L_4d, valid_sc=valid_sc, beta_d=1.5, beta_c=2.0, cand_temp=1.0, n_iters=4, score_mode=mode
        )
        h2, a2, p2 = infer_hierarchical_em(
            L_4d[perm], valid_sc=valid_sc, beta_d=1.5, beta_c=2.0, cand_temp=1.0, n_iters=4, score_mode=mode
        )
        np.testing.assert_allclose(a1, a2, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(p1, p2, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(h1[perm], h2, atol=1e-12, rtol=1e-12)

    # 4. Stepped-CE peak-level EM (M=3 and M=1 reduction)
    peak_ld = rng.normal(loc=-5.0, scale=1.5, size=(K, 3, P))
    pw = rng.uniform(0.1, 1.0, size=P)
    pw /= pw.sum()
    w1, cl1 = fit_stepped_ce_em_np(peak_ld, pw, n_iters=3, cand_temp=1.5, prior_alpha=0.5)
    w2, cl2 = fit_stepped_ce_em_np(peak_ld[perm], pw, n_iters=3, cand_temp=1.5, prior_alpha=0.5)
    np.testing.assert_allclose(w1, w2, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(cl1[perm], cl2, atol=1e-12, rtol=1e-12)
    w_single, cl_single = fit_stepped_ce_em_np(peak_ld[:, :1, :], pw)
    np.testing.assert_allclose(w_single, [1.0], atol=1e-12)
    np.testing.assert_allclose(cl_single, np.sum(peak_ld[:, 0, :] * pw[None, :], axis=1), atol=1e-12)

    # 5. LSE marginalization permutation invariance
    m1 = marginalize_lse(L_flat, valid=valid_flat, beta=2.0)
    m2 = marginalize_lse(L_flat[perm], valid=valid_flat, beta=2.0)
    np.testing.assert_allclose(m1[perm], m2, atol=1e-12, rtol=1e-12)

    # 6. Unified Forward-TTA policy permutation invariance across all 3 instrument families
    L_step = rng.normal(loc=-4.0, scale=1.0, size=(K, S, 3))
    L_ppm = rng.normal(loc=-4.0, scale=1.0, size=(K, S, 9))
    stock_ks = rng.normal(loc=-4.0, scale=1.0, size=(K, S))
    grass_ks = rng.normal(loc=-4.0, scale=1.0, size=(K, S))
    n_ce_s = np.array([0, 1, 3, 0, 1])
    for dom_val in (0, 1, 2):
        tta_d_s = np.full(S, dom_val, dtype=np.int64)
        for mode in ("full", "fast"):
            u1, st1 = score_bag_unified_tta(
                L_4d, L_step, L_ppm, stock_ks, grass_ks, n_ce_s, tta_d_s, mode=mode
            )
            u2, st2 = score_bag_unified_tta(
                L_4d[perm], L_step[perm], L_ppm[perm], stock_ks[perm], grass_ks[perm], n_ce_s, tta_d_s, mode=mode
            )
            np.testing.assert_allclose(st1["alpha_q"], st2["alpha_q"], atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(st1["pi_s"], st2["pi_s"], atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(u1[perm], u2, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("amp_dtype", [torch.bfloat16, torch.float16])
def test_low_precision_numerical_safety(amp_dtype: torch.dtype):
    """Verify BF16 and FP16 autocast produce finite outputs (zero NaNs) incl. unmatched peaks and NaN CE."""
    model = _make_toy_model(frag_layers=2, noise_gate="peak")
    batch = _make_toy_batch([[20.0, 40.0, 60.0], [math.nan], [35.0]])

    # CPU autocast supports bfloat16; test float16 by casting model weights or running on CPU/CUDA appropriately.
    if amp_dtype == torch.bfloat16:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            trunk = encode_trunk(model, batch)
            out = stepped_ce_superposition(model, trunk, batch, mix_mode="signal")
            out_full = stepped_ce_superposition(model, trunk, batch, mix_mode="full")
    else:
        # Simulate FP16 trunk activations fed into FP32 head/likelihood (as on T4 FP16 autocast).
        trunk = encode_trunk(model, batch)
        trunk.pair_x = trunk.pair_x.to(torch.float16)
        with torch.autocast("cpu", enabled=False):
            # Cast pair_x back through FP16 rounding boundary and verify decode + superposition stay finite.
            trunk.pair_x = trunk.pair_x.float()
            out = stepped_ce_superposition(model, trunk, batch, mix_mode="signal")
            out_full = stepped_ce_superposition(model, trunk, batch, mix_mode="full")

    assert torch.isfinite(out["spec_ll"][:3]).all()
    assert torch.isfinite(out["peak_ll"]).all()
    assert torch.isfinite(out_full["spec_ll"][:3]).all()
    assert torch.isfinite(out_full["peak_ll"]).all()


def test_grass_reweight_peak_w():
    batch = _make_toy_batch([[20.0], [40.0]])
    S = batch["spec_valid"].shape[0]
    w_orig = batch["peak_w"]
    ps = batch["peak_spec"]

    w_clip = grass_reweight_peak_w(w_orig, ps, S, mode="clip", threshold=0.01)
    # Peak 3 of each real spectrum has (0.05 / 0.55)^2 = 0.00826 < 0.01 -> clipped to 0!
    assert w_clip[3].item() == 0.0 and w_clip[7].item() == 0.0
    for s in (0, 1):
        assert math.isclose(float(w_clip[ps == s].sum()), 1.0, abs_tol=1e-6)

    for mode, kw in (("soft", {"threshold": 0.01}), ("power", {"power": 0.75})):
        w_new = grass_reweight_peak_w(w_orig, ps, S, mode=mode, **kw)
        assert torch.isfinite(w_new).all() and (w_new >= 0).all()
        for s in (0, 1):
            assert math.isclose(float(w_new[ps == s].sum()), 1.0, abs_tol=1e-6)
