"""Unit tests for shared-molecule TreeCross-TTA (`casmi.treecross.tta`).

Verifies:
1. Exact stock parity vs `TreeCrossFormer.forward(batch, return_h=True)`.
2. Exact single-pass `model.mol` reuse across multiple physics views.
3. Exact candidate-permutation invariance (`atol <= 1e-6`) across views and dead-scan veto.
4. Zero-NaN safety in FP32 and BF16 across grass, CE, stepped-CE, and dead-scan inputs.
"""

from __future__ import annotations

import math

import torch

from casmi.inverse.annotate import A_MATCHED
from casmi.treecross.model import TreeCrossConfig, TreeCrossFormer
from casmi.treecross.tta import (
    TreeCrossViewSpec,
    compute_treecross_dead_scan_mask,
    encode_treecross_molecules,
    evaluate_treecross_view,
    score_treecross_tta_prod_v1,
)
from test_treecross import _synthetic_batch


def _make_tiny_tc(seed: int = 0):
    torch.manual_seed(seed)
    cfg = TreeCrossConfig(
        d_spec=32,
        spec_layers=1,
        spec_heads=4,
        spec_ffn_mult=2,
        n_fourier=16,
        n_adducts=8,
        p_max=16,
        s_max=2,
        d_mol=32,
        mol_layers=1,
        mol_heads=4,
        mol_ffn_mult=2,
        mol_hidden=64,
        d_embed=32,
        a_max=10,
        use_fp_seed=True,
        fp_bit_dropout=0.0,
        d_cross=32,
        cross_layers=1,
        cross_heads=4,
        cross_ffn_mult=2,
        use_tree_bias=False,
        use_mist_bias=True,
        use_atom_update=True,
        use_comparative=False,
        use_cleaved_bond=True,
        use_intensity_budget=True,
        use_yield_head=True,
        use_ssmax=True,
        use_p2a_hit_bias=True,
        dropout=0.0,
    )
    model = TreeCrossFormer(cfg).eval()
    batch = _synthetic_batch(u_groups=1, k_mem=2, cands=4, p_max=16, s_max=2, a_max=10, seed=seed)
    # Give bag 0 a CE=NaN scan 0 and stepped-CE [20, 40, 60] scan 1, with grass peaks
    batch["s_ce"][0, 0, :] = math.nan
    batch["s_ce"][0, 1, :] = math.nan
    batch["s_ce"][0, 1, :3] = torch.tensor([20.0, 40.0, 60.0])
    for p in range(16):
        si = int(batch["scan_idx"][0, p].item())
        batch["ce"][0, p, :] = batch["s_ce"][0, si, :]
    # Put low-intensity grass peaks in positions 4..7 of scan 0
    batch["w"][0, 0] = 0.5
    batch["w"][0, 1] = 0.4
    batch["w"][0, 2:8] = 0.01
    return model, batch


def test_treecross_stock_parity_and_single_mol_reuse():
    """Stock view must match `model(batch, return_h=True)` and call `model.mol` exactly once."""
    model, batch = _make_tiny_tc(seed=3)
    ref = model(batch, return_h=True)

    mol_calls = [0]
    h = model.mol.register_forward_hook(lambda *_a: mol_calls.__setitem__(0, mol_calls[0] + 1))
    try:
        mcache = encode_treecross_molecules(model, batch)
        sc0, bi0, h0 = evaluate_treecross_view(model, mcache, batch, TreeCrossViewSpec(name="stock"), return_h=True)
        assert torch.allclose(sc0, ref.score, atol=1e-6)
        assert torch.allclose(h0, ref.h_base, atol=1e-6)

        for spec in (
            TreeCrossViewSpec(name="grass_soft_01", grass_mode="soft", grass_param=0.01),
            TreeCrossViewSpec(name="grass_clip_01", grass_mode="clip", grass_param=0.01, grass_min_peaks=4),
            TreeCrossViewSpec(name="ce_30", ce_mode="fill_nan", ce_value=30.0),
            TreeCrossViewSpec(name="step_e0", ce_mode="step_idx", ce_value=0.0),
            TreeCrossViewSpec(name="step_nan", ce_mode="step_nan"),
            TreeCrossViewSpec(name="veto_dead", veto_dead_scans=True),
        ):
            sc, bi, hb = evaluate_treecross_view(model, mcache, batch, spec, return_h=True)
            assert torch.isfinite(sc).all(), f"non-finite score on {spec.name}"
            assert torch.isfinite(bi).all(), f"non-finite bi on {spec.name}"
            assert hb is not None and torch.isfinite(hb).all()
    finally:
        h.remove()

    assert mol_calls[0] == 1, f"expected model.mol called once, got {mol_calls[0]}"


def test_treecross_candidate_permutation_invariance_and_dead_veto():
    """Permuting candidates must give exact permuted scores (atol <= 1e-6) and identical dead-scan masks."""
    model, batch = _make_tiny_tc(seed=5)
    # Make scan 1 dead (no frag hits, no ann matches) on bag 0 while scan 0 has hits
    s1_mask = batch["scan_idx"][0] == 1
    batch["frag_code"][0, :, s1_mask] = 0
    batch["ann"][0, s1_mask, A_MATCHED] = 0
    batch["frag_code"][0, 1, ~s1_mask] = 1  # candidate 1 explains scan 0

    keep = compute_treecross_dead_scan_mask(batch, min_expl=0.10, good_thresh=0.25)
    assert keep[0].tolist() == [True, False]

    perm = [3, 1, 0, 2]
    bp = dict(batch)
    bp["cand_mol"] = batch["cand_mol"][:, perm]
    bp["cand_valid"] = batch["cand_valid"][:, perm]
    bp["frag_code"] = batch["frag_code"][:, perm, :]
    bp["frag_stat"] = batch["frag_stat"][:, perm, :, :]
    bp["frag_atoms"] = batch["frag_atoms"][:, perm, :, :]

    keep_p = compute_treecross_dead_scan_mask(bp, min_expl=0.10, good_thresh=0.25)
    assert torch.equal(keep, keep_p)

    mc1 = encode_treecross_molecules(model, batch)
    mc2 = encode_treecross_molecules(model, bp)
    for spec in (
        TreeCrossViewSpec(name="stock"),
        TreeCrossViewSpec(name="grass_clip_01", grass_mode="clip", grass_param=0.01, grass_min_peaks=4),
        TreeCrossViewSpec(name="ce_30", ce_mode="fill_nan", ce_value=30.0),
        TreeCrossViewSpec(name="veto_dead", veto_dead_scans=True),
    ):
        s1, _, _ = evaluate_treecross_view(model, mc1, batch, spec)
        s2, _, _ = evaluate_treecross_view(model, mc2, bp, spec)
        assert torch.allclose(s1[:, perm], s2, atol=1e-6), f"perm mismatch on {spec.name}"


def test_treecross_tta_bf16_zero_nan():
    """Verify zero-NaN stability under BF16 autocast."""
    model, batch = _make_tiny_tc(seed=13)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        mc = encode_treecross_molecules(model, batch)
        for spec in (
            TreeCrossViewSpec(name="stock"),
            TreeCrossViewSpec(name="grass_clip_01", grass_mode="clip", grass_param=0.01, grass_min_peaks=4),
            TreeCrossViewSpec(name="veto_dead", veto_dead_scans=True),
        ):
            sc, bi, hb = evaluate_treecross_view(model, mc, batch, spec, return_h=True)
            assert torch.isfinite(sc).all() and torch.isfinite(bi).all() and torch.isfinite(hb).all()


def test_score_treecross_tta_prod_v1_parity_and_invariance():
    """Verify disabled parity, single model.mol call, and exact permutation invariance for prod_v1."""
    model, batch = _make_tiny_tc(seed=17)
    ref = model(batch, return_h=True)
    sc_off, _, h_off = score_treecross_tta_prod_v1(model, batch, enabled=False, return_per_view_h=True)
    assert torch.allclose(sc_off, ref.score, atol=1e-6)
    assert h_off is not None and len(h_off) == 1 and torch.allclose(h_off[0][1], ref.h_base, atol=1e-6)

    calls = [0]
    h = model.mol.register_forward_hook(lambda *_a: calls.__setitem__(0, calls[0] + 1))
    try:
        sc_a, bi_a, h_a = score_treecross_tta_prod_v1(model, batch, enabled=True, return_per_view_h=True)
    finally:
        h.remove()
    assert calls[0] == 1 and h_a is not None and len(h_a) == 3

    perm = [2, 0, 3, 1]
    bp = dict(batch)
    bp["cand_mol"] = batch["cand_mol"][:, perm]
    bp["cand_valid"] = batch["cand_valid"][:, perm]
    bp["frag_code"] = batch["frag_code"][:, perm, :]
    bp["frag_stat"] = batch["frag_stat"][:, perm, :, :]
    bp["frag_atoms"] = batch["frag_atoms"][:, perm, :, :]
    sc_b, bi_b, _ = score_treecross_tta_prod_v1(model, bp, enabled=True)
    assert torch.allclose(sc_a[:, perm], sc_b, atol=1e-6)
    assert torch.allclose(bi_a[:, perm], bi_b, atol=1e-6)
    assert torch.isfinite(sc_a).all() and torch.isfinite(bi_a).all()

