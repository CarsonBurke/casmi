"""Focused unit tests for TreeCross-v8-phys (comparative + domain-free measurement physics)."""

from dataclasses import replace

import torch
from test_treecross import _synthetic_batch, _tiny_cfg

from casmi.inverse.annotate import A_MATCHED
from casmi.treecross.losses import compute_treecross_loss
from casmi.treecross.model import (
    TreeCrossConfig,
    TreeCrossFormer,
    _apply_dead_scan_veto,
    _apply_soft_grass_and_energy,
    load_warm_start,
)


def _v8_phys_cfg(**overrides) -> TreeCrossConfig:
    base = replace(
        _tiny_cfg(),
        spec_layers=1,
        mol_layers=1,
        p_max=12,
        s_max=4,
        use_tree_bias=False,
        use_yield_head=True,
        use_ssmax=True,
        use_p2a_hit_bias=True,
        use_comparative=True,
        use_peak_comp=True,
        comp_same_formula_only=True,
        use_stepped_flag=True,
        grass_tau=0.01,
        use_dead_scan_veto=True,
    )
    return replace(base, **overrides)


def _batch(cands: int = 4, p_max: int = 12) -> dict[str, torch.Tensor]:
    batch = _synthetic_batch(cands=cands, p_max=p_max)
    for key in ("frag_code", "frag_stat", "frag_atoms"):
        batch[f"perm_{key}"] = batch[key][:2].clone()
    return batch


def _slots(batch: dict[str, torch.Tensor], slots) -> dict[str, torch.Tensor]:
    keys = (
        "cand_mol", "cand_valid", "cand_hash", "frag_code", "frag_stat", "frag_atoms",
        "perm_frag_code", "perm_frag_stat", "perm_frag_atoms",
    )
    return {**batch, **{k: batch[k][:, slots] for k in keys}}


def test_zero_domain_or_library_params_and_no_pc_sids():
    model = TreeCrossFormer(_v8_phys_cfg(use_library_rag=False))
    forbidden = ("domain", "instrument", "library", "lib_readout", "pc_sid", "source_emb")
    bad = [name for name, _ in model.named_parameters() if any(tok in name.lower() for tok in forbidden)]
    assert bad == [], f"Found forbidden domain/library/pc_sid params: {bad}"
    assert model.lib_readout is None


def test_warm_start_from_v8_comp_is_bit_exact_with_stepped_adapters():
    torch.manual_seed(42)
    base_cfg = _v8_phys_cfg(use_stepped_flag=False, grass_tau=0.0, use_dead_scan_veto=False)
    v8_comp = TreeCrossFormer(base_cfg).eval()
    v8_phys = TreeCrossFormer(replace(base_cfg, use_stepped_flag=True)).eval()
    load_warm_start(v8_phys, v8_comp.state_dict())
    batch = _batch()
    formula = torch.tensor([[1, 1, 2, 2]]).expand(4, -1)
    with torch.no_grad():
        old = v8_comp(batch, cand_formula_id=formula, compute_perm=True)
        new = v8_phys(batch, cand_formula_id=formula, compute_perm=True)
    assert torch.equal(old.score, new.score)
    assert torch.equal(old.score_perm, new.score_perm)


def test_comparative_permutation_equivariance_decoy_isolation_and_gradients():
    torch.manual_seed(77)
    cfg = _v8_phys_cfg(dropout=0.0)
    model = TreeCrossFormer(cfg).eval()
    with torch.no_grad():
        model.peak_comp.proj[-1].weight.normal_(std=0.05)
        model.layers[1].cand.out.weight.normal_(std=0.05)
        model.post_cand.out.weight.normal_(std=0.05)
        model.spec.stepped_cond.weight.normal_(std=0.05)
        model.spec.scan_stepped_bias[-1].weight.normal_(std=0.05)
        model.peak_coord_stepped.weight.normal_(std=0.05)

    batch = _batch(cands=6, p_max=12)
    formula = torch.tensor([[1, 1, 2, 2, 3, 3]]).expand(4, -1)
    with torch.no_grad():
        ext = model(batch, cand_formula_id=formula, compute_perm=True)
        narrow = model(_slots(batch, slice(4)), cand_formula_id=formula[:, :4], compute_perm=True)
        assert torch.allclose(narrow.score, ext.score[:, :4], atol=1e-6)
        assert torch.allclose(narrow.score_perm, ext.score_perm[:, :4], atol=1e-6)

        order = torch.tensor([5, 1, 3, 0, 4, 2])
        shuf = model(_slots(batch, order), cand_formula_id=formula[:, order], compute_perm=True)
        torch.testing.assert_close(shuf.score, ext.score[:, order], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(shuf.score_perm, ext.score_perm[:, order], atol=1e-6, rtol=1e-5)

    # Gradient sanity across all new stepped + comparative params
    model.train()
    batch_g = _batch(cands=4, p_max=12)
    batch_g["ce"][:, :, 0] = 20.0
    batch_g["ce"][:, :, 1] = 40.0
    batch_g["s_ce"][:, :, 0] = 20.0
    batch_g["s_ce"][:, :, 1] = 40.0
    out = model(batch_g, cand_formula_id=formula[:, :4], compute_perm=True, compute_aux=True)
    losses = compute_treecross_loss(out, batch_g, u_groups=2, k_mem=2, perm_scale_norm=True)
    losses.total.backward()
    for name in (
        "spec.stepped_cond.weight",
        "spec.scan_stepped_bias.2.weight",
        "peak_coord_stepped.weight",
        "post_cand.out.weight",
    ):
        p = dict(model.named_parameters())[name]
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def test_stepped_flag_distinguishes_stepped_vs_single_same_mean():
    torch.manual_seed(11)
    model = TreeCrossFormer(_v8_phys_cfg(grass_tau=0.0, use_dead_scan_veto=False)).eval()
    with torch.no_grad():
        model.spec.stepped_cond.weight.fill_(0.25)
        model.spec.scan_stepped_bias[-1].weight.fill_(0.25)
        model.spec.scan_stepped_bias[-1].bias.fill_(0.10)

    b_single = _batch(cands=4, p_max=12)
    b_single["ce"].fill_(float("nan"))
    b_single["s_ce"].fill_(float("nan"))
    b_single["ce"][:, :, 0] = 40.0
    b_single["s_ce"][:, :, 0] = 40.0

    b_stepped = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in b_single.items()}
    b_stepped["ce"][:, :, 0] = 20.0
    b_stepped["ce"][:, :, 1] = 40.0
    b_stepped["ce"][:, :, 2] = 60.0
    b_stepped["s_ce"][:, :, 0] = 20.0
    b_stepped["s_ce"][:, :, 1] = 40.0
    b_stepped["s_ce"][:, :, 2] = 60.0

    with torch.no_grad():
        sb_single = model.spec._scan_bias(b_single["s_valid"], b_single["s_add"], b_single["s_pol"], b_single["s_ce"])
        sb_step = model.spec._scan_bias(b_stepped["s_valid"], b_stepped["s_add"], b_stepped["s_pol"], b_stepped["s_ce"])
        assert not torch.allclose(sb_single, sb_step)
        o1 = model(b_single)
        o2 = model(b_stepped)
        assert not torch.allclose(o1.score, o2.score)


def test_soft_grass_downweights_sub_1pct_peaks_and_renormalizes():
    # Scan 0: base peak w=0.9 (rel_i=1.0), grass peak w=0.02846 (rel_i=0.001)
    w_raw = torch.tensor([[0.9, 0.02846, 0.07154, 0.0]], dtype=torch.float32)
    mz = torch.tensor([[200.0, 150.0, 100.0, 0.0]], dtype=torch.float64)
    pmz = torch.tensor([[300.0, 300.0, 300.0, 300.0]], dtype=torch.float32)
    pv = torch.tensor([[True, True, True, False]])
    si = torch.tensor([[0, 0, 0, 0]])
    sv = torch.tensor([[True, False]])

    w_out, se_out = _apply_soft_grass_and_energy(mz, pmz, w_raw, pv, si, sv, grass_tau=0.01)
    assert torch.isclose(w_out[0, :3].sum(), torch.tensor(1.0), atol=1e-5)
    assert w_out[0, 3] == 0.0
    # Grass peak (rel_i=0.001) should lose ~10x its relative weight vs base peak
    ratio_before = w_raw[0, 1] / w_raw[0, 0]
    ratio_after = w_out[0, 1] / w_out[0, 0]
    assert ratio_after < 0.15 * ratio_before
    assert torch.isfinite(se_out).all() and (se_out[0, 1] == 0).all()


def test_dead_scan_veto_masks_ringing_scan_and_never_empties_bag():
    # Bag 0: scan 0 is clean (100% matched), scan 1 is dead (0% matched) -> veto scan 1
    # Bag 1: both scans are dead (0% matched) -> keep both (never empty!)
    w = torch.tensor([[0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5]], dtype=torch.float32)
    pv = torch.ones((2, 4), dtype=torch.bool)
    si = torch.tensor([[0, 0, 1, 1], [0, 0, 1, 1]])
    sv = torch.ones((2, 2), dtype=torch.bool)
    se = torch.ones((2, 2, 4), dtype=torch.float32)
    ann = torch.zeros((2, 4, A_MATCHED + 2), dtype=torch.int16)
    ann[0, 0, A_MATCHED] = 1
    ann[0, 1, A_MATCHED] = 1

    pv_out, sv_out, se_out = _apply_dead_scan_veto(w, pv, si, sv, se, ann, min_expl=0.10, good_thresh=0.25)
    assert sv_out[0].tolist() == [True, False]
    assert pv_out[0].tolist() == [True, True, False, False]
    assert (se_out[0, 1] == 0).all()
    assert sv_out[1].tolist() == [True, True]
    assert pv_out[1].tolist() == [True, True, True, True]
