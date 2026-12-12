"""Unit tests for SpecUni-10xData streaming V4-clean bag generator & SpecDenoise train/eval parity."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from casmi.e2s.kpack import PackedSpectra, PackedStore
from casmi.specuni.config import SpecUniConfig
from casmi.specuni.data import ROOT, FastBagPacker
from casmi.specuni.denoise import DenoiseConfig, denoise_packed_spectra
from casmi.specuni.expanded_data import V4ExpandedBagSource, _build_group_csr, compute_same_formula_weights


def _make_synthetic_expanded_source() -> V4ExpandedBagSource:
    """Tiny synthetic V4ExpandedBagSource with 6 owners across 2 formula groups + DB & 10-ppm rivals."""
    # Owners: 4 in group 10 (mass ~300.1000), 2 in group 20 (mass ~300.1015, within 10 ppm!)
    owner_row = np.array([0, 1, 2, 3, 4, 5], dtype=np.int32)
    owner_group = np.array([10, 10, 10, 10, 20, 20], dtype=np.int32)
    owner_mass = np.array([300.1000, 300.1000, 300.1000, 300.1000, 300.1015, 300.1015], dtype=np.float64)
    owner_kh = np.array([100, 101, 102, 103, 200, 201], dtype=np.int64)
    owner_mol_id = np.array([1000, 1001, 1002, 1003, 2000, 2001], dtype=np.int64)
    owner_scan_off = np.array([0, 3, 5, 7, 9, 12, 14], dtype=np.int64)
    owner_scans = np.arange(14, dtype=np.int32)
    owner_scan_add = np.array([0, 0, 1, 0, 1, 0, 0, 1, 2, 0, 1, 2, 0, 0], dtype=np.int32)
    owner_weights = np.ones(6, dtype=np.float64)

    corp_grp_map, corp_grp_off, corp_grp_rows, corp_grp_kh = _build_group_csr(owner_group, owner_row, owner_kh)

    # DB universe rivals: 10 in group 10, 10 in group 20, 10 in group 30 (mass 300.1020, within 10 ppm)
    u_rows = np.arange(10, 40, dtype=np.int32)
    u_grps = np.array([10] * 10 + [20] * 10 + [30] * 10, dtype=np.int32)
    u_kh = np.arange(1000, 1030, dtype=np.int64)
    u_mass = np.array([300.1000] * 10 + [300.1015] * 10 + [300.1020] * 10, dtype=np.float64)
    univ_grp_map, univ_grp_off, univ_grp_rows, univ_grp_kh = _build_group_csr(u_grps, u_rows, u_kh)

    all_rows = np.concatenate([u_rows, owner_row])
    all_grps = np.concatenate([u_grps, owner_group])
    all_kh = np.concatenate([u_kh, owner_kh])
    all_mass = np.concatenate([u_mass, owner_mass])
    ord_m = np.argsort(all_mass, kind="mergesort")

    return V4ExpandedBagSource(
        owner_row=owner_row,
        owner_group=owner_group,
        owner_mass=owner_mass,
        owner_kh=owner_kh,
        owner_mol_id=owner_mol_id,
        owner_scan_off=owner_scan_off,
        owner_scans=owner_scans,
        owner_scan_add=owner_scan_add,
        owner_weights=owner_weights,
        corp_grp_map=corp_grp_map,
        corp_grp_off=corp_grp_off,
        corp_grp_rows=corp_grp_rows,
        corp_grp_kh=corp_grp_kh,
        univ_grp_map=univ_grp_map,
        univ_grp_off=univ_grp_off,
        univ_grp_rows=univ_grp_rows,
        univ_grp_kh=univ_grp_kh,
        mass_sorted_mass=all_mass[ord_m],
        mass_sorted_row=all_rows[ord_m],
        mass_sorted_grp=all_grps[ord_m],
        mass_sorted_kh=all_kh[ord_m],
    )


def test_expanded_bag_source_synthetic_semantics():
    src = _make_synthetic_expanded_source()
    rng = np.random.default_rng(123)
    truth_positions = []
    saw_corpus_neg = False
    saw_multi_formula = False

    for _ in range(40):
        bag = src.sample_bag(0, rng, c_max=16, s_max=3, absent_frac=0.0, max_corpus_neg=3, cross_formula_prob=0.5)
        assert bag["bag_has_truth"] is True
        t_idx = bag["truth_idx"]
        assert 0 <= t_idx < len(bag["rows"])
        assert bag["rows"][t_idx] == 0
        assert len(bag["rows"]) == 16
        assert len(set(bag["rows"])) == 16
        assert len(bag["formula_ids"]) == 16
        assert len(bag["spectra"]) >= 1
        assert "pc_sids" not in bag and "domain_id" not in bag
        truth_positions.append(t_idx)
        # Check corpus-vs-corpus negatives (rows 1,2,3 are other owners in group 10)
        if any(r in (1, 2, 3) for r in bag["rows"]):
            saw_corpus_neg = True
        if len(set(bag["formula_ids"])) > 1:
            saw_multi_formula = True
        # Same-formula candidates must share exact formula_id with truth
        t_fid = bag["formula_ids"][t_idx]
        for r, fid in zip(bag["rows"], bag["formula_ids"], strict=True):
            if r in (0, 1, 2, 3) or 10 <= r < 20:
                assert fid == t_fid
            else:
                assert fid != t_fid

    assert len(set(truth_positions)) > 4, "Truth index must be randomly shuffled across candidate slots"
    assert saw_corpus_neg, "Must include corpus-vs-corpus same-formula negatives"
    assert saw_multi_formula, "Must include 10-ppm cross-formula negatives"

    # Absent bag check
    abs_bag = src.sample_bag(0, rng, c_max=16, s_max=3, absent_frac=1.0)
    assert abs_bag["bag_has_truth"] is False
    assert abs_bag["truth_idx"] == -1
    assert 0 not in abs_bag["rows"]
    assert len(abs_bag["rows"]) == 16


def test_specuni_config_denoise_mode_backward_compat():
    cfg_default = SpecUniConfig()
    assert cfg_default.denoise_mode == "raw"
    # Legacy config dict without denoise_mode loads cleanly
    cfg_abc = SpecUniConfig(denoise_mode="ABC")
    assert cfg_abc.denoise_mode == "ABC"
    assert DenoiseConfig.from_mode(cfg_abc.denoise_mode).name == "A+B+C"


def test_fast_bag_packer_on_the_fly_denoise_bit_exact():
    """On-the-fly FastBagPacker(denoise_cfg=ABC) must be 100% bit-identical to denoise_packed_spectra."""
    packed_dir = ROOT / "data/tmp/iso_unified_20261124/switch-pack/packed"
    if not packed_dir.is_dir():
        pytest.skip("switch-pack not present")
    store = PackedStore(packed_dir)

    # Synthetic 2-scan PackedSpectra containing:
    # - Real fragments (100.0757, 150.0913, 200.1069)
    # - Filter A ringing peak (pmz - 0.20 = 299.90)
    # - Filter B above-precursor isotope peak (pmz + 1.0033 = 301.1033)
    # - Filter C impossible mass-defect peak (120.5000, frac=0.50 in forbidden gap for |z|=1)
    mz0 = np.array([100.0757, 120.5000, 150.0913, 200.1069, 299.9000, 300.1000, 301.1033], dtype=np.float64)
    w0 = np.array([0.20, 0.10, 0.25, 0.15, 0.05, 0.20, 0.05], dtype=np.float32)
    mz1 = np.array([85.0648, 110.5000, 180.1019, 250.1438, 250.4000, 251.5000], dtype=np.float64)
    w1 = np.array([0.30, 0.10, 0.25, 0.20, 0.05, 0.10], dtype=np.float32)

    from casmi.spectra import MAX_CE_VALUES

    ce_arr = np.full((2, MAX_CE_VALUES), np.nan, dtype=np.float32)
    ce_arr[0, 0] = 20.0
    ce_arr[1, 0] = 40.0
    sp_raw = PackedSpectra(
        mz=np.concatenate([mz0, mz1]),
        w=np.concatenate([w0, w1]),
        off=np.array([0, len(mz0), len(mz0) + len(mz1)], dtype=np.int64),
        feat=None,
        adduct_id=np.array([0, 0], dtype=np.int32),
        lib_id=np.array([0, 0], dtype=np.int32),
        domain_id=np.array([0, 0], dtype=np.int32),
        ce=ce_arr,
        precursor_mz=np.array([300.1000, 250.1438], dtype=np.float64),
        charge=np.array([1, 1], dtype=np.int8),
        carrier_mass=np.array([1.007276, 1.007276], dtype=np.float64),
        carrier_h=np.array([1, 1], dtype=np.int8),
        kept=np.array([True, True], dtype=np.bool_),
    )
    cfg_abc = DenoiseConfig.from_mode("ABC")
    sp_pre, orig_pre, stats = denoise_packed_spectra(sp_raw, cfg_abc)
    assert stats["peaks_in"] == 13 and stats["peaks_out"] == 7  # 4 kept in scan 0, 3 kept in scan 1

    bag = {
        "bag_id": 1,
        "qid": 1,
        "rows": [0, 1],
        "formula_ids": [0, 0],
        "spectra": [0, 1],
        "truth_idx": 0,
        "bag_has_truth": True,
    }
    packer_pre = FastBagPacker(store, sp_pre, p_max=32, orig_local_idx=orig_pre)
    packer_otf = FastBagPacker(store, sp_raw, p_max=32, denoise_cfg=cfg_abc)

    raw_pre, _, meta_pre = packer_pre.pack([bag], c_max=2, s_max=2, perm_b=0)
    raw_otf, _, meta_otf = packer_otf.pack([bag], c_max=2, s_max=2, perm_b=0)

    n_valid_pk = int(raw_pre["s_peaks"].sum().item())
    assert n_valid_pk == 7
    assert torch.equal(raw_pre["p_mz"][:n_valid_pk], raw_otf["p_mz"][:n_valid_pk])
    assert torch.equal(raw_pre["p_w"][:n_valid_pk], raw_otf["p_w"][:n_valid_pk])
    assert torch.equal(meta_pre["sb_mz"], meta_otf["sb_mz"])
    assert torch.equal(meta_pre["sb_w"], meta_otf["sb_w"])
    assert torch.equal(meta_pre["sb_peak_valid"], meta_otf["sb_peak_valid"])
    assert np.array_equal(meta_pre["peak_orig_local"], meta_otf["peak_orig_local"])
    # Verify original indices match exact kept positions in scan 0 ([0,2,3,5]) and scan 1 ([0,2,3])
    kept_orig = meta_otf["peak_orig_local"][0, :7].tolist()
    assert kept_orig == [0, 2, 3, 5, 0, 2, 3]
    # Verify per-scan renormalized weights sum to 1.0
    assert abs(float(meta_otf["sb_w"][0, :4].sum()) - 1.0) < 1e-5
    assert abs(float(meta_otf["sb_w"][0, 4:7].sum()) - 1.0) < 1e-5


def test_same_formula_weighting_and_threshold():
    """compute_same_formula_weights zeroes sparse owners, scales up to target, and normalizes active mean to 1.0."""
    from casmi.specuni.data import sample_weighted_epoch_order

    base_w = np.array([0.5, 2.5, 2.0, 0.5, 2.5], dtype=np.float64)
    n_sf = np.array([0, 9, 12, 24, 50], dtype=np.int32)
    w = compute_same_formula_weights(base_w, n_sf, min_same_formula=10, same_formula_weight_target=24)

    # Owners with n_sf < 10 must be zeroed
    assert w[0] == 0.0 and w[1] == 0.0
    # Owners with n_sf >= 10 remain positive and normalized to mean 1.0 over active set
    active = w > 0.0
    assert active.tolist() == [False, False, True, True, True]
    assert abs(float(w[active].mean()) - 1.0) < 1e-12
    # Relative scaling: idx 2 has base 2.0 * (12/24)=1.0, idx 3 has 0.5 * (24/24)=0.5, idx 4 has 2.5 * (24/24)=2.5
    assert abs(w[2] / w[3] - 2.0) < 1e-12
    assert abs(w[4] / w[3] - 5.0) < 1e-12
    # Residual resampling never draws zero-weight owners
    rng = np.random.default_rng(0)
    for _ in range(20):
        order = sample_weighted_epoch_order(w, rng)
        assert 0 not in order and 1 not in order


@pytest.mark.slow(reason="Loads full 235k V4 corpus & 3M universe index (~4s) to verify strict V4 zero-exposure")
def test_v4_expanded_source_strict_zero_exposure():
    if not (ROOT / "data/tmp/omni_np_v4_20261125/corpus/members.parquet").is_file():
        pytest.skip("V4 corpus not present")
    from casmi.treecross.bienc import _build_strict_v4_blocked

    blocked_keys, blocked_owners, cs_spec_mask, v4_copy_scans, _ = _build_strict_v4_blocked(ROOT)
    src = V4ExpandedBagSource.load(root=ROOT, domain_rebalance=True)
    assert len(src) >= 230_000, f"Expected >=230k V4-clean owners, got {len(src)}"

    # Verify ZERO blocked owners across ALL 235k owners
    assert not any(int(m) in blocked_owners for m in src.owner_mol_id.tolist())

    # Verify ZERO blocked keys across ALL owners AND ALL mass-sorted pool candidates
    from casmi.specuni.expanded_data import _hash_keys_array

    blk_kh_set = set(_hash_keys_array(list(blocked_keys)).tolist())
    assert not any(int(kh) in blk_kh_set for kh in src.owner_kh.tolist()), "Blocked key found in V4 owners!"
    assert not any(int(kh) in blk_kh_set for kh in src.mass_sorted_kh.tolist()), "Blocked key found in V4 candidate pool!"

    # Verify ZERO blocked copy scans or CLEAN_SERIES held scans in sampled bags
    copy_set = set(v4_copy_scans.tolist()) if v4_copy_scans is not None else set()
    rng = np.random.default_rng(7)
    for oid in rng.choice(len(src), size=500, replace=False).tolist():
        bag = src.sample_bag(oid, rng, c_max=24, s_max=6, absent_frac=0.15)
        assert "pc_sids" not in bag and "domain_id" not in bag
        assert 2 <= len(bag["rows"]) <= 24
        assert len(set(bag["rows"])) == len(bag["rows"])
        for s in bag["spectra"]:
            assert s not in copy_set
            if cs_spec_mask is not None and s < len(cs_spec_mask):
                assert not bool(cs_spec_mask[s])


def test_freeze_head1_bit_identical_after_optimizer_steps():
    """--freeze-head1 keeps forward_v5 bit-identical in model & EMA across 2 optimizer steps while Heads 2 & 3 update."""
    import copy

    from casmi.specuni.losses import build_l2sp_anchors, build_specuni_param_groups, compute_specuni_loss
    from casmi.specuni.model import SpecUni
    from casmi.specuni.train import _ema_update, run_unified_step_from_raw

    packed_dir = ROOT / "data/tmp/iso_unified_20261124/switch-pack/packed"
    if not packed_dir.is_dir():
        pytest.skip("switch-pack not present")

    from casmi.spectra import MAX_CE_VALUES

    store = PackedStore(packed_dir)
    mz0 = np.array([100.0757, 150.0913, 200.1069, 300.1000], dtype=np.float64)
    w0 = np.array([0.25, 0.30, 0.25, 0.20], dtype=np.float32)
    mz1 = np.array([85.0648, 180.1019, 250.1438], dtype=np.float64)
    w1 = np.array([0.35, 0.40, 0.25], dtype=np.float32)
    ce_arr = np.full((2, MAX_CE_VALUES), np.nan, dtype=np.float32)
    ce_arr[0, 0] = 20.0
    ce_arr[1, 0] = 40.0
    spectra = PackedSpectra(
        mz=np.concatenate([mz0, mz1]),
        w=np.concatenate([w0, w1]),
        off=np.array([0, len(mz0), len(mz0) + len(mz1)], dtype=np.int64),
        feat=None,
        adduct_id=np.array([0, 0], dtype=np.int32),
        lib_id=np.array([0, 0], dtype=np.int32),
        domain_id=np.array([0, 0], dtype=np.int32),
        ce=ce_arr,
        precursor_mz=np.array([300.1000, 250.1438], dtype=np.float64),
        charge=np.array([1, 1], dtype=np.int8),
        carrier_mass=np.array([1.007276, 1.007276], dtype=np.float64),
        carrier_h=np.array([1, 1], dtype=np.int8),
        kept=np.array([True, True], dtype=np.bool_),
    )
    cfg = SpecUniConfig(
        d_mol=32,
        mol_layers=2,
        mol_heads=4,
        mol_ffn_mult=2,
        d_pair=32,
        frag_layers=1,
        frag_heads=4,
        n_energies=3,
        noise_dim=32,
        noise_layers=1,
        noise_ffn=2,
        d_ion_phys=32,
        d_ion_trunk=32,
        ion_attn_heads=2,
        d_spec=32,
        spec_layers=2,
        spec_heads=4,
        spec_ffn_mult=2,
        n_fourier=8,
        s_max=4,
        p_max=24,
        a_max=16,
        d_cross=32,
        cross_layers=2,
        cross_heads=4,
        cross_ffn_mult=2,
        d_duel=32,
        d_frag_emb=16,
        d_h_proj=16,
        duel_axial_layers=1,
        duel_heads=4,
        top_ions=6,
        absent_per_cand=2,
        max_absent_channels=8,
        grad_checkpoint_layers=False,
        checkpoint_energies=False,
        dropout=0.0,
        ion_dropout=0.0,
    )
    torch.manual_seed(0)
    model = SpecUni(cfg)
    ema = copy.deepcopy(model).eval()

    n_frozen = model.freeze_head1()
    assert n_frozen > 0
    assert all(not p.requires_grad for p in model.forward_v5.parameters())
    assert not model.forward_v5.training
    # model.train() must preserve forward_v5.eval()
    model.train()
    assert not model.forward_v5.training
    assert model.cross_layers.training
    assert model.duel_head.training
    # L2-SP anchors must be empty when forward_v5 is frozen
    assert build_l2sp_anchors(model) == []

    param_groups = build_specuni_param_groups(model, base_lr=1e-2, weight_decay=0.0)
    opt = torch.optim.AdamW(param_groups)

    fwd_snap = {k: v.detach().clone() for k, v in model.forward_v5.state_dict().items()}
    cross_snap = {k: v.detach().clone() for k, v in model.cross_layers.state_dict().items()}
    duel_snap = {k: v.detach().clone() for k, v in model.duel_head.state_dict().items()}
    spec_snap = {k: v.detach().clone() for k, v in model.spec.state_dict().items()}

    packer = FastBagPacker(store, spectra, p_max=cfg.p_max)
    bags = [
        {"bag_id": 1, "qid": 1, "rows": [0, 1, 2], "formula_ids": [0, 0, 0], "spectra": [0], "truth_idx": 0, "bag_has_truth": True},
        {"bag_id": 2, "qid": 2, "rows": [1, 2, 3], "formula_ids": [0, 0, 0], "spectra": [1], "truth_idx": 1, "bag_has_truth": True},
    ]
    raw, shape, meta = packer.pack(bags, c_max=3, s_max=2, perm_b=2)

    ema_cache = None
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        out, perm_out = run_unified_step_from_raw(model, raw, shape, meta, compute_perm=True)
        assert not out.ll_fwd.requires_grad, "Head-1 ll_fwd must run under torch.no_grad() when frozen"
        loss_out = compute_specuni_loss(
            out,
            truth_idx=meta["truth_idx"][:2],
            cand_valid=meta["cand_valid"][:2],
            bag_has_truth=meta["bag_has_truth"][:2],
            active=torch.ones(2, dtype=torch.bool),
            truth_inst_mask=meta["inst_is_truth"],
            r_cross_perm=perm_out["r_cross_perm"],
            s_duel_perm=perm_out["s_duel_perm"],
            A_neural_perm=perm_out["A_neural_perm"],
            bag_spec_gate_perm=perm_out["bag_spec_gate_perm"],
            cand_valid_perm=perm_out.get("cand_valid_perm"),
            l2sp_anchors=[],
            l2sp_weight=0.0,
        )
        loss_out.total.backward()
        opt.step()
        ema_cache = _ema_update(ema, model, decay=0.9, _cache=ema_cache)

    # Every forward_v5 tensor in BOTH model and EMA must be 100% bit-identical
    for k, ref in fwd_snap.items():
        assert torch.equal(model.forward_v5.state_dict()[k], ref), f"model.forward_v5.{k} drifted!"
        assert torch.equal(ema.forward_v5.state_dict()[k], ref), f"ema.forward_v5.{k} drifted!"

    # Heads 2 & 3 and shared spectrum encoder must genuinely update
    assert any(not torch.equal(model.cross_layers.state_dict()[k], ref) for k, ref in cross_snap.items())
    assert any(not torch.equal(model.duel_head.state_dict()[k], ref) for k, ref in duel_snap.items())
    assert any(not torch.equal(model.spec.state_dict()[k], ref) for k, ref in spec_snap.items())
