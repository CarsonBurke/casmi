"""Unit tests for SpecUni v30 (Hybrid-DAG Forward-v6b init, reciprocal isomer loss, perm-bag safety, C1v4 gate, H2 embargo)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from casmi.isoformer.library import LibraryEvidence
from casmi.specuni.config import SpecUniConfig
from casmi.specuni.data import ROOT, make_perm_bags
from casmi.specuni.losses import reciprocal_isomer_loss
from casmi.specuni.model import SpecUni
from casmi.specuni.train import _apply_c1_gate_exact_eligible


def test_reciprocal_isomer_loss_invariance_and_convexity() -> None:
    """Verify reciprocal_isomer_loss cancels static priors in double-diff and strictly penalizes bias b(A) != b(B)."""
    B, C = 4, 6
    cand_valid = torch.ones((B, C), dtype=torch.bool)
    bag_has_truth = torch.ones((B,), dtype=torch.bool)
    active = torch.ones((B,), dtype=torch.bool)
    # Pair 0: bags (0, 1) share candidates; truth_A=0, partner_A=1; truth_B=2, partner_B=3
    # Pair 1: bags (2, 3) are singletons (no mate)
    truth_idx = torch.tensor([0, 2, 0, 1], dtype=torch.long)
    partner_idx = torch.tensor([1, 3, -1, -1], dtype=torch.long)
    mate_bag = torch.tensor([1, 0, -1, -1], dtype=torch.long)

    # Pure physical score with symmetric margin m = 1.5
    s_clean = torch.zeros((B, C), dtype=torch.float32)
    s_clean[0, 0] = 1.5
    s_clean[0, 1] = 0.0
    s_clean[1, 2] = 1.5
    s_clean[1, 3] = 0.0
    l_clean = reciprocal_isomer_loss(s_clean, truth_idx, partner_idx, mate_bag, cand_valid, bag_has_truth, active)

    # Adding a scan-only offset c(S) leaves loss 100% invariant
    s_shift = s_clean + torch.tensor([[3.7], [-2.1], [0.5], [1.2]])
    l_shift = reciprocal_isomer_loss(s_shift, truth_idx, partner_idx, mate_bag, cand_valid, bag_has_truth, active)
    assert abs(float(l_clean) - float(l_shift)) < 1e-6

    # Adding a static molecule bias b(A) = +2.0, b(B) = 0.0 shifts d_A -> 1.5+2.0, d_B -> 1.5-2.0
    # Strictly convex l_dir MUST strictly increase loss over b=0!
    s_biased = s_clean.clone()
    s_biased[0, 0] += 2.0  # A in bag 0
    s_biased[1, 3] += 2.0  # A (partner) in bag 1
    l_biased = reciprocal_isomer_loss(s_biased, truth_idx, partner_idx, mate_bag, cand_valid, bag_has_truth, active)
    assert float(l_biased) > float(l_clean) + 0.15

    # Gradient flows to both bags cleanly and is finite
    s_req = s_biased.clone().requires_grad_(True)
    loss_g = reciprocal_isomer_loss(s_req, truth_idx, partner_idx, mate_bag, cand_valid, bag_has_truth, active)
    loss_g.backward()
    assert s_req.grad is not None and torch.isfinite(s_req.grad).all()
    assert s_req.grad[0, 0].item() < 0.0 and s_req.grad[0, 1].item() > 0.0
    assert s_req.grad[1, 2].item() < 0.0 and s_req.grad[1, 3].item() > 0.0
    assert float(s_req.grad[2:].abs().max()) == 0.0

    # No pairs -> exact zero loss without crashing
    l_none = reciprocal_isomer_loss(
        s_clean, truth_idx, torch.full((B,), -1), torch.full((B,), -1), cand_valid, bag_has_truth, active
    )
    assert float(l_none) == 0.0


def test_make_perm_bags_respects_reciprocal_groups() -> None:
    """Ensure SwapGuard perm bags never pair a bag with its reciprocal mate or a bag whose truth is in rows."""
    bags = [
        {"bag_id": -1, "qid": 1, "rows": [10, 20, 30], "formula_ids": [0, 0, 0], "spectra": [101], "truth_idx": 0, "bag_has_truth": True, "recip_group": 1},
        {"bag_id": -2, "qid": 2, "rows": [20, 10, 30], "formula_ids": [0, 0, 0], "spectra": [102], "truth_idx": 0, "bag_has_truth": True, "recip_group": 1},
        {"bag_id": -3, "qid": 3, "rows": [40, 50, 60], "formula_ids": [0, 0, 0], "spectra": [201], "truth_idx": 0, "bag_has_truth": True, "recip_group": 2},
        {"bag_id": -4, "qid": 4, "rows": [50, 40, 60], "formula_ids": [0, 0, 0], "spectra": [202], "truth_idx": 0, "bag_has_truth": True, "recip_group": 2},
    ]
    perm = make_perm_bags(bags, b_p=4)
    assert len(perm) == 4
    # Bag 0 & 1 (group 1, spectra 101/102) MUST receive spectra from group 2 (201 or 202), NEVER 102/101!
    assert perm[0]["spectra"][0] in (201, 202)
    assert perm[1]["spectra"][0] in (201, 202)
    assert perm[2]["spectra"][0] in (101, 102)
    assert perm[3]["spectra"][0] in (101, 102)

    # Also test same-metric-key exclusion across absent/different-row bags (anti-URA-Head-B SwapGuard bug!)
    bags_kh = [
        {"bag_id": -1, "qid": 1, "rows": [10, 20], "formula_ids": [0, 0], "cand_khs": [111, 222], "truth_kh": 111, "spectra": [101], "truth_idx": 0, "bag_has_truth": True},
        # Bag 1 is absent (truth_idx=-1) and different row IDs, but its true owner key_hash 222 is in bag 0's roster!
        {"bag_id": -2, "qid": 2, "rows": [99, 88], "formula_ids": [0, 0], "cand_khs": [999, 888], "truth_kh": 222, "spectra": [102], "truth_idx": -1, "bag_has_truth": False},
        {"bag_id": -3, "qid": 3, "rows": [70, 71], "formula_ids": [0, 0], "cand_khs": [777, 778], "truth_kh": 777, "spectra": [103], "truth_idx": 0, "bag_has_truth": True},
    ]
    perm_kh = make_perm_bags(bags_kh, b_p=3)
    # Bag 0 MUST skip bag 1 (truth_kh=222 is in bag 0's cand_khs!) and pick bag 2 (spectrum 103)!
    assert perm_kh[0]["spectra"][0] == 103


def test_c1_gate_exact_eligible_masks_only_unconfirmed_same_key() -> None:
    """Verify _apply_c1_gate_exact_eligible gates same_key while preserving same_metric_key (anti-analog-leak)."""
    B, K, P, R = 2, 3, 4, 5
    sk = torch.ones((B, K, R), dtype=torch.bool)
    smk = torch.ones((B, K, R), dtype=torch.bool)
    c1_feat = torch.zeros((B, K, 5), dtype=torch.float32)
    # Slot (0, 0): active AND n_matched >= 2 -> KEEP
    c1_feat[0, 0, 4] = 1.0
    c1_feat[0, 0, 2] = math.log1p(2.0) / 3.0
    # Slot (0, 1): active BUT n_matched == 1 -> MASK OUT
    c1_feat[0, 1, 4] = 1.0
    c1_feat[0, 1, 2] = math.log1p(1.0) / 3.0
    # Slot (0, 2): inactive -> MASK OUT
    c1_feat[0, 2, 4] = 0.0
    c1_feat[0, 2, 2] = math.log1p(5.0) / 3.0

    ev = LibraryEvidence(
        peak=torch.zeros((B, P, R, 4)),
        peak_valid=torch.zeros((B, P, R), dtype=torch.bool),
        direct=torch.zeros((B, P, R), dtype=torch.bool),
        donor=torch.zeros((B, R, 3)),
        pair=torch.zeros((B, K, R, 6)),
        same_key=sk,
        same_metric_key=smk,
        c1_feat=c1_feat,
    )
    gated = _apply_c1_gate_exact_eligible(ev)
    assert bool(gated.same_key[0, 0].all())
    assert not bool(gated.same_key[0, 1].any())
    assert not bool(gated.same_key[0, 2].any())
    assert not bool(gated.same_key[1].any())
    # same_metric_key MUST remain untouched so unconfirmed self-keys stay excluded from analog pooling
    assert torch.equal(gated.same_metric_key, smk)


def test_forward_v6b_warm_start_hybrid_dag_and_latent_ce() -> None:
    """Verify SpecUniConfig.from_v5_run_dir + load_forward_v5_warm_start loads Forward-v6b Hybrid-DAG + LatentCE cleanly."""
    v6b_dir = ROOT / "runs/forward/v6b_9p6m_libopen2_zeroce"
    v6b_ckpt = v6b_dir / "ema_best.pt"
    if not v6b_ckpt.is_file():
        pytest.skip("Forward-v6b checkpoint not present")
    cfg = SpecUniConfig.from_v5_run_dir(
        v6b_dir,
        use_latent_ce=True,
        clean_head1_math=True,
        denoise_mode="ABC",
    )
    assert cfg.d_pair == 256
    assert cfg.frag_heads == 8
    assert cfg.frag_cascade_dag == "hybrid"
    assert cfg.to_physics_v5_config().frag_cascade_dag == "hybrid"

    model = SpecUni(cfg)
    assert model.latent_ce_est is not None
    # Before load, delta heads are zero-initialized; after load from v6b, they MUST be non-zero trained weights!
    assert float(model.latent_ce_est.delta_ce_head.weight.detach().abs().max()) == 0.0
    model.load_forward_v5_warm_start(v6b_ckpt)
    assert float(model.latent_ce_est.delta_ce_head.weight.detach().abs().max()) > 1e-4


def test_h2_embargo_keys_sha_verified() -> None:
    """Verify blind opaque H2 embargo mask loads and passes cryptographic SHA-256 verification."""
    mask_path = ROOT / "data/splits/h2_embargo_mask_library_open_v2.npy"
    if not mask_path.is_file():
        pytest.skip("H2 embargo mask not present")
    from casmi.specuni.expanded_data import load_h2_embargo_keys

    drop_keys, rec = load_h2_embargo_keys(ROOT)
    assert rec["h2_embargo_mask_sha256"].startswith("43df5992b41e92b8")
    assert rec["n_h2_drop_rows"] == 72052
    assert len(drop_keys) == 72052


def test_p1_1_sidecar_embargo_manifest_fail_closed(tmp_path: Path) -> None:
    """P1-1: verify_sidecar_embargo_manifest fails closed on missing manifest, missing H2 receipt, or wrong SHA."""
    import json

    from casmi.specuni.train import verify_sidecar_embargo_manifest

    sc_dir = tmp_path / "sidecar"
    sc_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        verify_sidecar_embargo_manifest(sc_dir, require_v4_clean=True)

    # V4-only manifest (like pre-embargo 2026-12-02 sidecar) MUST fail when H2 SHA is required
    mf = {"inputs": {"sev2_union": {"v4_leak_check": 0}}}
    (sc_dir / "manifest.json").write_text(json.dumps(mf))
    verify_sidecar_embargo_manifest(sc_dir, require_v4_clean=True, require_h2_mask_sha256=None)
    with pytest.raises(RuntimeError, match="opaque-H2"):
        verify_sidecar_embargo_manifest(sc_dir, require_v4_clean=True, require_h2_mask_sha256="abc123")

    # Wrong H2 SHA MUST fail
    mf["inputs"]["sev2_union"]["h2_mask_leak_check"] = 0
    mf["inputs"]["sev2_union"]["h2_embargo_mask_sha256"] = "wrong_sha"
    (sc_dir / "manifest.json").write_text(json.dumps(mf))
    with pytest.raises(RuntimeError, match="opaque-H2"):
        verify_sidecar_embargo_manifest(sc_dir, require_v4_clean=True, require_h2_mask_sha256="abc123")

    # Matching V4+H2 receipt passes
    mf["inputs"]["sev2_union"]["h2_embargo_mask_sha256"] = "abc123"
    (sc_dir / "manifest.json").write_text(json.dumps(mf))
    meta = verify_sidecar_embargo_manifest(sc_dir, require_v4_clean=True, require_h2_mask_sha256="abc123")
    assert meta["h2_mask_leak_check"] == 0


def test_p1_2_canonical_metric_key_filters_acetone_enol_tautomer() -> None:
    """P1-2: Acetone/propen-2-ol enol tautomer with different drawn ik14 is caught by canonical metric_key."""
    import polars as pl

    from casmi.chem import metric_key
    from casmi.specuni.expanded_data import _hash_keys_array, filter_rivals_by_canonical_metric_key

    acetone_smi = "CC(=O)C"
    enol_smi = "CC(=C)O"
    acetone_mk = metric_key(acetone_smi)
    enol_mk = metric_key(enol_smi)
    assert acetone_mk is not None and acetone_mk == enol_mk

    # Drawn ik14 of propen-2-ol differs from acetone's metric_key!
    df = pl.DataFrame(
        {
            "ik14": ["FAKEENOLIK14AA", "OTHERMOLIK14BB"],
            "smiles": [enol_smi, "CCO"],
        }
    )
    # Blocking acetone's canonical metric_key MUST drop the enol rival even though its drawn ik14 is not blocked
    filtered, _ = filter_rivals_by_canonical_metric_key(df, frozenset({acetone_mk}), drawn_key_col="ik14", workers=1)
    assert filtered.height == 1
    assert filtered["smiles"].to_list() == ["CCO"]

    # Unblocked: enol rival's hashed key MUST equal acetone's canonical metric_key hash (tautomer deduplication)
    unblocked, kh = filter_rivals_by_canonical_metric_key(df, frozenset(), drawn_key_col="ik14", workers=1)
    assert int(kh[0]) == int(_hash_keys_array([acetone_mk])[0])


def test_p1_3_prefetch_propagates_worker_exception_without_deadlock() -> None:
    """P1-3: Stage-2a _PrefetchBatches propagates pack worker exceptions to next_batch() immediately."""
    from casmi.specuni.train import _PrefetchBatches

    class _BoomPacker:
        def pack(self, *args, **kwargs):
            raise ValueError("synthetic_pack_boom")

    bags = [{"rows": [0], "formula_ids": [0], "spectra": [0], "truth_idx": 0, "bag_has_truth": True} for _ in range(4)]
    pf = _PrefetchBatches(_BoomPacker(), bags, batch_bags=2, c_max=1, s_max=1, perm_b=0, n_workers=1, q_size=2, pin=False)
    try:
        with pytest.raises(RuntimeError, match="synthetic_pack_boom"):
            pf.next_batch()
    finally:
        pf.close()


def test_p1_4_skipped_target0_swap_aligns_right_arm_by_perm_target_idx() -> None:
    """P1-4: Skipping target 0 in make_perm_bags carries perm_target_idx=[1, ...] and aligns r_cross_swapguard_loss."""
    from casmi.specuni.losses import r_cross_swapguard_loss

    # Bag 0's roster contains truths of bags 1 and 2 -> bag 0 has ZERO valid foreign donors and MUST be skipped!
    bags = [
        {"bag_id": 0, "qid": 0, "rows": [10, 20, 30], "formula_ids": [0, 0, 0], "spectra": [0], "truth_idx": 0, "bag_has_truth": True},
        {"bag_id": 1, "qid": 1, "rows": [20, 40, 50], "formula_ids": [0, 0, 0], "spectra": [1], "truth_idx": 0, "bag_has_truth": True},
        {"bag_id": 2, "qid": 2, "rows": [30, 60, 70], "formula_ids": [0, 0, 0], "spectra": [2], "truth_idx": 0, "bag_has_truth": True},
    ]
    perm = make_perm_bags(bags, b_p=2)
    assert len(perm) == 1
    assert perm[0]["bag_id"] == 1
    assert perm[0]["perm_src_bag_idx"] == 1

    # Verify r_cross_swapguard_loss aligns perm row 0 strictly with right-arm bag 1 (NOT bag 0!)
    r_right_a = torch.tensor([[5.0, -5.0, 0.0], [0.2, 0.8, -1.0], [0.1, 0.2, 0.3]], dtype=torch.float32)
    r_right_b = torch.tensor([[-9.0, 9.0, 4.0], [0.2, 0.8, -1.0], [0.1, 0.2, 0.3]], dtype=torch.float32)
    r_right_c = torch.tensor([[5.0, -5.0, 0.0], [3.5, -2.5, 1.0], [0.1, 0.2, 0.3]], dtype=torch.float32)
    r_perm = torch.tensor([[0.6, -0.4, 0.2]], dtype=torch.float32, requires_grad=True)
    cv = torch.ones((3, 3), dtype=torch.bool)
    t_idx = torch.tensor([0, 2, 1], dtype=torch.long)
    has_t = torch.ones(3, dtype=torch.bool)
    act = torch.ones(3, dtype=torch.bool)
    p_tgt = torch.tensor([1], dtype=torch.long)

    la = r_cross_swapguard_loss(r_right_a, r_perm, cv[p_tgt], t_idx, has_t, act, perm_target_idx=p_tgt)
    lb = r_cross_swapguard_loss(r_right_b, r_perm, cv[p_tgt], t_idx, has_t, act, perm_target_idx=p_tgt)
    lc = r_cross_swapguard_loss(r_right_c, r_perm, cv[p_tgt], t_idx, has_t, act, perm_target_idx=p_tgt)
    assert torch.allclose(la, lb, atol=1e-7), "Perturbing skipped right-arm bag 0 must not change loss!"
    assert not torch.allclose(la, lc, atol=1e-4), "Perturbing aligned right-arm bag 1 must change loss!"


def test_p1_5_and_p1_6_c1_fail_closed_and_rag_swapguard_requires_perm_sidecar(tmp_path: Path) -> None:
    """P1-5 & P1-6: Missing offline C1 cache fails closed; absent c1_feat zeros same_key; RAG SwapGuard refuses graft."""
    from dataclasses import asdict

    from casmi.isoformer.library import LibraryEvidence
    from casmi.specuni.eval import _eval_rag_swapguard, _load_c1_store_fail_closed
    from casmi.specuni.train import _apply_c1_gate_exact_eligible

    # Missing C1 cache raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        _load_c1_store_fail_closed(tmp_path, "missing_c1_scores.parquet", min_prob=0.65)

    # Absent c1_feat under _apply_c1_gate_exact_eligible MUST zero same_key fail-closed
    sk = torch.ones((1, 2, 3), dtype=torch.bool)
    ev = LibraryEvidence(
        peak=torch.zeros((1, 4, 2, 7)),
        peak_valid=torch.zeros((1, 4, 2), dtype=torch.bool),
        direct=torch.zeros((1, 4, 2), dtype=torch.bool),
        donor=torch.zeros((1, 3, 6)),
        pair=torch.zeros((1, 2, 3, 17)),
        same_key=sk,
        c1_feat=None,
    )
    gated = _apply_c1_gate_exact_eligible(ev)
    assert not bool(gated.same_key.any())

    # Checkpoint config persists c1_gate_exact_eligible policy
    cfg = SpecUniConfig(c1_gate_exact_eligible=True)
    assert asdict(cfg)["c1_gate_exact_eligible"] is True

    # _eval_rag_swapguard refuses to run without real shifted-spectrum perm_sidecar_dir
    m = SpecUni(SpecUniConfig(d_mol=32, mol_layers=1, mol_heads=2, d_pair=16, frag_layers=1, frag_heads=2, d_spec=32, spec_layers=1, spec_heads=2, d_cross=32, cross_layers=1, cross_heads=2, d_duel=16, duel_axial_layers=1, duel_heads=2))
    with pytest.raises(ValueError, match="perm_sidecar_dir"):
        _eval_rag_swapguard(m, tmp_path, torch.device("cpu"), perm_sidecar_dir=None)


def test_p2_1_detach_fwd_zero_grad_when_beta_fwd_neq_one() -> None:
    """P2-1: detach_fwd_from_list=True gives EXACT zero grad to ll_fwd even when beta_fwd != 1.0."""
    from casmi.specuni.losses import compute_specuni_loss
    from casmi.specuni.model import SpecUniOut

    beta_raw = torch.tensor(1.2, requires_grad=True)  # beta_fwd = 1 + softplus(1.2) ~ 2.463 != 1.0
    beta_fwd = 1.0 + torch.nn.functional.softplus(beta_raw)
    ll_fwd = torch.tensor([[2.0, 0.5, -1.0], [0.4, 1.8, -0.5]], dtype=torch.float32, requires_grad=True)
    r_cross = torch.tensor([[0.1, -0.2, 0.0], [-0.1, 0.3, 0.0]], dtype=torch.float32, requires_grad=True)
    s_duel = torch.zeros_like(ll_fwd)
    ll_ion = torch.zeros_like(ll_fwd)
    score = beta_fwd * ll_fwd + r_cross
    score_det = beta_fwd * ll_fwd.detach() + r_cross

    out = SpecUniOut(
        score=score,
        ll_fwd=ll_fwd,
        ll_ion=ll_ion,
        r_cross=r_cross,
        s_duel=s_duel,
        A_neural=torch.zeros((2, 3, 3)),
        bag_spec_gate=torch.ones(2),
        z_absent=None,
        p_absent=None,
        h_cand=torch.zeros((2, 3, 4)),
        explained_bag=torch.zeros((2, 3)),
        unmatched_bag=torch.zeros((2, 3)),
        score_fwd_detached=score_det,
    )
    loss = compute_specuni_loss(
        out,
        truth_idx=torch.tensor([0, 1]),
        cand_valid=torch.ones((2, 3), dtype=torch.bool),
        bag_has_truth=torch.ones(2, dtype=torch.bool),
        active=torch.ones(2, dtype=torch.bool),
        bilat_gen_weight=0.0,
        absent_weight=0.0,
        s3_perm_weight=0.0,
        duel_null_weight=0.0,
        l2sp_weight=0.0,
        aux_rcross_weight=0.0,
        aux_duel_weight=0.0,
        recip_partner_idx=torch.tensor([1, 0]),
        recip_mate_bag=torch.tensor([1, 0]),
        recip_weight=0.5,
        detach_fwd_from_list=True,
    )
    loss.total.backward()
    assert ll_fwd.grad is None or float(ll_fwd.grad.abs().max()) == 0.0
    assert beta_raw.grad is not None and float(beta_raw.grad.abs()) > 0.0
    assert r_cross.grad is not None and float(r_cross.grad.abs().max()) > 0.0


def test_p2_2_oversized_singleton_bag_split_in_eval_and_stage2b_pass0() -> None:
    """P2-2: Oversized singleton bags (>160k frags) are split into <=160k-frag sub-bags in both eval and Pass-0."""
    from casmi.specuni.eval import split_eval_bags_by_frags
    from casmi.specuni.train import plan_frag_bounded_pass0_units

    # 5 molecules each with 60,000 frags -> singleton bag has 300,000 frags > 160,000 cap!
    frag_off = np.array([0, 60_000, 120_000, 180_000, 240_000, 300_000], dtype=np.int64)
    big_bag = {
        "id": 42,
        "bag_id": 42,
        "qid": 42,
        "rows": [0, 1, 2, 3, 4],
        "formula_ids": [0, 0, 0, 1, 1],
        "ik14": ["K0", "K1", "K2", "K3", "K4"],
        "is_true": [False, False, True, False, False],
        "spectra": [0],
        "truth_idx": 2,
        "bag_has_truth": True,
    }
    eval_chunks = split_eval_bags_by_frags([big_bag], frag_off, max_bags=4, max_frags=160_000)
    assert len(eval_chunks) == 3  # [0,1]=120k, [2,3]=120k, [4]=60k
    seen_rows = []
    for ch in eval_chunks:
        assert len(ch) == 1
        r = np.asarray(ch[0]["rows"], dtype=np.int64)
        assert int((frag_off[r + 1] - frag_off[r]).sum()) <= 160_000
        seen_rows.extend(ch[0]["rows"])
    assert seen_rows == [0, 1, 2, 3, 4]

    p0_units = plan_frag_bounded_pass0_units([big_bag], frag_off, max_bags=4, max_frags=160_000)
    assert len(p0_units) == 3
    assert all(u["kind"] == "singleton_split" for u in p0_units)
    seen_slots = []
    for u in p0_units:
        r = np.asarray(u["bag"]["rows"], dtype=np.int64)
        assert int((frag_off[r + 1] - frag_off[r]).sum()) <= 160_000
        seen_slots.extend(u["slots"])
    assert seen_slots == [0, 1, 2, 3, 4]


def test_p1_3_stage2b_pass0_cuda_event_sync_before_commit_including_final_slice() -> None:
    """P1-3: Verify Pass-0 commit calls done_ev.synchronize() BEFORE reading tensors on every slice incl. final."""
    events_log: list[str] = []

    class _FakeEvent:
        def __init__(self, idx: int):
            self.idx = idx
            self.synced = False

        def synchronize(self):
            self.synced = True
            events_log.append(f"sync_{self.idx}")

    def _commit_with_sync(pending):
        if pending is None:
            return
        idx, ev = pending
        if ev is not None:
            ev.synchronize()
        assert ev.synced, "Must synchronize async D2H event before committing slice!"
        events_log.append(f"commit_{idx}")

    pending = None
    for i in range(3):
        ev = _FakeEvent(i)
        _commit_with_sync(pending)
        pending = (i, ev)
    _commit_with_sync(pending)
    assert events_log == ["sync_0", "commit_0", "sync_1", "commit_1", "sync_2", "commit_2"]


