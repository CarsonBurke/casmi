"""CPU-only unit tests (<2s each) for ``JointForwardPairformerV33`` (Live Forward-v10 + BilateralPairformerV33)."""

from __future__ import annotations

import math
import sys
from dataclasses import asdict, replace
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pytest
import torch
from test_forward import ToySpectra

from casmi.e2s.kpack import PackedSpectra
from casmi.forward.physics_v5 import ForwardPhysicsV5, PhysicsV5Config
from casmi.molstore import MolStore, build_store
from casmi.v33 import (
    BilateralPairformerConfig,
    ForwardL2SPAnchor,
    JointBagSpec,
    JointForwardPairformerConfig,
    JointForwardPairformerV33,
    TemplateSpectrum,
    audit_joint_same_formula_swap,
    audit_k_grad_leak,
    audit_k_grad_numerics_parity,
    audit_train_truth_rival_bias,
    build_joint_v33_optimizers,
    evaluate_joint_v33_cleared_prior,
    joint_v33_loss,
    pack_mol_scan_instances,
    score_bag_candidates_differentiable,
    select_k_grad_indices,
)
from casmi.v33.joint_forward_pairformer import (
    bitwise_value_replace_checked,
    truncate_bag_candidates_unbiased,
)
from scripts.v33 import score_and_pack_v33_bilateral as score_packer
from scripts.v33 import train_joint_v33 as joint_trainer

# 10 small organic isomers across 2 formula families (C6H12O2 & C5H10O2) for fast CPU tests.
TOY_SMILES = [
    # Family 0: C6H12O2 (5 isomers)
    "CCCCCC(=O)O",       # 0: hexanoic acid
    "CCCC(=O)OCC",       # 1: ethyl butyrate
    "CCC(=O)OCCC",       # 2: propyl propionate
    "CC(=O)OCCCC",       # 3: butyl acetate
    "CC(C)CCC(=O)O",     # 4: 4-methylpentanoic acid
    # Family 1: C5H10O2 (5 isomers)
    "CCCCC(=O)O",        # 5: pentanoic acid
    "CCC(=O)OCC",        # 6: ethyl propionate
    "CC(=O)OCCC",        # 7: propyl acetate
    "COC(=O)CCC",        # 8: methyl butyrate
    "CC(C)CC(=O)O",      # 9: isovaleric acid
]


@pytest.fixture(scope="module")
def toy_world(tmp_path_factory):
    """Build tiny MolStore + PackedSpectra + synthetic multi-bag fixtures once per module (<0.5s)."""
    root = tmp_path_factory.mktemp("v33_joint_e2e")
    store_dir = root / "molstore"
    build_store(TOY_SMILES, store_dir, workers=1, chunk=16)
    ms = MolStore(store_dir)
    toy_spec = ToySpectra(ms, np.random.default_rng(2026))
    packed = PackedSpectra.build(toy_spec, max_peaks=16, features=False)
    adducts = list(toy_spec.adducts.names)

    # ToySpectra emits len(adducts) scans per molecule in order (sid = mol_idx * n_adducts + a).
    n_add = len(adducts)
    scans_per_mol: list[list[int]] = [[] for _ in range(len(TOY_SMILES))]
    for sid in range(len(packed.kept)):
        if bool(packed.kept[sid]):
            m_i = sid // n_add
            if 0 <= m_i < len(TOY_SMILES):
                scans_per_mol[m_i].append(sid)

    rng = np.random.default_rng(42)

    def _make_bag(
        cands: list[int],
        fids: list[int],
        truth_pos: int,
        bag_formula: str,
        ik_prefix: str,
        *,
        with_templates: bool = True,
    ) -> JointBagSpec:
        truth_mol = cands[truth_pos]
        sids = np.asarray(scans_per_mol[truth_mol][:2], dtype=np.int64)
        k_b = len(cands)
        ctx = rng.normal(0.0, 1.0, size=(k_b, 8)).astype(np.float32)
        ctx[:, 0] = (rng.random(k_b) < 0.25).astype(np.float32)  # is_c3
        phys_ex = rng.normal(0.0, 0.5, size=(k_b, 4)).astype(np.float32)
        tmpls = (
            [
                TemplateSpectrum(
                    mz=np.array([57.07, 73.03, 87.04, 101.06], dtype=np.float64),
                    intensity=np.array([0.8, 1.0, 0.5, 0.3], dtype=np.float32),
                    precursor_mz=float(packed.precursor_mz[sids[0]]),
                    sim=0.82,
                    sketch=rng.normal(0.0, 0.4, size=(4, 16)).astype(np.float32),
                )
            ]
            if with_templates
            else None
        )
        return JointBagSpec(
            cand_mc_rows=np.asarray(cands, dtype=np.int64),
            formula_ids=np.asarray(fids, dtype=np.int64),
            scan_ids=sids,
            target=truth_pos,
            cand_ik14=tuple(f"{ik_prefix}_{m:02d}" for m in cands),
            bag_formula=bag_formula,
            owner_id=f"owner_{truth_mol}",
            cand_phys_extra=phys_ex,
            ctx_feat=ctx,
            templates=tmpls,
        )

    # 4 bags (2 sharing C6H12O2, 2 sharing C5H10O2) with 6 mixed-formula union candidates each!
    bags = [
        _make_bag([0, 1, 2, 3, 5, 6], [0, 0, 0, 0, 1, 1], 0, "C6H12O2", "IK14"),
        _make_bag([1, 2, 3, 4, 6, 7], [0, 0, 0, 0, 1, 1], 0, "C6H12O2", "IK14"),
        _make_bag([5, 6, 7, 8, 0, 1], [1, 1, 1, 1, 0, 0], 0, "C5H10O2", "IK14"),
        _make_bag([6, 7, 8, 9, 1, 2], [1, 1, 1, 1, 0, 0], 0, "C5H10O2", "IK14"),
    ]
    return {
        "root": root,
        "store_dir": store_dir,
        "ms": ms,
        "packed": packed,
        "adducts": adducts,
        "bags": bags,
    }


def _make_joint_model(
    n_adducts: int,
    *,
    k_total: int = 6,
    k_grad: int = 3,
    frag_post_dim: int = 16,
    dropout: float = 0.0,
    prior_clear_prob: float = 0.0,
    freeze_forward: bool = False,
    freeze_gnn_embed: bool = False,
    identical_numerics: bool = True,
    context_mode: str = "dual_stream",
    seed: int = 123,
) -> JointForwardPairformerV33:
    torch.manual_seed(seed)
    fwd_cfg = PhysicsV5Config(
        d_model=24,
        n_layers=1,
        n_heads=4,
        attn_pool_heads=2,
        n_adducts=n_adducts,
        library=False,
        noise_gate="peak",
        noise_dim=24,
        noise_layers=1,
        d_pair=24,
        frag_layers=1,
        frag_heads=4,
        frag_cascade=True,
        frag_cascade_dag="hybrid",
        n_energies=3,
        no_ce_quadrature=True,
        learned_stepped_weights=True,
        denoise_mode="raw",
        use_latent_ce=False,
        items_mode="v10_64",
        use_local_fg=True,
        stepped_weight_mlp=True,
        energy_before_hidden=True,
        checkpoint_cascade=False,
        checkpoint_energies=False,
    )
    fwd = ForwardPhysicsV5(fwd_cfg)
    pf_cfg = BilateralPairformerConfig(
        d_model=24,
        n_layers=1,
        n_heads=4,
        d_ff=48,
        dropout=dropout,
        max_obs_peaks=16,
        max_absent_peaks=8,
        sketch_dim=16,
        frag_post_dim=frag_post_dim,
        cand_phys_dim=8,
        ctx_dim=8,
        context_mode=context_mode,
        prior_clear_prob=prior_clear_prob,
        use_template_track=True,
        use_absent_peaks=True,
    )
    j_cfg = JointForwardPairformerConfig(
        k_total=k_total,
        k_grad=k_grad,
        frag_post_dim=frag_post_dim,
        identical_numerics=identical_numerics,
        freeze_forward=freeze_forward,
        freeze_gnn_embed=freeze_gnn_embed,
        max_scans_per_bag=2,
        max_obs_peaks=16,
        max_absent_peaks=8,
        max_templates=2,
        max_tmpl_peaks=8,
    )
    model = JointForwardPairformerV33(fwd, pf_cfg, j_cfg)
    # Perturb zero-init residual gates/heads slightly so every branch actively contributes during tests.
    gen = torch.Generator().manual_seed(seed + 999)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if any(
                name.endswith(sfx)
                for sfx in (
                    "head_out.weight",
                    "ctx_fc2.weight",
                    "res_gate",
                    "local_fg_item_gate.2.weight",
                    "film.weight",
                )
            ):
                p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.05)
    return model


# ---------------------------------------------------------------------------
# 1. Bitwise Identity (max_abs_diff == 0.0) Between K_grad and K_nograd
# ---------------------------------------------------------------------------


def test_bitwise_identical_k_grad_vs_k_nograd(toy_world) -> None:
    """CRITICAL RED-TEAM #1: K_grad and K_nograd MUST be bitwise identical (max_abs_diff == 0.0)."""
    ms, packed, bags = toy_world["ms"], toy_world["packed"], toy_world["bags"]
    model = _make_joint_model(len(toy_world["adducts"]), k_total=6, k_grad=3, frag_post_dim=16)

    inst_mc = np.repeat(bags[0].cand_mc_rows, len(bags[0].scan_ids))
    inst_sid = np.tile(bags[0].scan_ids, len(bags[0].cand_mc_rows))
    batch, matching, meta = pack_mol_scan_instances(ms, packed, inst_mc, inst_sid, torch.device("cpu"))
    n_inst = meta["n_inst"]
    a_inst = torch.arange(n_inst, dtype=torch.long)
    a_mz = torch.linspace(70.0, 140.0, n_inst, dtype=torch.float64)

    with torch.enable_grad():
        out_grad = score_bag_candidates_differentiable(
            model.forward_model,
            batch,
            matching,
            edges=meta["edges_cap"],
            frag_post_proj=model.frag_post_proj,
            frag_post_dim=16,
            identical_numerics=True,
            absent_inst=a_inst,
            absent_mz=a_mz,
        )

    with torch.no_grad():
        out_nograd = score_bag_candidates_differentiable(
            model.forward_model,
            batch,
            matching,
            edges=meta["edges_cap"],
            frag_post_proj=model.frag_post_proj,
            frag_post_dim=16,
            identical_numerics=True,
            absent_inst=a_inst,
            absent_mz=a_mz,
        )

    checked_keys = (
        "ll_fwd",
        "ll_obs",
        "unmatched_mass",
        "smooth_log_m",
        "obs_peak_ll",
        "obs_peak_explained",
        "obs_peak_llr",
        "obs_peak_matched",
        "obs_p_pred",
        "obs_attrib_6",
        "obs_h_post",
        "absent_p_pred",
        "absent_peak_ll",
        "absent_attrib_6",
        "absent_h_post",
    )
    for k in checked_keys:
        assert k in out_grad and k in out_nograd
        diff = (out_grad[k].detach() - out_nograd[k].detach()).abs().max().item()
        assert diff == 0.0, f"Bitwise parity FAILED on {k}: max_abs_diff={diff}"

    # Verify built-in audit_k_grad_numerics_parity passes with exact 0.0 diff & AUROC <= 0.52!
    parity = audit_k_grad_numerics_parity(model, bags[:2], ms, packed, max_auroc=0.52)
    assert parity["max_abs_diff"] == 0.0
    assert parity["probe_auroc"] <= 0.52
    assert parity["passed"] is True


# ---------------------------------------------------------------------------
# 2. End-to-End Gradient Flow Into Forward GNN, Cascade DAG & Local FG Weights
# ---------------------------------------------------------------------------


def test_end_to_end_gradient_flow_into_forward_gnn_cascade_and_local_fg(toy_world) -> None:
    """Listwise loss from Pairformer MUST flow finite non-zero gradients into Forward GNN, cascade & local FG."""
    ms, packed, bags = toy_world["ms"], toy_world["packed"], toy_world["bags"]
    model = _make_joint_model(len(toy_world["adducts"]), k_total=6, k_grad=4, frag_post_dim=16)
    model.train()

    gen = torch.Generator().manual_seed(7)
    out = model(bags[:2], ms, packed, generator=gen, return_debug=True)
    # w_aux_nll=0 and w_l2sp=0 -> gradients into Forward come PURELY from BilateralPairformerV33's listwise loss!
    loss, _ = joint_v33_loss(out, w_phys=1.0, w_sf=0.5, w_aux_nll=0.0, w_l2sp=0.0)
    loss.backward()

    required_groups = {
        "forward_gnn": "forward_model.mol.",
        "forward_cascade": "forward_model.frag_set.",
        "forward_local_fg_frag": "forward_model.local_fg_frag_mlp.",
        "forward_local_fg_gate": "forward_model.local_fg_item_gate.",
        "forward_item_out": "forward_model.item_out.",
        "forward_energy_cond": "forward_model.energy_cond.",
        "frag_post_proj": "frag_post_proj.",
        "pairformer_trunk": "pairformer.layers.0.",
        "pairformer_in_proj": "pairformer.in_proj.",
        "pairformer_stream_b": "pairformer.stream_b.",
    }
    for label, prefix in required_groups.items():
        grads = []
        for name, p in model.named_parameters():
            if name.startswith(prefix) and p.requires_grad:
                assert p.grad is not None, f"Missing grad on {name} ({label})"
                assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name} ({label})"
                grads.append(float(p.grad.abs().max().item()))
        assert grads and max(grads) > 0.0, f"Zero gradient on {label} ({prefix})"

    # Also verify --freeze-gnn-embed freezes GNN embeddings cleanly while keeping cascade/head trainable.
    model_f = _make_joint_model(len(toy_world["adducts"]), k_total=6, k_grad=4, frag_post_dim=16, freeze_gnn_embed=True)
    model_f.train()
    out_f = model_f(bags[:2], ms, packed, generator=torch.Generator().manual_seed(7))
    loss_f, _ = joint_v33_loss(out_f, w_phys=1.0, w_sf=0.5, w_aux_nll=0.0, w_l2sp=0.0)
    loss_f.backward()
    for name, p in model_f.forward_model.named_parameters():
        if name.startswith(("mol.atom_emb.", "mol.bond_bias.", "mol.spd_bias.")):
            assert not p.requires_grad and p.grad is None
    cascade_grads = [
        float(p.grad.abs().max().item())
        for n, p in model_f.forward_model.named_parameters()
        if n.startswith("frag_set.") and p.grad is not None
    ]
    assert cascade_grads and max(cascade_grads) > 0.0


# ---------------------------------------------------------------------------
# 3. Zero Grad on K_nograd, Exact Grad on K_grad & Zero Stream-A ctx_feat Leak
# ---------------------------------------------------------------------------


def test_hybrid_k_nograd_zero_grad_and_stream_a_zero_ctx_sensitivity(toy_world) -> None:
    """Verify ZERO grad flows through K_nograd candidates, exact grad on K_grad, and 0.0 Stream-A ctx sensitivity."""
    ms, packed, bags = toy_world["ms"], toy_world["packed"], toy_world["bags"]
    model = _make_joint_model(len(toy_world["adducts"]), k_total=6, k_grad=3, frag_post_dim=16, context_mode="dual_stream")
    model.train()

    gen = torch.Generator().manual_seed(19)
    out = model(bags[:2], ms, packed, generator=gen, return_debug=True)
    is_kg = out["is_in_k_grad"]
    assert int(is_kg[0].sum().item()) == 3
    assert int(is_kg[1].sum().item()) == 3

    # Backward ONLY from K_nograd slots of Forward's ll_fwd / frag_post -> MUST produce EXACT 0.0 grad on Forward!
    nograd_mask = out["cand_valid"] & (~is_kg)
    assert bool(nograd_mask.any())
    loss_ng = (out["ll_fwd"] * nograd_mask.float()).sum() + (out["frag_post"] * nograd_mask[:, :, None, None].float()).sum()
    loss_ng.backward(retain_graph=True)
    for name, p in model.forward_model.named_parameters():
        if p.grad is not None:
            assert p.grad.abs().max().item() == 0.0, f"Unexpected non-zero grad on {name} from K_nograd!"

    # Backward from K_grad slots -> MUST produce non-zero finite grad on Forward!
    model.zero_grad(set_to_none=True)
    loss_g = (out["ll_fwd"] * is_kg.float()).sum() + (out["frag_post"] * is_kg[:, :, None, None].float()).sum()
    loss_g.backward()
    fwd_max_g = max(float(p.grad.abs().max().item()) for p in model.forward_model.parameters() if p.grad is not None)
    assert fwd_max_g > 0.0

    # Exact 0.0 Stream-A (ll_phys, delta_phys) sensitivity to arbitrarily mutating ctx_feat!
    model.eval()
    bags_mut = [
        JointBagSpec(
            cand_mc_rows=b.cand_mc_rows,
            formula_ids=b.formula_ids,
            scan_ids=b.scan_ids,
            target=b.target,
            cand_ik14=b.cand_ik14,
            bag_formula=b.bag_formula,
            cand_phys_extra=b.cand_phys_extra,
            ctx_feat=np.full_like(b.ctx_feat, 7.5) if b.ctx_feat is not None else None,
            templates=b.templates,
        )
        for b in bags[:2]
    ]
    with torch.no_grad():
        o1 = model(bags[:2], ms, packed)
        o2 = model(bags_mut, ms, packed)
    assert (o1["ll_phys"] - o2["ll_phys"]).abs().max().item() == 0.0
    assert (o1["delta_phys"] - o2["delta_phys"]).abs().max().item() == 0.0
    assert (o1["delta_ctx"] - o2["delta_ctx"]).abs().max().item() > 1e-4


# ---------------------------------------------------------------------------
# 4. Dynamic K_grad Selector, L2-SP Anchor & All Red-Team Audits
# ---------------------------------------------------------------------------


def test_dynamic_k_grad_selector_l2sp_and_red_team_audits(toy_world) -> None:
    """Verify dynamic K_grad selection, L2-SP GNN multiplier, k_grad leak probe, rival bias & joint swap."""
    ms, packed, bags = toy_world["ms"], toy_world["packed"], toy_world["bags"]
    model = _make_joint_model(len(toy_world["adducts"]), k_total=6, k_grad=3, frag_post_dim=16)

    # 1. Dynamic label-blind K_grad selector (ensure_truth MUST be forbidden!)
    ll_ng = torch.tensor([[5.0, 4.0, 3.0, 2.0, 1.0, 0.0]], dtype=torch.float32)
    cv = torch.ones((1, 6), dtype=torch.bool)
    tgt = torch.tensor([5], dtype=torch.long)  # lowest-scoring candidate
    sel_lb = select_k_grad_indices(
        ll_ng, cv, k_grad=3, k_top_frac=0.67, truth_policy="label_blind", target=tgt, generator=torch.Generator().manual_seed(1)
    )
    assert int(sel_lb.sum().item()) == 3
    assert bool(sel_lb[0, 0]) and bool(sel_lb[0, 1])  # top-2 selected

    with pytest.raises(ValueError, match="label_blind"):
        select_k_grad_indices(
            ll_ng, cv, k_grad=3, k_top_frac=0.67, truth_policy="ensure_truth", target=tgt, generator=torch.Generator().manual_seed(1)
        )
    with pytest.raises(ValueError, match="label_blind"):
        JointForwardPairformerConfig(k_grad_truth_policy="ensure_truth")

    # 2. audit_k_grad_leak: exact 0.50 on identical paired features & catches leaking features!
    rng = np.random.default_rng(123)
    base_x = rng.normal(0.0, 1.0, size=(80, 6))
    x_clean = np.concatenate((base_x, base_x), axis=0)
    y_split = np.concatenate((np.ones(80, dtype=bool), np.zeros(80, dtype=bool)))
    g_pair = np.concatenate((np.arange(80), np.arange(80)))
    res_clean = audit_k_grad_leak(x_clean, y_split, group_ids=g_pair, max_auroc=0.52)
    assert res_clean["passed"] is True and res_clean["cv_auroc"] == pytest.approx(0.5, abs=1e-6)

    x_leak = x_clean.copy()
    x_leak[:80, 0] += 1.0  # simulated kernel rounding bias on K_grad!
    res_leak = audit_k_grad_leak(x_leak, y_split, group_ids=g_pair, max_auroc=0.52)
    assert res_leak["passed"] is False and res_leak["cv_auroc"] > 0.70

    # 3. ForwardL2SPAnchor with separate GNN multiplier
    anchor = ForwardL2SPAnchor(model.forward_model, gnn_mult=5.0)
    assert anchor.loss().item() == 0.0
    with torch.no_grad():
        for p in model.forward_model.mol.parameters():
            p.add_(0.01)
    assert anchor.loss().item() > 0.0
    drift = anchor.relative_drift()
    assert drift["rel_l2_drift_gnn"] > 0.0 and drift["rel_l2_drift_head"] == 0.0

    # 4. audit_joint_same_formula_swap (FULL JOINT Forward + Pairformer re-run on BOTH ll_phys & ll_total!)
    swap_res = audit_joint_same_formula_swap(model, bags, ms, packed, max_auroc=0.52, n_perms=2, seed=7, batch_size=2)
    assert swap_res["status"] == "ok"
    assert swap_res["n_matched_bags"] == 4
    assert 0.0 <= swap_res["overall_auroc"] <= 1.0
    assert 0.0 <= swap_res["same_formula_auroc"] <= 1.0
    for head_k in ("ll_phys", "ll_total"):
        assert head_k in swap_res
        assert 0.0 <= swap_res[head_k]["same_formula_auroc"] <= 1.0
        assert swap_res[head_k]["ci95_lo"] <= swap_res[head_k]["ci95_hi"]

    # 5. audit_train_truth_rival_bias: clean vs deliberately biased (>0.15 nats)
    # Mark IK14_01 and IK14_06 as training truths; val bags 0 & 2 have both seen (01/06) and unseen (02,03 / 07,08) SF rivals!
    train_ik14s = {"IK14_01", "IK14_06"}
    bias_live = audit_train_truth_rival_bias(model, bags, ms, packed, train_ik14s, max_bias_nats=0.15, batch_size=2)
    assert bias_live["n_compared_bags"] >= 2

    # Synthetic score override with +0.50 nat memorization bias on training-truth rivals MUST be caught!
    biased_scores = [
        np.array([0.0, 0.50, 0.0, 0.0, 0.0, 0.50], dtype=np.float32),
        np.array([0.0, 0.0, 0.0, 0.0, 0.50, 0.0], dtype=np.float32),
        np.array([0.0, 0.50, 0.0, 0.0, 0.0, 0.50], dtype=np.float32),
        np.array([0.0, 0.0, 0.0, 0.0, 0.50, 0.0], dtype=np.float32),
    ]
    bias_caught = audit_train_truth_rival_bias(
        model, bags, ms, packed, train_ik14s, max_bias_nats=0.15, score_override=biased_scores
    )
    assert bias_caught["passed"] is False and bias_caught["mean_bag_bias_nats"] >= 0.49


# ---------------------------------------------------------------------------
# 5. Serve Parity: eval() + no_grad() Over All K_total == Training Forward (0.0!)
# ---------------------------------------------------------------------------


def test_serve_parity_exact_zero_diff(toy_world) -> None:
    """Serve parity: joint_model.eval() + torch.no_grad() over all K_total matches training forward with 0.0 diff."""
    ms, packed, bags = toy_world["ms"], toy_world["packed"], toy_world["bags"]
    model = _make_joint_model(
        len(toy_world["adducts"]),
        k_total=6,
        k_grad=6,
        frag_post_dim=16,
        dropout=0.0,
        prior_clear_prob=0.0,
        identical_numerics=True,
    )

    model.train()
    with torch.enable_grad():
        out_train = model(bags[:2], ms, packed)

    model.eval()
    with torch.no_grad():
        out_serve = model(bags[:2], ms, packed)

    for key in ("ll_total", "ll_phys", "delta_phys", "delta_ctx", "ll_fwd"):
        diff = (out_train[key].detach() - out_serve[key].detach()).abs().max().item()
        assert diff == 0.0, f"Serve parity FAILED on {key}: max_abs_diff={diff}"

    # Also verify hybrid K_grad=3 vs eval() over all K_total=6 is BITWISE IDENTICAL (exact 0.0)!
    model.train()
    with torch.enable_grad():
        out_hybrid = model(bags[:2], ms, packed, k_grad_override=3, generator=torch.Generator().manual_seed(5))
    for key in ("ll_total", "ll_phys", "ll_fwd"):
        diff_h = (out_hybrid[key].detach() - out_serve[key].detach()).abs().max().item()
        assert diff_h == 0.0, f"Hybrid vs Serve mismatch on {key}: max_abs_diff={diff_h}"


# ---------------------------------------------------------------------------
# 6. End-to-End 2-Step Trainer Smoke Test (Joint AND --freeze-forward)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prefetch", [False, True])
def test_train_joint_v33_two_step_smoke_joint_and_frozen(toy_world, tmp_path: Path, prefetch, monkeypatch) -> None:
    """2-step end-to-end smoke test of train_joint_v33.py in BOTH joint and --freeze-forward modes."""
    ms, packed, bags = toy_world["ms"], toy_world["packed"], toy_world["bags"]

    # Save pretrained ForwardPhysicsV5 checkpoint (with valid oof_exclusion metadata), PackedSpectra, and disjoint train/val shards.
    fwd_model = _make_joint_model(len(toy_world["adducts"]), k_total=6, k_grad=3, frag_post_dim=16).forward_model
    fwd_ckpt = tmp_path / "fwd_pretrain.pt"
    torch.save(
        {
            "config": asdict(fwd_model.cfg),
            "step": 100,
            "weights": fwd_model.state_dict(),
            "oof_exclusion": {
                "split_mode": "skeleton_disjoint_v1",
                "excluded_folds": [2, 3],
                "n_skeleton_folds": 4,
                "ik14_overlap": 0,
                "skel_overlap": 0,
            },
        },
        fwd_ckpt,
    )
    spec_path = tmp_path / "spectra.pt"
    torch.save(packed, spec_path)

    # Disjoint train (owners 0, 5; fold 0) vs val (owners 1, 6; fold 2 — inside Forward's excluded_folds [2, 3]).
    def _with_fold(b: JointBagSpec, fid: int) -> JointBagSpec:
        return JointBagSpec(
            cand_mc_rows=b.cand_mc_rows,
            formula_ids=b.formula_ids,
            scan_ids=b.scan_ids,
            target=b.target,
            cand_ik14=b.cand_ik14,
            bag_formula=b.bag_formula,
            owner_id=b.owner_id,
            fold_id=fid,
            cand_phys_extra=b.cand_phys_extra,
            ctx_feat=b.ctx_feat,
            templates=b.templates,
        )

    train_bags = [_with_fold(bags[0], 0), _with_fold(bags[2], 0)]
    val_bags = [_with_fold(bags[1], 2), _with_fold(bags[3], 2)]
    train_path = tmp_path / "train_bags.pt"
    val_path = tmp_path / "val_bags.pt"
    torch.save({"bags": train_bags}, train_path)
    torch.save({"bags": val_bags}, val_path)
    truth_ik_file = tmp_path / "pretrain_truth_ik14.txt"
    truth_ik_file.write_text("IK14_00\nIK14_02\nIK14_05\nIK14_07\n", encoding="utf-8")
    iso_dir = tmp_path / "isomers_smoke"
    iso_dir.mkdir()
    np.save(iso_dir / "ik14.npy", np.asarray([f"IK14_{i:02d}".encode("ascii") for i in range(10)], dtype="S14"))
    np.save(iso_dir / "skel.npy", np.arange(100, 110, dtype=np.uint64))

    base_args = [
        "--forward-ckpt", str(fwd_ckpt),
        "--mol-store", str(toy_world["store_dir"]),
        "--spectra-store", str(spec_path),
        "--train-bags", str(train_path),
        "--val-bags", str(val_path),
        "--train-truth-ik14-file", str(truth_ik_file),
        "--isomers-dir", str(iso_dir),
        "--allow-in-sample-forward-train",
        "--k-total", "4",
        "--k-grad", "2",
        "--max-scans-per-bag", "1",
        "--frag-post-dim", "16",
        "--d-model", "16",
        "--n-layers", "1",
        "--n-heads", "4",
        "--d-ff", "32",
        "--sketch-dim", "16",
        "--cand-phys-dim", "8",
        "--ctx-dim", "8",
        "--max-obs-peaks", "12",
        "--max-absent-peaks", "4",
        "--batch-size", "1",
        "--grad-accum", "1",
        "--val-batch-size", "2",
        "--epochs", "1",
        "--max-steps", "2",
        "--warmup-steps", "1",
        "--fwd-gnn-lr", "1e-3",
        "--fwd-head-lr", "3e-3",
        "--pairformer-lr", "1e-3",
        "--muon-lr", "5e-3",
        "--device", "cpu",
        "--no-bf16",
        "--swap-n-perms", "1",
        "--log-every", "1",
    ]

    if prefetch:
        base_args += ["--async-pack-workers", "2", "--prefetch-depth", "2", "--max-cand-scans", "4", "--validate-final-only"]

    packed_calls = []
    orig_forward = JointForwardPairformerV33.forward

    def traced_forward(self, *args, **kwargs):
        if self.training and "prepacked_all" in kwargs:
            packed_calls.append(kwargs["prepacked_all"] is not None)
        return orig_forward(self, *args, **kwargs)

    monkeypatch.setattr(JointForwardPairformerV33, "forward", traced_forward)

    # (A) Joint End-to-End mode: BOTH Forward and Pairformer weights MUST update!
    out_joint = tmp_path / "run_joint"
    summary_joint = joint_trainer.main(
        base_args
        + [
            "--profile-serve-latency",
            "--profile-warmup", "0",
            "--profile-repeats", "1",
            "--out-dir", str(out_joint),
        ]
    )
    assert summary_joint["final_step"] == 2
    assert (out_joint / "last.pt").exists()
    assert (out_joint / "summary.json").exists()
    assert "serve_latency" in summary_joint and summary_joint["serve_latency"]["ms_per_bag"] > 0.0
    last_j = torch.load(out_joint / "last.pt", map_location="cpu", weights_only=False)
    val_j = summary_joint["history"][0]["val"]
    assert last_j["training_args"] == summary_joint["training_args"]
    assert last_j["training_args"]["async_pack_workers"] == (2 if prefetch else 0)
    assert last_j["training_args"]["validate_final_only"] is prefetch
    assert not last_j["training_args"]["freeze_forward"]
    if (out_joint / "best.pt").is_file():
        best_j = torch.load(out_joint / "best.pt", map_location="cpu", weights_only=False)
        assert best_j["training_args"] == last_j["training_args"]
    assert val_j["k_grad_probe_auc"]["max_abs_diff"] == 0.0
    assert val_j["k_grad_probe_auc"]["passed"] is True
    assert "joint_sf_swap" in val_j and "train_truth_rival_bias" in val_j
    # Verify Forward weights actually moved during joint training!
    fwd_sd_orig = fwd_model.state_dict()
    fwd_drift_joint = max(
        float((last_j["model_state_dict"][f"forward_model.{k}"] - v).abs().max().item())
        for k, v in fwd_sd_orig.items()
        if v.is_floating_point()
    )
    assert fwd_drift_joint > 0.0, "Forward weights did not update in joint mode!"

    # (B) --freeze-forward mode: Forward weights MUST change by EXACT 0.0 while Pairformer updates!
    out_frozen = tmp_path / "run_frozen"
    summary_frozen = joint_trainer.main(base_args + ["--freeze-forward", "--out-dir", str(out_frozen)])
    assert summary_frozen["final_step"] == 2
    assert summary_frozen["freeze_forward"] is True
    assert packed_calls == [prefetch] * 4
    last_f = torch.load(out_frozen / "last.pt", map_location="cpu", weights_only=False)
    assert last_f["training_args"] == summary_frozen["training_args"]
    assert last_f["training_args"]["freeze_forward"]
    fwd_drift_frozen = max(
        float((last_f["model_state_dict"][f"forward_model.{k}"] - v).abs().max().item())
        for k, v in fwd_sd_orig.items()
        if v.is_floating_point()
    )
    assert fwd_drift_frozen == 0.0, f"Frozen forward weights drifted by {fwd_drift_frozen}!"

    # Also verify optimizer bundle parameter partitioning covers 100% of trainable params with zero duplicates!
    m_check = _make_joint_model(len(toy_world["adducts"]), k_total=6, k_grad=3, frag_post_dim=16)
    opt_b = build_joint_v33_optimizers(m_check, optim="normuon", compile_muon=False)
    grouped = [p for opt in opt_b.optimizers for g in opt.param_groups for p in g["params"]]
    trainable = [p for p in m_check.parameters() if p.requires_grad]
    assert len(grouped) == len(trainable) and len({id(p) for p in grouped}) == len(trainable)


# ---------------------------------------------------------------------------
# 7. Dedicated Tests for All 7 Security / Leak Audit Fixes
# ---------------------------------------------------------------------------


def _clone_bag(
    b: JointBagSpec,
    *,
    owner_id: str | None = None,
    cand_ik14: tuple[str, ...] | None = None,
    fold_id: int | None = None,
    bag_formula: str | None = None,
    ctx_feat: np.ndarray | None = None,
) -> JointBagSpec:
    return JointBagSpec(
        cand_mc_rows=b.cand_mc_rows,
        formula_ids=b.formula_ids,
        scan_ids=b.scan_ids,
        target=b.target,
        cand_ik14=cand_ik14 if cand_ik14 is not None else b.cand_ik14,
        bag_formula=bag_formula if bag_formula is not None else b.bag_formula,
        owner_id=owner_id if owner_id is not None else b.owner_id,
        fold_id=fold_id if fold_id is not None else b.fold_id,
        weight=b.weight,
        cand_phys_extra=b.cand_phys_extra,
        ctx_feat=ctx_feat if ctx_feat is not None else b.ctx_feat,
        is_gen=b.is_gen,
        templates=b.templates,
    )


def test_finding1_owner_ik14_skeleton_and_forward_ckpt_disjointness(toy_world, tmp_path: Path) -> None:
    """Finding 1 (hardened): Fail-closed owner/ik14/skeleton/panel/train-fold/val-fold disjointness."""
    import json

    bags = toy_world["bags"]
    iso_dir = tmp_path / "isomers_tiny"
    iso_dir.mkdir()
    np.save(iso_dir / "ik14.npy", np.asarray([b"AAAAAAAAAAAAAA", b"GGGGGGGGGGGGGG", b"ZZZZZZZZZZZZZZ"], dtype="S14"))
    np.save(iso_dir / "skel.npy", np.asarray([1001, 2002, 3003], dtype=np.uint64))

    fwd_ckpt_ok = tmp_path / "fwd_oof.pt"
    torch.save(
        {
            "config": {},
            "oof_exclusion": {
                "split_mode": "skeleton_disjoint_v1",
                "excluded_folds": [2, 3],
                "n_skeleton_folds": 4,
                "ik14_overlap": 0,
                "skel_overlap": 0,
            },
        },
        fwd_ckpt_ok,
    )
    fwd_ckpt_nometa = tmp_path / "fwd_nometa.pt"
    torch.save({"config": {}}, fwd_ckpt_nometa)

    tr_oof = [_clone_bag(bags[0], owner_id="own_tr_0", cand_ik14=("AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC", "DDDDDDDDDDDDDD", "EEEEEEEEEEEEEE", "FFFFFFFFFFFFFF"), fold_id=3)]
    tr_insample = [_clone_bag(tr_oof[0], fold_id=0)]
    va_clean = [_clone_bag(bags[1], owner_id="own_va_1", cand_ik14=("GGGGGGGGGGGGGG", "HHHHHHHHHHHHHH", "IIIIIIIIIIIIII", "JJJJJJJJJJJJJJ", "KKKKKKKKKKKKKK", "LLLLLLLLLLLLLL"), fold_id=2)]

    # 1a. Clean OOF-disjoint split (train fold 3, val fold 2, both excluded from Forward) passes with skeleton_checked=True!
    rep = joint_trainer.verify_joint_split_and_forward_ckpt_disjointness(
        tr_oof, va_clean, fwd_ckpt_ok, isomers_dir=iso_dir
    )
    assert rep["owner_overlap"] == 0 and rep["ik14_overlap"] == 0 and rep["skeleton_checked"] is True
    assert rep["val_exclusion_status"] == "verified_oof_fold_excluded"

    # 1b. Empty owner_id or missing cand_ik14 MUST fail closed!
    with pytest.raises(RuntimeError, match="empty owner_id"):
        joint_trainer.verify_joint_split_and_forward_ckpt_disjointness(
            [_clone_bag(tr_oof[0], owner_id="")], va_clean, fwd_ckpt_ok, isomers_dir=iso_dir
        )
    with pytest.raises(RuntimeError, match="missing cand_ik14"):
        b_no_ik = JointBagSpec(
            cand_mc_rows=tr_oof[0].cand_mc_rows,
            formula_ids=tr_oof[0].formula_ids,
            scan_ids=tr_oof[0].scan_ids,
            target=tr_oof[0].target,
            cand_ik14=None,
            owner_id="own_tr_noik",
            fold_id=3,
        )
        joint_trainer.verify_joint_split_and_forward_ckpt_disjointness([b_no_ik], va_clean, fwd_ckpt_ok, isomers_dir=iso_dir)

    # 1c. Missing/none --isomers-dir MUST fail closed unless allow_unverified_forward_ckpt=True!
    with pytest.raises(RuntimeError, match="skeleton-disjoint"):
        joint_trainer.verify_joint_split_and_forward_ckpt_disjointness(tr_oof, va_clean, fwd_ckpt_ok, isomers_dir="none")
    with pytest.raises(RuntimeError, match="missing ik14.npy"):
        joint_trainer.verify_joint_split_and_forward_ckpt_disjointness(tr_oof, va_clean, fwd_ckpt_ok, isomers_dir=tmp_path / "nonexistent_iso")

    # 1d. Owner overlap & truth ik14 overlap fail closed
    with pytest.raises(RuntimeError, match="owner_id"):
        joint_trainer.verify_joint_split_and_forward_ckpt_disjointness(tr_oof, [_clone_bag(va_clean[0], owner_id="own_tr_0")], fwd_ckpt_ok, isomers_dir=iso_dir)
    with pytest.raises(RuntimeError, match="truth ik14"):
        joint_trainer.verify_joint_split_and_forward_ckpt_disjointness(
            tr_oof,
            [_clone_bag(va_clean[0], cand_ik14=("AAAAAAAAAAAAAA", "HHHHHHHHHHHHHH", "IIIIIIIIIIIIII", "JJJJJJJJJJJJJJ", "KKKKKKKKKKKKKK", "LLLLLLLLLLLLLL"))],
            fwd_ckpt_ok,
            isomers_dir=iso_dir,
        )

    # 1e. Skeleton overlap (different ik14 sharing a non-zero skeleton ID) fails closed!
    np.save(iso_dir / "skel.npy", np.asarray([1001, 1001, 2002], dtype=np.uint64))
    with pytest.raises(RuntimeError, match="overlap"):
        joint_trainer.verify_joint_split_and_forward_ckpt_disjointness(tr_oof, va_clean, fwd_ckpt_ok, isomers_dir=iso_dir)
    np.save(iso_dir / "skel.npy", np.asarray([1001, 2002, 3003], dtype=np.uint64))

    # 1f. Train overlapping Forward training folds fails closed UNLESS allow_in_sample_forward_train=True!
    with pytest.raises(RuntimeError, match="allow-in-sample-forward-train"):
        joint_trainer.verify_joint_split_and_forward_ckpt_disjointness(tr_insample, va_clean, fwd_ckpt_ok, isomers_dir=iso_dir)
    rep_in = joint_trainer.verify_joint_split_and_forward_ckpt_disjointness(
        tr_insample, va_clean, fwd_ckpt_ok, isomers_dir=iso_dir, allow_in_sample_forward_train=True
    )
    assert rep_in["train_folds_in_sample_for_forward"] == [0]

    # 1g. Val fold overlapping Forward training folds ALWAYS fails closed (even with allow_in_sample_forward_train=True)!
    with pytest.raises(RuntimeError, match="overlap Forward checkpoint training folds"):
        joint_trainer.verify_joint_split_and_forward_ckpt_disjointness(
            tr_insample, [_clone_bag(va_clean[0], fold_id=0)], fwd_ckpt_ok, isomers_dir=iso_dir, allow_in_sample_forward_train=True
        )

    # 1h. --val-panel-excluded-in-ckpt MUST verify actual panel ik14+skel coverage (mere eval_excluded_owners > 0 fails closed!)
    fwd_ckpt_fake_panel = tmp_path / "fwd_fake_panel.pt"
    torch.save({"config": {}, "oof_exclusion": {"eval_excluded_owners": 500, "excluded_folds": []}}, fwd_ckpt_fake_panel)
    with pytest.raises(RuntimeError, match="val-panel-excluded-in-ckpt"):
        joint_trainer.verify_joint_split_and_forward_ckpt_disjointness(
            tr_insample, va_clean, fwd_ckpt_fake_panel, isomers_dir=iso_dir, allow_in_sample_forward_train=True, val_panel_excluded_in_ckpt=True
        )

    panel_meta_p = tmp_path / "panel_meta.json"
    panel_meta_p.write_text(json.dumps({"truth_ik14_by_uid": {"q_val": "GGGGGGGGGGGGGG"}}), encoding="utf-8")
    fwd_ckpt_real_panel = tmp_path / "fwd_real_panel.pt"
    torch.save(
        {
            "config": {},
            "oof_exclusion": {
                "eval_excluded_owners": 1,
                "excluded_folds": [],
                "exclude_eval_panels": [str(panel_meta_p)],
            },
        },
        fwd_ckpt_real_panel,
    )
    rep_pan = joint_trainer.verify_joint_split_and_forward_ckpt_disjointness(
        tr_insample, va_clean, fwd_ckpt_real_panel, isomers_dir=iso_dir, allow_in_sample_forward_train=True, val_panel_excluded_in_ckpt=True
    )
    assert rep_pan["val_exclusion_status"] == "verified_eval_panel_excluded"

    # 1i. Missing oof_exclusion metadata fails closed unless allow_unverified_forward_ckpt=True!
    with pytest.raises(RuntimeError, match="no oof_exclusion"):
        joint_trainer.verify_joint_split_and_forward_ckpt_disjointness(tr_oof, va_clean, fwd_ckpt_nometa, isomers_dir=iso_dir)
    rep_ov = joint_trainer.verify_joint_split_and_forward_ckpt_disjointness(
        tr_oof, va_clean, fwd_ckpt_nometa, isomers_dir="none", allow_unverified_forward_ckpt=True
    )
    assert rep_ov["val_exclusion_status"] == "unverified_override"


def test_finding2_score_and_pack_fail_closed_template_exclusions(tmp_path: Path) -> None:
    """Finding 2: score_and_pack_v33_bilateral fails closed on missing truth keys or missing panel_meta.json."""
    import polars as pl
    from casmi.forward.serve_scorer import ServeScanRecord

    class _DummyReflib:
        def eval_exclusions(self, *args, **kwargs):
            return set()

    scans = {
        "q0": [
            ServeScanRecord(
                mz=np.array([57.07, 73.03], dtype=np.float64),
                intensity=np.array([0.8, 1.0], dtype=np.float32),
                precursor_mz=117.09,
                adduct="[M+H]+",
                ce=(20.0,),
            )
        ]
    }
    # Missing truth_key/truth_ik14/truth_aliases MUST raise RuntimeError!
    with pytest.raises(RuntimeError, match="FAIL-CLOSED: cannot resolve truth_key"):
        score_packer.retrieve_templates_for_queries(
            ["q0"],
            scans,
            {"q0": {"is_c1": False}},
            reflib=_DummyReflib(),
            sketch_store=None,  # type: ignore[arg-type]
            is_pretrain=False,
        )

    # Empty truth_ik14 (even if truth_key is set) MUST fail closed!
    with pytest.raises(RuntimeError, match="FAIL-CLOSED: cannot resolve truth_key/truth_ik14"):
        score_packer.retrieve_templates_for_queries(
            ["q0"],
            scans,
            {"q0": {"is_c1": False, "truth_key": "MK0", "truth_ik14": ""}},
            reflib=_DummyReflib(),
            sketch_store=None,  # type: ignore[arg-type]
            is_pretrain=False,
        )

    # If truth_ik14 IS present in reflib.mol_ik14, reflib.key_id() returning None for all truth_keys MUST fail closed!
    class _BrokenKeyIdReflib(_DummyReflib):
        mol_ik14 = np.asarray([b"AAAAAAAAAAAAAA", b"BBBBBBBBBBBBBB"], dtype="S14")

        def key_id(self, mk):
            return None

    with pytest.raises(RuntimeError, match="IS present in reflib.mol_ik14"):
        score_packer.retrieve_templates_for_queries(
            ["q0"],
            scans,
            {"q0": {"is_c1": False, "truth_key": "UNMAPPED_KEY", "truth_ik14": "AAAAAAAAAAAAAA"}},
            reflib=_BrokenKeyIdReflib(),
            sketch_store=None,  # type: ignore[arg-type]
            is_pretrain=False,
        )

    # Missing panel_meta.json when --templates-store is set on an eval slate MUST fail closed!
    slate_p = tmp_path / "eval_slates.parquet"
    pl.DataFrame(
        {
            "query_id": ["q0"],
            "mol_id": [1],
            "metric_key": ["MK0"],
            "smiles": ["CCCCCC(=O)O"],
            "s_ret": [0.9],
            "is_truth": [True],
        }
    ).write_parquet(slate_p)
    fake_ckpt = tmp_path / "dummy_fwd.pt"
    fake_ckpt.write_bytes(b"")
    fake_tmpl = tmp_path / "tmpl_dir"
    fake_tmpl.mkdir()
    out_p = tmp_path / "out.pt"

    # Provide stub sketch/reflib loaders so we reach the eval panel_meta check cleanly without loading reflib_v2.
    class _DummySketchStore:
        n_spectra = 0

    orig_store_cls = score_packer.ReflibV10SketchStore
    import casmi.retrieval.reflib_v2 as reflib_mod

    orig_reflib_cls = reflib_mod.Reflib
    try:
        score_packer.ReflibV10SketchStore = lambda p: _DummySketchStore()  # type: ignore[assignment]
        reflib_mod.Reflib = lambda *a, **kw: _DummyReflib()  # type: ignore[assignment]
        with pytest.raises(RuntimeError, match="requires panel_meta.json"):
            score_packer.main(
                [
                    "--slates", str(slate_p),
                    "--foldA-ckpt", str(fake_ckpt),
                    "--oof-mode", "single",
                    "--templates-store", str(fake_tmpl),
                    "--out-dir", str(tmp_path / "out_dir"),
                    "--device", "cpu",
                ]
            )
    finally:
        score_packer.ReflibV10SketchStore = orig_store_cls
        reflib_mod.Reflib = orig_reflib_cls


def test_finding3_train_bf16_checkpointed_parity_and_forbid_ensure_truth(toy_world) -> None:
    """Finding 3: audit_k_grad_numerics_parity runs in train() + BF16 + gradient checkpointing with exact 0.0 diff; ensure_truth forbidden."""
    ms, packed, bags = toy_world["ms"], toy_world["packed"], toy_world["bags"]
    model = _make_joint_model(len(toy_world["adducts"]), k_total=6, k_grad=3, frag_post_dim=16, dropout=0.1)
    model.forward_model.cfg.checkpoint_energies = True
    model.forward_model.cfg.checkpoint_cascade = True

    res = audit_k_grad_numerics_parity(
        model,
        bags[:2],
        ms,
        packed,
        max_auroc=0.52,
        amp_bf16=True,
    )
    assert res["train_mode_tested"] is True
    assert res["bf16_tested"] is True
    assert res["max_abs_diff"] == 0.0
    assert res["hybrid_max_abs_diff"] == 0.0
    assert res["pre_sub_passed"] is True
    assert res["pre_sub_max_abs_diff"] <= 1e-2
    assert res["passed"] is True

    # Non-vacuous pre-substitution guard in bitwise_value_replace_checked: passes on 1e-7, FAILS on 1e-3 / 0.05!
    ref_t = torch.tensor([1.0, 2.0, -3.0], dtype=torch.float32)
    g_ok = (ref_t + 1e-7).detach().requires_grad_(True)
    aligned, p_abs, p_rel = bitwise_value_replace_checked(ref_t, g_ok, name="ok_test")
    assert torch.equal(aligned, ref_t) and p_abs <= 1e-5 and p_rel <= 1e-3
    aligned.sum().backward()
    assert torch.equal(g_ok.grad, torch.ones_like(ref_t))

    g_bad = (ref_t + 0.05).detach().requires_grad_(True)
    with pytest.raises(RuntimeError, match="pre-substitution"):
        bitwise_value_replace_checked(ref_t, g_bad, name="bad_test")

    g_bad_fp32 = (ref_t + 5e-4).detach().requires_grad_(True)
    with pytest.raises(RuntimeError, match="pre-substitution"):
        bitwise_value_replace_checked(ref_t, g_bad_fp32, name="bad_fp32_test")

    # CLI parser MUST reject --k-grad-truth-policy ensure_truth!
    parser = joint_trainer.build_arg_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "--forward-ckpt", "a.pt",
                "--spectra-store", "b.pt",
                "--train-bags", "c.pt",
                "--out-dir", "d",
                "--k-grad-truth-policy", "ensure_truth",
            ]
        )


def test_finding4_l2sp_non_inert_zero_wd_and_strict_init_ckpt(toy_world, tmp_path: Path) -> None:
    """Finding 4: Unnormalized non-inert L2-SP loss, zero AdamW WD on anchored Forward groups, strict init ckpt load."""
    model = _make_joint_model(len(toy_world["adducts"]), k_total=6, k_grad=3, frag_post_dim=16)
    anchor = ForwardL2SPAnchor(model.forward_model, gnn_mult=5.0)
    assert anchor.loss().item() == 0.0

    # Perturb GNN parameters by 1% relative L2 drift and check exact analytic 0.5 * gnn_mult * ||delta||^2!
    expected_sq = 0.0
    with torch.no_grad():
        for name, p in model.forward_model.named_parameters():
            if name.startswith("mol.") and p.requires_grad:
                delta = 0.01 * p.detach()
                p.add_(delta)
                expected_sq += float(delta.float().pow(2).sum().item())
    loss_l2sp = anchor.loss()
    expected_loss = 0.5 * 5.0 * expected_sq
    assert loss_l2sp.item() == pytest.approx(expected_loss, rel=1e-5)
    assert loss_l2sp.item() > 1e-3, f"L2-SP loss is inert: {loss_l2sp.item()}"

    # Gradient of w_l2sp * anchor.loss() w.r.t. GNN params MUST equal w_l2sp * gnn_mult * delta!
    w_l2sp = 1e-4
    (w_l2sp * loss_l2sp).backward()
    sample_idx = next(i for i, n in enumerate(anchor.names) if n.startswith("mol.") and anchor.params[i].requires_grad)
    sample_p = anchor.params[sample_idx]
    anchor_p0 = anchor.refs[sample_idx]
    expected_grad = w_l2sp * 5.0 * (sample_p.detach() - anchor_p0)
    assert torch.allclose(sample_p.grad, expected_grad, rtol=1e-4, atol=1e-7)

    # Decoupled L2-SP step pulls GNN & head directly toward theta0 (unaffected by AdamW 1/sqrt(v) rescaling)!
    model_dec = _make_joint_model(len(toy_world["adducts"]), k_total=6, k_grad=3, frag_post_dim=16)
    anchor_dec = ForwardL2SPAnchor(model_dec.forward_model, gnn_mult=5.0)
    with torch.no_grad():
        for p in model_dec.forward_model.parameters():
            if p.requires_grad:
                p.add_(0.2)
    gnn_i = next(i for i, is_g in enumerate(anchor_dec.is_gnn) if is_g)
    head_i = next(i for i, is_g in enumerate(anchor_dec.is_gnn) if not is_g)
    gnn_diff_before = (anchor_dec.params[gnn_i].detach() - anchor_dec.refs[gnn_i]).clone()
    head_diff_before = (anchor_dec.params[head_i].detach() - anchor_dec.refs[head_i]).clone()
    step_info = anchor_dec.decoupled_step(w_l2sp=0.5, lr_gnn=0.1, lr_head=0.1)
    assert step_info["alpha_gnn"] == pytest.approx(0.25)
    assert step_info["alpha_head"] == pytest.approx(0.05)
    assert torch.allclose(anchor_dec.params[gnn_i].detach() - anchor_dec.refs[gnn_i], 0.75 * gnn_diff_before, rtol=1e-5, atol=1e-6)
    assert torch.allclose(anchor_dec.params[head_i].detach() - anchor_dec.refs[head_i], 0.95 * head_diff_before, rtol=1e-5, atol=1e-6)
    # Verify CLI defaults: w_l2sp=2.0, l2sp_mode='decoupled'
    d_args = joint_trainer.build_arg_parser().parse_args(["--forward-ckpt", "a.pt", "--spectra-store", "b.pt", "--train-bags", "c.pt", "--out-dir", "d"])
    assert d_args.w_l2sp == pytest.approx(2.0) and d_args.l2sp_mode == "decoupled"

    # build_joint_v33_optimizers with forward_l2sp_active=True MUST set weight_decay=0.0 on ALL Forward groups!
    opt_b = build_joint_v33_optimizers(
        model, optim="adamw", weight_decay=0.01, compile_muon=False, forward_l2sp_active=True
    )
    group_wds = {g["tag"]: g["weight_decay"] for opt in opt_b.optimizers for g in opt.param_groups}
    for k, wd in group_wds.items():
        if k.startswith("fwd_"):
            assert wd == 0.0, f"Anchored Forward group {k} had non-zero weight_decay={wd}!"
    assert group_wds["pf_adam_decay"] == pytest.approx(0.01)

    # --init-joint-ckpt MUST fail closed on mismatched/unexpected keys (strict=True)!
    bad_ckpt = tmp_path / "bad_joint.pt"
    sd_bad = dict(model.state_dict())
    sd_bad["unexpected_bogus_key"] = torch.zeros(1)
    torch.save({"model_state_dict": sd_bad}, bad_ckpt)

    fwd_ckpt = tmp_path / "fwd.pt"
    torch.save({"config": asdict(model.forward_model.cfg), "weights": model.forward_model.state_dict()}, fwd_ckpt)
    spec_p = tmp_path / "spec.pt"
    torch.save(toy_world["packed"], spec_p)
    tr_p = tmp_path / "tr.pt"
    torch.save({"bags": toy_world["bags"][:1]}, tr_p)

    with pytest.raises(RuntimeError, match="Unexpected key"):
        joint_trainer.main(
            [
                "--forward-ckpt", str(fwd_ckpt),
                "--mol-store", str(toy_world["store_dir"]),
                "--spectra-store", str(spec_p),
                "--train-bags", str(tr_p),
                "--init-joint-ckpt", str(bad_ckpt),
                "--isomers-dir", "none",
                "--out-dir", str(tmp_path / "out_bad"),
                "--d-model", "24",
                "--n-layers", "1",
                "--n-heads", "4",
                "--d-ff", "48",
                "--sketch-dim", "16",
                "--frag-post-dim", "16",
                "--cand-phys-dim", "8",
                "--ctx-dim", "8",
                "--max-obs-peaks", "16",
                "--max-absent-peaks", "8",
                "--device", "cpu",
                "--no-bf16",
            ]
        )


def test_finding5_vacuous_audits_fail_closed_and_require_pretrain_truths(toy_world, tmp_path: Path) -> None:
    """Finding 5: Vacuous rival-bias & k_grad audits fail closed (passed=False); val requires pretrain truth ik14s."""
    ms, packed, bags = toy_world["ms"], toy_world["packed"], toy_world["bags"]
    model = _make_joint_model(len(toy_world["adducts"]), k_total=6, k_grad=3, frag_post_dim=16)

    # 5a. Vacuous audit_k_grad_leak (single class / empty) -> status="vacuous", passed=False!
    res_vac_k = audit_k_grad_leak(np.zeros((4, 3), dtype=np.float64), np.ones(4, dtype=bool))
    assert res_vac_k["status"] == "vacuous" and res_vac_k["passed"] is False

    # 5b. Vacuous audit_train_truth_rival_bias (0 matched pairs) -> status="vacuous", passed=False!
    res_vac_b = audit_train_truth_rival_bias(model, bags, ms, packed, train_truth_ik14s=set())
    assert res_vac_b["status"] == "vacuous" and res_vac_b["passed"] is False

    # 5c. train_joint_v33.main with --val-bags and NO pretrain truth ik14 list fails closed!
    iso_dir = tmp_path / "iso_f5"
    iso_dir.mkdir()
    np.save(iso_dir / "ik14.npy", np.asarray([f"IK14_{i:02d}".encode("ascii") for i in range(10)], dtype="S14"))
    np.save(iso_dir / "skel.npy", np.arange(100, 110, dtype=np.uint64))
    fwd_ckpt = tmp_path / "fwd.pt"
    torch.save(
        {
            "config": asdict(model.forward_model.cfg),
            "weights": model.forward_model.state_dict(),
            "oof_exclusion": {"excluded_folds": [2, 3], "n_skeleton_folds": 4, "ik14_overlap": 0, "skel_overlap": 0},
        },
        fwd_ckpt,
    )
    spec_p = tmp_path / "spec.pt"
    torch.save(packed, spec_p)
    tr_p = tmp_path / "tr.pt"
    va_p = tmp_path / "va.pt"
    torch.save({"bags": [_clone_bag(bags[0], fold_id=3)]}, tr_p)
    torch.save({"bags": [_clone_bag(bags[1], fold_id=2)]}, va_p)

    with pytest.raises(RuntimeError, match="requires Forward pretrain truth ik14s"):
        joint_trainer.main(
            [
                "--forward-ckpt", str(fwd_ckpt),
                "--mol-store", str(toy_world["store_dir"]),
                "--spectra-store", str(spec_p),
                "--train-bags", str(tr_p),
                "--val-bags", str(va_p),
                "--isomers-dir", str(iso_dir),
                "--out-dir", str(tmp_path / "out_nopre"),
                "--epochs", "0",
                "--device", "cpu",
                "--no-bf16",
            ]
        )

    # 5d. check_all_validation_gates MUST block best.pt if ANY gate fails or is vacuous!
    good_rep = {
        "k_grad_probe_auc": {"status": "ok", "passed": True, "max_abs_diff": 0.0, "hybrid_max_abs_diff": 0.0, "pre_sub_passed": True, "probe_auroc": 0.5},
        "joint_sf_swap": {
            "status": "ok",
            "passed": True,
            "ll_phys": {"status": "ok", "passed": True, "same_formula_auroc": 0.50},
            "ll_total": {"status": "ok", "passed": True, "same_formula_auroc": 0.51},
        },
        "train_truth_rival_bias": {"status": "ok", "passed": True, "mean_bag_bias_nats": 0.01, "n_compared_bags": 10},
    }
    ok, fails = joint_trainer.check_all_validation_gates(good_rep)
    assert ok is True and fails == []

    # Vacuous rival bias -> blocked!
    bad_vac = {**good_rep, "train_truth_rival_bias": {"status": "vacuous", "passed": False, "n_compared_bags": 0}}
    ok_v, fails_v = joint_trainer.check_all_validation_gates(bad_vac)
    assert ok_v is False and any("train_truth_rival_bias" in f for f in fails_v)

    # Failed ll_total swap -> blocked!
    bad_sw = {
        **good_rep,
        "joint_sf_swap": {
            "status": "failed",
            "passed": False,
            "ll_phys": {"status": "ok", "passed": True, "same_formula_auroc": 0.50},
            "ll_total": {"status": "failed", "passed": False, "same_formula_auroc": 0.72},
        },
    }
    ok_s, fails_s = joint_trainer.check_all_validation_gates(bad_sw)
    assert ok_s is False and any("joint_sf_swap" in f for f in fails_s)

    # End-to-end: with 1 val bag (so joint_sf_swap is vacuous), best.pt MUST NOT be written by default!
    truth_f = tmp_path / "truths.txt"
    truth_f.write_text("IK14_00\nIK14_02\n", encoding="utf-8")
    out_blk = tmp_path / "out_best_blocked"
    summ_blk = joint_trainer.main(
        [
            "--forward-ckpt", str(fwd_ckpt),
            "--mol-store", str(toy_world["store_dir"]),
            "--spectra-store", str(spec_p),
            "--train-bags", str(tr_p),
            "--val-bags", str(va_p),
            "--train-truth-ik14-file", str(truth_f),
            "--isomers-dir", str(iso_dir),
            "--out-dir", str(out_blk),
            "--k-total", "4",
            "--k-grad", "2",
            "--max-scans-per-bag", "1",
            "--frag-post-dim", "16",
            "--d-model", "24",
            "--n-layers", "1",
            "--n-heads", "4",
            "--d-ff", "48",
            "--sketch-dim", "16",
            "--cand-phys-dim", "8",
            "--ctx-dim", "8",
            "--max-obs-peaks", "12",
            "--max-absent-peaks", "4",
            "--batch-size", "1",
            "--grad-accum", "1",
            "--epochs", "1",
            "--max-steps", "1",
            "--device", "cpu",
            "--no-bf16",
            "--swap-n-perms", "1",
        ]
    )
    assert summ_blk["history"][0]["gates_passed"] is False
    assert not (out_blk / "best.pt").exists(), "best.pt MUST NOT be written when validation gates fail/vacuous!"
    assert (out_blk / "last.pt").exists()
    from casmi.v33.validation_gates import checkpoint_gate_failures

    last = torch.load(out_blk / "last.pt", weights_only=False, map_location="cpu")
    assert checkpoint_gate_failures(last) == summ_blk["history"][0]["failed_gates"]


def test_finding6_same_formula_swap_audits_ll_phys_and_ll_total_and_strict_pmz(toy_world) -> None:
    """Finding 6: audit_joint_same_formula_swap audits BOTH ll_phys and ll_total (catching ctx_feat leaks) & enforces 0.05 Da fallback."""
    ms, packed, bags = toy_world["ms"], toy_world["packed"], toy_world["bags"]
    model = _make_joint_model(len(toy_world["adducts"]), k_total=6, k_grad=3, frag_post_dim=16, context_mode="dual_stream")

    # Inject a strong spectrum-independent truth shortcut strictly into ctx_feat[:, 7] and Stream B!
    leaked_bags = []
    for b in bags:
        ctx = np.zeros_like(b.ctx_feat)
        ctx[b.target, 7] = 10.0  # pure candidate-side context shortcut (invisible to Stream A / ll_phys!)
        leaked_bags.append(_clone_bag(b, ctx_feat=ctx))

    with torch.no_grad():
        # Configure Stream B so delta_ctx strongly rewards ctx_feat[:, 7] (index 15 + 7 = 22 after gate_in=15)!
        sb = model.pairformer.stream_b
        for p in sb.parameters():
            p.zero_()
        sb.gate_norm.weight.fill_(1.0)
        sb.ctx_norm.weight.fill_(1.0)
        sb.gate_fc2.bias.fill_(4.0)  # sigmoid(4) ~= 0.98
        sb.ctx_fc1.weight[0, 15 + 7] = 5.0
        sb.ctx_fc2.weight[0, 0] = 5.0

    res_leak = audit_joint_same_formula_swap(
        model, leaked_bags, ms, packed, max_auroc=0.52, n_perms=2, seed=11, batch_size=2
    )
    assert res_leak["status"] == "failed"
    assert res_leak["n_pairs"] > 0
    assert res_leak["ll_total"]["same_formula_auroc"] > 0.90
    assert res_leak["ll_total"]["passed"] is False
    assert res_leak["passed"] is False  # full audit MUST fail even if ll_phys was unaffected!

    # Strict 0.05 Da precursor fallback: C6H12O2 (~117 Da) vs C5H10O2 (~103 Da) with empty bag_formula MUST NOT group!
    # Also test 2 bags differing by 1.0 Da (which old 5.0 Da tolerance wrongly grouped).
    two_diff_mass = [
        _clone_bag(bags[0], bag_formula=""),
        _clone_bag(bags[2], bag_formula=""),
    ]
    res_vac = audit_joint_same_formula_swap(model, two_diff_mass, ms, packed, max_auroc=0.52, n_perms=1)
    assert res_vac["status"] == "vacuous" and res_vac["passed"] is False


def test_finding7_unbiased_k_total_truncation_shuffles_truth_first(toy_world) -> None:
    """Finding 7: truncate_bag_candidates_unbiased shuffles BEFORE truncating so truth-first bags do NOT bias k_total."""
    b0 = toy_world["bags"][0]
    k_big = 20
    mc_big = np.asarray([b0.cand_mc_rows[i % len(b0.cand_mc_rows)] for i in range(k_big)], dtype=np.int64)
    fid_big = np.arange(k_big, dtype=np.int64)
    ik_big = tuple(f"IK14_BIG_{i:02d}" for i in range(k_big))
    ctx_big = np.arange(k_big * 8, dtype=np.float32).reshape(k_big, 8)
    big_bag = JointBagSpec(
        cand_mc_rows=mc_big,
        formula_ids=fid_big,
        scan_ids=b0.scan_ids,
        target=0,  # truth placed at index 0 (truth-first shard!)
        cand_ik14=ik_big,
        bag_formula="C6H12O2",
        owner_id="own_big",
        ctx_feat=ctx_big,
    )

    n_kept_truth = 0
    n_trials = 40
    for s in range(n_trials):
        tb = truncate_bag_candidates_unbiased(big_bag, k_total=5, generator=torch.Generator().manual_seed(1000 + s))
        assert len(tb.cand_mc_rows) == 5
        assert tb.ctx_feat is not None and tb.ctx_feat.shape == (5, 8)
        assert tb.cand_ik14 is not None and len(tb.cand_ik14) == 5
        if tb.target >= 0:
            n_kept_truth += 1
            assert int(tb.cand_mc_rows[tb.target]) == int(mc_big[0])
            assert tb.cand_ik14[tb.target] == "IK14_BIG_00"
            assert int(tb.formula_ids[tb.target]) == 0
            assert np.allclose(tb.ctx_feat[tb.target], ctx_big[0])
        else:
            assert "IK14_BIG_00" not in tb.cand_ik14

    # Under uniform shuffling (train mode), expected kept fraction is 5/20 = 0.25 (definitely NOT 1.0!).
    kept_frac = n_kept_truth / float(n_trials)
    assert 0.05 <= kept_frac <= 0.55, f"Truncation biased toward truth-first position: kept_frac={kept_frac:.3f}"

    # At eval_mode=True, truncation MUST select top-k by label-blind cand_phys_extra[:, 8] (s_ret) deterministically!
    cpe_big = np.zeros((k_big, 12), dtype=np.float32)
    # Give indices [19, 15, 11, 7, 3] the highest s_ret scores (truth placed LAST at idx 19!)
    cpe_big[:, 8] = np.linspace(0.0, 1.0, k_big, dtype=np.float32)
    cpe_big[19, 8] = 10.0
    cpe_big[15, 8] = 9.0
    cpe_big[11, 8] = 8.0
    cpe_big[7, 8] = 7.0
    cpe_big[3, 8] = 6.0
    eval_bag = JointBagSpec(
        cand_mc_rows=mc_big,
        formula_ids=fid_big,
        scan_ids=b0.scan_ids,
        target=19,
        cand_ik14=ik_big,
        bag_formula="C6H12O2",
        owner_id="own_eval_big",
        cand_phys_extra=cpe_big,
        ctx_feat=ctx_big,
    )
    tb_eval = truncate_bag_candidates_unbiased(eval_bag, k_total=5, eval_mode=True)
    assert tb_eval.cand_ik14 == ("IK14_BIG_19", "IK14_BIG_15", "IK14_BIG_11", "IK14_BIG_07", "IK14_BIG_03")
    assert tb_eval.target == 0  # highest s_ret truth deterministically preserved at eval!


def test_load_forward_checkpoint_nested_v10_schema_and_sibling_config(toy_world, tmp_path: Path) -> None:
    """Verify load_forward_checkpoint handles real Forward-v10 nested config['model'] + sibling config.json + ema key."""
    import json

    fwd = _make_joint_model(len(toy_world["adducts"]), k_total=6, k_grad=3, frag_post_dim=16).forward_model
    ckpt_dir = tmp_path / "v10_nested"
    ckpt_dir.mkdir()
    full_cfg = asdict(fwd.cfg)
    # Put half the fields in sibling config.json['model'] and overrides in ck['config']['model'], plus adducts list!
    (ckpt_dir / "config.json").write_text(
        json.dumps({"adducts": list(toy_world["adducts"]), "model": full_cfg}),
        encoding="utf-8",
    )
    ckpt_p = ckpt_dir / "ema_best.pt"
    torch.save(
        {
            "config": {"model": {"d_model": full_cfg["d_model"]}},
            "ema": {f"_orig_mod.{k}": v for k, v in fwd.state_dict().items()},
        },
        ckpt_p,
    )
    loaded = joint_trainer.load_forward_checkpoint(ckpt_p, torch.device("cpu"))
    assert loaded.cfg.d_model == fwd.cfg.d_model
    assert loaded.cfg.n_adducts == fwd.cfg.n_adducts
    for k, v in fwd.state_dict().items():
        assert torch.equal(loaded.state_dict()[k], v)


def test_shuffle_template_correspondence_changes_output_at_fixed_sim(toy_world) -> None:
    """Verify shuffle_template_correspondence permutes per-peak sketches while keeping whole-mol sim fixed."""
    from casmi.v33.bilateral_packer import TemplateSpectrum

    ms = toy_world["ms"]
    spectra = toy_world["packed"]
    base_bag = toy_world["bags"][0]
    rng = np.random.default_rng(99)
    sk = rng.standard_normal((6, 16)).astype(np.float32)
    tpl = TemplateSpectrum(
        mz=np.array([55.0, 71.0, 85.0, 99.0, 113.0, 127.0], dtype=np.float32),
        intensity=np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4], dtype=np.float32),
        sketch=sk,
        precursor_mz=150.0,
        sim=0.72,
    )
    bag_with_tpl = JointBagSpec(
        cand_mc_rows=base_bag.cand_mc_rows,
        formula_ids=base_bag.formula_ids,
        scan_ids=base_bag.scan_ids,
        target=base_bag.target,
        cand_ik14=base_bag.cand_ik14,
        bag_formula=base_bag.bag_formula,
        owner_id="q_tpl_test",
        cand_phys_extra=base_bag.cand_phys_extra,
        ctx_feat=base_bag.ctx_feat,
        templates=(tpl,),
    )
    from dataclasses import replace

    m = _make_joint_model(len(toy_world["adducts"]), k_total=6, k_grad=6, frag_post_dim=16)
    # Perturb zero-initialized residual/template gates with non-constant random weights.
    gen_w = torch.Generator().manual_seed(77)
    with torch.no_grad():
        for name, p in m.pairformer.named_parameters():
            if torch.all(p == 0):
                p.normal_(0.0, 0.05, generator=gen_w)
    m.eval()
    m.joint_cfg = replace(m.joint_cfg, shuffle_template_correspondence=False)
    with torch.no_grad():
        o_true = m([bag_with_tpl], ms, spectra)["ll_phys"].clone()
    m.joint_cfg = replace(m.joint_cfg, shuffle_template_correspondence=True)
    with torch.no_grad():
        o_shuf1 = m([bag_with_tpl], ms, spectra)["ll_phys"].clone()
        o_shuf2 = m([bag_with_tpl], ms, spectra)["ll_phys"].clone()
    assert torch.equal(o_shuf1, o_shuf2), "Template correspondence shuffle must be deterministic per (owner_id, m)"
    assert not torch.equal(o_true, o_shuf1), "Shuffling per-peak template sketches should perturb output"


def test_audit_hybrid_vs_full_gradient_parity_exact_and_subsampled(toy_world) -> None:
    """Verify audit_hybrid_vs_full_gradient_parity returns cos==1 at k_grad==K and valid shares at k_grad<K."""
    from casmi.v33.joint_forward_pairformer import audit_hybrid_vs_full_gradient_parity

    ms = toy_world["ms"]
    spectra = toy_world["packed"]
    bags = toy_world["bags"][:2]
    m_full = _make_joint_model(len(toy_world["adducts"]), k_total=6, k_grad=6, frag_post_dim=16)
    rep_exact = audit_hybrid_vs_full_gradient_parity(m_full, bags, ms, spectra, max_bags=2, max_k_total=6, is_c3_col_idx=0)
    assert rep_exact["n_bags"] == 2
    assert rep_exact["fwd_total"]["cosine"] > 0.9999
    assert rep_exact["pairformer"]["cosine"] > 0.9999
    assert rep_exact["missed_ll_fwd_grad_share"] == 0.0
    assert rep_exact["top8_rival_missed_rate"] == 0.0

    m_sub = _make_joint_model(len(toy_world["adducts"]), k_total=6, k_grad=2, frag_post_dim=16)
    rep_sub = audit_hybrid_vs_full_gradient_parity(m_sub, bags, ms, spectra, max_bags=2, max_k_total=6, is_c3_col_idx=0)
    assert rep_sub["n_bags"] == 2
    assert -1.0 <= rep_sub["fwd_total"]["cosine"] <= 1.0001
    assert 0.0 <= rep_sub["missed_ll_fwd_grad_share"] <= 1.0
    assert 0.0 <= rep_sub["missed_grad_c3_share_of_missed"] <= 1.0
    assert 0.0 <= rep_sub["top8_rival_missed_rate"] <= 1.0


# ---------------------------------------------------------------------------
# Pre-Arm-A Verified Fixes 1-5 Unit Tests
# ---------------------------------------------------------------------------


def test_fix1_edges_cap_dynamic_retry_matches_exact_large_cap(toy_world) -> None:
    """Fix 1: score_bag_candidates_differentiable dynamically grows tiny edges=8 to match edges=4096 with 0.0 diff."""
    assert JointForwardPairformerConfig().edge_mult == 24
    ms, packed, bags = toy_world["ms"], toy_world["packed"], toy_world["bags"]
    model = _make_joint_model(len(toy_world["adducts"]), k_total=6, k_grad=3, frag_post_dim=16)

    inst_mc = np.repeat(bags[0].cand_mc_rows, len(bags[0].scan_ids))
    inst_sid = np.tile(bags[0].scan_ids, len(bags[0].cand_mc_rows))
    batch, matching, meta = pack_mol_scan_instances(ms, packed, inst_mc, inst_sid, torch.device("cpu"))
    assert meta["edges_cap"] >= int(meta["shape"].peaks) * 24

    n_inst = meta["n_inst"]
    a_inst = torch.arange(n_inst, dtype=torch.long)
    a_mz = torch.linspace(70.0, 140.0, n_inst, dtype=torch.float64)

    with torch.no_grad():
        out_tiny = score_bag_candidates_differentiable(
            model.forward_model,
            batch,
            matching,
            edges=8,  # artificially tiny -> MUST trigger dynamic retry, NEVER silently truncate!
            frag_post_proj=model.frag_post_proj,
            frag_post_dim=16,
            identical_numerics=True,
            absent_inst=a_inst,
            absent_mz=a_mz,
        )
        out_big = score_bag_candidates_differentiable(
            model.forward_model,
            batch,
            matching,
            edges=4096,
            frag_post_proj=model.frag_post_proj,
            frag_post_dim=16,
            identical_numerics=True,
            absent_inst=a_inst,
            absent_mz=a_mz,
        )

    for k in (
        "ll_fwd",
        "ll_obs",
        "unmatched_mass",
        "smooth_log_m",
        "obs_peak_ll",
        "obs_p_pred",
        "obs_attrib_6",
        "obs_h_post",
        "absent_p_pred",
        "absent_attrib_6",
        "absent_h_post",
    ):
        diff = float((out_tiny[k] - out_big[k]).abs().max().item())
        assert diff == 0.0, f"Dynamic edges retry diverged on {k}: max_abs_diff={diff}"


def test_fix1_bitwise_bf16_guard_is_scale_aware() -> None:
    """Fix 1: BF16 guard must reject 0.05 divergence on [0, 1] tensors (not hidden by a flat 0.15 constant)."""
    p_ref = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.bfloat16)
    p_bad = (p_ref.float() + 0.05).to(torch.bfloat16)
    with pytest.raises(RuntimeError, match="FAIL-CLOSED"):
        bitwise_value_replace_checked(p_ref, p_bad, name="p_pred_bf16_bad")

    # Small BF16 ULP perturbation on [0, 1] passes, and relative 1% ULP perturbation on ~100 passes.
    p_ok = (p_ref.float() + 0.005).to(torch.bfloat16)
    aligned, _, _ = bitwise_value_replace_checked(p_ref, p_ok, name="p_pred_bf16_ok")
    assert torch.equal(aligned, p_ref)

    big_ref = torch.tensor([-120.0, -80.0, -50.0, -10.0], dtype=torch.bfloat16)
    big_ok = (big_ref.float() + 0.5).to(torch.bfloat16)
    aligned_b, _, _ = bitwise_value_replace_checked(big_ref, big_ok, name="ll_fwd_bf16_ok")
    assert torch.equal(aligned_b, big_ref)


def test_fix2_channel_conditioned_h_post_and_cuts_synthetic_99_1() -> None:
    """Fix 2 (§2.1): two fragments with (99, 1) vs (1, 99) weights across 2 channels give 99/1 & 1/99, NOT 50/50!"""
    from casmi.v33.joint_forward_pairformer import (
        _build_row_pair_csr,
        _compute_channel_conditioned_row_col_states,
    )

    n_items = 4
    d_fp = 2
    pair_row = torch.tensor([0, 0], dtype=torch.long)
    pair_frag = torch.tensor([0, 1], dtype=torch.long)
    h_slot_proj = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32, requires_grad=True)
    fc_norm = torch.tensor([0.0, 1.0], dtype=torch.float32)

    # Fragment 0 has weight (99, 1) across channels (0, 1); Fragment 1 has weight (1, 99).
    pair_chan_logit = torch.tensor(
        [
            [math.log(99.0), math.log(1.0), -torch.inf, -torch.inf],
            [math.log(1.0), math.log(99.0), -torch.inf, -torch.inf],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )

    pair_orig_idx, row_off, row_counts = _build_row_pair_csr(pair_row, n_rows=1)
    # Query (row=0, col=0) -> ei=0 and (row=0, col=1) -> ei=1
    ei_q = torch.tensor([0, 1, 0], dtype=torch.long)
    u_h, u_cuts, inv = _compute_channel_conditioned_row_col_states(
        ei_q,
        pair_chan_logit,
        pair_orig_idx,
        row_off,
        row_counts,
        pair_frag,
        h_slot_proj,
        fc_norm,
        n_items=n_items,
        d_fp=d_fp,
    )
    assert u_h is not None
    # Unique items are sorted: idx 0 -> (row 0, col 0), idx 1 -> (row 0, col 1).
    assert torch.allclose(u_h[0], torch.tensor([0.99, 0.01]), atol=1e-5)
    assert torch.allclose(u_h[1], torch.tensor([0.01, 0.99]), atol=1e-5)
    assert abs(float(u_cuts[0].item()) - 0.01) < 1e-5
    assert abs(float(u_cuts[1].item()) - 0.99) < 1e-5
    # Verify inv maps back to ei_q cleanly
    assert torch.allclose(u_h[inv[0]], u_h[inv[2]])

    # Verify gradients flow cleanly through BOTH pair_chan_logit AND h_slot_proj!
    loss = (u_h[0, 0] - u_h[1, 0]) + u_cuts.sum()
    loss.backward()
    assert h_slot_proj.grad is not None and torch.isfinite(h_slot_proj.grad).all() and h_slot_proj.grad.abs().sum() > 0
    assert pair_chan_logit.grad is not None and torch.isfinite(pair_chan_logit.grad).all()
    assert pair_chan_logit.grad[:, :2].abs().sum() > 0
    assert (pair_chan_logit.grad[:, 2:] == 0.0).all()


def test_fix2_item_probability_recovery_matches_forward_exact(toy_world) -> None:
    """Fix 2 (§2.1): logsumexp over pairs in row r at channel c of pair_chan_logit recovers Forward's log_p_raw (<1e-5)."""
    from casmi.forward.physics_v5 import segment_lse_2d

    ms, packed, bags = toy_world["ms"], toy_world["packed"], toy_world["bags"]
    model = _make_joint_model(len(toy_world["adducts"]), k_total=6, k_grad=3, frag_post_dim=16)
    # Disable censored_floor so row_log_p_det == log_p_raw directly (pure energy-mixed item log-prob!).
    model.forward_model.cfg = replace(model.forward_model.cfg, censored_floor=False, use_count_noise=False)

    inst_mc = np.repeat(bags[0].cand_mc_rows[:3], len(bags[0].scan_ids))
    inst_sid = np.tile(bags[0].scan_ids, 3)
    batch, matching, meta = pack_mol_scan_instances(ms, packed, inst_mc, inst_sid, torch.device("cpu"))

    with torch.no_grad():
        out = score_bag_candidates_differentiable(
            model.forward_model,
            batch,
            matching,
            edges=meta["edges_cap"],
            frag_post_proj=model.frag_post_proj,
            frag_post_dim=16,
            identical_numerics=True,
            return_absent_state=True,
        )

    chan_state = out["absent_chan_state"]
    pcl = chan_state["pair_chan_logit"]  # (P_pairs, n_items)
    pair_row = batch["pair_row"].long()
    R = int(out["row_log_p_det"].shape[0])
    iv = out["row_item_valid"].bool()

    recovered = segment_lse_2d(pcl, pair_row, R, presorted=True, all_finite=False)
    ref_lp = out["row_log_p_det"]
    both_valid = iv & torch.isfinite(ref_lp)
    assert bool(both_valid.any())
    max_err = float((recovered[both_valid] - ref_lp[both_valid]).abs().max().item())
    assert max_err < 1e-5, f"Item-probability recovery error {max_err:.3e} >= 1e-5!"


def test_fix4_joint_model_scan_order_invariance_with_21_98da_shift(toy_world) -> None:
    """Fix 4 (§2.3): Reversing scan_ids differing by 21.98 Da ([M+H]+ vs [M+Na]+) preserves candidate scores (<1e-4)."""
    from dataclasses import replace as dc_replace

    ms, packed, bags = toy_world["ms"], toy_world["packed"], toy_world["bags"]
    base = bags[0]
    s0 = int(base.scan_ids[0])
    # Construct a cloned PackedSpectra where scan 1 has precursor_mz shifted by +21.9819 Da ([M+Na]+)!
    n_spec = int(packed.precursor_mz.shape[0])
    pmz_mod = np.array(packed.precursor_mz, copy=True)
    s1 = int(base.scan_ids[1]) if len(base.scan_ids) >= 2 else (s0 + 1) % n_spec
    pmz_mod[s1] = float(pmz_mod[s0]) + 21.9819
    packed_mod = dc_replace(packed, precursor_mz=pmz_mod)

    rng = np.random.default_rng(7)
    # Template matches scan0's precursor (so scan1 has dpmz = +21.9819 Da!)
    tmpls = [
        TemplateSpectrum(
            mz=np.array([57.07, 73.03, 87.04, 101.06], dtype=np.float64),
            intensity=np.array([0.8, 1.0, 0.5, 0.3], dtype=np.float32),
            precursor_mz=float(pmz_mod[s0]),
            sim=0.85,
            sketch=rng.normal(0.0, 0.4, size=(4, 16)).astype(np.float32),
        )
    ]
    bag_fwd = replace(base, scan_ids=np.array([s0, s1], dtype=np.int64), templates=tmpls)
    bag_rev = replace(base, scan_ids=np.array([s1, s0], dtype=np.int64), templates=tmpls)

    model = _make_joint_model(len(toy_world["adducts"]), k_total=6, k_grad=6, frag_post_dim=16, dropout=0.0)
    # Activate template match bias weights so TemplateMatchBias actively affects scores!
    gen_w = torch.Generator().manual_seed(321)
    with torch.no_grad():
        for name, p in model.pairformer.named_parameters():
            if "tmpl_match_bias" in name or "res_gate" in name:
                p.normal_(0.0, 0.15, generator=gen_w)
    model.eval()

    with torch.no_grad():
        o_fwd = model([bag_fwd], ms, packed_mod)
        o_rev = model([bag_rev], ms, packed_mod)

    for key in ("ll_fwd", "ll_phys", "ll_total"):
        diff = float((o_fwd[key] - o_rev[key]).abs().max().item())
        assert diff < 1e-4, f"Scan-order reversal broke invariance on {key}: max_abs_diff={diff:.3e}"


def test_fix5b_fast_gather_byte_for_byte_identical_to_gather_into(toy_world) -> None:
    """Fix 5b: _fast_gather_into_with_sizes + MolGroupSizeCache matches gather_into byte-for-byte."""
    from casmi.e2s.kpack import GROUP_OF, RaggedShape, gather_into, gather_views
    from casmi.v33.joint_forward_pairformer import (
        MolGroupSizeCache,
        _fast_gather_into_with_sizes,
    )

    ms = toy_world["ms"]
    # Unsorted molecule order with repeats!
    mols = np.array([7, 2, 9, 0, 5, 2, 3, 8, 1], dtype=np.int64)
    cache = MolGroupSizeCache(ms)
    na, nb, nu, nf = cache.lookup(mols)
    # Second lookup hits cache and must match exact ms.group_sizes!
    na2, nb2, nu2, nf2 = cache.lookup(mols)
    assert np.array_equal(na, ms.group_sizes("atom_off", mols)) and np.array_equal(na, na2)
    assert np.array_equal(nb, ms.group_sizes("bond_off", mols)) and np.array_equal(nb, nb2)
    assert np.array_equal(nu, ms.group_sizes("formula_off", mols)) and np.array_equal(nu, nu2)
    assert np.array_equal(nf, ms.group_sizes("frag_off", mols)) and np.array_equal(nf, nf2)

    shape = RaggedShape(
        rows=len(mols),
        row_len=64,
        chunks=len(mols),
        chunk_len=64,
        mols=len(mols),
        atoms=max(1, int(na.sum())),
        bonds=max(1, int(nb.sum())),
        formulas=max(1, int(nu.sum())),
        frags=max(1, int(nf.sum())),
        codes=max(1, int((na * na).sum())),
        uspectra=1,
        upeaks=1,
        spectra=2,
        item_rows=2,
        pairs=2,
        peaks=2,
        edges=64,
    )
    lay, nbytes = shape.layout()
    fields = [(k, d, s, o, o + int(np.prod(s)) * d.itemsize) for k, (d, s, o) in lay.items()]
    buf_ref = np.zeros(nbytes, dtype=np.uint8)
    buf_fast = np.zeros(nbytes, dtype=np.uint8)
    v_ref = {k: buf_ref[o:e].view(d).reshape(s) for k, d, s, o, e in fields}
    v_fast = {k: buf_fast[o:e].view(d).reshape(s) for k, d, s, o, e in fields}

    gather_into(ms, mols, gather_views(v_ref), sort_formulas=True)
    _fast_gather_into_with_sizes(ms, mols, gather_views(v_fast), na, nb, nu, nf, sort_formulas=True)

    gv_ref = gather_views(v_ref)
    gv_fast = gather_views(v_fast)
    for col in GROUP_OF:
        assert np.array_equal(gv_ref[col], gv_fast[col]), f"Byte mismatch on column {col}!"
    assert np.array_equal(buf_ref, buf_fast), "Full packed buffer is not byte-for-byte identical!"


def test_fix3_occ_bce_and_decoy_spearman_in_eval_and_swap(toy_world) -> None:
    """Fix 3: Verify occ_bce_loss flows into PeakDetectionHead and decoy_abs_penalty_npred_spearman is logged."""
    ms, packed, bags = toy_world["ms"], toy_world["packed"], toy_world["bags"]
    model = _make_joint_model(len(toy_world["adducts"]), k_total=6, k_grad=6, frag_post_dim=16)
    model.train()
    out = model(bags[:2], ms, packed)
    assert "occ_logits" in out and "p_occ" in out and "absent_log_1m_p" in out and "occ_bce_loss" in out
    loss, m = joint_v33_loss(out, w_occ_bce=0.05)
    assert "l_occ_bce" in m and math.isfinite(m["l_occ_bce"])
    loss.backward()
    assert model.pairformer.peak_det_head.fc2.weight.grad is not None

    eval_rep = evaluate_joint_v33_cleared_prior(model, bags[:2], ms, packed, batch_size=2)
    assert "decoy_abs_penalty_npred_spearman" in eval_rep
    swap_rep = audit_joint_same_formula_swap(model, bags, ms, packed, n_perms=1, batch_size=2)
    assert "decoy_abs_penalty_npred_spearman" in swap_rep
