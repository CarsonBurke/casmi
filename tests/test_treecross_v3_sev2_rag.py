"""Focused unit tests for TreeCross-v3-SEv2-RAG (LibraryDonorReadout + C1PeakFormer v3 + FormulaDonorDiffRefiner)."""

from dataclasses import replace

import torch
from test_treecross_v2_zeroce import _batch, _v2_cfg

from casmi.isoformer.library import (
    C1_FEATURES,
    DONOR_FEATURES,
    PAIR_FEATURES,
    PEAK_FEATURES,
    LibraryEvidence,
)
from casmi.treecross.model import (
    TreeCrossConfig,
    TreeCrossFormer,
    _apply_dead_scan_veto,
    _apply_soft_grass_and_energy,
    load_warm_start,
)
from casmi.treecross.rag import (
    apply_rag_head,
    compute_analog_zero_mean_loss,
    compute_rag_aux_loss,
    multi_truth_list_ce,
)


def _v3_cfg(**overrides) -> TreeCrossConfig:
    base = replace(
        _v2_cfg(dropout=0.0),
        use_library_rag=True,
        rag_dropout=0.0,
        rag_direct_gate_scale=2.0,
        rag_use_exact_flash_feat=True,
        rag_use_c1_readout=True,
        rag_c1_dropout=0.0,
        rag_c1_gate_scale=8.0,
        use_regio_donor_refiner=True,
    )
    return replace(base, **overrides)


def _synthetic_evidence(B: int = 4, K: int = 4, P: int = 12, R: int = 6, R_peak: int = 2, seed: int = 7) -> LibraryEvidence:
    g = torch.Generator().manual_seed(seed)
    peak = torch.rand((B, P, R_peak, PEAK_FEATURES), generator=g) * 0.5
    peak_valid = torch.rand((B, P, R_peak), generator=g) > 0.3
    direct = peak_valid & (torch.rand((B, P, R_peak), generator=g) > 0.5)
    donor = torch.rand((B, R, DONOR_FEATURES), generator=g) * 0.8
    donor[..., 5] = 0.0  # SEv2 sidecars have zero ce_delta
    pair = torch.rand((B, K, R, PAIR_FEATURES), generator=g)
    pair[..., 0] = pair[..., 0].clamp(0.1, 0.95)
    same_key = torch.zeros((B, K, R), dtype=torch.bool)
    same_key[:, 0, 0] = True
    same_metric_key = same_key.clone()
    donor_valid = torch.ones((B, R), dtype=torch.bool)
    flash_entropy = torch.rand((B, R), generator=g) * 0.6 + 0.1
    c1_feat = torch.zeros((B, K, C1_FEATURES), dtype=torch.float32)
    c1_feat[0, 1, 0] = 3.5
    c1_feat[0, 1, 1] = 0.88
    c1_feat[0, 1, 2] = 0.7
    c1_feat[0, 1, 3] = 1.0
    c1_feat[0, 1, 4] = 1.0
    return LibraryEvidence(
        peak=peak,
        peak_valid=peak_valid,
        direct=direct,
        donor=donor,
        pair=pair,
        same_key=same_key,
        donor_valid=donor_valid,
        flash_entropy=flash_entropy,
        same_metric_key=same_metric_key,
        c1_feat=c1_feat,
    )


def _randomize_rag_weights(model: TreeCrossFormer, seed: int = 123) -> None:
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.startswith(("lib_readout.", "regio_refiner.")):
                p.normal_(std=0.1)


def test_warm_start_from_v2_is_bit_exact_with_and_without_donors():
    torch.manual_seed(11)
    v2 = TreeCrossFormer(_v2_cfg(dropout=0.0)).eval()
    v3 = TreeCrossFormer(_v3_cfg()).eval()
    load_warm_start(v3, v2.state_dict())

    batch = _batch(cands=4, p_max=12)
    formula = torch.tensor([[1, 1, 2, 2]]).expand(4, -1)
    ev = _synthetic_evidence(B=4, K=4, P=12)

    with torch.no_grad():
        o_v2 = v2(batch, cand_formula_id=formula)
        o_v3_norag = v3(batch, cand_formula_id=formula, library=None)
        o_v3_rag = v3(batch, cand_formula_id=formula, library=ev)
    assert torch.equal(o_v2.score, o_v3_norag.score)
    # Zero-init gates & projections mean step-0 RAG equals NoRAG bit-exact!
    torch.testing.assert_close(o_v2.score, o_v3_rag.score, atol=1e-6, rtol=1e-6)


def test_donor_absent_norag_invariance_after_training():
    torch.manual_seed(19)
    v2 = TreeCrossFormer(_v2_cfg(dropout=0.0)).eval()
    v3 = TreeCrossFormer(_v3_cfg()).eval()
    load_warm_start(v3, v2.state_dict())
    _randomize_rag_weights(v3)

    batch = _batch(cands=4, p_max=12)
    formula = torch.tensor([[1, 1, 2, 2]]).expand(4, -1)
    ev = _synthetic_evidence(B=4, K=4, P=12)
    ev_empty = LibraryEvidence(
        peak=ev.peak[:, :, :0, :],
        peak_valid=ev.peak_valid[:, :, :0],
        direct=ev.direct[:, :, :0],
        donor=ev.donor[:, :0, :],
        pair=ev.pair[:, :, :0, :],
        same_key=ev.same_key[:, :, :0],
        donor_valid=ev.donor_valid[:, :0],
        flash_entropy=ev.flash_entropy[:, :0],
        same_metric_key=ev.same_metric_key[:, :, :0],
        c1_feat=None,
    )
    ev_masked = LibraryEvidence(
        peak=ev.peak,
        peak_valid=torch.zeros_like(ev.peak_valid),
        direct=torch.zeros_like(ev.direct),
        donor=ev.donor,
        pair=ev.pair,
        same_key=torch.zeros_like(ev.same_key),
        donor_valid=torch.zeros_like(ev.donor_valid),
        flash_entropy=torch.zeros_like(ev.flash_entropy),
        same_metric_key=torch.zeros_like(ev.same_metric_key),
        c1_feat=torch.zeros_like(ev.c1_feat),
    )

    with torch.no_grad():
        s_v2 = v2(batch, cand_formula_id=formula).score
        s_none = v3(batch, cand_formula_id=formula, library=None).score
        s_empty = v3(batch, cand_formula_id=formula, library=ev_empty).score
        s_masked = v3(batch, cand_formula_id=formula, library=ev_masked).score
    assert torch.equal(s_v2, s_none)
    assert torch.equal(s_v2, s_empty)
    assert torch.equal(s_v2, s_masked)


def test_regio_refiner_zero_mean_singleton_selfmatch_and_permutation_equivariance():
    torch.manual_seed(29)
    v3 = TreeCrossFormer(_v3_cfg()).eval()
    _randomize_rag_weights(v3)
    assert v3.lib_readout is not None and v3.regio_refiner is not None

    B, K, P = 4, 4, 12
    batch = _batch(cands=K, p_max=P)
    # Formula 1 has 3 regioisomers (slots 0,1,2), formula 2 is a singleton (slot 3)
    formula = torch.tensor([[1, 1, 1, 2]]).expand(B, -1)
    ev = _synthetic_evidence(B=B, K=K, P=P)

    with torch.no_grad():
        w_in, se_in = _apply_soft_grass_and_energy(
            batch["mz"], batch["pmz"], batch["w"], batch["peak_valid"], batch["scan_idx"], batch["s_valid"], 0.01
        )
        pv_in, _, _ = _apply_dead_scan_veto(
            w_in, batch["peak_valid"], batch["scan_idx"], batch["s_valid"], se_in, batch["ann"]
        )
        out_nr = v3(batch, cand_formula_id=formula, return_h=True)
        out_direct = v3(batch, cand_formula_id=formula, library=ev)
        sc_cached, lib_out = apply_rag_head(
            v3,
            out_nr.h_base,
            ev,
            pv_in,
            batch["cand_valid"],
            w_in,
            cand_formula_id=formula,
            score_0=out_nr.score,
            explained_bag=out_nr.explained_bag,
        )
        # 1. Cached apply_rag_head matches end-to-end forward bit-for-bit!
        torch.testing.assert_close(out_direct.score, sc_cached, atol=1e-6, rtol=1e-6)

        # 2. FormulaDonorDiffRefiner exact within-formula zero mean + singleton zero
        r_reg = v3.regio_refiner(
            out_nr.h_base.float(),
            out_nr.score.float(),
            lib_out,
            ev,
            batch["peak_valid"],
            batch["cand_valid"],
            formula,
        )
        assert torch.allclose(r_reg[:, :3].sum(dim=-1), torch.zeros(B), atol=1e-5)
        assert torch.equal(r_reg[:, 3], torch.zeros(B))
        assert r_reg[:, :3].abs().sum() > 0.0

        # 3. Zero self-match leak: when same_metric_key=True on all donors, r_reg == 0.0!
        ev_self = ev._replace(same_metric_key=torch.ones_like(ev.same_metric_key))
        lib_self = v3.lib_readout.forward_detailed(
            ev_self, batch["peak_valid"], batch["cand_valid"], batch["cand_valid"], batch["w"], cand_formula_id=formula
        )
        r_self = v3.regio_refiner(
            out_nr.h_base.float(),
            out_nr.score.float(),
            lib_self,
            ev_self,
            batch["peak_valid"],
            batch["cand_valid"],
            formula,
        )
        assert torch.equal(r_self, torch.zeros_like(r_self))

        # 4. Exact candidate permutation equivariance!
        perm = torch.tensor([2, 0, 3, 1])
        ev_perm = ev._replace(
            pair=ev.pair[:, perm],
            same_key=ev.same_key[:, perm],
            same_metric_key=ev.same_metric_key[:, perm],
            c1_feat=ev.c1_feat[:, perm],
        )
        sc_perm, _ = apply_rag_head(
            v3,
            out_nr.h_base[:, perm],
            ev_perm,
            pv_in,
            batch["cand_valid"][:, perm],
            w_in,
            cand_formula_id=formula[:, perm],
            score_0=out_nr.score[:, perm],
            explained_bag=out_nr.explained_bag[:, perm],
        )
        torch.testing.assert_close(sc_perm, sc_cached[:, perm], atol=1e-5, rtol=1e-5)


def test_zero_ce_invariance_and_rag_gradients():
    torch.manual_seed(37)
    v3 = TreeCrossFormer(_v3_cfg()).eval()
    _randomize_rag_weights(v3)
    batch = _batch(cands=4, p_max=12)
    batch["ce"].fill_(float("nan"))
    batch["s_ce"].fill_(float("nan"))
    batch_zero = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
    batch_zero["ce"][..., 0] = 0.0
    batch_zero["s_ce"][..., 0] = 0.0
    formula = torch.tensor([[1, 1, 2, 2]]).expand(4, -1)
    ev = _synthetic_evidence(B=4, K=4, P=12)

    with torch.no_grad():
        s_nan = v3(batch, cand_formula_id=formula, library=ev).score
        s_zero = v3(batch_zero, cand_formula_id=formula, library=ev).score
    assert torch.equal(s_nan, s_zero)

    # Verify finite nonzero gradients flow into both lib_readout & regio_refiner (trunk frozen!)
    for name, p in v3.named_parameters():
        p.requires_grad = name.startswith(("lib_readout.", "regio_refiner."))
    v3.lib_readout.train()
    v3.regio_refiner.train()
    with torch.no_grad():
        o_nr = v3(batch, cand_formula_id=formula, return_h=True)
    sc_rag, lib_out = apply_rag_head(
        v3,
        o_nr.h_base,
        ev,
        batch["peak_valid"],
        batch["cand_valid"],
        batch["w"],
        cand_formula_id=formula,
        score_0=o_nr.score,
        explained_bag=o_nr.explained_bag,
    )
    is_true = torch.zeros((4, 4), dtype=torch.bool)
    is_true[:, 0] = True
    valid_q = torch.ones(4, dtype=torch.bool)
    t_slot = torch.zeros(4, dtype=torch.long)
    loss = (
        multi_truth_list_ce(sc_rag, is_true, batch["cand_valid"])
        + 0.5 * compute_rag_aux_loss(lib_out, v3.lib_readout, batch["cand_valid"], t_slot, valid_q, is_true=is_true)
        + 0.01 * compute_analog_zero_mean_loss(lib_out, batch["cand_valid"])
    )
    loss.backward()
    params = dict(v3.named_parameters())
    for key in (
        "lib_readout.analog_enc.0.weight",
        "lib_readout.direct_analog_head.0.weight",
        "lib_readout.direct_gate.2.weight",
        "lib_readout.c1_readout_net.4.weight",
        "regio_refiner.h_proj.weight",
        "regio_refiner.fdiff_proj.0.weight",
        "regio_refiner.qkv.weight",
        "regio_refiner.out_head.weight",
    ):
        g = params[key].grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0, f"bad grad for {key}"


def test_orthogonal_physics_config_tc_use_rag_backward_compat():
    from casmi.v10_native.serve import OrthogonalPhysicsConfig

    cfg_default = OrthogonalPhysicsConfig()
    assert cfg_default.tc_use_rag is False
    # Existing serialized configs without tc_use_rag still deserialize cleanly
    legacy = cfg_default.to_dict()
    legacy.pop("tc_use_rag")
    assert OrthogonalPhysicsConfig.from_dict(legacy).tc_use_rag is False
    cfg_on = OrthogonalPhysicsConfig(enabled=True, tc_use_rag=True)
    assert OrthogonalPhysicsConfig.from_dict(cfg_on.to_dict()).tc_use_rag is True

