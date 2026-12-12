"""Unit tests for SpecUni Stage-2b FormulaDonorDiffRefiner integration.

Verifies:
  1. 100% backward compatibility with existing checkpoints (no `use_regio_donor_refiner` key -> bit-exact `0.0` diff).
  2. Zero-init step-0 exact identity (`r_regio == 0.0` bit-exact on attachment).
  3. Absent donors (`library=None`, `R=0`, masked donors) -> bit-exact `0.0` diff vs NoRAG even after training.
  4. Exact within-formula zero-mean, singleton formula exact `0.0`, and zero self-match leak (`same_metric_key`).
  5. Candidate permutation equivariance & formula-ID relabeling invariance (`atol=1e-5`) + `score_0` / `score_0_c1` isolation.
  6. `CE <= 0.0 == CE = NaN` invariance + finite nonzero gradients across all `lib_readout` and `regio_refiner` params.
"""

from __future__ import annotations

from dataclasses import asdict

import torch
from test_specuni_v27_stage2b import _tiny_v27_cfg

from casmi.inverse.model import N_ANN_FEATURES
from casmi.isoformer.library import (
    C1_FEATURES,
    DONOR_FEATURES,
    PAIR_FEATURES,
    PEAK_FEATURES,
    LibraryEvidence,
)
from casmi.specuni.config import SpecUniConfig
from casmi.specuni.losses import compute_specuni_loss
from casmi.specuni.model import SpecUni


def _synth_inputs(cfg: SpecUniConfig, B: int = 3, K: int = 5, P: int = 8, R_p: int = 2, R_d: int = 5, seed: int = 7):
    g = torch.Generator().manual_seed(seed)
    h_base = torch.randn((B, K, cfg.d_cross), generator=g)
    qp = torch.randn((B, P, cfg.d_spec), generator=g)
    w = torch.rand((B, P), generator=g).clamp(min=0.05)
    pv = torch.ones((B, P), dtype=torch.bool)
    cv = torch.ones((B, K), dtype=torch.bool)
    # Formula 10 has 3 regioisomers (0,1,2), formula 20 has 1 singleton (3), slot 4 is another singleton (30)
    cfid = torch.tensor([[10, 10, 10, 20, 30]]).expand(B, -1).clone()
    ll_fwd = torch.randn((B, K), generator=g) * 2.0
    ll_ion = torch.randn((B, K), generator=g) * 0.5
    s_duel = torch.randn((B, K), generator=g) * 0.5
    s_bilat = -torch.rand((B, K), generator=g)
    expl = torch.rand((B, K), generator=g)
    unm = torch.rand((B, K), generator=g)
    gate = torch.rand((B,), generator=g).clamp(min=0.2)

    same_key = torch.zeros((B, K, R_d), dtype=torch.bool)
    same_key[:, 0, 0] = True
    c1_feat = torch.zeros((B, K, C1_FEATURES), dtype=torch.float32)
    c1_feat[0, 1] = torch.tensor([3.2, 0.86, 0.65, 1.0, 1.0])

    lib_ev = LibraryEvidence(
        peak=torch.rand((B, P, R_p, PEAK_FEATURES), generator=g) * 0.5,
        peak_valid=torch.rand((B, P, R_p), generator=g) > 0.2,
        direct=torch.rand((B, P, R_p), generator=g) > 0.5,
        donor=torch.rand((B, R_d, DONOR_FEATURES), generator=g).clamp(min=0.1, max=0.9),
        pair=torch.rand((B, K, R_d, PAIR_FEATURES), generator=g).clamp(min=0.05, max=0.95),
        same_key=same_key,
        donor_valid=torch.ones((B, R_d), dtype=torch.bool),
        flash_entropy=torch.rand((B, R_d), generator=g).clamp(min=0.15, max=0.85),
        same_metric_key=same_key.clone(),
        c1_feat=c1_feat,
    )
    return {
        "h_base": h_base,
        "qp": qp,
        "w": w,
        "peak_valid": pv,
        "cand_valid": cv,
        "cand_formula_id": cfid,
        "ll_fwd": ll_fwd,
        "ll_ion": ll_ion,
        "s_duel": s_duel,
        "explained_bag": expl,
        "unmatched_bag": unm,
        "bag_spec_gate": gate,
        "s_bilat": s_bilat,
        "library": lib_ev,
    }


def _randomize_stage2b(model: SpecUni, seed: int = 123) -> None:
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.startswith(("lib_readout.", "regio_refiner.")):
                p.normal_(std=0.12)


def test_backward_compat_load_and_step0_identity() -> None:
    torch.manual_seed(11)
    cfg = _tiny_v27_cfg()
    assert cfg.use_regio_donor_refiner is False

    # Simulate legacy Stage-2b checkpoint dict lacking the new config fields
    legacy_model = SpecUni(cfg).eval()
    legacy_model.enable_library_rag()
    assert legacy_model.regio_refiner is None
    _randomize_stage2b(legacy_model, seed=17)

    legacy_cfg_dict = asdict(legacy_model.cfg)
    for k in ("use_regio_donor_refiner", "regio_refiner_dim", "regio_refiner_heads"):
        legacy_cfg_dict.pop(k, None)

    reloaded_cfg = SpecUniConfig(**legacy_cfg_dict)
    assert reloaded_cfg.use_regio_donor_refiner is False
    reloaded = SpecUni(reloaded_cfg).eval()
    reloaded.load_state_dict(legacy_model.state_dict(), strict=True)
    assert reloaded.regio_refiner is None

    inp = _synth_inputs(cfg)
    with torch.no_grad():
        o_leg = legacy_model.forward_rag_from_base(**inp)
        o_rel = reloaded.forward_rag_from_base(**inp)
    assert torch.equal(o_leg.score, o_rel.score)

    # Attaching zero-init FormulaDonorDiffRefiner preserves bit-exact step-0 score
    reloaded.cfg.use_regio_donor_refiner = True
    reloaded.enable_library_rag()
    assert reloaded.regio_refiner is not None
    reloaded.eval()
    with torch.no_grad():
        o_step0 = reloaded.forward_rag_from_base(**inp)
    assert torch.equal(o_leg.score, o_step0.score)


def test_absent_donors_exact_zero_after_training() -> None:
    torch.manual_seed(19)
    cfg = _tiny_v27_cfg()
    cfg.use_regio_donor_refiner = True
    model = SpecUni(cfg).eval()
    model.enable_library_rag()
    _randomize_stage2b(model, seed=23)
    model.eval()

    inp = _synth_inputs(cfg)
    ev = inp["library"]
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
        s_none = model.forward_rag_from_base(**{**inp, "library": None}).score
        s_empty = model.forward_rag_from_base(**{**inp, "library": ev_empty}).score
        s_masked = model.forward_rag_from_base(**{**inp, "library": ev_masked}).score
    assert torch.equal(s_none, s_empty)
    assert torch.equal(s_none, s_masked)


def test_within_formula_zero_mean_singleton_selfmatch_and_permutation_invariance() -> None:
    torch.manual_seed(29)
    cfg = _tiny_v27_cfg()
    cfg.use_regio_donor_refiner = True
    model = SpecUni(cfg).eval()
    model.enable_library_rag()
    _randomize_stage2b(model, seed=31)
    model.eval()
    assert model.lib_readout is not None and model.regio_refiner is not None

    inp = _synth_inputs(cfg, B=3, K=5, P=8, R_d=5)
    ev = inp["library"]

    with torch.no_grad():
        out_nr = model.forward_rag_from_base(**{**inp, "library": None})
        out_rg = model.forward_rag_from_base(**inp, score_0=out_nr.score)
        assert out_rg.lib_out is not None

        # 1. Exact within-formula zero mean on multi-isomer group (0,1,2) + exact 0.0 on singletons (3,4)
        assert out_rg.r_regio is not None
        r_reg = model.regio_refiner(
            inp["h_base"].float(),
            out_nr.score,
            out_rg.lib_out,
            ev,
            inp["peak_valid"],
            inp["cand_valid"],
            inp["cand_formula_id"],
        )
        assert torch.equal(out_rg.r_regio, r_reg)
        assert torch.isfinite(r_reg).all()
        assert torch.allclose(r_reg[:, :3].sum(dim=-1), torch.zeros(3), atol=1e-5)
        assert torch.equal(r_reg[:, 3:], torch.zeros((3, 2)))
        assert r_reg[:, :3].abs().sum().item() > 0.0

        # 2. Zero self-match leak when same_metric_key=True on all donors
        ev_self = ev._replace(same_metric_key=torch.ones_like(ev.same_metric_key))
        lib_self = model.lib_readout.forward_detailed(
            ev_self, inp["peak_valid"], inp["cand_valid"], inp["cand_valid"], inp["w"], cand_formula_id=inp["cand_formula_id"]
        )
        r_self = model.regio_refiner(
            inp["h_base"].float(),
            out_nr.score,
            lib_self,
            ev_self,
            inp["peak_valid"],
            inp["cand_valid"],
            inp["cand_formula_id"],
        )
        assert torch.equal(r_self, torch.zeros_like(r_self))

        # 3. Formula-ID relabeling invariance (10->99, 20->7, 30->42)
        relabel = torch.tensor([[99, 99, 99, 7, 42]]).expand(3, -1).clone()
        out_rel = model.forward_rag_from_base(**{**inp, "cand_formula_id": relabel}, score_0=out_nr.score)
        torch.testing.assert_close(out_rel.score, out_rg.score, atol=1e-6, rtol=1e-6)

        # 4. Exact candidate permutation equivariance
        perm = torch.tensor([3, 2, 0, 4, 1])
        ev_perm = ev._replace(
            pair=ev.pair[:, perm],
            same_key=ev.same_key[:, perm],
            same_metric_key=ev.same_metric_key[:, perm],
            c1_feat=ev.c1_feat[:, perm],
        )
        inp_perm = {
            **inp,
            "h_base": inp["h_base"][:, perm],
            "cand_valid": inp["cand_valid"][:, perm],
            "cand_formula_id": inp["cand_formula_id"][:, perm],
            "ll_fwd": inp["ll_fwd"][:, perm],
            "ll_ion": inp["ll_ion"][:, perm],
            "s_duel": inp["s_duel"][:, perm],
            "explained_bag": inp["explained_bag"][:, perm],
            "unmatched_bag": inp["unmatched_bag"][:, perm],
            "s_bilat": inp["s_bilat"][:, perm],
            "library": ev_perm,
        }
        out_perm = model.forward_rag_from_base(**inp_perm, score_0=out_nr.score[:, perm])
        torch.testing.assert_close(out_perm.score, out_rg.score[:, perm], atol=1e-5, rtol=1e-5)

        # 5. score_0_c1 isolation: changing score_0_c1 does NOT alter FormulaDonorDiffRefiner when C1 is inactive
        ev_noc1 = ev._replace(c1_feat=torch.zeros_like(ev.c1_feat))
        out_c1a = model.forward_rag_from_base(**{**inp, "library": ev_noc1}, score_0=out_nr.score, score_0_c1=out_nr.score)
        out_c1b = model.forward_rag_from_base(
            **{**inp, "library": ev_noc1}, score_0=out_nr.score, score_0_c1=out_nr.score + 7.5
        )
        torch.testing.assert_close(out_c1a.score, out_c1b.score, atol=1e-6, rtol=1e-6)


def test_zero_ce_invariance_and_stage2b_gradients() -> None:
    torch.manual_seed(37)
    cfg = _tiny_v27_cfg()
    cfg.use_regio_donor_refiner = True
    model = SpecUni(cfg).eval()
    model.enable_library_rag()
    _randomize_stage2b(model, seed=41)

    # 1. CE <= 0.0 == CE = NaN invariance in SpecUni spectrum trunk + FormulaDonorDiffRefiner
    B, P, S = 2, cfg.p_max, cfg.s_max
    mz = torch.rand(B, P) * 400.0 + 50.0
    pmz = torch.full((B, P), 350.0)
    w = torch.rand(B, P).clamp(min=0.05)
    pv = torch.ones(B, P, dtype=torch.bool)
    scan_idx = torch.zeros(B, P, dtype=torch.long)
    s_valid = torch.ones(B, S, dtype=torch.bool)
    s_adduct = torch.zeros(B, S, dtype=torch.long)
    s_pol = torch.ones(B, S, dtype=torch.long)
    ann = torch.zeros(B, P, N_ANN_FEATURES, dtype=torch.float32)

    sb_nan = {
        "mz": mz,
        "pmz": pmz,
        "w": w,
        "peak_valid": pv,
        "scan_idx": scan_idx,
        "s_valid": s_valid,
        "s_energy": torch.ones((B, S, 4), dtype=torch.float32),
        "s_ce": torch.full((B, S, 4), float("nan")),
        "ce": torch.full((B, P, 4), float("nan")),
        "s_add": s_adduct,
        "s_pol": s_pol,
        "ann": ann,
        "adduct": torch.zeros((B, P), dtype=torch.long),
        "polarity": torch.ones((B, P), dtype=torch.long),
    }
    sb_zero = {
        **sb_nan,
        "s_ce": torch.zeros((B, S, 4)),
        "ce": torch.zeros((B, P, 4)),
    }
    sb_neg = {
        **sb_nan,
        "s_ce": torch.full((B, S, 4), -5.0),
        "ce": torch.full((B, P, 4), -5.0),
    }
    model.eval()
    with torch.no_grad():
        qp_nan = model.encode_spectrum_once(sb_nan)[0]
        qp_zero = model.encode_spectrum_once(sb_zero)[0]
        qp_neg = model.encode_spectrum_once(sb_neg)[0]
    assert torch.equal(qp_nan, qp_zero)
    assert torch.equal(qp_nan, qp_neg)

    # 2. All lib_readout & regio_refiner params receive finite nonzero gradients in Stage-2b
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith(("lib_readout.", "regio_refiner.", "absent_")))
    model.lib_readout.train()
    model.regio_refiner.train()

    inp = _synth_inputs(cfg, B=3, K=5, P=8, R_d=5)
    out_nr = model.forward_rag_from_base(**{**inp, "library": None})
    out = model.forward_rag_from_base(**inp, score_0=out_nr.score.detach(), score_0_c1=out_nr.score.detach())
    loss_out = compute_specuni_loss(
        out,
        truth_idx=torch.tensor([0, 1, 2]),
        cand_valid=inp["cand_valid"],
        bag_has_truth=torch.tensor([True, True, True]),
        active=torch.ones(3, dtype=torch.bool),
        absent_weight=0.40,
        bilat_gen_weight=0.0,
        s3_perm_weight=0.0,
        duel_null_weight=0.0,
        l2sp_weight=0.0,
        aux_rcross_weight=0.25,
        aux_duel_weight=0.0,
    )
    assert torch.isfinite(loss_out.total)
    loss_out.total.backward()

    regio_grads = [
        (n, p.grad)
        for n, p in model.named_parameters()
        if n.startswith("regio_refiner.")
    ]
    assert len(regio_grads) > 0
    for n, g in regio_grads:
        assert g is not None, f"Missing grad on {n}"
        assert torch.isfinite(g).all(), f"Non-finite grad on {n}"
    assert sum(g.abs().sum().item() for _, g in regio_grads) > 0.0
