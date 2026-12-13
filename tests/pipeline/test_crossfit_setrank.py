from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from casmi.core.chem import tanimoto
from casmi.core.metric import TIE_RTOL, expected_rr, grouped_rr, key_counts
from casmi.pipeline.crossfit import lgb_baseline
from casmi.pipeline.crossfit.setrank import (
    BayesianFusionHead,
    CenteredSubstructureConsensus,
    CenteredTanimotoConsensus,
    FactorizedTabMSetRanker,
    FeaturePreprocessor,
    HybridPLEEncoder,
    PeakCompetitionBlock,
    PriorTower,
    QueryBitRivalBlock,
    QueryBitUnaryBlock,
    SetRankConfig,
    _unpack_fp_bits,
    hybrid_mrr_ce_loss,
    key_candidate_loss,
    key_listwise_loss,
    listwise_key_ce_loss,
    pairwise_structural_gpu,
    pairwise_tanimoto_gpu,
    truncated_lambdarank_mrr_loss,
    within_group,
)


def _load_train_setrank_module():
    name = "_train_setrank_mod"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().parents[2] / "scripts" / "crossfit" / "train_setrank.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_random_fps(rng: np.random.Generator, b: int, k: int, density: float = 0.08) -> tuple[np.ndarray, torch.Tensor, torch.Tensor]:
    bits = (rng.random((b, k, 2048)) < density).astype(np.uint8)
    packed_u8 = np.packbits(bits, axis=-1)
    packed_u64 = packed_u8.view(np.uint64)
    packed_i64 = torch.from_numpy(packed_u64.view(np.int64).copy())
    pop = torch.from_numpy(bits.sum(axis=-1).astype(np.int64))
    return packed_u64, packed_i64, pop


def _formula_lse(scores: torch.Tensor, formula_id: torch.Tensor, valid: torch.Tensor) -> dict[tuple[int, int, int], float]:
    out: dict[tuple[int, int, int], float] = {}
    b, k_ens, _ = scores.shape
    for bi in range(b):
        v = valid[bi]
        fids = formula_id[bi][v].unique().tolist()
        for f in fids:
            mask = v & (formula_id[bi] == f)
            for ke in range(k_ens):
                vals = scores[bi, ke, mask].double()
                out[(bi, ke, int(f))] = float(torch.logsumexp(vals, dim=0).item())
    return out


def test_strict_additive_factorization_and_prior_budget() -> None:
    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    cfg = SetRankConfig(
        d_model=32,
        d_embed=4,
        n_bins=8,
        n_heads=4,
        n_slots=4,
        top_k=10,
        k_ens=4,
        d_prior=16,
        n_fusion_basis=0,
    )
    spec_pp = FeaturePreprocessor(n_bins=cfg.n_bins).fit(rng.normal(size=(64, 6)))
    prior_pp = FeaturePreprocessor(n_bins=cfg.n_bins).fit(rng.normal(size=(64, 5)))
    model = FactorizedTabMSetRanker(
        n_spec=6,
        n_prior=5,
        n_engines=3,
        monotone_prior_idx=(0, 1),
        monotone_all_idx=(0, 1, 2),
        cfg=cfg,
        spec_preprocessor=spec_pp,
        prior_preprocessor=prior_pp,
    )
    with torch.no_grad():
        nn.init.normal_(model.formula_head.weight, std=0.2)
        nn.init.normal_(model.iso_head.weight, std=0.2)
        nn.init.normal_(model.prior_tower.out_head.weight, std=0.2)
    model.eval()

    b, n = 3, 14
    x_spec = torch.randn(b, n, 6)
    m_spec = torch.zeros(b, n, 6, dtype=torch.bool)
    valid = torch.ones(b, n, dtype=torch.bool)
    valid[0, 11:] = False
    formula_id = torch.randint(0, 4, (b, n))
    key_id = torch.arange(n).unsqueeze(0).expand(b, n).clone()
    raw_eng = torch.randn(b, n, 3)
    eng_valid = torch.ones(b, n, 3, dtype=torch.bool)
    _, fp_i64, fp_pop = _make_random_fps(rng, b, n)

    x_prior_a = torch.randn(b, n, 5)
    m_prior_a = torch.zeros(b, n, 5, dtype=torch.bool)
    x_prior_b = torch.randn(b, n, 5) * 10.0 + 5.0
    x_prior_b[1, 2, 0] = float("nan")
    m_prior_b = torch.zeros(b, n, 5, dtype=torch.bool)
    m_prior_b[1, 2, 0] = True

    with torch.no_grad():
        out_a = model(x_spec, m_spec, x_prior_a, m_prior_a, valid, formula_id, raw_eng, eng_valid, key_id, fp_i64, fp_pop)
        out_b = model(x_spec, m_spec, x_prior_b, m_prior_b, valid, formula_id, raw_eng, eng_valid, key_id, fp_i64, fp_pop)

    assert set(out_a.keys()) == {
        "logits",
        "spec_logits",
        "prior_logits",
        "null_logit",
        "null_logit_spec",
        "prior_aux_logits",
        "fusion_gate",
    }
    assert out_a["fusion_gate"].shape == (b, n)
    assert torch.allclose(out_a["fusion_gate"], torch.ones_like(out_a["fusion_gate"]), atol=1e-6)
    assert torch.equal(out_a["spec_logits"], out_b["spec_logits"])
    assert torch.equal(out_a["null_logit_spec"], out_b["null_logit_spec"])
    assert not torch.allclose(out_a["prior_logits"], out_b["prior_logits"])
    assert torch.allclose(out_a["logits"], out_a["spec_logits"] + out_a["prior_logits"], atol=1e-6)
    expected_aux = F.softplus(model.log_prior_aux_scale) * out_a["prior_logits"]
    assert torch.allclose(out_a["prior_aux_logits"], expected_aux, atol=1e-6)
    assert out_a["prior_logits"].shape == (b, cfg.k_ens, n)
    assert out_a["prior_aux_logits"].shape == (b, cfg.k_ens, n)
    assert out_a["spec_logits"].shape == (b, cfg.k_ens, n)
    assert out_a["null_logit"].shape == (b, cfg.k_ens)
    assert out_a["null_logit_spec"].shape == (b, cfg.k_ens)

    default_cfg = SetRankConfig()
    assert default_cfg.d_prior == 64
    assert default_cfg.d_prior_embed == 4
    assert default_cfg.prior_dropout == 0.20
    assert default_cfg.prior_col_dropout == 0.08
    assert default_cfg.prior_weight_decay == 0.03
    assert default_cfg.prior_loss_weight == 0.15
    assert default_cfg.mono_penalty == 0.15
    assert default_cfg.residual_prior is True
    assert default_cfg.use_peaks is False
    assert default_cfg.use_substructure_consensus is True
    assert default_cfg.use_prior_set_context is True
    assert default_cfg.use_bayesian_fusion is True
    assert default_cfg.n_fusion_basis == 8
    assert default_cfg.d_fusion_spec == 16
    assert default_cfg.fusion_dropout == 0.20
    assert default_cfg.c3_prior_col_idx == -1
    assert default_cfg.spec_asinh_clip == 8.0
    assert default_cfg.loss_mode == "hybrid_mrr"
    assert default_cfg.mrr_loss_weight == 1.0
    assert default_cfg.ce_present_weight == 0.50
    assert default_cfg.ce_absent_weight == 1.0
    assert default_cfg.mrr_tau == 1.0
    with pytest.raises(ValueError):
        SetRankConfig(mono_penalty=-0.1)
    with pytest.raises(ValueError):
        SetRankConfig(loss_mode="unknown")
    with pytest.raises(ValueError):
        SetRankConfig(spec_asinh_clip=0.0)
    with pytest.raises(ValueError):
        SetRankConfig(c3_prior_col_idx=-2)
    with pytest.raises(ValueError):
        SetRankConfig(n_fusion_basis=-1)
    with pytest.raises(ValueError):
        SetRankConfig(d_fusion_spec=-1)
    with pytest.raises(ValueError):
        SetRankConfig(fusion_dropout=1.0)

    large_prior = PriorTower(
        n_prior=50,
        n_bins=20,
        d_prior=48,
        dropout=0.20,
        monotone_prior_idx=tuple(range(15)),
        monotone_all_idx=tuple(range(30)),
        k_ens=8,
        d_embed=4,
        col_dropout=0.15,
    )
    assert sum(p.numel() for p in large_prior.parameters()) < 65_000
    large_prior_no_ctx = PriorTower(
        n_prior=50,
        n_bins=20,
        d_prior=48,
        dropout=0.20,
        monotone_prior_idx=tuple(range(15)),
        monotone_all_idx=tuple(range(30)),
        k_ens=8,
        d_embed=4,
        col_dropout=0.15,
        use_set_context=False,
    )
    assert sum(p.numel() for p in large_prior_no_ctx.parameters()) < 60_000


def test_within_group_partition_preservation() -> None:
    torch.manual_seed(11)
    rng = np.random.default_rng(11)

    b, k_ens, n = 3, 4, 18
    base = torch.randn(b, k_ens, n) * 2.0
    delta = torch.randn(b, k_ens, n) * 3.0
    formula_id = torch.tensor(
        [
            [0, 0, 0, 1, 1, 2, 2, 2, 2, 3, 4, 4, 4, 5, 5, 5, 0, 0],
            [0, 0, 1, 1, 1, 1, 2, 3, 3, 4, 4, 4, 4, 4, 5, 5, 5, 5],
            [0, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 5, 6, 6, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    valid = torch.ones(b, n, dtype=torch.bool)
    valid[0, 15:] = False
    valid[2, 13:] = False

    refined = within_group(base, delta, formula_id, valid)
    lse_before = _formula_lse(base, formula_id, valid)
    lse_after = _formula_lse(refined, formula_id, valid)
    assert lse_before.keys() == lse_after.keys()
    for key in lse_before:
        assert abs(lse_before[key] - lse_after[key]) < 1e-5

    assert torch.allclose(refined[0, :, 9], base[0, :, 9], atol=1e-5)
    assert torch.allclose(
        refined[0, :, 0] - refined[0, :, 1],
        (base[0, :, 0] + delta[0, :, 0]) - (base[0, :, 1] + delta[0, :, 1]),
        atol=1e-5,
    )

    cfg = SetRankConfig(d_model=32, d_embed=4, n_bins=8, n_heads=4, n_slots=4, top_k=8, k_ens=4, d_prior=16)
    model = FactorizedTabMSetRanker(n_spec=5, n_prior=4, n_engines=2, cfg=cfg)
    with torch.no_grad():
        nn.init.normal_(model.formula_head.weight, std=0.3)
        nn.init.normal_(model.iso_head.weight, std=0.5)
    model.eval()
    x_spec = torch.randn(b, n, 5)
    m_spec = torch.zeros(b, n, 5, dtype=torch.bool)
    raw_eng = torch.randn(b, n, 2)
    eng_valid = torch.ones(b, n, 2, dtype=torch.bool)
    _, fp_i64, fp_pop = _make_random_fps(rng, b, n)
    with torch.no_grad():
        spec_logits, u_f, _ = model.forward_spectral(
            x_spec, m_spec, valid, formula_id, raw_eng=raw_eng, eng_valid=eng_valid, fp_bits=fp_i64, fp_pop=fp_pop
        )
    assert not torch.allclose(spec_logits, u_f, atol=1e-4)
    lse_uf = _formula_lse(u_f, formula_id, valid)
    lse_spec = _formula_lse(spec_logits, formula_id, valid)
    for key in lse_uf:
        assert abs(lse_uf[key] - lse_spec[key]) < 1e-5


def test_monotone_ple_gam_and_preprocessor_roundtrip() -> None:
    torch.manual_seed(19)
    rng = np.random.default_rng(19)
    x_train = np.column_stack(
        [
            np.where(rng.random(200) < 0.65, 0.0, rng.exponential(2.5, size=200)),
            (rng.random(200) < 0.25).astype(np.float64),
            rng.normal(1.0, 2.0, size=200),
            np.full(200, 3.0),
            np.full(200, np.nan),
        ]
    )
    pp = FeaturePreprocessor(n_bins=20).fit(x_train)
    pp_rt = FeaturePreprocessor.from_state_dict(pp.state_dict())
    assert np.array_equal(pp.med, pp_rt.med)
    assert np.array_equal(pp.iqr, pp_rt.iqr)
    assert np.array_equal(pp.edges, pp_rt.edges)
    assert np.all(np.isfinite(pp.med)) and np.all(np.isfinite(pp.iqr)) and np.all(np.isfinite(pp.edges))
    assert np.all(pp.iqr > 0.0)

    tower = PriorTower(
        n_prior=5,
        n_bins=20,
        d_prior=16,
        dropout=0.0,
        monotone_prior_idx=(0, 1, 2),
        preprocessor=pp_rt,
    )
    with torch.no_grad():
        nn.init.normal_(tower.w_mono, mean=-1.0, std=2.0)
        nn.init.normal_(tower.w_mono_tail, mean=-1.5, std=1.5)
    tower.eval()

    grid = torch.linspace(-5.0, 25.0, 61)
    for feat_idx in (0, 1, 2):
        x = torch.zeros(1, len(grid), 5)
        x[0, :, feat_idx] = grid
        m = torch.zeros(1, len(grid), 5, dtype=torch.bool)
        with torch.no_grad():
            y_full = tower(x, m)[0]
            y_gam = tower.gam_forward(x, m)[0, 0]
        gam_diffs = y_gam[1:] - y_gam[:-1]
        full_diffs = y_full[:, 1:] - y_full[:, :-1]
        assert torch.all(gam_diffs >= -1e-6)
        assert torch.all(full_diffs >= -1e-6)
        assert float((y_gam[-1] - y_gam[0]).item()) > 0.0
        assert float((y_full[:, -1] - y_full[:, 0]).min().item()) > 0.0


def test_centered_tanimoto_consensus_and_pairwise_gpu() -> None:
    torch.manual_seed(23)
    rng = np.random.default_rng(23)
    b, k, e = 2, 16, 3
    packed_u64, packed_i64, pop = _make_random_fps(rng, b, k, density=0.12)
    tan_torch = pairwise_tanimoto_gpu(packed_i64, pop)
    tan_u8 = pairwise_tanimoto_gpu(packed_i64.contiguous().view(torch.uint8), None)
    assert torch.allclose(tan_torch, tan_u8, atol=1e-6)

    for bi in range(b):
        exact = tanimoto(packed_u64[bi], packed_u64[bi])
        np.fill_diagonal(exact, 0.0)
        assert np.max(np.abs(tan_torch[bi].numpy() - exact)) < 1e-4

    cons = CenteredTanimotoConsensus(n_engines=e, use_tanimoto=True)
    valid = torch.ones(b, k, dtype=torch.bool)
    valid[0, 13:] = False
    formula_id = torch.tensor(
        [
            [0, 0, 0, 0, 1, 1, 1, 2, 3, 3, 4, 4, 4, 0, 0, 0],
            [0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 3, 4, 5, 5, 5, 5],
        ],
        dtype=torch.long,
    )
    same_formula = (formula_id.unsqueeze(2) == formula_id.unsqueeze(1)) & valid.unsqueeze(2) & valid.unsqueeze(1)
    eng_valid = torch.ones(b, k, e, dtype=torch.bool)

    const_scores = torch.full((b, k, e), 3.5)
    out_const = cons(const_scores, eng_valid, tan_torch, valid, same_formula)
    assert torch.max(torch.abs(out_const)).item() < 1e-6

    rand_scores = torch.randn(b, k, e) * 2.0
    out_rand = cons(rand_scores, eng_valid, tan_torch, valid, same_formula)
    assert torch.max(torch.abs(out_rand[0, 7, e:])).item() < 1e-6
    assert torch.max(torch.abs(out_rand[1, 11, e:])).item() < 1e-6
    assert torch.max(torch.abs(out_rand[0, 13:, :])).item() == 0.0

    out_none = cons(rand_scores, eng_valid, None, valid, same_formula)
    assert torch.equal(out_none, torch.zeros_like(out_none))

    cons_off = CenteredTanimotoConsensus(n_engines=e, use_tanimoto=False)
    out_off = cons_off(rand_scores, eng_valid, tan_torch, valid, same_formula)
    assert torch.equal(out_off, torch.zeros_like(out_off))


def test_hybrid_ple_encoder_all_nan_and_missingness_film() -> None:
    torch.manual_seed(31)
    rng = np.random.default_rng(31)
    x_train = rng.normal(size=(80, 5))
    x_train[:, 2] = np.nan
    x_train[:, 4] = 7.0
    pp = FeaturePreprocessor(n_bins=10).fit(x_train)
    enc = HybridPLEEncoder(n_features=5, d_model=24, d_embed=4, n_bins=10, preprocessor=pp)

    x = torch.randn(2, 10, 5)
    x[:, :, 2] = float("nan")
    x[0, 3, 1] = float("nan")
    x[1, 4, 0] = float("inf")
    m = ~torch.isfinite(x)
    out = enc(x, m)
    assert out.shape == (2, 10, 24)
    assert torch.isfinite(out).all()
    out.square().mean().backward()
    for name, p in enc.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name

    with torch.no_grad():
        nn.init.normal_(enc.film[-1].weight, std=0.5)
        x_clean = torch.randn(1, 4, 5)
        m0 = torch.zeros(1, 4, 5, dtype=torch.bool)
        m1 = m0.clone()
        m1[0, 0, 2] = True
        h0 = enc(x_clean, m0)
        h1 = enc(x_clean, m1)
        assert not torch.allclose(h0[0, 0], h1[0, 0])
        assert torch.allclose(h0[0, 1:], h1[0, 1:], atol=1e-6)


def test_key_listwise_loss_and_full_model_gradients() -> None:
    torch.manual_seed(41)
    rng = np.random.default_rng(41)

    b, k_ens, n = 4, 4, 10
    logits = torch.randn(b, k_ens, n, requires_grad=True)
    null_logit = torch.randn(b, k_ens, requires_grad=True)
    valid = torch.tensor(
        [
            [1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
            [1, 1, 1, 1, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 1, 0, 0],
            [1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.bool,
    )
    key_id = torch.tensor(
        [
            [0, 0, 1, 1, 2, 3, 0, 0, 0, 0],
            [0, 1, 2, 2, 0, 0, 0, 0, 0, 0],
            [0, 1, 2, 3, 4, 5, 6, 7, 0, 0],
            [0, 1, 1, 0, 0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    is_true = torch.tensor(
        [
            [1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 1, 0, 0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.bool,
    )

    with torch.no_grad():
        logits[0, :, 0] = 3.0
        logits[0, :, 1] = -2.0
    loss_a = key_listwise_loss(logits, null_logit, valid, key_id, is_true)
    logits_alt = logits.detach().clone()
    logits_alt[0, :, 1] = -5.0
    loss_b = key_listwise_loss(logits_alt, null_logit, valid, key_id, is_true)
    assert torch.allclose(loss_a, loss_b, atol=1e-6)

    member_losses = [
        key_listwise_loss(logits[:, m : m + 1, :], null_logit[:, m : m + 1], valid, key_id, is_true)
        for m in range(k_ens)
    ]
    assert torch.allclose(loss_a, torch.stack(member_losses).mean(), atol=1e-6)

    absent_loss = key_listwise_loss(
        logits[1:2], null_logit[1:2], valid[1:2], key_id[1:2], is_true[1:2]
    )
    exp_absent = []
    for m in range(k_ens):
        k_scores = torch.stack(
            [
                logits[1, m, 0],
                logits[1, m, 1],
                torch.maximum(logits[1, m, 2], logits[1, m, 3]),
                null_logit[1, m],
            ]
        )
        exp_absent.append(-torch.log_softmax(k_scores, dim=0)[-1])
    assert torch.allclose(absent_loss, torch.stack(exp_absent).mean(), atol=1e-6)

    cfg = SetRankConfig(
        d_model=32,
        d_embed=4,
        n_bins=8,
        n_heads=4,
        n_formula_layers=1,
        n_isomer_layers=1,
        n_slots=4,
        top_k=8,
        k_ens=4,
        d_prior=16,
        label_smoothing=0.02,
    )
    model = FactorizedTabMSetRanker(
        n_spec=6,
        n_prior=4,
        n_engines=2,
        monotone_prior_idx=(0, 1),
        monotone_all_idx=(0, 1, 2),
        cfg=cfg,
    )
    x_spec = torch.randn(b, n, 6)
    m_spec = torch.zeros(b, n, 6, dtype=torch.bool)
    x_prior = torch.randn(b, n, 4)
    m_prior = torch.zeros(b, n, 4, dtype=torch.bool)
    formula_id = torch.tensor(
        [
            [0, 0, 0, 1, 1, 2, 0, 0, 0, 0],
            [0, 0, 1, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 1, 2, 2, 3, 3, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    raw_eng = torch.randn(b, n, 2)
    eng_valid = torch.ones(b, n, 2, dtype=torch.bool)
    _, fp_i64, fp_pop = _make_random_fps(rng, b, n)
    sample_w = torch.tensor([1.0, 0.5, 2.0, 1.5])

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = model(x_spec, m_spec, x_prior, m_prior, valid, formula_id, raw_eng, eng_valid, key_id, fp_i64, fp_pop)
    for k_name, tensor in out.items():
        assert tensor.dtype == torch.float32, k_name
        assert torch.isfinite(tensor).all(), k_name

    loss_joint = key_listwise_loss(
        out["logits"], out["null_logit"], valid, key_id, is_true, sample_weight=sample_w, label_smoothing=cfg.label_smoothing
    )
    loss_zp = key_listwise_loss(
        out["spec_logits"],
        out["null_logit_spec"],
        valid,
        key_id,
        is_true,
        sample_weight=sample_w,
        label_smoothing=cfg.label_smoothing,
    )
    loss_prior = key_candidate_loss(
        out["prior_aux_logits"],
        valid,
        key_id,
        is_true,
        label_smoothing=cfg.label_smoothing,
        sample_weight=sample_w,
    )
    total_loss = (
        loss_joint
        + cfg.zp_loss_weight * loss_zp
        + cfg.prior_loss_weight * loss_prior
    )
    assert torch.isfinite(total_loss)
    total_loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name


def test_overfit_synthetic_batch_rr25() -> None:
    torch.manual_seed(53)
    rng = np.random.default_rng(53)
    b, n = 12, 16
    n_spec, n_prior, n_eng = 6, 4, 2

    x_spec = torch.randn(b, n, n_spec) * 0.5
    x_prior = torch.randn(b, n, n_prior) * 0.5
    raw_eng = torch.randn(b, n, n_eng) * 0.5
    valid = torch.ones(b, n, dtype=torch.bool)
    formula_id = torch.arange(n).div(4, rounding_mode="floor").unsqueeze(0).expand(b, n).clone()
    key_id = torch.arange(n).unsqueeze(0).expand(b, n).clone()
    is_true = torch.zeros(b, n, dtype=torch.bool)
    for bi in range(b):
        t_idx = int(rng.integers(0, n))
        is_true[bi, t_idx] = True
        x_spec[bi, t_idx, 0] += 3.0
        x_spec[bi, t_idx, 1] += 2.0
        x_prior[bi, t_idx, 0] += 2.0
        raw_eng[bi, t_idx, :] += 2.5

    m_spec = torch.zeros(b, n, n_spec, dtype=torch.bool)
    m_prior = torch.zeros(b, n, n_prior, dtype=torch.bool)
    eng_valid = torch.ones(b, n, n_eng, dtype=torch.bool)
    _, fp_i64, fp_pop = _make_random_fps(rng, b, n)

    cfg = SetRankConfig(
        d_model=32,
        d_embed=4,
        n_bins=8,
        n_heads=4,
        n_formula_layers=1,
        n_isomer_layers=1,
        n_slots=4,
        top_k=12,
        k_ens=4,
        d_prior=16,
        dropout=0.0,
        prior_dropout=0.0,
        prior_col_dropout=0.0,
        label_smoothing=0.0,
        lr=1e-2,
    )
    spec_pp = FeaturePreprocessor(n_bins=cfg.n_bins).fit(x_spec.reshape(-1, n_spec).numpy())
    prior_pp = FeaturePreprocessor(n_bins=cfg.n_bins).fit(x_prior.reshape(-1, n_prior).numpy())
    model = FactorizedTabMSetRanker(
        n_spec=n_spec,
        n_prior=n_prior,
        n_engines=n_eng,
        monotone_prior_idx=(0, 1),
        cfg=cfg,
        spec_preprocessor=spec_pp,
        prior_preprocessor=prior_pp,
    )
    opt = torch.optim.AdamW(model.parameter_groups(), lr=cfg.lr)

    losses: list[float] = []
    for _ in range(25):
        opt.zero_grad(set_to_none=True)
        out = model(x_spec, m_spec, x_prior, m_prior, valid, formula_id, raw_eng, eng_valid, key_id, fp_i64, fp_pop)
        loss = (
            key_listwise_loss(out["logits"], out["null_logit"], valid, key_id, is_true)
            + cfg.zp_loss_weight * key_listwise_loss(out["spec_logits"], out["null_logit_spec"], valid, key_id, is_true)
            + cfg.prior_loss_weight * key_candidate_loss(out["prior_aux_logits"], valid, key_id, is_true)
        )
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < 0.25 * losses[0]

    model.eval()
    with torch.no_grad():
        out = model(x_spec, m_spec, x_prior, m_prior, valid, formula_id, raw_eng, eng_valid, key_id, fp_i64, fp_pop)
    scores = out["logits"].mean(dim=1).numpy().reshape(-1)
    truth = is_true.numpy().reshape(-1)
    starts = np.arange(0, b * n, n, dtype=np.int64)
    _, better, tied, listed = key_counts(starts, truth, scores)
    rr = float(np.mean(np.where(listed, expected_rr(better, tied), 0.0)))
    assert rr > 0.95


def test_preprocessor_degenerate_iqr_and_constant_guard() -> None:
    n = 100
    col_const = np.full(n, 4.25, dtype=np.float64)
    col_sparse_sd = np.zeros(n, dtype=np.float64)
    col_sparse_sd[:10] = 1.0
    col_sparse_tiny = np.zeros(n, dtype=np.float64)
    col_sparse_tiny[:10] = 1e-4
    col_nan = np.full(n, np.nan, dtype=np.float64)
    col_norm = np.linspace(-2.0, 2.0, n, dtype=np.float64)

    x = np.column_stack([col_const, col_sparse_sd, col_sparse_tiny, col_nan, col_norm])
    pp = FeaturePreprocessor(n_bins=10).fit(x)
    assert pp.iqr is not None

    assert float(pp.iqr[0]) == 1.0
    assert abs(float(pp.iqr[1]) - float(np.std(col_sparse_sd))) < 1e-6
    assert abs(float(pp.iqr[2]) - 1e-3) < 1e-7
    assert float(pp.iqr[3]) == 1.0
    exp_norm = max(float(np.quantile(col_norm, 0.75) - np.quantile(col_norm, 0.25)), float(np.std(col_norm)))
    assert abs(float(pp.iqr[4]) - exp_norm) < 1e-6


def test_prior_tower_ood_bounded_and_col_dropout() -> None:
    torch.manual_seed(61)
    rng = np.random.default_rng(61)
    x_train = rng.normal(0.0, 1.0, size=(200, 6))
    pp = FeaturePreprocessor(n_bins=12).fit(x_train)
    tower = PriorTower(
        n_prior=6,
        n_bins=12,
        d_prior=32,
        dropout=0.2,
        monotone_prior_idx=(0, 1),
        monotone_all_idx=(0, 1, 2),
        preprocessor=pp,
        k_ens=4,
        d_embed=2,
        col_dropout=0.25,
    )
    with torch.no_grad():
        nn.init.normal_(tower.out_head.weight, std=0.2)
        nn.init.normal_(tower.film[-1].weight, std=0.2)

    x_mod = torch.full((2, 5, 6), 1e3)
    x_huge = torch.full((2, 5, 6), 1e6)
    x_neg_mod = torch.full((2, 5, 6), -1e3)
    x_neg_huge = torch.full((2, 5, 6), -1e6)
    m = torch.zeros(2, 5, 6, dtype=torch.bool)

    tower.eval()
    with torch.no_grad():
        y_mod = tower(x_mod, m)
        y_huge = tower(x_huge, m)
        y_nmod = tower(x_neg_mod, m)
        y_nhuge = tower(x_neg_huge, m)

    assert y_huge.shape == (2, 4, 5)
    assert torch.isfinite(y_huge).all()
    assert torch.isfinite(y_nhuge).all()
    assert torch.allclose(y_mod, y_huge, atol=1e-6)
    assert torch.allclose(y_nmod, y_nhuge, atol=1e-6)
    assert float(y_huge.abs().max().item()) < 50.0

    tower.train()
    y_tr = tower(x_huge, m)
    assert y_tr.shape == (2, 4, 5)
    assert torch.isfinite(y_tr).all()


def test_tier1a_formula_pooling_mf_invariance() -> None:
    torch.manual_seed(71)
    cfg = SetRankConfig(
        d_model=32,
        d_embed=4,
        n_bins=8,
        n_heads=4,
        n_formula_layers=1,
        n_isomer_layers=0,
        n_slots=4,
        top_k=16,
        k_ens=4,
        d_prior=16,
        dropout=0.0,
    )
    model = FactorizedTabMSetRanker(n_spec=4, n_prior=3, n_engines=0, cfg=cfg)
    with torch.no_grad():
        nn.init.normal_(model.formula_head.weight, std=0.5)
    model.eval()
    assert model.formula_stat_proj.in_features == 1

    b_const, n_tot = 2, 51
    x_const = torch.randn(b_const, 1, 4).expand(b_const, n_tot, 4).clone()
    m_const = torch.zeros(b_const, n_tot, 4, dtype=torch.bool)
    val_const = torch.ones(b_const, n_tot, dtype=torch.bool)
    fid_const = torch.zeros(b_const, n_tot, dtype=torch.long)
    fid_const[:, 1:] = 1
    with torch.no_grad():
        _, u_f_const, _ = model.forward_spectral(x_const, m_const, val_const, fid_const, f_max=2)
    assert torch.allclose(u_f_const[:, :, 0], u_f_const[:, :, 1], atol=1e-5)

    captured: list[torch.Tensor] = []

    def _capture_hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
        captured.append(inp[0].detach())

    handle = model.formula_stat_proj.register_forward_hook(_capture_hook)
    try:
        b_mc = 256
        x_mc = torch.randn(b_mc, n_tot, 4)
        m_mc = torch.zeros(b_mc, n_tot, 4, dtype=torch.bool)
        val_mc = torch.ones(b_mc, n_tot, dtype=torch.bool)
        fid_mc = torch.zeros(b_mc, n_tot, dtype=torch.long)
        fid_mc[:, 1:] = 1
        with torch.no_grad():
            model.forward_spectral(x_mc, m_mc, val_mc, fid_mc, f_max=2)
    finally:
        handle.remove()

    f_stats = captured[0].reshape(b_mc, cfg.k_ens, 2, 1)
    mean_f0 = float(f_stats[:, :, 0, 0].mean().item())
    mean_f1 = float(f_stats[:, :, 1, 0].mean().item())
    assert abs(mean_f0) < 0.08
    assert abs(mean_f1) < 0.08
    assert abs(mean_f0 - mean_f1) < 0.10


def test_prior_tower_soft_monotonicity_penalty_and_grad_flow() -> None:
    torch.manual_seed(83)
    rng = np.random.default_rng(83)
    n_prior = 6
    x_fit = rng.normal(0.0, 1.0, size=(300, n_prior))
    pp = FeaturePreprocessor(n_bins=12).fit(x_fit)
    tower = PriorTower(
        n_prior=n_prior,
        n_bins=12,
        d_prior=32,
        dropout=0.20,
        monotone_prior_idx=(0, 1),
        monotone_all_idx=(0, 1, 2, 3),
        k_ens=4,
        d_embed=4,
        col_dropout=0.20,
        preprocessor=pp,
    )

    x_check = torch.randn(6, 16, n_prior)
    m_check = torch.rand(6, 16, n_prior) < 0.1
    valid_check = torch.ones(6, 16, dtype=torch.bool)
    valid_check[0, 12:] = False
    delta_check = torch.full((6, 16), 1.5)

    tower.eval()
    with torch.no_grad():
        base_eval = tower(x_check, m_check)
        pen_init_eval = tower.monotonicity_penalty(x_check, m_check, valid_check, base_eval, 0, delta_check)
    assert float(pen_init_eval.item()) == 0.0

    tower.train()
    base_tr = tower(x_check, m_check)
    pen_init_tr = tower.monotonicity_penalty(x_check, m_check, valid_check, base_tr, 0, delta_check)
    assert float(pen_init_tr.item()) == 0.0

    opt = torch.optim.Adam(tower.parameters(), lr=2e-2)
    for _ in range(35):
        opt.zero_grad(set_to_none=True)
        xb = torch.randn(8, 16, n_prior)
        mb = torch.zeros(8, 16, n_prior, dtype=torch.bool)
        yb = tower(xb, mb)
        target = (
            -3.0 * torch.tanh(xb[..., 0])
            + 2.5 * torch.tanh(xb[..., 2]) * torch.tanh(xb[..., 4])
        ).unsqueeze(1).expand_as(yb)
        ((yb - target) ** 2).mean().backward()
        opt.step()

    tower.eval()
    with torch.no_grad():
        base_inv = tower(x_check, m_check)
        pen_before = float(
            tower.monotonicity_penalty(x_check, m_check, valid_check, base_inv, 0, delta_check).item()
        )
    assert pen_before > 0.1

    tower.train()
    opt.zero_grad(set_to_none=True)
    y_grad = tower(x_check, m_check)
    pen_grad = tower.monotonicity_penalty(x_check, m_check, valid_check, y_grad, 0, delta_check)
    (y_grad.square().mean() * 0.01 + 0.5 * pen_grad).backward()
    assert tower.ple_weight.grad is not None
    assert tower.block1.w_gv.weight.grad is not None
    assert tower.block1.w_out.weight.grad is not None
    assert float(tower.ple_weight.grad.norm().item()) > 1e-4
    assert float(tower.block1.w_gv.weight.grad.norm().item()) > 1e-4
    assert float(tower.block1.w_out.weight.grad.norm().item()) > 1e-4

    for _ in range(40):
        opt.zero_grad(set_to_none=True)
        yb = tower(x_check, m_check)
        pen_step = tower.monotonicity_penalty(x_check, m_check, valid_check, yb, 0, delta_check)
        pen_step.backward()
        opt.step()

    tower.eval()
    with torch.no_grad():
        base_after = tower(x_check, m_check)
        pen_after = float(
            tower.monotonicity_penalty(x_check, m_check, valid_check, base_after, 0, delta_check).item()
        )
    assert pen_after < 0.1 * pen_before

    m_zero = torch.zeros_like(m_check)
    x_00 = x_check.clone()
    x_10 = x_check.clone()
    x_01 = x_check.clone()
    x_11 = x_check.clone()
    x_10[..., 2] = x_10[..., 2] + 2.0
    x_01[..., 4] = x_01[..., 4] + 2.0
    x_11[..., 2] = x_11[..., 2] + 2.0
    x_11[..., 4] = x_11[..., 4] + 2.0
    with torch.no_grad():
        mixed = tower(x_11, m_zero) - tower(x_10, m_zero) - tower(x_01, m_zero) + tower(x_00, m_zero)
    assert float(mixed.abs().max().item()) > 1e-2


def test_prior_tower_edge_cases_no_mono_and_all_mono() -> None:
    torch.manual_seed(89)
    rng = np.random.default_rng(89)
    pp = FeaturePreprocessor(n_bins=10).fit(rng.normal(size=(120, 4)))

    no_mono = PriorTower(
        n_prior=4,
        n_bins=10,
        d_prior=16,
        dropout=0.1,
        monotone_prior_idx=(),
        monotone_all_idx=(),
        k_ens=4,
        d_embed=4,
        col_dropout=0.15,
        preprocessor=pp,
    )
    assert no_mono.w_mono is None and no_mono.w_mono_tail is None
    with torch.no_grad():
        nn.init.normal_(no_mono.out_head.weight, std=0.2)
    x = torch.randn(3, 8, 4)
    m = torch.zeros(3, 8, 4, dtype=torch.bool)
    y_free = no_mono(x, m)
    assert y_free.shape == (3, 4, 8)
    assert torch.isfinite(y_free).all()
    y_free.square().mean().backward()
    for name, p in no_mono.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name

    all_mono = PriorTower(
        n_prior=4,
        n_bins=10,
        d_prior=16,
        dropout=0.1,
        monotone_prior_idx=(0, 1),
        monotone_all_idx=(0, 1, 2, 3),
        k_ens=4,
        d_embed=4,
        col_dropout=0.15,
        preprocessor=pp,
    )
    x_nan = x.clone()
    x_nan[0, 0, 2] = float("nan")
    valid_none = torch.zeros(3, 8, dtype=torch.bool)
    delta = torch.ones(3, 8)
    y_m = all_mono(x_nan, m)
    pen_empty = all_mono.monotonicity_penalty(x_nan, m, valid_none, y_m, 2, delta)
    assert float(pen_empty.item()) == 0.0
    (y_m.square().mean() + pen_empty).backward()
    for name, p in all_mono.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name


def test_prior_aux_logits_scale_decoupling() -> None:
    torch.manual_seed(91)
    rng = np.random.default_rng(91)
    cfg = SetRankConfig(
        d_model=32,
        d_embed=4,
        n_bins=8,
        n_heads=4,
        n_formula_layers=1,
        n_isomer_layers=1,
        n_slots=4,
        top_k=8,
        k_ens=4,
        d_prior=16,
        dropout=0.0,
        prior_dropout=0.0,
        prior_col_dropout=0.0,
    )
    model = FactorizedTabMSetRanker(
        n_spec=5,
        n_prior=4,
        n_engines=2,
        monotone_prior_idx=(0,),
        monotone_all_idx=(0, 1),
        cfg=cfg,
    )
    model.eval()
    b, n = 3, 10
    x_spec = torch.randn(b, n, 5)
    m_spec = torch.zeros(b, n, 5, dtype=torch.bool)
    x_prior = torch.randn(b, n, 4)
    m_prior = torch.zeros(b, n, 4, dtype=torch.bool)
    valid = torch.ones(b, n, dtype=torch.bool)
    formula_id = torch.randint(0, 3, (b, n))
    key_id = torch.arange(n).unsqueeze(0).expand(b, n).clone()
    is_true = torch.zeros(b, n, dtype=torch.bool)
    is_true[:, 0] = True
    raw_eng = torch.randn(b, n, 2)
    eng_valid = torch.ones(b, n, 2, dtype=torch.bool)
    _, fp_i64, fp_pop = _make_random_fps(rng, b, n)

    with torch.no_grad():
        out_a = model(x_spec, m_spec, x_prior, m_prior, valid, formula_id, raw_eng, eng_valid, key_id, fp_i64, fp_pop)
        model.log_prior_aux_scale.fill_(3.0)
        out_b = model(x_spec, m_spec, x_prior, m_prior, valid, formula_id, raw_eng, eng_valid, key_id, fp_i64, fp_pop)

    assert torch.equal(out_a["prior_logits"], out_b["prior_logits"])
    assert torch.equal(out_a["logits"], out_b["logits"])
    assert torch.equal(out_a["spec_logits"], out_b["spec_logits"])
    ratio = float((F.softplus(torch.tensor(3.0)) / F.softplus(torch.tensor(1.5))).item())
    assert torch.allclose(out_b["prior_aux_logits"], out_a["prior_aux_logits"] * ratio, atol=1e-5)

    model.zero_grad(set_to_none=True)
    out_j = model(x_spec, m_spec, x_prior, m_prior, valid, formula_id, raw_eng, eng_valid, key_id, fp_i64, fp_pop)
    key_listwise_loss(out_j["logits"], out_j["null_logit"], valid, key_id, is_true).backward()
    assert model.log_prior_aux_scale.grad is None

    model.zero_grad(set_to_none=True)
    out_p = model(x_spec, m_spec, x_prior, m_prior, valid, formula_id, raw_eng, eng_valid, key_id, fp_i64, fp_pop)
    key_candidate_loss(out_p["prior_aux_logits"], valid, key_id, is_true).backward()
    assert model.log_prior_aux_scale.grad is not None
    assert float(model.log_prior_aux_scale.grad.abs().item()) > 0.0


def test_parameter_groups_mono_no_decay() -> None:
    cfg = SetRankConfig(
        d_model=32,
        d_embed=4,
        n_bins=8,
        n_heads=4,
        n_slots=4,
        top_k=8,
        k_ens=4,
        d_prior=16,
        weight_decay=0.05,
        prior_weight_decay=0.03,
    )
    model = FactorizedTabMSetRanker(
        n_spec=5,
        n_prior=6,
        n_engines=2,
        monotone_prior_idx=(0, 1),
        monotone_all_idx=(0, 1, 2),
        cfg=cfg,
    )
    wd_by_id: dict[int, float] = {}
    for g in model.parameter_groups():
        for p in g["params"]:
            wd_by_id[id(p)] = float(g["weight_decay"])

    pt = model.prior_tower
    assert pt.w_mono is not None and pt.w_mono_tail is not None
    assert wd_by_id[id(pt.w_mono)] == 0.0
    assert wd_by_id[id(pt.w_mono_tail)] == 0.0
    assert wd_by_id[id(model.log_prior_aux_scale)] == 0.0
    assert wd_by_id[id(pt.in_proj.bias)] == 0.0
    assert wd_by_id[id(pt.out_norm.weight)] == 0.0
    assert pt.out_head.bias is not None
    assert wd_by_id[id(pt.out_head.bias)] == 0.0
    assert wd_by_id[id(pt.ple_weight)] == cfg.prior_weight_decay
    assert wd_by_id[id(pt.in_proj.weight)] == cfg.prior_weight_decay
    assert wd_by_id[id(pt.block1.w_gv.weight)] == cfg.prior_weight_decay
    assert wd_by_id[id(pt.block1.w_out.weight)] == cfg.prior_weight_decay
    assert wd_by_id[id(pt.block2.w_gv.weight)] == cfg.prior_weight_decay
    assert wd_by_id[id(pt.out_head.weight)] == cfg.prior_weight_decay
    assert wd_by_id[id(model.spec_encoder.proj.weight)] == cfg.weight_decay


def test_key_candidate_loss_semantics() -> None:
    torch.manual_seed(97)
    b, k_ens, n = 3, 2, 6
    logits = torch.randn(b, k_ens, n, requires_grad=True)
    valid = torch.tensor(
        [
            [1, 1, 1, 1, 0, 0],
            [1, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 1, 0],
        ],
        dtype=torch.bool,
    )
    key_id = torch.tensor(
        [
            [0, 0, 1, 2, 0, 0],
            [0, 1, 2, 0, 0, 0],
            [0, 1, 1, 2, 3, 0],
        ],
        dtype=torch.long,
    )
    is_true = torch.tensor(
        [
            [1, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0],
        ],
        dtype=torch.bool,
    )
    with torch.no_grad():
        logits[0, :, 0] = 2.5
        logits[0, :, 1] = -3.0

    loss = key_candidate_loss(logits, valid, key_id, is_true, label_smoothing=0.0, k_max=6)
    loss.backward()
    assert logits.grad is not None
    assert torch.all(logits.grad[1] == 0.0)
    assert torch.all(logits.grad[0, :, 1] == 0.0)

    exp_bags = []
    for m in range(k_ens):
        k0 = torch.stack([torch.maximum(logits[0, m, 0], logits[0, m, 1]), logits[0, m, 2], logits[0, m, 3]])
        l0 = -torch.log_softmax(k0, dim=0)[0]
        k2 = torch.stack(
            [logits[2, m, 0], torch.maximum(logits[2, m, 1], logits[2, m, 2]), logits[2, m, 3], logits[2, m, 4]]
        )
        l2 = -torch.log_softmax(k2, dim=0)[2]
        exp_bags.append(0.5 * (l0 + l2))
    assert torch.allclose(loss, torch.stack(exp_bags).mean(), atol=1e-6)

    logits_none = torch.randn(b, k_ens, n, requires_grad=True)
    loss_none = key_candidate_loss(logits_none, valid, key_id, torch.zeros_like(is_true), k_max=6)
    assert float(loss_none.item()) == 0.0
    loss_none.backward()
    assert logits_none.grad is not None
    assert torch.all(logits_none.grad == 0.0)


def test_recompute_derived_gpu_parity_without_fgap_and_const_priors() -> None:
    mod = _load_train_setrank_module()
    schema = lgb_baseline.FeatureSchema(
        spectral_cols=("s1", "s2"),
        prior_cols=("p1", "log1p_pc_literature", "in_coconut"),
        shape_cols=("log1p_n_cands", "log1p_n_formulas"),
        np_clear_cols=("in_coconut",),
        categorical_cols=(),
        ppm_col="ppm",
        bag_col="bag",
        formula_col="formula",
        truth_col="is_true",
        key_col="metric_key",
        lit_col="log1p_pc_literature",
        np_flag_cols=("in_coconut",),
    )
    df = pl.DataFrame(
        {
            "bag": [0, 0, 0, 0, 0, 1, 1, 1, 1],
            "formula": ["F1", "F1", "F2", "F2", "F2", "FA", "FA", "FB", "FB"],
            "metric_key": ["k0", "k1", "k2", "k3", "k4", "k5", "k6", "k7", "k8"],
            "is_true": [True, False, False, False, False, False, True, False, False],
            "s1": [1.0, 2.5, 0.5, 4.0, 2.0, -1.0, 3.0, 0.0, 1.5],
            "s2": [0.2, float("nan"), 1.5, 1.5, 0.8, 2.0, 2.0, -0.5, 0.5],
            "ppm": [0.5, -1.2, 0.1, 2.0, -0.3, 0.0, 1.0, -2.0, 0.4],
            "p1": [0.1, 0.9, 0.4, 0.2, 0.7, 0.3, 0.8, 0.5, 0.1],
            "log1p_pc_literature": [2.0, 0.0, 1.0, 3.0, 0.5, 1.5, 2.5, 0.0, 0.2],
            "in_coconut": [1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0],
            "log1p_n_cands": [np.log1p(5.0)] * 5 + [np.log1p(4.0)] * 4,
            "log1p_n_formulas": [np.log1p(2.0)] * 9,
        }
    )

    _, feature_names, group_map = lgb_baseline.build_features(df.head(0), schema)
    spec_cols, prior_cols = mod._select_feature_cols(feature_names, group_map)
    assert not any(c.endswith("_fgap") or c.endswith("_fmax_gap") for c in spec_cols)
    assert "s1_fmean" in spec_cols and "s1_gap" in spec_cols and "s1_pct" in spec_cols
    assert not (set(prior_cols) & {"n_cands", "log1p_n_cands", "n_formulas", "log1p_n_formulas"})

    spec_idx = [feature_names.index(c) for c in spec_cols]
    prior_idx = [feature_names.index(c) for c in prior_cols]
    dspec = mod._DeviceDerivedSpec(mod._build_derived_spec(spec_cols, prior_cols, schema), torch.device("cpu"))
    assert dspec.spec_fgap.numel() == 0 and dspec.spec_fmax_gap.numel() == 0
    assert dspec.spec.idx_n_cands == -1 and dspec.spec.idx_n_formulas == -1

    starts = np.array([0, 5], dtype=np.int64)
    ends = np.array([5, 9], dtype=np.int64)
    xs_all, xp_all = mod._extract_split_features(df, schema, starts, ends, spec_idx, prior_idx, {})
    fid_all, _ = mod._compute_bag_ids(df, schema)

    keep_mask = np.array([True, False, True, True, True, True, True, False, True], dtype=bool)
    b, n_pad = 2, 5
    xs_t = torch.full((b, n_pad, len(spec_cols)), float("nan"))
    xp_t = torch.full((b, n_pad, len(prior_cols)), float("nan"))
    val_t = torch.zeros((b, n_pad), dtype=torch.bool)
    fid_t = torch.zeros((b, n_pad), dtype=torch.long)
    for bi in range(b):
        s, e = int(starts[bi]), int(ends[bi])
        ln = e - s
        xs_t[bi, :ln] = torch.from_numpy(xs_all[s:e])
        xp_t[bi, :ln] = torch.from_numpy(xp_all[s:e])
        val_t[bi, :ln] = torch.from_numpy(keep_mask[s:e])
        fid_t[bi, :ln] = torch.from_numpy(fid_all[s:e].astype(np.int64))

    xs_rec, xp_rec = mod._recompute_derived_gpu(xs_t, xp_t, val_t, fid_t, None, dspec)

    sub_df = df.filter(pl.Series(keep_mask))
    sub_mat = lgb_baseline.build_features(sub_df, schema)[0].to_numpy()
    exp_xs = sub_mat[:, spec_idx]
    exp_xp = sub_mat[:, prior_idx]

    got_xs = xs_rec[val_t].numpy()
    got_xp = xp_rec[val_t].numpy()
    assert np.allclose(got_xs, exp_xs, atol=1e-5, equal_nan=True)
    assert np.allclose(got_xp, exp_xp, atol=1e-5, equal_nan=True)


def test_panel_trained_mask_excludes_unobserved_molecules() -> None:
    mod = _load_train_setrank_module()
    outer_fit_mol = np.array([True, True, True, False, True, True], dtype=bool)
    bag_mol = np.array([0, 2, 3, 4], dtype=np.int64)
    non_empty = np.array([True, True, True, False], dtype=bool)
    trained = mod._panel_trained_mask(outer_fit_mol, bag_mol, non_empty, n_mols=6)
    expected = np.array([True, False, True, False, False, False], dtype=bool)
    assert np.array_equal(trained, expected)


def test_derived_spec_excludes_log1p_n_cids_and_selects_monotone_all_idx() -> None:
    mod = _load_train_setrank_module()
    schema = lgb_baseline.FeatureSchema(
        spectral_cols=("s1",),
        prior_cols=("log1p_n_cids", "in_coconut", "log1p_pc_literature", "is_c3", "np_likeness"),
        shape_cols=(),
        np_clear_cols=("log1p_n_cids", "in_coconut", "log1p_pc_literature"),
        categorical_cols=(),
        ppm_col="ppm",
        bag_col="bag",
        formula_col="formula",
        truth_col="is_true",
        key_col="metric_key",
        lit_col="log1p_pc_literature",
        np_flag_cols=("in_coconut",),
    )
    prior_cols = [
        "log1p_n_cids",
        "log1p_n_cids_gap",
        "log1p_n_cids_pct",
        "log1p_n_cids_fgap",
        "log1p_n_cids_fmax_gap",
        "in_coconut",
        "log1p_pc_literature",
        "log1p_pc_literature_gap",
        "log1p_pc_literature_pct",
        "is_c3",
        "np_likeness",
        "np_likeness_gap",
        "np_likeness_pct",
    ]
    dspec = mod._build_derived_spec(["s1"], prior_cols, schema)
    cleared_names = {prior_cols[i] for i in dspec.idx_np_clear_num}
    assert "log1p_n_cids" not in cleared_names
    assert cleared_names == {"in_coconut", "log1p_pc_literature"}

    mono_raw, mono_all = mod._select_monotone_indices(
        prior_cols,
        ("log1p_n_cids", "in_coconut", "log1p_pc_literature"),
    )
    assert [prior_cols[i] for i in mono_raw] == ["log1p_n_cids", "in_coconut", "log1p_pc_literature"]
    assert [prior_cols[i] for i in mono_all] == [
        "log1p_n_cids",
        "log1p_n_cids_gap",
        "log1p_n_cids_pct",
        "log1p_n_cids_fgap",
        "log1p_n_cids_fmax_gap",
        "in_coconut",
        "log1p_pc_literature",
        "log1p_pc_literature_gap",
        "log1p_pc_literature_pct",
    ]


def test_eval_subset_rr_fast_exact_parity_with_grouped_rr() -> None:
    mod = _load_train_setrank_module()
    bag_specs: list[tuple[list[str | None], list[bool], list[float]]] = [
        (
            ["a", "a", "b", "b", "c", None, None],
            [True, False, False, False, False, False, False],
            [1.0, 2.0, 2.0 + 5e-6, 0.5, 3.0, 2.0, float("nan")],
        ),
        (
            ["x", "y", "z", "w"],
            [False, False, False, False],
            [5.0, 4.0, 3.0, 2.0],
        ),
        (
            ["t", "n1", "n2", "n3"],
            [True, False, False, False],
            [500.0, 500.0 + 500.0 * TIE_RTOL * 0.5, 500.0 + 500.0 * TIE_RTOL * 2.0, 100.0],
        ),
        (
            ["t"] + [f"b{i}" for i in range(24)] + ["tie1", "tie2", "tie2"],
            [True] + [False] * 27,
            [1.0] + [2.0] * 24 + [1.0, 1.0, 0.1],
        ),
        (
            ["t"] + [f"b{i}" for i in range(26)],
            [True] + [False] * 26,
            [0.0] + [1.0] * 26,
        ),
        (
            ["t_nan", "n1", "n2"],
            [True, False, False],
            [float("nan"), 1.0, 2.0],
        ),
        (
            ["t1", "t2", "n1", "n2"],
            [True, True, False, False],
            [1.0, 4.0, 4.0, 5.0],
        ),
    ]
    rows_bag: list[int] = []
    rows_key: list[str | None] = []
    rows_true: list[bool] = []
    rows_score: list[float] = []
    for bi, (ks, ts, ss) in enumerate(bag_specs):
        rows_bag.extend([bi] * len(ks))
        rows_key.extend(ks)
        rows_true.extend(ts)
        rows_score.extend(ss)

    df = pl.DataFrame(
        {
            "bag": rows_bag,
            "formula": ["F0"] * len(rows_bag),
            "metric_key": pl.Series(rows_key, dtype=pl.String),
            "is_true": rows_true,
        }
    )
    schema = lgb_baseline.FeatureSchema(
        spectral_cols=("s1",),
        prior_cols=("p1",),
        shape_cols=(),
        np_clear_cols=(),
        categorical_cols=(),
        bag_col="bag",
        formula_col="formula",
        truth_col="is_true",
        key_col="metric_key",
    )
    _, kid_all = mod._compute_bag_ids(df, schema)
    sizes = np.array([len(s[0]) for s in bag_specs], dtype=np.int64)
    starts = np.r_[0, np.cumsum(sizes[:-1])].astype(np.int64)
    ends = np.cumsum(sizes).astype(np.int64)

    b = len(bag_specs)
    pad_n = int(sizes.max()) + 3
    scores_t = torch.full((b, pad_n), 999.0, dtype=torch.float64)
    valid_t = torch.zeros((b, pad_n), dtype=torch.bool)
    kid_t = torch.zeros((b, pad_n), dtype=torch.long)
    true_t = torch.zeros((b, pad_n), dtype=torch.bool)
    for bi in range(b):
        s, e = int(starts[bi]), int(ends[bi])
        ln = e - s
        scores_t[bi, :ln] = torch.tensor(rows_score[s:e], dtype=torch.float64)
        valid_t[bi, :ln] = True
        kid_t[bi, :ln] = torch.from_numpy(kid_all[s:e].astype(np.int64))
        true_t[bi, :ln] = torch.tensor(rows_true[s:e], dtype=torch.bool)

    got_rr = mod._eval_subset_rr_fast(scores_t, valid_t, kid_t, true_t)
    exp_raw = grouped_rr(starts, np.asarray(rows_true, dtype=bool), np.asarray(rows_score, dtype=np.float64), keys=rows_key)
    exp_rr = np.nan_to_num(exp_raw, nan=0.0)
    assert np.allclose(got_rr, exp_rr, atol=1e-12, rtol=0.0)

    got_rr_kmax = mod._eval_subset_rr_fast(scores_t, valid_t, kid_t, true_t, k_max=pad_n)
    assert np.allclose(got_rr_kmax, exp_rr, atol=1e-12, rtol=0.0)

    rng = np.random.default_rng(101)
    n_rows = len(rows_bag)
    xs = rng.normal(size=(n_rows, 4)).astype(np.float32)
    xp = rng.normal(size=(n_rows, 3)).astype(np.float32)
    fid = np.zeros(n_rows, dtype=np.int32)
    loader = mod._build_bucketed_batches(
        np.arange(b, dtype=np.int64),
        starts,
        ends,
        xs,
        xp,
        fid,
        kid_all,
        np.asarray(rows_true, dtype=bool),
        None,
        None,
        None,
        np.zeros(b, dtype=bool),
        None,
        batch_size=3,
        pin=False,
    )
    cfg = SetRankConfig(
        d_model=16,
        d_embed=4,
        n_bins=6,
        n_heads=2,
        n_formula_layers=1,
        n_isomer_layers=1,
        n_slots=2,
        top_k=8,
        k_ens=2,
        d_prior=8,
        use_tanimoto=False,
    )
    torch.manual_seed(101)
    model = FactorizedTabMSetRanker(n_spec=4, n_prior=3, n_engines=0, cfg=cfg)
    model.eval()
    fast_mean = mod._eval_subset_rr_gpu(model, loader, torch.device("cpu"), False)
    pred_oof, _, _, _ = mod._predict_batches(model, loader, starts, ends, n_rows, b, torch.device("cpu"), False)
    ref_mean = mod._eval_subset_rr(
        pred_oof,
        np.asarray(rows_true, dtype=bool),
        rows_key,
        starts,
        ends,
        np.arange(b, dtype=np.int64),
    )
    assert abs(fast_mean - ref_mean) < 1e-12


def _make_tiny_training_fixture(seed: int = 123):
    mod = _load_train_setrank_module()
    rng = np.random.default_rng(seed)
    n_bags = 8
    lens = np.full(n_bags, 8, dtype=np.int64)
    starts = np.r_[0, np.cumsum(lens[:-1])].astype(np.int64)
    ends = np.cumsum(lens).astype(np.int64)
    n_rows = int(ends[-1])
    n_spec, n_prior = 4, 3
    xs = rng.normal(size=(n_rows, n_spec)).astype(np.float32)
    xp = rng.normal(size=(n_rows, n_prior)).astype(np.float32)
    fid = np.tile(np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32), n_bags)
    kid = np.tile(np.arange(8, dtype=np.int32), n_bags)
    is_true = np.zeros(n_rows, dtype=bool)
    for bi in range(n_bags):
        t = int(starts[bi]) + (bi % 4)
        is_true[t] = True
        xs[t, 0] += 3.0
        xp[t, 0] += 2.0
    bags = np.arange(n_bags, dtype=np.int64)
    loader = mod._build_bucketed_batches(
        bags,
        starts,
        ends,
        xs,
        xp,
        fid,
        kid,
        is_true,
        None,
        None,
        None,
        np.zeros(n_bags, dtype=bool),
        None,
        batch_size=4,
        pin=False,
    )
    dspec = mod._DeviceDerivedSpec(
        mod.DerivedSpec(
            spec_raw=(),
            spec_gap=(),
            spec_pct=(),
            spec_fgap=(),
            spec_fmax_gap=(),
            spec_fmean=(),
            prior_raw=(),
            prior_gap=(),
            prior_pct=(),
            prior_fgap=(),
            prior_fmax_gap=(),
            idx_n_cands=-1,
            idx_log1p_n_cands=-1,
            idx_n_formulas=-1,
            idx_log1p_n_formulas=-1,
            idx_formula_isomers=-1,
            idx_log1p_formula_isomers=-1,
            idx_formula_share=-1,
            idx_formula_lit=-1,
            idx_lit_raw=-1,
            idx_formula_np=-1,
            idx_np_in_prior=(),
            idx_np_clear_num=(),
            idx_np_clear_cat=(),
        ),
        torch.device("cpu"),
    )
    eng_spec = torch.zeros((0, n_spec), dtype=torch.float32)
    eng_raw = torch.zeros((0, 0), dtype=torch.float32)
    return mod, xs, xp, starts, ends, n_rows, n_bags, is_true, loader, dspec, eng_spec, eng_raw


def test_reusable_compiled_slot_reset_and_independent_folds() -> None:
    mod, xs, xp, _, _, _, _, _, loader, dspec, eng_spec, eng_raw = _make_tiny_training_fixture(131)
    cfg = SetRankConfig(
        d_model=16,
        d_embed=4,
        n_bins=6,
        n_heads=2,
        n_formula_layers=1,
        n_isomer_layers=1,
        n_slots=2,
        top_k=6,
        k_ens=2,
        d_prior=8,
        dropout=0.0,
        prior_dropout=0.0,
        prior_col_dropout=0.0,
        engine_dropout=0.0,
        rival_keep_min=1.0,
        withhold_prob=0.0,
        non_np_share=0.0,
        use_tanimoto=False,
        lr=5e-3,
    )
    prep_s1 = FeaturePreprocessor(n_bins=cfg.n_bins).fit(xs)
    prep_p1 = FeaturePreprocessor(n_bins=cfg.n_bins).fit(xp)
    prep_s2 = FeaturePreprocessor(n_bins=cfg.n_bins).fit(xs * 2.5 + 1.0)
    prep_p2 = FeaturePreprocessor(n_bins=cfg.n_bins).fit(xp * 3.0 - 0.5)

    slot: list[tuple[FactorizedTabMSetRanker, nn.Module]] = []
    ema1, _, _, _ = mod._train_model(
        4, 3, 0, (0,), (0,), cfg, prep_s1, prep_p1, loader, dspec, eng_spec, eng_raw,
        torch.device("cpu"), False, False, epochs=2, seed=1001, compiled_slot=slot,
    )
    assert len(slot) == 1
    model_obj_1 = slot[0][0]
    n_params_1 = sum(p.numel() for p in model_obj_1.parameters())

    ema2_reused, _, _, _ = mod._train_model(
        4, 3, 0, (0,), (0,), cfg, prep_s2, prep_p2, loader, dspec, eng_spec, eng_raw,
        torch.device("cpu"), False, False, epochs=2, seed=2002, compiled_slot=slot,
    )
    assert len(slot) == 1
    assert slot[0][0] is model_obj_1
    assert sum(p.numel() for p in slot[0][0].parameters()) == n_params_1
    assert torch.allclose(slot[0][0].spec_encoder.med, torch.from_numpy(prep_s2.med), atol=1e-6)
    assert torch.allclose(slot[0][0].prior_tower.med, torch.from_numpy(prep_p2.med), atol=1e-6)

    ema2_fresh, _, _, _ = mod._train_model(
        4, 3, 0, (0,), (0,), cfg, prep_s2, prep_p2, loader, dspec, eng_spec, eng_raw,
        torch.device("cpu"), False, False, epochs=2, seed=2002, compiled_slot=None,
    )
    for (k_a, v_a), (k_b, v_b) in zip(
        ema2_reused.state_dict().items(), ema2_fresh.state_dict().items(), strict=True
    ):
        assert k_a == k_b
        assert torch.allclose(v_a, v_b, atol=1e-6), k_a
    assert not torch.allclose(ema1.unary_head.weight, ema2_reused.unary_head.weight)


def test_residual_prior_zero_spec_grad_leak_and_training() -> None:
    mod, xs, xp, _, _, _, _, _, loader, dspec, eng_spec, eng_raw = _make_tiny_training_fixture(137)
    assert SetRankConfig().residual_prior is True
    parsed_def = mod.build_parser().parse_args(["--panel", "p.parquet", "--schema", "s.json", "--out-dir", "o"])
    assert parsed_def.residual_prior is False
    assert parsed_def.patience == 6
    parsed_rp = mod.build_parser().parse_args(
        ["--panel", "p.parquet", "--schema", "s.json", "--out-dir", "o", "--residual-prior", "--patience", "4"]
    )
    assert parsed_rp.residual_prior is True
    assert parsed_rp.patience == 4

    cfg = SetRankConfig(
        d_model=16,
        d_embed=4,
        n_bins=6,
        n_heads=2,
        n_formula_layers=1,
        n_isomer_layers=1,
        n_slots=2,
        top_k=6,
        k_ens=2,
        d_prior=8,
        dropout=0.0,
        prior_dropout=0.0,
        prior_col_dropout=0.0,
        engine_dropout=0.0,
        rival_keep_min=1.0,
        withhold_prob=0.0,
        non_np_share=0.0,
        use_tanimoto=False,
        residual_prior=True,
        lr=5e-3,
    )
    torch.manual_seed(137)
    model = FactorizedTabMSetRanker(n_spec=4, n_prior=3, n_engines=0, monotone_prior_idx=(0,), cfg=cfg)
    batch = loader[0]
    m_s = ~batch.valid.unsqueeze(-1)
    m_p = ~batch.valid.unsqueeze(-1)
    out = model(
        batch.x_spec,
        m_s,
        batch.x_prior,
        m_p,
        batch.valid,
        batch.formula_id,
        key_id=batch.key_id,
        f_max=batch.f_max,
    )
    out["spec_logits"].retain_grad()
    out["prior_logits"].retain_grad()
    out["null_logit"].retain_grad()

    loss_prior = mod._compute_prior_loss(
        out, batch.valid, batch.key_id, batch.is_true, cfg, k_max=int(batch.x_spec.shape[1])
    )
    assert torch.isfinite(loss_prior)
    model.zero_grad(set_to_none=True)
    loss_prior.backward()

    assert out["spec_logits"].grad is None
    assert out["null_logit"].grad is None
    assert out["prior_logits"].grad is not None
    assert float(out["prior_logits"].grad.abs().max().item()) > 0.0
    for name, p in model.named_parameters():
        if name.startswith("prior_tower.") and not name.startswith("prior_tower.basis_head."):
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
        else:
            assert p.grad is None, name

    prep_s = FeaturePreprocessor(n_bins=cfg.n_bins).fit(xs)
    prep_p = FeaturePreprocessor(n_bins=cfg.n_bins).fit(xp)
    ema_rp, _, _, _ = mod._train_model(
        4, 3, 0, (0,), (0,), cfg, prep_s, prep_p, loader, dspec, eng_spec, eng_raw,
        torch.device("cpu"), False, False, epochs=3, seed=139,
    )
    for name, p in ema_rp.named_parameters():
        assert torch.isfinite(p).all(), name


def test_inner_early_stopping_patience_triggers_on_plateau(monkeypatch: pytest.MonkeyPatch) -> None:
    mod, xs, xp, starts, ends, n_rows, n_bags, _, loader, dspec, eng_spec, eng_raw = _make_tiny_training_fixture(149)
    cfg = SetRankConfig(
        d_model=16,
        d_embed=4,
        n_bins=6,
        n_heads=2,
        n_formula_layers=1,
        n_isomer_layers=1,
        n_slots=2,
        top_k=6,
        k_ens=2,
        d_prior=8,
        dropout=0.0,
        prior_dropout=0.0,
        prior_col_dropout=0.0,
        engine_dropout=0.0,
        rival_keep_min=1.0,
        withhold_prob=0.0,
        non_np_share=0.0,
        use_tanimoto=False,
        lr=5e-3,
    )
    prep_s = FeaturePreprocessor(n_bins=cfg.n_bins).fit(xs)
    prep_p = FeaturePreprocessor(n_bins=cfg.n_bins).fit(xp)

    rr_seq = [0.40, 0.55, 0.65, 0.65, 0.60, 0.64, 0.50, 0.50, 0.50, 0.50]
    calls = {"n": 0}

    def _fake_eval_rr(_model, _batches, _device, _use_bf16) -> float:
        idx = min(calls["n"], len(rr_seq) - 1)
        calls["n"] += 1
        return rr_seq[idx]

    monkeypatch.setattr(mod, "_eval_subset_rr_gpu", _fake_eval_rr)
    _, hist, best_ep, best_pair = mod._train_model(
        4, 3, 0, (0,), (0,), cfg, prep_s, prep_p, loader, dspec, eng_spec, eng_raw,
        torch.device("cpu"), False, False, epochs=10, seed=151,
        val_batches=loader, starts=starts, ends=ends, n_rows=n_rows, n_bags=n_bags, patience=3,
    )
    assert best_ep == 3
    assert len(hist) == 6
    assert list(hist.keys()) == [1, 2, 3, 4, 5, 6]
    assert best_pair is not None
    assert best_pair[0].shape == (n_rows,) and best_pair[1].shape == (n_bags,)
    assert np.isfinite(best_pair[0]).all() and np.isfinite(best_pair[1]).all()

    calls["n"] = 0
    _, hist_min, best_ep_min, _ = mod._train_model(
        4, 3, 0, (0,), (0,), cfg, prep_s, prep_p, loader, dspec, eng_spec, eng_raw,
        torch.device("cpu"), False, False, epochs=10, seed=151,
        val_batches=loader, patience=1,
    )
    assert len(hist_min) == 4
    assert best_ep_min == 3

    calls["n"] = 0
    _, hist_off, _, _ = mod._train_model(
        4, 3, 0, (0,), (0,), cfg, prep_s, prep_p, loader, dspec, eng_spec, eng_raw,
        torch.device("cpu"), False, False, epochs=7, seed=151,
        val_batches=loader, patience=0,
    )
    assert len(hist_off) == 7


def test_prior_tower_bf16_autocast_and_selective_recompute() -> None:
    torch.manual_seed(163)
    rng = np.random.default_rng(163)
    pp = FeaturePreprocessor(n_bins=8).fit(rng.normal(size=(80, 5)))
    tower = PriorTower(
        n_prior=5,
        n_bins=8,
        d_prior=16,
        dropout=0.1,
        monotone_prior_idx=(0, 1),
        monotone_all_idx=(0, 1, 2),
        k_ens=4,
        d_embed=4,
        col_dropout=0.15,
        preprocessor=pp,
    )
    x = torch.randn(3, 10, 5)
    m = torch.rand(3, 10, 5) < 0.1
    valid = torch.ones(3, 10, dtype=torch.bool)
    delta = torch.rand(3, 10) * 1.5
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        y = tower(x, m)
        pen = tower.monotonicity_penalty(x, m, valid, y, 0, delta)
    assert y.dtype == torch.float32 and torch.isfinite(y).all()
    assert pen.dtype == torch.float32 and torch.isfinite(pen)
    (y.square().mean() + pen).backward()
    for name, p in tower.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name

    mod = _load_train_setrank_module()
    schema = lgb_baseline.FeatureSchema(
        spectral_cols=("s1",),
        prior_cols=("p1",),
        shape_cols=(),
        np_clear_cols=(),
        categorical_cols=(),
        bag_col="bag",
        formula_col="formula",
        truth_col="is_true",
        key_col="metric_key",
    )
    spec_cols = ["s1", "s1_gap", "s1_pct"]
    prior_cols = ["p1", "p1_gap", "p1_pct"]
    dspec = mod._DeviceDerivedSpec(mod._build_derived_spec(spec_cols, prior_cols, schema), torch.device("cpu"))
    xs = torch.randn(2, 4, 3)
    xp = torch.randn(2, 4, 3)
    val = torch.ones(2, 4, dtype=torch.bool)
    fid = torch.zeros(2, 4, dtype=torch.long)
    xs_out, xp_out = mod._recompute_derived_gpu(
        xs, xp, val, fid, None, dspec, recompute_spec=False, recompute_prior=True, f_max=1
    )
    assert xs_out is xs
    assert xp_out is not xp
    assert torch.allclose(xp_out[:, :, 1], xp[:, :, 0] - xp[:, :, 0].max(dim=1, keepdim=True).values, atol=1e-6)


def test_ple_bin_width_guard_and_prior_tower_asinh_and_support_clamp() -> None:
    torch.manual_seed(173)
    rng = np.random.default_rng(173)
    n_rows = 200
    col_tie = np.zeros(n_rows, dtype=np.float64)
    col_tie[-20:] = np.linspace(0.0, 2e-5, 20)
    col_tiny_gap = np.zeros(n_rows, dtype=np.float64)
    col_tiny_gap[-10:] = np.linspace(0.0, 2e-7, 10)
    col_gap = -np.abs(rng.exponential(1.5, size=n_rows))
    col_gap[:15] = 0.0
    col_bin = (rng.random(n_rows) < 0.35).astype(np.float64)
    x_train = np.column_stack([col_tie, col_tiny_gap, col_gap, col_bin])

    pp = FeaturePreprocessor(n_bins=12).fit(x_train)
    assert pp.edges is not None
    tower = PriorTower(
        n_prior=4,
        n_bins=12,
        d_prior=24,
        dropout=0.0,
        monotone_prior_idx=(2, 3),
        monotone_all_idx=(2, 3),
        k_ens=2,
        d_embed=4,
        col_dropout=0.0,
        preprocessor=pp,
    )
    assert tower.ple_weight.shape == (4, 13, 4)
    assert float(tower.bin_inv_w.max().item()) <= 1e4 + 1e-3
    assert torch.all(tower.bin_inv_w[~tower.bin_active] == 0.0)
    widths = torch.from_numpy(pp.edges[:, 1:] - pp.edges[:, :-1])
    assert torch.equal(tower.bin_active, widths > 1e-6)
    assert not bool(tower.bin_active[1].any().item())

    enc = HybridPLEEncoder(n_features=4, d_model=16, d_embed=4, n_bins=12, preprocessor=pp)
    assert float(enc.bin_inv_w.max().item()) <= 1e4 + 1e-3
    assert torch.all(enc.bin_inv_w[~enc.bin_active] == 0.0)

    with torch.no_grad():
        nn.init.normal_(tower.out_head.weight, std=0.2)
    tower.eval()
    x_eval = torch.randn(2, 6, 4)
    m_eval = torch.zeros(2, 6, 4, dtype=torch.bool)
    with torch.no_grad():
        y_before = tower(x_eval, m_eval)
        tower.ple_weight[:, 0, :].add_(1.5)
        y_after = tower(x_eval, m_eval)
    assert not torch.allclose(y_before, y_after, atol=1e-4)

    with torch.no_grad():
        tower.ple_weight.zero_()
        tower.ple_weight[2, 0, :] = -2.0
        nn.init.constant_(tower.out_head.weight, 0.5)
        nn.init.constant_(tower.in_proj.weight, 0.5)
    x_edge = torch.zeros(2, 6, 4)
    x_edge[:, :, 2] = 0.0
    x_edge[:, :, 3] = 1.0
    m_edge = torch.zeros(2, 6, 4, dtype=torch.bool)
    valid_edge = torch.ones(2, 6, dtype=torch.bool)
    delta = torch.full((2, 6), 2.0)
    with torch.no_grad():
        pen_gap_at_max = tower.monotonicity_penalty(x_edge, m_edge, valid_edge, None, 2, delta)
        pen_bin_at_max = tower.monotonicity_penalty(x_edge, m_edge, valid_edge, None, 3, delta)
    assert float(pen_gap_at_max.item()) == 0.0
    assert float(pen_bin_at_max.item()) == 0.0

    x_inner = x_edge.clone()
    x_inner[:, :, 2] = -2.0
    with torch.no_grad():
        pen_custom_cap = tower.monotonicity_penalty(
            x_inner, m_edge, valid_edge, None, 2, delta, x_max=torch.tensor(-2.0)
        )
    assert float(pen_custom_cap.item()) == 0.0


def test_pairwise_structural_gpu_and_row_centered_pair_bias() -> None:
    torch.manual_seed(181)
    bits = torch.zeros((1, 4, 16), dtype=torch.uint8)
    bits[0, 0, :4] = 1
    bits[0, 1, :8] = 1
    bits[0, 2, 4:10] = 1
    bits[0, 3, :] = 0
    packed = torch.from_numpy(np.packbits(bits.numpy(), axis=-1, bitorder="little"))
    tan, cov_min, cov_max = pairwise_structural_gpu(packed)

    assert tan.shape == (1, 4, 4)
    assert cov_min.shape == (1, 4, 4)
    assert cov_max.shape == (1, 4, 4)
    assert torch.allclose(tan, tan.transpose(1, 2), atol=1e-6)
    assert torch.allclose(cov_min, cov_min.transpose(1, 2), atol=1e-6)
    assert torch.allclose(cov_max, cov_max.transpose(1, 2), atol=1e-6)
    diag_idx = torch.arange(4)
    assert torch.all(tan[0, diag_idx, diag_idx] == 0.0)
    assert torch.all(cov_min[0, diag_idx, diag_idx] == 0.0)
    assert torch.all(cov_max[0, diag_idx, diag_idx] == 0.0)

    assert abs(float(tan[0, 0, 1].item()) - 0.5) < 1e-6
    assert abs(float(cov_min[0, 0, 1].item()) - 0.5) < 1e-6
    assert abs(float(cov_max[0, 0, 1].item()) - 1.0) < 1e-6
    assert abs(float(tan[0, 1, 2].item()) - (4.0 / 10.0)) < 1e-6
    assert abs(float(cov_min[0, 1, 2].item()) - (4.0 / 8.0)) < 1e-6
    assert abs(float(cov_max[0, 1, 2].item()) - (4.0 / 6.0)) < 1e-6
    assert float(tan[0, 0, 2].item()) == 0.0
    assert float(tan[0, 0, 3].item()) == 0.0
    assert float(cov_max[0, 0, 3].item()) == 0.0

    tan_only = pairwise_tanimoto_gpu(packed)
    assert torch.allclose(tan_only, tan, atol=1e-6)

    cfg = SetRankConfig(d_model=32, d_embed=4, n_bins=8, n_heads=4, n_slots=4, top_k=8, k_ens=2, d_prior=16)
    model = FactorizedTabMSetRanker(n_spec=4, n_prior=3, n_engines=2, cfg=cfg)
    with torch.no_grad():
        nn.init.normal_(model.pair_tan_mlp[-1].weight, std=0.5)
    valid_k = torch.tensor([[True, True, True, False], [True, True, True, True]])
    tan_b = torch.rand(2, 4, 4)
    tan_b = 0.5 * (tan_b + tan_b.transpose(1, 2))
    cov_min_b = tan_b * 0.8
    cov_max_b = (tan_b * 1.2).clamp(max=1.0)
    same_f = torch.tensor(
        [
            [[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]],
            [[1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1]],
        ],
        dtype=torch.bool,
    )
    bias = model._structural_pair_bias(tan_b, same_f, valid_k, cov_min_k=cov_min_b, cov_max_k=cov_max_b)
    assert bias.shape == (2, 4, 4, 4)
    for bi in range(2):
        for i in range(4):
            assert torch.all(bias[bi, :, i, i] == 0.0)
            if not valid_k[bi, i]:
                assert torch.all(bias[bi, :, i, :] == 0.0)
                continue
            off = valid_k[bi].clone()
            off[i] = False
            row_mean = bias[bi, :, i, off].mean(dim=-1)
            assert torch.allclose(row_mean, torch.zeros_like(row_mean), atol=1e-5)
            inv = ~valid_k[bi]
            if inv.any():
                assert torch.all(bias[bi, :, i, inv] == 0.0)

    bias_def = model._structural_pair_bias(tan_b, same_f, valid_k)
    bias_eq = model._structural_pair_bias(tan_b, same_f, valid_k, cov_min_k=tan_b, cov_max_k=tan_b)
    assert torch.allclose(bias_def, bias_eq, atol=1e-6)


def test_peak_competition_block_invariance_gradients_and_swapguard() -> None:
    torch.manual_seed(191)
    rng = np.random.default_rng(191)
    b, k, p = 2, 8, 12
    blk = PeakCompetitionBlock(
        d_model=32,
        n_peak_channels=4,
        n_ref_peak_channels=4,
        n_bag_peak_feats=12,
        d_peak=16,
        n_peak_heads=4,
    )

    peak_cand = torch.randn(b, k, p, 4) * 3.0
    peak_cand[..., 1] = torch.rand(b, k, p)
    peak_cand[..., 3] = (torch.rand(b, k, p) > 0.5).float()
    ref_peak_cand = torch.rand(b, k, p, 4)
    bag_peak_feat = torch.randn(b, p, 12)
    bag_peak_feat[..., -2] = torch.rand(b, p) * 2.0
    bag_peak_feat[..., -1] = 1.0
    bag_peak_feat[0, 9:, -1] = 0.0
    bag_peak_feat[1, 10:, -1] = 0.0

    valid = torch.ones(b, k, dtype=torch.bool)
    valid[0, 7] = False
    peak_cand_valid = torch.ones(b, k, dtype=torch.bool)
    peak_cand_valid[0, 5] = False
    peak_cand_valid[1, 6] = False
    fid = torch.tensor([[0, 0, 0, 1, 1, 0, 2, 0], [0, 0, 1, 1, 1, 2, 1, 3]], dtype=torch.long)
    same_formula = (fid.unsqueeze(2) == fid.unsqueeze(1)) & valid.unsqueeze(2) & valid.unsqueeze(1)

    with torch.no_grad():
        out_init = blk(peak_cand, peak_cand_valid, bag_peak_feat, valid, same_formula, ref_peak_cand=ref_peak_cand)
    assert torch.all(out_init == 0.0)

    with torch.no_grad():
        nn.init.normal_(blk.out_proj.weight, std=0.2)
        nn.init.normal_(blk.out_proj.bias, std=0.1)

    out_base = blk(peak_cand, peak_cand_valid, bag_peak_feat, valid, same_formula, ref_peak_cand=ref_peak_cand)
    assert out_base.shape == (b, k, 32)
    assert torch.isfinite(out_base).all()
    assert torch.all(out_base[0, 5] == 0.0)
    assert torch.all(out_base[0, 7] == 0.0)
    assert torch.all(out_base[1, 6] == 0.0)
    out_base.square().mean().backward()
    for name, param in blk.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
        if name != "log_rival_tau":
            assert float(param.grad.abs().max().item()) > 0.0, name

    blk.zero_grad(set_to_none=True)
    pc_sentinel = peak_cand.clone()
    pc_sentinel[0, 5] = -20.0
    pc_sentinel[1, 6] = float("nan")
    ref_sentinel = ref_peak_cand.clone()
    ref_sentinel[0, 5] = 99.0
    ref_sentinel[1, 6] = float("nan")
    with torch.no_grad():
        out_sent = blk(pc_sentinel, peak_cand_valid, bag_peak_feat, valid, same_formula, ref_peak_cand=ref_sentinel)
    assert torch.allclose(out_base.detach(), out_sent, atol=1e-6)

    pc_pad = peak_cand.clone()
    pc_pad[0, :, 9:, :] = 50.0
    pc_pad[1, :, 10:, :] = float("nan")
    bpf_pad = bag_peak_feat.clone()
    bpf_pad[0, 9:, :-1] = 123.0
    bpf_pad[1, 10:, :-1] = float("nan")
    ref_pad = ref_peak_cand.clone()
    ref_pad[0, :, 9:, :] = -77.0
    with torch.no_grad():
        out_pad = blk(pc_pad, peak_cand_valid, bpf_pad, valid, same_formula, ref_peak_cand=ref_pad)
    assert torch.allclose(out_base.detach(), out_pad, atol=1e-6)

    with torch.no_grad():
        out_noref = blk(peak_cand, peak_cand_valid, bag_peak_feat, valid, same_formula, ref_peak_cand=None)
        out_zref = blk(
            peak_cand, peak_cand_valid, bag_peak_feat, valid, same_formula, ref_peak_cand=torch.zeros_like(ref_peak_cand)
        )
    assert torch.allclose(out_noref, out_zref, atol=1e-6)
    assert not torch.allclose(out_base.detach(), out_noref, atol=1e-4)

    pc_single = torch.randn(1, 2, p, 4)
    pc_single_v = torch.ones(1, 2, dtype=torch.bool)
    val_s = torch.ones(1, 2, dtype=torch.bool)
    sf_single = torch.eye(2, dtype=torch.bool).unsqueeze(0)
    sf_same = torch.ones(1, 2, 2, dtype=torch.bool)
    with torch.no_grad():
        out_s_diff = blk(pc_single, pc_single_v, bag_peak_feat[:1], val_s, sf_single, ref_peak_cand=None)
        out_s_same = blk(pc_single, pc_single_v, bag_peak_feat[:1], val_s, sf_same, ref_peak_cand=None)
    assert not torch.allclose(out_s_diff, out_s_same, atol=1e-4)

    perm_p = torch.randperm(p)
    with torch.no_grad():
        out_perm_p = blk(
            peak_cand[:, :, perm_p, :],
            peak_cand_valid,
            bag_peak_feat[:, perm_p, :],
            valid,
            same_formula,
            ref_peak_cand=ref_peak_cand[:, :, perm_p, :],
        )
    assert torch.allclose(out_base.detach(), out_perm_p, atol=1e-5)

    cfg = SetRankConfig(
        d_model=32,
        d_embed=4,
        n_bins=8,
        n_heads=4,
        n_formula_layers=1,
        n_isomer_layers=1,
        n_slots=4,
        top_k=8,
        k_ens=2,
        d_prior=16,
        dropout=0.0,
        use_peaks=True,
        n_peak_channels=4,
        n_ref_peak_channels=4,
        n_bag_peak_feats=12,
        d_peak=16,
        n_peak_heads=4,
    )
    model = FactorizedTabMSetRanker(n_spec=5, n_prior=4, n_engines=2, cfg=cfg)
    assert model.peak_block is not None and model.wf_eng_proj is not None
    with torch.no_grad():
        nn.init.normal_(model.formula_head.weight, std=0.3)
        nn.init.normal_(model.iso_head.weight, std=0.4)
        nn.init.normal_(model.peak_block.out_proj.weight, std=0.3)
        nn.init.normal_(model.wf_eng_proj.weight, std=0.3)
    model.eval()
    x_spec = torch.randn(b, k, 5)
    m_spec = torch.zeros(b, k, 5, dtype=torch.bool)
    raw_eng = torch.randn(b, k, 2)
    eng_valid = torch.ones(b, k, 2, dtype=torch.bool)
    _, fp_i64, fp_pop = _make_random_fps(rng, b, k)
    with torch.no_grad():
        spec_a, uf_a, _ = model.forward_spectral(
            x_spec,
            m_spec,
            valid,
            fid,
            raw_eng=raw_eng,
            eng_valid=eng_valid,
            fp_bits=fp_i64,
            fp_pop=fp_pop,
            f_max=4,
            peak_cand=peak_cand,
            peak_cand_valid=peak_cand_valid,
            bag_peak_feat=bag_peak_feat,
            ref_peak_cand=ref_peak_cand,
        )
        spec_b, uf_b, _ = model.forward_spectral(
            x_spec,
            m_spec,
            valid,
            fid,
            raw_eng=raw_eng,
            eng_valid=eng_valid,
            fp_bits=fp_i64,
            fp_pop=fp_pop,
            f_max=4,
            peak_cand=peak_cand * -2.0,
            peak_cand_valid=peak_cand_valid,
            bag_peak_feat=bag_peak_feat,
            ref_peak_cand=ref_peak_cand * 0.5,
        )
    assert torch.equal(uf_a, uf_b)
    assert not torch.allclose(spec_a, spec_b, atol=1e-4)
    lse_uf = _formula_lse(uf_a, fid, valid)
    lse_a = _formula_lse(spec_a, fid, valid)
    lse_b = _formula_lse(spec_b, fid, valid)
    for key in lse_uf:
        assert abs(lse_uf[key] - lse_a[key]) < 1e-5
        assert abs(lse_uf[key] - lse_b[key]) < 1e-5


def test_truncated_lambdarank_mrr_and_hybrid_mrr_ce_loss() -> None:
    torch.manual_seed(199)
    assert listwise_key_ce_loss is key_listwise_loss

    b, k_ens, n = 3, 2, 12
    logits_z = torch.zeros((b, k_ens, n), requires_grad=True)
    valid = torch.ones((b, n), dtype=torch.bool)
    key_id = torch.arange(n).unsqueeze(0).expand(b, n).clone()
    is_true = torch.zeros((b, n), dtype=torch.bool)
    is_true[0, 3] = True
    is_true[1, 0] = True
    loss_z = truncated_lambdarank_mrr_loss(logits_z, is_true, key_id, valid, max_rank=25, tau=1.0, k_max=n)
    assert torch.isfinite(loss_z) and float(loss_z.item()) > 0.0
    loss_z.backward()
    assert logits_z.grad is not None
    assert float(logits_z.grad[0, :, 3].max().item()) < -1e-4
    assert float(logits_z.grad[1, :, 0].max().item()) < -1e-4
    assert torch.all(logits_z.grad[2] == 0.0)

    n_big = 500
    base_scores = torch.linspace(1.0, -1.0, n_big).view(1, 1, n_big)
    val_big = torch.ones((1, n_big), dtype=torch.bool)
    kid_big = torch.arange(n_big).unsqueeze(0)
    tr_r1 = torch.zeros((1, n_big), dtype=torch.bool)
    tr_r1[0, 0] = True
    tr_r50 = torch.zeros((1, n_big), dtype=torch.bool)
    tr_r50[0, 49] = True
    l_r1 = float(truncated_lambdarank_mrr_loss(base_scores, tr_r1, kid_big, val_big, k_max=n_big).item())
    l_r50 = float(truncated_lambdarank_mrr_loss(base_scores, tr_r50, kid_big, val_big, k_max=n_big).item())
    ratio = max(l_r1, l_r50) / max(min(l_r1, l_r50), 1e-12)
    assert ratio < 6.0

    s_small = torch.tensor([[[2.0, 1.5]]], requires_grad=True)
    tr_small = torch.tensor([[False, True]], dtype=torch.bool)
    l_small = truncated_lambdarank_mrr_loss(
        s_small, tr_small, torch.arange(2).unsqueeze(0), torch.ones((1, 2), dtype=torch.bool), max_rank=25, k_max=2
    )
    l_small.backward()
    s_large = torch.cat([torch.tensor([[[2.0, 1.5]]]), torch.linspace(1.0, -5.0, 98).view(1, 1, 98)], dim=-1).detach().requires_grad_(True)
    tr_large = torch.zeros((1, 100), dtype=torch.bool)
    tr_large[0, 1] = True
    l_large = truncated_lambdarank_mrr_loss(
        s_large, tr_large, torch.arange(100).unsqueeze(0), torch.ones((1, 100), dtype=torch.bool), max_rank=25, k_max=100
    )
    l_large.backward()
    assert s_small.grad is not None and s_large.grad is not None
    assert torch.allclose(s_small.grad[0, 0, 0], s_large.grad[0, 0, 0], atol=1e-6)

    scores_trunc = base_scores.clone().requires_grad_(True)
    l_t = truncated_lambdarank_mrr_loss(scores_trunc, tr_r1, kid_big, val_big, max_rank=25, k_max=n_big)
    l_t.backward()
    assert scores_trunc.grad is not None
    assert torch.all(scores_trunc.grad[0, 0, 25:] == 0.0)
    assert float(scores_trunc.grad[0, 0, 1:25].abs().min().item()) > 0.0

    dup_logits = torch.tensor([[[3.0, -2.0, 1.0, 0.5, -1.0]]], requires_grad=True)
    dup_kid = torch.tensor([[0, 0, 1, 2, 3]], dtype=torch.long)
    dup_val = torch.ones((1, 5), dtype=torch.bool)
    dup_true = torch.tensor([[True, True, False, False, False]], dtype=torch.bool)
    l_dup_a = truncated_lambdarank_mrr_loss(dup_logits, dup_true, dup_kid, dup_val, k_max=5)
    dup_alt = dup_logits.detach().clone()
    dup_alt[0, 0, 1] = -9.0
    l_dup_b = truncated_lambdarank_mrr_loss(dup_alt, dup_true, dup_kid, dup_val, k_max=5)
    assert torch.allclose(l_dup_a, l_dup_b, atol=1e-6)

    h_logits = torch.randn(b, k_ens, n, requires_grad=True)
    h_null = torch.randn(b, k_ens, requires_grad=True)
    ce_per = key_listwise_loss(h_logits, h_null, valid, key_id, is_true, k_max=n, reduction="none")
    ce_mean = key_listwise_loss(h_logits, h_null, valid, key_id, is_true, k_max=n, reduction="mean")
    assert ce_per.shape == (b,)
    assert torch.allclose(ce_per.mean(), ce_mean, atol=1e-6)

    h_loss = hybrid_mrr_ce_loss(
        h_logits,
        h_null,
        is_true,
        key_id,
        valid,
        mrr_weight=1.0,
        ce_weight_present=0.35,
        ce_weight_absent=1.0,
        max_rank=25,
        tau=1.0,
        k_max=n,
    )
    assert torch.isfinite(h_loss)
    h_loss.backward()
    assert h_null.grad is not None
    assert float(h_null.grad[2].abs().min().item()) > 1e-4
    assert float(h_null.grad[0].abs().min().item()) > 1e-4


def test_full_v5_model_and_hybrid_loss_torch_compile_zero_graph_breaks() -> None:
    torch.manual_seed(211)
    rng = np.random.default_rng(211)
    b, n, p = 2, 10, 8
    f_max = 4
    cfg = SetRankConfig(
        d_model=32,
        d_embed=4,
        n_bins=8,
        n_heads=4,
        n_formula_layers=1,
        n_isomer_layers=1,
        n_slots=4,
        top_k=8,
        k_ens=2,
        d_prior=16,
        dropout=0.0,
        prior_dropout=0.0,
        prior_col_dropout=0.0,
        use_tanimoto=True,
        use_peaks=True,
        n_peak_channels=4,
        n_ref_peak_channels=4,
        n_bag_peak_feats=12,
        d_peak=16,
        n_peak_heads=4,
        loss_mode="hybrid_mrr",
    )
    model = FactorizedTabMSetRanker(
        n_spec=5,
        n_prior=4,
        n_engines=2,
        monotone_prior_idx=(0, 1),
        monotone_all_idx=(0, 1, 2),
        cfg=cfg,
    )
    x_spec = torch.randn(b, n, 5)
    m_spec = torch.zeros(b, n, 5, dtype=torch.bool)
    x_prior = torch.randn(b, n, 4)
    m_prior = torch.zeros(b, n, 4, dtype=torch.bool)
    valid = torch.ones(b, n, dtype=torch.bool)
    valid[0, 8:] = False
    formula_id = torch.randint(0, f_max, (b, n))
    key_id = torch.arange(n).unsqueeze(0).expand(b, n).clone()
    is_true = torch.zeros(b, n, dtype=torch.bool)
    is_true[0, 1] = True
    raw_eng = torch.randn(b, n, 2)
    eng_valid = torch.ones(b, n, 2, dtype=torch.bool)
    _, fp_i64, fp_pop = _make_random_fps(rng, b, n)
    fp_u8 = fp_i64.contiguous().view(torch.uint8)
    peak_cand = torch.randn(b, n, p, 4)
    peak_cand_valid = torch.ones(b, n, dtype=torch.bool)
    peak_cand_valid[0, 5] = False
    bag_peak_feat = torch.randn(b, p, 12)
    bag_peak_feat[..., -2] = torch.rand(b, p)
    bag_peak_feat[..., -1] = 1.0
    bag_peak_feat[0, 6:, -1] = 0.0
    ref_peak_cand = torch.rand(b, n, p, 4)

    def _step(xs, ms, xp, mp, val, fid, re, ev, kid, fp, pop, pc, pcv, bpf, rpc, tr):
        out = model(
            xs,
            ms,
            xp,
            mp,
            val,
            fid,
            raw_eng=re,
            eng_valid=ev,
            key_id=kid,
            fp_bits=fp,
            fp_pop=pop,
            f_max=f_max,
            peak_cand=pc,
            peak_cand_valid=pcv,
            bag_peak_feat=bpf,
            ref_peak_cand=rpc,
        )
        loss_joint = hybrid_mrr_ce_loss(
            out["logits"],
            out["null_logit"],
            tr,
            kid,
            val,
            mrr_weight=cfg.mrr_loss_weight,
            ce_weight_present=cfg.ce_present_weight,
            ce_weight_absent=cfg.ce_absent_weight,
            tau=cfg.mrr_tau,
            k_max=n,
        )
        loss_zp = hybrid_mrr_ce_loss(
            out["spec_logits"],
            out["null_logit_spec"],
            tr,
            kid,
            val,
            mrr_weight=cfg.mrr_loss_weight,
            ce_weight_present=cfg.ce_present_weight,
            ce_weight_absent=cfg.ce_absent_weight,
            tau=cfg.mrr_tau,
            k_max=n,
        )
        loss_prior = key_candidate_loss(out["prior_aux_logits"], val, kid, tr, k_max=n)
        return loss_joint + cfg.zp_loss_weight * loss_zp + cfg.prior_loss_weight * loss_prior

    args = (
        x_spec,
        m_spec,
        x_prior,
        m_prior,
        valid,
        formula_id,
        raw_eng,
        eng_valid,
        key_id,
        fp_u8,
        fp_pop,
        peak_cand,
        peak_cand_valid,
        bag_peak_feat,
        ref_peak_cand,
        is_true,
    )
    torch._dynamo.reset()
    exp = torch._dynamo.explain(_step)(*args)
    assert exp.graph_break_count == 0, exp.break_reasons

    compiled = torch.compile(_step, fullgraph=True, backend="aot_eager")
    loss_eager = _step(*args)
    loss_comp = compiled(*args)
    assert torch.isfinite(loss_comp)
    assert torch.allclose(loss_eager, loss_comp, atol=1e-5)
    loss_comp.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name


def test_spec_encoder_asinh_clip_v6() -> None:
    torch.manual_seed(221)
    cfg = SetRankConfig(
        d_model=24,
        d_embed=4,
        n_bins=8,
        n_heads=4,
        n_slots=2,
        top_k=8,
        k_ens=2,
        d_prior=16,
    )
    model = FactorizedTabMSetRanker(n_spec=3, n_prior=3, n_engines=0, cfg=cfg)
    assert model.spec_encoder.asinh_clip == 8.0
    with torch.no_grad():
        x_a = torch.tensor([[[-50.0, 0.0, 0.0], [-250.0, 0.0, 0.0]]])
        m_a = torch.zeros(1, 2, 3, dtype=torch.bool)
        h_a = model.spec_encoder(x_a, m_a)
    assert not torch.allclose(h_a[0, 0], h_a[0, 1], atol=1e-4)

    enc_clip4 = HybridPLEEncoder(n_features=3, d_model=24, d_embed=4, n_bins=8, asinh_clip=4.0)
    with torch.no_grad():
        h_c4 = enc_clip4(x_a, m_a)
    assert torch.allclose(h_c4[0, 0], h_c4[0, 1], atol=1e-6)


def test_peak_competition_block_rival_weighted_v6() -> None:
    torch.manual_seed(227)
    b, k, p = 2, 8, 10
    blk = PeakCompetitionBlock(
        d_model=32,
        n_peak_channels=4,
        n_ref_peak_channels=2,
        n_bag_peak_feats=12,
        d_peak=16,
        n_peak_heads=4,
    )
    peak_cand = torch.randn(b, k, p, 4) * 3.0
    peak_cand[..., 1] = torch.rand(b, k, p)
    peak_cand[..., 3] = (torch.rand(b, k, p) > 0.5).float()
    ref_peak_cand = torch.rand(b, k, p, 2)
    bag_peak_feat = torch.randn(b, p, 12)
    bag_peak_feat[..., -2] = torch.rand(b, p) * 2.0
    bag_peak_feat[..., -1] = 1.0
    bag_peak_feat[0, 7:, -1] = 0.0
    bag_peak_feat[1, 8:, -1] = 0.0

    valid = torch.ones(b, k, dtype=torch.bool)
    valid[0, 7] = False
    peak_cand_valid = torch.ones(b, k, dtype=torch.bool)
    peak_cand_valid[0, 5] = False
    peak_cand_valid[1, 6] = False
    fid = torch.tensor([[0, 0, 0, 1, 1, 0, 2, 0], [0, 0, 1, 1, 1, 2, 1, 3]], dtype=torch.long)
    same_formula = (fid.unsqueeze(2) == fid.unsqueeze(1)) & valid.unsqueeze(2) & valid.unsqueeze(1)
    u_a = torch.tensor(
        [
            [3.0, 2.0, -4.0, 1.5, -2.0, 5.0, 0.0, 9.0],
            [2.5, -1.0, 3.0, 0.5, -3.0, 1.0, 8.0, -2.0],
        ],
        dtype=torch.float32,
    )
    u_b = torch.tensor(
        [
            [3.0, -4.0, 2.0, 1.5, -2.0, 5.0, 0.0, 9.0],
            [2.5, -1.0, -3.0, 0.5, 3.0, 1.0, 8.0, -2.0],
        ],
        dtype=torch.float32,
    )

    with torch.no_grad():
        out_init = blk(peak_cand, peak_cand_valid, bag_peak_feat, valid, same_formula, ref_peak_cand=ref_peak_cand, u_f_k=u_a)
    assert torch.all(out_init == 0.0)

    with torch.no_grad():
        nn.init.normal_(blk.out_proj.weight, std=0.25)
        nn.init.normal_(blk.out_proj.bias, std=0.05)

    out_a = blk(peak_cand, peak_cand_valid, bag_peak_feat, valid, same_formula, ref_peak_cand=ref_peak_cand, u_f_k=u_a)
    out_b = blk(peak_cand, peak_cand_valid, bag_peak_feat, valid, same_formula, ref_peak_cand=ref_peak_cand, u_f_k=u_b)
    out_none = blk(peak_cand, peak_cand_valid, bag_peak_feat, valid, same_formula, ref_peak_cand=ref_peak_cand, u_f_k=None)
    assert torch.isfinite(out_a).all()
    assert not torch.allclose(out_a, out_none, atol=1e-4)
    assert not torch.allclose(out_a[0, 0], out_b[0, 0], atol=1e-4)
    assert not torch.allclose(out_a[1, 3], out_b[1, 3], atol=1e-4)
    assert torch.all(out_a[0, 5] == 0.0)
    assert torch.all(out_a[0, 7] == 0.0)
    assert torch.all(out_a[1, 6] == 0.0)

    blk.zero_grad(set_to_none=True)
    out_a.square().mean().backward()
    for name, param in blk.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
        assert float(param.grad.abs().max().item()) > 0.0, name

    pc_sent = peak_cand.clone()
    pc_sent[0, 5] = float("nan")
    pc_sent[0, 7] = -99.0
    pc_sent[1, 6] = float("inf")
    u_sent = u_a.clone()
    u_sent[0, 5] = float("nan")
    u_sent[0, 7] = 1e5
    u_sent[1, 6] = -1e5
    with torch.no_grad():
        out_sent = blk(pc_sent, peak_cand_valid, bag_peak_feat, valid, same_formula, ref_peak_cand=ref_peak_cand, u_f_k=u_sent)
    assert torch.allclose(out_a.detach(), out_sent, atol=1e-6)

    perm_p = torch.randperm(p)
    with torch.no_grad():
        out_perm = blk(
            peak_cand[:, :, perm_p, :],
            peak_cand_valid,
            bag_peak_feat[:, perm_p, :],
            valid,
            same_formula,
            ref_peak_cand=ref_peak_cand[:, :, perm_p, :],
            u_f_k=u_a,
        )
    assert torch.allclose(out_a.detach(), out_perm, atol=1e-5)

    blk.zero_grad(set_to_none=True)
    pc_const = torch.zeros_like(peak_cand)
    out_const = blk(pc_const, peak_cand_valid, bag_peak_feat, valid, same_formula, ref_peak_cand=None, u_f_k=u_a)
    assert torch.isfinite(out_const).all()
    out_const.square().mean().backward()
    assert blk.log_rival_tau.grad is not None and torch.isfinite(blk.log_rival_tau.grad).all()

    blk.zero_grad(set_to_none=True)
    val_empty = torch.zeros_like(valid)
    out_empty = blk(peak_cand, peak_cand_valid, bag_peak_feat, val_empty, same_formula, ref_peak_cand=None, u_f_k=u_a)
    assert torch.all(out_empty == 0.0)
    out_empty.square().mean().backward()
    for name, param in blk.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name


def test_centered_substructure_consensus_v6() -> None:
    torch.manual_seed(233)
    rng = np.random.default_rng(233)
    b, k = 2, 12
    _, fp_i64, fp_pop = _make_random_fps(rng, b, k, density=0.10)
    bits_f = _unpack_fp_bits(fp_i64)
    assert bits_f.shape == (b, k, 2048)

    bits_custom = bits_f.clone()
    bits_custom[0, 0, :64] = 1.0
    bits_custom[0, 1, :64] = 1.0
    bits_custom[0, 2, :64] = 0.0
    bits_custom[0, 3, :64] = 1.0
    bits_custom[0, 4, :64] = 0.0
    pop_custom = bits_custom.sum(dim=-1).clamp_min(1.0)

    valid = torch.ones(b, k, dtype=torch.bool)
    valid[0, 10:] = False
    fid = torch.tensor(
        [
            [0, 0, 0, 1, 1, 1, 2, 3, 3, 4, 0, 0],
            [0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 4, 4],
        ],
        dtype=torch.long,
    )
    same_formula = (fid.unsqueeze(2) == fid.unsqueeze(1)) & valid.unsqueeze(2) & valid.unsqueeze(1)
    cons = CenteredSubstructureConsensus()

    u_const = torch.full((b, k), 1.75)
    out_const = cons(bits_custom, pop_custom, u_const, valid, same_formula)
    assert out_const.shape == (b, k, 6)
    assert torch.max(torch.abs(out_const)).item() < 1e-6

    u_spec = torch.tensor(
        [
            [4.0, 3.8, -3.0, 3.5, -2.5, -3.0, 0.5, 1.0, -1.0, 0.0, 10.0, 10.0],
            [3.0, -2.0, 2.5, -1.5, 2.0, -3.0, 1.0, 0.5, -0.5, 1.5, 2.2, -2.2],
        ],
        dtype=torch.float32,
    )
    out_spec = cons(bits_custom, pop_custom, u_spec, valid, same_formula)
    assert torch.isfinite(out_spec).all()
    assert float(out_spec[:, :, :3].abs().max().item()) > 1e-3
    assert float(out_spec[:, :, 3:].abs().max().item()) > 1e-3
    assert float(out_spec[0, 0, 0].item()) > float(out_spec[0, 2, 0].item())
    assert float(out_spec[0, 0, 5].item()) > float(out_spec[0, 2, 5].item())
    assert torch.all(out_spec[0, 6, 3:] == 0.0)
    assert torch.all(out_spec[0, 9, 3:] == 0.0)
    assert torch.all(out_spec[0, 10:, :] == 0.0)

    cons.zero_grad(set_to_none=True)
    out_spec.square().mean().backward()
    assert cons.log_tau_bag.grad is not None and torch.isfinite(cons.log_tau_bag.grad).all()
    assert cons.log_tau_wf.grad is not None and torch.isfinite(cons.log_tau_wf.grad).all()
    assert float(cons.log_tau_bag.grad.abs().item()) > 1e-6
    assert float(cons.log_tau_wf.grad.abs().item()) > 1e-6

    perm_bits = torch.randperm(2048)
    with torch.no_grad():
        out_perm = cons(bits_custom[:, :, perm_bits], pop_custom, u_spec, valid, same_formula)
    assert torch.allclose(out_spec.detach(), out_perm, atol=1e-5)

    bits_inv = bits_custom.clone()
    bits_inv[0, 10:] = 1.0
    u_inv = u_spec.clone()
    u_inv[0, 10:] = float("nan")
    with torch.no_grad():
        out_inv = cons(bits_inv, pop_custom, u_inv, valid, same_formula)
    assert torch.allclose(out_spec.detach(), out_inv, atol=1e-6)


def test_set_contextual_prior_tower_v6() -> None:
    torch.manual_seed(239)
    rng = np.random.default_rng(239)
    pp = FeaturePreprocessor(n_bins=10).fit(rng.normal(size=(120, 4)))
    tower = PriorTower(
        n_prior=4,
        n_bins=10,
        d_prior=24,
        dropout=0.0,
        monotone_prior_idx=(0, 1),
        monotone_all_idx=(0, 1),
        k_ens=4,
        d_embed=4,
        col_dropout=0.0,
        preprocessor=pp,
        use_set_context=True,
    )
    tower.eval()
    assert tower.ctx_norm is not None and tower.ctx_proj is not None

    x = torch.randn(2, 10, 4)
    m = torch.zeros(2, 10, 4, dtype=torch.bool)
    valid = torch.ones(2, 10, dtype=torch.bool)
    fid = torch.tensor([[0, 0, 0, 0, 0, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 2, 2, 2, 3, 3]], dtype=torch.long)
    with torch.no_grad():
        y_no_val = tower(x, m)
        y_init = tower(x, m, valid=valid, formula_id=fid, f_max=4)
    assert torch.allclose(y_no_val, y_init, atol=1e-6)

    with torch.no_grad():
        nn.init.normal_(tower.ctx_proj.weight, std=0.4)
        nn.init.normal_(tower.out_head.weight, std=0.3)

    x_dup = torch.cat([x, x], dim=1)
    m_dup = torch.cat([m, m], dim=1)
    valid_dup = torch.cat([valid, valid], dim=1)
    fid_dup = torch.cat([fid, fid], dim=1)
    with torch.no_grad():
        y_orig = tower(x, m, valid=valid, formula_id=fid, f_max=4)
        y_dup = tower(x_dup, m_dup, valid=valid_dup, formula_id=fid_dup, f_max=4)
    assert torch.allclose(y_orig, y_dup[:, :, :10], atol=1e-5)
    assert torch.allclose(y_orig, y_dup[:, :, 10:], atol=1e-5)

    x_base = torch.randn(1, 10, 4)
    x_base[:, :, 0] = 0.0
    x_rare = x_base.clone()
    x_rare[0, 0, 0] = 2.0
    x_common = x_base.clone()
    x_common[0, :5, 0] = 2.0
    m_10 = torch.zeros(1, 10, 4, dtype=torch.bool)
    v_10 = torch.ones(1, 10, dtype=torch.bool)
    fid_10 = torch.zeros(1, 10, dtype=torch.long)
    with torch.no_grad():
        y_rare = tower(x_rare, m_10, valid=v_10, formula_id=fid_10, f_max=1)
        y_common = tower(x_common, m_10, valid=v_10, formula_id=fid_10, f_max=1)
    assert not torch.allclose(y_rare[0, :, 0], y_common[0, :, 0], atol=1e-4)

    tower.train()
    tower.zero_grad(set_to_none=True)
    delta = torch.full((2, 10), 1.0)
    pen = tower.monotonicity_penalty(x, m, valid, None, 0, delta, formula_id=fid, f_max=4)
    assert torch.isfinite(pen)
    y_tr = tower(x, m, valid=valid, formula_id=fid, f_max=4)
    (y_tr.square().mean() + pen).backward()
    assert tower.ctx_proj.weight.grad is not None and torch.isfinite(tower.ctx_proj.weight.grad).all()
    assert float(tower.ctx_proj.weight.grad.abs().max().item()) > 0.0
    assert tower.ctx_norm.weight.grad is not None and torch.isfinite(tower.ctx_norm.weight.grad).all()

    tower_off = PriorTower(
        n_prior=4,
        n_bins=10,
        d_prior=24,
        dropout=0.0,
        monotone_prior_idx=(0,),
        k_ens=4,
        d_embed=4,
        col_dropout=0.0,
        preprocessor=pp,
        use_set_context=False,
    )
    assert tower_off.ctx_norm is None and tower_off.ctx_proj is None
    with torch.no_grad():
        nn.init.normal_(tower_off.out_head.weight, std=0.3)
        y_off_a = tower_off(x_rare, m_10, valid=v_10, formula_id=fid_10, f_max=1)
        y_off_b = tower_off(x_common, m_10, valid=v_10, formula_id=fid_10, f_max=1)
    assert torch.allclose(y_off_a[0, :, 0], y_off_b[0, :, 0], atol=1e-6)


def test_bayesian_fusion_head_v6() -> None:
    torch.manual_seed(241)
    b, k_ens, n = 2, 4, 8
    head = BayesianFusionHead()
    spec = torch.randn(b, k_ens, n) * 2.0
    prior = torch.randn(b, k_ens, n) * 1.5
    valid = torch.ones(b, n, dtype=torch.bool)
    valid[0, 6:] = False
    fid = torch.tensor([[0, 0, 1, 1, 2, 2, 0, 0], [0, 0, 0, 1, 1, 2, 2, 3]], dtype=torch.long)
    is_c3 = torch.tensor([[0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0]])

    with torch.no_grad():
        fused_0, gate_0 = head.forward_with_gate(spec, prior, valid, fid, f_max=4, is_c3=is_c3)
    assert torch.allclose(gate_0, torch.ones_like(gate_0), atol=1e-6)
    assert torch.allclose(fused_0, spec + prior, atol=1e-6)

    with torch.no_grad():
        nn.init.normal_(head.gate_mlp[-1].weight, std=2.0)
        nn.init.constant_(head.gate_mlp[-1].bias, -5.0)
        _, gate_extreme = head.forward_with_gate(spec, prior, valid, fid, f_max=4, is_c3=is_c3)
    assert torch.all(gate_extreme > 0.0)

    with torch.no_grad():
        nn.init.normal_(head.gate_mlp[-1].weight, std=0.5)
        nn.init.zeros_(head.gate_mlp[-1].bias)
        nn.init.normal_(head.c3_mlp[-1].weight, std=0.5)
        nn.init.constant_(head.c3_mlp[-1].bias, 0.3)

    with torch.no_grad():
        fused_1, gate_1 = head.forward_with_gate(spec, prior, valid, fid, f_max=4, is_c3=is_c3)
        feats_1 = head.compute_features(spec, prior, valid, fid, f_max=4, is_c3=is_c3)
    assert torch.all(gate_1 > 0.0)
    assert torch.isfinite(fused_1).all()

    prior_mod = prior.clone()
    prior_mod[0, :, 2] += 10.0
    prior_mod[1, :, 4] -= 8.0
    with torch.no_grad():
        feats_mod = head.compute_features(spec, prior_mod, valid, fid, f_max=4, is_c3=is_c3)
        _, gate_mod = head.forward_with_gate(spec, prior_mod, valid, fid, f_max=4, is_c3=is_c3)
    assert abs(float(feats_1[0, 2, 5].item()) - float(feats_mod[0, 2, 5].item())) < 1e-6
    assert abs(float(feats_1[1, 4, 5].item()) - float(feats_mod[1, 4, 5].item())) < 1e-6
    assert abs(float(gate_1[0, 2].item()) - float(gate_mod[0, 2].item())) < 1e-6
    assert abs(float(gate_1[1, 4].item()) - float(gate_mod[1, 4].item())) < 1e-6
    assert abs(float(feats_1[0, 0, 5].item()) - float(feats_mod[0, 0, 5].item())) > 1e-3

    with torch.no_grad():
        feats_shift = head.compute_features(spec, prior + 4.0, valid, fid, f_max=4, is_c3=is_c3)
    assert torch.allclose(feats_1[..., 5], feats_shift[..., 5], atol=1e-5)

    spec_const = torch.full_like(spec, 1.25)
    with torch.no_grad():
        feats_const = head.compute_features(spec_const, prior, valid, fid, f_max=4, is_c3=is_c3)
    assert torch.max(torch.abs(feats_const[..., 5])).item() < 1e-6

    c3_diff = fused_1 - (spec + gate_1.unsqueeze(1) * prior)
    db_mask = valid & (is_c3 < 0.5)
    c3_mask = valid & (is_c3 >= 0.5)
    assert torch.max(torch.abs(c3_diff.permute(0, 2, 1)[db_mask])).item() < 1e-6
    assert float(c3_diff.permute(0, 2, 1)[c3_mask].abs().max().item()) > 1e-3

    spec_req = spec.clone().detach().requires_grad_(True)
    prior_req = prior.clone().detach().requires_grad_(True)
    head.zero_grad(set_to_none=True)
    fused_det = head.fuse_detached(spec_req, prior_req, valid, fid, f_max=4, is_c3=is_c3)
    fused_det.square().mean().backward()
    assert spec_req.grad is None
    assert prior_req.grad is not None and torch.isfinite(prior_req.grad).all()
    assert float(prior_req.grad.abs().max().item()) > 0.0
    for name, param in head.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
        assert float(param.grad.abs().max().item()) > 0.0, name

    cfg = SetRankConfig(
        d_model=24,
        d_embed=4,
        n_bins=8,
        n_heads=4,
        n_slots=2,
        top_k=8,
        k_ens=2,
        d_prior=16,
        weight_decay=0.05,
        prior_weight_decay=0.03,
        use_bayesian_fusion=True,
    )
    model = FactorizedTabMSetRanker(n_spec=4, n_prior=4, n_engines=2, monotone_prior_idx=(0,), cfg=cfg)
    assert model.fusion_head is not None
    wd_by_id = {id(p): float(g["weight_decay"]) for g in model.parameter_groups() for p in g["params"]}
    assert wd_by_id[id(model.fusion_head.log_tau_s)] == 0.0
    assert wd_by_id[id(model.fusion_head.gate_mlp[0].weight)] == cfg.prior_weight_decay
    assert wd_by_id[id(model.fusion_head.gate_mlp[0].bias)] == 0.0
    assert wd_by_id[id(model.fusion_head.c3_mlp[0].weight)] == cfg.prior_weight_decay
    assert model.prior_tower.ctx_proj is not None and model.prior_tower.ctx_norm is not None
    assert wd_by_id[id(model.prior_tower.ctx_proj.weight)] == cfg.prior_weight_decay
    assert wd_by_id[id(model.prior_tower.ctx_proj.bias)] == 0.0
    assert wd_by_id[id(model.prior_tower.ctx_norm.weight)] == 0.0


def test_full_v6_model_c3_and_torch_compile_zero_graph_breaks() -> None:
    torch.manual_seed(251)
    rng = np.random.default_rng(251)
    b, n, p = 2, 10, 8
    f_max = 4
    cfg = SetRankConfig(
        d_model=32,
        d_embed=4,
        n_bins=8,
        n_heads=4,
        n_formula_layers=1,
        n_isomer_layers=1,
        n_slots=4,
        top_k=8,
        k_ens=2,
        d_prior=16,
        dropout=0.0,
        prior_dropout=0.0,
        prior_col_dropout=0.0,
        use_tanimoto=True,
        use_substructure_consensus=True,
        use_prior_set_context=True,
        use_bayesian_fusion=True,
        c3_prior_col_idx=0,
        spec_asinh_clip=8.0,
        use_peaks=True,
        n_peak_channels=4,
        n_ref_peak_channels=4,
        n_bag_peak_feats=12,
        d_peak=16,
        n_peak_heads=4,
        loss_mode="hybrid_mrr",
    )
    model = FactorizedTabMSetRanker(
        n_spec=5,
        n_prior=4,
        n_engines=2,
        monotone_prior_idx=(1,),
        monotone_all_idx=(1, 2),
        cfg=cfg,
    )
    assert model.substruct_consensus is not None
    assert model.fusion_head is not None
    assert model.prior_tower.ctx_proj is not None

    x_spec = torch.randn(b, n, 5)
    m_spec = torch.zeros(b, n, 5, dtype=torch.bool)
    x_prior = torch.randn(b, n, 4)
    x_prior[:, :, 0] = (torch.arange(n).unsqueeze(0).expand(b, n) % 3 == 0).float()
    m_prior = torch.zeros(b, n, 4, dtype=torch.bool)
    valid = torch.ones(b, n, dtype=torch.bool)
    valid[0, 8:] = False
    formula_id = torch.randint(0, f_max, (b, n))
    key_id = torch.arange(n).unsqueeze(0).expand(b, n).clone()
    is_true = torch.zeros(b, n, dtype=torch.bool)
    is_true[0, 1] = True
    raw_eng = torch.randn(b, n, 2)
    eng_valid = torch.ones(b, n, 2, dtype=torch.bool)
    _, fp_i64, fp_pop = _make_random_fps(rng, b, n)
    fp_u8 = fp_i64.contiguous().view(torch.uint8)
    peak_cand = torch.randn(b, n, p, 4)
    peak_cand_valid = torch.ones(b, n, dtype=torch.bool)
    peak_cand_valid[0, 5] = False
    bag_peak_feat = torch.randn(b, p, 12)
    bag_peak_feat[..., -2] = torch.rand(b, p)
    bag_peak_feat[..., -1] = 1.0
    bag_peak_feat[0, 6:, -1] = 0.0
    ref_peak_cand = torch.rand(b, n, p, 4)

    def _step(xs, ms, xp, mp, val, fid, re, ev, kid, fp, pop, pc, pcv, bpf, rpc, tr):
        out = model(
            xs,
            ms,
            xp,
            mp,
            val,
            fid,
            raw_eng=re,
            eng_valid=ev,
            key_id=kid,
            fp_bits=fp,
            fp_pop=pop,
            f_max=f_max,
            peak_cand=pc,
            peak_cand_valid=pcv,
            bag_peak_feat=bpf,
            ref_peak_cand=rpc,
        )
        loss_joint = hybrid_mrr_ce_loss(
            out["logits"],
            out["null_logit"],
            tr,
            kid,
            val,
            mrr_weight=cfg.mrr_loss_weight,
            ce_weight_present=cfg.ce_present_weight,
            ce_weight_absent=cfg.ce_absent_weight,
            tau=cfg.mrr_tau,
            k_max=n,
        )
        loss_zp = hybrid_mrr_ce_loss(
            out["spec_logits"],
            out["null_logit_spec"],
            tr,
            kid,
            val,
            mrr_weight=cfg.mrr_loss_weight,
            ce_weight_present=cfg.ce_present_weight,
            ce_weight_absent=cfg.ce_absent_weight,
            tau=cfg.mrr_tau,
            k_max=n,
        )
        is_c3 = ((xp[..., 0] > 0.5) & ~mp[..., 0]).float()
        fused_det = model.fuse_detached(out["spec_logits"], out["prior_logits"], val, fid, f_max=f_max, is_c3=is_c3)
        loss_rp = hybrid_mrr_ce_loss(
            fused_det,
            out["null_logit"].detach(),
            tr,
            kid,
            val,
            mrr_weight=cfg.mrr_loss_weight,
            ce_weight_present=cfg.ce_present_weight,
            ce_weight_absent=cfg.ce_absent_weight,
            tau=cfg.mrr_tau,
            k_max=n,
        )
        loss_prior = key_candidate_loss(out["prior_aux_logits"], val, kid, tr, k_max=n)
        return loss_joint + cfg.zp_loss_weight * loss_zp + cfg.prior_loss_weight * (loss_prior + loss_rp)

    args = (
        x_spec,
        m_spec,
        x_prior,
        m_prior,
        valid,
        formula_id,
        raw_eng,
        eng_valid,
        key_id,
        fp_u8,
        fp_pop,
        peak_cand,
        peak_cand_valid,
        bag_peak_feat,
        ref_peak_cand,
        is_true,
    )
    torch._dynamo.reset()
    exp = torch._dynamo.explain(_step)(*args)
    assert exp.graph_break_count == 0, exp.break_reasons

    compiled = torch.compile(_step, fullgraph=True, backend="aot_eager")
    loss_eager = _step(*args)
    loss_comp = compiled(*args)
    assert torch.isfinite(loss_comp)
    assert torch.allclose(loss_eager, loss_comp, atol=1e-5)
    model.zero_grad(set_to_none=True)
    loss_comp.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name


def test_unpack_fp_bits_big_endian_exact_parity() -> None:
    rng = np.random.default_rng(307)
    b, k = 3, 7
    bits_np = (rng.random((b, k, 2048)) < 0.15).astype(np.uint8)
    bits_np[0, 0, :] = 0
    bits_np[0, 0, [0, 1, 7, 8, 13, 255, 2040, 2047]] = 1
    bits_np[0, 1, :] = 0
    bits_np[0, 2, :] = 1

    packed_u8 = np.packbits(bits_np, axis=-1, bitorder="big")
    expected = np.unpackbits(packed_u8, axis=-1, bitorder="big").astype(np.float32)
    assert np.array_equal(expected, bits_np.astype(np.float32))
    assert packed_u8[0, 0, 0] == 0b11000001
    assert packed_u8[0, 0, 1] == 0b10000100

    unpacked_u8 = _unpack_fp_bits(torch.from_numpy(packed_u8.copy())).numpy()
    assert np.array_equal(unpacked_u8, expected)

    packed_i64 = torch.from_numpy(packed_u8.view(np.uint64).view(np.int64).copy())
    unpacked_i64 = _unpack_fp_bits(packed_i64).numpy()
    assert np.array_equal(unpacked_i64, expected)


def test_setrank_v7_config_zero_init_identity_and_param_groups() -> None:
    default_cfg = SetRankConfig()
    assert default_cfg.use_query_bits is False
    assert default_cfg.d_qbit == 48
    assert default_cfg.spec_att_lo == 0.55
    assert default_cfg.spec_att_hi == 0.85
    assert default_cfg.spec_noise_std == 0.30
    with pytest.raises(ValueError):
        SetRankConfig(d_qbit=0)
    with pytest.raises(ValueError):
        SetRankConfig(spec_att_lo=0.9, spec_att_hi=0.8)
    with pytest.raises(ValueError):
        SetRankConfig(spec_att_hi=1.1)
    with pytest.raises(ValueError):
        SetRankConfig(spec_noise_std=-0.1)

    torch.manual_seed(311)
    rng = np.random.default_rng(311)
    base_kwargs = dict(
        d_model=32,
        d_embed=4,
        n_bins=8,
        n_heads=4,
        n_formula_layers=1,
        n_isomer_layers=1,
        n_slots=4,
        top_k=8,
        k_ens=2,
        d_prior=16,
        dropout=0.0,
        prior_dropout=0.0,
        prior_col_dropout=0.0,
        d_qbit=24,
    )
    cfg_off = SetRankConfig(use_query_bits=False, **base_kwargs)
    cfg_on = SetRankConfig(use_query_bits=True, **base_kwargs)
    m_off = FactorizedTabMSetRanker(n_spec=5, n_prior=4, n_engines=2, monotone_prior_idx=(0,), cfg=cfg_off)
    m_on = FactorizedTabMSetRanker(n_spec=5, n_prior=4, n_engines=2, monotone_prior_idx=(0,), cfg=cfg_on)
    assert m_off.query_bit_unary is None and m_off.query_bit_rival is None
    assert m_on.query_bit_unary is not None and m_on.query_bit_rival is not None

    with torch.no_grad():
        nn.init.normal_(m_off.formula_head.weight, std=0.25)
        nn.init.normal_(m_off.iso_head.weight, std=0.25)
        nn.init.normal_(m_off.prior_tower.out_head.weight, std=0.25)
    m_on.load_state_dict(m_off.state_dict(), strict=False)
    m_off.eval()
    m_on.eval()

    b, n = 3, 12
    x_spec = torch.randn(b, n, 5)
    m_spec = torch.zeros(b, n, 5, dtype=torch.bool)
    x_prior = torch.randn(b, n, 4)
    m_prior = torch.zeros(b, n, 4, dtype=torch.bool)
    valid = torch.ones(b, n, dtype=torch.bool)
    valid[0, 9:] = False
    formula_id = torch.randint(0, 4, (b, n))
    key_id = torch.arange(n).unsqueeze(0).expand(b, n).clone()
    raw_eng = torch.randn(b, n, 2)
    eng_valid = torch.ones(b, n, 2, dtype=torch.bool)
    _, fp_i64, fp_pop = _make_random_fps(rng, b, n)
    fp_u8 = fp_i64.contiguous().view(torch.uint8)
    query_z = torch.randn(b, 2048) * 3.0
    query_z_valid = torch.tensor([True, False, True], dtype=torch.bool)

    with torch.no_grad():
        out_off = m_off(
            x_spec, m_spec, x_prior, m_prior, valid, formula_id, raw_eng, eng_valid, key_id, fp_u8, fp_pop, f_max=4
        )
        out_on = m_on(
            x_spec,
            m_spec,
            x_prior,
            m_prior,
            valid,
            formula_id,
            raw_eng,
            eng_valid,
            key_id,
            fp_u8,
            fp_pop,
            f_max=4,
            query_z_rank=query_z,
            query_z_rank_valid=query_z_valid,
        )

    for key in ("logits", "spec_logits", "prior_logits", "null_logit", "null_logit_spec"):
        assert torch.equal(out_off[key], out_on[key]), key

    wd_by_id = {id(p): float(g["weight_decay"]) for g in m_on.parameter_groups() for p in g["params"]}
    assert wd_by_id[id(m_on.query_bit_unary.net[0].weight)] == 0.0
    assert wd_by_id[id(m_on.query_bit_unary.net[0].bias)] == 0.0
    assert wd_by_id[id(m_on.query_bit_unary.net[1].weight)] == cfg_on.weight_decay
    assert wd_by_id[id(m_on.query_bit_unary.net[1].bias)] == 0.0
    assert wd_by_id[id(m_on.query_bit_unary.net[3].weight)] == cfg_on.weight_decay
    assert wd_by_id[id(m_on.query_bit_unary.net[3].bias)] == 0.0
    assert wd_by_id[id(m_on.query_bit_rival.log_rival_tau)] == 0.0
    assert wd_by_id[id(m_on.query_bit_rival.net[0].weight)] == 0.0
    assert wd_by_id[id(m_on.query_bit_rival.net[1].weight)] == cfg_on.weight_decay
    assert wd_by_id[id(m_on.query_bit_rival.net[3].weight)] == cfg_on.weight_decay
    assert wd_by_id[id(m_on.query_bit_rival.net[3].bias)] == 0.0


def test_query_bit_blocks_invalid_mask_defeats_sigmoid_zero_trap() -> None:
    torch.manual_seed(317)
    rng = np.random.default_rng(317)
    b, n = 3, 10
    d_model = 24

    unary = QueryBitUnaryBlock(d_model=d_model, d_qbit=16)
    rival = QueryBitRivalBlock(d_model=d_model, d_qbit=16)
    with torch.no_grad():
        nn.init.normal_(unary.net[-1].weight, std=0.4)
        nn.init.constant_(unary.net[-1].bias, 0.75)
        nn.init.normal_(rival.net[-1].weight, std=0.4)
        nn.init.constant_(rival.net[-1].bias, -0.5)

    _, fp_i64, _ = _make_random_fps(rng, b, n)
    fp_u8 = fp_i64.contiguous().view(torch.uint8)
    valid = torch.ones(b, n, dtype=torch.bool)
    valid[0, 8:] = False
    query_z = torch.randn(b, 2048) * 2.5
    query_z[1] = 0.0
    query_z[2, :10] = float("nan")
    query_z[2, 10:20] = float("inf")
    z_valid = torch.tensor([True, False, False], dtype=torch.bool)

    with torch.no_grad():
        h_u, stats = unary(fp_u8, query_z, z_valid, valid, in_dtype=torch.float32)
    assert torch.isfinite(h_u).all()
    assert float(h_u[0, :8].abs().max().item()) > 1e-3
    assert torch.all(h_u[0, 8:] == 0.0)
    assert torch.all(h_u[1] == 0.0)
    assert torch.all(h_u[2] == 0.0)

    bits32 = _unpack_fp_bits(fp_u8, dtype=torch.float32)
    inter = torch.bmm(bits32, bits32.transpose(1, 2))
    fid = torch.tensor(
        [
            [0, 0, 0, 1, 1, 2, 3, 3, 0, 0],
            [0, 0, 0, 1, 1, 1, 2, 2, 2, 2],
            [0, 0, 1, 1, 2, 2, 3, 3, 4, 4],
        ],
        dtype=torch.long,
    )
    key_id = torch.arange(n).unsqueeze(0).expand(b, n).clone()
    key_id[0, 7] = key_id[0, 6]
    same_formula = (fid.unsqueeze(2) == fid.unsqueeze(1)) & valid.unsqueeze(2) & valid.unsqueeze(1)
    same_key = (key_id.unsqueeze(2) == key_id.unsqueeze(1)) & valid.unsqueeze(2) & valid.unsqueeze(1)
    u_f_k = torch.randn(b, n)

    with torch.no_grad():
        h_r = rival(
            bits32,
            inter,
            stats[0],
            stats[1],
            stats[2],
            stats[3],
            stats[4],
            query_z,
            z_valid,
            u_f_k,
            valid,
            same_formula,
            same_key,
            in_dtype=torch.float32,
        )
    assert torch.isfinite(h_r).all()
    assert float(h_r[0, :5].abs().max().item()) > 1e-3
    assert torch.all(h_r[0, 5] == 0.0)
    assert torch.all(h_r[0, 6:8] == 0.0)
    assert torch.all(h_r[0, 8:] == 0.0)
    assert torch.all(h_r[1] == 0.0)
    assert torch.all(h_r[2] == 0.0)

    cfg = SetRankConfig(
        d_model=24,
        d_embed=4,
        n_bins=8,
        n_heads=4,
        n_formula_layers=1,
        n_isomer_layers=1,
        n_slots=2,
        top_k=8,
        k_ens=2,
        d_prior=16,
        dropout=0.0,
        prior_dropout=0.0,
        prior_col_dropout=0.0,
        use_query_bits=True,
        d_qbit=16,
    )
    model = FactorizedTabMSetRanker(n_spec=5, n_prior=4, n_engines=2, cfg=cfg)
    assert model.query_bit_unary is not None and model.query_bit_rival is not None
    with torch.no_grad():
        nn.init.normal_(model.formula_head.weight, std=0.3)
        nn.init.normal_(model.iso_head.weight, std=0.3)
        nn.init.normal_(model.query_bit_unary.net[-1].weight, std=0.4)
        nn.init.constant_(model.query_bit_unary.net[-1].bias, 0.5)
        nn.init.normal_(model.query_bit_rival.net[-1].weight, std=0.4)
        nn.init.constant_(model.query_bit_rival.net[-1].bias, -0.5)
    model.eval()

    x_spec = torch.randn(b, n, 5)
    m_spec = torch.zeros(b, n, 5, dtype=torch.bool)
    x_prior = torch.randn(b, n, 4)
    m_prior = torch.zeros(b, n, 4, dtype=torch.bool)
    raw_eng = torch.randn(b, n, 2)
    eng_valid = torch.ones(b, n, 2, dtype=torch.bool)
    fp_pop = bits32.sum(dim=-1).long()

    with torch.no_grad():
        out_none = model(
            x_spec,
            m_spec,
            x_prior,
            m_prior,
            valid,
            fid,
            raw_eng,
            eng_valid,
            key_id,
            fp_u8,
            fp_pop,
            f_max=5,
            query_z_rank=None,
        )
        out_all_false = model(
            x_spec,
            m_spec,
            x_prior,
            m_prior,
            valid,
            fid,
            raw_eng,
            eng_valid,
            key_id,
            fp_u8,
            fp_pop,
            f_max=5,
            query_z_rank=query_z,
            query_z_rank_valid=torch.zeros(b, dtype=torch.bool),
        )
        out_mixed = model(
            x_spec,
            m_spec,
            x_prior,
            m_prior,
            valid,
            fid,
            raw_eng,
            eng_valid,
            key_id,
            fp_u8,
            fp_pop,
            f_max=5,
            query_z_rank=query_z,
            query_z_rank_valid=z_valid,
        )

    for key in ("logits", "spec_logits", "null_logit", "null_logit_spec"):
        assert torch.equal(out_none[key], out_all_false[key]), key
        assert torch.equal(out_none[key][1:], out_mixed[key][1:]), key
    assert not torch.allclose(out_none["spec_logits"][0], out_mixed["spec_logits"][0], atol=1e-4)


def test_query_bit_swapguard_non_leakage_and_reuse_parity() -> None:
    torch.manual_seed(331)
    rng = np.random.default_rng(331)
    b, n = 4, 10
    cfg = SetRankConfig(
        d_model=24,
        d_embed=4,
        n_bins=8,
        n_heads=4,
        n_formula_layers=1,
        n_isomer_layers=1,
        n_slots=2,
        top_k=8,
        k_ens=2,
        d_prior=16,
        dropout=0.0,
        use_tanimoto=True,
        use_query_bits=True,
        d_qbit=16,
    )
    model = FactorizedTabMSetRanker(n_spec=5, n_prior=4, n_engines=2, cfg=cfg)
    assert model.query_bit_unary is not None and model.query_bit_rival is not None
    with torch.no_grad():
        nn.init.normal_(model.formula_head.weight, std=0.3)
        nn.init.normal_(model.iso_head.weight, std=0.3)
        nn.init.normal_(model.query_bit_unary.net[-1].weight, std=0.4)
        nn.init.normal_(model.query_bit_unary.net[-1].bias, std=0.2)
        nn.init.normal_(model.query_bit_rival.net[-1].weight, std=0.4)
        nn.init.normal_(model.query_bit_rival.net[-1].bias, std=0.2)
    model.eval()

    x_spec = torch.randn(b, n, 5)
    m_spec = torch.zeros(b, n, 5, dtype=torch.bool)
    valid = torch.ones(b, n, dtype=torch.bool)
    fid = torch.tensor([[0, 0, 0, 1, 1, 1, 2, 2, 3, 3]] * b, dtype=torch.long)
    key_id = torch.arange(n).unsqueeze(0).expand(b, n).clone()
    raw_eng = torch.randn(b, n, 2)
    eng_valid = torch.ones(b, n, 2, dtype=torch.bool)
    _, fp_i64_a, fp_pop_a = _make_random_fps(rng, b, n, density=0.10)
    _, fp_i64_b, fp_pop_b = _make_random_fps(rng, b, n, density=0.25)
    fp_a = fp_i64_a.contiguous().view(torch.uint8)
    fp_b = fp_i64_b.contiguous().view(torch.uint8)
    derange = torch.tensor([1, 2, 3, 0], dtype=torch.long)
    fp_spec = fp_a[derange]
    query_z = torch.randn(b, 2048) * 2.0
    z_valid = torch.ones(b, dtype=torch.bool)

    cap_u: list[torch.Tensor] = []
    cap_r: list[torch.Tensor] = []
    h1 = model.query_bit_unary.register_forward_hook(lambda _m, _i, o: cap_u.append(o[0].detach().clone()))
    h2 = model.query_bit_rival.register_forward_hook(lambda _m, _i, o: cap_r.append(o.detach().clone()))
    try:
        with torch.no_grad():
            model.forward_spectral(
                x_spec,
                m_spec,
                valid,
                fid,
                raw_eng=raw_eng,
                eng_valid=eng_valid,
                key_id=key_id,
                fp_bits=fp_a,
                fp_pop=fp_pop_a,
                f_max=4,
                query_z_rank=query_z,
                query_z_rank_valid=z_valid,
                fp_bits_spec=fp_spec,
            )
            model.forward_spectral(
                x_spec,
                m_spec,
                valid,
                fid,
                raw_eng=raw_eng,
                eng_valid=eng_valid,
                key_id=key_id,
                fp_bits=fp_b,
                fp_pop=fp_pop_b,
                f_max=4,
                query_z_rank=query_z,
                query_z_rank_valid=z_valid,
                fp_bits_spec=fp_spec,
            )
    finally:
        h1.remove()
        h2.remove()

    assert torch.equal(cap_u[0], cap_u[1])
    assert torch.equal(cap_r[0], cap_r[1])

    with torch.no_grad():
        spec_reuse, uf_reuse, _ = model.forward_spectral(
            x_spec,
            m_spec,
            valid,
            fid,
            raw_eng=raw_eng,
            eng_valid=eng_valid,
            key_id=key_id,
            fp_bits=fp_a,
            fp_pop=fp_pop_a,
            f_max=4,
            query_z_rank=query_z,
            query_z_rank_valid=z_valid,
            fp_bits_spec=None,
        )
        spec_explicit, uf_explicit, _ = model.forward_spectral(
            x_spec,
            m_spec,
            valid,
            fid,
            raw_eng=raw_eng,
            eng_valid=eng_valid,
            key_id=key_id,
            fp_bits=fp_a,
            fp_pop=fp_pop_a,
            f_max=4,
            query_z_rank=query_z,
            query_z_rank_valid=z_valid,
            fp_bits_spec=fp_a,
        )
    assert torch.allclose(spec_reuse, spec_explicit, atol=1e-6)
    assert torch.equal(uf_reuse, uf_explicit)


def test_query_bit_gradients_and_edge_cases() -> None:
    torch.manual_seed(337)
    b, k = 3, 8
    d_model = 24
    unary = QueryBitUnaryBlock(d_model=d_model, d_qbit=16)
    rival = QueryBitRivalBlock(d_model=d_model, d_qbit=16)
    with torch.no_grad():
        nn.init.normal_(unary.net[-1].weight, std=0.3)
        nn.init.normal_(rival.net[-1].weight, std=0.3)

    bits_np = np.zeros((b, k, 2048), dtype=np.uint8)
    bits_np[0, 0, :32] = 1
    bits_np[0, 0, 64:128] = 1
    bits_np[0, 1, 32:64] = 1
    bits_np[0, 1, 64:128] = 1
    bits_np[0, 2, 16:48] = 1
    bits_np[0, 2, 64:128] = 1
    bits_np[0, 3, 64:128] = 1
    bits_np[0, 4, 64:128] = 1
    bits_np[1, :, :] = 0
    bits_np[2, :4, 100:140] = 1

    fp_u8 = torch.from_numpy(np.packbits(bits_np, axis=-1, bitorder="big"))
    query_z = torch.zeros(b, 2048)
    query_z[:, :32] = 4.0
    query_z[:, 32:64] = -4.0
    query_z[:, 64:128] = 1.5
    query_z[1, :10] = float("nan")
    query_z[1, 10:20] = 1e6
    z_valid = torch.tensor([True, True, True], dtype=torch.bool)
    valid = torch.ones(b, k, dtype=torch.bool)
    valid[2] = False
    fid = torch.tensor(
        [
            [0, 0, 0, 1, 1, 2, 3, 4],
            [0, 0, 1, 1, 2, 2, 3, 3],
            [0, 0, 1, 1, 2, 2, 3, 3],
        ],
        dtype=torch.long,
    )
    key_id = torch.arange(k).unsqueeze(0).expand(b, k).clone()
    same_formula = (fid.unsqueeze(2) == fid.unsqueeze(1)) & valid.unsqueeze(2) & valid.unsqueeze(1)
    same_key = (key_id.unsqueeze(2) == key_id.unsqueeze(1)) & valid.unsqueeze(2) & valid.unsqueeze(1)
    u_f_k = torch.tensor(
        [
            [3.0, 2.0, -1.0, 1.5, 0.5, 0.0, -2.0, -3.0],
            [1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 0.0, 0.0],
            [0.0] * k,
        ],
        dtype=torch.float32,
    )

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        h_u, stats = unary(fp_u8, query_z, z_valid, valid, in_dtype=torch.bfloat16)
        bits32 = _unpack_fp_bits(fp_u8, dtype=torch.float32)
        inter = torch.bmm(bits32, bits32.transpose(1, 2))
        h_r = rival(
            bits32,
            inter,
            stats[0],
            stats[1],
            stats[2],
            stats[3],
            stats[4],
            query_z,
            z_valid,
            u_f_k,
            valid,
            same_formula,
            same_key,
            in_dtype=torch.bfloat16,
        )

    assert h_u.dtype == torch.bfloat16 and h_r.dtype == torch.bfloat16
    assert torch.isfinite(h_u).all() and torch.isfinite(h_r).all()
    assert torch.all(h_u[2] == 0.0) and torch.all(h_r[2] == 0.0)
    assert not torch.allclose(h_u[0, 0].float(), h_u[0, 1].float(), atol=1e-3)
    assert not torch.allclose(h_r[0, 0].float(), h_r[0, 1].float(), atol=1e-3)

    loss = h_u.float().square().mean() + h_r.float().square().mean()
    loss.backward()
    for name, p in list(unary.named_parameters()) + list(rival.named_parameters()):
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
        assert float(p.grad.abs().max().item()) > 0.0, name


def test_full_v7_model_torch_compile_zero_graph_breaks_and_dynamic() -> None:
    torch.manual_seed(347)
    rng = np.random.default_rng(347)
    f_max = 4
    cfg = SetRankConfig(
        d_model=32,
        d_embed=4,
        n_bins=8,
        n_heads=4,
        n_formula_layers=1,
        n_isomer_layers=1,
        n_slots=4,
        top_k=8,
        k_ens=2,
        d_prior=16,
        dropout=0.0,
        prior_dropout=0.0,
        prior_col_dropout=0.0,
        use_tanimoto=True,
        use_substructure_consensus=True,
        use_prior_set_context=True,
        use_bayesian_fusion=True,
        use_query_bits=True,
        d_qbit=16,
        use_peaks=True,
        n_peak_channels=4,
        n_ref_peak_channels=4,
        n_bag_peak_feats=12,
        d_peak=16,
        n_peak_heads=4,
        loss_mode="hybrid_mrr",
    )
    model = FactorizedTabMSetRanker(
        n_spec=5,
        n_prior=4,
        n_engines=2,
        monotone_prior_idx=(0, 1),
        monotone_all_idx=(0, 1, 2),
        cfg=cfg,
    )

    def _make_batch(b: int, n: int, p: int):
        xs = torch.randn(b, n, 5)
        ms = torch.zeros(b, n, 5, dtype=torch.bool)
        xp = torch.randn(b, n, 4)
        mp = torch.zeros(b, n, 4, dtype=torch.bool)
        val = torch.ones(b, n, dtype=torch.bool)
        val[0, n - 2 :] = False
        fid = torch.randint(0, f_max, (b, n))
        kid = torch.arange(n).unsqueeze(0).expand(b, n).clone()
        tr = torch.zeros(b, n, dtype=torch.bool)
        tr[0, 1] = True
        re = torch.randn(b, n, 2)
        ev = torch.ones(b, n, 2, dtype=torch.bool)
        _, fp_i64, pop = _make_random_fps(rng, b, n)
        fp = fp_i64.contiguous().view(torch.uint8)
        pc = torch.randn(b, n, p, 4)
        pcv = torch.ones(b, n, dtype=torch.bool)
        bpf = torch.randn(b, p, 12)
        bpf[..., -2] = torch.rand(b, p)
        bpf[..., -1] = 1.0
        rpc = torch.rand(b, n, p, 4)
        qz = torch.randn(b, 2048) * 2.0
        qzv = torch.ones(b, dtype=torch.bool)
        qzv[-1] = False
        return (xs, ms, xp, mp, val, fid, re, ev, kid, fp, pop, pc, pcv, bpf, rpc, qz, qzv, tr)

    def _step(xs, ms, xp, mp, val, fid, re, ev, kid, fp, pop, pc, pcv, bpf, rpc, qz, qzv, tr):
        out = model(
            xs,
            ms,
            xp,
            mp,
            val,
            fid,
            raw_eng=re,
            eng_valid=ev,
            key_id=kid,
            fp_bits=fp,
            fp_pop=pop,
            f_max=f_max,
            peak_cand=pc,
            peak_cand_valid=pcv,
            bag_peak_feat=bpf,
            ref_peak_cand=rpc,
            query_z_rank=qz,
            query_z_rank_valid=qzv,
        )
        loss_joint = hybrid_mrr_ce_loss(
            out["logits"],
            out["null_logit"],
            tr,
            kid,
            val,
            mrr_weight=cfg.mrr_loss_weight,
            ce_weight_present=cfg.ce_present_weight,
            ce_weight_absent=cfg.ce_absent_weight,
            tau=cfg.mrr_tau,
            k_max=xs.shape[1],
        )
        loss_zp = hybrid_mrr_ce_loss(
            out["spec_logits"],
            out["null_logit_spec"],
            tr,
            kid,
            val,
            mrr_weight=cfg.mrr_loss_weight,
            ce_weight_present=cfg.ce_present_weight,
            ce_weight_absent=cfg.ce_absent_weight,
            tau=cfg.mrr_tau,
            k_max=xs.shape[1],
        )
        loss_prior = key_candidate_loss(out["prior_aux_logits"], val, kid, tr, k_max=xs.shape[1])
        return loss_joint + cfg.zp_loss_weight * loss_zp + cfg.prior_loss_weight * loss_prior

    args1 = _make_batch(2, 10, 8)
    args2 = _make_batch(3, 14, 8)

    torch._dynamo.reset()
    exp = torch._dynamo.explain(_step)(*args1)
    assert exp.graph_break_count == 0, exp.break_reasons

    compiled = torch.compile(_step, fullgraph=True, backend="aot_eager")
    loss_eager = _step(*args1)
    loss_comp = compiled(*args1)
    assert torch.isfinite(loss_comp)
    assert torch.allclose(loss_eager, loss_comp, atol=1e-5)
    model.zero_grad(set_to_none=True)
    loss_comp.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name

    torch._dynamo.reset()
    compiled_dyn = torch.compile(_step, fullgraph=True, dynamic=True, backend="aot_eager")
    loss_dyn1 = compiled_dyn(*args1)
    loss_dyn2 = compiled_dyn(*args2)
    assert torch.isfinite(loss_dyn1) and torch.isfinite(loss_dyn2)
    assert torch.allclose(loss_dyn1, _step(*args1), atol=1e-5)
    assert torch.allclose(loss_dyn2, _step(*args2), atol=1e-5)

    def _step_swap(xs, ms, xp, mp, val, fid, re, ev, kid, fp, pop, fp_s, qz, qzv, tr):
        out = model(
            xs,
            ms,
            xp,
            mp,
            val,
            fid,
            raw_eng=re,
            eng_valid=ev,
            key_id=kid,
            fp_bits=fp,
            fp_pop=pop,
            f_max=f_max,
            query_z_rank=qz,
            query_z_rank_valid=qzv,
            fp_bits_spec=fp_s,
        )
        return key_listwise_loss(out["spec_logits"], out["null_logit_spec"], val, kid, tr, k_max=xs.shape[1])

    fp_s = args1[9].flip(0)
    swap_args = (
        args1[0],
        args1[1],
        args1[2],
        args1[3],
        args1[4],
        args1[5],
        args1[6],
        args1[7],
        args1[8],
        args1[9],
        args1[10],
        fp_s,
        args1[15],
        args1[16],
        args1[17],
    )
    torch._dynamo.reset()
    exp_swap = torch._dynamo.explain(_step_swap)(*swap_args)
    assert exp_swap.graph_break_count == 0, exp_swap.break_reasons
    comp_swap = torch.compile(_step_swap, fullgraph=True, dynamic=True, backend="aot_eager")
    loss_sw = comp_swap(*swap_args)
    assert torch.isfinite(loss_sw)
    assert torch.allclose(loss_sw, _step_swap(*swap_args), atol=1e-5)


def test_multi_channel_bayesian_fusion_v8() -> None:
    torch.manual_seed(401)
    rng = np.random.default_rng(401)

    head_v6 = BayesianFusionHead(d_spec=32, n_fusion_basis=0, d_fusion_spec=16, fusion_dropout=0.20)
    assert head_v6.cand_spec_proj is None and head_v6.bag_spec_proj is None
    assert list(head_v6.state_dict().keys()) == [
        "log_tau_s",
        "gate_mlp.0.weight",
        "gate_mlp.0.bias",
        "gate_mlp.2.weight",
        "gate_mlp.2.bias",
        "c3_mlp.0.weight",
        "c3_mlp.0.bias",
        "c3_mlp.2.weight",
        "c3_mlp.2.bias",
    ]

    b, k_ens, n, d_spec = 2, 4, 8, 24
    n_basis, d_fspec = 8, 12
    head = BayesianFusionHead(
        d_spec=d_spec,
        n_fusion_basis=n_basis,
        d_fusion_spec=d_fspec,
        fusion_dropout=0.20,
    )
    head.eval()
    assert head.cand_spec_proj is not None and head.bag_spec_proj is not None
    assert head.gate_mlp[0].in_features == 11 + 2 * d_fspec
    assert head.gate_mlp[-1].out_features == 1 + n_basis
    assert head.c3_mlp[0].in_features == 5

    spec = torch.tensor(
        [
            [[3.0, 3.0, 1.0, 5.0, 0.0, 2.0, -4.0, -4.0]] * k_ens,
            [[1.0, 1.0, 1.0, 4.0, 2.0, 0.5, -1.0, 3.0]] * k_ens,
        ],
        dtype=torch.float32,
    )
    prior = torch.randn(b, k_ens, n) * 1.5
    prior_basis = torch.randn(b, k_ens, n, n_basis)
    h_spec = torch.randn(b, n, d_spec)
    valid = torch.ones(b, n, dtype=torch.bool)
    valid[0, 6:] = False
    fid = torch.tensor([[0, 0, 0, 1, 1, 2, 0, 0], [0, 0, 0, 1, 1, 2, 2, 3]], dtype=torch.long)
    is_c3 = torch.tensor([[0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0]])

    with torch.no_grad():
        feats = head.compute_features(spec, prior, valid, fid, f_max=4, is_c3=is_c3)
    assert feats.shape == (b, n, 11)
    assert torch.isfinite(feats).all()
    assert abs(float(feats[0, 0, 9].item()) - 0.0) < 1e-6
    assert abs(float(feats[0, 3, 9].item()) - 1.0) < 1e-6
    assert abs(float(feats[0, 5, 9].item()) - 0.0) < 1e-6
    assert abs(float(feats[0, 5, 10].item()) - 0.0) < 1e-6
    assert abs(float(feats[1, 0, 8].item()) - (1.0 / 3.0)) < 1e-5
    assert abs(float(feats[1, 0, 10].item()) - 1.0) < 1e-5
    assert torch.all(feats[0, 6:, 8:] == 0.0)

    with torch.no_grad():
        fused_0, gates_0 = head.forward_with_gate(
            spec,
            prior,
            valid,
            fid,
            f_max=4,
            is_c3=is_c3,
            prior_basis=prior_basis,
            h_spec=h_spec,
            has_prior=valid,
        )
    assert gates_0.shape == (b, n, 1 + n_basis)
    assert torch.allclose(gates_0[..., 0], torch.ones(b, n), atol=1e-6)
    exp_gb = float(F.softplus(torch.tensor(-2.0)).item())
    assert torch.allclose(gates_0[..., 1:], torch.full((b, n, n_basis), exp_gb), atol=1e-6)
    assert torch.isfinite(fused_0).all()

    with torch.no_grad():
        nn.init.normal_(head.gate_mlp[-1].weight, std=2.0)
        nn.init.constant_(head.gate_mlp[-1].bias, -10.0)
        nn.init.normal_(head.c3_mlp[-1].weight, std=0.5)
        nn.init.constant_(head.c3_mlp[-1].bias, 0.4)
        _, gates_ext = head.forward_with_gate(
            spec,
            prior,
            valid,
            fid,
            f_max=4,
            is_c3=is_c3,
            prior_basis=prior_basis,
            h_spec=h_spec,
            has_prior=valid,
        )
    assert torch.all(gates_ext > 0.0)

    with torch.no_grad():
        fused_no_prior, _ = head.forward_with_gate(
            spec,
            prior,
            valid,
            fid,
            f_max=4,
            is_c3=is_c3,
            prior_basis=prior_basis,
            h_spec=h_spec,
            has_prior=torch.zeros_like(valid),
        )
    assert torch.equal(fused_no_prior, spec.float())

    head.train()
    h_spec_req = h_spec.clone().detach().requires_grad_(True)
    spec_req = spec.clone().detach().requires_grad_(True)
    prior_req = prior.clone().detach().requires_grad_(True)
    basis_req = prior_basis.clone().detach().requires_grad_(True)
    head.zero_grad(set_to_none=True)
    fused_g = head.fuse_detached(
        spec_req,
        prior_req,
        valid,
        fid,
        f_max=4,
        is_c3=is_c3,
        prior_basis=basis_req,
        h_spec=h_spec_req,
        has_prior=valid,
    )
    fused_g.square().mean().backward()
    assert h_spec_req.grad is None
    assert spec_req.grad is None
    assert prior_req.grad is not None and float(prior_req.grad.abs().max().item()) > 0.0
    assert basis_req.grad is not None and float(basis_req.grad.abs().max().item()) > 0.0
    for name, p in head.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert float(p.grad.abs().max().item()) > 0.0, name

    pp = FeaturePreprocessor(n_bins=10).fit(rng.normal(size=(120, 4)))
    tower = PriorTower(
        n_prior=4,
        n_bins=10,
        d_prior=24,
        dropout=0.0,
        monotone_prior_idx=(0, 1),
        monotone_all_idx=(0, 1),
        k_ens=4,
        d_embed=4,
        col_dropout=0.0,
        preprocessor=pp,
        use_set_context=True,
        n_fusion_basis=n_basis,
    )
    assert tower.basis_head is not None
    x_p = torch.randn(3, 8, 4)
    m_p = torch.zeros(3, 8, 4, dtype=torch.bool)
    val_p = torch.ones(3, 8, dtype=torch.bool)
    val_p[0, 6:] = False
    fid_p = torch.randint(0, 3, (3, 8))
    m_all_true = torch.ones_like(m_p)
    with torch.no_grad():
        _, b_clear = tower.forward_with_basis(x_p, m_all_true, valid=val_p, formula_id=fid_p, f_max=3)
    assert b_clear is not None
    assert torch.all(b_clear == 0.0)

    opt_t = torch.optim.Adam(tower.parameters(), lr=2e-2)
    for _ in range(25):
        opt_t.zero_grad(set_to_none=True)
        xb = torch.randn(6, 8, 4)
        mb = torch.zeros(6, 8, 4, dtype=torch.bool)
        vb = torch.ones(6, 8, dtype=torch.bool)
        _, bb = tower.forward_with_basis(xb, mb, valid=vb, formula_id=torch.zeros(6, 8, dtype=torch.long), f_max=1)
        assert bb is not None
        tgt = (-3.0 * torch.tanh(xb[..., 0])).unsqueeze(1).unsqueeze(-1).expand_as(bb)
        ((bb - tgt) ** 2).mean().backward()
        opt_t.step()
    tower.zero_grad(set_to_none=True)
    pen_b = tower.monotonicity_penalty(x_p, m_p, val_p, None, 0, torch.full((3, 8), 1.5), formula_id=fid_p, f_max=3)
    assert torch.isfinite(pen_b) and float(pen_b.item()) > 1e-3
    pen_b.backward()
    assert tower.basis_head.weight.grad is not None
    assert float(tower.basis_head.weight.grad.abs().max().item()) > 1e-4

    cfg = SetRankConfig(
        d_model=24,
        d_embed=4,
        n_bins=8,
        n_heads=4,
        n_formula_layers=1,
        n_isomer_layers=1,
        n_slots=2,
        top_k=8,
        k_ens=2,
        d_prior=16,
        dropout=0.0,
        prior_dropout=0.0,
        prior_col_dropout=0.0,
        use_bayesian_fusion=True,
        n_fusion_basis=8,
        d_fusion_spec=12,
        fusion_dropout=0.20,
        c3_prior_col_idx=0,
        weight_decay=0.05,
        prior_weight_decay=0.03,
    )
    model = FactorizedTabMSetRanker(n_spec=5, n_prior=4, n_engines=2, monotone_prior_idx=(1,), cfg=cfg)
    assert model.fusion_head is not None
    assert model.prior_tower.basis_head is not None
    assert model.fusion_head.cand_spec_proj is not None and model.fusion_head.bag_spec_proj is not None
    wd_by_id = {id(p): float(g["weight_decay"]) for g in model.parameter_groups() for p in g["params"]}
    assert wd_by_id[id(model.prior_tower.basis_head.weight)] == cfg.prior_weight_decay
    assert wd_by_id[id(model.prior_tower.basis_head.bias)] == 0.0
    assert wd_by_id[id(model.fusion_head.cand_spec_proj[0].weight)] == 0.0
    assert wd_by_id[id(model.fusion_head.cand_spec_proj[2].weight)] == cfg.prior_weight_decay
    assert wd_by_id[id(model.fusion_head.cand_spec_proj[2].bias)] == 0.0
    assert wd_by_id[id(model.fusion_head.bag_spec_proj[2].weight)] == cfg.prior_weight_decay
    assert wd_by_id[id(model.fusion_head.gate_mlp[3].weight)] == cfg.prior_weight_decay
    assert wd_by_id[id(model.fusion_head.gate_mlp[3].bias)] == 0.0

    with torch.no_grad():
        nn.init.normal_(model.fusion_head.gate_mlp[-1].weight, std=0.5)
        nn.init.normal_(model.fusion_head.c3_mlp[-1].weight, std=0.5)
    model.eval()
    xs_m = torch.randn(2, 10, 5)
    ms_m = torch.zeros(2, 10, 5, dtype=torch.bool)
    xp_m = torch.randn(2, 10, 4)
    mp_all = torch.ones(2, 10, 4, dtype=torch.bool)
    val_m = torch.ones(2, 10, dtype=torch.bool)
    val_m[0, 8:] = False
    fid_m = torch.randint(0, 3, (2, 10))
    kid_m = torch.arange(10).unsqueeze(0).expand(2, 10).clone()
    re_m = torch.randn(2, 10, 2)
    ev_m = torch.ones(2, 10, 2, dtype=torch.bool)
    _, fp_m, pop_m = _make_random_fps(rng, 2, 10)
    with torch.no_grad():
        out_zp = model(xs_m, ms_m, xp_m, mp_all, val_m, fid_m, re_m, ev_m, kid_m, fp_m, pop_m, f_max=3)
    assert torch.equal(out_zp["logits"], out_zp["spec_logits"])
    assert torch.all(out_zp["prior_basis"] == 0.0)


def test_full_v8_model_torch_compile_zero_graph_breaks_and_dynamic() -> None:
    torch.manual_seed(409)
    rng = np.random.default_rng(409)
    f_max = 4
    cfg = SetRankConfig(
        d_model=32,
        d_embed=4,
        n_bins=8,
        n_heads=4,
        n_formula_layers=1,
        n_isomer_layers=1,
        n_slots=4,
        top_k=8,
        k_ens=2,
        d_prior=16,
        dropout=0.0,
        prior_dropout=0.0,
        prior_col_dropout=0.0,
        use_tanimoto=True,
        use_substructure_consensus=True,
        use_prior_set_context=True,
        use_bayesian_fusion=True,
        n_fusion_basis=8,
        d_fusion_spec=16,
        fusion_dropout=0.0,
        c3_prior_col_idx=0,
        use_query_bits=True,
        d_qbit=16,
        use_peaks=True,
        n_peak_channels=4,
        n_ref_peak_channels=4,
        n_bag_peak_feats=12,
        d_peak=16,
        n_peak_heads=4,
        loss_mode="hybrid_mrr",
    )
    model = FactorizedTabMSetRanker(
        n_spec=5,
        n_prior=4,
        n_engines=2,
        monotone_prior_idx=(1,),
        monotone_all_idx=(1, 2),
        cfg=cfg,
    )

    def _make_batch(b: int, n: int, p: int):
        xs = torch.randn(b, n, 5)
        ms = torch.zeros(b, n, 5, dtype=torch.bool)
        xp = torch.randn(b, n, 4)
        xp[:, :, 0] = (torch.arange(n).unsqueeze(0).expand(b, n) % 3 == 0).float()
        mp = torch.zeros(b, n, 4, dtype=torch.bool)
        val = torch.ones(b, n, dtype=torch.bool)
        val[0, n - 2 :] = False
        fid = torch.randint(0, f_max, (b, n))
        kid = torch.arange(n).unsqueeze(0).expand(b, n).clone()
        tr = torch.zeros(b, n, dtype=torch.bool)
        tr[0, 1] = True
        re = torch.randn(b, n, 2)
        ev = torch.ones(b, n, 2, dtype=torch.bool)
        _, fp_i64, pop = _make_random_fps(rng, b, n)
        fp = fp_i64.contiguous().view(torch.uint8)
        pc = torch.randn(b, n, p, 4)
        pcv = torch.ones(b, n, dtype=torch.bool)
        bpf = torch.randn(b, p, 12)
        bpf[..., -2] = torch.rand(b, p)
        bpf[..., -1] = 1.0
        rpc = torch.rand(b, n, p, 4)
        qz = torch.randn(b, 2048) * 2.0
        qzv = torch.ones(b, dtype=torch.bool)
        qzv[-1] = False
        return (xs, ms, xp, mp, val, fid, re, ev, kid, fp, pop, pc, pcv, bpf, rpc, qz, qzv, tr)

    def _step(xs, ms, xp, mp, val, fid, re, ev, kid, fp, pop, pc, pcv, bpf, rpc, qz, qzv, tr):
        out = model(
            xs,
            ms,
            xp,
            mp,
            val,
            fid,
            raw_eng=re,
            eng_valid=ev,
            key_id=kid,
            fp_bits=fp,
            fp_pop=pop,
            f_max=f_max,
            peak_cand=pc,
            peak_cand_valid=pcv,
            bag_peak_feat=bpf,
            ref_peak_cand=rpc,
            query_z_rank=qz,
            query_z_rank_valid=qzv,
        )
        loss_joint = hybrid_mrr_ce_loss(
            out["logits"],
            out["null_logit"],
            tr,
            kid,
            val,
            mrr_weight=cfg.mrr_loss_weight,
            ce_weight_present=cfg.ce_present_weight,
            ce_weight_absent=cfg.ce_absent_weight,
            tau=cfg.mrr_tau,
            k_max=xs.shape[1],
        )
        loss_zp = hybrid_mrr_ce_loss(
            out["spec_logits"],
            out["null_logit_spec"],
            tr,
            kid,
            val,
            mrr_weight=cfg.mrr_loss_weight,
            ce_weight_present=cfg.ce_present_weight,
            ce_weight_absent=cfg.ce_absent_weight,
            tau=cfg.mrr_tau,
            k_max=xs.shape[1],
        )
        is_c3 = ((xp[..., 0] > 0.5) & ~mp[..., 0]).float()
        has_prior = val.bool() & (~mp.bool()).any(dim=-1)
        fused_det = model.fuse_detached(
            out["spec_logits"],
            out["prior_logits"],
            val,
            fid,
            f_max=f_max,
            is_c3=is_c3,
            prior_basis=out["prior_basis"],
            h_spec=out["h_spec"],
            has_prior=has_prior,
        )
        loss_det = hybrid_mrr_ce_loss(
            fused_det,
            out["null_logit"].detach(),
            tr,
            kid,
            val,
            mrr_weight=cfg.mrr_loss_weight,
            ce_weight_present=cfg.ce_present_weight,
            ce_weight_absent=cfg.ce_absent_weight,
            tau=cfg.mrr_tau,
            k_max=xs.shape[1],
        )
        loss_prior = key_candidate_loss(out["prior_aux_logits"], val, kid, tr, k_max=xs.shape[1])
        loss_mono = model.prior_tower.monotonicity_penalty(
            xp, mp, val, out["prior_logits"], 1, torch.tensor(1.0), formula_id=fid, f_max=f_max
        )
        return loss_joint + cfg.zp_loss_weight * loss_zp + cfg.prior_loss_weight * (loss_prior + loss_det) + 0.08 * loss_mono

    args1 = _make_batch(2, 10, 8)
    args2 = _make_batch(3, 14, 8)

    torch._dynamo.reset()
    exp = torch._dynamo.explain(_step)(*args1)
    assert exp.graph_break_count == 0, exp.break_reasons

    compiled = torch.compile(_step, fullgraph=True, backend="aot_eager")
    loss_eager = _step(*args1)
    loss_comp = compiled(*args1)
    assert torch.isfinite(loss_comp)
    assert torch.allclose(loss_eager, loss_comp, atol=1e-5)
    model.zero_grad(set_to_none=True)
    loss_comp.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name

    torch._dynamo.reset()
    compiled_dyn = torch.compile(_step, fullgraph=True, dynamic=True, backend="aot_eager")
    loss_dyn1 = compiled_dyn(*args1)
    loss_dyn2 = compiled_dyn(*args2)
    assert torch.isfinite(loss_dyn1) and torch.isfinite(loss_dyn2)
    assert torch.allclose(loss_dyn1, _step(*args1), atol=1e-5)
    assert torch.allclose(loss_dyn2, _step(*args2), atol=1e-5)
