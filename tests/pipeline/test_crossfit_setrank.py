from __future__ import annotations

import numpy as np
import torch
from torch import nn

from casmi.core.chem import tanimoto
from casmi.core.metric import expected_rr, key_counts
from casmi.pipeline.crossfit.setrank import (
    CenteredTanimotoConsensus,
    FactorizedTabMSetRanker,
    FeaturePreprocessor,
    HybridPLEEncoder,
    PriorTower,
    SetRankConfig,
    key_listwise_loss,
    pairwise_tanimoto_gpu,
    within_group,
)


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
    cfg = SetRankConfig(d_model=32, d_embed=4, n_bins=8, n_heads=4, n_slots=4, top_k=10, k_ens=4, d_prior=16)
    spec_pp = FeaturePreprocessor(n_bins=cfg.n_bins).fit(rng.normal(size=(64, 6)))
    prior_pp = FeaturePreprocessor(n_bins=cfg.n_bins).fit(rng.normal(size=(64, 5)))
    model = FactorizedTabMSetRanker(
        n_spec=6,
        n_prior=5,
        n_engines=3,
        monotone_prior_idx=(0, 1, 2),
        cfg=cfg,
        spec_preprocessor=spec_pp,
        prior_preprocessor=prior_pp,
    )
    with torch.no_grad():
        nn.init.normal_(model.formula_head.weight, std=0.2)
        nn.init.normal_(model.iso_head.weight, std=0.2)
        nn.init.normal_(model.prior_tower.res_mlp[-1].weight, std=0.2)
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

    assert torch.equal(out_a["spec_logits"], out_b["spec_logits"])
    assert torch.equal(out_a["null_logit_spec"], out_b["null_logit_spec"])
    assert not torch.allclose(out_a["prior_logits"], out_b["prior_logits"])
    assert torch.allclose(out_a["logits"], out_a["spec_logits"] + out_a["prior_logits"], atol=1e-6)
    assert out_a["prior_logits"].shape == (b, 1, n)
    assert out_a["spec_logits"].shape == (b, cfg.k_ens, n)
    assert out_a["null_logit"].shape == (b, cfg.k_ens)
    assert out_a["null_logit_spec"].shape == (b, cfg.k_ens)

    large_prior = PriorTower(n_prior=50, n_bins=20, d_prior=32, dropout=0.25, monotone_prior_idx=tuple(range(15)))
    assert sum(p.numel() for p in large_prior.parameters()) < 15_000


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
            y_full = tower(x, m)[0, 0]
            y_gam = tower.gam_forward(x, m)[0, 0]
        assert torch.allclose(y_full, y_gam, atol=1e-6)
        diffs = y_full[1:] - y_full[:-1]
        assert torch.all(diffs >= -1e-6)
        assert float((y_full[-1] - y_full[0]).item()) > 0.0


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
    total_loss = loss_joint + cfg.zp_loss_weight * loss_zp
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
        loss = key_listwise_loss(out["logits"], out["null_logit"], valid, key_id, is_true) + cfg.zp_loss_weight * key_listwise_loss(
            out["spec_logits"], out["null_logit_spec"], valid, key_id, is_true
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
