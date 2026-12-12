"""Invariants of calibrated source mass and conditional within-formula choices."""

from __future__ import annotations

from dataclasses import asdict

import pytest
import torch
from test_v33_source_odds import _config, _mass, _oof
from test_v33_source_odds import batch as batch

from casmi.v33 import BilateralPairformerConfig, BilateralPairformerV33, bilateral_listwise_loss
from casmi.v33.bilateral_pairformer import _source_context
from casmi.v33.source_odds import CalibratedSource


@pytest.fixture
def model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(22)
        m = BilateralPairformerV33(_config(source_odds=False, source_conditioned=True)).eval()
        with torch.no_grad():
            for layer in (m.head_out, m.stream_b.ctx_fc2, m.stream_b.conditioned.calibration):
                layer.weight.normal_(0, 0.2)
        return m


def _slate():
    rng = torch.Generator().manual_seed(37)
    e = torch.randn(1, 10, generator=rng)
    x = torch.rand(1, 10, 24, generator=rng)
    x[..., 0] = torch.tensor([[1, 0, 1, 0, 1, 0, 1, 0, 1, 1]])
    formulas = torch.tensor([[0, 1, 0, 0, 1, 1, 1, 0, 0, 1]])
    return dict(
        ctx_feat=x,
        cand_valid=torch.tensor([[True] * 8 + [False, False]]),
        ll_fwd=e,
        precursor_survival=torch.tensor([0.5]),
        same_formula=formulas[:, :, None] == formulas[:, None, :],
    )


def test_calibration_and_normalization_equal_literal_probability_oracle(model):
    b = _slate()
    e, x, valid = b["ll_fwd"], b["ctx_feat"], b["cand_valid"]
    cell = _source_context(x, valid, b["same_formula"])[1]
    head = model.stream_b.conditioned
    bag = torch.tensor([0.25, 0.1, 0.6, 0.2, 0.5]).expand(1, e.size(1), -1)
    local = e.sin() * 2
    total = e + head(e, local, x, bag, valid, cell)
    masks = [valid & (x[..., 0] == g) for g in (0, 1)]
    deficits = [e[m].max() - (e[m].softmax(0) * e[m]).sum() for m in masks]
    ref = (e[masks[0]].softmax(0)[:, None] * x[masks[0]][:, 12:15]).sum(0)
    features = torch.cat((bag[0, 0], torch.stack(deficits).asinh(), ref))
    offset, scale = head.calibration(features)
    gap = e[masks[1]].max() - e[masks[0]].max()
    q = (offset + gap * torch.nn.functional.softplus(scale + 0.541324854612918)).sigmoid()
    p = total.masked_fill(~valid, -torch.inf).softmax(-1)
    for mask, mass in zip(masks, (1 - q, q), strict=True):
        torch.testing.assert_close(p[mask].sum(), mass)
        for f in (0, 1):
            same = b["same_formula"][:, f]
            choose = mask & same
            expected = mass * e[mask].softmax(0)[same[mask]].sum() * (e + local)[choose].softmax(0)
            torch.testing.assert_close(p[choose], expected)


@pytest.mark.parametrize("prior", [False, True])
def test_route_and_prior_perturbations_only_change_own_conditional_choice(model, prior):
    b = _slate()
    x, e = b["ctx_feat"], b["ll_fwd"]
    baseline = _oof(model, b, e)
    changed = x.clone()
    if prior:
        changed[..., 1:12] = 11
    else:
        changed[..., 18:23] *= 0
    edited = _oof(model, b | {"ctx_feat": changed}, e)
    untouched = (x[..., 0] == int(prior)) & b["cand_valid"]
    assert torch.equal(baseline[untouched], edited[untouched])
    assert (baseline - edited).abs().max() > 1e-4
    for f in (0, 1):
        sub = b | {"cand_valid": b["cand_valid"] & b["same_formula"][:, f]}
        torch.testing.assert_close(_mass(edited, sub), _mass(baseline, sub), atol=5e-7, rtol=1e-6)


def test_source_odds_sensitivity_excludes_non_reference_context(model):
    b = _slate()
    x = b["ctx_feat"].requires_grad_()
    logits = _oof(model, b, b["ll_fwd"])
    mass = _mass(logits, b)
    grad = torch.autograd.grad((mass[:, 1] - mass[:, 0]).sum(), x, retain_graph=True)[0]
    assert grad[..., :12].abs().max() < 1e-6 and grad[..., 15:].abs().max() < 1e-6
    assert grad[..., 12:15].abs().max() > 1e-4
    local = torch.autograd.grad(logits[0, 0] - logits[0, 2], x)[0]
    assert local[..., 22].abs().max() > 1e-4
    assert local[..., 1:12].abs().max() < 1e-6


def test_source_replication_score_shift_and_permutation(model):
    b = _slate()
    base = _oof(model, b, b["ll_fwd"])
    for idx in ([0, 0, 1, 2, 2, 3, 4, 4, 5, 6, 6, 7], [9, 5, 4, 2, 1, 7, 6, 0, 3, 8]):
        changed = b | {k: b[k][:, idx] for k in ("ctx_feat", "cand_valid", "ll_fwd")}
        changed["same_formula"] = b["same_formula"][:, idx][:, :, idx]
        out = _oof(model, changed, changed["ll_fwd"])
        torch.testing.assert_close(_mass(out, changed), _mass(base, b))
        if len(idx) == base.shape[-1]:
            torch.testing.assert_close(out, base[:, idx])
    shifted = _oof(model, b, b["ll_fwd"] + 11)
    torch.testing.assert_close(shifted[b["cand_valid"]], (base + 11)[b["cand_valid"]])


def test_single_source_single_key_and_padding(model):
    valid = torch.tensor([[False, True], [False, False], [True, True]])
    ctx = torch.zeros((3, 2, 24))
    ctx[~valid] = torch.nan
    ctx[-1, :, 0] = 1
    ll = torch.tensor([[1e20, 2], [1e20, -1e20], [-250, 400]], requires_grad=True)
    sf = torch.ones(3, 2, 2, dtype=torch.bool)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = model.forward_stream_b_from_oof(ll, ctx, valid, sf, torch.zeros(3, 4))
    score = out["ll_total"]
    assert score.isfinite().all() and not score[~valid].any()
    torch.testing.assert_close(score[0, 1], torch.tensor(2.0))
    score.sum().backward()
    assert ll.grad is None
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.stream_b.parameters())


def test_optimizer_and_joint_physical_gradient_isolation(model, batch):
    targets = torch.tensor([2, 1])
    head = model.stream_b
    opt = torch.optim.AdamW(head.parameters(), lr=0.001)

    def step(clear=False):
        model.zero_grad(set_to_none=True)
        live = model(**batch, clear_priors=clear)
        oof = model(**batch, oof_ll_phys=live["ll_phys"], clear_priors=clear)
        for key in ("ll_phys", "delta_ctx", "ll_total", "ll_total_stream_b"):
            assert torch.equal(live[key], oof[key])
        loss, _ = bilateral_listwise_loss(live, batch["cand_valid"], batch["same_formula"], targets)
        loss.backward()
        return float(loss.detach()), {
            k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None
        }

    _, old_grads = step(True)
    before, grads = step()
    for key in grads:
        if not key.startswith("stream_b."):
            assert torch.equal(old_grads[key], grads[key])
    assert grads["head_out.weight"].abs().sum() > 0
    assert grads["stream_b.ctx_fc2.weight"].abs().sum() > 0
    assert grads["stream_b.conditioned.calibration.weight"].abs().sum(1).min() > 0
    w = head.conditioned.calibration.weight.detach().clone()
    opt.step()
    after, _ = step()
    assert after < before and not torch.equal(w, head.conditioned.calibration.weight)


def test_schema_legacy_compatibility_and_tracing(model, batch):
    from scripts.v33 import train_joint_v33 as trainer

    legacy = asdict(_config(source_odds=False))
    del legacy["source_conditioned"]
    old = BilateralPairformerV33(BilateralPairformerConfig(**legacy))
    assert not any("conditioned." in k for k in old.state_dict())
    with pytest.raises(RuntimeError, match="conditioned"):
        model.load_state_dict(old.state_dict(), strict=True)
    with pytest.raises(ValueError, match="dual_stream"):
        _config(source_odds=False, source_conditioned=True, context_mode="posthoc_pi_only")
    with pytest.raises(ValueError, match="one source"):
        _config(source_conditioned=True)
    with pytest.raises(ValueError, match="complete"):
        model(**(batch | {"ctx_feat": None}))
    args = ["--forward-ckpt", "unused", "--train-bags", "a", "--out-dir", "o", "--spectra-store", "s"]
    opts = trainer.build_arg_parser().parse_args(args + ["--source-conditioned"])
    assert trainer.build_configs_from_args(opts)[0].source_conditioned
    with pytest.raises(SystemExit):
        trainer.build_arg_parser().parse_args(args + ["--source-odds", "--source-conditioned"])
    b = _slate()
    e, x, v = b["ll_fwd"], b["ctx_feat"], b["cand_valid"]
    cell = _source_context(x, v, b["same_formula"])[1]
    head = CalibratedSource()
    inputs = (e, e.sin(), x, torch.zeros(1, e.shape[1], 5), v, cell)
    traced = torch.compile(head, backend="eager", fullgraph=True)
    torch.testing.assert_close(head(*inputs), traced(*inputs))


def test_matched_readers_expected_reciprocal_rank_and_optimizer():
    import numpy as np

    from scripts.v33 import context_separation as exp

    rows = []
    for i in range(6):
        ctx = np.zeros((32, 24), dtype=np.float32)
        ctx[16:, 0] = 1
        ctx[16:, 22] = np.arange(16) / 16.0
        ctx[:16, 8] = np.arange(16)
        rows.append(
            exp.ContextBag(
                str(i), f"f{i}", np.arange(32), ctx, np.zeros(32, dtype=np.int32), 31 if i < 2 else 15
            )
        )
    base = exp.StreamBContextHead(24, prior_clear_col_indices=exp.cw.PRIOR, prior_clear_prob=0.5)
    heads = exp.readers(base)
    scores = exp.evaluate(heads, rows)
    expected = sum(1 / i for i in range(1, 26)) / 32
    np.testing.assert_allclose(scores["full"]["all"]["rr25"]["means"], expected, atol=1e-8)
    initial = heads["source_conditioned"].conditioned.calibration.bias.detach().clone()
    loss = exp.fit(heads, rows)
    assert loss.keys() == heads.keys() and np.isfinite(list(loss.values())).all()
    assert not torch.equal(initial, heads["source_conditioned"].conditioned.calibration.bias)
    probes = exp.challenge(heads, [(b, 8, 19) for b in rows])
    assert probes["source_conditioned"]["both"] == 1.0
