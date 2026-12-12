"""Checks on the source factorization, including the joint and OOF paths."""

from dataclasses import asdict

import pytest
import torch

from casmi.v33 import (
    PEAK_STATIC_DIM,
    BilateralPairformerConfig,
    BilateralPairformerV33,
    bilateral_listwise_loss,
)
from casmi.v33.outside import OutsideHead
from casmi.v33.source_odds import SourceOdds


def _config(**changes):
    options = dict(
        d_model=16,
        d_ff=32,
        n_layers=1,
        n_heads=2,
        dropout=0.0,
        use_template_track=False,
        max_obs_peaks=3,
        max_absent_peaks=1,
        prior_clear_col_indices=tuple(range(1, 12)),
        prior_clear_prob=0.0,
        source_odds=True,
    )
    return BilateralPairformerConfig(**(options | changes))


@pytest.fixture
def model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(501)
        m = BilateralPairformerV33(_config())
        with torch.no_grad():
            for layer in (m.head_out, m.stream_b.ctx_fc2, m.stream_b.source.support[-1]):
                layer.weight.normal_(0, 0.2)
        return m.eval()


@pytest.fixture
def batch():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(214)
        b, c, p = 2, 5, 4
        context = torch.rand(b, c, 24)
        context[:, :, 0] = torch.tensor([[0, 0, 1, 1, 0], [1, 0, 1, 0, 1]])
        context[:, :, 1:12] *= 1 - context[:, :, :1]
        context[:, :, 18:23] *= context[:, :, :1]
        context[:, :, 23] = 0
        groups = torch.tensor([[0, 0, 0, 1, 1], [0, 0, 1, 1, 1]])
        return dict(
            peak_mz=torch.rand(b, p) * 300,
            peak_feat=torch.rand(b, p, PEAK_STATIC_DIM),
            peak_w_safe=torch.rand(b, p),
            peak_adduct=torch.zeros(b, p, dtype=torch.long),
            peak_instrument=torch.zeros(b, p, dtype=torch.long),
            peak_ce_norm=torch.rand(b, p),
            peak_has_ce=torch.ones(b, p, dtype=torch.bool),
            peak_is_absent=torch.tensor([[False, False, False, True]]).expand(b, p),
            peak_ll=-torch.rand(b, c, p),
            peak_explained=torch.rand(b, c, p, requires_grad=True),
            peak_llr=torch.randn(b, c, p),
            peak_matched=torch.rand(b, c, p).round(),
            p_pred=torch.rand(b, c, p),
            ll_fwd=torch.randn(b, c, requires_grad=True),
            cand_valid=torch.tensor([[True, True, True, True, False], [True] * c]),
            peak_valid=torch.ones(b, p, dtype=torch.bool),
            same_formula=groups[:, :, None] == groups[:, None, :],
            ctx_feat=context,
            precursor_survival=torch.rand(b, requires_grad=True),
        )


def _oof(model, batch, e, clear=False):
    return model.forward_stream_b_from_oof(
        e,
        batch["ctx_feat"],
        batch["cand_valid"],
        batch["same_formula"],
        torch.zeros(len(e), 4),
        batch["precursor_survival"],
        clear_priors=clear,
    )["ll_total"]


def _mass(logits, batch):
    mask = batch["cand_valid"]
    gen = batch["ctx_feat"][..., 0] > 0.5
    return torch.stack(
        [logits.masked_fill(~(mask & src), -torch.inf).logsumexp(-1) for src in (~gen, gen)], -1
    )


def test_source_posterior_equals_two_stage_probability_oracle(model, batch):
    head = model.stream_b.source
    e = batch["ll_fwd"].detach()
    ctx, valid = batch["ctx_feat"], batch["cand_valid"]
    bag = torch.zeros(*e.shape, 5)
    local = e.sin() * 2
    logits = e + head(e, local, ctx, bag, valid)
    for i in range(len(e)):
        for generated in (False, True):
            mask = valid[i] & (ctx[i, :, 0] == generated)
            x = e[i, mask]
            features = torch.cat(
                [
                    (x - x.max()).asinh()[:, None],
                    (x - e[i, valid[i]].max()).asinh()[:, None],
                    ctx[i, mask, :1],
                    ctx[i, mask, 12:15],
                    ctx[i, mask, 18:23],
                    bag[i, mask],
                ],
                dim=-1,
            )
            u = head.support(features)[:, 0]
            mass = x.max().exp() * (x.softmax(0) * u.exp()).sum()
            conditional = (x + local[i, mask] + u).softmax(0)
            torch.testing.assert_close(logits[i, mask].exp(), mass * conditional)


def test_priors_change_conditional_catalogue_odds_only(model, batch):
    e, context = batch["ll_fwd"], batch["ctx_feat"]
    full = _oof(model, batch, e)
    clear = _oof(model, batch, e, clear=True)
    alternative = context.clone()
    alternative[..., 1:12] = 20 - 15 * context[..., 1:12]
    changed = _oof(model, batch | {"ctx_feat": alternative}, e)
    gen = context[..., 0].bool()
    assert (full[~gen] - clear[~gen]).abs().max() > 1e-5
    for candidate in (clear, changed):
        torch.testing.assert_close(_mass(full, batch), _mass(candidate, batch), atol=5e-7, rtol=1e-6)
        torch.testing.assert_close(full[gen], candidate[gen], atol=0, rtol=0)
    # Generated support changes probabilities even under complete prior removal.
    zero = context.clone()
    zero[..., 18:23] = 0
    ablated = _oof(model, batch | {"ctx_feat": zero}, e, clear=True)
    assert (_mass(clear, batch)[:, 1] - _mass(ablated, batch)[:, 1]).abs().max() > 1e-4


def test_no_source_count_bonus_or_ordinal_feature(model, batch):
    b = {key: x[:1] for key, x in batch.items()}
    full = _oof(model, b, b["ll_fwd"])
    for idx in ([0, 1, 0, 1, 0, 1, 2, 3], [0, 1, 2, 3, 2, 3], [4, 2, 3, 0, 1]):
        changed = b | {key: b[key][:, idx] for key in ("ctx_feat", "cand_valid", "ll_fwd")}
        changed["same_formula"] = b["same_formula"][:, idx][:, :, idx]
        out = _oof(model, changed, changed["ll_fwd"])
        torch.testing.assert_close(_mass(out, changed), _mass(full, b))
        if len(idx) == full.size(1):
            torch.testing.assert_close(out, full[:, idx])
    shifted = _oof(model, batch, batch["ll_fwd"] + 30.0)
    valid = batch["cand_valid"]
    torch.testing.assert_close(shifted[valid], (_oof(model, batch, batch["ll_fwd"]) + 30)[valid])


def test_route_gradient_reads_reference_and_proposal_evidence_without_priors(model, batch):
    context = batch["ctx_feat"].requires_grad_()
    e = batch["ll_fwd"]
    logits = _oof(model, batch, e)
    odds = _mass(logits, batch)
    grad = torch.autograd.grad((odds[:, 1] - odds[:, 0]).sum(), context)[0]
    assert grad[..., 1:12].abs().max() < 1e-6
    assert grad[..., 12:15].abs().max() > 1e-4
    assert grad[..., 18:23].abs().max() > 1e-4
    assert grad[..., 15:18].abs().max() < 1e-6
    assert grad[..., 23].abs().max() < 1e-6


def test_empty_sources_have_finite_adjoint_and_padding_is_inert(model):
    valid = torch.tensor([[True, True, False], [True, False, False], [False] * 3])
    context = torch.zeros(3, 3, 24)
    context[0, :, 0] = 1
    context[~valid] = torch.nan
    e = torch.tensor([[200.0, -150.0, 1e20], [4.0, 0, 0], [0, 0, 0]], requires_grad=True)
    sf = torch.ones(3, 3, 3, dtype=torch.bool)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        res = model.forward_stream_b_from_oof(e, context, valid, sf, torch.zeros(3, 4))
    assert torch.isfinite(res["ll_total"]).all()
    assert (res["ll_total"][~valid] == 0).all()
    # A lone DB key has unit conditional mass, with its learned source potential.
    adjustment = model.stream_b.source.support(torch.zeros(1, 16)).squeeze()
    torch.testing.assert_close(res["ll_total"][1, 0], 4.0 + adjustment)
    res["ll_total"].sum().backward()
    assert e.grad is None
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.stream_b.parameters())


@pytest.mark.parametrize("clear", [False, True])
def test_live_and_oof_aliases_match_including_outside_and_no_physical_context_grad(model, batch, clear):
    model.outside_head = OutsideHead(16)
    live = model(**batch, clear_priors=clear)
    e = live["ll_phys"]
    fast = model(**batch, oof_ll_phys=e, clear_priors=clear)
    for key in ("ll_phys", "delta_ctx", "ll_total", "ll_total_stream_b"):
        torch.testing.assert_close(fast[key], live[key], rtol=0, atol=0)
    assert "outside_logit" in live and live["outside_logit"].isfinite().all()
    selected = live["ll_total"][:, 1].sum()
    selected.backward()
    for key in ("ll_fwd", "peak_explained", "precursor_survival"):
        assert batch[key].grad is None
    assert all(p.grad is None for name, p in model.named_parameters() if not name.startswith("stream_b."))
    assert model.stream_b.source.support[-1].weight.grad.abs().sum() > 0
    assert model.stream_b.ctx_fc2.weight.grad.abs().sum() > 0


def test_joint_listwise_physical_gradients_independent_of_every_prior(model, batch):
    def run(clear):
        model.zero_grad(set_to_none=True)
        scores = model(**batch, clear_priors=clear)
        loss, _ = bilateral_listwise_loss(
            scores, batch["cand_valid"], batch["same_formula"], torch.tensor([2, 1])
        )
        loss.backward()
        return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    a, b = run(False), run(True)
    assert a["head_out.weight"].abs().sum() > 0
    for name in a:
        if not name.startswith("stream_b."):
            torch.testing.assert_close(a[name], b[name], rtol=0, atol=0)
    assert not torch.equal(a["stream_b.ctx_fc2.weight"], b["stream_b.ctx_fc2.weight"])


def test_legacy_checkpoints_and_opt_in_schema_guards(batch):
    old = asdict(_config())
    del old["source_odds"]
    model = BilateralPairformerV33(BilateralPairformerConfig(**old)).eval()
    new = BilateralPairformerV33(_config(source_odds=False)).eval()
    assert not any(k.startswith("stream_b.source.") for k in model.state_dict())
    new.load_state_dict(model.state_dict(), strict=True)
    assert torch.equal(model(**batch)["ll_total"], new(**batch)["ll_total"])
    assert torch.equal(new(**batch)["ll_phys"], new(**batch)["ll_total"])
    with pytest.raises(ValueError, match="dual_stream"):
        _config(context_mode="context_in_trunk")
    for cfg in (_config(ctx_dim=12), _config(prior_clear_col_indices=(2, 3)), _config(is_c3_col_idx=7)):
        with pytest.raises(ValueError, match="24-channel"):
            BilateralPairformerV33(cfg)
    with pytest.raises(ValueError, match="complete"):
        BilateralPairformerV33(_config())(**(batch | {"ctx_feat": None}))


def test_source_module_traces_without_host_branches(batch):
    head = SourceOdds(8)
    traced = torch.compile(head, backend="eager", fullgraph=True)
    e = batch["ll_fwd"]
    args = (e, e.detach().sin(), batch["ctx_feat"], torch.zeros(*e.shape, 5), batch["cand_valid"])
    torch.testing.assert_close(traced(*args), head(*args))
