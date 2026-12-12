"""Synthetic checks of trained-context counterfactual machinery."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from test_joint_forward_pairformer_v33 import _make_joint_model
from test_joint_forward_pairformer_v33 import toy_world as toy_world

from scripts.v33 import context_weights as cw


def _fixture():
    ids = torch.tensor([[0, 0, 0, 0, 1, 1], [2, 3, 3, 2, 0, 0]])
    valid = torch.tensor([[True] * 6, [True] * 4 + [False, False]])
    same = (ids[:, :, None] == ids[:, None, :]) & valid[:, :, None] & valid[:, None, :]
    x = torch.rand(2, 6, 24, generator=torch.Generator().manual_seed(5))
    x[..., 0] = torch.tensor([[0, 1, 1, 0, 0, 1], [1, 0, 0, 1, 0, 0]])
    x[..., 12:19] = 0
    x[..., 23] = 0
    x[..., 1:12] *= 1 - x[..., :1]
    x[..., 19:23] *= x[..., :1]
    return cw.State(torch.randn(2, 6), x, valid, same, torch.rand(2, 4), torch.rand(2))


@torch.no_grad()
def test_retained_comparisons_match_direct_interventions():
    state = _fixture()
    head = cw.pair.StreamBContextHead(24, prior_clear_col_indices=cw.PRIOR).eval()
    head.ctx_fc2.weight.normal_()
    out, _ = cw.replay(head, state)
    for i, name in enumerate(cw.SCHEDULE):
        changed = state.ctx.clone()
        for j, columns in enumerate(cw.BLOCKS):
            if not (i & (1 << j)):
                changed[..., columns] = 0
        assert torch.equal(out[name], replace(state, ctx=changed).score(head))
    rot = cw.rotate(state)
    assert rot[0].tolist() == [3, 2, 1, 0, 4, 5]
    assert rot[1, :4].tolist() == [3, 2, 1, 0]
    reordered = state.ctx[torch.arange(2)[:, None], rot]
    for name in ("full", "cleared"):
        actual = replace(state, ctx=reordered).score(head, clear=name == "cleared")
        assert torch.equal(actual, out[name + "_rotated"])
    state.ctx[0, 0, 18] = 1
    with pytest.raises(ValueError, match="unmasked"):
        cw.replay(head, state)


def test_same_formula_scores_include_ties_and_ignore_other_formulas():
    state = _fixture()
    logit = torch.tensor([[3.0, 1, 0, 3, 99, 99], [7.0, 1, 2, 4, 99, 99]])
    g = cw.grade(state, {"a": logit}, [0, 1], ["A", "B"])
    np.testing.assert_allclose(g.fields["sf"][:, 0], [2.5 / 3, 0.0])
    np.testing.assert_allclose(g.fields["within"][:, 0], [0.5, 0.0])
    np.testing.assert_allclose(g.fields["cross"][:, 0], [1.0, np.nan])
    np.testing.assert_allclose(g.fields["catalogue_gap"][:, 0], [2.5, np.nan])
    assert cw.summary(g, detailed=True)["cross"]["n"] == 1


def test_allocations_telescope_and_intervals_preserve_formula_repetitions():
    rows = dict.fromkeys(cw.SCHEDULE, np.zeros(3))
    rows["full"] = np.array([6.0, 3.0, 0.0])
    parts = cw.allocations(rows)
    for values in parts.values():
        np.testing.assert_array_equal(values, [2, 1, 0])
    ci = cw._intervals(["A", "A", "B"], {"a": np.array([2.0, 4, 0])})
    assert ci["a"] == [2.0, 0.0, 3.0]


@torch.no_grad()
def test_native_full_and_swapped_readbacks(toy_world):
    base = _make_joint_model(len(toy_world["adducts"]))
    cfg = replace(base.pairformer.cfg, prior_clear_col_indices=cw.PRIOR, ctx_dim=24, cand_phys_dim=16)
    model = type(base)(base.forward_model, cfg, base.joint_cfg).eval()
    model.pairformer.stream_b.ctx_fc2.weight.normal_()
    ctx = _fixture().ctx[0].numpy()
    b = replace(toy_world["bags"][0], ctx_feat=ctx)
    for swapped in (False, True):
        x = ctx.copy()
        if swapped:
            x[:, 1:12] = 0
        scores, _ = cw.live_score(
            model, toy_world["ms"], toy_world["packed"], b, replace(b, ctx_feat=x), swapped
        )
        assert scores.names[:3] == ("physical", "empty", "source")


@torch.no_grad()
def test_path_identity_and_promoted_rival_match_every_literal_head_call():
    from scripts.v33 import context_weights_paths as paths

    state = _fixture()
    # One mixed group per owner with distinct formula sizes.
    state.ctx[1, 3] = state.ctx[0, 0]
    mask = state.same[:, 0]
    head = cw.pair.StreamBContextHead(24, prior_clear_col_indices=cw.PRIOR, residual_clip=8).eval()
    head.ctx_fc2.weight.normal_(0, 0.2)
    variants = dict(paths.observed_inputs(head, state))
    for advantage in (0, 0.5, 4):
        for name, (high, low), terms, err in paths.contest(head, state, mask, advantage, variants):
            if advantage == 0:
                assert err < 1e-5
                torch.testing.assert_close(high, terms.sum(-1), rtol=0.0, atol=1e-5)
            rates = paths.comparisons(mask, state.ctx[..., 0] > 0.5, high, low)
            if advantage == 0:
                torch.testing.assert_close(rates[:, 0] + rates[:, 1], torch.ones(2))
                assert not rates[:, 2].any()
            for i, c in mask.nonzero().tolist():
                ll = torch.zeros_like(state.ll)
                ll[i, c] = advantage
                x = state.ctx.clone()
                if name == "source":
                    x[..., 1:] = 0
                native = replace(state, ll=ll, ctx=x).score(head, clear=name == "cleared")
                rival = mask[i].clone()
                rival[c] = False
                torch.testing.assert_close(
                    high[i, c] - low[i, rival], native[i, c] - native[i, rival], atol=2e-6, rtol=1e-6
                )
