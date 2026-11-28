"""Formula-local competition, zero-init parity, and swapped-spectrum gradients."""

from dataclasses import asdict, replace

import pytest
import torch
from test_treecross import _synthetic_batch, _tiny_cfg

from casmi.treecross.losses import compute_treecross_loss
from casmi.treecross.model import PeakCompHead, TreeCrossConfig, TreeCrossFormer, load_warm_start


def _v7_config():
    return replace(
        _tiny_cfg(), spec_layers=1, mol_layers=1, p_max=6, use_tree_bias=False,
        use_yield_head=True, use_ssmax=True, use_p2a_hit_bias=True,
    )


def _batch(cands=4):
    batch = _synthetic_batch(cands=cands, p_max=6)
    for key in ("frag_code", "frag_stat", "frag_atoms"):
        batch[f"perm_{key}"] = batch[key][:2].clone()
    return batch


def _activate_residuals(model):
    with torch.no_grad():
        model.peak_comp.proj[-1].weight.normal_(std=0.05)
        model.peak_comp.proj[-1].bias.fill_(0.1)
        for block in (model.layers[1].cand, model.post_cand):
            block.out.weight.normal_(std=0.05)
            block.ffn[-1].weight.normal_(std=0.05)


def _slots(batch, slots):
    keys = ("cand_mol", "cand_valid", "cand_hash", "frag_code", "frag_stat", "frag_atoms",
            "perm_frag_code", "perm_frag_stat", "perm_frag_atoms")
    return {**batch, **{key: batch[key][:, slots] for key in keys}}


def test_v8_warm_start_is_exact_for_real_and_perm_scores():
    torch.manual_seed(131)
    cfg = replace(_v7_config(), dropout=0.15, frag_dropout=0.5)
    v7 = TreeCrossFormer(cfg).train()
    v8 = TreeCrossFormer(replace(cfg, use_peak_comp=True, use_comparative=True)).train()
    load_warm_start(v8, v7.state_dict())
    batch = _batch()
    formula = torch.tensor([[1, 1, 2, 2]]).expand(4, -1)
    with torch.no_grad():
        rng = torch.get_rng_state()
        old = v7(batch, compute_perm=True)
        torch.set_rng_state(rng)
        new = v8(batch, cand_formula_id=formula, compute_perm=True)
    assert torch.equal(old.score, new.score)
    assert torch.equal(old.score_perm, new.score_perm)
    assert torch.equal(old.frag_dropped, new.frag_dropped)

    state = v7.state_dict()
    with pytest.raises(RuntimeError, match="score_head.weight"):
        load_warm_start(v8, {k: v for k, v in state.items() if k != "score_head.weight"})
    with pytest.raises(RuntimeError, match="unexpected keys=.*bogus"):
        load_warm_start(v8, {**state, "bogus": torch.zeros(1)})

    old_cfg = replace(cfg, use_comparative=True, comp_same_formula_only=False)
    on_disk = asdict(old_cfg)
    del on_disk["comp_same_formula_only"], on_disk["use_peak_comp"]
    old_comparative = TreeCrossFormer(old_cfg)
    TreeCrossFormer(TreeCrossConfig.from_checkpoint(on_disk)).load_state_dict(old_comparative.state_dict())


@torch.no_grad()
def test_v8_decoy_isolation_and_candidate_permutation():
    torch.manual_seed(132)
    model = TreeCrossFormer(replace(_v7_config(), use_peak_comp=True, use_comparative=True)).eval()
    _activate_residuals(model)
    batch = _batch(cands=6)
    formula = torch.tensor([[1, 1, 2, 2, 3, 3]]).expand(4, -1)
    padded = {**batch, "cand_valid": batch["cand_valid"].clone()}
    padded["cand_valid"][:, 4:] = False
    old = model(padded, cand_formula_id=formula, compute_perm=True)
    extended = model(batch, cand_formula_id=formula, compute_perm=True)
    assert torch.equal(old.score[:, :4], extended.score[:, :4])
    assert torch.equal(old.score_perm[:, :4], extended.score_perm[:, :4])
    narrow = model(_slots(batch, slice(4)), cand_formula_id=formula[:, :4], compute_perm=True)
    assert torch.equal(narrow.score, extended.score[:, :4])
    assert torch.equal(narrow.score_perm, extended.score_perm[:, :4])

    order = torch.tensor([5, 1, 3, 0, 4, 2])
    shuffled = model(_slots(batch, order), cand_formula_id=formula[:, order], compute_perm=True)
    torch.testing.assert_close(shuffled.score, extended.score[:, order], atol=5e-7, rtol=1e-6)
    torch.testing.assert_close(shuffled.score_perm, extended.score_perm[:, order], atol=5e-7, rtol=1e-6)


def test_v8_peak_features_masked_and_leave_one_out_tie_safe():
    head = PeakCompHead(8)
    code = torch.tensor([[[1, 1], [0, 1], [11, 1], [21, 1], [1, 1]]], dtype=torch.uint8)
    stat = torch.zeros(1, 5, 2, 3)
    stat[0, 2, 0, 0] = torch.log(torch.tensor(2.0))
    cand_ok = torch.tensor([[True, True, True, True, False]])
    valid = cand_ok[..., None] & torch.tensor([True, False])
    formula = torch.tensor([[2, 2, 2, 3, 2]])
    peers = cand_ok[:, :, None] & cand_ok[:, None, :] & (formula[:, :, None] == formula[:, None, :])
    log_q = torch.tensor([[[-2.0, 0], [-2.0, 0], [-6.0, 0], [-4.0, 0], [-1.0, 0]]], requires_grad=True)
    captured = []
    hook = head.proj.register_forward_pre_hook(lambda _module, args: captured.append(args[0]))
    with torch.no_grad():
        head.proj[-1].bias.fill_(1.0)
    out = head(code, stat, valid, log_q, peers, torch.float32)
    all_peers = cand_ok[:, :, None] & cand_ok[:, None, :]
    head(code, stat, valid, log_q, all_peers, torch.float32)
    head(code, stat, valid, log_q, None, torch.float32)
    head(code, stat, valid, None, None, torch.float32)
    hook.remove()
    expected = torch.tensor([
        [2 / 3, 1 / 3, 0, 0, 0, 0.5],
        [2 / 3, 0, 2 / 3, 0, -1.5, -0.5],
        [2 / 3, 1 / 3, 0, -1, -0.5, 0],
        [1, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
    ])
    torch.testing.assert_close(captured[0][0, :, 0], expected)
    assert not captured[0][0, :, 1].any()
    assert not out[~valid].any()
    assert torch.equal(captured[1], captured[2])
    assert not captured[3][..., 3].any()
    assert torch.autograd.grad(out.sum(), log_q, allow_unused=True)[0] is None


def test_v8_perm_anti_prior_gradients_and_fragment_dropout():
    torch.manual_seed(133)
    cfg = replace(_v7_config(), use_peak_comp=True, use_comparative=True)
    model = TreeCrossFormer(cfg).train()
    _activate_residuals(model)
    batch = _batch()
    # Spectrum donors have a different layout. The target slate owns the perm grouping.
    formula = torch.tensor([[1, 1, 2, 2], [1, 1, 2, 2], [3, 4, 3, 4], [3, 4, 3, 4]])
    out = model(batch, cand_formula_id=formula, compute_perm=True)
    changed = model(batch, cand_formula_id=formula[[0, 1, 0, 1]], compute_perm=True)
    assert torch.equal(out.score_perm, changed.score_perm)
    assert not torch.equal(out.score[2:], changed.score[2:])

    out.score_perm.retain_grad()
    loss = compute_treecross_loss(
        out._replace(score=out.score.detach()), batch, u_groups=2, k_mem=2, ce_cent_frac=0.0,
        qce_weight=0, offdiag_gauge_weight=0, truth_gauge_weight=0, poe_weight=0,
        perm_var_weight=1, perm_pair_weight=1, perm_cov_weight=0, xform_weight=0,
        bi_weight=0, bi_perm_weight=0, aux_peak_weight=0, yield_kl_weight=0, yield_quartet_weight=0,
    )
    assert loss.perm_var > 0
    loss.total.backward()
    blocks = (model.layers[1].cand, model.post_cand)
    for grad in (out.score_perm.grad, model.peak_comp.proj[0].weight.grad, *(b.qkv.weight.grad for b in blocks)):
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().max() > 0

    cfg.frag_dropout = 1.0
    residuals = []
    hook = model.peak_comp.register_forward_hook(lambda _module, _args, result: residuals.append(result))
    with torch.no_grad():
        dropped = model(batch, cand_formula_id=formula, compute_perm=True)
    hook.remove()
    assert dropped.frag_dropped.all()
    assert len(residuals) == 2
    assert all(torch.count_nonzero(residual) == 0 for residual in residuals)
