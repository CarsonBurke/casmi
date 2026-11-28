from dataclasses import fields, replace
from pathlib import Path

import pytest
import torch

from casmi.specworld.contracts import MolState, PhysicsOut, SpecAnalogState, SpecWorldConfig
from casmi.specworld.judge import (
    ComplexJudge,
    _competition,
    _isodiff_ranking_loss,
    _swap_rank_covariance,
    _unique_motifs,
    complex_judge_loss,
    truth_deleted_valid,
)


def _fixture(k: int = 7, top_k: int = 4):
    cfg = SpecWorldConfig(d_model=16, n_heads=2, judge_layers=2, k_slots=2, d_slot=8, top_k_diff=top_k)
    rng = torch.Generator().manual_seed(139)
    b, a, p = 2, 5, 9
    atoms = torch.randn(b, k, a, cfg.d_model, generator=rng)
    peaks = torch.randn(b, p, cfg.d_model, generator=rng)
    atom_mask = torch.ones(b, k, a, dtype=torch.bool)
    atom_mask[:, :, -1] = False
    cand = torch.ones(b, k, dtype=torch.bool)
    formula = torch.arange(k).div(5, rounding_mode="floor").expand(b, -1)
    wl = torch.randint(-4, 10, (b, k, a, cfg.wl_radii), generator=rng)
    mol = MolState(atoms, atoms.mean(-2), torch.zeros(b, k, cfg.k_slots, cfg.d_slot), atom_mask, cand, formula, wl)
    peak_mask = torch.ones(b, p, dtype=torch.bool)
    peak_mask[:, -1] = False
    spec = SpecAnalogState(
        peaks, peaks.mean(-2), torch.zeros(b, p, cfg.d_slot),
        torch.rand(b, p, 4, generator=rng), peak_mask, torch.arange(p).expand(b, -1),
        torch.rand(b, p, generator=rng), torch.ones(b),
    )
    score = torch.randn(b, k, generator=rng)
    phys = PhysicsOut(
        score, score * .25, score * 1.25,
        torch.rand(b, k, p, generator=rng), torch.randn(b, k, p, generator=rng) * .05,
        torch.randn(b, k, a, generator=rng) * .05, torch.rand(b, k, generator=rng),
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(139)
        judge = ComplexJudge(cfg).eval()
    return judge, mol, spec, phys


def _select(mol, phy, indices):
    return (
        MolState(*(getattr(mol, n)[:, indices] for n in (
            "h_atom", "h_mol", "psi_slots", "atom_mask", "cand_valid", "formula_id", "wl_hash",
        ))),
        PhysicsOut(*(getattr(phy, n)[:, indices] for n in (
            "ll_2cut", "ll_unexplained", "ll_total", "peak_hit_prob", "peak_residual", "atom_error", "missing_mass",
        ))),
    )


def _full_diff(out, k):
    b, _ = out.diff_indices.shape
    ix = out.diff_indices
    full = out.diff_matrix.new_zeros((b, k, k))
    full[torch.arange(b)[:, None, None], ix[:, :, None], ix[:, None, :]] = out.diff_matrix
    return full


def test_judge_is_equivariant_and_exactly_antisymmetric():
    model, mol, spec, phys = _fixture()
    perm = torch.tensor([4, 0, 6, 3, 1, 5, 2])
    reorder_mol, reorder_phys = _select(mol, phys, perm)
    with torch.no_grad():
        baseline = model(mol, spec, phys)
        reordered = model(reorder_mol, spec, reorder_phys)
    baseline.validate(2, 7, 4, atol=0)
    assert torch.count_nonzero(baseline.diff_matrix) > 0
    torch.testing.assert_close(reordered.spec_logits, baseline.spec_logits[:, perm], rtol=0, atol=0)
    torch.testing.assert_close(reordered.p_absent, baseline.p_absent, rtol=0, atol=0)
    torch.testing.assert_close(
        _full_diff(reordered, 7), _full_diff(baseline, 7)[:, perm][:, :, perm], rtol=0, atol=0,
    )


def test_exact_ties_across_the_shortlist_cutoff_are_neutral():
    model, mol, spec, phys = _fixture(top_k=4)
    with torch.no_grad():
        model.point_score.weight.zero_()
        model.point_score.bias.zero_()
        out = model(mol, spec, phys)
    assert torch.count_nonzero(out.diff_matrix) == 0
    assert not out.diff_valid.any()
    assert torch.count_nonzero(out.spec_logits) == 0


def test_other_formulas_supply_no_competition_or_pair_evidence():
    model, mol, spec, phys = _fixture(top_k=7)
    base_mol, base_phys = _select(mol, phys, slice(0, 5))
    with torch.no_grad():
        base = model(base_mol, spec, base_phys)
        with_decoys = model(mol, spec, phys)
    torch.testing.assert_close(with_decoys.spec_logits[:, :5], base.spec_logits, atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(_full_diff(with_decoys, 7)[:, :5, :5], _full_diff(base, 5), atol=1e-7, rtol=1e-6)
    assert torch.count_nonzero(_full_diff(with_decoys, 7)[:, :5, 5:]) == 0


def test_isodiff_loss_supervises_zero_edges_without_cross_formula_or_deleted_gradients():
    model, mol, spec, phys = _fixture(top_k=7)
    truth = torch.zeros_like(mol.cand_valid)
    truth[:, :2] = True
    valid = mol.cand_valid.clone()
    valid[1, :2] = False
    out = model(replace(mol, cand_valid=valid), spec, phys)
    diff = torch.zeros_like(out.diff_matrix, requires_grad=True)
    loss = _isodiff_ranking_loss(replace(out, diff_matrix=diff), truth & valid)
    torch.testing.assert_close(loss, loss.new_tensor(2.).log())
    (gradient,) = torch.autograd.grad(loss, diff)

    positive = truth.gather(1, out.diff_indices[0:1])
    eligible = out.diff_valid[:1] & positive[:, :, None] & ~positive[:, None, :]
    assert eligible.sum() == 6
    torch.testing.assert_close(gradient[0:1], eligible * (-.5 / 6))
    assert gradient[1].count_nonzero() == 0


def test_swap_rank_covariance_uses_common_slots_ties_and_only_wrong_gradients():
    right = torch.tensor([[0., 1., 1., 3., 100.], [1., 1., 1., 1., 1.]], requires_grad=True)
    wrong = torch.tensor([[0., 1., 1., 3., -torch.inf], [4., 3., 2., 1., 0.]], requires_grad=True)
    aligned = _swap_rank_covariance(right, wrong)
    assert _swap_rank_covariance(right, wrong[:, [2, 1, 0, 3, 4]]) < aligned
    order = [3, 2, 0, 4, 1]
    torch.testing.assert_close(_swap_rank_covariance(right[:, order], wrong[:, order]), aligned)
    flipped = wrong.detach().clone()
    flipped[0, :4].neg_()
    torch.testing.assert_close(_swap_rank_covariance(right, flipped), aligned)
    flat = torch.where(wrong.isfinite(), 0., wrong.detach())
    assert _swap_rank_covariance(right, flat) == 0.

    aligned.backward()
    assert right.grad is None
    assert wrong.grad.isfinite().all()
    assert wrong.grad[0, :4].count_nonzero() > 0
    assert wrong.grad[0, 4] == 0.
    assert wrong.grad[1].count_nonzero() == 0
    improved = _swap_rank_covariance(right, wrong.detach() - .01 * wrong.grad)
    assert improved < aligned


def test_source_prior_affects_only_total_logits():
    model, mol, spec, phys = _fixture()
    source = torch.arange(42).reshape(2, 7, 3) / 10.
    with torch.no_grad():
        model.source.weight.copy_(torch.tensor([[.4, -.2, .6]]))
        clean = model(mol, spec, phys)
        full = model(mol, spec, phys, source)
    for field in ("spec_logits", "p_absent", "absent_logit", "diff_matrix", "diff_indices"):
        torch.testing.assert_close(getattr(clean, field), getattr(full, field), rtol=0, atol=0)
    torch.testing.assert_close(full.total_logits - clean.total_logits, model.source(source).squeeze(-1))


def test_wl_set_membership_handles_padding_ties_and_full_signed_hashes():
    wl = torch.tensor([[
        [[-2**63, 1, 2], [7, 8, 9], [7, 8, 9], [11, 12, 13]],
        [[-2**63, 1, 2], [100, 8, 9], [7, 8, 9], [0, 0, 0]],
        [[7, 8, 9], [11, 12, 13], [6, 5, 4], [0, 0, 0]],
    ]])
    valid = torch.tensor([[[True, True, True, True], [True, True, False, False], [True, True, True, False]]])
    expected = torch.zeros((1, 3, 3, 4), dtype=torch.bool)
    for i in range(3):
        for j in range(3):
            rival = {tuple(seq) for seq in wl[0, j, valid[0, j]].tolist()}
            for ai, seq in enumerate(wl[0, i].tolist()):
                expected[0, i, j, ai] = bool(valid[0, i, ai]) and tuple(seq) not in rival
    torch.testing.assert_close(_unique_motifs(wl, valid), expected)


def test_leave_one_out_peak_competition_handles_tied_maxima_and_singletons():
    hit = torch.tensor([[[.9, .2], [.4, .8], [.9, .3], [1., 1.], [1., 1.]]])
    resid = torch.tensor([[[.1, .4], [.3, .1], [.2, .3], [0., 0.], [0., 0.]]])
    weights = torch.tensor([[[.6, .4]]])
    formula = torch.tensor([[70, 70, 70, 71, 70]])
    valid = torch.tensor([[True, True, True, True, False]])
    feats = _competition(hit, resid, weights, formula, valid)
    for i in range(3):
        j = [j for j in range(3) if i != j]
        yield_ = (hit * weights).sum(-1)
        expect = (yield_[:, i] - yield_[:, j].amax(1)).sum()
        torch.testing.assert_close(feats[0, i, 3], expect)
    assert torch.count_nonzero(feats[0, 3:, 1:]) == 0


def test_absent_and_joint_loss_remain_finite_with_empty_bags_and_wrong_spectra():
    model, mol, spec, phys = _fixture()
    valid = mol.cand_valid.clone()
    valid[1] = False
    mol = replace(mol, cand_valid=valid)
    peak = spec.peak_valid.clone()
    peak[:] = False
    spec = replace(spec, peak_valid=peak)
    truth = torch.zeros_like(valid)
    truth[:, :2] = True
    real = model(mol, spec, phys)
    wrong = model(mol, replace(spec, h_peak=spec.h_peak.flip(1)), phys)
    assert real.p_absent[1] == 1.
    assert real.spec_logits[1].isneginf().all()
    expected = -torch.logsumexp(real.spec_logits[0, :2], dim=0) + torch.logsumexp(
        torch.cat((real.spec_logits[0], real.absent_logit[:1])), dim=0,
    )
    torch.testing.assert_close(complex_judge_loss(real, truth), expected / 2.)
    combined = complex_judge_loss(real, truth, perm=wrong, pair_weight=.2)
    torch.testing.assert_close(combined, expected / 2 + .2 * wrong.diff_matrix.square().mean())
    combined.backward()
    assert all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None)
    assert model.source.weight.grad is None


def test_truth_deletion_preserves_gen_truth_negatives_and_padding():
    valid = torch.tensor([[True, True, True, False]]).expand(256, -1)
    correct = torch.tensor([[True, True, False, True]]).expand_as(valid)
    db = torch.tensor([[True, False, True, True]]).expand_as(valid)
    retained = truth_deleted_valid(valid, correct, db, generator=torch.Generator().manual_seed(8))
    torch.testing.assert_close(retained[:, 1:], valid[:, 1:])
    assert 0.23 < (~retained[:, 0]).float().mean() < 0.37
    with pytest.raises(ValueError, match="aligned"):
        truth_deleted_valid(valid, correct[:, :2], db)


def test_confidence_is_optional_source_free_and_permutation_equivariant():
    from casmi.specworld.judge import confidence_score

    v1, mol, spec, phys = _fixture()
    v2 = ComplexJudge(v1.cfg, confidence=True, tanimoto_confidence=True).eval()
    missing, unknown = v2.load_state_dict(v1.state_dict(), strict=False)
    assert missing == ["confidence.weight", "confidence.bias"]
    assert not unknown

    perm = torch.tensor([4, 0, 6, 3, 1, 5, 2])
    reordered, reordered_physics = _select(mol, phys, perm)
    source = torch.ones(2, 7, 3) * 2.
    centrality = torch.linspace(.1, .7, 7).expand(2, -1)
    with torch.no_grad():
        v2.source.weight.fill_(.5)
        exact = v1(mol, spec, phys)
        conf = v2(mol, spec, phys, source, morgan_centrality=centrality)
        equiv = v2(reordered, spec, reordered_physics, morgan_centrality=centrality[:, perm])
        source_free = v2(mol, spec, phys)
    assert exact.pred_tanimoto is None and exact.pred_exact_match is None
    torch.testing.assert_close(exact.spec_logits, conf.spec_logits, rtol=0, atol=0)
    torch.testing.assert_close(exact.p_absent, conf.p_absent, rtol=0, atol=0)
    assert conf.pred_tanimoto is not None and conf.pred_exact_match is not None
    torch.testing.assert_close(conf.pred_tanimoto[:, perm], equiv.pred_tanimoto, rtol=0, atol=0)
    torch.testing.assert_close(conf.pred_exact_match[:, perm], equiv.pred_exact_match, rtol=0, atol=0)
    torch.testing.assert_close(conf.pred_tanimoto, (conf.pred_tanimoto_residual + centrality).clamp(0., 1.))
    torch.testing.assert_close(conf.pred_tanimoto_residual[:, perm], equiv.pred_tanimoto_residual, rtol=0, atol=0)
    assert source_free.pred_tanimoto is None
    torch.testing.assert_close(confidence_score(conf), conf.spec_logits + conf.pred_exact_match)
    torch.testing.assert_close(confidence_score(conf), confidence_score(source_free), rtol=0, atol=0)
    conf.validate(2, 7, 4, atol=0)
    with pytest.raises(ValueError, match="finite values"):
        replace(conf, pred_tanimoto=conf.pred_tanimoto + 1.).validate(2, 7, 4)
    with pytest.raises(ValueError, match="requires a fitted"):
        confidence_score(exact)


def test_confidence_loss_matches_dense_detached_targets_and_wrong_spectrum_null():
    from casmi.specworld.contracts import JudgeOut

    scores = torch.tensor([[.5, 1.2, -torch.inf], [-torch.inf, -torch.inf, -torch.inf]])
    absent = torch.zeros(2)
    positive = torch.tensor([[False, True, False], [False, False, False]])
    similarity = torch.tensor([[-.25, .42, float("nan")], [float("nan")] * 3], requires_grad=True)
    real_struct = torch.tensor([[-.3, .2, 0.], [0., 0., 0.]], requires_grad=True)
    real_exact = torch.tensor([[.2, .6, 0.], [0., 0., 0.]], requires_grad=True)
    wrong_struct = torch.tensor([[.3, .2, 0.], [0., 0., 0.]], requires_grad=True)
    wrong_exact = torch.tensor([[.1, .4, 0.], [0., 0., 0.]], requires_grad=True)
    diff = torch.zeros(2, 2, 2)
    ix = torch.zeros(2, 2, dtype=torch.long)
    out = JudgeOut(scores, scores, absent, absent, diff, ix,
                   pred_exact_match=real_exact, pred_tanimoto_residual=real_struct)
    wrong = replace(out, pred_tanimoto_residual=wrong_struct, pred_exact_match=wrong_exact)
    ce = complex_judge_loss(out, positive, confidence_weight=0., confidence_swap_weight=0.)
    with pytest.raises(ValueError, match="matched wrong-spectrum"):
        complex_judge_loss(out, positive, tanimoto_residual_target=similarity)
    exact_only = complex_judge_loss(out, positive, perm=wrong, tanimoto_residual_target=similarity * torch.nan)
    exact_loss = (.2**2 + (.6 - 1.)**2 + .1**2 + .4**2) / 2.
    torch.testing.assert_close(exact_only, ce + exact_loss)
    isolate = torch.autograd.grad(exact_only, (real_struct, wrong_struct), allow_unused=True)
    assert isolate == (None, None)
    loss = complex_judge_loss(
        out, positive, perm=wrong, tanimoto_residual_target=similarity, tanimoto_residual_weight=1.,
    )
    dense = ((-.3 + .25)**2 + (.2 - .42)**2 + .2**2 + (.6 - 1.)**2) / 2.
    null = (.3**2 + .2**2 + .1**2 + .4**2) / 2.
    torch.testing.assert_close(loss, ce + dense + null)
    loss.backward()
    assert similarity.grad is None
    assert real_struct.grad[0, :2].lt(0).all()
    assert real_exact.grad[0, 0] > 0 and real_exact.grad[0, 1] < 0
    assert wrong_struct.grad[0, :2].gt(0).all()
    assert wrong_exact.grad[0, :2].gt(0).all()
    assert torch.count_nonzero(real_struct.grad[1]) == 0


def test_default_confidence_has_one_exact_projection():
    v1, mol, spec, phys = _fixture()
    exact_judge = ComplexJudge(v1.cfg, confidence=True)
    out = exact_judge(mol, spec, phys)
    assert exact_judge.confidence.out_features == 1
    assert out.pred_tanimoto is None and out.pred_tanimoto_residual is None
    assert out.pred_exact_match.shape == mol.cand_valid.shape
    loss = complex_judge_loss(out, mol.cand_valid, perm=out)
    loss.backward()
    assert exact_judge.confidence.weight.grad.abs().sum() > 0.


@pytest.mark.parametrize(("confidence", "null_weight"), [(False, 0.), (True, 0.), (True, 1.)])
def test_compact_component_wrong_views_preserve_judge_loss(monkeypatch, confidence, null_weight):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts.specworld.train_judge import JudgeBatch, Objective

    model, mol, spec, phys = _fixture()
    if confidence:
        model = ComplexJudge(model.cfg, confidence=True).eval()
    keep = mol.cand_valid.clone()
    keep[1, 0] = False
    correct = torch.arange(keep.shape[1]).eq(1).expand_as(keep)
    wrong_valid = torch.zeros_like(keep)
    wrong_valid[1] = True
    wrong_spec = replace(spec, h_peak=spec.h_peak.flip(1))
    wrong_phys = replace(phys, peak_residual=phys.peak_residual.flip(-1))
    source = torch.zeros(*keep.shape, 3)
    full = JudgeBatch(mol, spec, phys, correct, mol.cand_valid, source, wrong_spec, wrong_phys, wrong_valid)
    compact = replace(full, wrong_rows=torch.tensor([1]), wrong_valid=wrong_valid[1:])
    compact = replace(compact, **{
        attr: replace(view, **{field.name: getattr(view, field.name)[1:] for field in fields(view)
                              if getattr(view, field.name) is not None})
        for attr, view in (("wrong_spec", wrong_spec), ("wrong_physics", wrong_phys))
    })
    obj = Objective(model, pair_weight=.5, confidence=confidence, stage_a_null_weight=null_weight)
    full_loss = obj(full, keep, correct)
    loss = obj(compact, keep, correct)
    torch.testing.assert_close(loss, full_loss, atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize("active", [False, True])
def test_swap_loss_matches_gathered_reference(active):
    model, mol, spec, phys = _fixture()
    right = model(mol, spec, phys)
    correct = torch.zeros_like(right.spec_logits, dtype=torch.bool)
    correct[:, 0] = True
    scores = torch.tensor([[.5, -.25, -torch.inf], [-torch.inf, -torch.inf, -torch.inf]], requires_grad=True)
    if not active:
        scores = scores.masked_fill(torch.tensor([[False, True, False], [False, False, False]]), -torch.inf)
    pairs = torch.arange(8, dtype=torch.bfloat16).reshape(2, 2, 2).requires_grad_()
    perm = replace(right, spec_logits=scores, diff_matrix=pairs)
    base = complex_judge_loss(right, correct)
    expected = base + .0 * pairs.sum()
    if active:
        expected = (base + .8 * pairs[:1].square().mean()
                    + 1.2 * (scores[0, :2].logsumexp(0) - scores[0, :2].mean() - torch.tensor(2.).log()))
    actual = complex_judge_loss(right, correct, perm=perm, pair_weight=.8, swap_weight=1.2)
    torch.testing.assert_close(actual, expected)
    dp, ds = torch.autograd.grad(actual, (pairs, scores), retain_graph=True)
    dp_ref, ds_ref = torch.autograd.grad(expected, (pairs, scores), allow_unused=True)
    torch.testing.assert_close(dp, dp_ref)
    torch.testing.assert_close(ds, torch.zeros_like(ds) if ds_ref is None else ds_ref)


def test_stage_a_null_targets_observed_exactness_and_shuffled_zero(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model, mol, spec, phys = _fixture()
    out = model(mol, spec, phys)
    correct = torch.zeros_like(mol.cand_valid)
    correct[:, 0] = True
    right = torch.zeros_like(out.spec_logits)
    wrong = torch.zeros_like(out.spec_logits)
    wrong[:, -1] = -torch.inf
    right.requires_grad_()
    wrong.requires_grad_()
    no_null = complex_judge_loss(out, correct, perm=out)
    compiled = torch.compile(complex_judge_loss, backend="eager", fullgraph=True)
    loss = compiled(
        out, correct, perm=out, stage_a=right, perm_stage_a=wrong, stage_a_null_weight=1.,
    )
    torch.testing.assert_close(loss - no_null, loss.new_tensor(.5))
    right_grad, wrong_grad = torch.autograd.grad(loss, (right, wrong))
    assert (right_grad[:, 0] < 0.).all() and (right_grad[:, 1:] > 0.).all()
    assert (wrong_grad[:, :-1] > 0.).all() and (wrong_grad[:, -1] == 0.).all()
    with pytest.raises(ValueError, match="aligned right and wrong"):
        complex_judge_loss(out, correct, stage_a=right, stage_a_null_weight=1.)


def test_isodiff_interaction_distinguishes_atoms_with_identical_peak_attention():
    legacy, mol, spec, phys = _fixture(k=2)
    variant = ComplexJudge(legacy.cfg, isodiff_atom_interaction=True).eval()
    with torch.no_grad():
        for layer in legacy.cross:
            layer.q.weight.zero_()
    variant.load_state_dict(legacy.state_dict())
    wl = torch.arange(2)[None, :, None, None].expand_as(mol.wl_hash)
    mol = replace(mol, wl_hash=wl)
    phys = replace(phys, **{
        field.name: value[:, :1].expand_as(value)
        for field in fields(phys) if (value := getattr(phys, field.name)) is not None
    })
    old = legacy(mol, spec, phys)
    assert old.diff_matrix.count_nonzero() == 0
    new = variant(mol, spec, phys)
    new.validate(2, 2, 2, atol=0.)
    assert new.diff_matrix.abs().amax() > 1.e-4
    reordered, reorder_phys = _select(mol, phys, torch.tensor([1, 0]))
    swapped = variant(reordered, spec, reorder_phys)
    torch.testing.assert_close(swapped.spec_logits, new.spec_logits.flip(-1), atol=0, rtol=0)
    truth = torch.tensor([[True, False], [True, False]])
    _isodiff_ranking_loss(new, truth).backward()
    assert variant.motif[-1].weight.grad.norm() > 0.

    # Only the second candidate has unique WL motifs in this empty view.
    one_sided = mol.wl_hash.clone()
    one_sided[:, 1, 0] = one_sided[:, 0, 0]
    empty = replace(spec, peak_valid=torch.zeros_like(spec.peak_valid))
    null = variant(replace(mol, wl_hash=one_sided), empty, phys)
    assert null.diff_valid.any()
    assert null.diff_matrix.count_nonzero() == 0
