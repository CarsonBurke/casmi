from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from casmi.specworld.contracts import MolState, PhysicsOut, SpecAnalogBatch, SpecAnalogState, SpecWorldConfig
from casmi.specworld.judge import (
    ComplexJudge,
    _competition,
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


def test_compact_component_wrong_views_preserve_judge_loss(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts.specworld.train_judge import JudgeBatch, Objective

    model, mol, spec, phys = _fixture()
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
    obj = Objective(model, pair_weight=.5)
    full_loss = obj(full, keep, correct)
    loss = obj(compact, keep, correct)
    torch.testing.assert_close(loss, full_loss, atol=1e-7, rtol=1e-6)


def test_judge_acquisition_padding_preserves_peak_features_and_domains(monkeypatch):
    from numpy import arange

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts.specworld.judge_panels import _acquisition
    from scripts.specworld.physics_data import Caps

    def batch(scans, width):
        scan = torch.arange(len(scans)).view(-1, 1)
        valid = torch.arange(width) < torch.tensor([[2], [3]])
        mass = torch.arange(1., (len(scans) * width) + 1).view(len(scans), width)
        native = SpecAnalogBatch(
            mass, torch.ones_like(mass), torch.zeros_like(mass, dtype=torch.long),
            valid, scan, torch.zeros(2, 1, 3), torch.ones(2, 1), torch.ones_like(scan),
            scan_domain=scan + 1,
        )
        return native, torch.zeros(2, 1, 16), torch.ones_like(scan), native.scan_ce, mass[..., None].expand(-1, -1, 14)

    spectra = SimpleNamespace(batch=batch, peak_width=lambda _: 3)
    native, _, _, _, features = _acquisition(SimpleNamespace(spectra=spectra), arange(2), Caps())
    assert native.peak_valid.sum() == 5
    torch.testing.assert_close(native.peak_scan_id[0, :5], torch.tensor([0, 0, 1, 1, 1]))
    torch.testing.assert_close(native.scan_domain, torch.tensor([[1, 2]]))
    torch.testing.assert_close(features[..., 0], native.peak_mz)
    assert torch.count_nonzero(features.masked_fill(native.peak_valid[..., None], 0.)) == 0
