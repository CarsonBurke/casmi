from dataclasses import replace

import pytest
import torch

from casmi.specworld.contracts import MolBatch, SpecAnalogBatch, SpecWorldConfig
from casmi.specworld.retrieve import retrieval_loss, retrieve, score_slots
from casmi.specworld.trunk import MolTrunk, SpecAnalogTrunk

CFG = SpecWorldConfig(d_model=32, n_heads=4, mol_layers=1, spec_layers=1, k_slots=3, d_slot=8, dropout=0)


def molecules():
    atom = torch.arange(2 * 3 * 9).reshape(1, 2, 3, 9).float() / 25
    return MolBatch(
        atom, torch.tensor([[[True, True, True], [True, False, False]]]),
        torch.tensor([[[[0, 1, 0], [1, 0, 2], [0, 2, 0]], [[0, 0, 0], [0, 0, 0], [0, 0, 0]]]]),
        torch.zeros(1, 2, 3, 3, dtype=torch.long),
        torch.ones(1, 2, dtype=torch.bool), torch.zeros(1, 2, dtype=torch.long),
        frag_mask=torch.tensor([[[[True, True, False]], [[True, False, False]]]]),
    )


def spectrum():
    return SpecAnalogBatch(
        peak_mz=torch.tensor([[50., 72., 88., float("nan")]], dtype=torch.float64),
        peak_intensity=torch.tensor([[1., .75, .5, float("nan")]]),
        peak_scan_id=torch.tensor([[0, 0, 1, -1]]),
        peak_valid=torch.tensor([[True, True, True, False]]),
        scan_adduct=torch.tensor([[0, 1]]),
        scan_ce=torch.tensor([[[20., 40., 60.], [float("nan")] * 3]]),
        scan_pmz=torch.tensor([[120., 125.]], dtype=torch.float64),
        scan_polarity=torch.tensor([[1, -1]]),
    )


def test_molecule_permutation_and_fragments():
    model = MolTrunk(CFG).eval()
    batch = molecules()
    state = model(batch)
    state.validate(CFG)
    torch.testing.assert_close(state.h_frag[0, 0, 0], state.h_atom[0, 0, :2].mean(0))
    cand = torch.tensor([1, 0])
    atom = torch.tensor([2, 0, 1])
    shuffled = replace(
        batch, atom_feat=batch.atom_feat[:, cand][:, :, atom], atom_mask=batch.atom_mask[:, cand][:, :, atom],
        bond_type=batch.bond_type[:, cand][:, :, atom][:, :, :, atom], wl_hash=batch.wl_hash[:, cand][:, :, atom],
        cand_valid=batch.cand_valid[:, cand], formula_id=batch.formula_id[:, cand],
        frag_mask=batch.frag_mask[:, cand][..., atom],
    )
    other = model(shuffled)
    torch.testing.assert_close(other.h_atom, state.h_atom[:, cand][:, :, atom])
    torch.testing.assert_close(other.psi_slots, state.psi_slots[:, cand])
    torch.testing.assert_close(other.h_frag, state.h_frag[:, cand])
    masked = model(replace(batch, cand_valid=torch.tensor([[True, False]])))
    assert masked.h_atom[0, 1].count_nonzero() == masked.psi_slots[0, 1].count_nonzero() == 0


def test_peak_permutation_missing_analogs_and_padding():
    model = SpecAnalogTrunk(CFG).eval()
    batch = spectrum()
    state = model(batch)
    state.validate(CFG)
    assert torch.isfinite(state.h_peak).all()
    assert state.analog_atom_shift is None
    torch.testing.assert_close(state.peak_shift_ev[..., 3], batch.peak_valid.float())
    index = torch.tensor([3, 1, 0, 2])
    other = model(replace(batch, **{
        name: getattr(batch, name)[:, index]
        for name in ("peak_mz", "peak_scan_id", "peak_valid", "peak_intensity")
    }))
    torch.testing.assert_close(other.h_peak, state.h_peak[:, index])
    torch.testing.assert_close(other.h_query, state.h_query)
    no_peaks = model(replace(batch, peak_valid=torch.zeros_like(batch.peak_valid)))
    assert no_peaks.h_query.count_nonzero() == no_peaks.phi_query.count_nonzero() == 0


def test_zero_and_delta_shift_localization():
    model = SpecAnalogTrunk(CFG).eval()
    batch = replace(
        spectrum(), analog_peak_mz=torch.tensor([[[50., 62.], [88., 72.]]]),
        analog_peak_int=torch.ones(1, 2, 2), analog_pmz=torch.tensor([[110., 120.]]),
        analog_valid=torch.tensor([[True, False]]), analog_h_atom=torch.randn(1, 2, 2, CFG.d_model),
        analog_atom_mask=torch.tensor([[[True, False], [True, True]]]),
    )
    state = model(batch)
    torch.testing.assert_close(
        state.peak_shift_ev[0],
        torch.tensor([[1., 0., 1., 0.], [0., 1., 1., 0.], [0., 0., 0., 1.], [0., 0., 0., 0.]]),
    )
    torch.testing.assert_close(state.analog_atom_shift, torch.tensor([[[.75 / 2.25, 0.], [0., 0.]]]))
    other = model(replace(batch, analog_adduct=torch.tensor([[1, 0]])))
    assert other.peak_shift_ev[0, :2, :3].count_nonzero() == 0
    assert other.analog_atom_shift.count_nonzero() == 0
    absent = model(replace(batch, analog_valid=torch.zeros(1, 2, dtype=torch.bool)))
    torch.testing.assert_close(absent.h_peak, model(spectrum()).h_peak)
    assert absent.analog_atom_shift.count_nonzero() == 0


def test_fit_gradients_and_unsafe_wrong_cells():
    mol, spec = MolTrunk(CFG), SpecAnalogTrunk(CFG)
    graph = mol(molecules())
    views = spec(spectrum())
    scores = retrieve(graph, views, chunk_size=1)
    wrong = torch.tensor([[1., 10.], [5., 200.]], requires_grad=True)
    loss, _, anti = retrieval_loss(
        scores.expand(2, -1), torch.tensor([0, 0]), wrong, torch.tensor([[True, True], [True, False]]),
    )
    loss.backward()
    assert anti > 0 and wrong.grad[1].count_nonzero() == 0
    for p in (mol.atom_proj.weight, mol.slot_query, spec.phi.weight, spec.peak_proj.weight):
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def test_exact_whole_slice_chunk_bound(monkeypatch):
    phi = torch.randn(1, 13, 8)
    w = torch.rand(1, 13).softmax(-1)
    slots = torch.randn(1, 25000, 3, 8)
    reference = (torch.einsum("bpd,bksd->bksp", phi, slots).logsumexp(2) * w[:, None]).sum(-1)
    bmm = torch.bmm
    widths = []

    def checked(block, query):
        widths.append(block.size(1))
        return bmm(block, query)

    monkeypatch.setattr(torch, "bmm", checked)
    result = score_slots(phi, w, slots, chunk_size=256)
    torch.testing.assert_close(result, reference, atol=2e-6, rtol=2e-6)
    assert max(widths) == 256 * 3 and sum(widths) == 25000 * 3
    assert score_slots(phi, w, slots[:, :0]).shape == (1, 0)


def test_input_contracts():
    with pytest.raises(ValueError, match="bond_type"):
        replace(molecules(), bond_type=torch.zeros(1, 2, 3, 3)).validate()
    with pytest.raises(ValueError, match="frag_valid"):
        replace(molecules(), frag_valid=torch.ones(1, 2, dtype=torch.bool)).validate()
    with pytest.raises(ValueError, match="scan_ce"):
        replace(spectrum(), scan_ce=torch.ones(1, 2, 2)).validate()
    with pytest.raises(ValueError, match="analog peaks require"):
        replace(spectrum(), analog_peak_mz=torch.ones(1, 2, 4)).validate()


def test_sampled_stage1_objective_excludes_empty_graph():
    from scripts.specworld.train_stage1 import Stage1

    batch = molecules()
    masks = batch.atom_mask.flatten(0, 1).clone()
    masks[1] = False
    out = MolTrunk(CFG)(replace(batch, atom_mask=masks.unsqueeze(0)))
    assert not out.cand_valid[0, 1]
    assert torch.isneginf(retrieve(out, SpecAnalogTrunk(CFG)(spectrum()))[0, 1])

    views = spectrum()
    spectral = tuple(getattr(views, name) for name in (
        "peak_mz", "peak_intensity", "peak_scan_id", "peak_valid",
        "scan_adduct", "scan_ce", "scan_pmz", "scan_polarity",
    ))
    model = Stage1(CFG, 2, .25)
    loss, rank, anti = model(
        batch.atom_feat.flatten(0, 1), batch.bond_type.flatten(0, 1), batch.atom_mask.flatten(0, 1),
        torch.tensor([[0, 1]]), batch.cand_valid, torch.zeros_like(batch.cand_valid), torch.zeros(0, dtype=torch.long), *spectral,
    )
    assert anti == 0 and loss == rank
    loss.backward()
    assert torch.isfinite(model.mol.atom_proj.weight.grad).all()


def test_formula_drawing_dedup_and_ties():
    import numpy as np

    from scripts.specworld.evaluate_stage1 import rank_slice

    scores = np.asarray([1., 2., 3., 3., 4.], dtype=np.float32)
    identities = np.asarray([0, 1, 0, 2, 3])
    better, tied, rr = rank_slice(scores, identities, 4, 0)
    assert (better, tied) == (1, 1)
    assert rr == pytest.approx((1 / 2 + 1 / 3) / 2)
    assert rank_slice(scores, identities, 4, -1) == (None, 0, 0.)


def test_v2_derangement_distinct_keys_and_formulas():
    import numpy as np

    from scripts.specworld.core_v2 import derangement

    key = np.asarray(["a", "b", "c", "d"])
    form = np.asarray(["F1", "F1", "F2", "F3"])
    mass = np.asarray([100., 100., 100.01, 101.])
    donor = derangement(key, form, mass, np.zeros(4))
    assert sorted(donor) == list(range(4))
    assert np.all(key[donor] != key) and np.all(form[donor] != form)
    with pytest.raises(ValueError, match="derangement"):
        derangement(key, np.repeat("F1", 4), mass, np.zeros(4))


def test_v2_rank_penalty_detaches_right_and_excludes_invalid_cells():
    from scripts.specworld.core_v2 import null_rank_penalty

    right = torch.tensor([[1., 0., -1., 7.]], requires_grad=True)
    wrong = torch.tensor([[.4, .2, -.1, 99.]], requires_grad=True)
    safe = torch.tensor([[True, True, True, False]])
    high = null_rank_penalty(right, wrong, safe)
    low = null_rank_penalty(right, wrong / 1.2, safe)
    torch.testing.assert_close(high, low)
    high.backward()
    assert right.grad is None
    assert wrong.grad[0, 0] > 0 and wrong.grad[0, 3] == 0


def test_v2_analog_objective_feeds_both_trunks():
    from scripts.specworld.core_v2 import CompetitiveStage1

    batch = molecules()
    inputs = spectrum()
    spectrum_fields = tuple(getattr(inputs, name).repeat(2, *([1] * (getattr(inputs, name).ndim - 1)))
                            for name in ("peak_mz", "peak_intensity", "peak_scan_id", "peak_valid",
                                         "scan_adduct", "scan_ce", "scan_pmz", "scan_polarity"))
    analogs = (torch.tensor([[[50., 62.]], [[50., 62.]]]), torch.ones(2, 1, 2),
               torch.tensor([[110.], [110.]]), torch.ones(2, 1, dtype=torch.bool), torch.zeros(2, 1, dtype=torch.long))
    model = CompetitiveStage1(CFG, 2, .5)
    loss, rank, anti = model(
        batch.atom_feat.flatten(0, 1), batch.bond_type.flatten(0, 1), batch.atom_mask.flatten(0, 1),
        torch.tensor([[0, 1], [1, 0]]), torch.zeros(2, 1, dtype=torch.long), torch.tensor([1, 0]),
        torch.ones(2, 2, dtype=torch.bool), *spectrum_fields, *analogs,
    )
    assert torch.isfinite(loss) and rank > 0 and anti > 0
    loss.backward()
    assert model.mol.atom_proj.weight.grad.abs().sum() > 0
    assert model.spec.analog_key_value.weight.grad.abs().sum() > 0
    assert model.spec.shift_proj.weight.grad.abs().sum() > 0


def test_scaled_cosine_scores_are_radially_invariant_and_match_cached_slots():
    from casmi.specworld.retrieve import CosineSlots

    readout = CosineSlots(initial_scale=8.)
    phi = torch.randn(1, 3, 8)
    psi = torch.randn(1, 4, 2, 8)
    weight = torch.full((1, 3), 1 / 3)
    scale = readout.scale()
    ref = (torch.einsum("bpd,bksd->bksp", readout.unit(phi), readout.unit(psi)) * scale).logsumexp(2).mean(-1)
    actual = score_slots(readout.unit(phi * 0.1), weight, readout.unit(psi * 30), scale=scale, chunk_size=2)
    cached = score_slots(readout.unit(phi), weight, readout.unit(psi).half(), scale=scale, chunk_size=1)
    torch.testing.assert_close(actual, ref)
    torch.testing.assert_close(cached, ref, atol=.002, rtol=.001)
    actual.mean().backward()
    assert readout.raw_scale.grad.abs() > 0
    with torch.no_grad():
        readout.raw_scale.fill_(-100)
    assert readout.scale() >= 2


def test_relative_null_variance_detaches_reference_and_masks_padded_scores():
    from casmi.specworld.retrieve import relative_null_penalty

    right = torch.tensor([[3., 1., -torch.inf], [0., 0., -torch.inf]], requires_grad=True)
    wrong = torch.tensor([[2., 1., -torch.inf], [.5, 0., -torch.inf]], requires_grad=True)
    mask = torch.tensor([[True, True, False], [True, True, False]])
    penalty, rv, nv = relative_null_penalty(right, wrong, mask)
    torch.testing.assert_close(rv, torch.tensor([1., 0.]))
    torch.testing.assert_close(nv, torch.tensor([.25, .0625]))
    assert penalty.item() == pytest.approx(torch.log1p(torch.tensor(.25)).item())
    penalty.backward()
    assert right.grad is None
    assert torch.isfinite(wrong.grad).all()
    assert wrong.grad[:, 2].count_nonzero() == 0


def test_load_joint_checkpoint_reads_only_strict_trunks():
    from dataclasses import asdict

    from scripts.specworld.evaluate_stage1 import JOINT_FORMAT, checkpoint_trunks

    mol, spec = MolTrunk(CFG), SpecAnalogTrunk(CFG, n_adducts=2)
    checkpoint = {
        "format": JOINT_FORMAT, "config": asdict(CFG), "adduct_vocab": {"positive": 0, "negative": 1},
        "model": {**{f"mol_trunk.{k}": v for k, v in mol.state_dict().items()},
                  **{f"spec_trunk.{k}": v for k, v in spec.state_dict().items()},
                  "judge.unrecognized_downstream_head": torch.ones(1)},
    }
    cfg, restored_mol, restored_spec, cosine = checkpoint_trunks(checkpoint)
    assert cfg == CFG and cosine is None
    torch.testing.assert_close(restored_mol(molecules()).psi_slots, mol(molecules()).psi_slots)
    torch.testing.assert_close(restored_spec(spectrum()).phi_query, spec(spectrum()).phi_query)
    del checkpoint["model"]["mol_trunk.atom_proj.bias"]
    with pytest.raises(RuntimeError, match="Missing key"):
        checkpoint_trunks(checkpoint)


def test_catalogue_pair_codes_match_packed_disconnected_graph():
    import numpy as np

    from scripts.specworld.evaluate_stage1 import _fill_catalogue

    feat = np.zeros((1, 4, 9), np.int8)
    code = np.zeros((1, 4, 4), np.uint8)
    mask = np.zeros((1, 4), bool)
    _fill_catalogue(np.array([0]), np.array([0, 4]), np.zeros((4, 9), np.int8),
                    np.array([0, 2]), np.array([[0, 1], [1, 2]], np.uint8),
                    np.array([[1], [2]], np.int8), feat, code, mask, True)
    np.testing.assert_array_equal(code[0], [[0, 7, 12, 102], [7, 0, 8, 102], [12, 8, 0, 102], [102, 102, 102, 0]])
    assert mask.all()


def test_null_covariance_has_no_radial_shrink_gradient():
    from casmi.specworld.retrieve import null_covariance_penalty

    right = torch.tensor([[2., 1., -1., -torch.inf]], requires_grad=True)
    wrong = torch.tensor([[.2, .3, -.5, -torch.inf]], requires_grad=True)
    safe = torch.tensor([[True, True, True, False]])
    loss, _, _ = null_covariance_penalty(right, wrong, safe)
    scaled, _, _ = null_covariance_penalty(right * 5, wrong * 0.01, safe)
    torch.testing.assert_close(loss, scaled)
    grad, = torch.autograd.grad(loss, wrong)
    assert grad[0, 3] == 0
    assert grad[0, :3].norm() > 0
    assert abs((grad[0, :3] * wrong[0, :3]).sum()) < 1e-6
    assert right.grad is None


def test_routed_slot_reference_removes_empirical_score_prior():
    from casmi.specworld.retrieve import CenteredSlotReadout

    readout = CenteredSlotReadout(8, 3)
    phi = torch.randn(5, 4, 8) + 3
    weights = torch.tensor([[.1, .2, 0, .7]]).expand(5, -1)
    features = readout.query_features(phi, weights)
    readout.reference.copy_(features.detach().mean(0))
    candidates = readout.molecules(torch.randn(1, 7, 3, 8)).expand(5, -1, -1, -1)
    uncentered = readout.score(features, candidates, readout.scale())
    centered = readout.center(features, weights)
    scores = readout.score(centered, candidates, readout.scale())
    assert uncentered.mean(0).abs().max() > .01
    torch.testing.assert_close(scores.mean(0), torch.zeros(7), atol=1e-6, rtol=0)
    torch.testing.assert_close(scores, uncentered - uncentered.mean(0), atol=2e-6, rtol=0)
    torch.testing.assert_close(
        centered[0], readout.center(readout.query_features(phi[:1], weights[:1]), weights[:1])[0],
    )
    order = torch.tensor([3, 1, 0, 2])
    torch.testing.assert_close(centered, readout.center(readout.query_features(phi[:, order], weights[:, order]),
                                                       weights[:, order]))
    assert readout.center(readout.query_features(phi, weights * 0), weights * 0).count_nonzero() == 0
    scores[0, 0].backward()
    assert readout.route.weight.grad.abs().sum() > 0


def test_centered_checkpoint_restores_reference():
    from dataclasses import asdict

    from casmi.specworld.retrieve import CenteredSlotReadout
    from scripts.specworld.core_v2 import CenteredCompetitiveStage1
    from scripts.specworld.evaluate_stage1 import FORMAT, checkpoint_trunks

    model = CenteredCompetitiveStage1(CFG, 2, .5)
    model.cosine.reference.fill_(.123)
    payload = {"format": FORMAT, "config": asdict(CFG), "adduct_vocab": {"positive": 0, "negative": 1},
               "arm": "centered", "model": model.state_dict()}
    _, _, _, readout = checkpoint_trunks(payload)
    assert isinstance(readout, CenteredSlotReadout)
    torch.testing.assert_close(readout.reference, model.cosine.reference)
    torch.testing.assert_close(readout.route.weight, model.cosine.route.weight)
