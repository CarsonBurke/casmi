"""Verify the editor's chemistry and shared-evidence interfaces."""

from dataclasses import replace

import pytest
import torch
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.chem import ELEMENTS, formula_vector, metric_key, parse_formula
from casmi.specworld.contracts import EditProposal, MolState, PhysicsOut, SpecAnalogState, SpecWorldConfig
from casmi.specworld.editor import SpecWorldEditor, pack_actions, score_proposals
from casmi.specworld.editor_graph import ACTION_DIM, EditorAction, build_editor_actions, pack_proposal
from casmi.specworld.judge import ComplexJudge
from casmi.specworld.physics import HybridFragPhysics, PhysicsChemistry
from casmi.specworld.trunk import MolTrunk

CFG = SpecWorldConfig(d_model=16, n_heads=2, d_slot=4, mol_layers=1, top_k_diff=2, dropout=0)
FORMULA = "C3H8O"


def counts(*formulas):
    return torch.tensor([formula_vector(parse_formula(f)).tolist() for f in formulas], dtype=torch.int16)


def spectrum():
    peaks = torch.zeros(1, 2, CFG.d_model)
    peaks[0, 0, 0] = 1
    peaks[0, 1, 0] = -1
    return SpecAnalogState(
        peaks, torch.zeros_like(peaks[:, 0]), torch.zeros(1, 2, CFG.d_slot),
        torch.zeros(1, 2, 4), torch.ones(1, 2, dtype=torch.bool),
        torch.tensor([[31., 45.]]), torch.full((1, 2), .5), torch.tensor([61.]),
        torch.zeros(1, 1, 4),
    )


def editor_fixture():
    spec = spectrum()
    h = torch.zeros(1, 1, 4, CFG.d_model)
    mol = MolState(
        h, h.mean(-2), torch.zeros(1, 1, CFG.k_slots, CFG.d_slot),
        torch.ones(1, 1, 4, dtype=torch.bool), torch.ones(1, 1, dtype=torch.bool),
        torch.zeros(1, 1, dtype=torch.long), torch.zeros(1, 1, 4, CFG.wl_radii, dtype=torch.long),
    )
    ll = torch.zeros(1, 1)
    per_peak = torch.zeros(1, 1, 2)
    physics = PhysicsOut(ll, ll, ll, per_peak, per_peak, torch.zeros(1, 1, 4), ll)
    a, b = "CCCO", "CC(C)O"
    options = [
        EditorAction(0, 0, 0, a, metric_key(a), (0.,) * ACTION_DIM),
        EditorAction(0, 1, 0, b, metric_key(b), (0.,) * ACTION_DIM),
    ]
    return spec, mol, physics, counts(FORMULA)[None], options


def test_atom_error_and_mapped_analog_shift_change_site():
    model = SpecWorldEditor(CFG)
    spec, mol, physics, formula, options = editor_fixture()
    actions = pack_actions([options], formula)
    first = replace(physics, atom_error=torch.tensor([[[4., 0., 0., 0.]]]))
    second = replace(physics, atom_error=torch.tensor([[[0., 4., 0., 0.]]]))
    assert model.action_logits(spec, mol, first, formula, actions=actions).argmax() == 0
    assert model.action_logits(spec, mol, second, formula, actions=actions).argmax() == 1

    shifted = replace(spec, analog_atom_shift=torch.tensor([[[0., 4., 0., 0.]]]))
    mapped = model.action_logits(shifted, mol, physics, formula, actions=actions,
                                 seed_analog_index=torch.tensor([[0]]), analog_atom_index=torch.tensor([[[1, 0, 2, 3]]]))
    assert mapped.argmax() == 0


def test_positive_peak_residual_changes_substituent_choice():
    model = SpecWorldEditor(CFG)
    spec, mol, physics, formula, options = editor_fixture()
    alternative = replace(options[1], atom_index=0, features=(*options[1].features[:-1], 1.))
    actions = pack_actions([[options[0], alternative]], formula)
    with torch.no_grad():
        model.peak_evidence.weight.zero_()
        model.residual_value.weight.zero_()
        for layer in (model.action[0], model.action[2], model.context):
            layer.weight.zero_()
            layer.bias.zero_()
        model.action[0].weight[0, -1] = 1
        model.action[2].weight[0, 0] = 1
        model.context.weight[0, -CFG.d_model] = 1
    first = replace(physics, peak_residual=torch.tensor([[[3., 0.]]]))
    second = replace(physics, peak_residual=torch.tensor([[[0., 3.]]]))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert model.action_logits(spec, mol, first, formula, actions=actions).argmax() == 1
        assert model.action_logits(spec, mol, second, formula, actions=actions).argmax() == 0


def test_site_mass_is_invariant_to_action_count_and_unsupported_rows_pad():
    model = SpecWorldEditor(CFG)
    spec, mol, physics, formula, options = editor_fixture()
    actions = pack_actions([[options[0], options[0], options[1]]], formula)
    p = model.action_logits(spec, mol, physics, formula, actions=actions).softmax(-1)
    torch.testing.assert_close(p[0, :2].sum(), p[0, 2])
    rollout = model.sample(spec, mol, physics, formula, actions=actions, draws=16,
                           generator=torch.Generator().manual_seed(1))
    assert rollout.valid.all()
    assert set(rollout.keys[0]) == {o.key for o in options}
    edited = rollout.proposals(16, incumbent_keys=[{options[0].key}])
    assert edited.valid.sum() == 1 and edited.smiles[0][0] == options[1].smiles
    unsupported = model.sample(spec, mol, physics, formula, actions=pack_actions([[]], formula), draws=16)
    assert not unsupported.valid.any() and (unsupported.log_probs == 0).all()
    assert not model(spec, mol, physics, counts("C4H10O")[None], actions=actions).valid.any()
    impostor = replace(options[0], smiles="CCO", key=metric_key("CCO"))
    assert not model(spec, mol, physics, formula, actions=pack_actions([[impostor]], formula)).valid.any()
    with pytest.raises(ValueError, match="invalid graph action"):
        pack_actions([[replace(options[0], key=impostor.key)]], formula)
    with pytest.raises(ValueError, match="integer counts"):
        model.action_logits(spec, mol, physics, formula.float(), actions=actions)


def test_graph_menu_exact_formula_valence_and_signed_delta():
    targets = [FORMULA, "C4H10O", "C2H6O", "C3H6O"]
    actions, = build_editor_actions([["CCCO"]], [targets])
    assert actions
    assert {action.formula_id for action in actions} >= {0, 1, 2}
    assert any(action.smiles == "CC(C)O" for action in actions if action.formula_id == 0)
    seed = counts(FORMULA)[0]
    for action in actions:
        value = Chem.MolFromSmiles(action.smiles)
        assert value is not None and len(Chem.GetMolFrags(value)) == 1
        assert CalcMolFormula(value) == targets[action.formula_id]
        assert action.key == metric_key(action.smiles)
        delta = counts(targets[action.formula_id])[0] - seed
        assert tuple(delta.tolist()) == tuple(action.features[:len(ELEMENTS)])


def test_generated_molecules_enter_one_physics_and_judge_bag():
    def proposal(smiles):
        n = len(smiles)
        return EditProposal([smiles], torch.zeros(1, n, dtype=torch.long),
                            torch.zeros(1, n), torch.ones(1, n, dtype=torch.bool))

    targets = [[FORMULA, "C4H10O"]]
    db, fragments = pack_proposal(proposal(["CCCO"]), targets, fragments=True)
    db = replace(db, source_feat=torch.tensor([[[1., 0., 0.]]]))
    chemistry = PhysicsChemistry(
        fragments, torch.zeros(1, 2, dtype=torch.long), torch.ones(1, 1, dtype=torch.int16),
        torch.tensor([[61.]], dtype=torch.float64), torch.zeros(1, 1, len(ELEMENTS), dtype=torch.int16),
    )
    trunk = MolTrunk(CFG)
    spec = spectrum()
    result = score_proposals(
        spec, proposal(["CC(C)O", "CCCCO"]), targets, db, trunk(db), chemistry, mol_trunk=trunk,
        physics=HybridFragPhysics(CFG, width=8), judge=ComplexJudge(CFG),
    )
    assert result.batch.atom_mask.sum(-1).tolist() == [[4, 4, 5]]
    assert result.batch.frag_valid.shape[-1] > db.frag_valid.shape[-1]
    assert result.batch.formula_id.tolist() == [[0, 0, 1]]
    assert result.batch.source_feat.tolist() == [[[1., 0., 0.], [0., 0., 0.], [0., 0., 0.]]]
    assert result.judge.spec_logits.shape == (1, 3)
    assert result.physics.peak_residual.shape == (1, 3, 2)
    assert torch.isfinite(result.judge.total_logits).all()


def test_policy_pass_rescores_same_actions_under_updated_weights():
    from scripts.specworld.train_editor import EditorInputs, rescore_rollout

    spec, mol, physics, formula, options = editor_fixture()
    physics = replace(physics, atom_error=torch.tensor([[[1., 0., 0., 0.]]]))
    editor = SpecWorldEditor(CFG)
    actions = pack_actions([options], formula)
    inputs = EditorInputs((10,), spec, mol, physics, actions)
    rollout = editor.sample(spec, mol, physics, formula, actions=actions, draws=16,
                            generator=torch.Generator().manual_seed(3))
    old_log_probs = rollout.log_probs.detach().clone()
    torch.testing.assert_close(rescore_rollout(editor, inputs, formula, rollout), old_log_probs)
    with torch.no_grad():
        editor.site_gains[0] += 2
    new_log_probs = rescore_rollout(editor, inputs, formula, rollout)
    first = rollout.indices.eq(0)
    assert first.any() and (~first).any()
    assert (new_log_probs[first] > old_log_probs[first]).all()
    assert (new_log_probs[~first] < old_log_probs[~first]).all()
    torch.testing.assert_close(rollout.log_probs, old_log_probs)
