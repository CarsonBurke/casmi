from unittest.mock import patch

import torch

from casmi.specworld.contracts import SpecAnalogState
from casmi.specworld.discrete_generator import MASK_BOND, MASK_CHARGE, DiscretePairformer


def _inputs():
    elements = torch.tensor([[6, 6, 6, 8], [6, 6, 8, 0]])
    formula = torch.zeros(2, 16, dtype=torch.long)
    formula[:, :2] = torch.tensor([[3, 6], [2, 6]])
    formula[:, 3] = 1
    bonds = torch.zeros(2, 4, 4, dtype=torch.long)
    i, j = torch.tensor([0, 1, 2]), torch.tensor([1, 2, 3])
    bonds[0, i, j] = bonds[0, j, i] = 1
    bonds[1, i[:2], j[:2]] = bonds[1, j[:2], i[:2]] = 1
    charges = torch.full_like(elements, 2)
    return elements, formula, bonds, charges


def _model():
    return DiscretePairformer(width=32, pair_width=16, layers=2, triangle_rank=4, spec_dim=32, posterior_bits=16)


def test_all_edge_triangle_model_trains_and_reaches_nonbridge_pairs():
    model = _model()
    elements, formulas, bonds, charges = _inputs()
    condition = model.condition(elements, formulas)
    assert condition.bonds[0, 0, 3] == MASK_BOND
    loss = model.objective(bonds, charges, condition)
    assert loss.isfinite()
    loss.backward()
    assert model.blocks[0].tri_input.weight.grad.abs().sum() > 0
    _, edge = model(condition.bonds, condition.charges, torch.zeros(2), condition)
    assert edge.shape == (2, 4, 4, 4)
    assert edge[0, 0, 3].isfinite().all()
    torch.testing.assert_close(edge, edge.transpose(1, 2))


def test_donor_dropout_recovers_formula_only_and_removes_anchor():
    model = _model().eval()
    elements, formulas, bonds, charges = _inputs()
    p = 5
    zeros = torch.zeros
    spec = SpecAnalogState(
        torch.randn(2, p, 32), torch.randn(2, 32), zeros(2, p, 16), torch.randn(2, p, 4),
        torch.ones(2, p, dtype=torch.bool), zeros(2, p), zeros(2, p), zeros(2),
    )
    plain = model.condition(elements, formulas)
    use = torch.tensor([True, False])
    conditional = model.condition(
        elements, formulas, spec=spec, posterior=torch.rand(2, 16), donor_elements=elements[:, None],
        donor_bonds=bonds[:, None], donor_charges=charges[:, None], donor_hydrogens=charges[:, None],
        donor_to_query=torch.arange(4).expand(2, 1, -1), bridge_bonds=bonds, bridge_charges=charges,
        spectrum_valid=use, posterior_valid=use, analog_valid=use,
    )
    assert not torch.equal(conditional.atoms[0], plain.atoms[0])
    torch.testing.assert_close(conditional.atoms[1], plain.atoms[1])
    assert conditional.bonds[0, 0, 1] == 1
    assert conditional.bonds[1, 0, 1] == MASK_BOND
    assert conditional.charges[1, 0] == MASK_CHARGE
    assert conditional.bonds[1, 0, 3] == conditional.charges[1, 3] == 0


def test_paired_draws_use_three_whole_graph_evaluations():
    model = _model().eval()
    elements, formulas, *_ = _inputs()
    condition = model.condition(elements, formulas)
    with patch.object(model, "forward", wraps=model.forward) as denoise:
        charge, bond = model.sample(condition, draws=5, generator=torch.Generator().manual_seed(6))
        assert denoise.call_count == 3
    again = model.sample(condition, draws=5, generator=torch.Generator().manual_seed(6))
    assert charge.shape == (2, 5, 4, 5)
    assert bond.shape == (2, 5, 4, 4, 4)
    torch.testing.assert_close(charge, again[0])
    torch.testing.assert_close(bond, again[1])
    assert not torch.equal(bond[:, 0], bond[:, 1])


def test_discrete_editor_issues_an_off_menu_ring_into_joint_scoring():
    from dataclasses import replace

    from test_specworld_e2e import _synthetic_inputs
    from test_specworld_generator import _config, _cycle

    from casmi.chem import metric_key
    from casmi.specworld.data import pack_smiles_to_molbatch
    from casmi.specworld.discrete_editor import DiscreteDonors, DiscreteSpecWorldGenerator
    from casmi.specworld.editor_graph import build_editor_actions, pack_proposal, product_formula
    from casmi.specworld.model import DiscreteStructureInputs, SpecWorld
    from casmi.specworld.substructure import FrozenSubstructure

    cfg = _config()
    core = DiscretePairformer(width=32, pair_width=16, layers=2, triangle_rank=4, spec_dim=32).eval()
    trunk = FrozenSubstructure(cfg, n_adducts=16).eval().requires_grad_(False)
    generator = DiscreteSpecWorldGenerator(core)
    world = SpecWorld(cfg, n_adducts=16, physics_width=16, editor=generator, spec_trunk=trunk)
    _, spectrum, chemistry = _synthetic_inputs(cfg, b=2, k=2)
    drawings = [["CCO", "C=CCCCC"]] * 2
    db, counts = pack_smiles_to_molbatch(drawings, torch.zeros(2, 2, dtype=torch.long).numpy())
    formulas = [["C6H12"], ["C6H12"]]
    keys = [{metric_key(smiles) for smiles in row} for row in drawings]
    assert metric_key("C1CCCCC1") not in {move.key for move in build_editor_actions([drawings[0]], formulas[:1])[0]}
    elements, _, bonds, charges = _inputs()
    donors = DiscreteDonors(elements[:, None], bonds[:, None], charges[:, None], charges[:, None])
    inputs = DiscreteStructureInputs(formulas, [["C2H6O", "C6H12"]] * 2, keys, donors=donors)

    def ring_logits(bonds, charges, time, condition):
        charge = torch.nn.functional.one_hot(torch.full_like(charges, 2), 5).float() * 8
        edge = torch.nn.functional.one_hot(_cycle(6).expand_as(bonds), 4).float() * 8
        return charge, edge

    with (patch.object(core, "forward", side_effect=ring_logits) as denoise,
          patch.object(trunk, "_encode_query", wraps=trunk._encode_query) as encode,
          patch.object(trunk, "probabilities", wraps=trunk.probabilities) as posterior):
        out = world(db, spectrum, replace(chemistry, frag_counts=counts), generator_inputs=inputs, editor_trigger=0.)
        assert denoise.call_count == 3
        assert encode.call_count == posterior.call_count == 1
        assert posterior.call_args.args[1].shape == (2, 1, 16)
    proposal = out.edits
    assert proposal.valid.sum() == 2
    assert all(product_formula(row[0]) == "C6H12" for row in proposal.smiles)
    assert all(metric_key(row[0]) == metric_key("C1CCCCC1") for row in proposal.smiles)
    packed, _ = pack_proposal(proposal, formulas)
    assert (packed.source_feat == 0).all()
    assert out.judge.spec_logits[:, :3].isfinite().all()
