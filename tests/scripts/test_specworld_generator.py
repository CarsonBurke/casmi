import json
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
from test_specworld_e2e import _synthetic_inputs

from casmi import receipt
from casmi.chem import metric_key
from casmi.specworld.contracts import SpecAnalogState, SpecWorldConfig
from casmi.specworld.data import pack_smiles_to_molbatch
from casmi.specworld.editor_graph import build_editor_actions, pack_proposal, product_formula
from casmi.specworld.generator import SpecWorldGenerator
from casmi.specworld.model import EditorProtocol, SpecWorld, WholeStructureInputs


def _config():
    return SpecWorldConfig(d_model=32, n_heads=4, mol_layers=1, spec_layers=1, judge_layers=1,
                           k_slots=4, d_slot=16, top_k_diff=4, dropout=0)


def _state(cfg, batch=1):
    peak = torch.randn(batch, 5, cfg.d_model)
    return SpecAnalogState(
        peak, peak.mean(1), torch.zeros(batch, 5, cfg.d_slot), torch.randn(batch, 5, 4),
        torch.ones(batch, 5, dtype=torch.bool), torch.ones(batch, 5), torch.ones(batch, 5), torch.ones(batch),
    )


def _cycle(n):
    bond = torch.zeros(n, n, dtype=torch.long)
    i = torch.arange(n)
    j = (i + 1) % n
    bond[i, j] = bond[j, i] = 1
    return bond


def _ring_decoder(cfg, bond=None):
    """Controlled decoder weights for the graph readout, without fitting to the fixture."""
    generator = SpecWorldGenerator(cfg, width=32, layers=2, latent_dim=8, max_atoms=8).eval()
    bonds = _cycle(6) if bond is None else bond
    n = len(bonds)
    with torch.no_grad():
        for p in generator.parameters():
            p.zero_()
        generator.slot.weight[:n, :n] = torch.eye(n)
        generator.last.weight.fill_(1)
        generator.atom_out.bias[2] = 5
        generator.bond_bias.fill_(-3)
        slots = generator.last(generator.slot.weight[:n])
        # The presence head scores each ring edge positively. Type ties choose single bonds.
        generator.bond_out.weight[:n] = torch.linalg.pinv(slots).T
        generator.bond_out.weight[80:80 + n] = (torch.linalg.pinv(slots) @ (20 * bonds.float())).T
    return generator


def test_one_pass_builds_a_whole_ring_outside_seed_edit_menu():
    cfg = _config()
    model = _ring_decoder(cfg)
    formulas = [["C6H12"]]
    moves = build_editor_actions([["C=CCCCC"]], formulas)
    target = metric_key("C1CCCCC1")
    assert target not in {move.key for move in moves[0]}

    with patch.object(model, "decode", wraps=model.decode) as decode:
        rollout = model.sample(_state(cfg), formulas, draws=48)
    assert decode.call_count == 1
    assert decode.call_args.args[0].shape[0] == 48
    assert rollout.keys == [[target] * 48]
    assert all(product_formula(smiles) == "C6H12" for smiles in rollout.smiles[0])
    proposal = rollout.proposals(24, torch.device("cpu"))
    packed, counts = pack_proposal(proposal, formulas, fragments=True)
    assert proposal.valid.sum() == packed.cand_valid.sum() == 1
    assert (proposal.seed_indices == -1).all()
    assert (packed.source_feat == 0).all()
    assert counts is not None
    assert packed.atom_mask[0, 0].sum() == 6


def test_sparse_invalid_and_valence_invalid_graphs_are_raw_misses():
    cfg = _config()
    impossible = torch.ones(6, 6, dtype=torch.long) - torch.eye(6, dtype=torch.long)
    model = _ring_decoder(cfg, impossible)
    rollout = model.sample(_state(cfg, batch=2), [["C6H12", "C6H14"], []], draws=16)
    assert not rollout.issued_indices(16).any()
    assert rollout.formula_ids[0].tolist() == [0, 1] * 8
    assert rollout.formula_ids[1].tolist() == [-1] * 16
    assert not _ring_decoder(cfg).sample(_state(cfg), [["C6H14"]], draws=1).keys[0][0]


def test_supervised_gradients_reach_shared_peaks_and_generator():
    cfg = _config()
    model = SpecWorldGenerator(cfg, width=32, layers=2, latent_dim=8)
    spec = _state(cfg)
    spec = replace(spec, h_peak=spec.h_peak.requires_grad_())
    formulas = torch.tensor([[6, 12] + [0] * 14])
    elements = torch.tensor([[6] * 6 + [0] * 2])
    bonds = torch.nn.functional.pad(_cycle(6), (0, 2, 0, 2))[None]
    labels = torch.full_like(elements, 2)
    noise = torch.zeros(1, 8)
    loss = model.objective(spec, elements, formulas, labels, bonds, hydrogens=labels, latent_noise=noise)
    unpadded = model.objective(spec, elements[:, :6], formulas, labels[:, :6], bonds[:, :6, :6],
                               hydrogens=labels[:, :6], latent_noise=noise)
    torch.testing.assert_close(loss, unpadded)
    loss.backward()
    assert torch.isfinite(loss)
    assert spec.h_peak.grad.abs().sum() > 0
    assert model.posterior.weight.grad.abs().sum() > 0
    assert model.bond_out.weight.grad.abs().sum() > 0


def test_specworld_jointly_scores_generated_candidates_under_their_formula():
    cfg = _config()
    generator = _ring_decoder(cfg)
    editor: EditorProtocol = generator
    model = SpecWorld(cfg, n_adducts=16, physics_width=16, editor=editor)
    _, spec, chem = _synthetic_inputs(cfg, b=2, k=2)
    drawings = [["CCO", "C=CCCCC"]] * 2
    db, counts = pack_smiles_to_molbatch(drawings, torch.zeros(2, 2, dtype=torch.long).numpy())
    inputs = WholeStructureInputs(
        target_formulas=[["C2H6O", "H12C6"]] * 2,
        db_formulas=[["C2H6O", "C6H12"]] * 2,
        incumbent_keys=[{metric_key(smiles) for smiles in row} for row in drawings],
    )
    out = model(db, spec, replace(chem, frag_counts=counts), generator_inputs=inputs, editor_trigger=0.0)
    assert out.edits is not None and out.edits.valid.sum() == 2
    assert (out.edits.formula_id[:, 0] == 1).all()
    assert (out.mol_state.formula_id[:, :3] == torch.tensor([[0, 1, 1], [0, 1, 1]])).all()
    assert out.judge.spec_logits[:, :3].isfinite().all()


def test_formula_alias_uses_first_canonical_candidate_group():
    cfg = _config()
    formulas = [["C6H12", "H12C6"]]
    proposal = _ring_decoder(cfg).sample(_state(cfg), formulas, draws=2).proposals(24, torch.device("cpu"))
    alias = proposal.formula_id.clone()
    alias[0, 0] = 1
    packed, _ = pack_proposal(replace(proposal, formula_id=alias), formulas)
    assert packed.formula_id[0, 0] == 0
    with pytest.raises(ValueError, match="disagrees with its declared formula ID"):
        pack_proposal(replace(proposal, formula_id=alias), [["C6H12", "C6H14"]])


def test_ineligible_query_does_not_consume_decoder_draws():
    cfg = _config()
    generator = _ring_decoder(cfg)
    model = SpecWorld(cfg, n_adducts=16, physics_width=16, editor=generator)
    db, spec, chem = _synthetic_inputs(cfg, b=2, k=2)
    initial = model(db, spec, chem)
    rng = torch.Generator().manual_seed(7)
    with patch.object(generator, "decode", wraps=generator.decode) as decode:
        proposal = generator(initial.spec_state, initial.mol_state, initial.physics,
                             target_formulas=[["C6H12"]] * 2,
                             query_valid=torch.tensor([True, False]), generator=rng)
    assert decode.call_count == 1
    assert decode.call_args.args[0].shape[0] == 48
    expected = torch.randn(48, generator.latent_dim, generator=torch.Generator().manual_seed(7))
    torch.testing.assert_close(decode.call_args.args[2], expected, rtol=0, atol=0)
    assert proposal.valid.sum(-1).tolist() == [1, 0]


def test_continuation_requires_bound_best_checkpoint_and_same_held_layout(tmp_path):
    from scripts.specworld.train_generator import FORMAT, open_continuation

    header = {
        "format": FORMAT, "config": {}, "fit_binding": {"zero_exposure": True},
        "adduct_vocab": {}, "max_scans": 3, "max_peaks": 48, "batch_size": 32,
        "code": {"casmi.specworld.generator": "graph", "casmi.specworld.trunk": "spectrum"},
    }
    checkpoint = tmp_path / "generator.pt"
    report = tmp_path / "train.json"
    torch.save(header | {"step": 800, "held_loss": 0.4}, checkpoint)
    fit = header | {
        "steps": 1600, "best_step": 800, "held": [
            {"step": 800, "held_loss": 0.4}, {"step": 1600, "held_loss": 0.5},
        ], "outputs": {"generator_checkpoint": receipt.file_digest(checkpoint)},
    }
    report.write_text(json.dumps(fit))
    payload, binding = open_continuation(report, header)
    assert payload["step"] == binding["checkpoint_step"] == 800
    assert binding["steps"] == 1600
    assert binding["training_report"] == receipt.file_digest(report)
    later = fit | {"initializer": binding, "held": [{"step": 2400, "held_loss": 0.45}], "steps": 2400}
    report.write_text(json.dumps(later))
    assert open_continuation(report, header)[1]["checkpoint_step"] == 800
    with pytest.raises(ValueError, match="changed batch_size"):
        open_continuation(report, header | {"batch_size": 16})
    fit["held"][-1]["held_loss"] = 0.3
    report.write_text(json.dumps(fit))
    with pytest.raises(ValueError, match="not selected by prior held loss"):
        open_continuation(report, header)
    torch.save(header | {"step": 1600, "held_loss": 0.3}, checkpoint)
    with pytest.raises(ValueError, match="differs from the prior fit receipt"):
        open_continuation(report, header)
