import numpy as np
import pytest
import torch
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.chem import metric_key
from casmi.specworld.contracts import MolState, SpecAnalogState
from casmi.specworld.generator import _formula_slots
from casmi.specworld.generator_ar import (
    ATOM_STATES,
    BOS,
    DEAD,
    EOS,
    AutoregressiveGenerator,
    _decode_with_validity,
    _Grammar,
    encode_graph,
)


def _example(smiles):
    mol = Chem.MolFromSmiles(smiles)
    n = mol.GetNumAtoms()
    elements, charges, hydrogens = zip(
        *((a.GetAtomicNum(), a.GetFormalCharge(), a.GetTotalNumHs()) for a in mol.GetAtoms()), strict=True,
    )
    bonds = np.zeros((n, n), np.uint8)
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        order = 4 if bond.GetIsAromatic() else int(bond.GetBondTypeAsDouble())
        bonds[i, j] = bonds[j, i] = order
    formula = CalcMolFormula(mol)
    return encode_graph(elements, charges, hydrogens, bonds), formula


@pytest.mark.parametrize("smiles", ["C", "CCO", "CC(O)C", "C1CC1", "c1cc[nH]c1", "[NH3+]CC(=O)[O-]", "CS(=O)(=O)C"])
def test_teacher_tapes_pass_exact_formula_and_valence_masks(smiles):
    tape, formula = _example(smiles)
    _, counts = _formula_slots(formula)
    states, indices, orders = torch.tensor(ATOM_STATES), torch.arange(16), torch.arange(1, 4)
    grammar = _Grammar.create(torch.tensor([counts]), len(indices))
    assert tape[0] == BOS
    for token in tape[1:]:
        legal = grammar.mask(states, indices, orders)[0]
        assert legal[token]
        assert not legal[DEAD]
        if token != EOS:
            assert not legal[EOS]
        grammar.advance(torch.tensor([int(token)]), states)
        assert (grammar.remaining >= 0).all()
        assert (grammar.residual >= 0).all()
    assert not grammar.active.any()
    assert grammar.remaining.sum() == grammar.residual.sum() == 0
    (drawing, _, key), parses, exact_formula = _decode_with_validity(tuple(tape[1:]), counts)
    assert parses and exact_formula
    assert CalcMolFormula(Chem.MolFromSmiles(drawing)) == formula
    assert key == metric_key(smiles)


def _condition():
    peaks = torch.randn(2, 4, 16)
    valid = torch.tensor([[True, True, True, False], [True, False, False, False]])
    spec = SpecAnalogState(peaks, peaks.mean(1), torch.zeros(2, 4, 4), torch.zeros(2, 4, 4), valid,
                           torch.zeros(2, 4), torch.ones(2, 4), torch.ones(2))
    posterior = torch.full((2, 8192), .5)
    atoms = torch.randn(2, 3, 4, 16)
    mol = MolState(atoms, atoms.mean(2), torch.zeros(2, 3, 1, 4),
                   torch.ones(2, 3, 4, dtype=torch.bool), torch.ones(2, 3, dtype=torch.bool),
                   torch.zeros(2, 3, dtype=torch.long),
                   torch.zeros(2, 3, 4, 1, dtype=torch.long))
    return spec, posterior, mol


def _decoder():
    return AutoregressiveGenerator(input_width=16, width=16, heads=2, layers=1, max_atoms=8,
                                   peak_slots=2, analog_slots=2)


def test_packed_training_and_serving_contract():
    model = _decoder()
    spec, posterior, mol = _condition()
    examples = [_example("CCO"), _example("c1ccccc1")]
    tapes, formulas = zip(*examples, strict=True)
    counts = torch.tensor([_formula_slots(formula)[1] for formula in formulas])
    offsets = torch.tensor([0, len(tapes[0]), sum(map(len, tapes))], dtype=torch.int32)
    loss = model.objective(torch.tensor(np.concatenate(tapes)), offsets, counts,
                           spec.h_query, spec.h_peak, spec.peak_valid, posterior, mol.h_atom, mol.atom_mask)
    assert 0 < loss.item() < 20
    loss.backward()
    assert all(param.grad is not None and param.grad.isfinite().all() for param in model.parameters())

    proposal = model.eval()(spec, posterior, mol, target_formulas=[["CH4"], ["CH4"]],
                            k_gen=16, query_valid=torch.tensor([True, False]))
    assert proposal.valid[0, 0]
    assert not proposal.valid[1].any()
    assert proposal.log_probs[proposal.valid].eq(0).all()
    assert proposal.seed_indices[proposal.valid].eq(-1).all()
    assert proposal.formula_id[0, 0] == 0
    assert proposal.smiles[0][0] == "C"


def test_missing_donors_do_not_leak_atom_features():
    model = _decoder()
    spec, posterior, mol = _condition()
    live = mol.atom_mask.clone()
    live[0] = False
    args = (spec.h_query, spec.h_peak, spec.peak_valid, posterior)
    first = model.condition(*args, mol.h_atom, live)
    other_atoms = mol.h_atom + torch.randn_like(mol.h_atom)
    second = model.condition(*args, other_atoms, live)
    torch.testing.assert_close(first[0], second[0])
    assert not torch.allclose(first[1], second[1])


def test_specworld_calls_autoregressive_editor_with_shared_state(monkeypatch):
    from dataclasses import replace

    from casmi.specworld.contracts import SpecWorldConfig
    from casmi.specworld.model import AutoregressiveInputs, SpecWorld

    decoder = _decoder()
    spec, posterior, donors = _condition()
    cfg = SpecWorldConfig(d_model=16, n_heads=2, mol_layers=1, spec_layers=1)
    world = SpecWorld(cfg, n_adducts=4, editor=decoder).eval()
    seen = {}

    def capture(shared, bits, analog, **kw):
        seen.update(spec=shared, bits=bits, analog=analog, eligible=kw["query_valid"])
        return proposal

    batch = replace(donors, cand_valid=torch.zeros_like(donors.cand_valid))
    proposal = decoder(spec, posterior, donors, target_formulas=[[], []])
    monkeypatch.setattr(decoder, "forward", capture)
    monkeypatch.setattr(world, "encode_spectrum", lambda *_a, **_kw: spec)
    monkeypatch.setattr(world, "encode_molecules", lambda *_a, **_kw: batch)

    class Scores:
        p_absent = torch.tensor([.9, .1])

    monkeypatch.setattr(world, "score_bag", lambda *_a, **_kw: (batch, None, Scores()))
    roles = AutoregressiveInputs([["CH4"], ["CH4"]], [["CH4"] * 3] * 2,
                                 posterior=posterior, analog_atoms=donors)
    result = world(batch, None, generator_inputs=roles)
    assert result.edits is proposal
    assert seen["spec"] is spec and seen["bits"] is posterior and seen["analog"] is donors
    assert seen["eligible"].tolist() == [True, False]


@pytest.mark.gpu
@pytest.mark.slow(reason="first CUDA graph and attention kernel setup")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_cuda_graph_replay_exact_inventory(dtype):
    import os
    from dataclasses import fields, replace

    if "MLQ_JOB_ID" not in os.environ or not torch.cuda.is_available():
        pytest.skip("CUDA capture tests require an admitted mlq GPU run")
    model = AutoregressiveGenerator(input_width=16, width=32, heads=2, layers=1, max_atoms=8,
                                    peak_slots=2, analog_slots=2).to(device="cuda", dtype=dtype).eval()
    spec, posterior, donors = _condition()
    spec = replace(spec, **{f.name: value.cuda() for f in fields(spec)
                            if (value := getattr(spec, f.name)) is not None})
    donors = replace(donors, **{f.name: value.cuda() for f in fields(donors)
                                if (value := getattr(donors, f.name)) is not None})
    posterior = posterior.cuda()
    rng = torch.Generator(device="cuda")
    states = []
    for formula in ("CH4", "H2O"):
        rng.manual_seed(12)
        result = model.sample(spec, posterior, donors, [[formula], []], draws=4, generator=rng, dtype=dtype)
        states.append(rng.get_state())
        assert result.completed[0].all() and not result.completed[1].any()
        assert result.parse_valid[0].all() and result.formula_valid[0].all()
        assert result.smiles[0] == (["C"] * 4 if formula == "CH4" else ["O"] * 4)
    assert len(model._samplers) == 1
    assert torch.equal(*states)


def test_resident_tapes_match_graph_tokenizer_on_connected_traversals():
    from casmi.specworld.generator_ar import ATOM_IDS, BOND_START
    from scripts.specworld.generator_ar_data import _serialize_variants
    from scripts.specworld.train_generator import ATOMIC_NUMBERS

    shape = (max(ATOMIC_NUMBERS) + 1, 5, 1 + max(s[2] for s in ATOM_IDS), 1 + max(s[3] for s in ATOM_IDS))
    lookup = np.full(shape, -1, np.int16)
    for (element, charge, hydrogen, valence), token in ATOM_IDS.items():
        lookup[ATOMIC_NUMBERS[element], charge + 2, hydrogen, valence] = token
    z = np.array([6, 6, 8])
    q = np.array([0, 0, 0], np.int8)
    h = np.array([3, 2, 1], np.uint8)
    edges = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], np.uint8)
    tapes, error = _serialize_variants(z, q, h, edges, lookup, np.array([[0, 1, 2], [2, 0, 1]]), BOND_START)
    assert error == 0
    for tape, order in zip(tapes, ([0, 1, 2], [2, 1, 0]), strict=True):
        np.testing.assert_array_equal(tape, encode_graph(z, q, h, edges, order=order))


def test_training_context_dropout_masks_spectral_and_posterior_analog_paths(monkeypatch):
    from dataclasses import dataclass
    from types import SimpleNamespace

    from scripts.specworld import generator_ar_data as driver

    data = driver.GeneratorARData.__new__(driver.GeneratorARData)
    data.device = torch.device("cpu")
    data.arrays = {"formula": torch.zeros(4, 16)}
    spec, _, _ = _condition()
    @dataclass
    class InputMasks:
        analog_valid: torch.Tensor
        peak_valid: torch.Tensor

    raw = InputMasks(torch.ones(4, 3, dtype=torch.bool), torch.ones(4, 2, dtype=torch.bool))
    data.resident_query = lambda *_: (raw, None)
    data.atom_memory = lambda _, keep, width: (None, keep)
    seen = {}

    def encode(_model, batch, _formula, _donor):
        seen["analog"] = batch.analog_valid
        seen["peak"] = batch.peak_valid
        return spec, torch.ones(4, 8192)

    monkeypatch.setattr(driver, "encode_condition", encode)
    monkeypatch.setattr(torch, "rand", lambda *_a, **_kw: torch.tensor([.01, .08, .15, .8]))
    batch = SimpleNamespace(owners=torch.arange(4), views=None, donors=None)
    _, _, _, posterior, _, atoms = data.condition(None, batch, modality_dropout=True)
    assert seen["peak"].any(-1).tolist() == [False, True, True, True]
    assert seen["analog"].any(-1).tolist() == [False, False, False, True]
    assert posterior.any(-1).tolist() == [False, False, True, True]
    assert torch.equal(seen["analog"], atoms)


def test_separate_formula_posteriors_keep_draw_order():
    model = _decoder().eval()
    spec, posterior, donors = _condition()
    result = model.sample(spec, torch.stack([posterior, 1 - posterior], dim=1), donors,
                          [["CH4", "H2O"], ["H2O"]], draws=4)
    assert result.formula_ids.tolist() == [[0, 1, 0, 1], [0, 0, 0, 0]]
    assert result.smiles == [["C", "O", "C", "O"], ["O"] * 4]
    assert result.formula_valid.all()


def test_cached_decoder_matches_packed_causal_layer():
    model = _decoder().eval()
    layer = model.blocks[0]
    spec, posterior, donors = _condition()
    memory = model.condition(spec.h_query, spec.h_peak, spec.peak_valid, posterior, donors.h_atom, donors.atom_mask)
    hidden = torch.randn(2, 5, 16)
    offsets = torch.tensor([0, 5, 10], dtype=torch.int32)
    full = layer(hidden.flatten(0, 1), memory, offsets, max_length=5).reshape_as(hidden)
    # Widen the KV storage beyond the prefix to exercise its causal mask.
    key, value = (torch.zeros(2, 2, 8, 8) for _ in range(2))
    cache = layer.memory_kv(memory)
    positions = torch.arange(8)
    cached = torch.stack(
        [layer.decode(hidden[:, t], cache, key, value, torch.tensor([t]), positions) for t in range(5)], dim=1,
    )
    torch.testing.assert_close(full, cached)


def test_sampler_scope_retains_shape_stable_workspaces():
    from torch.nn.attention import SDPBackend

    from casmi.specworld.generator_ar_decode import _sampler_for, sampler_scope

    model = _decoder()
    counts = torch.tensor([_formula_slots("CH4")[1]])
    memory = torch.zeros(1, len(model.probes), model.token.embedding_dim)
    backends = (SDPBackend.MATH,)
    with sampler_scope(model):
        workspaces = [_sampler_for(model, memory, counts, cap, torch.float32, backends)
                      for cap in (8, 16, 24, 32, 40)]
        assert len(model._samplers) == 5
        assert _sampler_for(model, memory, counts, 8, torch.float32, backends) is workspaces[0]
    assert model._samplers is None


def test_matched_time_uses_the_largest_measured_budget_that_fits():
    from scripts.specworld.evaluate_generator_ar import _latency_comparison

    rng = np.random.default_rng(1)
    truth = np.array(["truth", "other"])
    v5 = {16: np.full((2, 16), ""), 48: np.full((2, 48), "")}
    ar = {k: np.full((2, k), "") for k in (8, 16, 32, 48)}
    timing = {str(k): {"panel_wall_mean_ms": float(k)} for k in ar}
    result = _latency_comparison(v5, ar, truth, rng, {"16": 12., "48": 40.}, timing)
    assert result["16"]["ar_raw_draws"] == 8
    assert result["48"]["ar_raw_draws"] == 32
