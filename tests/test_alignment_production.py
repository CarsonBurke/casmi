"""Synthetic production-interface checks; no torch model or retrieval execution."""
import ast
import copy
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from casmi.denovo.alignment_production import checkpoint_metadata, gate_conditions, generator_condition
from casmi.denovo.alignment_selection import SelectionContract
from casmi.denovo.train_alignment import Recipe


def states():
    recipe = Recipe(arm='A', justification='synthetic fixed recipe')
    contract = SelectionContract({}, 'synthetic-selection')
    history = [(i, .2 if i >= 3 else .5) for i in range(1, 13)]
    binding = {'packet_sha256': '0' * 64, 'recipe': asdict(recipe),
        'model_config': {'embedding_dim': 512, 'formula_features': 13, 'hidden_dim': 512, 'arm': 'A'},
        'selection_sha256': contract.sha256, 'selection': 'calibration-all-acquisition-equal-identity-EMA',
        'sampling': {'epochs': 12, 'steps_per_epoch': 2, 'total_steps': 24}}
    last = {'binding': binding, 'selection_history': history, 'step': 24}
    best = {'binding': copy.deepcopy(binding), 'selection_history': history[:3], 'step': 6, 'selected_epoch': 3}
    kwargs = {'arm': 'A', 'packet_sha256': '0' * 64, 'contract': contract, 'recipe': recipe}
    return best, last, kwargs


def test_checkpoint_selection_requires_completed_fit_and_earliest_minimum():
    best, last, kwargs = states()
    config, selected = checkpoint_metadata(best, last, **kwargs)
    assert config['arm'] == 'A' and selected == (3, .2)
    best['selected_epoch'] = 4
    best['selection_history'] = last['selection_history'][:4]
    best['step'] = 8
    with pytest.raises(ValueError, match='complete calibration'):
        checkpoint_metadata(best, last, **kwargs)
    best, last, kwargs = states()
    last['selection_history'] = last['selection_history'][:-1]
    with pytest.raises(ValueError, match='complete calibration'):
        checkpoint_metadata(best, last, **kwargs)


@pytest.mark.parametrize('field,value', [('packet_sha256', 'wrong'), ('selection', 'decoded-gate'),
                                        ('selection_sha256', 'another')])
def test_checkpoint_rejects_substituted_population_or_selection(field, value):
    best, last, kwargs = states()
    last['binding'][field] = value
    best['binding'][field] = value
    with pytest.raises(ValueError, match='complete calibration'):
        checkpoint_metadata(best, last, **kwargs)


def test_per_acquisition_adaptation_precedes_mean_and_missing_remains_explicit():
    contract = SelectionContract({'gate': [
        {'qid': 0, 'metric_key': 'a', 'validation_row': 0, 'eligible_acquisition_count': 2,
         'first3_calibration_npz_rows': [0, 1]},
        {'qid': 1, 'metric_key': 'missing', 'validation_row': 1, 'eligible_acquisition_count': 0,
         'first3_calibration_npz_rows': []}], 'calibration_selection': []}, 'synthetic')
    statuses, qids, vectors = gate_conditions(contract, np.array([[1., 0.], [0., 1.]]))
    assert qids.tolist() == [0]
    assert np.allclose(vectors, [[2 ** -.5, 2 ** -.5]])
    assert [r['status'] for r in statuses] == ['supported', 'unsupported']
    assert len(statuses) == 2 and len(vectors) == 1


def test_decoder_condition_forbids_cpu_before_importing_tensor_runtime():
    with pytest.raises(ValueError, match='queued CUDA'):
        generator_condition(embedding=None, context=None, formula='CH4', device='cpu')


def test_production_retrieves_once_from_u_and_never_decodes():
    path = Path(__file__).resolve().parents[1] / 'src/casmi/denovo/alignment_production.py'
    tree = ast.parse(path.read_text())
    retrieval = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                 and n.func.id == 'retrieve']
    assert len(retrieval) == 1
    assert "conditions['U']" in ast.unparse(retrieval[0])
    assert not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and
                   n.func.id in {'sample', 'sample_decode', 'beam_search', 'beam_decode'} for n in ast.walk(tree))


def test_float64_u_context_survives_exact_reconstruction_with_quantized_bank():
    from casmi.denovo.alignment_context import aggregate_conditions, freeze_context, validate_contexts
    contract = SelectionContract({'gate': [
        {'qid': 0, 'metric_key': 'truth', 'validation_row': 0, 'eligible_acquisition_count': 3,
         'first3_calibration_npz_rows': [0, 1, 2]}], 'calibration_selection': []}, 'synthetic')
    raw = np.array([[1., 0.], [.6, .8], [.8, .6]], dtype=np.float32)
    means = aggregate_conditions(contract, raw)
    _, _, vectors = gate_conditions(contract, raw)
    bank = np.array([[.123, .987], [.8, .6], [.7, .7], [1., 0.]], dtype=np.float16)
    bank32 = bank.astype(np.float32)
    scores = (bank32 / np.linalg.norm(bank32, axis=1, keepdims=True)) @ vectors[0]
    rows = np.argsort(-scores)
    payload = {'unadapted_outputs': raw, 'keys': np.array(['c0', 'c1', 'c2', 'c3']),
        'excluded': np.zeros(4, dtype=bool), 'tokens': np.arange(8).reshape(4, 2),
        'embeddings': bank, 'heavy': np.ones((4, 2), dtype=np.float32)}
    common = dict(metric_key='truth', rows=rows, scores=scores[rows],
        keys=payload['keys'], tokens=payload['tokens'], embeddings=bank,
        heavy=payload['heavy'], permitted=np.arange(4), relative_count=4)
    correct = freeze_context(unadapted=means['truth'], **common)
    validate_contexts([correct], contract=contract, payload=payload, relative_count=4)
    rounded = freeze_context(unadapted=vectors[0], **common)
    with pytest.raises(ValueError, match='differs'):
        validate_contexts([rounded], contract=contract, payload=payload, relative_count=4)
