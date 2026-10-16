"""Tiny numerical/source checks for future correctness handoff; no decoder runs."""
import ast
import copy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from casmi.denovo.alignment_certify import validate_conditions
from casmi.denovo.alignment_production import gate_conditions
from casmi.denovo.alignment_selection import SelectionContract


def fixture():
    contract = SelectionContract({'gate': [
        {'qid': 0, 'metric_key': 'missing', 'validation_row': 0, 'eligible_acquisition_count': 0,
         'first3_calibration_npz_rows': []},
        {'qid': 1, 'metric_key': 'supported', 'validation_row': 1, 'eligible_acquisition_count': 2,
         'first3_calibration_npz_rows': [0, 1]}], 'calibration_selection': []}, 'synthetic')
    outputs = {a: np.array([[1., 0.], [.6, .8]], dtype=np.float32) for a in ('U', 'A', 'F')}
    statuses, qids, values = gate_conditions(contract, outputs['U'])
    conditions = {'qid': qids, **{a: values.copy() for a in outputs}}
    return contract, statuses, conditions, outputs


def test_certification_identity_is_first_supported_without_missing_imputation():
    contract, statuses, conditions, outputs = fixture()
    validated, qid = validate_conditions(contract, statuses, conditions, outputs)
    assert qid == 1 and validated[0]['status'] == 'unsupported'
    assert len(validated) == 2 and len(conditions['qid']) == 1


def test_certification_rejects_changed_aggregate_or_unsupported_status():
    contract, statuses, conditions, outputs = fixture()
    statuses[0]['status'] = 'supported'
    with pytest.raises(ValueError, match='population differs'):
        validate_conditions(contract, statuses, conditions, outputs)
    contract, statuses, conditions, outputs = fixture()
    conditions['F'][0] = [1., 0.]
    with pytest.raises(ValueError, match='population differs'):
        validate_conditions(contract, statuses, conditions, outputs)


def test_certification_rejects_omitted_arm_or_different_acquisitions():
    contract, statuses, conditions, outputs = fixture()
    changed = copy.deepcopy(outputs)
    changed['A'][0] = [0., 1.]
    with pytest.raises(ValueError, match='population differs'):
        validate_conditions(contract, statuses, conditions, changed)
    del outputs['F']
    with pytest.raises(ValueError, match='complete exact'):
        validate_conditions(contract, statuses, conditions, outputs)


def test_certifier_cli_imports_without_tensor_runtime():
    subprocess.run([sys.executable, '-c',
        "import sys; import casmi.denovo.alignment_certify; assert 'torch' not in sys.modules"], check=True)
    subprocess.run([sys.executable, '-m', 'casmi.denovo.alignment_certify', '--help'],
                   check=True, capture_output=True)


def test_source_limits_decoder_to_three_arms_one_fixed_identity_and_full_shape():
    source = Path(__file__).resolve().parents[1] / 'src/casmi/denovo/alignment_certify.py'
    tree = ast.parse(source.read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
    sample = next(n for n in calls if n.func.id == 'sample_decode')
    beam = next(n for n in calls if n.func.id == 'beam_decode')
    assert {k.arg: ast.literal_eval(k.value) for k in sample.keywords if k.arg != 'rng'} == {
        'draws': 4096, 'batch_size': 4096, 'temperature': 1., 'max_len': 162}
    assert {k.arg: ast.literal_eval(k.value) for k in beam.keywords} == {'width': 512, 'max_len': 162}
    loops = [n for n in ast.walk(tree) if isinstance(n, ast.For)]
    assert sum(isinstance(n.iter, ast.Tuple) and all(isinstance(e, ast.Constant) for e in n.iter.elts) and
               ast.literal_eval(n.iter) == ('U', 'A', 'F') for n in loops) == 2
    assert not any(n.func.id in {'retrieve', 'futility', 'sample', 'beam_search'} for n in calls)
