"""CPU-only preflight reporting contracts; no model forward or GPU initialization."""
import importlib.util
from pathlib import Path

import pytest


def workflow():
    path = Path(__file__).resolve().parents[1] / 'scripts/inverse_architecture/extraction_preflight.py'
    spec = importlib.util.spec_from_file_location('extraction_report_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def report(module):
    return module.initialize_report({'score': 'old'}, {'score': 'new'},
                                    {'checkpoint': 'ckpt', 'queries': 'queries', 'candidates': 'cands'}, chunks=[75, 76])


def reference(module):
    value = report(module)
    value['status'] = 'old_complete'
    value['phases']['old'] = [{'chunk': 75, 'seconds': 20.}, {'chunk': 76, 'seconds': 8.}]
    for chunk in value['chunks']:
        for field in ('scores', 'states', 'metadata'):
            value['oracle_sha256'][f'oracle-{chunk}-{field}.npy'] = field
    return value


def test_report_exports_hashes_without_missing_or_shared_initialization():
    module = workflow()
    first, second = report(module), report(module)
    first['oracle_sha256']['oracle-75-scores.npy'] = 'digest'
    first['comparisons'].append({'exact': True})
    first['phases']['old'] = []
    assert second['oracle_sha256'] == {} and second['comparisons'] == [] and second['phases'] == {}
    assert not first['passed'] and not first['performance_passed']


def test_reference_handoff_copies_complete_matching_phase():
    module = workflow()
    target, source = report(module), reference(module)
    module.attach_reference(target, source, 'reference-digest')
    assert target['old_reference_sha256'] == 'reference-digest'
    assert target['phases']['old'] == source['phases']['old']
    target['oracle_sha256']['new'] = 'digest'
    assert 'new' not in source['oracle_sha256']


@pytest.mark.parametrize('defect', ['chunks', 'records', 'hashes', 'duration', 'checkpoint'])
def test_reference_handoff_rejects_incomplete_or_different_measurements(defect):
    module = workflow()
    target, source = report(module), reference(module)
    if defect == 'chunks':
        source['chunks'] = [74, 75]
    elif defect == 'records':
        source['phases']['old'].pop()
    elif defect == 'hashes':
        source['oracle_sha256'].pop('oracle-75-scores.npy')
    elif defect == 'duration':
        source['phases']['old'][1]['seconds'] = 0.
    else:
        source['checkpoint'] = 'different'
    with pytest.raises(ValueError, match='incomplete or differently bound'):
        module.attach_reference(target, source, 'reference-digest')
