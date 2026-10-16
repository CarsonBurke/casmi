"""Recover finished compute without treating a timed-out envelope as successful."""
import copy
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/v13/finalize_shared_retrieval_profile.py'
_SPEC = importlib.util.spec_from_file_location('retrieval_publication', _SCRIPT)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


def observation():
    rows = np.array([[1, 2, 3, 4], [5, 6, 7, 8]], np.int64)
    scores = np.array([[.8, .7, .6, .5], [.9, .8, .7, .6]], np.float32)
    keys = np.array(['a', 'b'])
    references = [{'index': i, 'metric_key': keys[i], 'row_equal': True,
                    'score_bytes_equal': True, 'max_score_error': 0.,
                    'rows': rows[i].tolist(), 'scores': scores[i].tolist(),
                    'wall_seconds': 7. + i} for i in range(2)]
    report = {'status': 'incomplete_deadline', 'hard_deadline_seconds': 110,
        'shape': {'dimensions': 512, 'block': 65536, 'k': 4, 'queries': 2, 'bank_rows': 10},
        'coverage': {'identities': 3, 'supported': 2, 'unsupported': 1},
        'shared_context_sha256': hashlib.sha256(rows.tobytes() + scores.tobytes()).hexdigest(),
        'query_keys_sha256': hashlib.sha256(b'a\nb').hexdigest(), 'reference_queries': references,
        'setup_seconds': 64., 'shared_seconds': 29.,
        'legacy_full_population_seconds_extrapolated': 15., 'cuda_peak_allocated': 1024}
    return report, {'rows': rows, 'scores': scores, 'metric_key': keys}


def test_cpu_recovery_preserves_failed_envelope_and_reports_sampled_scope():
    report, payload = observation()
    original = copy.deepcopy(report)
    metrics = _MODULE.validate_observation(report, payload)
    assert report == original
    assert report['status'] == 'incomplete_deadline'
    assert metrics['shared_seconds'] == 29.
    assert metrics['legacy_full_population_seconds_extrapolated'] == 15.
    assert 'not all-query empirical parity' in metrics['parity_scope']


@pytest.mark.parametrize('damage', ['missing_reference', 'missing_completion', 'payload', 'query_order', 'failed_reference'])
def test_cpu_recovery_rejects_partial_or_changed_evidence(damage):
    report, payload = observation()
    if damage == 'missing_reference':
        report['reference_queries'].pop()
    elif damage == 'missing_completion':
        report.pop('cuda_peak_allocated')
    elif damage == 'payload':
        payload['rows'][0, 0] = 9
    elif damage == 'query_order':
        payload['metric_key'] = payload['metric_key'][::-1]
    else:
        report['reference_queries'][0]['score_bytes_equal'] = False
    with pytest.raises((ValueError, KeyError)):
        _MODULE.validate_observation(report, payload)


def test_publication_detects_replacement_between_read_and_parse(tmp_path, monkeypatch):
    context = tmp_path / 'contexts.npz'
    context.write_bytes(b'validated context bytes')
    original = Path.read_bytes

    def replaced_after_read(path):
        content = original(path)
        if path == context:
            replacement = tmp_path / 'replacement.npz'
            replacement.write_bytes(b'unvalidated replacement')
            replacement.replace(context)
        return content

    monkeypatch.setattr(Path, 'read_bytes', replaced_after_read)
    with pytest.raises(ValueError, match='changed while reading'):
        _MODULE.read_bound_files([context])
