"""Tiny composition controls: no model, CUDA initialization or queue calls."""
import argparse
import hashlib
import importlib.util
import json
import struct
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / 'scripts/v13/serialization_oracle_panel.py'
spec = importlib.util.spec_from_file_location('oracle_panel', SCRIPT)
panel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(panel)


def test_formula_features_pass_parsed_counts_to_mass():
    def mass(counts):
        assert counts == {'C': 2, 'H': 6, 'O': 1}
        return 46.0419
    assert panel.prepare_formula('C2H6O', lambda _: {'C': 2, 'H': 6, 'O': 1}, mass) == (6, 46.0419)


@pytest.mark.parametrize('job_id,explicit', [(13934, True), (-1, True), (None, False)])
def test_consumed_or_absent_authority_fails_before_neural_imports(tmp_path, job_id, explicit):
    path = tmp_path / 'authority.json'
    authority = {'scope': 'serialization-oracle-v1', 'authorized': True, 'request_file_sha256': 'request',
        'consumer_sha256': panel.sha(SCRIPT), 'job_id': job_id, 'total_wall_cap_seconds': 120,
        'max_attempts': 1, 'max_parallel_runs': 1, 'priority': 0, 'external_group_guard_admitted': True}
    path.write_text(json.dumps(authority))
    # A fresh subprocess demonstrates that neither artifact validation nor model
    # imports can run using the consumed experiment's job ID.
    code = f"""
import runpy,types,sys
m=runpy.run_path({str(SCRIPT)!r},run_name='oracle_fixture')
a=types.SimpleNamespace(execution_authorized={explicit!r},authorization_file={str(path)!r},
    queued_job_id={job_id!r},request_sha256='request')
try:
 m['execute'](a)
except ValueError:
 print([n for n in ('torch','tensorflow','jax') if n in sys.modules])
else:
 raise AssertionError('forbidden authority admitted')
"""
    result = subprocess.run([sys.executable, '-B', '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == '[]'


def test_request_metadata_does_not_itself_grant_authority():
    args = argparse.Namespace(execution_authorized=False, authorization_file=None, queued_job_id=13934)
    with pytest.raises(ValueError, match='new separate'):
        panel.authorize(args)


def test_coherently_resealed_candidate_vector_cannot_replace_original_query_C(tmp_path):
    root = SCRIPT.parents[2]
    original = root / 'data/tmp/serialization_oracle_readiness_20261017_draft2/request.json'
    if not original.exists():
        pytest.skip('local original-source integration packet unavailable')
    request = panel.read(original)
    _, helper, contract = panel.dependencies(root, request['sources'])
    condition = request['queries'][0]['conditions']['C']
    condition['values'][0] = struct.unpack('<f', struct.pack('<f', condition['values'][0] + .02))[0]
    condition['value_bytes_sha256'] = hashlib.sha256(struct.pack('<512f', *condition['values'])).hexdigest()
    condition['sha256'] = helper.digest({k: v for k, v in condition.items() if k not in ('values', 'sha256')})
    forged = contract.build_request(request['queries'], request['sources'], request['vocabulary'],
                                    request['environment'], helper)
    path = tmp_path / 'resealed.json'
    path.write_text(json.dumps(forged))
    # Every self-declared digest/grid is internally consistent. Original NPZ
    # row reconstruction, rather than metadata shape alone, rejects substitution.
    with pytest.raises(ValueError, match='original query C/vector'):
        panel.preflight(root, path, panel.sha(path))
